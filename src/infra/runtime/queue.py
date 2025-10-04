"""Async queue utilities bridging actors and replay buffers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List

from infra.control.controller import ControlPlane
from infra.runtime.actors import ActorPool
from infra.runtime.state import ActorMetrics, TrajectoryBatch

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from infra.buffers.prioritized_lmdb import PrioritizedLMDB
else:  # pragma: no cover - runtime type-erasure fallback
    PrioritizedLMDB = object  # type: ignore


@dataclass(frozen=True)
class QueuedBatch:
    """Wrapper carrying a trajectory and its priority."""

    batch: TrajectoryBatch
    priority: float


class TrajectoryQueue:
    """Async queue for trajectory batches with optional bounded capacity."""

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: asyncio.Queue[QueuedBatch] = asyncio.Queue(maxsize=maxsize)

    async def put(self, item: QueuedBatch) -> None:
        await self._queue.put(item)

    def put_nowait(self, item: QueuedBatch) -> None:
        self._queue.put_nowait(item)

    async def get(self) -> QueuedBatch:
        item = await self._queue.get()
        return item

    def get_nowait(self) -> QueuedBatch:
        return self._queue.get_nowait()

    def task_done(self) -> None:
        self._queue.task_done()

    def __len__(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()


class ActorBatchProducer:
    """Pulls batches/metrics from the actor pool and pushes them onto the queue."""

    def __init__(
        self,
        *,
        actor_pool: ActorPool,
        queue: TrajectoryQueue,
        control_plane: ControlPlane,
        priority_fn: Callable[[TrajectoryBatch], float] | None = None,
    ) -> None:
        self._pool = actor_pool
        self._queue = queue
        self._control_plane = control_plane
        self._priority_fn = priority_fn or (lambda batch: float(batch.num_steps))
        for actor_id in self._pool.actor_ids:
            self._control_plane.register_actor(actor_id)

    async def produce_once(self, per_actor: int = 1) -> int:
        loop = asyncio.get_running_loop()
        metrics_list: List[ActorMetrics] = await loop.run_in_executor(
            None, self._pool.collect_metrics
        )
        for metrics in metrics_list:
            self._control_plane.update_actor_metrics(metrics)

        batches: List[TrajectoryBatch] = await loop.run_in_executor(
            None, self._pool.fetch_batches, per_actor
        )
        for batch in batches:
            await self._queue.put(QueuedBatch(batch=batch, priority=self._priority_fn(batch)))
        return len(batches)


class ReplayWriter:
    """Consumes queued batches and persists them to the prioritized replay buffer."""

    def __init__(self, queue: TrajectoryQueue, buffer: "PrioritizedLMDB") -> None:
        self._queue = queue
        self._buffer = buffer

    async def flush_once(self, max_items: int | None = None) -> int:
        max_items = max_items or len(self._queue)
        drained: list[QueuedBatch] = []
        for _ in range(max_items):
            try:
                drained.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if not drained:
            return 0
        batches = [item.batch for item in drained]
        priorities = [item.priority for item in drained]
        # LMDB append is synchronous; offload to executor to avoid blocking the event loop
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._buffer.append, batches, priorities)
        for _ in drained:
            self._queue.task_done()
        return len(drained)


__all__ = [
    "TrajectoryQueue",
    "QueuedBatch",
    "ActorBatchProducer",
    "ReplayWriter",
]
