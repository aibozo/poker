"""Runtime actor definitions and Ray integration scaffolding."""

from __future__ import annotations

import os
import random
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Sequence

from env.core.engine import TableConfig, initialize_table
from infra.runtime.state import ActorMetrics, ActorRuntimeConfig, TrajectoryBatch
from training.traversal import ExternalSamplingTraverser

try:  # pragma: no cover - import guard
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
except ImportError:  # pragma: no cover - optional dependency
    ray = None
    NodeAffinitySchedulingStrategy = None  # type: ignore


_STUB_WORKING_DIR_PATH: Path | None = None


def _ensure_stub_working_dir() -> str:
    """Create (or reuse) a tiny zip file Ray accepts as a working dir URI."""

    global _STUB_WORKING_DIR_PATH
    if _STUB_WORKING_DIR_PATH is None or not _STUB_WORKING_DIR_PATH.exists():
        tmp = tempfile.NamedTemporaryFile(prefix="ray_stub_", suffix=".zip", delete=False)
        tmp.close()
        with zipfile.ZipFile(tmp.name, "w") as handle:
            handle.writestr("placeholder.txt", "runtime placeholder")
        _STUB_WORKING_DIR_PATH = Path(tmp.name)
    return _STUB_WORKING_DIR_PATH.as_uri()


@dataclass(frozen=True)
class ActorConfig:
    """Configuration template applied to each runtime actor."""

    num_envs: int
    vectorized_tables: int
    cpu_affinity: bool = True
    niceness: int | None = None
    seed: int = 0
    max_traversal_depth: int = 2

    def runtime_config(self, actor_id: str, seed_offset: int) -> ActorRuntimeConfig:
        return ActorRuntimeConfig(
            actor_id=actor_id,
            num_envs=self.num_envs,
            vectorized_tables=self.vectorized_tables,
            seed=self.seed + seed_offset,
            cpu_affinity=self.cpu_affinity,
            niceness=self.niceness,
            max_traversal_depth=self.max_traversal_depth,
        )


@dataclass(frozen=True)
class RayClusterConfig:
    """thin wrapper around the kwargs used for `ray.init`."""

    address: str | None = None
    namespace: str = "poker-runtime"
    local_mode: bool = False
    num_cpus: int | None = None
    log_to_driver: bool = False

    def to_init_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "namespace": self.namespace,
            "include_dashboard": False,
            "log_to_driver": self.log_to_driver,
            "ignore_reinit_error": True,
            "runtime_env": None,
        }
        if self.address:
            kwargs["address"] = self.address
        else:
            kwargs["local_mode"] = self.local_mode
            if self.num_cpus is not None:
                kwargs["num_cpus"] = self.num_cpus
        return kwargs


class RayRuntimeMissingError(RuntimeError):
    """Raised when Ray-dependent code executes without Ray installed."""


def ensure_ray_initialized(config: RayClusterConfig | None = None) -> None:
    """Initialise Ray with the supplied configuration if not already running."""

    if ray is None:  # pragma: no cover - depends on optional dependency
        raise RayRuntimeMissingError("ray is not installed; install via `uv add ray[default]`")
    if ray.is_initialized():
        return
    cluster_cfg = config or RayClusterConfig()
    os.environ.pop("RAY_RUNTIME_ENV_WORKING_DIR", None)
    kwargs = cluster_cfg.to_init_kwargs()
    if kwargs.get("runtime_env") is None:
        kwargs["runtime_env"] = {"working_dir": _ensure_stub_working_dir()}
    ray.init(**kwargs)


if ray is not None:  # pragma: no branch - remote class definition executed only when available

    @ray.remote(max_concurrency=1)
    class _RayEnvironmentActor:
        """Environment actor that simulates poker hands using the engine."""

        def __init__(self, config: ActorRuntimeConfig) -> None:
            self._config = config
            seed = (config.seed + uuid.uuid4().int) % (2**32)
            self._rng = random.Random(seed)
            self._total_steps = 0
            self._last_report_steps = 0
            self._last_report_ts = time.perf_counter()
            self._batch_index = 0
            self._table_config = TableConfig(deterministic_shuffle=False)
            self._initial_stacks = [200] * 6
            self._num_players = len(self._initial_stacks)
            self._traverser = ExternalSamplingTraverser(
                table_config=self._table_config,
                initial_stacks=self._initial_stacks,
                rng=self._rng,
                max_depth=config.max_traversal_depth,
            )

        def warm_start(self) -> dict[str, Any]:
            self._last_report_ts = time.perf_counter()
            self._last_report_steps = self._total_steps
            return {"actor_id": self._config.actor_id, "num_envs": self._config.num_envs}

        def sample_metrics(self) -> ActorMetrics:
            now = time.perf_counter()
            elapsed = max(now - self._last_report_ts, 1e-6)
            delta_steps = max(self._total_steps - self._last_report_steps, 0)
            steps_per_second = float(delta_steps) / elapsed if delta_steps else 0.0
            queue_latency = self._rng.uniform(3.0, 18.0)
            pending_batches = self._rng.randint(0, 2)
            self._last_report_ts = now
            self._last_report_steps = self._total_steps
            return ActorMetrics(
                actor_id=self._config.actor_id,
                timestamp=time.time(),
                steps_per_second=steps_per_second,
                queue_latency_ms=queue_latency,
                num_env_steps=self._total_steps,
                pending_batches=pending_batches,
            )

        def next_batch(self) -> TrajectoryBatch:
            trajectories: list[dict[str, Any]] = []
            total_steps = 0
            total_reward_abs = 0.0
            for _ in range(max(1, self._config.num_envs)):
                hand = self._simulate_hand()
                trajectories.append(hand)
                total_steps += hand["num_steps"]
                total_reward_abs += hand["avg_reward_abs"]
            avg_reward_abs = total_reward_abs / max(len(trajectories), 1)
            self._batch_index += 1
            self._total_steps += total_steps
            payload = {
                "trajectories": trajectories,
                "avg_reward_abs": avg_reward_abs,
                "big_blind": self._table_config.big_blind,
            }
            return TrajectoryBatch(
                actor_id=self._config.actor_id,
                batch_id=f"{self._config.actor_id}-{self._batch_index}",
                num_steps=max(total_steps, 1),
                timestamp=time.time(),
                payload=payload,
            )

        def _simulate_hand(self) -> dict[str, Any]:
            button = self._rng.randrange(self._num_players)
            state = initialize_table(
                stacks=self._initial_stacks,
                button_index=button,
                config=self._table_config,
                seed=self._rng.randrange(2**32),
            )

            traversal = self._traverser.generate(state)
            transitions = traversal.transitions
            payouts = list(traversal.payout_summary)
            terminal_state = traversal.terminal_state

            avg_reward_abs = sum(abs(p) for p in payouts) / max(len(payouts), 1)

            return {
                "button": button,
                "board": list(terminal_state.board),
                "payouts": payouts,
                "hole_cards": [list(player.hole_cards) for player in terminal_state.players],
                "transitions": transitions,
                "avg_reward_abs": avg_reward_abs,
                "num_steps": max(len(transitions), 1),
                "big_blind": self._table_config.big_blind,
            }

        def shutdown(self) -> None:
            return None

else:  # pragma: no cover - exercised only when Ray missing

    class _RayEnvironmentActor:  # type: ignore
        pass


class ActorHandle:
    """Client-side wrapper around the Ray actor reference."""

    def __init__(self, actor_id: str, actor_ref: Any):
        self.actor_id = actor_id
        self._actor_ref = actor_ref

    def warm_start(self) -> None:
        if ray is None:  # pragma: no cover - optional dependency guard
            raise RayRuntimeMissingError("ray is not installed; cannot warm start actor")
        ray.get(self._actor_ref.warm_start.remote())

    def sample_metrics(self) -> Any:
        if ray is None:  # pragma: no cover
            raise RayRuntimeMissingError("ray is not installed; cannot request metrics")
        return self._actor_ref.sample_metrics.remote()

    def next_batch(self) -> Any:
        if ray is None:  # pragma: no cover
            raise RayRuntimeMissingError("ray is not installed; cannot fetch batches")
        return self._actor_ref.next_batch.remote()

    def shutdown(self) -> None:
        if ray is None:  # pragma: no cover
            return
        ray.get(self._actor_ref.shutdown.remote())


class ActorPool:
    """Owns a set of environment actors and provides helper fan-out methods."""

    def __init__(
        self,
        *,
        actor_config: ActorConfig,
        num_actors: int,
        cluster_config: RayClusterConfig | None = None,
    ) -> None:
        ensure_ray_initialized(cluster_config)
        if ray is None:  # pragma: no cover - satisfies type checker
            raise RayRuntimeMissingError("ray is not installed")

        self._actor_config = actor_config
        self._handles: List[ActorHandle] = []
        node_strategy: dict[str, Any] = {}
        if actor_config.cpu_affinity and NodeAffinitySchedulingStrategy is not None:
            nodes = ray.nodes()
            if nodes:
                node_id = nodes[0]["NodeID"]
                node_strategy = {
                    "scheduling_strategy": NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=True
                    )
                }

        for idx in range(num_actors):
            actor_id = f"actor-{idx:03d}"
            runtime_cfg = actor_config.runtime_config(actor_id, seed_offset=idx)
            actor_ref = _RayEnvironmentActor.options(num_cpus=1, **node_strategy).remote(
                runtime_cfg
            )
            handle = ActorHandle(actor_id=actor_id, actor_ref=actor_ref)
            handle.warm_start()
            self._handles.append(handle)

    @property
    def actor_ids(self) -> Sequence[str]:
        return [handle.actor_id for handle in self._handles]

    def collect_metrics(self) -> List[ActorMetrics]:
        if ray is None:  # pragma: no cover
            raise RayRuntimeMissingError("ray is not installed")
        metric_refs = [handle.sample_metrics() for handle in self._handles]
        return list(ray.get(metric_refs))

    def fetch_batches(self, per_actor: int = 1) -> List[TrajectoryBatch]:
        if ray is None:  # pragma: no cover
            raise RayRuntimeMissingError("ray is not installed")
        batch_refs = []
        for handle in self._handles:
            for _ in range(max(per_actor, 1)):
                batch_refs.append(handle.next_batch())
        return list(ray.get(batch_refs))

    def shutdown(self) -> None:
        for handle in self._handles:
            handle.shutdown()
        self._handles.clear()


__all__ = [
    "ActorConfig",
    "ActorPool",
    "ActorHandle",
    "RayClusterConfig",
    "ensure_ray_initialized",
    "RayRuntimeMissingError",
]
