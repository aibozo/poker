"""Synthetic runtime stress harness for async actor/learner pipeline."""

from __future__ import annotations

import argparse
import asyncio
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean

try:  # pragma: no cover - optional dependency guard
    import ray
except ImportError:  # pragma: no cover
    ray = None

from infra.buffers import PrioritizedLMDB, PrioritizedLMDBConfig
from infra.control.controller import ControlPlane
from infra.runtime import (
    ActorBatchProducer,
    ActorConfig,
    ActorPool,
    LearnerClient,
    LearnerClientConfig,
    RayClusterConfig,
    ReplayWriter,
    TrajectoryQueue,
    ensure_ray_initialized,
)
from tools.logging import LogWriter


@dataclass
class RuntimeStressConfig:
    actors: int = 8
    tables_per_actor: int = 4
    per_actor_batches: int = 1
    iterations: int = 50
    queue_max: int = 2048
    replay_path: Path = Path("logs/runtime_stress/replay")
    log_dir: Path = Path("logs/runtime_stress")
    namespace: str = "runtime-stress"
    ray_num_cpus: int | None = None


async def run_stress(config: RuntimeStressConfig) -> dict[str, float]:
    """Run a synthetic stress loop and return summary metrics."""

    queue_depths: deque[int] = deque(maxlen=10000)
    learner_utils: deque[float] = deque(maxlen=10000)

    if ray is None:  # pragma: no cover
        raise RuntimeError("Ray is required for runtime stress testing")

    if ray is not None and ray.is_initialized():
        ray.shutdown()
    config.log_dir.mkdir(parents=True, exist_ok=True)
    config.replay_path.mkdir(parents=True, exist_ok=True)
    run_dir = config.log_dir / datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = config.replay_path / run_dir.name
    replay_dir.mkdir(parents=True, exist_ok=True)

    cluster_cfg = RayClusterConfig(
        local_mode=True,
        num_cpus=config.ray_num_cpus or config.actors,
        namespace=config.namespace,
        log_to_driver=False,
    )
    ensure_ray_initialized(cluster_cfg)

    actor_config = ActorConfig(
        num_envs=config.tables_per_actor,
        vectorized_tables=config.tables_per_actor,
        cpu_affinity=False,
        seed=1234,
    )
    pool = ActorPool(actor_config=actor_config, num_actors=config.actors)
    queue = TrajectoryQueue(maxsize=config.queue_max)
    log_writer = LogWriter.from_run_directory(run_dir)
    control = ControlPlane(log_writer=log_writer)
    producer = ActorBatchProducer(actor_pool=pool, queue=queue, control_plane=control)

    buffer_cfg = PrioritizedLMDBConfig(path=replay_dir, stage="stress", map_size=1 << 28)
    buffer = PrioritizedLMDB(buffer_cfg)
    writer = ReplayWriter(queue=queue, buffer=buffer)
    learner = LearnerClient(
        buffer=buffer,
        control_plane=control,
        config=LearnerClientConfig(sample_batch_size=4, target_queue=config.queue_max),
    )

    total_batches = 0
    try:
        for step in range(config.iterations):
            produced = await producer.produce_once(per_actor=config.per_actor_batches)
            total_batches += produced
            await writer.flush_once()
            queue_depths.append(len(queue))
            learner.fetch_samples(4)
            simulated_gpu = 0.6 + 0.35 * math.sin(step / max(config.iterations, 1))
            util = min(0.99, simulated_gpu)
            learner.report_metrics(queue_depth=len(queue), gpu_utilization=util)
            learner_utils.append(util)
    finally:
        total_written = len(buffer)
        avg_queue = mean(queue_depths) if queue_depths else 0.0
        max_queue = max(queue_depths) if queue_depths else 0.0
        avg_gpu = mean(learner_utils) if learner_utils else 0.0
        buffer.close()
        pool.shutdown()
        ray.shutdown()

    summary = {
        "iterations": float(config.iterations),
        "batches_written": float(total_written),
        "total_batches": float(total_batches),
        "avg_queue_depth": avg_queue,
        "max_queue_depth": float(max_queue),
        "avg_gpu_util": avg_gpu,
    }

    log_writer.log_message(
        component="runtime_stress",
        metric="avg_queue_depth",
        value=avg_queue,
        iterations=str(config.iterations),
    )
    log_writer.log_message(
        component="runtime_stress",
        metric="max_queue_depth",
        value=float(max_queue),
    )
    log_writer.log_message(
        component="runtime_stress",
        metric="avg_gpu_util",
        value=avg_gpu,
    )
    log_writer.append_json("runtime_metrics.json", summary)

    global_metrics = config.log_dir / "runtime_metrics.json"
    global_metrics.parent.mkdir(parents=True, exist_ok=True)
    data = []
    if global_metrics.exists():
        import json

        data = json.loads(global_metrics.read_text(encoding="utf-8"))
    else:
        data = []
    import json

    data.append({"run_dir": str(run_dir), **summary})
    global_metrics.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return summary


def _parse_args() -> RuntimeStressConfig:
    parser = argparse.ArgumentParser(description="Run synthetic runtime stress harness")
    parser.add_argument("--actors", type=int, default=8)
    parser.add_argument("--tables-per-actor", type=int, default=4)
    parser.add_argument("--per-actor-batches", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--queue-max", type=int, default=2048)
    parser.add_argument("--replay-path", type=Path, default=Path("logs/runtime_stress/replay"))
    parser.add_argument("--log-dir", type=Path, default=Path("logs/runtime_stress"))
    parser.add_argument("--ray-num-cpus", type=int, default=None)
    parser.add_argument("--namespace", type=str, default="runtime-stress")
    args = parser.parse_args()
    return RuntimeStressConfig(
        actors=args.actors,
        tables_per_actor=args.tables_per_actor,
        per_actor_batches=args.per_actor_batches,
        iterations=args.iterations,
        queue_max=args.queue_max,
        replay_path=args.replay_path,
        log_dir=args.log_dir,
        namespace=args.namespace,
        ray_num_cpus=args.ray_num_cpus,
    )


def main() -> None:  # pragma: no cover - CLI entry
    config = _parse_args()
    asyncio.run(run_stress(config))


if __name__ == "__main__":  # pragma: no cover
    main()
