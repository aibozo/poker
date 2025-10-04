"""Deep CFR trainer orchestrating actor-learner loops and logging."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from infra.buffers.prioritized_lmdb import PrioritizedLMDB, PrioritizedLMDBConfig
from infra.control.controller import ControlPlane, ControlState
from infra.runtime import (
    ActorBatchProducer,
    ActorConfig,
    ActorPool,
    LearnerClient,
    LearnerClientConfig,
    RayClusterConfig,
    ReplayWriter,
    TrainingStepMetrics,
    TrajectoryQueue,
)
from models.advantage import AdvantageNetworkConfig
from models.value import ValueNetworkConfig
from tools.logging import LogWriter, MarkdownEntry


@dataclass(frozen=True)
class RayOptions:
    local_mode: bool = True
    num_cpus: int | None = None
    namespace: str = "deep-cfr"
    log_to_driver: bool = False


@dataclass(frozen=True)
class ReplayOptions:
    path: Path = Path("tmp_replay/deep_cfr")
    queue_max: int = 512
    map_size: int = 1 << 29  # 512 MiB
    stage: str = "deep_cfr"
    per_run_subdir: bool = True


@dataclass(frozen=True)
class LearnerOptions:
    device: str = "cpu"
    sample_batch_size: int = 32
    learning_rate: float = 3e-4
    advantage_learning_rate: float | None = None
    value_learning_rate: float | None = None
    max_grad_norm: float = 5.0
    gradient_steps_per_iteration: int | None = None
    learning_rate_decay: float | None = None
    advantage_network: AdvantageNetworkConfig = field(default_factory=AdvantageNetworkConfig)
    value_network: ValueNetworkConfig = field(default_factory=ValueNetworkConfig)


@dataclass(frozen=True)
class ActorLoopOptions:
    num_actors: int = 1
    num_envs: int = 1
    vectorized_tables: int = 1
    per_actor_batches: int = 1
    cpu_affinity: bool = False
    niceness: int | None = None
    seed: int = 0
    traverser_max_depth: int = 2


@dataclass(frozen=True)
class LoggingOptions:
    code_refs: Sequence[str] = field(default_factory=tuple)
    next_steps: Sequence[str] = field(default_factory=tuple)


@dataclass(frozen=True)
class CurriculumGates:
    """Thresholds that must be satisfied before scaling Deep CFR iterations."""

    max_mean_abs_regret: float | None = None
    min_policy_entropy: float | None = None


@dataclass(frozen=True)
class DeepCFROptions:
    iterations: int
    traversals_per_iteration: int
    mini_batch_size: int
    actor: ActorLoopOptions = field(default_factory=ActorLoopOptions)
    ray: RayOptions = field(default_factory=RayOptions)
    replay: ReplayOptions = field(default_factory=ReplayOptions)
    learner: LearnerOptions = field(default_factory=LearnerOptions)
    logging: LoggingOptions = field(default_factory=LoggingOptions)
    curriculum_gates: CurriculumGates = field(default_factory=CurriculumGates)


class DeepCFRTrainer:
    """Runs a Deep CFR training session using the async runtime stack."""

    def __init__(self, options: DeepCFROptions) -> None:
        self._options = options

    async def _produce_batches(
        self,
        producer: ActorBatchProducer,
        writer: ReplayWriter,
        *,
        traversals: int,
        per_actor: int,
    ) -> int:
        produced = 0
        for _ in range(traversals):
            produced += await producer.produce_once(per_actor=per_actor)
            await writer.flush_once()
        return produced

    def run(self, *, log_dir: Path, run_id: str) -> dict[str, Any]:
        options = self._options
        log_writer = LogWriter.from_run_directory(log_dir)

        replay_root = options.replay.path
        replay_root.mkdir(parents=True, exist_ok=True)
        replay_token = log_dir.name if options.replay.per_run_subdir else None
        if options.replay.per_run_subdir:
            legacy_files = [
                replay_root / "data.mdb",
                replay_root / "lock.mdb",
            ]
            existing_files = [path for path in legacy_files if path.exists()]
            if existing_files:
                timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                archive_dir = replay_root / f"legacy_root_{timestamp}"
                suffix = 1
                while archive_dir.exists():
                    archive_dir = replay_root / f"legacy_root_{timestamp}_{suffix}"
                    suffix += 1
                archive_dir.mkdir(parents=True, exist_ok=False)
                for legacy_file in existing_files:
                    shutil.move(str(legacy_file), archive_dir / legacy_file.name)
                log_writer.log_message(
                    component="trainer",
                    metric="replay_archive",
                    value=1.0,
                    legacy_path="root",
                    archived_path=str(archive_dir),
                )
            legacy_dir = replay_root / run_id
            if (
                legacy_dir.exists()
                and legacy_dir.is_dir()
                and replay_token is not None
                and legacy_dir.name != replay_token
            ):
                timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
                base_name = f"legacy_{legacy_dir.name}_{timestamp}"
                archive_path = replay_root / base_name
                suffix = 1
                while archive_path.exists():
                    archive_path = replay_root / f"{base_name}_{suffix}"
                    suffix += 1
                shutil.move(str(legacy_dir), archive_path)
                log_writer.log_message(
                    component="trainer",
                    metric="replay_archive",
                    value=1.0,
                    legacy_path=str(legacy_dir),
                    archived_path=str(archive_path),
                )
        replay_path = replay_root / replay_token if replay_token else replay_root
        replay_path.mkdir(parents=True, exist_ok=True)

        control = ControlPlane(state=ControlState(run_id=run_id), log_writer=log_writer)

        buffer_cfg = PrioritizedLMDBConfig(
            path=replay_path,
            stage=options.replay.stage,
            map_size=options.replay.map_size,
        )
        buffer = PrioritizedLMDB(buffer_cfg)

        queue = TrajectoryQueue(maxsize=options.replay.queue_max)
        cluster_cfg = RayClusterConfig(
            local_mode=options.ray.local_mode,
            num_cpus=options.ray.num_cpus,
            namespace=options.ray.namespace,
            log_to_driver=options.ray.log_to_driver,
        )

        actor_cfg = ActorConfig(
            num_envs=options.actor.num_envs,
            vectorized_tables=options.actor.vectorized_tables,
            cpu_affinity=options.actor.cpu_affinity,
            niceness=options.actor.niceness,
            seed=options.actor.seed,
            max_traversal_depth=options.actor.traverser_max_depth,
        )

        learner_cfg = LearnerClientConfig(
            sample_batch_size=options.learner.sample_batch_size,
            target_queue=options.replay.queue_max,
            learning_rate=options.learner.learning_rate,
            advantage_learning_rate=options.learner.advantage_learning_rate,
            value_learning_rate=options.learner.value_learning_rate,
            max_grad_norm=options.learner.max_grad_norm,
            device=options.learner.device,
            learning_rate_decay=options.learner.learning_rate_decay,
            advantage_network=options.learner.advantage_network,
            value_network=options.learner.value_network,
        )

        pool = ActorPool(
            actor_config=actor_cfg,
            num_actors=options.actor.num_actors,
            cluster_config=cluster_cfg,
        )
        producer = ActorBatchProducer(actor_pool=pool, queue=queue, control_plane=control)
        writer = ReplayWriter(queue=queue, buffer=buffer)
        learner = LearnerClient(buffer=buffer, control_plane=control, config=learner_cfg)

        total_batches = 0
        all_step_metrics: list[TrainingStepMetrics] = []
        gate_results: list[bool] = []

        try:
            for iteration in range(options.iterations):
                produced = asyncio.run(
                    self._produce_batches(
                        producer,
                        writer,
                        traversals=options.traversals_per_iteration,
                        per_actor=options.actor.per_actor_batches,
                    )
                )
                total_batches += produced

                queue_depth = len(queue)
                learner.report_metrics(queue_depth=queue_depth)

                gradient_steps = options.learner.gradient_steps_per_iteration
                if gradient_steps is None:
                    gradient_steps = max(
                        1,
                        options.mini_batch_size // max(1, learner_cfg.sample_batch_size),
                    )

                iteration_step_metrics: list[TrainingStepMetrics] = []
                for _ in range(gradient_steps):
                    samples = learner.fetch_samples(learner_cfg.sample_batch_size)
                    metrics = learner.train_step(samples)
                    iteration_step_metrics.append(metrics)
                    all_step_metrics.append(metrics)

                iteration_summary = self._aggregate_step_metrics(iteration_step_metrics)
                gate_passed, gate_tags = self._evaluate_curriculum(iteration_summary)
                gate_results.append(gate_passed)

                log_writer.log_message(
                    component="trainer",
                    metric="iteration_loss",
                    value=iteration_summary["mean_total_loss"],
                    iteration=str(iteration),
                    produced_batches=str(produced),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="queue_depth",
                    value=float(queue_depth),
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_abs_residual",
                    value=iteration_summary["mean_abs_residual"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_target_regret",
                    value=iteration_summary["mean_target_regret"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="predicted_policy_entropy",
                    value=iteration_summary["predicted_policy_entropy"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="target_policy_entropy",
                    value=iteration_summary["target_policy_entropy"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_advantage_loss",
                    value=iteration_summary["mean_advantage_loss"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_value_loss",
                    value=iteration_summary["mean_value_loss"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_adv_gradient_norm",
                    value=iteration_summary["mean_adv_gradient_norm"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_value_gradient_norm",
                    value=iteration_summary["mean_value_gradient_norm"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_preprocess_ms",
                    value=iteration_summary["mean_preprocess_ms"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_forward_ms",
                    value=iteration_summary["mean_forward_ms"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_backward_ms",
                    value=iteration_summary["mean_backward_ms"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_optimizer_ms",
                    value=iteration_summary["mean_optimizer_ms"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="mean_max_cuda_memory_mb",
                    value=iteration_summary["mean_max_cuda_memory_mb"],
                    iteration=str(iteration),
                )
                log_writer.log_message(
                    component="trainer",
                    metric="curriculum_gate",
                    value=1.0 if gate_passed else 0.0,
                    iteration=str(iteration),
                    **gate_tags,
                )

                learner.apply_lr_decay()
        finally:
            buffer.close()
            pool.shutdown()
            try:  # pragma: no cover - defensive cleanup
                import ray

                if ray.is_initialized():
                    ray.shutdown()
            except ImportError:
                pass

        summary = self._aggregate_step_metrics(all_step_metrics)
        avg_loss = summary["mean_total_loss"]
        overall_gate_passed = all(gate_results) if gate_results else True
        summary_metrics = {
            "mean_total_loss": avg_loss,
            "mean_abs_residual": summary["mean_abs_residual"],
            "mean_target_regret": summary["mean_target_regret"],
            "predicted_policy_entropy": summary["predicted_policy_entropy"],
            "target_policy_entropy": summary["target_policy_entropy"],
            "mean_advantage_loss": summary["mean_advantage_loss"],
            "mean_value_loss": summary["mean_value_loss"],
            "mean_adv_gradient_norm": summary["mean_adv_gradient_norm"],
            "mean_value_gradient_norm": summary["mean_value_gradient_norm"],
            "mean_preprocess_ms": summary["mean_preprocess_ms"],
            "mean_forward_ms": summary["mean_forward_ms"],
            "mean_backward_ms": summary["mean_backward_ms"],
            "mean_optimizer_ms": summary["mean_optimizer_ms"],
            "mean_max_cuda_memory_mb": summary["mean_max_cuda_memory_mb"],
            "gate_passed": overall_gate_passed,
            "iterations": options.iterations,
            "batches": total_batches,
        }

        log_writer.log_message(
            component="trainer",
            metric="avg_loss",
            value=avg_loss,
            iterations=str(options.iterations),
            total_batches=str(total_batches),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_abs_residual",
            value=summary["mean_abs_residual"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_target_regret",
            value=summary["mean_target_regret"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="predicted_policy_entropy",
            value=summary["predicted_policy_entropy"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="target_policy_entropy",
            value=summary["target_policy_entropy"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_advantage_loss",
            value=summary["mean_advantage_loss"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_value_loss",
            value=summary["mean_value_loss"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_adv_gradient_norm",
            value=summary["mean_adv_gradient_norm"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_value_gradient_norm",
            value=summary["mean_value_gradient_norm"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_preprocess_ms",
            value=summary["mean_preprocess_ms"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_forward_ms",
            value=summary["mean_forward_ms"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_backward_ms",
            value=summary["mean_backward_ms"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_optimizer_ms",
            value=summary["mean_optimizer_ms"],
            iterations=str(options.iterations),
        )
        log_writer.log_message(
            component="trainer",
            metric="mean_max_cuda_memory_mb",
            value=summary["mean_max_cuda_memory_mb"],
            iterations=str(options.iterations),
        )

        gate_status_text = "pass" if overall_gate_passed else "fail"
        log_writer.log_message(
            component="trainer",
            metric="curriculum_gate",
            value=1.0 if overall_gate_passed else 0.0,
            gate_status=gate_status_text,
        )

        status = "complete" if overall_gate_passed else "blocked"
        entry = MarkdownEntry(
            timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            phase="P3",
            task="deep_cfr",
            summary=(
                f"Completed {options.iterations} Deep CFR iterations with Monte Carlo advantages;"
                f" mean_loss={avg_loss:.4f}, residual_regret={summary['mean_abs_residual']:.4f},"
                f" adv_grad={summary['mean_adv_gradient_norm']:.4f} ({gate_status_text})."
            ),
            code_refs=options.logging.code_refs,
            tests=("uv run pytest tests/integration/test_runtime_load.py",),
            metrics=summary_metrics,
            status=status,
            next_steps=options.logging.next_steps,
        )
        log_writer.append_entry(entry)
        return summary_metrics

    @staticmethod
    def _aggregate_step_metrics(
        metrics: Sequence[TrainingStepMetrics],
    ) -> dict[str, float]:
        if not metrics:
            return {
                "mean_total_loss": 0.0,
                "mean_advantage_loss": 0.0,
                "mean_value_loss": 0.0,
                "mean_abs_residual": 0.0,
                "mean_target_regret": 0.0,
                "predicted_policy_entropy": 0.0,
                "target_policy_entropy": 0.0,
                "mean_adv_gradient_norm": 0.0,
                "mean_value_gradient_norm": 0.0,
                "mean_preprocess_ms": 0.0,
                "mean_forward_ms": 0.0,
                "mean_backward_ms": 0.0,
                "mean_optimizer_ms": 0.0,
                "mean_max_cuda_memory_mb": 0.0,
            }
        count = len(metrics)
        return {
            "mean_total_loss": sum(m.total_loss for m in metrics) / count,
            "mean_advantage_loss": sum(m.advantage_loss for m in metrics) / count,
            "mean_value_loss": sum(m.value_loss for m in metrics) / count,
            "mean_abs_residual": sum(m.mean_abs_residual for m in metrics) / count,
            "mean_target_regret": sum(m.mean_target_regret for m in metrics) / count,
            "predicted_policy_entropy": sum(m.predicted_policy_entropy for m in metrics) / count,
            "target_policy_entropy": sum(m.target_policy_entropy for m in metrics) / count,
            "mean_adv_gradient_norm": sum(m.adv_gradient_norm for m in metrics) / count,
            "mean_value_gradient_norm": sum(m.value_gradient_norm for m in metrics) / count,
            "mean_preprocess_ms": sum(m.preprocess_time_ms for m in metrics) / count,
            "mean_forward_ms": sum(m.forward_time_ms for m in metrics) / count,
            "mean_backward_ms": sum(m.backward_time_ms for m in metrics) / count,
            "mean_optimizer_ms": sum(m.optimizer_time_ms for m in metrics) / count,
            "mean_max_cuda_memory_mb": sum(m.max_cuda_memory_mb for m in metrics) / count,
        }

    def _evaluate_curriculum(self, summary: dict[str, float]) -> tuple[bool, dict[str, str]]:
        gates = self._options.curriculum_gates
        passed = True
        tags: dict[str, str] = {
            "mean_abs_residual": f"{summary['mean_abs_residual']:.6f}",
            "mean_target_regret": f"{summary['mean_target_regret']:.6f}",
            "predicted_policy_entropy": f"{summary['predicted_policy_entropy']:.6f}",
            "target_policy_entropy": f"{summary['target_policy_entropy']:.6f}",
        }
        if gates.max_mean_abs_regret is not None:
            tags["max_mean_abs_regret"] = f"{gates.max_mean_abs_regret:.6f}"
            if summary["mean_abs_residual"] > gates.max_mean_abs_regret:
                passed = False
        if gates.min_policy_entropy is not None:
            tags["min_policy_entropy"] = f"{gates.min_policy_entropy:.6f}"
            if summary["predicted_policy_entropy"] < gates.min_policy_entropy:
                passed = False
        return passed, tags


__all__ = [
    "DeepCFROptions",
    "DeepCFRTrainer",
    "ActorLoopOptions",
    "ReplayOptions",
    "LearnerOptions",
    "RayOptions",
    "LoggingOptions",
    "CurriculumGates",
]
