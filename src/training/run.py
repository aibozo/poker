"""Hydra entrypoint for launching Deep CFR training jobs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from training.loops.deep_cfr import (
    ActorLoopOptions,
    CurriculumGates,
    DeepCFROptions,
    DeepCFRTrainer,
    LearnerOptions,
    LoggingOptions,
    RayOptions,
    ReplayOptions,
)


@dataclass
class RunContext:
    config: DictConfig


def _options_from_cfg(cfg: DictConfig) -> DeepCFROptions:
    training_cfg = cfg.training
    actor_cfg = training_cfg.actor
    ray_cfg = training_cfg.ray
    replay_cfg = training_cfg.replay
    learner_cfg = training_cfg.learner
    logging_cfg = training_cfg.get("logging", {})
    gate_cfg = training_cfg.get("curriculum_gates", {})

    actor = ActorLoopOptions(
        num_actors=int(actor_cfg.num_actors),
        num_envs=int(actor_cfg.num_envs),
        vectorized_tables=int(actor_cfg.vectorized_tables),
        per_actor_batches=int(actor_cfg.per_actor_batches),
        cpu_affinity=bool(actor_cfg.cpu_affinity),
        niceness=actor_cfg.niceness if actor_cfg.niceness is not None else None,
        seed=int(actor_cfg.seed),
        traverser_max_depth=int(
            actor_cfg.get("traverser_max_depth", ActorLoopOptions().traverser_max_depth)
        ),
    )

    ray = RayOptions(
        local_mode=bool(ray_cfg.local_mode),
        num_cpus=ray_cfg.num_cpus if ray_cfg.num_cpus is not None else None,
        namespace=str(ray_cfg.namespace),
        log_to_driver=bool(ray_cfg.get("log_to_driver", False)),
    )

    replay_defaults = ReplayOptions()
    replay = ReplayOptions(
        path=Path(to_absolute_path(str(replay_cfg.path))),
        queue_max=int(replay_cfg.queue_max),
        map_size=int(replay_cfg.get("map_size", replay_defaults.map_size)),
        stage=str(replay_cfg.get("stage", replay_defaults.stage)),
        per_run_subdir=bool(replay_cfg.get("per_run_subdir", replay_defaults.per_run_subdir)),
    )

    learner = LearnerOptions(
        device=str(learner_cfg.device),
        sample_batch_size=int(learner_cfg.sample_batch_size),
        learning_rate=float(learner_cfg.learning_rate),
        advantage_learning_rate=(
            float(learner_cfg.advantage_learning_rate)
            if learner_cfg.advantage_learning_rate is not None
            else None
        ),
        value_learning_rate=(
            float(learner_cfg.value_learning_rate)
            if learner_cfg.value_learning_rate is not None
            else None
        ),
        max_grad_norm=float(learner_cfg.max_grad_norm),
        gradient_steps_per_iteration=(
            int(learner_cfg.gradient_steps_per_iteration)
            if learner_cfg.gradient_steps_per_iteration is not None
            else None
        ),
        learning_rate_decay=(
            float(learner_cfg.learning_rate_decay)
            if getattr(learner_cfg, "learning_rate_decay", None) is not None
            else None
        ),
        advantage_network=learner_cfg.get("advantage_network", LearnerOptions().advantage_network),
        value_network=learner_cfg.get("value_network", LearnerOptions().value_network),
    )

    logging = LoggingOptions(
        code_refs=tuple(logging_cfg.get("code_refs", [])),
        next_steps=tuple(logging_cfg.get("next_steps", [])),
    )

    curriculum_gates = CurriculumGates(
        max_mean_abs_regret=(
            float(gate_cfg.max_mean_abs_regret)
            if getattr(gate_cfg, "max_mean_abs_regret", None) is not None
            else None
        ),
        min_policy_entropy=(
            float(gate_cfg.min_policy_entropy)
            if getattr(gate_cfg, "min_policy_entropy", None) is not None
            else None
        ),
    )

    return DeepCFROptions(
        iterations=int(training_cfg.iterations),
        traversals_per_iteration=int(training_cfg.traversals_per_iteration),
        mini_batch_size=int(training_cfg.mini_batch_size),
        actor=actor,
        ray=ray,
        replay=replay,
        learner=learner,
        logging=logging,
        curriculum_gates=curriculum_gates,
    )


def _build_trainer(cfg: DictConfig) -> DeepCFRTrainer:
    options = _options_from_cfg(cfg)
    return DeepCFRTrainer(options=options)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    OmegaConf.set_struct(cfg, False)
    trainer = _build_trainer(cfg)
    log_dir = Path(to_absolute_path(cfg.log_dir))
    log_dir.mkdir(parents=True, exist_ok=True)
    trainer.run(log_dir=log_dir, run_id=str(cfg.run_id))


if __name__ == "__main__":  # pragma: no cover
    main()
