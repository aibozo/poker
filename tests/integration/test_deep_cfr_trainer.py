from __future__ import annotations

from pathlib import Path

import pytest

ray = pytest.importorskip("ray")  # noqa: F401 - ensure Ray is installed for the trainer run

from training.loops.deep_cfr import (  # noqa: E402 - import after Ray check
    ActorLoopOptions,
    DeepCFROptions,
    DeepCFRTrainer,
    LearnerOptions,
    LoggingOptions,
    RayOptions,
    ReplayOptions,
)


def test_deep_cfr_trainer_runs(tmp_path: Path) -> None:
    options = DeepCFROptions(
        iterations=1,
        traversals_per_iteration=2,
        mini_batch_size=32,
        actor=ActorLoopOptions(
            num_actors=1,
            num_envs=1,
            vectorized_tables=1,
            per_actor_batches=1,
            cpu_affinity=False,
            seed=11,
        ),
        ray=RayOptions(local_mode=True, num_cpus=2, namespace="test-deep-cfr"),
        replay=ReplayOptions(
            path=tmp_path / "replay",
            queue_max=64,
            map_size=1 << 26,
            stage="test_deep_cfr",
        ),
        learner=LearnerOptions(
            device="cpu",
            sample_batch_size=8,
            learning_rate=3e-4,
            max_grad_norm=5.0,
            gradient_steps_per_iteration=2,
        ),
        logging=LoggingOptions(code_refs=(), next_steps=()),
    )

    trainer = DeepCFRTrainer(options)
    log_dir = tmp_path / "run"
    result = trainer.run(log_dir=log_dir, run_id="test")

    assert result["iterations"] == 1
    assert Path(log_dir, "events.jsonl").exists()
    assert Path(log_dir, "training_log.md").exists()

    ray.shutdown()
