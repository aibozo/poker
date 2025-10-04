from __future__ import annotations

from pathlib import Path

import pytest

from env.observers import PRIVATE_OBSERVATION_SPEC, PUBLIC_OBSERVATION_SPEC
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


@pytest.fixture(scope="module", autouse=True)
def ray_cluster() -> None:
    ensure_ray_initialized(
        RayClusterConfig(local_mode=True, num_cpus=4, namespace="test_runtime_pipeline")
    )
    yield
    import ray

    ray.shutdown()


@pytest.mark.asyncio
async def test_actor_batches_ingested_into_replay(tmp_path: Path) -> None:
    pool = ActorPool(
        actor_config=ActorConfig(num_envs=2, vectorized_tables=2, cpu_affinity=False, seed=7),
        num_actors=2,
    )
    queue = TrajectoryQueue(maxsize=8)
    control = ControlPlane(log_writer=LogWriter.from_run_directory(tmp_path / "run"))
    producer = ActorBatchProducer(actor_pool=pool, queue=queue, control_plane=control)
    buffer_cfg = PrioritizedLMDBConfig(path=tmp_path / "replay", stage="preflop", map_size=1 << 24)
    buffer = PrioritizedLMDB(buffer_cfg)
    writer = ReplayWriter(queue=queue, buffer=buffer)
    learner = LearnerClient(
        buffer=buffer,
        control_plane=control,
        config=LearnerClientConfig(sample_batch_size=4),
    )

    try:
        produced = await producer.produce_once(per_actor=1)
        assert produced > 0
        flushed = await writer.flush_once()
        assert flushed == produced
        assert len(buffer) == produced
        samples = learner.fetch_samples(4)
        if samples:
            metrics = learner.train_step(samples)
            assert metrics.total_loss >= 0.0
            first = samples[0].batch.payload["trajectories"][0]
            transitions = first["transitions"]
            if not transitions:
                return
            step = transitions[0]
            assert len(step["public_observation"]) == PUBLIC_OBSERVATION_SPEC.size
            assert len(step["private_observation"]) == PRIVATE_OBSERVATION_SPEC.size
            assert step["observation"] == step["public_observation"]
            action_dim = learner._config.advantage_network.action_dim
            assert len(step["advantage_vector"]) == action_dim
            assert len(step["legal_action_mask"]) == action_dim
            assert len(step["policy_probabilities"]) == action_dim
            assert isinstance(step["value_target"], float)
            assert step["legal_actions"], "legal_actions should not be empty"
            assert "taken_action" in step
            assert isinstance(step["action_index"], int)
            assert "expected_value" in step["taken_action"]
            assert any(prob > 0.0 for prob in step["policy_probabilities"])
            total_prob = sum(step["policy_probabilities"])
            assert 0.0 < total_prob <= 1.0
        assert queue.empty()
        assert control.actor_metrics_snapshot
    finally:
        buffer.close()
        pool.shutdown()
