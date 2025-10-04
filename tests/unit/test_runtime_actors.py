from __future__ import annotations

import pytest
import ray

from env.observers import PRIVATE_OBSERVATION_SPEC, PUBLIC_OBSERVATION_SPEC
from infra.runtime.actors import ActorConfig, ActorPool, RayClusterConfig, ensure_ray_initialized
from models.advantage import AdvantageNetworkConfig


@pytest.fixture(scope="module", autouse=True)
def ray_cluster() -> None:
    ensure_ray_initialized(
        RayClusterConfig(local_mode=True, num_cpus=4, namespace="test_runtime_actors")
    )
    yield
    ray.shutdown()


def test_actor_pool_collects_metrics_and_batches() -> None:
    pool = ActorPool(
        actor_config=ActorConfig(num_envs=2, vectorized_tables=2, cpu_affinity=False, seed=17),
        num_actors=2,
    )

    metrics = pool.collect_metrics()
    assert len(metrics) == 2
    actor_ids = set(pool.actor_ids)
    for metric in metrics:
        assert metric.actor_id in actor_ids
        assert metric.num_env_steps >= 0

    batches = pool.fetch_batches(per_actor=2)
    assert len(batches) == 4
    batch_actor_ids = {batch.actor_id for batch in batches}
    assert batch_actor_ids.issubset(actor_ids)

    action_dim = AdvantageNetworkConfig().action_dim
    for batch in batches:
        payload = batch.payload
        assert "trajectories" in payload
        traj = payload["trajectories"][0]
        transitions = traj["transitions"]
        if not transitions:
            continue
        step = transitions[0]
        assert len(step["public_observation"]) == PUBLIC_OBSERVATION_SPEC.size
        assert len(step["private_observation"]) == PRIVATE_OBSERVATION_SPEC.size
        assert len(step["advantage_vector"]) == action_dim
        assert len(step["legal_action_mask"]) == action_dim
        assert len(step["policy_probabilities"]) == action_dim
        assert isinstance(step["value_target"], float)
        assert step["legal_actions"]
        assert isinstance(step["action_index"], int)
        assert "expected_value" in step["taken_action"]
        total_prob = sum(step["policy_probabilities"])
        assert 0.0 < total_prob <= 1.0

    pool.shutdown()
