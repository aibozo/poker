from __future__ import annotations

from pathlib import Path

import pytest

from infra.buffers import PrioritizedLMDB, PrioritizedLMDBConfig, PrioritizedSample
from infra.runtime.state import TrajectoryBatch


@pytest.fixture()
def batches() -> list[TrajectoryBatch]:
    payload = {"rewards": [1.0, 0.5]}
    return [
        TrajectoryBatch(
            actor_id="actor-0", batch_id="b0", num_steps=64, timestamp=1.0, payload=payload
        ),
        TrajectoryBatch(
            actor_id="actor-1", batch_id="b1", num_steps=32, timestamp=2.0, payload=payload
        ),
        TrajectoryBatch(
            actor_id="actor-2", batch_id="b2", num_steps=16, timestamp=3.0, payload=payload
        ),
    ]


def test_prioritized_lmdb_append_and_sample(tmp_path: Path, batches: list[TrajectoryBatch]) -> None:
    cfg = PrioritizedLMDBConfig(path=tmp_path / "shard", stage="preflop", map_size=1 << 20)
    with PrioritizedLMDB(cfg) as buffer:
        buffer.append(batches, priorities=[0.5, 1.5, 0.2])
        assert len(buffer) == 3
        samples = buffer.sample(2)

    assert [sample.key for sample in samples] == [
        "preflop:0000000000000001",
        "preflop:0000000000000000",
    ]
    assert samples[0].priority == pytest.approx(1.5)
    assert samples[0].batch.batch_id == "b1"


def test_prioritized_lmdb_persistence(tmp_path: Path, batches: list[TrajectoryBatch]) -> None:
    cfg = PrioritizedLMDBConfig(path=tmp_path / "shard", stage="turn", map_size=1 << 20)
    buffer = PrioritizedLMDB(cfg)
    buffer.append(batches[:2], priorities=[0.4, 0.9])
    buffer.close()

    buffer_reloaded = PrioritizedLMDB(cfg)
    samples = buffer_reloaded.sample(10)
    buffer_reloaded.close()

    assert isinstance(samples[0], PrioritizedSample)
    assert samples[0].priority == pytest.approx(0.9)
    assert samples[0].batch.batch_id == "b1"
    assert len(samples) == 2
