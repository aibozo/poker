from __future__ import annotations

from pathlib import Path

from infra.buffers import PrioritizedLMDB, PrioritizedLMDBConfig
from infra.control.controller import ControlPlane
from infra.runtime import LearnerClient, LearnerClientConfig
from infra.runtime.state import TrajectoryBatch
from tools.logging import LogWriter


def test_learner_client_fetch_and_report(tmp_path: Path) -> None:
    cfg = PrioritizedLMDBConfig(path=tmp_path / "shard", stage="river", map_size=1 << 20)
    buffer = PrioritizedLMDB(cfg)
    batch = TrajectoryBatch(
        actor_id="actor-1", batch_id="batch-1", num_steps=128, timestamp=1.0, payload={}
    )
    buffer.append([batch], priorities=[2.5])

    control = ControlPlane(log_writer=LogWriter.from_run_directory(tmp_path / "run"))
    client = LearnerClient(
        buffer=buffer,
        control_plane=control,
        config=LearnerClientConfig(sample_batch_size=1, target_queue=512),
    )

    samples = client.fetch_samples()
    assert len(samples) == 1
    assert samples[0].batch.batch_id == "batch-1"

    client.report_metrics(gpu_utilization=0.87, queue_depth=256)
    metrics = control.learner_metrics
    assert metrics is not None
    assert metrics.gpu_utilization == 0.87
    assert metrics.queue_depth == 256
    assert metrics.target_queue == 512

    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert '"component": "learner"' in events

    buffer.close()
