from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

try:
    import ray  # type: ignore
except ImportError:  # pragma: no cover
    ray = None

from tools.validation.runtime_stress import RuntimeStressConfig, run_stress


@pytest.mark.skipif(ray is None, reason="Ray not installed")
@pytest.mark.asyncio
async def test_runtime_stress_smoke(tmp_path: Path) -> None:
    config = RuntimeStressConfig(
        actors=1,
        tables_per_actor=1,
        per_actor_batches=1,
        iterations=1,
        queue_max=16,
        replay_path=tmp_path / "replay",
        log_dir=tmp_path / "logs",
        namespace="test-runtime-stress",
        ray_num_cpus=2,
    )
    summary = await asyncio.wait_for(run_stress(config), timeout=30.0)
    assert summary["iterations"] == pytest.approx(1.0)
    assert summary["batches_written"] >= 0.0
    metrics_root = config.log_dir
    metrics_file = metrics_root / "runtime_metrics.json"
    log_data = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert log_data
    assert "avg_queue_depth" in log_data[-1]
    assert "avg_gpu_util" in log_data[-1]
    assert summary["avg_gpu_util"] >= 0.0
