from __future__ import annotations

import json
from pathlib import Path

from tools.reporting.regret_dashboard import build_dashboard


def test_build_dashboard(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    rows = [
        {
            "timestamp": "2025-01-01T00:00:00Z",
            "component": "trainer",
            "metric": "iteration_loss",
            "value": 10.0,
            "tags": {"iteration": "0", "produced_batches": "1"},
        },
        {
            "timestamp": "2025-01-01T00:00:01Z",
            "component": "trainer",
            "metric": "mean_abs_residual",
            "value": 2.0,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_target_regret",
            "value": 3.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "predicted_policy_entropy",
            "value": 0.4,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "target_policy_entropy",
            "value": 0.4,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_advantage_loss",
            "value": 5.0,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_value_loss",
            "value": 3.0,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_adv_gradient_norm",
            "value": 1.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_value_gradient_norm",
            "value": 1.2,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_preprocess_ms",
            "value": 0.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_forward_ms",
            "value": 1.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_backward_ms",
            "value": 2.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_optimizer_ms",
            "value": 3.5,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:02Z",
            "component": "trainer",
            "metric": "mean_max_cuda_memory_mb",
            "value": 4096.0,
            "tags": {"iteration": "0"},
        },
        {
            "timestamp": "2025-01-01T00:00:03Z",
            "component": "trainer",
            "metric": "curriculum_gate",
            "value": 0.0,
            "tags": {
                "iteration": "0",
                "max_mean_abs_regret": "1.500000",
                "min_policy_entropy": "0.050000",
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    out_dir = tmp_path / "dashboard"
    events_out = out_dir / "curriculum_events.jsonl"
    build_dashboard(events_path, out_dir, events_out=events_out)

    csv_path = out_dir / "regret_metrics.csv"
    md_path = out_dir / "regret_summary.md"
    assert csv_path.exists()
    assert md_path.exists()

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "mean_max_cuda_memory_mb" in csv_text
    assert ",fail" in csv_text

    md_text = md_path.read_text(encoding="utf-8")
    assert "| 0 |" in md_text
    assert "fail" in md_text

    events_text = events_out.read_text(encoding="utf-8")
    assert '"metric": "mean_abs_residual"' in events_text
    assert '"metric": "mean_adv_gradient_norm"' in events_text
    assert '"metric": "mean_max_cuda_memory_mb"' in events_text
