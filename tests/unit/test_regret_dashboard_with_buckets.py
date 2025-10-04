from __future__ import annotations

import json
from pathlib import Path

from tools.reporting.regret_dashboard import build_dashboard


def test_dashboard_includes_street_bucket_counts(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    events = [
        {
            "timestamp": "2025-01-01T00:00:00Z",
            "component": "evaluation",
            "metric": "exploitability",
            "value": 0.5,
            "tags": {
                "iteration": "10",
                "street_bucket_counts": json.dumps({"flop": 24, "turn": 20, "river": 15}),
                "street_mix": json.dumps({"flop": 18, "turn": 4}),
            },
        },
        {
            "timestamp": "2025-01-01T00:00:01Z",
            "component": "trainer",
            "metric": "iteration_loss",
            "value": 1.23,
            "tags": {"iteration": "10"},
        },
    ]
    events_path.write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )

    output_dir = tmp_path / "out"
    build_dashboard(events_path, output_dir)

    csv_path = output_dir / "regret_metrics.csv"
    md_path = output_dir / "regret_summary.md"
    overview_path = output_dir / "regret_overview.md"
    assert csv_path.exists()
    assert md_path.exists()
    assert overview_path.exists()

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "street_bucket_flop" in csv_text
    assert "street_mix_flop" in csv_text
    assert "18" in csv_text
    assert "street_util_flop" in csv_text

    md_text = md_path.read_text(encoding="utf-8")
    assert "flop:24" in md_text
    assert "flop:0.75" in md_text

    overview_text = overview_path.read_text(encoding="utf-8")
    assert "Street bucket counts" in overview_text
    assert "Street utilization" in overview_text
