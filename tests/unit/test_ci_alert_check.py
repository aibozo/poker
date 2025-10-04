from __future__ import annotations

import json
from pathlib import Path

from tools.ci.check_bucket_alerts import _parse_alert_markdown, check_run_directory


def _write_events(path: Path, events: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")


def test_check_run_directory_pass(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    _write_events(events_path, [])
    alerts_path = tmp_path / "alerts.md"
    alerts_path.write_text("", encoding="utf-8")
    assert check_run_directory(tmp_path) == 0


def test_check_run_directory_fails_on_event(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    _write_events(
        events_path,
        [
            {
                "timestamp": "2025-01-01T00:00:00Z",
                "component": "evaluation",
                "metric": "bucket_util_alert",
                "value": 1.0,
                "tags": {"bucket_util_status": "low"},
            }
        ],
    )
    assert check_run_directory(tmp_path) == 1


def test_check_run_directory_fails_on_markdown(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    _write_events(events_path, [])
    alerts_path = tmp_path / "alerts.md"
    alerts_path.write_text("bucket_util_low", encoding="utf-8")
    assert check_run_directory(tmp_path) == 1


def test_parse_alert_markdown_detects_scheduler(tmp_path: Path) -> None:
    alerts_path = tmp_path / "alerts.md"
    alerts_path.write_text(
        "\n".join(
            [
                "### ALERT cpu_util_low — 2025-01-01T00:00:00Z",
                "- cpu_util_mean: 0.65",
                "### ALERT scheduler_throttle — 2025-01-01T00:00:00Z",
                "- throttle_events: 2",
            ]
        ),
        encoding="utf-8",
    )
    kinds = _parse_alert_markdown(alerts_path)
    assert {"cpu_util_low", "scheduler_throttle"}.issubset(kinds)
    tmp_events = tmp_path / "events.jsonl"
    _write_events(tmp_events, [])
    assert check_run_directory(tmp_path) == 1
