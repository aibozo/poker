from __future__ import annotations

from tools.logging import LogEvent, MarkdownEntry


def test_log_event_serialization_is_stable() -> None:
    event = LogEvent(
        timestamp="2025-03-17T12:34:56Z",
        component="runtime",
        metric="gpu_utilization",
        value=0.92,
        tags={"run_id": "test", "phase": "P2"},
    )
    payload = event.to_json()
    expected = (
        '{"component": "runtime", "metric": "gpu_utilization", "tags": '
        '{"phase": "P2", "run_id": "test"}, "timestamp": "2025-03-17T12:34:56Z", '
        '"value": 0.92}'
    )
    assert payload == expected


def test_markdown_entry_renders_lines() -> None:
    entry = MarkdownEntry(
        timestamp="2025-03-17T12:34:56Z",
        phase="P2",
        task="runtime_scaffold",
        summary="Initialized actor handles",
        code_refs=["src/infra/runtime/actors.py"],
        tests=["just unit"],
        metrics={"gpu_utilization": "n/a"},
        status="in-progress",
        next_steps=["wire backpressure"],
    )
    rendered = entry.to_markdown()
    assert "## 2025-03-17T12:34:56Z — P2/runtime_scaffold" in rendered
    assert "- Status: in-progress" in rendered
    assert "- Next: wire backpressure" in rendered
