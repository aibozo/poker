from __future__ import annotations

from pathlib import Path

from tools.logging import LogEvent, LogWriter, MarkdownEntry


def test_log_writer_appends_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "logs" / "test_run"
    writer = LogWriter.from_run_directory(run_dir)

    event = LogEvent(
        timestamp="2025-03-17T12:00:00Z",
        component="control",
        metric="state",
        value=1.0,
        tags={"action": "pause"},
    )
    writer.log_event(event)

    entry = MarkdownEntry(
        timestamp="2025-03-17T12:00:00Z",
        phase="P0",
        task="setup",
        summary="Initialized logging",
        code_refs=["src/tools/logging/writer.py"],
        tests=["just ci"],
        metrics={},
        status="complete",
        next_steps=[],
    )
    writer.append_entry(entry)

    events_text = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    markdown_text = (run_dir / "training_log.md").read_text(encoding="utf-8")

    assert event.to_json() in events_text
    assert "Initialized logging" in markdown_text
