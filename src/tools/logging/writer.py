"""Persistence helpers for structured logging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tools.logging.schema import LogEvent, MarkdownEntry


@dataclass
class LogWriter:
    """Utility for writing structured events and Markdown summaries."""

    run_dir: Path
    events_path: Path
    markdown_path: Path

    @classmethod
    def from_run_directory(cls, run_dir: Path) -> LogWriter:
        run_dir.mkdir(parents=True, exist_ok=True)
        events_path = run_dir / "events.jsonl"
        markdown_path = run_dir / "training_log.md"
        if not events_path.exists():
            events_path.touch()
        if not markdown_path.exists():
            markdown_path.touch()
        return cls(run_dir=run_dir, events_path=events_path, markdown_path=markdown_path)

    def log_event(self, event: LogEvent) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(event.to_json() + "\n")

    def append_entry(self, entry: MarkdownEntry) -> None:
        with self.markdown_path.open("a", encoding="utf-8") as handle:
            handle.write(entry.to_markdown() + "\n")

    def append_alert(self, alert: MarkdownEntry, *, filename: str = "alerts.md") -> None:
        target = self.run_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(alert.to_markdown() + "\n")

    def append_json(self, name: str, payload: dict) -> None:
        target = self.run_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
        existing.append(payload)
        target.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def log_message(self, component: str, metric: str, value: float, **tags: str) -> None:
        event = LogEvent(
            timestamp=datetime.utcnow().isoformat(timespec="seconds") + "Z",
            component=component,
            metric=metric,
            value=value,
            tags=tags,
        )
        self.log_event(event)


__all__ = ["LogWriter"]
