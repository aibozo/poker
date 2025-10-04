"""Schema helpers for structured logging."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(slots=True)
class LogEvent:
    """Structured event suitable for JSONL logging."""

    timestamp: str
    component: str
    metric: str
    value: float
    tags: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        payload = asdict(self)
        payload["tags"] = dict(self.tags)
        return json.dumps(payload, sort_keys=True)


@dataclass(slots=True)
class MarkdownEntry:
    """Markdown training-log entry generated per task update."""

    timestamp: str
    phase: str
    task: str
    summary: str
    code_refs: Iterable[str]
    tests: Iterable[str]
    metrics: Mapping[str, Any]
    status: str
    next_steps: Iterable[str]

    def to_markdown(self) -> str:
        lines = [f"## {self.timestamp} — {self.phase}/{self.task}"]
        lines.append(f"- Summary: {self.summary}")
        lines.append(f"- Code refs: {', '.join(self.code_refs) if self.code_refs else 'n/a'}")
        lines.append(f"- Tests: {', '.join(self.tests) if self.tests else 'n/a'}")
        if self.metrics:
            metric_pairs = ", ".join(f"{k}={v}" for k, v in self.metrics.items())
        else:
            metric_pairs = "n/a"
        lines.append(f"- Metrics: {metric_pairs}")
        lines.append(f"- Status: {self.status}")
        lines.append(f"- Next: {', '.join(self.next_steps) if self.next_steps else 'n/a'}")
        return "\n".join(lines)


@dataclass(slots=True)
class AlertEntry:
    """Markdown summary for alert states (e.g., bucket utilisation failures)."""

    timestamp: str
    kind: str
    summary: str
    details: Mapping[str, Any]

    def to_markdown(self) -> str:
        lines = [f"### ALERT {self.kind.upper()} — {self.timestamp}"]
        lines.append(f"- Summary: {self.summary}")
        if self.details:
            for key, value in self.details.items():
                lines.append(f"- {key}: {value}")
        return "\n".join(lines)


__all__ = ["LogEvent", "MarkdownEntry", "AlertEntry"]
