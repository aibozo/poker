"""Fail if exploitability alerts remain unresolved in a run directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Set

ALERT_EVENT_METRICS = {"bucket_util_alert"}
DEFAULT_ALERT_MARKERS = {"bucket_util_low", "cpu_util_low", "scheduler_throttle"}


def _iter_events(events_path: Path) -> Iterable[dict]:
    if not events_path.exists():
        return []
    with events_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def check_run_directory(run_dir: Path) -> int:
    events_path = run_dir / "events.jsonl"
    alerts_path = run_dir / "alerts.md"

    alert_events = [
        event for event in _iter_events(events_path) if event.get("metric") in ALERT_EVENT_METRICS
    ]
    alert_kinds = _parse_alert_markdown(alerts_path)

    if alert_events or alert_kinds:
        kinds = sorted(
            {event.get("metric") for event in alert_events if event.get("metric")} | alert_kinds
        )
        message = (
            "evaluation alerts detected: " + ", ".join(kinds)
            if kinds
            else "evaluation alerts detected; resolve before rerunning"
        )
        print(message, flush=True)
        return 1
    return 0


def _parse_alert_markdown(alerts_path: Path) -> Set[str]:
    kinds: Set[str] = set()
    if not alerts_path.exists():
        return kinds
    for raw_line in alerts_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lowered = line.lower()
        if line.startswith("### ALERT"):
            header = line[len("### ALERT") :].strip()
            kind = header
            if "—" in header:
                kind = header.split("—", 1)[0].strip()
            kinds.add(kind.lower())
            continue
        for marker in DEFAULT_ALERT_MARKERS:
            if marker in lowered:
                kinds.add(marker)
    return kinds


def main() -> int:
    parser = argparse.ArgumentParser(description="Check for unresolved bucket utilisation alerts")
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Path to the run directory containing events.jsonl/alerts.md",
    )
    args = parser.parse_args()
    return check_run_directory(args.run_dir)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
