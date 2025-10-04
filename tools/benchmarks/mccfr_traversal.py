"""Benchmark Stage 2 vs Stage 3 MCCFR traversal performance."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

WORKER_UTIL_GUARD = 0.4
QUEUE_DEPTH_GUARD = 4.0
MIN_INFOSETS_FOR_GUARD = 2000


def _run_command(command: List[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
        cwd=REPO_ROOT,
        env=env,
    )


def _load_events(events_path: Path) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    if not events_path.exists():
        return events
    with events_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _extract_metric(events: List[Dict[str, Any]], metric: str) -> Dict[str, Any]:
    for event in reversed(events):
        if event.get("metric") == metric:
            return event
    return {}


def _parse_alerts(alerts_path: Path) -> List[Dict[str, Any]]:
    if not alerts_path.exists():
        return []
    alerts: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for raw_line in alerts_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("### ALERT"):
            if current:
                alerts.append(current)
            header = line[len("### ALERT") :].strip()
            kind = header
            timestamp = ""
            if "—" in header:
                parts = header.split("—", 1)
                kind = parts[0].strip().lower()
                timestamp = parts[1].strip()
            current = {
                "header": line,
                "kind": kind.lower(),
                "timestamp": timestamp,
                "details": {},
            }
            continue
        if line.startswith("-") and current is not None:
            detail_line = line[1:].strip()
            if ":" in detail_line:
                key, value = detail_line.split(":", 1)
                current.setdefault("details", {})[key.strip()] = value.strip()
    if current:
        alerts.append(current)
    return alerts


def _convert_metric_value(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            pass
        if (value.startswith("{") and value.endswith("}")) or (
            value.startswith("[") and value.endswith("]")
        ):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
    return value


def _normalise_tags(tags: Dict[str, Any]) -> Dict[str, Any]:
    return {key: _convert_metric_value(val) for key, val in tags.items()}


def _scenario_log_dir(root: Path, scenario: str, variant: str) -> Path:
    return root / scenario / variant


def run_benchmark(
    config_path: Path,
    log_dir: Path,
    iterations: int,
) -> Dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = log_dir / "event.json"
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "evaluation.exploitability.runner",
        "--config",
        str(config_path.resolve()),
        "--log-dir",
        str(log_dir.resolve()),
        "--out",
        str(out_path.resolve()),
    ]
    start = time.perf_counter()
    _run_command(cmd)
    elapsed = time.perf_counter() - start
    events = _load_events(log_dir / "events.jsonl")
    exploit_event = _extract_metric(events, "exploitability")
    native_snapshot = _extract_metric(events, "exploitability_native_metrics_final")
    alerts = _parse_alerts(log_dir / "alerts.md")
    native_metrics = _normalise_tags(native_snapshot.get("tags", {})) if native_snapshot else {}
    guard_failures: List[str] = []
    infosets_processed = native_metrics.get("infosets_processed")
    if (
        isinstance(infosets_processed, (int, float))
        and infosets_processed >= MIN_INFOSETS_FOR_GUARD
    ):
        worker_util = native_metrics.get("worker_util_mean")
        if isinstance(worker_util, (int, float)) and worker_util < WORKER_UTIL_GUARD:
            guard_failures.append(f"worker_util_mean={worker_util:.3f} < {WORKER_UTIL_GUARD}")
        queue_depth = native_metrics.get("queue_depth_mean")
        if isinstance(queue_depth, (int, float)) and queue_depth < QUEUE_DEPTH_GUARD:
            guard_failures.append(f"queue_depth_mean={queue_depth:.3f} < {QUEUE_DEPTH_GUARD}")
        if guard_failures:
            details = "; ".join(guard_failures)
            raise RuntimeError(
                f"Traversal telemetry guard triggered ({details}); inspect {log_dir}"
            )
    return {
        "config": str(config_path),
        "iterations": iterations,
        "elapsed_sec": elapsed,
        "exploitability": exploit_event.get("value"),
        "native_metrics": native_metrics,
        "alert_kinds": [alert.get("kind") for alert in alerts if alert.get("kind")],
        "alerts": alerts,
    }


def _build_summary(
    scenario_results: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "generated_at": _dt.datetime.now(tz=_dt.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "scenarios": {},
        "alerts": {},
    }
    overall_alerts: Dict[str, List[str]] = {}
    for scenario, results in scenario_results.items():
        baseline = results.get("baseline", {})
        candidate = results.get("candidate", {})
        baseline_elapsed = baseline.get("elapsed_sec", 0.0)
        candidate_elapsed = candidate.get("elapsed_sec", 0.0)
        speedup = None
        if isinstance(baseline_elapsed, (int, float)) and isinstance(
            candidate_elapsed, (int, float)
        ):
            if candidate_elapsed:
                speedup = baseline_elapsed / candidate_elapsed
        scenario_summary = {
            "baseline": baseline,
            "candidate": candidate,
            "speedup": speedup,
        }
        summary["scenarios"][scenario] = scenario_summary
        alert_labels: List[str] = []
        for variant_label, payload in results.items():
            for alert_kind in payload.get("alert_kinds", []) or []:
                alert_labels.append(alert_kind)
        if alert_labels:
            summary["alerts"][scenario] = alert_labels
            overall_alerts.setdefault(scenario, []).extend(alert_labels)
    summary["alert_summary"] = overall_alerts
    return summary


def _write_markdown(summary: Dict[str, Any], path: Path) -> None:
    lines: List[str] = []
    lines.append("# MCCFR Stage-3 Benchmark Summary")
    generated = summary.get("generated_at", "unknown")
    lines.append(f"- generated_at: {generated}")
    alerts = summary.get("alert_summary", {}) or {}
    if alerts:
        lines.append("- alerts_present: yes")
        for scenario, kinds in alerts.items():
            joined = ", ".join(sorted(set(kinds))) or "none"
            lines.append(f"  - {scenario}: {joined}")
    else:
        lines.append("- alerts_present: no")
    lines.append("")
    for scenario, payload in summary.get("scenarios", {}).items():
        lines.append(f"## Scenario {scenario}")
        baseline = payload.get("baseline", {})
        candidate = payload.get("candidate", {})
        speedup = payload.get("speedup")
        lines.append(f"- baseline_config: {baseline.get('config', 'n/a')}")
        lines.append(f"- candidate_config: {candidate.get('config', 'n/a')}")
        lines.append(f"- baseline_elapsed_sec: {baseline.get('elapsed_sec', 'n/a')}")
        lines.append(f"- candidate_elapsed_sec: {candidate.get('elapsed_sec', 'n/a')}")
        lines.append(f"- speedup: {speedup if speedup is not None else 'n/a'}")
        native_metrics = candidate.get("native_metrics", {}) or {}
        if native_metrics:
            cpu_util = native_metrics.get("cpu_util_mean")
            throttle = native_metrics.get("throttle_events")
            lines.append(
                "- candidate_cpu_util_mean: " + (f"{cpu_util}" if cpu_util is not None else "n/a")
            )
            lines.append(
                "- candidate_throttle_events: " + (f"{throttle}" if throttle is not None else "n/a")
            )
        alerts_list = payload.get("alerts", []) or []
        if alerts_list:
            lines.append("- alerts:")
            for alert in alerts_list:
                kind = alert.get("kind", "unknown")
                ts = alert.get("timestamp", "")
                lines.append(f"  - {kind} {ts}".strip())
        else:
            lines.append("- alerts: none")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Stage 2 config path")
    parser.add_argument("--candidate", type=Path, required=True, help="Stage 3 config path")
    parser.add_argument(
        "--prod-full-baseline",
        type=Path,
        help="Optional Stage 2 prod_full config path",
    )
    parser.add_argument(
        "--prod-full-candidate",
        type=Path,
        help="Optional Stage 3 prod_full config path",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=Path("logs/benchmarks/mccfr_traversal"),
        help="Benchmark log output root",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional JSON summary path (defaults to <log-root>/summary.json)",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        help="Optional Markdown summary path (defaults to <log-root>/summary.md)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    scenarios: List[Tuple[str, Path, Path]] = [("dev_small", args.baseline, args.candidate)]
    if args.prod_full_baseline or args.prod_full_candidate:
        if not (args.prod_full_baseline and args.prod_full_candidate):
            parser.error("Both --prod-full-baseline and --prod-full-candidate must be provided")
        scenarios.append(("prod_full", args.prod_full_baseline, args.prod_full_candidate))

    scenario_results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for scenario, baseline_cfg, candidate_cfg in scenarios:
        scenario_results[scenario] = {}
        for label, cfg in (("baseline", baseline_cfg), ("candidate", candidate_cfg)):
            with cfg.open("r", encoding="utf-8") as handle:
                yaml_cfg = yaml.safe_load(handle)
            iterations = int(yaml_cfg.get("exploitability", {}).get("max_iterations", 0))
            log_dir = _scenario_log_dir(args.log_root, scenario, label)
            scenario_results[scenario][label] = run_benchmark(cfg, log_dir, iterations)

    summary = _build_summary(scenario_results)
    json_out = args.json_out or args.log_root / "summary.json"
    markdown_out = args.markdown_out or args.log_root / "summary.md"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(summary, markdown_out)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
