from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tools" / "benchmarks" / "mccfr_traversal.py"
spec = importlib.util.spec_from_file_location("benchmarks.mccfr_traversal", MODULE_PATH)
assert spec and spec.loader
mccfr_traversal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mccfr_traversal
spec.loader.exec_module(mccfr_traversal)


def _write_events(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")


def test_run_benchmark_collects_alerts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text("exploitability:\n  max_iterations: 1\n", encoding="utf-8")

    active_dir: dict[str, Path | None] = {"path": None}

    def fake_run(command: list[str]) -> subprocess.CompletedProcess[str]:
        log_dir = active_dir["path"]
        assert log_dir is not None
        events_path = log_dir / "events.jsonl"
        entries = [
            {
                "metric": "exploitability",
                "value": 0.5,
            },
            {
                "metric": "exploitability_native_metrics_final",
                "tags": {"cpu_util_mean": "0.65", "throttle_events": "2"},
            },
        ]
        _write_events(events_path, entries)
        (log_dir / "alerts.md").write_text(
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
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(mccfr_traversal, "_run_command", fake_run)
    monkeypatch.setattr(
        mccfr_traversal,
        "time",
        type("T", (), {"perf_counter": staticmethod(lambda: 0.0)}),
    )

    log_dir = tmp_path / "logs"
    active_dir["path"] = log_dir
    result = mccfr_traversal.run_benchmark(cfg, log_dir, 1)
    assert result["iterations"] == 1
    assert result["alert_kinds"] == ["cpu_util_low", "scheduler_throttle"]
    assert result["native_metrics"]["cpu_util_mean"] == pytest.approx(0.65)


def test_main_writes_summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_baseline = tmp_path / "baseline.yaml"
    cfg_candidate = tmp_path / "candidate.yaml"
    cfg_prod_baseline = tmp_path / "prod_baseline.yaml"
    cfg_prod_candidate = tmp_path / "prod_candidate.yaml"
    for cfg in (cfg_baseline, cfg_candidate, cfg_prod_baseline, cfg_prod_candidate):
        cfg.write_text("exploitability:\n  max_iterations: 1\n", encoding="utf-8")

    calls: list[tuple[str, str]] = []

    def fake_run_benchmark(config: Path, log_dir: Path, iterations: int) -> dict:
        calls.append((str(config), str(log_dir)))
        log_str = str(log_dir)
        alerts = []
        if "prod_full" in log_str and "candidate" in log_str:
            alerts = ["cpu_util_low"]
        return {
            "config": str(config),
            "iterations": iterations,
            "elapsed_sec": 2.0 if "candidate" in str(log_dir) else 4.0,
            "exploitability": 0.1,
            "native_metrics": {"cpu_util_mean": 0.8, "throttle_events": 0},
            "alert_kinds": alerts,
            "alerts": (
                [
                    {
                        "kind": "cpu_util_low",
                        "timestamp": "2025-01-01T00:00:00Z",
                        "details": {"cpu_util_mean": "0.8"},
                    }
                ]
                if alerts
                else []
            ),
        }

    monkeypatch.setattr(mccfr_traversal, "run_benchmark", fake_run_benchmark)

    log_root = tmp_path / "bench"
    args = [
        "--baseline",
        str(cfg_baseline),
        "--candidate",
        str(cfg_candidate),
        "--prod-full-baseline",
        str(cfg_prod_baseline),
        "--prod-full-candidate",
        str(cfg_prod_candidate),
        "--log-root",
        str(log_root),
    ]
    mccfr_traversal.main(args)

    summary_path = log_root / "summary.json"
    markdown_path = log_root / "summary.md"
    assert summary_path.exists()
    assert markdown_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "dev_small" in summary["scenarios"]
    assert "prod_full" in summary["scenarios"]
    assert summary["scenarios"]["prod_full"]["speedup"] == pytest.approx(2.0)
    assert "cpu_util_low" in summary["alert_summary"]["prod_full"]

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Scenario dev_small" in markdown
    assert "alerts_present" in markdown

    expected_logs = {
        str(log_root / "dev_small" / "baseline"),
        str(log_root / "dev_small" / "candidate"),
        str(log_root / "prod_full" / "baseline"),
        str(log_root / "prod_full" / "candidate"),
    }
    assert {log_dir for _, log_dir in calls} == expected_logs
