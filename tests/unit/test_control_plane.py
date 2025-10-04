from __future__ import annotations

import json
from pathlib import Path

from env.core.engine import PayoutSummary
from infra.control.controller import ControlPlane
from infra.runtime.state import ActorMetrics
from tools.logging import LogWriter


def test_control_plane_logs_payouts(tmp_path: Path) -> None:
    writer = LogWriter.from_run_directory(tmp_path / "run")
    plane = ControlPlane(log_writer=writer)

    summary = PayoutSummary(payouts=(50, 0, 10), remainder=2)
    plane.record_payouts(summary)

    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert '"component": "payout"' in events
    assert '"metric": "chips"' in events
    assert '"value": 50.0' in events
    assert '"metric": "remainder"' in events

    bankroll_data = json.loads((tmp_path / "run" / "bankroll.json").read_text(encoding="utf-8"))
    assert bankroll_data[-1]["totals"]["0"] == 50


def test_control_plane_payout_callback_respects_disabled_flag(tmp_path: Path) -> None:
    writer = LogWriter.from_run_directory(tmp_path / "run")
    plane = ControlPlane(log_writer=writer, payouts_enabled=False)

    callback = plane.payout_callback()
    callback(PayoutSummary(payouts=(100,), remainder=0))

    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert events.strip() == ""


def test_control_plane_actor_metrics_logging(tmp_path: Path) -> None:
    writer = LogWriter.from_run_directory(tmp_path / "run")
    plane = ControlPlane(log_writer=writer)
    plane.register_actor("actor-001", role="sim")

    metrics = ActorMetrics(
        actor_id="actor-001",
        timestamp=0.0,
        steps_per_second=123.4,
        queue_latency_ms=12.5,
        num_env_steps=2048,
        pending_batches=3,
    )
    plane.update_actor_metrics(metrics)

    snapshot = plane.actor_metrics_snapshot
    assert snapshot["actor-001"].num_env_steps == 2048

    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert '"metric": "steps_per_second"' in events
    assert '"event": "registered"' in events
