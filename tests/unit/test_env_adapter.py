from __future__ import annotations

from pathlib import Path

from env.core.constants import ActionType, Street
from env.core.engine import PlayerAction, TableConfig, initialize_table
from infra.control.controller import ControlPlane
from infra.runtime.env_adapter import apply_action_with_control
from tools.logging import LogWriter


def test_apply_action_with_control_logs_payout(tmp_path: Path) -> None:
    writer = LogWriter.from_run_directory(tmp_path / "run")
    control = ControlPlane(log_writer=writer)

    cfg = TableConfig(deterministic_shuffle=True)
    table = initialize_table([200, 200, 200], button_index=0, config=cfg, seed=5)

    state = apply_action_with_control(
        table, PlayerAction(seat=0, action_type=ActionType.FOLD), control
    )
    state = apply_action_with_control(
        state, PlayerAction(seat=1, action_type=ActionType.FOLD), control
    )

    assert state.street == Street.SHOWDOWN
    events = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert '"component": "payout"' in events
