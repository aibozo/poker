"""Helpers bridging environment actions with control plane logging."""

from __future__ import annotations

from env.core.engine import PlayerAction, TableState, apply_action
from infra.control.controller import ControlPlane


def apply_action_with_control(
    state: TableState,
    action: PlayerAction,
    control: ControlPlane,
) -> TableState:
    """Apply an action forwarding payout summaries to the control plane."""

    return apply_action(state, action, payout_callback=control.payout_callback())


__all__ = ["apply_action_with_control"]
