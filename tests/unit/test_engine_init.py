from __future__ import annotations

from dataclasses import replace

from env.core.constants import ActionType, PlayerStatus, Street
from env.core.engine import (
    PayoutSummary,
    PlayerAction,
    SidePot,
    TableConfig,
    TableState,
    apply_action,
    auto_settle_showdown,
    initialize_table,
    settle_showdown,
)


def test_initialize_table_deals_deterministically() -> None:
    stacks = [200, 200, 200]
    cfg = TableConfig(deterministic_shuffle=True)
    table_a = initialize_table(stacks=stacks, button_index=0, config=cfg, seed=123)
    table_b = initialize_table(stacks=stacks, button_index=0, config=cfg, seed=123)

    assert table_a.board == table_b.board == tuple()
    hole_a = [p.hole_cards for p in table_a.players]
    hole_b = [p.hole_cards for p in table_b.players]
    assert hole_a == hole_b


def test_initialize_table_posts_blinds_and_sets_acting_index() -> None:
    stacks = [200, 200, 200]
    table = initialize_table(stacks=stacks, button_index=0, seed=999)

    # seat 1 is small blind, seat 2 is big blind when button at seat 0
    assert table.players[1].bet == table.config.small_blind
    assert table.players[2].bet == table.config.big_blind
    assert table.pot == table.config.small_blind + table.config.big_blind
    # Acting index should be next active seat after big blind
    assert table.acting_index == 0

    # Ensure all players received two cards
    for player in table.players:
        assert len(player.hole_cards) == 2


def test_call_updates_player_and_advances_action() -> None:
    stacks = [200, 200, 200]
    table = initialize_table(stacks=stacks, button_index=0, seed=42)

    state = apply_action(table, PlayerAction(seat=0, action_type=ActionType.CALL))

    assert state.players[0].bet == state.config.big_blind
    assert state.players[0].stack == 200 - state.config.big_blind
    assert state.acting_index == 1


def test_raise_recalculates_min_raise() -> None:
    stacks = [200, 200, 200]
    table = initialize_table(stacks=stacks, button_index=0, seed=99)
    state = apply_action(table, PlayerAction(seat=0, action_type=ActionType.CALL))
    state = apply_action(state, PlayerAction(seat=1, action_type=ActionType.RAISE, amount=6))

    assert state.current_bet == 6
    assert state.last_aggressor == 1
    assert state.min_raise_to == 10
    assert state.acting_index == 2


def test_fold_concludes_hand_when_single_contender_remains() -> None:
    stacks = [200, 200, 200]
    table = initialize_table(stacks=stacks, button_index=0, seed=17)
    state = apply_action(table, PlayerAction(seat=0, action_type=ActionType.FOLD))
    state = apply_action(state, PlayerAction(seat=1, action_type=ActionType.FOLD))

    assert state.street == Street.SHOWDOWN
    assert state.pot == 0
    expected_stack = (
        200 - table.config.big_blind + table.config.small_blind + table.config.big_blind
    )
    assert state.players[2].stack == expected_stack


def test_sub_min_all_in_does_not_reopen_action() -> None:
    stacks = [200, 200, 5]
    table = initialize_table(stacks=stacks, button_index=0, seed=21)

    state = apply_action(table, PlayerAction(seat=0, action_type=ActionType.CALL))
    state = apply_action(state, PlayerAction(seat=1, action_type=ActionType.RAISE, amount=6))
    state = apply_action(state, PlayerAction(seat=2, action_type=ActionType.ALL_IN))

    assert state.current_bet == 6
    assert state.last_aggressor == 1
    assert state.min_raise_to == 10


def _build_showdown_state(
    contributions: tuple[int, ...], board: tuple[str, ...], side_pots: tuple[SidePot, ...]
) -> TableState:
    base = initialize_table(stacks=[200] * len(contributions), button_index=0, seed=0)
    players = []
    for player, contrib in zip(base.players, contributions):
        players.append(
            replace(
                player,
                stack=player.stack - contrib,
                contribution=contrib,
                bet=0,
                status=PlayerStatus.ALL_IN,
            )
        )
    return replace(
        base,
        players=tuple(players),
        board=board,
        street=Street.SHOWDOWN,
        pot=0,
        side_pots=side_pots,
        current_bet=0,
        min_raise_to=0,
        last_aggressor=None,
        last_raise_size=0,
    )


def test_settle_showdown_distributes_side_pots() -> None:
    side_pots = (
        SidePot(amount=15, eligible=(0, 1, 2)),
        SidePot(amount=10, eligible=(0, 1)),
    )
    board = ("Ah", "Kh", "Qc", "Jd", "2s")
    state = _build_showdown_state((10, 10, 5), board, side_pots)

    start_stacks = [player.stack for player in state.players]
    settled, summary = settle_showdown(state, winners=[(0,), (0,)])

    assert settled.pot == 0
    assert settled.players[0].stack == start_stacks[0] + 25
    assert settled.players[1].stack == start_stacks[1]
    assert settled.players[2].stack == start_stacks[2]
    assert summary.payouts == (25, 0, 0)
    assert summary.remainder == 0


def test_settle_showdown_handles_split_and_odd_chips() -> None:
    side_pots = (
        SidePot(amount=15, eligible=(0, 1, 2)),
        SidePot(amount=10, eligible=(0, 1)),
    )
    board = ("Ah", "Kh", "Qc", "Jd", "2s")
    state = _build_showdown_state((10, 10, 5), board, side_pots)

    start_stacks = [player.stack for player in state.players]
    settled, summary = settle_showdown(state, winners=[(0, 2), (1,)])

    assert settled.players[0].stack == start_stacks[0] + 8
    assert settled.players[1].stack == start_stacks[1] + 10
    assert settled.players[2].stack == start_stacks[2] + 7
    assert summary.payouts == (8, 10, 7)
    assert summary.remainder == 0


def test_auto_settle_showdown_uses_hand_evaluator() -> None:
    cfg = TableConfig(deterministic_shuffle=True)
    state = initialize_table(stacks=[100, 100], button_index=0, config=cfg, seed=0)

    players = list(state.players)
    players[0] = replace(
        players[0],
        hole_cards=("Ah", "Kh"),
        contribution=100,
        bet=0,
        stack=0,
        status=PlayerStatus.ALL_IN,
    )
    players[1] = replace(
        players[1],
        hole_cards=("Ad", "Ac"),
        contribution=100,
        bet=0,
        stack=0,
        status=PlayerStatus.ALL_IN,
    )

    board = ("Qh", "Jh", "Th", "2c", "3d")
    showdown_state = replace(
        state,
        street=Street.SHOWDOWN,
        board=board,
        players=tuple(players),
        pot=200,
        side_pots=tuple(),
        current_bet=0,
        min_raise_to=0,
        last_aggressor=None,
        last_raise_size=0,
    )

    settled, summary = auto_settle_showdown(showdown_state)

    assert settled.players[0].stack == 200
    assert settled.players[1].stack == 0
    assert summary.payouts[0] == 200


def test_payout_callback_invoked_on_showdown() -> None:
    callbacks: list[tuple[int, ...]] = []

    stacks = [200, 200, 200]
    table = initialize_table(stacks=stacks, button_index=0, seed=33)

    def capture(summary: PayoutSummary) -> None:
        callbacks.append(summary.payouts)

    state = apply_action(
        table,
        PlayerAction(seat=0, action_type=ActionType.FOLD),
        payout_callback=capture,
    )
    state = apply_action(
        state,
        PlayerAction(seat=1, action_type=ActionType.FOLD),
        payout_callback=capture,
    )

    assert state.street == Street.SHOWDOWN
    assert callbacks
    assert sum(callbacks[-1]) > 0
