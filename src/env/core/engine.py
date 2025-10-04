"""Deterministic 6-max No-Limit Hold'em engine implementation."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Callable, List, Sequence

from env.core.constants import (
    DEFAULT_BIG_BLIND,
    DEFAULT_SMALL_BLIND,
    MAX_PLAYERS,
    ActionType,
    PlayerStatus,
    Street,
)
from env.core.deck import Deck
from env.core.evaluator import HandRank, evaluate_player


@dataclass(frozen=True)
class SidePot:
    """Represents a side pot with eligible seats."""

    amount: int
    eligible: tuple[int, ...]


@dataclass(frozen=True)
class TableConfig:
    """Static configuration for a table."""

    small_blind: int = DEFAULT_SMALL_BLIND
    big_blind: int = DEFAULT_BIG_BLIND
    ante: int = 0
    max_players: int = MAX_PLAYERS
    deterministic_shuffle: bool = False


@dataclass(frozen=True)
class PlayerState:
    """Immutable snapshot for a single seat."""

    seat: int
    stack: int
    bet: int = 0
    contribution: int = 0
    status: PlayerStatus = PlayerStatus.ACTIVE
    hole_cards: tuple[str, ...] = tuple()

    def with_cards(self, cards: Sequence[str]) -> PlayerState:
        if len(cards) not in (0, 2):
            raise ValueError("Hold'em players must hold 0 or 2 cards")
        return replace(self, hole_cards=tuple(cards))

    def post(self, amount: int) -> PlayerState:
        if amount < 0:
            raise ValueError("post amount must be non-negative")
        if amount > self.stack:
            raise ValueError("cannot post more than stack")
        new_stack = self.stack - amount
        new_bet = self.bet + amount
        new_contribution = self.contribution + amount
        status = PlayerStatus.ALL_IN if new_stack == 0 else self.status
        return replace(
            self, stack=new_stack, bet=new_bet, contribution=new_contribution, status=status
        )

    def fold(self) -> PlayerState:
        return replace(self, status=PlayerStatus.FOLDED)

    def reset_bet(self) -> PlayerState:
        return replace(self, bet=0)


@dataclass(frozen=True)
class TableState:
    """Complete immutable table state."""

    config: TableConfig
    players: tuple[PlayerState, ...]
    button_index: int
    acting_index: int
    street: Street
    board: tuple[str, ...]
    pot: int
    side_pots: tuple[SidePot, ...]
    current_bet: int
    min_raise_to: int
    last_aggressor: int | None
    last_raise_size: int
    deck: Deck

    def next_active_index(self, start: int | None = None) -> int | None:
        """Return next index with an active player, or None if none available."""

        idx = self.acting_index if start is None else start
        num_players = len(self.players)
        for offset in range(1, num_players + 1):
            candidate = (idx + offset) % num_players
            if self.players[candidate].status == PlayerStatus.ACTIVE:
                return candidate
        return None


@dataclass(frozen=True)
class PayoutSummary:
    """Summary of pot distribution at showdown."""

    payouts: tuple[int, ...]
    remainder: int = 0


@dataclass(frozen=True)
class PlayerAction:
    """Representation of a player decision."""

    seat: int
    action_type: ActionType
    amount: int = 0


def initialize_table(
    stacks: Sequence[int],
    button_index: int,
    config: TableConfig | None = None,
    seed: int = 0,
) -> TableState:
    """Create a fresh table, post blinds, and deal hole cards."""

    if config is None:
        config = TableConfig()
    if len(stacks) < 2:
        raise ValueError("need at least two players")
    if len(stacks) > config.max_players:
        raise ValueError("too many players for configuration")
    if not (0 <= button_index < len(stacks)):
        raise ValueError("button index out of range")

    deck_seed = seed if config.deterministic_shuffle else random.randrange(0, 2**32)
    deck = Deck(seed=deck_seed)
    players: List[PlayerState] = []
    for seat, stack in enumerate(stacks):
        if stack <= 0:
            raise ValueError("stacks must be positive")
        players.append(PlayerState(seat=seat, stack=stack))

    state = TableState(
        config=config,
        players=tuple(players),
        button_index=button_index,
        acting_index=button_index,
        street=Street.PREFLOP,
        board=tuple(),
        pot=0,
        side_pots=tuple(),
        current_bet=0,
        min_raise_to=config.big_blind,
        last_aggressor=None,
        last_raise_size=config.big_blind,
        deck=deck,
    )

    state = _post_blinds(state)
    state = _deal_private_cards(state)
    return state


def apply_action(
    state: TableState,
    action: PlayerAction,
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> TableState:
    """Apply a validated player action and return the next state."""

    if state.street == Street.SHOWDOWN:
        raise ValueError("hand already complete")
    if not (0 <= action.seat < len(state.players)):
        raise ValueError("invalid seat index")
    if action.seat != state.acting_index:
        raise ValueError("action out of turn")

    player = state.players[action.seat]
    if player.status != PlayerStatus.ACTIVE:
        raise ValueError("player not eligible to act")

    players = list(state.players)
    current_bet = state.current_bet
    min_raise_to = state.min_raise_to
    last_aggressor = state.last_aggressor
    last_raise_size = state.last_raise_size
    seat = action.seat

    if action.action_type == ActionType.FOLD:
        players[seat] = player.fold()
    elif action.action_type == ActionType.CHECK:
        if current_bet != player.bet:
            raise ValueError("cannot check facing a bet")
    elif action.action_type == ActionType.CALL:
        if current_bet == 0:
            raise ValueError("nothing to call")
        call_amount = current_bet - player.bet
        if call_amount <= 0:
            raise ValueError("player already matched bet")
        amount_to_post = min(call_amount, player.stack)
        players[seat] = player.post(amount_to_post)
    elif action.action_type in (ActionType.BET, ActionType.RAISE):
        target = action.amount
        if target <= player.bet:
            raise ValueError("bet/raise must increase commitment")
        if target > player.bet + player.stack:
            raise ValueError("bet exceeds stack")
        if action.action_type == ActionType.BET:
            if current_bet != 0:
                raise ValueError("cannot bet after a bet has been made")
            required = max(state.config.big_blind, min_raise_to)
        else:
            if current_bet == 0:
                raise ValueError("use BET when no wager yet")
            required = min_raise_to
        if target < required:
            raise ValueError("bet/raise below minimum")
        delta = target - player.bet
        updated_player = player.post(delta)
        players[seat] = updated_player
        raise_size = target - current_bet
        current_bet = target
        last_aggressor = seat
        last_raise_size = raise_size
        min_raise_to = target + raise_size
    elif action.action_type == ActionType.ALL_IN:
        target = player.bet + player.stack
        if target <= player.bet:
            raise ValueError("no chips available for all-in")
        delta = target - player.bet
        updated_player = player.post(delta)
        players[seat] = updated_player
        if target > current_bet:
            raise_size = target - current_bet
            current_bet = target
            if state.current_bet == 0:
                last_aggressor = seat
                last_raise_size = raise_size
                min_raise_to = target + raise_size
            elif raise_size >= last_raise_size:
                last_aggressor = seat
                last_raise_size = raise_size
                min_raise_to = target + raise_size
    else:
        raise ValueError(f"unsupported action type: {action.action_type}")

    players_tuple = tuple(players)
    pot = _total_pot(players_tuple)
    side_pots = _compute_side_pots(players_tuple)
    current_bet = max(player.bet for player in players_tuple)

    updated_state = replace(
        state,
        players=players_tuple,
        pot=pot,
        side_pots=side_pots,
        current_bet=current_bet,
        min_raise_to=min_raise_to,
        last_aggressor=last_aggressor,
        last_raise_size=last_raise_size,
    )

    contenders = _contender_indices(players_tuple)
    if len(contenders) <= 1:
        return _finalize_hand(updated_state, players_tuple, payout_callback)

    active_indices = _active_indices(players_tuple)
    if not active_indices:
        return _runout_to_showdown(updated_state, payout_callback)

    next_index = _next_active(players_tuple, seat)
    if next_index is None:
        return _runout_to_showdown(updated_state, payout_callback)

    if _round_complete(updated_state, players_tuple, next_index):
        return _advance_round(updated_state, payout_callback)

    return replace(updated_state, acting_index=next_index)


# Internal helpers -----------------------------------------------------------------


def _post_blinds(state: TableState) -> TableState:
    players = list(state.players)
    small_blind_index = (state.button_index + 1) % len(players)
    big_blind_index = (state.button_index + 2) % len(players)

    players[small_blind_index] = players[small_blind_index].post(state.config.small_blind)
    players[big_blind_index] = players[big_blind_index].post(state.config.big_blind)

    players_tuple = tuple(players)
    pot = _total_pot(players_tuple)
    side_pots = _compute_side_pots(players_tuple)
    next_index = _next_active(players_tuple, big_blind_index)

    return replace(
        state,
        players=players_tuple,
        pot=pot,
        side_pots=side_pots,
        current_bet=state.config.big_blind,
        min_raise_to=state.config.big_blind * 2,
        last_aggressor=big_blind_index,
        last_raise_size=state.config.big_blind,
        acting_index=next_index if next_index is not None else state.button_index,
    )


def _deal_private_cards(state: TableState) -> TableState:
    players: List[PlayerState] = []
    for player in state.players:
        cards = tuple(state.deck.draw(2))
        players.append(player.with_cards(cards))
    players_tuple = tuple(players)
    return replace(state, players=players_tuple)


def _advance_round(
    state: TableState,
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> TableState:
    next_street = _next_street(state.street)
    if next_street == Street.SHOWDOWN:
        return _runout_to_showdown(state, payout_callback)

    cards_needed = _cards_to_draw(next_street)
    board = state.board
    if cards_needed:
        board = board + tuple(state.deck.draw(cards_needed))

    players = tuple(player.reset_bet() for player in state.players)
    first_actor = _street_start_index(next_street, players, state.button_index)
    if first_actor is None:
        temp_state = replace(state, players=players, board=board, street=next_street)
        return _runout_to_showdown(temp_state, payout_callback)

    pot = _total_pot(players)
    side_pots = _compute_side_pots(players)

    return replace(
        state,
        street=next_street,
        board=board,
        players=players,
        acting_index=first_actor,
        current_bet=0,
        min_raise_to=state.config.big_blind,
        last_aggressor=None,
        last_raise_size=state.config.big_blind,
        pot=pot,
        side_pots=side_pots,
    )


def _finalize_hand(
    state: TableState,
    players: Sequence[PlayerState],
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> TableState:
    contenders = _contender_indices(players)
    players_reset = tuple(player.reset_bet() for player in players)
    showdown_state = replace(
        state,
        players=players_reset,
        street=Street.SHOWDOWN,
        current_bet=0,
        min_raise_to=0,
        last_aggressor=None,
        last_raise_size=0,
        pot=_total_pot(players_reset),
        side_pots=_compute_side_pots(players_reset),
    )

    if not contenders:
        settled_state, _ = settle_showdown(showdown_state, [], payout_callback=payout_callback)
        return settled_state

    winners = [tuple(contenders) for _ in _collect_pots(showdown_state)]
    settled_state, _ = settle_showdown(showdown_state, winners, payout_callback=payout_callback)
    return settled_state


def _runout_to_showdown(
    state: TableState,
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> TableState:
    cards_needed = max(0, 5 - len(state.board))
    board = state.board
    if cards_needed:
        board = board + tuple(state.deck.draw(cards_needed))

    players = tuple(player.reset_bet() for player in state.players)
    temp_state = replace(
        state,
        players=players,
        board=board,
        street=Street.SHOWDOWN,
        acting_index=(
            _contender_indices(players)[0] if _contender_indices(players) else state.acting_index
        ),
        current_bet=0,
        min_raise_to=0,
        last_aggressor=None,
        last_raise_size=0,
        pot=_total_pot(players),
        side_pots=_compute_side_pots(players),
    )

    settled_state, _ = auto_settle_showdown(temp_state, payout_callback=payout_callback)
    return settled_state


def _round_complete(state: TableState, players: Sequence[PlayerState], next_index: int) -> bool:
    active = _active_indices(players)
    if not active:
        return True
    if any(players[i].bet != state.current_bet for i in active):
        return False
    if state.last_aggressor is not None:
        return next_index == state.last_aggressor
    start_index = _street_start_index(state.street, players, state.button_index)
    if start_index is None:
        return True
    return next_index == start_index


def _street_start_index(
    street: Street, players: Sequence[PlayerState], button_index: int
) -> int | None:
    if not any(player.status == PlayerStatus.ACTIVE for player in players):
        return None
    if street == Street.PREFLOP:
        start_seed = (button_index + 2) % len(players)
    else:
        start_seed = button_index
    return _next_active(players, start_seed)


def _next_active(players: Sequence[PlayerState], start: int) -> int | None:
    num_players = len(players)
    for offset in range(1, num_players + 1):
        candidate = (start + offset) % num_players
        if players[candidate].status == PlayerStatus.ACTIVE:
            return candidate
    return None


def _contender_indices(players: Sequence[PlayerState]) -> List[int]:
    return [idx for idx, player in enumerate(players) if player.status != PlayerStatus.FOLDED]


def _active_indices(players: Sequence[PlayerState]) -> List[int]:
    return [idx for idx, player in enumerate(players) if player.status == PlayerStatus.ACTIVE]


def _next_street(street: Street) -> Street:
    order = {
        Street.PREFLOP: Street.FLOP,
        Street.FLOP: Street.TURN,
        Street.TURN: Street.RIVER,
        Street.RIVER: Street.SHOWDOWN,
        Street.SHOWDOWN: Street.SHOWDOWN,
    }
    return order[street]


def _cards_to_draw(street: Street) -> int:
    if street == Street.FLOP:
        return 3
    if street in (Street.TURN, Street.RIVER):
        return 1
    return 0


def _total_pot(players: Sequence[PlayerState]) -> int:
    return sum(player.contribution for player in players)


def _compute_side_pots(players: Sequence[PlayerState]) -> tuple[SidePot, ...]:
    contributions = {
        idx: player.contribution for idx, player in enumerate(players) if player.contribution > 0
    }
    if not contributions:
        return tuple()

    levels = sorted(set(contributions.values()))
    side_pots: List[SidePot] = []
    previous = 0
    for level in levels:
        tier = level - previous
        if tier <= 0:
            continue
        contributors = [idx for idx, contrib in contributions.items() if contrib >= level]
        amount = tier * len(contributors)
        eligible = tuple(
            sorted(idx for idx in contributors if players[idx].status != PlayerStatus.FOLDED)
        )
        side_pots.append(SidePot(amount=amount, eligible=eligible))
        previous = level
    return tuple(side_pots)


def _collect_pots(state: TableState) -> tuple[SidePot, ...]:
    if state.side_pots:
        return state.side_pots
    eligible = tuple(
        idx
        for idx, player in enumerate(state.players)
        if player.contribution > 0 and player.status != PlayerStatus.FOLDED
    )
    if state.pot <= 0 or not eligible:
        return tuple()
    return (SidePot(amount=state.pot, eligible=eligible),)


def settle_showdown(
    state: TableState,
    winners: Sequence[Sequence[int]],
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> tuple[TableState, PayoutSummary]:
    """Distribute pots to winners and return updated state with payout summary."""

    if state.street != Street.SHOWDOWN:
        raise ValueError("settle_showdown requires SHOWDOWN state")

    pots = _collect_pots(state)
    if not pots:
        empty_payouts = tuple(0 for _ in state.players)
        players = tuple(replace(player, bet=0, contribution=0) for player in state.players)
        updated_state = replace(
            state,
            players=players,
            pot=0,
            side_pots=tuple(),
            current_bet=0,
            min_raise_to=0,
            last_aggressor=None,
            last_raise_size=0,
        )
        return updated_state, PayoutSummary(payouts=empty_payouts, remainder=0)

    if len(winners) != len(pots):
        raise ValueError("winner list must match number of pots")

    payouts: List[int] = [0 for _ in state.players]
    unallocated = 0

    for pot, pot_winners in zip(pots, winners):
        winners_tuple = tuple(pot_winners)
        if not winners_tuple:
            unallocated += pot.amount
            continue
        if not set(winners_tuple).issubset(set(pot.eligible)):
            raise ValueError("winner not eligible for pot")
        share = pot.amount // len(winners_tuple)
        remainder = pot.amount % len(winners_tuple)
        for seat in winners_tuple:
            payouts[seat] += share
        if remainder:
            for seat in sorted(winners_tuple):
                payouts[seat] += 1
                remainder -= 1
                if remainder == 0:
                    break

    updated_players: List[PlayerState] = []
    for idx, player in enumerate(state.players):
        updated = replace(player, stack=player.stack + payouts[idx], bet=0, contribution=0)
        updated_players.append(updated)

    updated_state = replace(
        state,
        players=tuple(updated_players),
        pot=0,
        side_pots=tuple(),
        current_bet=0,
        min_raise_to=0,
        last_aggressor=None,
        last_raise_size=0,
    )
    summary = PayoutSummary(payouts=tuple(payouts), remainder=unallocated)
    if payout_callback is not None:
        payout_callback(summary)
    return updated_state, summary


def auto_settle_showdown(
    state: TableState,
    payout_callback: Callable[[PayoutSummary], None] | None = None,
) -> tuple[TableState, PayoutSummary]:
    """Determine showdown winners via hand evaluation and settle pots."""

    if state.street != Street.SHOWDOWN:
        raise ValueError("auto_settle_showdown requires SHOWDOWN state")

    pots = _collect_pots(state)
    if not pots:
        return settle_showdown(state, [], payout_callback=payout_callback)

    evaluations: dict[int, HandRank] = {}
    for idx, player in enumerate(state.players):
        if player.status == PlayerStatus.FOLDED or player.contribution == 0:
            continue
        evaluations[idx] = evaluate_player(player.hole_cards, state.board)

    winners: list[tuple[int, ...]] = []
    for pot in pots:
        eligible = [
            seat for seat in pot.eligible if state.players[seat].status != PlayerStatus.FOLDED
        ]
        if not eligible:
            winners.append(tuple())
            continue
        best_rank = max(evaluations[seat] for seat in eligible)
        winners.append(tuple(sorted(seat for seat in eligible if evaluations[seat] == best_rank)))

    return settle_showdown(state, winners, payout_callback=payout_callback)


__all__ = [
    "SidePot",
    "TableConfig",
    "PlayerAction",
    "PlayerState",
    "TableState",
    "apply_action",
    "initialize_table",
    "settle_showdown",
    "auto_settle_showdown",
    "PayoutSummary",
]
