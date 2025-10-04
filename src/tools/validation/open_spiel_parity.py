"""Parity checker between OpenSpiel universal poker and the local engine."""

from __future__ import annotations

import argparse
import random
import re
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pyspiel

from env.core.constants import ActionType, Street
from env.core.deck import FULL_DECK, Deck
from env.core.engine import PlayerAction, TableConfig, TableState, apply_action, initialize_table

_DEFAULT_PARAMS = {
    "betting": "nolimit",
    "numPlayers": 6,
    "numRounds": 4,
    "blind": "1 2 0 0 0 0",
    "stack": "200 200 200 200 200 200",
    "firstPlayer": "3 1 1 1",
    "maxRaises": "255 255 255 255",
    "numSuits": 4,
    "numRanks": 13,
    "numHoleCards": 2,
    "numBoardCards": "0 3 1 1",
    "raiseSize": "0 0 0 0",
}
_ACTION_RE = re.compile(r"(r\d+|c|f|k)")


@dataclass
class Transcript:
    hole_cards: list[tuple[str, str]]
    board_cards: list[str]
    actions: list[tuple[int, list[str]]]
    spent_history: list[list[int]]
    returns: Sequence[float]


def _extract_sequence(info: str) -> str:
    marker = "[Sequences: "
    start = info.index(marker) + len(marker)
    end = info.index("]", start)
    return info[start:end]


def _split_tokens(delta: str) -> list[str]:
    cleaned = delta.replace("|", "")
    if not cleaned:
        return []
    tokens = _ACTION_RE.findall(cleaned)
    if not tokens:
        raise ValueError(f"unable to parse action delta '{delta}'")
    return tokens


def _parse_cards(state: pyspiel.State, num_players: int) -> tuple[list[tuple[str, str]], list[str]]:
    text = str(state)
    hole_cards = [("", "") for _ in range(num_players)]
    board_cards: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("P") and "Cards:" in line:
            parts = line.split()
            seat = int(parts[0][1:])
            cards = "".join(parts[2:]) if len(parts) > 2 else ""
            hole_cards[seat] = tuple(
                cards[i : i + 2] for i in range(0, len(cards), 2)
            )  # type: ignore[index]
        elif line.startswith("BoardCards"):
            parts = line.split()
            cards = "".join(parts[1:]) if len(parts) > 1 else ""
            board_cards = [cards[i : i + 2] for i in range(0, len(cards), 2)]
    return hole_cards, board_cards


def _parse_spent(state: pyspiel.State, num_players: int) -> list[int]:
    text = str(state)
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Spent:"):
            values: list[int] = []
            for segment in line.split("[")[1].split("]")[0].split("  "):
                segment = segment.strip()
                if not segment:
                    continue
                values.append(int(segment.split(":")[-1].strip()))
            if len(values) != num_players:
                raise ValueError(f"unexpected Spent line: {line}")
            return values
    raise ValueError("Spent line not found")


def _sample_chance(state: pyspiel.State, rng: random.Random) -> int:
    outcomes = state.chance_outcomes()
    r = rng.random()
    cumulative = 0.0
    for action, probability in outcomes:
        cumulative += probability
        if r <= cumulative:
            return action
    return outcomes[-1][0]


def generate_transcript(game: pyspiel.Game, rng: random.Random) -> Transcript:
    state = game.new_initial_state()
    num_players = game.num_players()
    actions: list[tuple[int, list[str]]] = []
    spent_history: list[list[int]] = []

    hole_cards, board_cards = _parse_cards(state, num_players)

    while not state.is_terminal():
        if state.is_chance_node():
            action = _sample_chance(state, rng)
            state.apply_action(action)
            hole_cards, board_cards = _parse_cards(state, num_players)
            continue

        player = state.current_player()
        info_before = state.information_state_string(player)
        seq_before = _extract_sequence(info_before)
        legal = state.legal_actions()
        action = rng.choice(legal)
        state.apply_action(action)
        info_after = state.information_state_string(player)
        seq_after = _extract_sequence(info_after)
        delta = seq_after[len(seq_before) :]
        tokens = _split_tokens(delta)
        if tokens:
            actions.append((player, tokens))
            spent_history.append(_parse_spent(state, num_players))

    hole_cards, board_cards = _parse_cards(state, num_players)
    return Transcript(
        hole_cards=hole_cards,
        board_cards=board_cards,
        actions=actions,
        spent_history=spent_history,
        returns=state.returns(),
    )


def _custom_deck(transcript: Transcript) -> Deck:
    used_cards = [card for pair in transcript.hole_cards for card in pair]
    used_cards += transcript.board_cards
    remaining = [card for card in FULL_DECK if card not in used_cards]
    deck = Deck(seed=0)
    deck.cards = transcript.board_cards + remaining
    return deck


def _token_to_action(state: TableState, seat: int, token: str) -> PlayerAction:
    player = state.players[seat]
    if token == "f":
        return PlayerAction(seat=seat, action_type=ActionType.FOLD)
    if token in {"c", "k"}:
        call_amount = state.current_bet - player.bet
        if call_amount > 0 and player.stack > 0:
            return PlayerAction(seat=seat, action_type=ActionType.CALL)
        return PlayerAction(seat=seat, action_type=ActionType.CHECK)
    if token.startswith("r"):
        target_total = int(token[1:])
        current_total = player.contribution
        amount_to_invest = max(target_total - current_total, 0)
        per_street_target = player.bet + amount_to_invest
        max_commit = player.bet + player.stack
        if per_street_target >= max_commit:
            return PlayerAction(seat=seat, action_type=ActionType.ALL_IN)
        if state.current_bet == 0:
            return PlayerAction(seat=seat, action_type=ActionType.BET, amount=per_street_target)
        return PlayerAction(seat=seat, action_type=ActionType.RAISE, amount=per_street_target)
    raise ValueError(f"Unsupported token '{token}'")


def replay_transcript(
    transcript: Transcript, cfg: TableConfig, stack: int
) -> tuple[TableState, float]:
    num_players = len(transcript.hole_cards)
    state = initialize_table(
        [stack] * num_players, button_index=num_players - 1, config=cfg, seed=0
    )
    players = []
    for seat, player in enumerate(state.players):
        players.append(player.with_cards(transcript.hole_cards[seat]))
    deck = _custom_deck(transcript)
    state = replace(state, players=tuple(players), deck=deck)

    max_diff = 0.0
    for (seat, tokens), spent in zip(transcript.actions, transcript.spent_history):
        for token in tokens:
            state = apply_action(state, _token_to_action(state, seat, token))
        if state.street != Street.SHOWDOWN:
            contributions = [player.contribution for player in state.players]
            diffs = [abs(float(a - b)) for a, b in zip(contributions, spent)]
            max_diff = max(max_diff, max(diffs, default=0.0))
    return state, max_diff


@dataclass
class ParityStats:
    hands: int
    max_abs_delta: float
    mean_abs_final_delta: float


def run_parity(
    *,
    hands: int,
    seed: int,
    config: dict[str, object] | None = None,
    stack: int = 200,
) -> ParityStats:
    params = dict(_DEFAULT_PARAMS)
    if config:
        params.update(config)
    game = pyspiel.load_game("universal_poker", params)
    rng = random.Random(seed)
    cfg = TableConfig(deterministic_shuffle=True)

    contribution_diffs: list[float] = []
    final_stack_diffs: list[float] = []

    for _ in range(hands):
        transcript = generate_transcript(game, rng)
        state, diff = replay_transcript(transcript, cfg, stack)
        contribution_diffs.append(diff)
        expected = np.array([stack + payoff for payoff in transcript.returns], dtype=np.float32)
        actual = np.array([player.stack for player in state.players], dtype=np.float32)
        final_stack_diffs.append(float(np.max(np.abs(actual - expected)) if len(actual) else 0.0))

    return ParityStats(
        hands=hands,
        max_abs_delta=max(contribution_diffs, default=0.0),
        mean_abs_final_delta=float(np.mean(final_stack_diffs) if final_stack_diffs else 0.0),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate engine parity against OpenSpiel universal poker"
    )
    parser.add_argument("--hands", type=int, default=50, help="Number of random hands to validate")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack per player")
    args = parser.parse_args()

    stats = run_parity(hands=args.hands, seed=args.seed, stack=args.stack)
    print(
        f"Validated {stats.hands} hands | max contribution delta {stats.max_abs_delta:.3g} | "
        f"mean final-stack delta {stats.mean_abs_final_delta:.3g}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
