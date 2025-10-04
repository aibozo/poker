"""Runtime heuristics for the dev_small street bucket profile."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from env.core.evaluator import HandRank, evaluate_best_five

RANK_MAP = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
CATEGORY_TO_BAND = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
}
KICKER_BANDS = (9, 12)


def _category_band(rank: HandRank) -> int:
    return CATEGORY_TO_BAND.get(rank.category, 0)


def _top_kicker_band(rank: HandRank) -> int:
    if not rank.kickers:
        return 0
    top = rank.kickers[0]
    if top <= KICKER_BANDS[0]:
        return 0
    if top <= KICKER_BANDS[1]:
        return 1
    return 2


def _has_straight_draw(board: Sequence[str], hole: Sequence[str]) -> bool:
    cards = set(card[0] for card in tuple(board) + tuple(hole))
    values = sorted({RANK_MAP[c] for c in cards})
    for offset in range(len(values) - 3):
        window = values[offset : offset + 4]
        if window[-1] - window[0] <= 4:
            missing = {value for value in range(window[0], window[0] + 5) if value not in window}
            if missing:
                return True
    return False


def _has_flush_draw(board: Sequence[str], hole: Sequence[str]) -> bool:
    suits = {}
    for card in board:
        suits[card[1]] = suits.get(card[1], 0) + 1
    for card in hole:
        suits[card[1]] = suits.get(card[1], 0) + 1
        if suits[card[1]] >= 4:
            return True
    return False


def flop_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    """Assign a dev_small flop bucket id."""

    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category_band = _category_band(rank)
    kicker_band = _top_kicker_band(rank)
    straight_draw = int(_has_straight_draw(board, hole))
    flush_draw = int(_has_flush_draw(board, hole))
    draw_index = straight_draw + flush_draw * 2
    bucket = category_band * 3 + kicker_band
    bucket = bucket * 4 + draw_index
    return min(bucket, 23)


def _compute_equity_rollout(hole: Sequence[str], board: Sequence[str], trials: int = 100) -> float:
    deck = [f"{rank}{suit}" for rank in "23456789TJQKA" for suit in "cdhs"]
    used = set(hole) | set(board)
    remaining = [card for card in deck if card not in used]
    rng = np.random.default_rng(12345)
    wins = 0
    total = 0
    for _ in range(trials):
        sampled = rng.choice(remaining, size=2, replace=False)
        rivers = tuple(sampled)
        rank = evaluate_best_five(tuple(hole) + tuple(board) + rivers)
        wins += rank.category
        total += 1
    return wins / max(total, 1)


def turn_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category_band = _category_band(rank)
    equity = _compute_equity_rollout(hole, board)
    if equity < 3:
        equity_band = 0
    elif equity < 5:
        equity_band = 1
    else:
        equity_band = 2
    return min(category_band * 3 + equity_band, 19)


def river_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category_band = _category_band(rank)
    kicker_band = _top_kicker_band(rank)
    return min(category_band * 3 + kicker_band, 14)


__all__ = [
    "flop_bucket_id",
    "turn_bucket_id",
    "river_bucket_id",
]
