"""Street bucket heuristics for the prod_full abstraction profile."""

from __future__ import annotations

from typing import Sequence

from env.core.evaluator import HandRank, evaluate_best_five

_RANK_ORDER = "23456789TJQKA"
_RANK_VALUE = {rank: idx for idx, rank in enumerate(_RANK_ORDER)}


def _normalised_strength(rank: HandRank) -> float:
    base = float(min(rank.category, 8))
    bonus = 0.0
    for index, kicker in enumerate(rank.kickers):
        bonus += float(kicker + 2) / 14.0 / (index + 1)
    score = base + bonus
    return min(score / 9.0, 0.999)


def _strength_bin(rank: HandRank, bins: int) -> int:
    value = _normalised_strength(rank) * bins
    if value >= bins:
        return bins - 1
    return int(value)


def _has_flush_draw(board: Sequence[str], hole: Sequence[str]) -> bool:
    counts: dict[str, int] = {}
    for card in board:
        counts[card[1]] = counts.get(card[1], 0) + 1
    for card in hole:
        suit = card[1]
        counts[suit] = counts.get(suit, 0) + 1
        if counts[suit] >= 4:
            return True
    return False


def _has_open_straight_draw(board: Sequence[str], hole: Sequence[str]) -> bool:
    values = sorted({_RANK_VALUE[card[0]] for card in (*board, *hole)})
    if len(values) < 4:
        return False
    expanded = values[:]
    if 12 in values:  # Ace treated as low for wheel
        expanded.append(-1)
    expanded.sort()
    for idx in range(len(expanded) - 3):
        window = expanded[idx : idx + 4]
        if window[-1] - window[0] > 4:
            continue
        needed = [value for value in range(window[0], window[0] + 5) if value not in expanded]
        if 0 < len(needed) <= 2:
            return True
    return False


def flop_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category = min(rank.category, 7)
    draw = int(_has_flush_draw(board, hole) or _has_open_straight_draw(board, hole))
    strength = _strength_bin(rank, 8)
    base = category * 8 + strength
    return base + (64 if draw else 0)


def turn_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category = min(rank.category, 7)
    draw = int(_has_flush_draw(board, hole) or _has_open_straight_draw(board, hole))
    strength = _strength_bin(rank, 10)
    base = category * 10 + strength
    return base + (80 if draw else 0)


def _kicker_band(rank: HandRank) -> int:
    if not rank.kickers:
        return 0
    top = rank.kickers[0] + 2
    if top >= 14:
        return 4
    if top >= 12:
        return 3
    if top >= 10:
        return 2
    if top >= 8:
        return 1
    return 0


def _nut_distance_band(board: Sequence[str], hole: Sequence[str], rank: HandRank) -> int:
    board_rank = evaluate_best_five(tuple(board))
    if rank.category >= 7:
        return 0
    if rank.category == 6:
        return 1
    if rank.category == 5:
        return 1 if rank.kickers and rank.kickers[0] >= 10 else 2
    if rank.category == 4:
        return 2
    if rank.category == 3:
        return 3
    if rank.category == 2:
        return 3
    if rank.category == board_rank.category and rank.kickers == board_rank.kickers:
        return 4
    return 4


def river_bucket_id(board: Sequence[str], hole: Sequence[str]) -> int:
    rank = evaluate_best_five(tuple(hole) + tuple(board))
    category = min(rank.category, 7)
    nut_band = _nut_distance_band(board, hole, rank)
    kicker = _kicker_band(rank)
    return category * 25 + nut_band * 5 + kicker


__all__ = ["flop_bucket_id", "turn_bucket_id", "river_bucket_id"]
