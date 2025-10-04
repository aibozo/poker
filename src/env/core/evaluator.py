"""Hand evaluation utilities for No-Limit Hold'em."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

RANK_ORDER = "23456789TJQKA"
RANK_VALUE = {rank: index for index, rank in enumerate(RANK_ORDER)}
CATEGORY_NAMES = (
    "high_card",
    "pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
)


@dataclass(frozen=True, order=True)
class HandRank:
    """Comparable representation of a poker hand."""

    category: int
    kickers: Tuple[int, ...]

    def label(self) -> str:
        return CATEGORY_NAMES[self.category]


def evaluate_best_five(cards: Sequence[str]) -> HandRank:
    """Evaluate the best five-card combination from up to seven cards."""

    if len(cards) < 5:
        raise ValueError("Need at least five cards to evaluate a hand")
    best: HandRank | None = None
    for combo in itertools.combinations(cards, 5):
        current = _evaluate_five_card(combo)
        if best is None or current > best:
            best = current
    if best is None:
        raise AssertionError("Failed to evaluate hand")
    return best


def evaluate_player(hole: Sequence[str], board: Sequence[str]) -> HandRank:
    """Evaluate a player's best hand given hole cards and the board."""

    cards = tuple(hole) + tuple(board)
    return evaluate_best_five(cards)


def _evaluate_five_card(cards: Iterable[str]) -> HandRank:
    ranks = sorted((RANK_VALUE[c[0]] for c in cards), reverse=True)
    suits = [c[1] for c in cards]

    rank_counts: dict[int, int] = {}
    for value in ranks:
        rank_counts[value] = rank_counts.get(value, 0) + 1

    is_flush = len(set(suits)) == 1
    is_straight, straight_high = _detect_straight(ranks)

    if is_flush and is_straight:
        return HandRank(8, (straight_high,))

    count_items = sorted(rank_counts.items(), key=lambda item: (-item[1], -item[0]))
    counts = [count for _, count in count_items]
    primary = count_items[0][0]

    if counts[0] == 4:
        kicker = max(value for value in ranks if value != primary)
        return HandRank(7, (primary, kicker))

    if counts[0] == 3 and len(count_items) > 1 and count_items[1][1] >= 2:
        pair_rank = count_items[1][0]
        return HandRank(6, (primary, pair_rank))

    if is_flush:
        return HandRank(5, tuple(ranks))

    if is_straight:
        return HandRank(4, (straight_high,))

    if counts[0] == 3:
        kickers = sorted((value for value in ranks if value != primary), reverse=True)
        return HandRank(3, (primary, *kickers))

    if counts[0] == 2:
        pair_ranks = [rank for rank, count in count_items if count == 2]
        if len(pair_ranks) >= 2:
            top_pair, second_pair = pair_ranks[:2]
            kicker = max(value for value in ranks if value not in pair_ranks[:2])
            return HandRank(2, (top_pair, second_pair, kicker))
        kicker_values = sorted((value for value in ranks if value != primary), reverse=True)
        return HandRank(1, (primary, *kicker_values))

    return HandRank(0, tuple(ranks))


def _detect_straight(ranks: Sequence[int]) -> tuple[bool, int]:
    unique = sorted(set(ranks), reverse=True)
    if len(unique) < 5:
        return False, 0

    # Handle wheel straight
    if set(unique).issuperset({12, 3, 2, 1, 0}):
        return True, 3  # Five-high straight highest rank treated as 3 (five)

    for start in range(len(unique) - 4):
        window = unique[start : start + 5]
        if window[0] - window[4] == 4:
            return True, window[0]
    return False, 0


__all__ = ["HandRank", "evaluate_player", "evaluate_best_five"]
