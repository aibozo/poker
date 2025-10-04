"""Deterministic deck implementation for Hold'em."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable, List

SUITS = ["c", "d", "h", "s"]
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
FULL_DECK = [rank + suit for suit in SUITS for rank in RANKS]


@dataclass
class Deck:
    """Deck with RNG seed control."""

    seed: int
    rng: random.Random = field(init=False)
    cards: List[str] = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.cards = FULL_DECK.copy()
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = FULL_DECK.copy()
        self.rng.shuffle(self.cards)

    def draw(self, count: int = 1) -> List[str]:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count > len(self.cards):
            raise ValueError("not enough cards remaining")
        result = self.cards[:count]
        self.cards = self.cards[count:]
        return result

    def remaining(self) -> int:
        return len(self.cards)

    def peek(self, count: int = 1) -> Iterable[str]:
        return self.cards[:count]


__all__ = ["Deck", "FULL_DECK"]
