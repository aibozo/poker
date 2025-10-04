"""League scheduling utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class OpponentSpec:
    """Definition of an opponent participating in the league."""

    name: str
    policy_path: str
    weight: float = 1.0
    kind: str = "fixed"


@dataclass
class Matchup:
    """A scheduled block of hands between two opponents."""

    hero: str
    villain: str
    seed: int
    hands: int


def build_schedule(
    opponents: Iterable[OpponentSpec], hands: int, seed_fn: Callable[[str, str], int]
) -> List[Matchup]:
    """Construct a simple round-robin schedule using the provided seed function."""

    specs = list(opponents)
    matchups: List[Matchup] = []
    for hero in specs:
        for villain in specs:
            if hero.name == villain.name:
                continue
            match_seed = seed_fn(hero.name, villain.name)
            matchups.append(
                Matchup(hero=hero.name, villain=villain.name, seed=match_seed, hands=hands)
            )
    return matchups


__all__ = ["OpponentSpec", "Matchup", "build_schedule"]
