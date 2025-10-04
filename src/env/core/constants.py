"""Constants and enumerations for the poker environment."""

from __future__ import annotations

from enum import Enum, auto


class Street(Enum):
    """Betting streets for No-Limit Hold'em."""

    PREFLOP = auto()
    FLOP = auto()
    TURN = auto()
    RIVER = auto()
    SHOWDOWN = auto()


class PlayerStatus(Enum):
    """High-level lifecycle states for a seat."""

    ACTIVE = auto()
    FOLDED = auto()
    ALL_IN = auto()
    OUT = auto()


class ActionType(Enum):
    """Supported player actions."""

    FOLD = auto()
    CHECK = auto()
    CALL = auto()
    BET = auto()
    RAISE = auto()
    ALL_IN = auto()


DEFAULT_SMALL_BLIND = 1
DEFAULT_BIG_BLIND = 2
MAX_PLAYERS = 6

__all__ = [
    "Street",
    "PlayerStatus",
    "ActionType",
    "DEFAULT_SMALL_BLIND",
    "DEFAULT_BIG_BLIND",
    "MAX_PLAYERS",
]
