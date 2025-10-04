"""Utility helpers for observation encodings."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from env.core.constants import PlayerStatus, Street
from env.core.deck import FULL_DECK
from env.core.engine import PlayerState
from env.observers.schema import Observation, ObservationSpec, concat, one_hot

CARD_TO_INDEX = {card: idx for idx, card in enumerate(FULL_DECK)}
STATUS_ORDER: tuple[PlayerStatus, ...] = (
    PlayerStatus.ACTIVE,
    PlayerStatus.FOLDED,
    PlayerStatus.ALL_IN,
    PlayerStatus.OUT,
)
STREET_ORDER: tuple[Street, ...] = (
    Street.PREFLOP,
    Street.FLOP,
    Street.TURN,
    Street.RIVER,
    Street.SHOWDOWN,
)


def encode_cards(cards: Sequence[str]) -> np.ndarray:
    """Encode a collection of cards as a 52-length multi-hot vector."""

    vec = np.zeros(len(FULL_DECK), dtype=np.float32)
    for card in cards:
        try:
            vec[CARD_TO_INDEX[card]] = 1.0
        except KeyError as exc:  # pragma: no cover - developer error guard
            raise ValueError(f"unknown card string '{card}'") from exc
    return vec


def normalize_amount(amount: int, big_blind: int) -> float:
    """Normalize chip amounts by the big blind (avoid division by zero)."""

    scale = max(1, big_blind)
    return float(amount) / float(scale)


def encode_player_block(player: PlayerState, *, is_button: bool, big_blind: int) -> np.ndarray:
    """Encode per-seat numerical/status features."""

    status_vec = one_hot(STATUS_ORDER.index(player.status), len(STATUS_ORDER))
    return concat(
        (
            np.array(
                [
                    normalize_amount(player.stack, big_blind),
                    normalize_amount(player.bet, big_blind),
                    normalize_amount(player.contribution, big_blind),
                    float(is_button),
                ],
                dtype=np.float32,
            ),
            status_vec,
        )
    )


def build_feature_names(prefix: str, fields: Sequence[str], count: int) -> list[str]:
    """Generate repeated feature names per entity."""

    names: list[str] = []
    for idx in range(count):
        for field in fields:
            names.append(f"{prefix}{idx}_{field}")
    return names


def empty_player_block() -> np.ndarray:
    """Return an encoded block for an unused seat."""

    block = np.zeros(4 + len(STATUS_ORDER), dtype=np.float32)
    # Mark unused seat as OUT to maintain rotational invariance downstream.
    block[4 + STATUS_ORDER.index(PlayerStatus.OUT)] = 1.0
    return block


def build_observation(spec: ObservationSpec, components: Iterable[np.ndarray]) -> Observation:
    """Assemble an observation from components under a spec."""

    return Observation(spec=spec, values=concat(tuple(components)))


__all__ = [
    "Observation",
    "ObservationSpec",
    "CARD_TO_INDEX",
    "STATUS_ORDER",
    "STREET_ORDER",
    "encode_cards",
    "encode_player_block",
    "build_feature_names",
    "empty_player_block",
    "build_observation",
    "normalize_amount",
]
