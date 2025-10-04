"""Private (player-centric) observation builder."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from env.abstractions import CardBucketProfile, dev_small, get_default_profile, prod_full
from env.core.constants import MAX_PLAYERS
from env.core.deck import FULL_DECK
from env.core.engine import PlayerState, TableState
from env.observers.schema import Observation, ObservationSpec, concat, one_hot
from env.observers.utils import (
    STREET_ORDER,
    build_feature_names,
    build_observation,
    empty_player_block,
    encode_cards,
    encode_player_block,
    normalize_amount,
)

BOARD_FEATURE_NAMES: tuple[str, ...] = tuple(f"board_{card.lower()}" for card in FULL_DECK)
HOLE_FEATURE_NAMES: tuple[str, ...] = tuple(f"hero_hole_{card.lower()}" for card in FULL_DECK)
STREET_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"street_{street.name.lower()}" for street in STREET_ORDER
)
RELATIVE_FIELDS: tuple[str, ...] = (
    "stack_bb",
    "bet_bb",
    "contrib_bb",
    "is_button",
    "status_active",
    "status_folded",
    "status_all_in",
    "status_out",
)
RELATIVE_PLAYER_NAMES: tuple[str, ...] = tuple(
    build_feature_names("rel_seat", RELATIVE_FIELDS, MAX_PLAYERS)
)
RELATIVE_ROLE_FIELDS: tuple[str, ...] = tuple(f"acting_rel_{idx}" for idx in range(MAX_PLAYERS))
RELATIVE_AGGR_FIELDS: tuple[str, ...] = tuple(
    f"last_aggressor_rel_{idx}" for idx in range(MAX_PLAYERS)
)
HERO_SEAT_FEATURES: tuple[str, ...] = tuple(f"hero_abs_seat_{idx}" for idx in range(MAX_PLAYERS))
HERO_BUCKET_FEATURES: tuple[str, ...] = (
    "hero_preflop_bucket",
    "hero_flop_bucket",
    "hero_turn_bucket",
    "hero_river_bucket",
)

PRIVATE_FEATURES: tuple[str, ...] = (
    STREET_FEATURE_NAMES
    + BOARD_FEATURE_NAMES
    + (
        "pot_bb",
        "current_bet_bb",
        "min_raise_to_bb",
        "last_raise_size_bb",
        "board_cards_dealt",
    )
    + RELATIVE_ROLE_FIELDS
    + RELATIVE_AGGR_FIELDS
    + HERO_SEAT_FEATURES
    + HERO_BUCKET_FEATURES
    + RELATIVE_PLAYER_NAMES
    + HOLE_FEATURE_NAMES
)

PRIVATE_OBSERVATION_SPEC = ObservationSpec(
    name="private",
    size=len(PRIVATE_FEATURES),
    features=PRIVATE_FEATURES,
)


def _relative_index(raw_index: int | None, seat: int, num_players: int) -> int | None:
    if raw_index is None:
        return None
    if raw_index >= num_players:
        return None
    rel = (raw_index - seat) % MAX_PLAYERS
    return rel


def _encode_relative_players(state: TableState, seat: int) -> np.ndarray:
    big_blind = state.config.big_blind
    button = state.button_index
    encoded: List[np.ndarray] = []
    num_players = len(state.players)
    for offset in range(MAX_PLAYERS):
        idx = (seat + offset) % MAX_PLAYERS
        if idx < num_players:
            player = state.players[idx]
            encoded.append(
                encode_player_block(player, is_button=idx == button, big_blind=big_blind)
            )
        else:
            encoded.append(empty_player_block())
    return concat(encoded)


def _resolve_card_profile(profile: CardBucketProfile | None = None) -> CardBucketProfile:
    if profile is not None:
        return profile
    return get_default_profile().cards


def _hero_bucket_vector(
    profile: CardBucketProfile,
    board: Sequence[str],
    hole: Sequence[str],
) -> np.ndarray:
    values = [-1.0, -1.0, -1.0, -1.0]
    if len(hole) >= 2:
        values[0] = float(profile.preflop_bucket_id(hole[0], hole[1]))
    bucket_module = _BUCKET_MODULES.get(profile.name, dev_small)
    if len(board) >= 3:
        values[1] = float(bucket_module.flop_bucket_id(board[:3], hole))
    if len(board) >= 4:
        values[2] = float(bucket_module.turn_bucket_id(board[:4], hole))
    if len(board) >= 5:
        values[3] = float(bucket_module.river_bucket_id(board[:5], hole))
    return np.array(values, dtype=np.float32)


def build_private_observation(
    state: TableState,
    seat: int,
    *,
    card_profile: CardBucketProfile | None = None,
) -> Observation:
    """Return player-centric observation with hero-relative features."""

    if not (0 <= seat < len(state.players)):
        raise ValueError(f"seat {seat} out of range for {len(state.players)} players")

    hero: PlayerState = state.players[seat]
    big_blind = state.config.big_blind
    street_one_hot = one_hot(STREET_ORDER.index(state.street), len(STREET_ORDER))
    board_vec = encode_cards(state.board)
    scalars = np.array(
        [
            normalize_amount(state.pot, big_blind),
            normalize_amount(state.current_bet, big_blind),
            normalize_amount(state.min_raise_to, big_blind),
            normalize_amount(state.last_raise_size, big_blind),
            float(len(state.board)),
        ],
        dtype=np.float32,
    )
    rel_acting = one_hot(_relative_index(state.acting_index, seat, len(state.players)), MAX_PLAYERS)
    rel_aggressor = one_hot(
        _relative_index(state.last_aggressor, seat, len(state.players)), MAX_PLAYERS
    )
    hero_abs_seat = one_hot(seat, MAX_PLAYERS)
    players_vec = _encode_relative_players(state, seat)
    hole_vec = encode_cards(hero.hole_cards)

    profile = _resolve_card_profile(card_profile)
    bucket_vec = _hero_bucket_vector(profile, tuple(state.board), hero.hole_cards)
    return build_observation(
        PRIVATE_OBSERVATION_SPEC,
        (
            street_one_hot,
            board_vec,
            scalars,
            rel_acting,
            rel_aggressor,
            hero_abs_seat,
            bucket_vec,
            players_vec,
            hole_vec,
        ),
    )


__all__ = ["build_private_observation", "PRIVATE_OBSERVATION_SPEC"]
_BUCKET_MODULES = {
    "dev_small": dev_small,
    "prod_full": prod_full,
}
