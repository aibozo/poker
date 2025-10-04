"""Public observation builder for Hold'em table state."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np

from env.abstractions import CardBucketProfile, dev_small, get_default_profile, prod_full
from env.core.constants import MAX_PLAYERS
from env.core.deck import FULL_DECK
from env.core.engine import TableState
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
STREET_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"street_{street.name.lower()}" for street in STREET_ORDER
)
PLAYER_STATUS_FIELDS: tuple[str, ...] = (
    "stack_bb",
    "bet_bb",
    "contrib_bb",
    "is_button",
    "status_active",
    "status_folded",
    "status_all_in",
    "status_out",
)
PLAYER_FEATURE_NAMES: tuple[str, ...] = tuple(
    build_feature_names("seat", PLAYER_STATUS_FIELDS, MAX_PLAYERS)
)
AGGRESSOR_FEATURE_NAMES: tuple[str, ...] = tuple(
    f"last_aggressor_{idx}" for idx in range(MAX_PLAYERS)
)
ACTING_FEATURE_NAMES: tuple[str, ...] = tuple(f"acting_index_{idx}" for idx in range(MAX_PLAYERS))
PLAYER_BUCKET_FEATURES: tuple[str, ...] = tuple(
    f"seat_{street}_bucket_{idx}"
    for street in ("preflop", "flop", "turn", "river")
    for idx in range(MAX_PLAYERS)
)

PUBLIC_FEATURES: tuple[str, ...] = (
    STREET_FEATURE_NAMES
    + BOARD_FEATURE_NAMES
    + (
        "pot_bb",
        "current_bet_bb",
        "min_raise_to_bb",
        "last_raise_size_bb",
        "board_cards_dealt",
    )
    + AGGRESSOR_FEATURE_NAMES
    + ACTING_FEATURE_NAMES
    + PLAYER_FEATURE_NAMES
    + PLAYER_BUCKET_FEATURES
)

PUBLIC_OBSERVATION_SPEC = ObservationSpec(
    name="public",
    size=len(PUBLIC_FEATURES),
    features=PUBLIC_FEATURES,
)


def _encode_board(board: Iterable[str]) -> np.ndarray:
    return encode_cards(tuple(board))


def _resolve_card_profile(profile: CardBucketProfile | None = None) -> CardBucketProfile:
    if profile is not None:
        return profile
    return get_default_profile().cards


def _street_bucket_module(profile: CardBucketProfile) -> object:
    return _BUCKET_MODULES.get(profile.name, dev_small)


def _encode_players(state: TableState, profile: CardBucketProfile) -> np.ndarray:
    big_blind = state.config.big_blind
    button = state.button_index
    encoded: List[np.ndarray] = []
    bucket_matrix = [[-1.0 for _ in range(MAX_PLAYERS)] for _ in range(4)]
    bucket_module = _street_bucket_module(profile)
    for seat in range(MAX_PLAYERS):
        if seat < len(state.players):
            player = state.players[seat]
            encoded.append(
                encode_player_block(player, is_button=seat == button, big_blind=big_blind)
            )
            hole = player.hole_cards
            if len(hole) >= 2:
                bucket_matrix[0][seat] = float(profile.preflop_bucket_id(hole[0], hole[1]))
                if len(state.board) >= 3:
                    bucket_matrix[1][seat] = float(
                        bucket_module.flop_bucket_id(state.board[:3], hole)
                    )
                if len(state.board) >= 4:
                    bucket_matrix[2][seat] = float(
                        bucket_module.turn_bucket_id(state.board[:4], hole)
                    )
                if len(state.board) >= 5:
                    bucket_matrix[3][seat] = float(
                        bucket_module.river_bucket_id(state.board[:5], hole)
                    )
        else:
            encoded.append(empty_player_block())
    bucket_vec = np.array(bucket_matrix, dtype=np.float32).reshape(-1)
    return concat((*encoded, bucket_vec))


def build_public_observation(
    state: TableState,
    *,
    card_profile: CardBucketProfile | None = None,
) -> Observation:
    """Encode immutable public information for the current table state."""

    big_blind = state.config.big_blind
    street_one_hot = one_hot(STREET_ORDER.index(state.street), len(STREET_ORDER))
    board_vec = _encode_board(state.board)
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
    last_aggressor = one_hot(state.last_aggressor, MAX_PLAYERS)
    acting = one_hot(state.acting_index, MAX_PLAYERS)
    profile = _resolve_card_profile(card_profile)
    players_vec = _encode_players(state, profile)
    return build_observation(
        PUBLIC_OBSERVATION_SPEC,
        (street_one_hot, board_vec, scalars, last_aggressor, acting, players_vec),
    )


__all__ = ["build_public_observation", "PUBLIC_OBSERVATION_SPEC"]
_BUCKET_MODULES = {
    "dev_small": dev_small,
    "prod_full": prod_full,
}
