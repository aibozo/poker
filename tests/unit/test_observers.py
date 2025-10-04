from __future__ import annotations

import numpy as np
import pytest

from env.core.constants import ActionType
from env.core.engine import PlayerAction, TableConfig, apply_action, initialize_table
from env.observers import (
    PRIVATE_OBSERVATION_SPEC,
    PUBLIC_OBSERVATION_SPEC,
    build_private_observation,
    build_public_observation,
)


@pytest.fixture()
def preflop_state():
    """Return a preflop state after a raise/call sequence."""

    cfg = TableConfig(deterministic_shuffle=True)
    state = initialize_table([200] * 6, button_index=5, config=cfg, seed=7)

    # Seat 2 (UTG) raises to 6
    state = apply_action(
        state, PlayerAction(seat=state.acting_index, action_type=ActionType.RAISE, amount=6)
    )
    # Seat 3 folds
    state = apply_action(state, PlayerAction(seat=state.acting_index, action_type=ActionType.FOLD))
    # Seat 4 calls the raise
    state = apply_action(state, PlayerAction(seat=state.acting_index, action_type=ActionType.CALL))
    return cfg, state


def test_public_observation_encodes_preflop_metadata(preflop_state) -> None:
    _, state = preflop_state
    obs = build_public_observation(state)

    assert obs.size == PUBLIC_OBSERVATION_SPEC.size

    feature_index = PUBLIC_OBSERVATION_SPEC.features.index

    # Street should be PREFLOP one-hot encoded
    assert np.isclose(obs.values[feature_index("street_preflop")], 1.0)
    assert np.isclose(obs.values[feature_index("street_flop")], 0.0)

    # Pot (15 chips) normalized by big blind (2) => 7.5
    pot_idx = feature_index("pot_bb")
    assert np.isclose(obs.values[pot_idx], 7.5)

    # Current bet is 6 chips => 3 big blinds
    current_bet_idx = feature_index("current_bet_bb")
    assert np.isclose(obs.values[current_bet_idx], 3.0)

    # Last aggressor is seat 2
    assert np.isclose(obs.values[feature_index("last_aggressor_2")], 1.0)

    # Next to act is seat 5 after the call
    assert np.isclose(obs.values[feature_index("acting_index_5")], 1.0)

    # Verify player block encoding for seat 2 (raiser)
    seat2_stack_idx = feature_index("seat2_stack_bb")
    seat2_status_folded_idx = feature_index("seat2_status_folded")
    assert np.isclose(obs.values[seat2_stack_idx], (200 - 6) / 2)
    assert np.isclose(obs.values[seat2_status_folded_idx], 0.0)

    # Seat 3 folded
    seat3_status_folded_idx = feature_index("seat3_status_folded")
    assert np.isclose(obs.values[seat3_status_folded_idx], 1.0)


def test_private_observation_rotates_relative_perspective(preflop_state) -> None:
    _, state = preflop_state
    hero_seat = 2
    obs = build_private_observation(state, hero_seat)

    assert obs.size == PRIVATE_OBSERVATION_SPEC.size

    feature_index = PRIVATE_OBSERVATION_SPEC.features.index

    # Acting player relative index should be 3 seats ahead (seat 5 abs => rel 3)
    assert np.isclose(obs.values[feature_index("acting_rel_3")], 1.0)

    # Hero is last aggressor (relative index 0)
    assert np.isclose(obs.values[feature_index("last_aggressor_rel_0")], 1.0)

    # Hero absolute seat encoding
    assert np.isclose(obs.values[feature_index("hero_abs_seat_2")], 1.0)

    # First relative seat block corresponds to hero stack (194 chips => 97 bb)
    hero_stack_idx = feature_index("rel_seat0_stack_bb")
    assert np.isclose(obs.values[hero_stack_idx], 97.0)

    # Relative seat 1 corresponds to absolute seat 3 which folded
    rel1_folded_idx = feature_index("rel_seat1_status_folded")
    assert np.isclose(obs.values[rel1_folded_idx], 1.0)

    # Hero hole cards encoded (two ones)
    hero_cards = state.players[hero_seat].hole_cards
    ones = [obs.values[feature_index(f"hero_hole_{card.lower()}")] for card in hero_cards]
    assert np.allclose(ones, np.ones_like(ones))


def test_private_observation_invalid_seat_raises(preflop_state) -> None:
    _, state = preflop_state
    with pytest.raises(ValueError):
        build_private_observation(state, seat=10)
