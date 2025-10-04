"""Exercise observation builders with dev_small abstraction buckets."""

from __future__ import annotations

import numpy as np

from env.abstractions import get_default_profile
from env.core.engine import TableConfig, TableState, initialize_table
from env.observers.private import build_private_observation
from env.observers.public import build_public_observation


def _initial_state(num_players: int = 6) -> TableState:
    stacks = [200] * num_players
    config = TableConfig(max_players=6, big_blind=2, small_blind=1)
    state = initialize_table(stacks=stacks, button_index=0, config=config, seed=123)
    return state


def test_private_observation_emits_bucket_id() -> None:
    state = _initial_state()
    profile = get_default_profile().cards
    obs = build_private_observation(state, 0, card_profile=profile)
    feature_map = {name: idx for idx, name in enumerate(obs.spec.features)}
    for name in (
        "hero_preflop_bucket",
        "hero_flop_bucket",
        "hero_turn_bucket",
        "hero_river_bucket",
    ):
        assert name in feature_map
    vec = obs.values[
        [
            feature_map[name]
            for name in (
                "hero_preflop_bucket",
                "hero_flop_bucket",
                "hero_turn_bucket",
                "hero_river_bucket",
            )
        ]
    ]
    assert vec[0] >= 0.0
    assert vec[1] == -1.0  # no flop yet
    assert vec[2] == -1.0
    assert vec[3] == -1.0


def test_public_observation_contains_bucket_vector() -> None:
    state = _initial_state()
    profile = get_default_profile().cards
    obs = build_public_observation(state, card_profile=profile)
    names = list(obs.spec.features)
    start = names.index("seat_preflop_bucket_0")
    buckets = {
        "preflop": obs.values[start : start + 6],
        "flop": obs.values[start + 6 : start + 12],
        "turn": obs.values[start + 12 : start + 18],
        "river": obs.values[start + 18 : start + 24],
    }
    assert buckets["preflop"].shape == (6,)
    assert np.all(buckets["preflop"] >= -1.0)
    assert np.all(buckets["flop"] == -1.0)
