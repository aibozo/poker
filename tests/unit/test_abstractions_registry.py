"""Tests for abstraction registry and action encoding integration."""

from __future__ import annotations

import math

from env.abstractions import DEFAULT_PROFILE_NAME, load_abstraction_profile, preflop_bucket_id
from env.core.engine import ActionType, PlayerAction
from infra.runtime import action_encoding


def test_dev_small_preflop_bucket_coverage() -> None:
    profile = load_abstraction_profile(DEFAULT_PROFILE_NAME)
    card_profile = profile.cards

    assert card_profile.preflop_bucket_count == 13
    combos = sum(len(bucket.combos) for bucket in card_profile.preflop_buckets)
    assert combos == 1326

    bucket = card_profile.preflop_bucket("Ad", "Ac")
    assert bucket.id == 0
    assert bucket.name == "premium_pairs"
    assert preflop_bucket_id(("Ac", "Ad"), card_profile) == bucket.id

    flop_spec = card_profile.street_bucket_spec("flop")
    assert flop_spec.bucket_count == 24
    assert flop_spec.parameters["draw_flags"] == ["straight", "flush"]


def test_action_encoding_matches_action_profile() -> None:
    action_profile = action_encoding.get_action_profile()
    assert tuple(action_profile.bet_buckets_bb) == (0.5, 1.0, 1.5)
    assert tuple(action_profile.raise_buckets_bb) == (0.75, 1.5, 2.5)

    # Bet buckets are expressed in big-blind multiples.
    assert action_encoding.size_bucket(50, 100) == 0  # 0.5 bb
    assert action_encoding.size_bucket(150, 100) == 2  # 1.5 bb
    assert action_encoding.size_bucket(300, 100) == 3  # > 1.5 bb

    bet_action = PlayerAction(seat=0, action_type=ActionType.BET, amount=50)
    raise_action = PlayerAction(seat=0, action_type=ActionType.RAISE, amount=200)
    all_in_action = PlayerAction(seat=0, action_type=ActionType.ALL_IN, amount=10_000)

    assert action_encoding.legal_action_index(bet_action, 100) == action_encoding.BET_BASE_INDEX
    assert action_encoding.legal_action_index(raise_action, 100) == (
        action_encoding.RAISE_BASE_INDEX + 2
    )
    assert action_encoding.legal_action_index(all_in_action, 100) == action_encoding.ALL_IN_INDEX

    metadata = action_encoding.encode_action_metadata(raise_action, 100)
    assert metadata["bucket"] == 2
    assert math.isclose(metadata["amount"], 200.0)
    assert metadata["type"] == "raise"


def test_prod_full_profile_loads() -> None:
    profile = load_abstraction_profile("prod_full")
    card_profile = profile.cards

    assert card_profile.preflop_bucket_count == 169
    combos = sum(len(bucket.combos) for bucket in card_profile.preflop_buckets)
    assert combos == 1326

    flop_spec = card_profile.street_bucket_spec("flop")
    turn_spec = card_profile.street_bucket_spec("turn")
    river_spec = card_profile.street_bucket_spec("river")

    assert flop_spec.bucket_count == 128
    assert flop_spec.parameters["strength_bins"] == 8
    assert turn_spec.bucket_count == 160
    assert turn_spec.parameters["strength_bins"] == 10
    assert river_spec.bucket_count == 200
    assert river_spec.parameters["nut_distance_bins"] == 5

    action_profile = profile.actions
    assert tuple(action_profile.bet_buckets_bb) == (0.33, 0.5, 0.75, 1.0, 1.5, 2.25)
    assert tuple(action_profile.raise_buckets_bb) == (0.5, 1.0, 1.5, 2.5, 4.0)
