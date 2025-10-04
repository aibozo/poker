"""Shared helpers for encoding legal actions into advantage vector slots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from env.abstractions import ActionBucketProfile, load_abstraction_profile
from env.core.engine import ActionType, PlayerAction

DEFAULT_ABSTRACTION = "dev_small"

ADVANTAGE_VECTOR_DIM = 32
BET_BUCKET_THRESHOLDS: tuple[float, ...]
RAISE_BUCKET_THRESHOLDS: tuple[float, ...]
BET_BASE_INDEX: int
RAISE_BASE_INDEX: int
ALL_IN_INDEX: Optional[int]
_ACTION_PROFILE: ActionBucketProfile


def _configure_from_profile(profile: ActionBucketProfile) -> None:
    global _ACTION_PROFILE
    global BET_BUCKET_THRESHOLDS
    global RAISE_BUCKET_THRESHOLDS
    global BET_BASE_INDEX
    global RAISE_BASE_INDEX
    global ALL_IN_INDEX
    global ADVANTAGE_VECTOR_DIM

    _ACTION_PROFILE = profile
    BET_BUCKET_THRESHOLDS = tuple(profile.bet_buckets_bb)
    RAISE_BUCKET_THRESHOLDS = tuple(profile.raise_buckets_bb)
    BET_BASE_INDEX = len(profile.base_actions)
    RAISE_BASE_INDEX = BET_BASE_INDEX + len(BET_BUCKET_THRESHOLDS)

    tail = len(RAISE_BUCKET_THRESHOLDS)
    if profile.all_in_enabled:
        ALL_IN_INDEX = RAISE_BASE_INDEX + tail
        total = ALL_IN_INDEX + 1
    else:
        ALL_IN_INDEX = None
        total = RAISE_BASE_INDEX + tail

    ADVANTAGE_VECTOR_DIM = max(ADVANTAGE_VECTOR_DIM, total)


def _load_default_profile() -> ActionBucketProfile:
    profile = load_abstraction_profile(DEFAULT_ABSTRACTION).actions
    _configure_from_profile(profile)
    return profile


_ACTION_PROFILE = _load_default_profile()


def set_active_action_profile(
    profile: ActionBucketProfile | str,
    *,
    base_path: Optional[Path] = None,
) -> None:
    """Override the active action bucket profile used for encoding."""

    if isinstance(profile, str):
        resolved = load_abstraction_profile(profile, base_path).actions
    else:
        resolved = profile
    _configure_from_profile(resolved)


def get_action_profile() -> ActionBucketProfile:
    """Return the currently active action profile."""

    return _ACTION_PROFILE


def size_bucket(amount: float | None, big_blind: int) -> int:
    if amount is None or big_blind <= 0:
        return 0
    bb = max(float(big_blind), 1.0)
    ratio = float(amount) / bb
    for idx, threshold in enumerate(BET_BUCKET_THRESHOLDS):
        if ratio <= threshold:
            return idx
    return len(BET_BUCKET_THRESHOLDS)


def _raise_bucket(amount: float | None, big_blind: int) -> int:
    if amount is None or big_blind <= 0:
        return 0
    bb = max(float(big_blind), 1.0)
    ratio = float(amount) / bb
    for idx, threshold in enumerate(RAISE_BUCKET_THRESHOLDS):
        if ratio <= threshold:
            return idx
    return len(RAISE_BUCKET_THRESHOLDS)


def legal_action_index(action: PlayerAction, big_blind: int) -> int:
    if action.action_type == ActionType.FOLD:
        return 0
    if action.action_type == ActionType.CHECK:
        return 1
    if action.action_type == ActionType.CALL:
        return 2
    if action.action_type == ActionType.BET:
        return BET_BASE_INDEX + size_bucket(action.amount, big_blind)
    if action.action_type == ActionType.RAISE:
        return RAISE_BASE_INDEX + _raise_bucket(action.amount, big_blind)
    if action.action_type == ActionType.ALL_IN:
        if ALL_IN_INDEX is not None:
            return ALL_IN_INDEX
        return RAISE_BASE_INDEX + len(RAISE_BUCKET_THRESHOLDS)
    return 0


def encode_action_metadata(
    action: PlayerAction, big_blind: int
) -> dict[str, float | int | None | str]:
    index = legal_action_index(action, big_blind)
    bucket = None
    if action.action_type == ActionType.BET:
        bucket = size_bucket(action.amount, big_blind)
    elif action.action_type == ActionType.RAISE:
        bucket = _raise_bucket(action.amount, big_blind)
    return {
        "type": action.action_type.name.lower(),
        "amount": float(action.amount) if action.amount is not None else None,
        "index": index,
        "bucket": bucket,
    }


__all__ = [
    "ADVANTAGE_VECTOR_DIM",
    "BET_BASE_INDEX",
    "BET_BUCKET_THRESHOLDS",
    "RAISE_BASE_INDEX",
    "ALL_IN_INDEX",
    "size_bucket",
    "legal_action_index",
    "encode_action_metadata",
    "get_action_profile",
    "set_active_action_profile",
]
