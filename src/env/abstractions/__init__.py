"""Abstraction profile loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from . import dev_small, prod_full
from .registry import (
    DEFAULT_PROFILE_NAME,
    AbstractionProfile,
    ActionBucketProfile,
    CardBucketProfile,
    get_default_profile,
    load_abstraction_profile,
    preflop_bucket_id,
)

__all__ = [
    "AbstractionProfile",
    "ActionBucketProfile",
    "CardBucketProfile",
    "load_abstraction_profile",
    "get_default_profile",
    "DEFAULT_PROFILE_NAME",
    "preflop_bucket_id",
    "dev_small",
    "prod_full",
]


def load_profile(name: str, base_path: Optional[Path] = None) -> AbstractionProfile:
    """Backward-compatible wrapper for ``load_abstraction_profile``."""

    return load_abstraction_profile(name=name, base_path=base_path)


__all__.append("load_profile")
