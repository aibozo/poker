"""Load abstraction manifests (card and action buckets)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

DEFAULT_PROFILE_NAME = "dev_small"

_RANK_ORDER = "23456789TJQKA"
_SUIT_ORDER = "cdhs"
_RANK_VALUE = {rank: idx for idx, rank in enumerate(_RANK_ORDER)}
_SUIT_VALUE = {suit: idx for idx, suit in enumerate(_SUIT_ORDER)}


class AbstractionLoadError(RuntimeError):
    """Raised when abstraction assets are missing or inconsistent."""


@dataclass(frozen=True)
class PreflopBucket:
    """Single preflop bucket definition."""

    id: int
    name: str
    description: str
    combos: Tuple[str, ...]


@dataclass(frozen=True)
class CardBucketProfile:
    """Card buckets grouped by street."""

    name: str
    version: int
    preflop_buckets: Tuple[PreflopBucket, ...]
    street_counts: Mapping[str, int]
    flop_parameters: Mapping[str, object]
    turn_parameters: Mapping[str, object]
    river_parameters: Mapping[str, object]
    street_specs: Mapping[str, "StreetBucketSpec"]
    _combo_index: Mapping[str, int]

    def preflop_bucket_id(self, card_a: str, card_b: str) -> int:
        """Return the bucket id for the given two-card hole combination."""

        combo = _canonical_combo(card_a, card_b)
        try:
            return int(self._combo_index[combo])
        except KeyError as error:  # pragma: no cover - defensive
            raise KeyError(f"Unknown combination {combo!r} for profile {self.name!r}") from error

    def preflop_bucket(self, card_a: str, card_b: str) -> PreflopBucket:
        """Return the bucket metadata for the given two-card combination."""

        bucket_id = self.preflop_bucket_id(card_a, card_b)
        return self.preflop_buckets[bucket_id]

    @property
    def preflop_bucket_count(self) -> int:
        return len(self.preflop_buckets)

    def street_bucket_spec(self, street: str) -> "StreetBucketSpec":
        try:
            return self.street_specs[street]
        except KeyError as error:  # pragma: no cover - defensive
            raise KeyError(f"Street {street!r} not defined for profile {self.name!r}") from error


@dataclass(frozen=True)
class ActionBucketProfile:
    """Action abstraction thresholds (bet/raise buckets)."""

    name: str
    version: int
    bet_buckets_bb: Tuple[float, ...]
    raise_buckets_bb: Tuple[float, ...]
    base_actions: Tuple[str, ...]
    all_in_enabled: bool

    def bet_bucket_index(self, amount_bb: float) -> int:
        """Return bucket index for a bet size expressed in big blinds."""

        for idx, threshold in enumerate(self.bet_buckets_bb):
            if amount_bb <= threshold:
                return idx
        return len(self.bet_buckets_bb)

    def raise_bucket_index(self, amount_bb: float) -> int:
        """Return bucket index for a raise size expressed in big blinds over call."""

        for idx, threshold in enumerate(self.raise_buckets_bb):
            if amount_bb <= threshold:
                return idx
        return len(self.raise_buckets_bb)


@dataclass(frozen=True)
class AbstractionProfile:
    """Full abstraction profile containing card and action buckets."""

    name: str
    version: int
    cards: CardBucketProfile
    actions: ActionBucketProfile


def load_abstraction_profile(
    name: str,
    base_path: Optional[Path] = None,
) -> AbstractionProfile:
    """Load an abstraction profile from ``data/abstractions/<name>``."""

    return _load_profile_cached(name=name, base_path=str(base_path) if base_path else None)


def get_default_profile(base_path: Optional[Path] = None) -> AbstractionProfile:
    """Return the default abstraction profile (``dev_small``)."""

    return load_abstraction_profile(DEFAULT_PROFILE_NAME, base_path)


def preflop_bucket_id(
    cards: Sequence[str],
    profile: Union[None, str, AbstractionProfile, CardBucketProfile] = None,
    *,
    base_path: Optional[Path] = None,
) -> int:
    """Resolve the preflop bucket id for a two-card hand."""

    if len(cards) != 2:
        raise ValueError("Preflop bucket lookup requires exactly two cards")

    if profile is None:
        card_profile = get_default_profile(base_path).cards
    elif isinstance(profile, str):
        card_profile = load_abstraction_profile(profile, base_path).cards
    elif isinstance(profile, AbstractionProfile):
        card_profile = profile.cards
    elif isinstance(profile, CardBucketProfile):
        card_profile = profile
    else:  # pragma: no cover - defensive
        raise TypeError("profile must be None, str, AbstractionProfile, or CardBucketProfile")

    return card_profile.preflop_bucket_id(cards[0], cards[1])


@lru_cache(maxsize=8)
def _load_profile_cached(name: str, base_path: Optional[str]) -> AbstractionProfile:
    base = Path(base_path) if base_path is not None else Path("data/abstractions")
    root = base / name
    if not root.exists():
        raise AbstractionLoadError(f"Abstraction profile {name!r} not found at {root}")

    manifest = _load_json(root / "profile.json")
    preflop_manifest = _load_json(root / "preflop_buckets.json")
    action_manifest = _load_json(root / "action_buckets.json")
    street_filename = str(manifest.get("street_bucket_file")) or "street_buckets.json"
    street_manifest = _load_json(root / street_filename)

    manifest_name = str(manifest.get("profile", ""))
    if manifest_name != name:
        raise AbstractionLoadError(
            f"profile.json reports profile {manifest_name!r} but {name!r} was requested"
        )

    cards = _build_card_profile(name, manifest, preflop_manifest, street_manifest)
    actions = _build_action_profile(name, manifest, action_manifest)
    version = int(manifest.get("version", 1))
    return AbstractionProfile(name=name, version=version, cards=cards, actions=actions)


def _build_card_profile(
    name: str,
    manifest: Mapping[str, object],
    preflop_manifest: Mapping[str, object],
    street_manifest: Mapping[str, object],
) -> CardBucketProfile:
    bucket_defs = manifest.get("preflop")
    if not isinstance(bucket_defs, Mapping):
        raise AbstractionLoadError("profile.json missing preflop section")

    buckets = preflop_manifest.get("buckets")
    if not isinstance(buckets, list):
        raise AbstractionLoadError("preflop_buckets.json missing buckets list")

    preflop_buckets: List[Optional[PreflopBucket]] = [None] * len(bucket_defs)
    combo_index: Dict[str, int] = {}
    for entry in buckets:
        if not isinstance(entry, Mapping):
            raise AbstractionLoadError("Invalid bucket entry in preflop manifest")
        name_field = str(entry.get("name", ""))
        try:
            bucket_meta = bucket_defs[name_field]
        except KeyError as error:
            raise AbstractionLoadError(
                f"Bucket {name_field!r} not described in profile.json"
            ) from error
        bucket_id = int(entry.get("id"))
        description = str(entry.get("description", bucket_meta.get("description", "")))
        combos = entry.get("combos", [])
        if not isinstance(combos, list):
            raise AbstractionLoadError(f"Bucket {name_field!r} combos must be a list")

        ordered_combos = tuple(str(combo) for combo in combos)

        if bucket_id < 0 or bucket_id >= len(preflop_buckets):
            raise AbstractionLoadError(f"Bucket id {bucket_id} out of range for {name!r}")
        if preflop_buckets[bucket_id] is not None:
            raise AbstractionLoadError(f"Duplicate bucket id {bucket_id} for {name!r}")

        for combo in ordered_combos:
            if combo in combo_index:
                raise AbstractionLoadError(f"Duplicate combo {combo!r} across buckets")
            combo_index[combo] = bucket_id

        preflop_buckets[bucket_id] = PreflopBucket(
            id=bucket_id,
            name=name_field,
            description=description,
            combos=ordered_combos,
        )

    if any(bucket is None for bucket in preflop_buckets):
        missing = [idx for idx, bucket in enumerate(preflop_buckets) if bucket is None]
        raise AbstractionLoadError(
            f"Missing bucket definitions for indices {missing} in profile {name!r}"
        )

    expected_combos = 52 * 51 // 2
    if len(combo_index) != expected_combos:
        raise AbstractionLoadError(
            f"Preflop bucket coverage mismatch: expected {expected_combos}, got {len(combo_index)}"
        )

    street_counts = _extract_mapping(manifest, "streets")
    flop_parameters = _extract_mapping(manifest, "flop_parameters")
    turn_parameters = _extract_mapping(manifest, "turn_parameters")
    river_parameters = _extract_mapping(manifest, "river_parameters")
    street_specs = _build_street_specs(name, street_manifest)

    for street, spec in street_specs.items():
        if street in street_counts and int(street_counts[street]) != spec.bucket_count:
            raise AbstractionLoadError(
                f"Street bucket count mismatch for {street} in profile {name!r}:"
                f" manifest {street_counts[street]} vs spec {spec.bucket_count}"
            )

    version = int(manifest.get("version", 1))
    return CardBucketProfile(
        name=name,
        version=version,
        preflop_buckets=tuple(preflop_buckets),
        street_counts=street_counts,
        flop_parameters=flop_parameters,
        turn_parameters=turn_parameters,
        river_parameters=river_parameters,
        street_specs=street_specs,
        _combo_index=combo_index,
    )


@dataclass(frozen=True)
class StreetBucketSpec:
    """Specification for a street-level bucket abstraction."""

    street: str
    bucket_count: int
    parameters: Mapping[str, object]

    def get(self, key: str, default: object | None = None) -> object | None:
        return self.parameters.get(key, default)


def _build_street_specs(
    profile_name: str,
    manifest: Mapping[str, object],
) -> Mapping[str, StreetBucketSpec]:
    specs: Dict[str, StreetBucketSpec] = {}
    for street in ("flop", "turn", "river"):
        if street not in manifest:
            continue
        data = manifest[street]
        if not isinstance(data, Mapping):
            raise AbstractionLoadError(
                f"Street bucket entry for {street} must be a mapping in profile {profile_name!r}"
            )
        bucket_count = int(data.get("bucket_count", 0))
        if bucket_count <= 0:
            raise AbstractionLoadError(
                f"Street bucket {street} has invalid bucket_count {bucket_count}"
            )
        parameters = _extract_mapping(data, "parameters")
        specs[street] = StreetBucketSpec(
            street=street,
            bucket_count=bucket_count,
            parameters=parameters,
        )
    return specs


def _build_action_profile(
    name: str,
    manifest: Mapping[str, object],
    action_manifest: Mapping[str, object],
) -> ActionBucketProfile:
    action_section = action_manifest or manifest.get("action_profile")
    if not isinstance(action_section, Mapping):
        raise AbstractionLoadError("No action profile found in manifests")

    bet_buckets = tuple(float(x) for x in action_section.get("bet_buckets_bb", []))
    raise_buckets = tuple(float(x) for x in action_section.get("raise_buckets_bb", []))
    base_actions = tuple(
        str(x) for x in action_section.get("base_actions", ("fold", "check", "call"))
    )
    all_in_enabled = bool(action_section.get("all_in_enabled", True))
    version = int(action_section.get("version", manifest.get("version", 1)))

    if any(value <= 0 for value in bet_buckets):  # pragma: no cover - defensive
        raise AbstractionLoadError(f"Bet buckets must be positive for profile {name!r}")
    if any(value <= 0 for value in raise_buckets):  # pragma: no cover - defensive
        raise AbstractionLoadError(f"Raise buckets must be positive for profile {name!r}")

    return ActionBucketProfile(
        name=name,
        version=version,
        bet_buckets_bb=bet_buckets,
        raise_buckets_bb=raise_buckets,
        base_actions=base_actions,
        all_in_enabled=all_in_enabled,
    )


def _canonical_combo(card_a: str, card_b: str) -> str:
    a = card_a.strip()
    b = card_b.strip()
    if len(a) != 2 or len(b) != 2:
        raise ValueError(f"Cards must be length-2 strings, got {card_a!r}, {card_b!r}")

    def key(card: str) -> Tuple[int, int]:
        rank = card[0]
        suit = card[1]
        try:
            return (_RANK_VALUE[rank], _SUIT_VALUE[suit])
        except KeyError as error:  # pragma: no cover - defensive
            raise ValueError(f"Invalid card {card!r}") from error

    first, second = sorted((a, b), key=key, reverse=True)
    return f"{first}{second}"


def _extract_mapping(manifest: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = manifest.get(key, {})
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _load_json(path: Path) -> Mapping[str, object]:
    if not path.exists():
        raise AbstractionLoadError(f"Required manifest {path} missing")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "AbstractionLoadError",
    "AbstractionProfile",
    "ActionBucketProfile",
    "CardBucketProfile",
    "PreflopBucket",
    "StreetBucketSpec",
    "DEFAULT_PROFILE_NAME",
    "get_default_profile",
    "preflop_bucket_id",
    "load_abstraction_profile",
]
