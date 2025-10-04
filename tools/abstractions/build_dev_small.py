"""Generate card and action bucket assets for the `dev_small` abstraction profile."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List

RANK_ORDER = "23456789TJQKA"
SUITS = "cdhs"
SUIT_ORDER = {s: idx for idx, s in enumerate(SUITS)}
RANK_VALUE = {rank: idx for idx, rank in enumerate(RANK_ORDER)}

PREMIUM_PAIR_MIN = RANK_VALUE["T"]
STRONG_PAIR_RANGE = {RANK_VALUE["9"], RANK_VALUE["8"], RANK_VALUE["7"]}
MEDIUM_PAIR_RANGE = {RANK_VALUE["6"], RANK_VALUE["5"], RANK_VALUE["4"]}

SUITED_ACE_BROADWAY_MIN = RANK_VALUE["T"]
SUITED_ACE_WHEEL_MAX = RANK_VALUE["9"]
SUITED_CONNECTOR_HIGH_MAX = RANK_VALUE["T"]
SUITED_CONNECTOR_HIGH_MIN = RANK_VALUE["5"]
SUITED_MID_KICKER_MIN = RANK_VALUE["8"]

OFFSUIT_BROADWAY_PAIRS = {
    ("A", "K"),
    ("A", "Q"),
    ("A", "J"),
    ("K", "Q"),
    ("K", "J"),
    ("Q", "J"),
}


@dataclass(frozen=True)
class BucketDefinition:
    """Metadata describing a logical bucket."""

    name: str
    description: str


BUCKET_ORDER: List[BucketDefinition] = [
    BucketDefinition("premium_pairs", "Pairs TT+"),
    BucketDefinition("strong_pairs", "Pairs 99-77"),
    BucketDefinition("medium_pairs", "Pairs 66-44"),
    BucketDefinition("small_pairs", "Pairs 33-22"),
    BucketDefinition("suited_ace_broadway", "Suited ace with T+ kicker"),
    BucketDefinition("suited_ace_wheel", "Suited ace with kicker 9-2"),
    BucketDefinition("suited_broadway", "Suited KQs-JTs (non-ace broadway)"),
    BucketDefinition(
        "suited_connectors_gappers",
        "Suited connectors/gappers T9s-54s with gap ≤ 2",
    ),
    BucketDefinition(
        "suited_kq_mid_high", "Suited K/Q with kicker ≥ 8 (excluding earlier buckets)"
    ),
    BucketDefinition("suited_trash", "Remaining suited hands"),
    BucketDefinition("offsuit_broadway", "Offsuit AK-AJ, KQ-KJ, QJ"),
    BucketDefinition("offsuit_ace_x", "Offsuit ace with kicker J-2 (excluding broadway)"),
    BucketDefinition("offsuit_trash", "Remaining offsuit hands"),
]


def canonical_combo(card_a: str, card_b: str) -> str:
    cards = [card_a, card_b]
    cards.sort(
        key=lambda c: (RANK_VALUE[c[0]], SUIT_ORDER[c[1]]),
        reverse=True,
    )
    return f"{cards[0]}{cards[1]}"


def classify_preflop(card_a: str, card_b: str) -> str:
    rank_a, suit_a = card_a[0], card_a[1]
    rank_b, suit_b = card_b[0], card_b[1]

    value_a = RANK_VALUE[rank_a]
    value_b = RANK_VALUE[rank_b]

    if rank_a == rank_b:
        if value_a >= PREMIUM_PAIR_MIN:
            return "premium_pairs"
        if value_a in STRONG_PAIR_RANGE:
            return "strong_pairs"
        if value_a in MEDIUM_PAIR_RANGE:
            return "medium_pairs"
        return "small_pairs"

    suited = suit_a == suit_b
    high_value = max(value_a, value_b)
    low_value = min(value_a, value_b)
    high_rank = rank_a if value_a >= value_b else rank_b

    if suited:
        if "A" in (rank_a, rank_b):
            kicker_rank = rank_b if rank_a == "A" else rank_a
            kicker_value = RANK_VALUE[kicker_rank]
            if kicker_value >= SUITED_ACE_BROADWAY_MIN:
                return "suited_ace_broadway"
            if kicker_value <= SUITED_ACE_WHEEL_MAX:
                return "suited_ace_wheel"
        if high_rank != "A" and high_value <= RANK_VALUE["K"] and low_value >= RANK_VALUE["T"]:
            return "suited_broadway"
        if (
            SUITED_CONNECTOR_HIGH_MIN <= high_value <= SUITED_CONNECTOR_HIGH_MAX
            and (high_value - low_value) <= 2
        ):
            return "suited_connectors_gappers"
        if high_rank in {"K", "Q"} and low_value >= SUITED_MID_KICKER_MIN:
            return "suited_kq_mid_high"
        return "suited_trash"

    ordered = tuple(sorted((rank_a, rank_b), key=lambda r: RANK_VALUE[r], reverse=True))
    if ordered in OFFSUIT_BROADWAY_PAIRS:
        return "offsuit_broadway"
    if "A" in ordered:
        kicker_rank = ordered[1]
        kicker_value = RANK_VALUE[kicker_rank]
        if RANK_VALUE["2"] <= kicker_value <= RANK_VALUE["J"]:
            return "offsuit_ace_x"
    return "offsuit_trash"


def generate_preflop_buckets() -> Dict[str, List[str]]:
    cards = [f"{rank}{suit}" for rank in RANK_ORDER for suit in SUITS]
    buckets: Dict[str, List[str]] = defaultdict(list)
    for card_a, card_b in combinations(cards, 2):
        bucket_name = classify_preflop(card_a, card_b)
        combo = canonical_combo(card_a, card_b)
        buckets[bucket_name].append(combo)

    expected_total = len(cards) * (len(cards) - 1) // 2
    actual_total = sum(len(v) for v in buckets.values())
    if actual_total != expected_total:
        raise RuntimeError(f"Expected {expected_total} combos, but assigned {actual_total}.")

    for combos in buckets.values():
        combos.sort(
            key=lambda combo: (
                -RANK_VALUE[combo[0]],
                -RANK_VALUE[combo[2]],
                SUIT_ORDER[combo[1]],
                SUIT_ORDER[combo[3]],
            )
        )
    return dict(buckets)


def build_manifest(preflop_buckets: Dict[str, List[str]]) -> Dict[str, object]:
    summary = {
        bucket.name: {
            "id": index,
            "count": len(preflop_buckets.get(bucket.name, [])),
            "description": bucket.description,
        }
        for index, bucket in enumerate(BUCKET_ORDER)
    }

    return {
        "profile": "dev_small",
        "version": 1,
        "preflop": summary,
        "streets": {
            "preflop": 13,
            "flop": 24,
            "turn": 20,
            "river": 15,
        },
        "flop_parameters": {
            "category_buckets": 9,
            "kicker_bands": [9, 12],
            "draw_flags": ["straight", "flush"],
        },
        "turn_parameters": {
            "category_buckets": 9,
            "equity_rollouts": 100,
            "equity_quantiles": 3,
        },
        "river_parameters": {
            "category_buckets": 9,
            "kicker_bands": [9, 12],
        },
        "street_bucket_file": "street_buckets.json",
        "action_profile": {
            "bet_buckets_bb": [0.5, 1.0, 1.5],
            "raise_buckets_bb": [0.75, 1.5, 2.5],
            "base_actions": ["fold", "check", "call"],
            "all_in_enabled": True,
        },
    }


def build_action_manifest() -> Dict[str, object]:
    return {
        "profile": "dev_small",
        "version": 1,
        "bet_buckets_bb": [0.5, 1.0, 1.5],
        "raise_buckets_bb": [0.75, 1.5, 2.5],
        "base_actions": ["fold", "check", "call"],
        "all_in_enabled": True,
        "notes": "Indices derived at runtime from active profile thresholds.",
    }


def build_street_manifest() -> Dict[str, object]:
    return {
        "profile": "dev_small",
        "version": 1,
        "flop": {
            "bucket_count": 24,
            "parameters": {
                "category_buckets": 9,
                "kicker_bands": [9, 12],
                "draw_flags": ["straight", "flush"],
            },
        },
        "turn": {
            "bucket_count": 20,
            "parameters": {
                "category_buckets": 9,
                "equity_rollouts": 100,
                "equity_quantiles": 3,
            },
        },
        "river": {
            "bucket_count": 15,
            "parameters": {
                "category_buckets": 9,
                "kicker_bands": [9, 12],
            },
        },
    }


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
        file.write("\n")


def main(output_dir: Path | None = None) -> None:
    if output_dir is None:
        output_dir = Path("data/abstractions/dev_small")

    preflop = generate_preflop_buckets()

    preflop_payload = {
        "profile": "dev_small",
        "version": 1,
        "buckets": [
            {
                "id": index,
                "name": bucket.name,
                "description": bucket.description,
                "combos": preflop.get(bucket.name, []),
            }
            for index, bucket in enumerate(BUCKET_ORDER)
        ],
    }

    manifest = build_manifest(preflop)
    action = build_action_manifest()
    street = build_street_manifest()

    write_json(output_dir / "preflop_buckets.json", preflop_payload)
    write_json(output_dir / "profile.json", manifest)
    write_json(output_dir / "action_buckets.json", action)
    write_json(output_dir / "street_buckets.json", street)

    total = sum(len(bucket["combos"]) for bucket in preflop_payload["buckets"])
    print(f"Wrote dev_small assets to {output_dir} (preflop combos: {total}).")


if __name__ == "__main__":
    main()
