"""Generate prod_full abstraction assets (card + action buckets)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

RANKS = "AKQJT98765432"
SUITS = "cdhs"
RANK_ORDER = "23456789TJQKA"
SUIT_ORDER = "cdhs"
RANK_VALUE = {rank: idx for idx, rank in enumerate(RANK_ORDER)}
SUIT_VALUE = {suit: idx for idx, suit in enumerate(SUIT_ORDER)}


def _canonical_combo(card_a: str, card_b: str) -> str:
    def key(card: str) -> Tuple[int, int]:
        rank, suit = card[0], card[1]
        return (RANK_VALUE[rank], SUIT_VALUE[suit])

    first, second = sorted((card_a, card_b), key=key, reverse=True)
    return f"{first}{second}"


def _pair_combos(rank: str) -> List[str]:
    combos: List[str] = []
    for idx, suit_a in enumerate(SUITS):
        for suit_b in SUITS[idx + 1 :]:
            combos.append(_canonical_combo(f"{rank}{suit_a}", f"{rank}{suit_b}"))
    return sorted(combos)


def _suited_combos(high: str, low: str) -> List[str]:
    combos = {_canonical_combo(f"{high}{suit}", f"{low}{suit}") for suit in SUITS}
    return sorted(combos)


def _offsuit_combos(high: str, low: str) -> List[str]:
    combos = {
        _canonical_combo(f"{high}{s1}", f"{low}{s2}") for s1 in SUITS for s2 in SUITS if s1 != s2
    }
    return sorted(combos)


def _generate_preflop() -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]]]:
    buckets: List[Dict[str, object]] = []
    manifest: Dict[str, Dict[str, object]] = {}
    combos_seen: set[str] = set()
    bucket_id = 0

    for high_idx, high_rank in enumerate(RANKS):
        # Pairs first
        pair_name = f"{high_rank}{high_rank}"
        pair_combos = _pair_combos(high_rank)
        buckets.append(
            {
                "id": bucket_id,
                "name": pair_name,
                "description": f"Pocket {high_rank}{high_rank}",
                "combos": pair_combos,
            }
        )
        manifest[pair_name] = {
            "id": bucket_id,
            "description": f"Pocket {high_rank}{high_rank}",
            "count": len(pair_combos),
        }
        combos_seen.update(pair_combos)
        bucket_id += 1

        for low_rank in RANKS[high_idx + 1 :]:
            suited_name = f"{high_rank}{low_rank}s"
            suited_combos = _suited_combos(high_rank, low_rank)
            buckets.append(
                {
                    "id": bucket_id,
                    "name": suited_name,
                    "description": f"{high_rank}{low_rank} suited",
                    "combos": suited_combos,
                }
            )
            manifest[suited_name] = {
                "id": bucket_id,
                "description": f"{high_rank}{low_rank} suited",
                "count": len(suited_combos),
            }
            combos_seen.update(suited_combos)
            bucket_id += 1

            offsuit_name = f"{high_rank}{low_rank}o"
            offsuit_combos = _offsuit_combos(high_rank, low_rank)
            buckets.append(
                {
                    "id": bucket_id,
                    "name": offsuit_name,
                    "description": f"{high_rank}{low_rank} offsuit",
                    "combos": offsuit_combos,
                }
            )
            manifest[offsuit_name] = {
                "id": bucket_id,
                "description": f"{high_rank}{low_rank} offsuit",
                "count": len(offsuit_combos),
            }
            combos_seen.update(offsuit_combos)
            bucket_id += 1

    expected = 52 * 51 // 2
    if len(combos_seen) != expected:
        raise SystemExit(
            f"Preflop coverage mismatch: expected {expected}, observed {len(combos_seen)}"
        )
    if bucket_id != 169:
        raise SystemExit(f"Bucket count mismatch: expected 169, observed {bucket_id}")
    return buckets, manifest


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def build_assets(output_dir: Path) -> None:
    preflop_buckets, preflop_manifest = _generate_preflop()

    profile_manifest = {
        "profile": "prod_full",
        "version": 1,
        "street_bucket_file": "street_buckets.json",
        "streets": {
            "preflop": 169,
            "flop": 128,
            "turn": 160,
            "river": 200,
        },
        "flop_parameters": {
            "category_cap": 7,
            "strength_bins": 8,
            "draw_duplication": True,
        },
        "turn_parameters": {
            "category_cap": 7,
            "strength_bins": 10,
            "draw_duplication": True,
        },
        "river_parameters": {
            "category_cap": 7,
            "nut_distance_bins": 5,
            "kicker_bins": 5,
        },
        "preflop": preflop_manifest,
        "action_profile": {
            "all_in_enabled": True,
            "base_actions": ["fold", "check", "call"],
            "bet_buckets_bb": [0.33, 0.5, 0.75, 1.0, 1.5, 2.25],
            "raise_buckets_bb": [0.5, 1.0, 1.5, 2.5, 4.0],
        },
    }

    street_manifest = {
        "profile": "prod_full",
        "version": 1,
        "flop": {
            "bucket_count": 128,
            "parameters": {
                "category_cap": 7,
                "strength_bins": 8,
                "draw_duplication": True,
            },
        },
        "turn": {
            "bucket_count": 160,
            "parameters": {
                "category_cap": 7,
                "strength_bins": 10,
                "draw_duplication": True,
            },
        },
        "river": {
            "bucket_count": 200,
            "parameters": {
                "category_cap": 7,
                "nut_distance_bins": 5,
                "kicker_bins": 5,
            },
        },
    }

    preflop_payload = {"buckets": preflop_buckets}
    action_payload = {
        "bet_buckets_bb": [0.33, 0.5, 0.75, 1.0, 1.5, 2.25],
        "raise_buckets_bb": [0.5, 1.0, 1.5, 2.5, 4.0],
        "base_actions": ["fold", "check", "call"],
        "all_in_enabled": True,
    }

    _write_json(output_dir / "profile.json", profile_manifest)
    _write_json(output_dir / "preflop_buckets.json", preflop_payload)
    _write_json(output_dir / "street_buckets.json", street_manifest)
    _write_json(output_dir / "action_buckets.json", action_payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build prod_full abstraction assets")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/abstractions/prod_full"),
        help="Directory to write prod_full assets (default: data/abstractions/prod_full)",
    )
    args = parser.parse_args()
    build_assets(args.output)


if __name__ == "__main__":
    main()
