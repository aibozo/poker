"""League evaluation entrypoint."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Optional, cast

from omegaconf import DictConfig, OmegaConf

from evaluation.league.scheduler import Matchup, OpponentSpec, build_schedule
from tools.logging import LogEvent, LogWriter


def run(
    cfg: DictConfig,
    log_writer: Optional[LogWriter] = None,
) -> List[LogEvent]:
    opponents_cfg = cfg.get("opponents", [])
    if len(opponents_cfg) < 2:
        raise ValueError("league evaluation requires at least two opponents")
    opponents = [
        OpponentSpec(
            name=str(item.get("name")),
            policy_path=str(item.get("policy_path")),
            weight=float(item.get("weight", 1.0)),
            kind=str(item.get("kind", "fixed")),
        )
        for item in opponents_cfg
    ]
    hands = int(cfg.get("hands_per_match", 0))
    seed = int(cfg.get("seed", 0))

    def seed_fn(hero: str, villain: str) -> int:
        return abs(hash((seed, hero, villain))) & 0xFFFFFFFF

    schedule: List[Matchup] = build_schedule(opponents, hands=hands, seed_fn=seed_fn)

    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    event = LogEvent(
        timestamp=timestamp,
        component="evaluation",
        metric="league_matches",
        value=float(len(schedule)),
        tags={
            "hands_per_match": str(hands),
            "opponents": str(len(opponents)),
            "status": "scheduled",
        },
    )
    if log_writer is not None:
        log_writer.log_event(event)
    return [event]


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Schedule league evaluation matches")
    parser.add_argument("--config", required=True, help="Path to league config YAML")
    parser.add_argument("--out", help="Optional file to persist events JSONL")
    parser.add_argument("--log-dir", help="Optional directory for structured logs")
    args = parser.parse_args(argv)

    cfg = cast(DictConfig, OmegaConf.load(args.config))
    log_writer = LogWriter.from_run_directory(Path(args.log_dir)) if args.log_dir else None
    events = run(cfg, log_writer=log_writer)
    payload = "\n".join(event.to_json() for event in events)
    print(payload)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(_cli())
