"""Utility to point logs/latest at a specific run directory."""

from __future__ import annotations

import argparse
from pathlib import Path


def publish_run(run_dir: Path, latest: Path) -> None:
    latest_symlink = latest
    if latest_symlink.exists() or latest_symlink.is_symlink():
        latest_symlink.unlink()
    latest_symlink.symlink_to(run_dir.resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish a run directory as logs/latest symlink")
    parser.add_argument("run_dir", type=Path, help="Path to run directory (contains events.jsonl)")
    parser.add_argument(
        "--latest",
        type=Path,
        default=Path("logs/latest"),
        help="Symlink to create/update (defaults to logs/latest)",
    )
    args = parser.parse_args()
    publish_run(args.run_dir, args.latest)
    print(f"Published {args.run_dir} -> {args.latest}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
