"""High-level helper to run exploitability configs with publishing and alert checks."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tools.publish_run import publish_run


def run_eval(
    config: Path, log_dir: Path, out: Path | None = None, latest: Path | None = None
) -> None:
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "evaluation.exploitability.runner",
        "--config",
        str(config),
        "--log-dir",
        str(log_dir),
    ]
    if out is not None:
        cmd.extend(["--out", str(out)])
    subprocess.run(cmd, check=True)
    publish_run(log_dir, latest or Path("logs/latest"))
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "tools.ci.check_bucket_alerts",
            str(latest or Path("logs/latest")),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run exploitability evaluation with publishing and alert checks"
    )
    parser.add_argument("--config", required=True, type=Path, help="Config YAML path")
    parser.add_argument("--log-dir", required=True, type=Path, help="Log directory")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument(
        "--latest",
        type=Path,
        default=Path("logs/latest"),
        help="Symlink path for latest logs",
    )
    args = parser.parse_args()
    run_eval(args.config, args.log_dir, out=args.out, latest=args.latest)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
