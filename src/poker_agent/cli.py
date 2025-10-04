"""Typer-based CLI for development workflows."""

from __future__ import annotations

import pathlib
from typing import Optional

import typer

from poker_agent import get_version

app = typer.Typer(help="Utility CLI for poker-agent development workflows.")


@app.command()
def version() -> None:
    """Print the project version."""
    typer.echo(get_version())


@app.command()
def show_config(
    path: Optional[pathlib.Path] = typer.Option(None, help="Path to config to display")
) -> None:
    """Display the contents of a Hydra config file for quick inspection."""
    target = path or pathlib.Path("configs/config.yaml")
    if not target.exists():
        raise typer.BadParameter(f"Config file not found: {target}")
    typer.echo(target.read_text())


@app.command()
def init_logs(run_id: str = typer.Option("dev", help="Name for the log directory")) -> None:
    """Create a structured log directory layout for a new run."""
    base = pathlib.Path("logs") / run_id
    base.mkdir(parents=True, exist_ok=True)
    (base / "events.jsonl").touch(exist_ok=True)
    (base / "training_log.md").touch(exist_ok=True)
    typer.echo(f"Initialized log directory at {base}")


if __name__ == "__main__":
    app()
