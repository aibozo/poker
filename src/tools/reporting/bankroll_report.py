"""Generate bankroll summaries from control-plane JSON logs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict

import typer

from tools.logging import MarkdownEntry

app = typer.Typer(help="Summarise bankroll.json logs into Markdown.")


def generate_report(bankroll_path: Path) -> Dict[str, int]:
    """Return final bankroll totals per seat."""

    entries = json.loads(bankroll_path.read_text(encoding="utf-8"))
    totals: Dict[str, int] = defaultdict(int)
    for entry in entries:
        for seat, amount in entry.get("totals", {}).items():
            totals[seat] = int(amount)
    return dict(totals)


@app.command()
def main(
    bankroll: Path = typer.Argument(..., exists=True, help="Path to bankroll.json"),
    out_markdown: Path = typer.Option(None, help="Optional output Markdown file"),
) -> None:
    totals = generate_report(bankroll)
    summary = ", ".join(f"Seat {seat}: {amount}" for seat, amount in sorted(totals.items()))
    print(summary)

    if out_markdown is not None:
        entry = MarkdownEntry(
            timestamp="bankroll",
            phase="analysis",
            task="bankroll_summary",
            summary="Final bankroll totals",
            code_refs=[str(bankroll)],
            tests=[],
            metrics=totals,
            status="complete",
            next_steps=[],
        )
        out_markdown.parent.mkdir(parents=True, exist_ok=True)
        out_markdown.write_text(entry.to_markdown() + "\n", encoding="utf-8")


if __name__ == "__main__":
    app()
