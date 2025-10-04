"""Evaluation reporting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from tools.logging import MarkdownEntry
from tools.reporting.bankroll_report import generate_report as load_bankroll


@dataclass
class EvaluationSummary:
    """Structured summary of an evaluation run."""

    checkpoint: str
    exploitability: Mapping[str, float]
    league_results: Mapping[str, float]
    bankroll_totals: Mapping[str, int] | None = None

    def to_markdown(self, timestamp: str) -> str:
        metrics = {"exploitability": self.exploitability}
        if self.bankroll_totals is not None:
            metrics["bankroll"] = self.bankroll_totals
        entry = MarkdownEntry(
            timestamp=timestamp,
            phase="P5",
            task="evaluation",
            summary=f"Evaluation summary for {self.checkpoint}",
            code_refs=["evaluation/report.py"],
            tests=[],
            metrics=metrics,
            status="complete",
            next_steps=[],
        )
        return entry.to_markdown()

    def write_markdown(self, path: Path, timestamp: str) -> None:
        path.write_text(self.to_markdown(timestamp))


__all__ = ["EvaluationSummary"]


def load_summary(
    checkpoint: str,
    exploitability: Mapping[str, float],
    league: Mapping[str, float],
    bankroll_path: Path | None = None,
) -> EvaluationSummary:
    bankroll = None
    if bankroll_path is not None and bankroll_path.exists():
        bankroll = load_bankroll(bankroll_path)
    return EvaluationSummary(
        checkpoint=checkpoint,
        exploitability=exploitability,
        league_results=league,
        bankroll_totals=bankroll,
    )
