from __future__ import annotations

from pathlib import Path

from evaluation.report import load_summary


def test_evaluation_summary_includes_bankroll(tmp_path: Path) -> None:
    bankroll = tmp_path / "bankroll.json"
    bankroll.write_text('[{"totals": {"0": 15, "1": -15}}]')
    summary = load_summary(
        checkpoint="chkpt",
        exploitability={"value": 0.01},
        league={},
        bankroll_path=bankroll,
    )
    assert summary.bankroll_totals == {"0": 15, "1": -15}
    markdown = summary.to_markdown("2025-01-01T00:00:00Z")
    assert "bankroll" in markdown
