from __future__ import annotations

from pathlib import Path

from tools.reporting.bankroll_report import generate_report


def test_generate_report_returns_latest_totals(tmp_path: Path) -> None:
    bankroll = tmp_path / "bankroll.json"
    bankroll.write_text(
        """
[
  {"totals": {"0": 10, "1": -10}},
  {"totals": {"0": 25, "1": -25}}
]
"""
    )
    totals = generate_report(bankroll)
    assert totals == {"0": 25, "1": -25}
