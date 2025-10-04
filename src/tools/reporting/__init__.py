"""Reporting utilities for bankroll, evaluation, and training dashboards."""

from tools.reporting.bankroll_report import generate_report
from tools.reporting.regret_dashboard import build_dashboard

__all__ = ["generate_report", "build_dashboard"]
