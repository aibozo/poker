from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from evaluation.exploitability.cfr import CFRSolver
from evaluation.exploitability.runner import run as run_exploit
from evaluation.league.launch import run as run_league
from tools.logging import LogWriter


def test_exploitability_runner_returns_placeholder_event() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 50,
            }
        }
    )
    event = run_exploit(cfg)
    assert event.metric == "exploitability"
    assert event.tags["abstraction"] == "toy_heads_up"
    assert event.tags["iterations"] == "50"
    assert 0 < event.value <= 1


def test_exploitability_runner_validates_abstraction_assets() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "dev_small",
                "max_iterations": 0,
            }
        }
    )
    event = run_exploit(cfg)
    assert event.tags["abstraction_profile"] == "dev_small"
    assert event.tags["flop_bucket_count"] == "24"
    assert event.tags["turn_bucket_count"] == "20"
    assert event.tags["river_bucket_count"] == "15"
    assert event.tags["abstraction_streets"] == "flop,river,turn"


def test_league_runner_schedules_matches() -> None:
    cfg = OmegaConf.create(
        {
            "hands_per_match": 100,
            "seed": 1,
            "opponents": [
                {"name": "agent_a", "policy_path": "a.pt"},
                {"name": "agent_b", "policy_path": "b.pt"},
            ],
        }
    )
    events = run_league(cfg)
    assert len(events) == 1
    event = events[0]
    assert event.metric == "league_matches"
    assert event.value == 2.0
    assert event.tags["hands_per_match"] == "100"


def test_exploitability_runner_logs_to_writer(tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 10,
            }
        }
    )
    writer = LogWriter.from_run_directory(tmp_path / "run")
    event = run_exploit(cfg, log_writer=writer)
    assert event.metric == "exploitability"
    events_text = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert "exploitability" in events_text


def test_league_runner_logs_to_writer(tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "hands_per_match": 50,
            "seed": 1,
            "opponents": [
                {"name": "agent_a", "policy_path": "a.pt"},
                {"name": "agent_b", "policy_path": "b.pt"},
            ],
        }
    )
    writer = LogWriter.from_run_directory(tmp_path / "run")
    events = run_league(cfg, log_writer=writer)
    assert events[0].metric == "league_matches"
    events_text = (tmp_path / "run" / "events.jsonl").read_text(encoding="utf-8")
    assert "league_matches" in events_text


class _DummySolverOk(CFRSolver):
    def run(self, iterations: int) -> None:
        pass

    def exploitability(self) -> float:
        return 0.25

    def cache_stats(self) -> dict[str, object]:  # type: ignore[override]
        return {
            "cache_hits": 1,
            "cache_misses": 0,
            "street_bucket_counts": {"flop": 24, "turn": 20, "river": 15},
            "bucket_util_status": "ok",
        }


class _DummySolverLow(CFRSolver):
    def run(self, iterations: int) -> None:
        pass

    def exploitability(self) -> float:
        return 0.3

    def cache_stats(self) -> dict[str, object]:  # type: ignore[override]
        return {
            "cache_hits": 0,
            "cache_misses": 1,
            "street_bucket_counts": {"flop": 24, "turn": 20, "river": 15},
            "bucket_util_status": "low",
        }


def test_exploitability_runner_emits_bucket_util_ok() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "dev_small",
                "max_iterations": 0,
            }
        }
    )

    def factory(_cfg: OmegaConf) -> CFRSolver:
        return _DummySolverOk()

    event = run_exploit(cfg, solver_factory=factory)
    assert event.tags.get("bucket_util_status") == "ok"


def test_exploitability_runner_raises_on_low_bucket_util() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "dev_small",
                "max_iterations": 0,
            }
        }
    )

    def factory(_cfg: OmegaConf) -> CFRSolver:
        return _DummySolverLow()

    with pytest.raises(SystemExit, match="bucket_util_status=low"):
        run_exploit(cfg, solver_factory=factory)
