from __future__ import annotations

from typing import Any, Dict, cast

from _pytest.monkeypatch import MonkeyPatch
from omegaconf import OmegaConf

from evaluation.exploitability.solvers import DecaySolver, build_solver


def test_build_solver_returns_decay_solver_by_default() -> None:
    cfg = OmegaConf.create({"exploitability": {}})
    solver = build_solver(cfg)
    assert isinstance(solver, DecaySolver)
    solver.run(25)
    assert solver.exploitability() <= 0.05


def test_build_solver_uses_params(monkeypatch: MonkeyPatch) -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "solver": {
                    "name": "open_spiel_cfr",
                    "game": "universal_poker",
                    "params": {"players": 2, "game": "holdem"},
                }
            }
        }
    )

    captured: Dict[str, Any] = {}

    class DummySolver(DecaySolver):
        def __init__(self, game_name: str, params: Dict[str, str] | None = None) -> None:
            super().__init__()
            captured["game_name"] = game_name
            captured["params"] = dict(params) if params is not None else {}

    monkeypatch.setattr(
        "evaluation.exploitability.solvers.OpenSpielCFRSolver",
        DummySolver,
    )

    solver = build_solver(cfg)
    assert isinstance(solver, DummySolver)
    assert captured["game_name"] == "universal_poker"
    params = cast(Dict[str, str], captured["params"])
    assert params["game"] == "holdem"
