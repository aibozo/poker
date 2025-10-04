from __future__ import annotations

from omegaconf import OmegaConf


def test_training_config_schema() -> None:
    cfg = OmegaConf.load("configs/training/deep_cfr_dry_run.yaml")
    assert cfg.iterations > 0
    assert cfg.mini_batch_size >= 1024


def test_eval_config_loads() -> None:
    cfg = OmegaConf.load("configs/eval/holdem6max.yaml")
    assert cfg.exploitability.solver.name == "open_spiel_cfr"
    assert cfg.exploitability.solver.params.game == "holdem"
