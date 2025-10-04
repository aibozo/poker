from __future__ import annotations

from tools.validation.random_rollout import run_rollouts


def test_random_rollouts_preserve_bankroll() -> None:
    stats = run_rollouts(hands=500, seed=123, num_players=6, starting_stack=200)
    assert stats.max_deviation <= 1e-6
    assert stats.hands == 500
    assert stats.showdowns + stats.folds == 500

    parallel = run_rollouts(hands=500, seed=123, num_players=6, starting_stack=200, workers=4)
    assert parallel.hands == 500
    assert parallel.showdowns + parallel.folds == 500
    assert parallel.max_deviation <= 1e-6
