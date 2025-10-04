from __future__ import annotations

import pytest

try:
    import pyspiel  # type: ignore
except ImportError:  # pragma: no cover - optional dependency missing
    pyspiel = None

from tools.validation.open_spiel_parity import run_parity


@pytest.mark.skipif(pyspiel is None, reason="open_spiel is required for parity test")
def test_open_spiel_parity_small_batch() -> None:
    stats = run_parity(hands=5, seed=42, stack=200)
    assert stats.max_abs_delta <= 1e-6
    assert stats.hands == 5
