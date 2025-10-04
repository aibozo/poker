"""Native MCCFR bindings backed by OpenSpiel C++ solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

try:  # pragma: no cover - optional dependency
    import pyspiel
except ImportError:  # pragma: no cover - optional dependency
    pyspiel = None


@dataclass
class BatchedBestResponseOptions:
    """Options controlling batched best-response evaluation."""

    enabled: bool = False
    batch_size: int = 1024
    cache_namespace: str = "br_batch"
    cut_threshold: float = 0.0
    max_chunks: Optional[int] = None
    target_batch_size: Optional[int] = None
    chunk_limit: Optional[int] = None
    num_threads: Optional[int] = None
    memory_watermark: Optional[float] = None
    max_queue_wait_ms: Optional[float] = None
    max_subtree_depth: Optional[int] = None
    seed_base: Optional[int] = None
    seed_stride: Optional[int] = None
    max_queue_depth: Optional[int] = None
    min_queue_depth: Optional[int] = None
    scheduler_tick_ms: Optional[float] = None
    cpu_target_util: Optional[float] = None
    reduction_threshold: Optional[int] = None


@dataclass
class NativeMCCFROptions:
    """Configuration for building a native MCCFR solver."""

    game_name: str
    sampling: str
    params: Optional[Dict[str, Any]]
    average_type: Optional[str]
    exploration: Optional[float]
    seed: Optional[int]
    cache_enabled: bool = True
    cache_path: Optional[str] = None
    batched_best_response: Optional[BatchedBestResponseOptions] = None
    abstraction: Optional[str] = None


class NativeMCCFRSolver:
    """Wrapper around OpenSpiel's C++ MCCFR implementations exposed via pyspiel."""

    def __init__(self, options: NativeMCCFROptions) -> None:
        if pyspiel is None:
            raise RuntimeError("pyspiel not available; install with `uv sync --group validation`.")
        self._options = options
        self._game = self._load_game(options.game_name, options.params)
        self._solver = self._build_solver(self._game, options)
        self._iterations = 0
        self._cache_enabled = options.cache_enabled
        self._cache_path = options.cache_path
        self._abstraction = options.abstraction

    @staticmethod
    def _load_game(game_name: str, params: Optional[Dict[str, Any]]) -> "pyspiel.Game":
        if params:
            return pyspiel.load_game(game_name, params)
        return pyspiel.load_game(game_name)

    @staticmethod
    def _resolve_average_type(value: Optional[str]) -> "pyspiel.MCCFRAverageType":
        if value is None:
            return pyspiel.MCCFRAverageType.SIMPLE
        normalized = str(value).strip().upper()
        mapping = {
            "SIMPLE": pyspiel.MCCFRAverageType.SIMPLE,
            "FULL": pyspiel.MCCFRAverageType.FULL,
        }
        if normalized not in mapping:
            raise ValueError(f"Unknown MCCFR average_type: {value!r}")
        return mapping[normalized]

    @staticmethod
    def _build_solver(game: "pyspiel.Game", options: NativeMCCFROptions) -> Any:
        sampling = options.sampling
        seed = int(options.seed) if options.seed is not None else 0
        if sampling == "external":
            avg_type = NativeMCCFRSolver._resolve_average_type(options.average_type)
            return pyspiel.ExternalSamplingMCCFRSolver(game, seed, avg_type)
        if sampling == "outcome":
            epsilon = float(options.exploration) if options.exploration is not None else 0.6
            seed_outcome = int(options.seed) if options.seed is not None else -1
            return pyspiel.OutcomeSamplingMCCFRSolver(game, epsilon, seed_outcome)
        raise ValueError(f"Unsupported native MCCFR sampling mode: {sampling!r}")

    def run(self, iterations: int) -> None:
        if iterations <= 0:
            return
        for _ in range(iterations):
            self._solver.run_iteration()
            self._iterations += 1

    def exploitability(self) -> float:
        policy = self._solver.average_policy()
        return float(pyspiel.nash_conv(self._game, policy))

    def average_policy(self) -> Any:
        return self._solver.average_policy()

    @property
    def game(self) -> "pyspiel.Game":
        return self._game

    @property
    def iterations(self) -> int:
        return self._iterations

    def cache_enabled(self) -> bool:
        return self._cache_enabled

    @property
    def abstraction(self) -> Optional[str]:
        return self._abstraction


def build_native_mccfr_solver(options: NativeMCCFROptions) -> NativeMCCFRSolver:
    """Factory for NativeMCCFRSolver."""

    return NativeMCCFRSolver(options)


__all__ = [
    "BatchedBestResponseOptions",
    "NativeMCCFROptions",
    "NativeMCCFRSolver",
    "build_native_mccfr_solver",
]
