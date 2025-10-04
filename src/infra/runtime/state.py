"""Shared runtime dataclasses for actor/learner orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping

from env.core.engine import PayoutSummary


@dataclass
class BankrollState:
    totals: Dict[int, int]

    @classmethod
    def with_players(cls, num_players: int) -> BankrollState:
        return cls(totals={i: 0 for i in range(num_players)})

    @classmethod
    def empty(cls) -> BankrollState:
        return cls(totals={})

    def apply_payout(self, summary: PayoutSummary) -> None:
        for seat, amount in enumerate(summary.payouts):
            self.totals.setdefault(seat, 0)
            self.totals[seat] += amount


@dataclass(frozen=True)
class ActorRuntimeConfig:
    """Configuration passed to each actor at launch time."""

    actor_id: str
    num_envs: int
    vectorized_tables: int
    seed: int
    cpu_affinity: bool = True
    niceness: int | None = None
    max_traversal_depth: int = 2


@dataclass(frozen=True)
class ActorMetrics:
    """Snapshot of runtime metrics reported by an actor."""

    actor_id: str
    timestamp: float
    steps_per_second: float
    queue_latency_ms: float
    num_env_steps: int
    pending_batches: int


@dataclass(frozen=True)
class LearnerMetrics:
    """Telemetry snapshot emitted by the learner client."""

    timestamp: float
    gpu_utilization: float
    gpu_memory_mb: float
    queue_depth: int
    target_queue: int


@dataclass(frozen=True)
class TrajectoryBatch:
    """Placeholder container for experience emitted by an actor."""

    actor_id: str
    batch_id: str
    num_steps: int
    timestamp: float
    payload: Mapping[str, Any]


__all__ = [
    "BankrollState",
    "ActorRuntimeConfig",
    "ActorMetrics",
    "LearnerMetrics",
    "TrajectoryBatch",
]
