"""Training control plane with logging integration."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict

from env.core.engine import PayoutSummary
from infra.runtime.state import ActorMetrics, BankrollState, LearnerMetrics
from tools.logging import LogWriter


@dataclass
class ControlState:
    """Minimal representation of the control plane state."""

    paused: bool = False
    run_id: str = "dev"


class ControlPlane:
    """Coordinates pause/resume commands for the actor-learner loop."""

    def __init__(
        self,
        state: ControlState | None = None,
        log_writer: LogWriter | None = None,
        payouts_enabled: bool = True,
    ) -> None:
        self._state = state or ControlState()
        self._log_writer = log_writer
        self._payouts_enabled = payouts_enabled
        self._bankroll = BankrollState.empty()
        self._actor_metrics: Dict[str, ActorMetrics] = {}

    def pause(self) -> None:
        self._state.paused = True
        self._emit(metric="control_state", value=1.0, action="pause")

    def resume(self) -> None:
        self._state.paused = False
        self._emit(metric="control_state", value=0.0, action="resume")

    @property
    def is_paused(self) -> bool:
        return self._state.paused

    def payout_callback(self) -> Callable[[PayoutSummary], None]:
        if not self._payouts_enabled or self._log_writer is None:
            return lambda summary: None
        return self.record_payouts

    def register_actor(self, actor_id: str, **tags: str) -> None:
        """Register a newly created actor with optional metadata tags."""

        if actor_id not in self._actor_metrics:
            self._actor_metrics[actor_id] = ActorMetrics(
                actor_id=actor_id,
                timestamp=0.0,
                steps_per_second=0.0,
                queue_latency_ms=0.0,
                num_env_steps=0,
                pending_batches=0,
            )
        self._emit(metric="actor_event", value=1.0, actor_id=actor_id, event="registered", **tags)

    def update_actor_metrics(self, metrics: ActorMetrics) -> None:
        """Record the latest metrics for an actor and emit structured logs."""

        self._actor_metrics[metrics.actor_id] = metrics
        if self._log_writer is None:
            return
        base_tags = {"actor_id": metrics.actor_id, "run_id": self._state.run_id}
        self._log_writer.log_message(
            component="actor",
            metric="steps_per_second",
            value=metrics.steps_per_second,
            **base_tags,
        )
        self._log_writer.log_message(
            component="actor",
            metric="queue_latency_ms",
            value=metrics.queue_latency_ms,
            **base_tags,
        )
        self._log_writer.log_message(
            component="actor",
            metric="pending_batches",
            value=float(metrics.pending_batches),
            **base_tags,
        )
        self._log_writer.log_message(
            component="actor",
            metric="num_env_steps",
            value=float(metrics.num_env_steps),
            **base_tags,
        )

    @property
    def actor_metrics_snapshot(self) -> Dict[str, ActorMetrics]:
        """Return a copy of the latest metrics per actor."""

        return dict(self._actor_metrics)

    @property
    def learner_metrics(self) -> LearnerMetrics | None:
        return self._learner_metrics

    def update_learner_metrics(
        self,
        *,
        gpu_utilization: float,
        gpu_memory_mb: float,
        queue_depth: int,
        target_queue: int,
    ) -> None:
        metrics = LearnerMetrics(
            timestamp=time.time(),
            gpu_utilization=gpu_utilization,
            gpu_memory_mb=gpu_memory_mb,
            queue_depth=queue_depth,
            target_queue=target_queue,
        )
        self._learner_metrics = metrics
        if self._log_writer is None:
            return
        base_tags = {"run_id": self._state.run_id}
        self._log_writer.log_message(
            component="learner",
            metric="gpu_utilization",
            value=gpu_utilization,
            **base_tags,
        )
        self._log_writer.log_message(
            component="learner",
            metric="gpu_memory_mb",
            value=gpu_memory_mb,
            **base_tags,
        )
        self._log_writer.log_message(
            component="learner",
            metric="queue_depth",
            value=float(queue_depth),
            target_queue=str(target_queue),
            **base_tags,
        )

    def request_pause(self) -> None:
        """Convenience wrapper used by runtime components to pause execution."""

        self.pause()

    def record_payouts(self, summary: PayoutSummary) -> None:
        if not self._payouts_enabled or self._log_writer is None:
            return
        self._bankroll.apply_payout(summary)
        for seat, amount in enumerate(summary.payouts):
            if amount == 0:
                continue
            self._log_writer.log_message(
                component="payout",
                metric="chips",
                value=float(amount),
                run_id=self._state.run_id,
                seat=str(seat),
            )
        if summary.remainder:
            self._log_writer.log_message(
                component="payout",
                metric="remainder",
                value=float(summary.remainder),
                run_id=self._state.run_id,
            )
        if self._log_writer is not None:
            totals = {str(seat): amount for seat, amount in self._bankroll.totals.items()}
            self._log_writer.append_json(
                "bankroll.json",
                {
                    "totals": totals,
                    "payouts": list(summary.payouts),
                },
            )

    def _emit(self, metric: str, value: float, **tags: str) -> None:
        if self._log_writer is None:
            return
        self._log_writer.log_message(
            component="control",
            metric=metric,
            value=value,
            run_id=self._state.run_id,
            **tags,
        )


__all__ = ["ControlPlane", "ControlState"]
