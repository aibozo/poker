"""Learner bridge integrating replay sampling and control-plane metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from typing import TYPE_CHECKING, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from env.core.constants import Street
from infra.control.controller import ControlPlane
from infra.runtime.gpu import sample_gpu_telemetry
from models.advantage import AdvantageNetwork, AdvantageNetworkConfig
from models.common import TrunkConfig
from models.value import ValueNetwork, ValueNetworkConfig

try:  # pragma: no cover - optional dependency
    from omegaconf import OmegaConf
except ImportError:  # pragma: no cover
    OmegaConf = None  # type: ignore

if TYPE_CHECKING:  # pragma: no cover
    from infra.buffers.prioritized_lmdb import PrioritizedLMDB, PrioritizedSample
else:  # pragma: no cover
    PrioritizedLMDB = object  # type: ignore
    PrioritizedSample = object  # type: ignore


@dataclass
class LearnerClientConfig:
    """Configuration options for the learner client."""

    sample_batch_size: int = 32
    target_queue: int = 1024
    learning_rate: float = 3e-4
    advantage_learning_rate: float | None = None
    value_learning_rate: float | None = None
    max_grad_norm: float = 5.0
    device: str = "cpu"
    learning_rate_decay: float | None = None
    optimizer: str = "adamw"
    use_fused_adamw: bool = True
    enable_tf32: bool = True
    advantage_network: AdvantageNetworkConfig = field(default_factory=AdvantageNetworkConfig)
    value_network: ValueNetworkConfig = field(default_factory=ValueNetworkConfig)

    def resolved_advantage_lr(self) -> float:
        return self.advantage_learning_rate or self.learning_rate

    def resolved_value_lr(self) -> float:
        return self.value_learning_rate or self.learning_rate


@dataclass
class _TrainingBatch:
    public: np.ndarray
    private: np.ndarray
    streets: np.ndarray
    value_targets: np.ndarray
    advantage_targets: np.ndarray
    legal_action_masks: np.ndarray
    policy_probabilities: np.ndarray


@dataclass
class TrainingStepMetrics:
    """Aggregated statistics emitted after a learner optimisation step."""

    total_loss: float = 0.0
    advantage_loss: float = 0.0
    value_loss: float = 0.0
    mean_abs_residual: float = 0.0
    mean_target_regret: float = 0.0
    predicted_policy_entropy: float = 0.0
    target_policy_entropy: float = 0.0
    adv_gradient_norm: float = 0.0
    value_gradient_norm: float = 0.0
    preprocess_time_ms: float = 0.0
    forward_time_ms: float = 0.0
    backward_time_ms: float = 0.0
    optimizer_time_ms: float = 0.0
    max_cuda_memory_mb: float = 0.0

    @classmethod
    def empty(cls) -> "TrainingStepMetrics":
        return cls()


class LearnerClient:
    """Consumes prioritized samples and performs Deep CFR-style updates."""

    def __init__(
        self,
        *,
        buffer: PrioritizedLMDB,
        control_plane: ControlPlane,
        config: LearnerClientConfig | None = None,
    ) -> None:
        self._buffer = buffer
        self._control = control_plane
        self._config = config or LearnerClientConfig()
        if OmegaConf is not None:
            if not isinstance(self._config.advantage_network, AdvantageNetworkConfig):
                adv_obj = OmegaConf.to_object(self._config.advantage_network)
                if "trunk" in adv_obj and isinstance(adv_obj["trunk"], dict):
                    adv_obj["trunk"] = TrunkConfig(**adv_obj["trunk"])
                self._config = dataclass_replace(
                    self._config,
                    advantage_network=AdvantageNetworkConfig(**adv_obj),
                )
            if not isinstance(self._config.value_network, ValueNetworkConfig):
                val_obj = OmegaConf.to_object(self._config.value_network)
                if "trunk" in val_obj and isinstance(val_obj["trunk"], dict):
                    val_obj["trunk"] = TrunkConfig(**val_obj["trunk"])
                self._config = dataclass_replace(
                    self._config,
                    value_network=ValueNetworkConfig(**val_obj),
                )
        self._device = torch.device(self._config.device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for learner but no CUDA device is available")
        self._device_index = (
            self._device.index
            if self._device.index is not None
            else torch.cuda.current_device() if self._device.type == "cuda" else None
        )
        if self._device.type == "cuda" and self._config.enable_tf32:
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True  # type: ignore[attr-defined]
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = True  # type: ignore[attr-defined]
        advantage_cfg = self._config.advantage_network
        if isinstance(advantage_cfg, dict):
            trunk = advantage_cfg.get("trunk")
            if isinstance(trunk, dict):
                advantage_cfg["trunk"] = TrunkConfig(**trunk)
            advantage_cfg = AdvantageNetworkConfig(**advantage_cfg)
        value_cfg = self._config.value_network
        if isinstance(value_cfg, dict):
            trunk = value_cfg.get("trunk")
            if isinstance(trunk, dict):
                value_cfg["trunk"] = TrunkConfig(**trunk)
            value_cfg = ValueNetworkConfig(**value_cfg)

        self._advantage_model = AdvantageNetwork(advantage_cfg).to(self._device)
        self._value_model = ValueNetwork(value_cfg).to(self._device)
        optimizer_name = (self._config.optimizer or "adamw").lower()
        optimizer_kwargs: dict[str, float | bool] = {}
        if optimizer_name == "adamw":
            optimizer_cls = optim.AdamW
            if self._device.type == "cuda" and self._config.use_fused_adamw:
                optimizer_kwargs["fused"] = True
        elif optimizer_name == "adam":
            optimizer_cls = optim.Adam
        else:
            raise ValueError(f"Unsupported optimizer specified: {self._config.optimizer!r}")

        def _build_optimizer(parameters, lr: float) -> optim.Optimizer:
            try:
                return optimizer_cls(parameters, lr=lr, **optimizer_kwargs)
            except TypeError:
                # Fallback for PyTorch builds without fused support.
                if "fused" in optimizer_kwargs:
                    kwargs = {k: v for k, v in optimizer_kwargs.items() if k != "fused"}
                    return optimizer_cls(parameters, lr=lr, **kwargs)
                raise

        self._adv_optimizer = _build_optimizer(
            self._advantage_model.parameters(), self._config.resolved_advantage_lr()
        )
        self._value_optimizer = _build_optimizer(
            self._value_model.parameters(), self._config.resolved_value_lr()
        )
        self._loss_fn = nn.MSELoss()
        self._lr_decay = self._config.learning_rate_decay

    @property
    def target_queue(self) -> int:
        return self._config.target_queue

    def fetch_samples(self, count: int | None = None) -> List["PrioritizedSample"]:
        batch_size = count or self._config.sample_batch_size
        return self._buffer.sample(batch_size)

    def train_step(self, samples: List["PrioritizedSample"]) -> TrainingStepMetrics:
        if not samples:
            return TrainingStepMetrics.empty()
        batch = self._build_training_batch(samples)
        if batch is None:
            return TrainingStepMetrics.empty()

        synchronize = self._device.type == "cuda"
        if synchronize:
            torch.cuda.reset_peak_memory_stats(self._device)

        def _stamp() -> float:
            if synchronize:
                torch.cuda.synchronize(self._device)
            return time.perf_counter()

        preprocess_start = _stamp()

        public_tensor = torch.as_tensor(batch.public, dtype=torch.float32, device=self._device)
        private_tensor = torch.as_tensor(batch.private, dtype=torch.float32, device=self._device)
        street_tensor = torch.as_tensor(batch.streets, dtype=torch.long, device=self._device)
        reward_tensor = torch.as_tensor(
            batch.value_targets, dtype=torch.float32, device=self._device
        ).unsqueeze(-1)
        advantage_target_tensor = torch.as_tensor(
            batch.advantage_targets, dtype=torch.float32, device=self._device
        )
        legal_mask_tensor = torch.as_tensor(
            batch.legal_action_masks, dtype=torch.float32, device=self._device
        )
        policy_tensor = torch.as_tensor(
            batch.policy_probabilities, dtype=torch.float32, device=self._device
        )

        preprocess_time_ms = (_stamp() - preprocess_start) * 1000.0

        forward_start = _stamp()
        advantage_outputs = self._advantage_model(public_tensor, private_tensor)
        selected_advantages = torch.zeros(
            reward_tensor.shape[0], self._advantage_model.output_dim, device=self._device
        )
        for street, idx in self._advantage_model.street_to_index.items():
            mask = street_tensor == idx
            if mask.any():
                selected_advantages[mask] = advantage_outputs[street][mask]
        value_predictions = self._value_model(public_tensor, private_tensor)
        forward_time_ms = (_stamp() - forward_start) * 1000.0

        self._adv_optimizer.zero_grad()
        self._value_optimizer.zero_grad()

        diff = selected_advantages - advantage_target_tensor
        weight_tensor = torch.where(policy_tensor > 0, policy_tensor, legal_mask_tensor)
        mask_sums = weight_tensor.sum(dim=-1, keepdim=True).clamp(min=1.0)
        advantage_loss = ((diff.pow(2) * weight_tensor).sum(dim=-1) / mask_sums.squeeze(-1)).mean()
        value_loss = self._loss_fn(value_predictions, reward_tensor)
        total_loss = advantage_loss + value_loss

        backward_start = _stamp()

        with torch.no_grad():
            legal_action_counts = legal_mask_tensor.sum(dim=-1).clamp(min=1.0)
            target_abs = (advantage_target_tensor.abs() * legal_mask_tensor).sum(dim=-1)
            residual_abs = (diff.abs() * legal_mask_tensor).sum(dim=-1)
            mean_target_regret = float((target_abs / legal_action_counts).mean().item())
            mean_abs_residual = float((residual_abs / legal_action_counts).mean().item())

            mask = legal_mask_tensor > 0
            masked_logits = selected_advantages.masked_fill(~mask, -1e9)
            max_logits = masked_logits.max(dim=-1, keepdim=True).values
            max_logits = torch.where(
                torch.isfinite(max_logits), max_logits, torch.zeros_like(max_logits)
            )
            stable_logits = masked_logits - max_logits
            exp_logits = torch.exp(stable_logits) * mask.float()
            sum_exp = exp_logits.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            predicted_policy = exp_logits / sum_exp
            pred_entropy = -(predicted_policy * predicted_policy.clamp(min=1e-9).log()).sum(dim=-1)
            mean_pred_entropy = float(pred_entropy.mean().item())

            clipped_policy = policy_tensor.clamp(min=1e-9)
            target_entropy = -(policy_tensor * clipped_policy.log()).sum(dim=-1)
            mean_target_entropy = float(target_entropy.mean().item())

        total_loss.backward()
        backward_time_ms = (_stamp() - backward_start) * 1000.0

        adv_grad_norm = torch.nn.utils.clip_grad_norm_(
            self._advantage_model.parameters(), self._config.max_grad_norm
        )
        value_grad_norm = torch.nn.utils.clip_grad_norm_(
            self._value_model.parameters(), self._config.max_grad_norm
        )

        optimizer_start = _stamp()
        self._adv_optimizer.step()
        self._value_optimizer.step()
        optimizer_time_ms = (_stamp() - optimizer_start) * 1000.0
        max_memory_mb = 0.0
        if synchronize:
            try:
                max_memory_mb = float(torch.cuda.max_memory_allocated(self._device)) / (1024.0**2)
            except RuntimeError:  # pragma: no cover - defensive guard
                max_memory_mb = 0.0

        return TrainingStepMetrics(
            total_loss=float(total_loss.item()),
            advantage_loss=float(advantage_loss.item()),
            value_loss=float(value_loss.item()),
            mean_abs_residual=mean_abs_residual,
            mean_target_regret=mean_target_regret,
            predicted_policy_entropy=mean_pred_entropy,
            target_policy_entropy=mean_target_entropy,
            adv_gradient_norm=float(adv_grad_norm),
            value_gradient_norm=float(value_grad_norm),
            preprocess_time_ms=preprocess_time_ms,
            forward_time_ms=forward_time_ms,
            backward_time_ms=backward_time_ms,
            optimizer_time_ms=optimizer_time_ms,
            max_cuda_memory_mb=max_memory_mb,
        )

    def apply_lr_decay(self) -> None:
        if not self._lr_decay or self._lr_decay >= 1.0:
            return
        for optimizer in (self._adv_optimizer, self._value_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"] * self._lr_decay, 1e-6)

    def _build_training_batch(
        self, samples: Sequence["PrioritizedSample"]
    ) -> _TrainingBatch | None:
        public_rows: list[np.ndarray] = []
        private_rows: list[np.ndarray] = []
        streets: list[int] = []
        value_targets: list[float] = []
        advantage_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        policy_rows: list[np.ndarray] = []

        action_dim = self._advantage_model.output_dim
        street_lookup = self._advantage_model.street_to_index
        for sample in samples:
            payload = sample.batch.payload
            trajectories: Sequence[dict] = payload.get("trajectories", [])
            payload_bb = float(payload.get("big_blind", 2.0))
            for traj in trajectories:
                transitions: Sequence[dict] = traj.get("transitions", [])
                if not transitions:
                    continue
                payouts = traj.get("payouts")
                if not isinstance(payouts, Sequence):
                    continue
                traj_bb = float(traj.get("big_blind", payload_bb))
                normalization = traj_bb if traj_bb > 0 else 1.0
                for step in transitions:
                    seat = step.get("seat")
                    street_name = step.get("street")
                    public_obs = step.get("public_observation") or step.get("observation")
                    private_obs = step.get("private_observation")
                    if (
                        seat is None
                        or street_name is None
                        or public_obs is None
                        or private_obs is None
                    ):
                        continue
                    try:
                        street = Street[street_name]
                    except KeyError:
                        continue
                    street_index = street_lookup.get(street)
                    if street_index is None:
                        continue
                    if not (0 <= int(seat) < len(payouts)):
                        continue
                    raw_value_target = step.get("value_target")
                    if raw_value_target is not None:
                        try:
                            value_target = float(raw_value_target) / normalization
                        except (TypeError, ValueError):
                            value_target = float(payouts[int(seat)]) / normalization
                    else:
                        value_target = float(payouts[int(seat)]) / normalization
                    public_rows.append(np.asarray(public_obs, dtype=np.float32))
                    private_rows.append(np.asarray(private_obs, dtype=np.float32))
                    streets.append(street_index)
                    value_targets.append(value_target)

                    raw_advantage = step.get("advantage_vector")
                    advantage_vec = np.zeros(action_dim, dtype=np.float32)
                    if isinstance(raw_advantage, Sequence):
                        arr = np.asarray(raw_advantage, dtype=np.float32)
                        length = min(arr.shape[0], action_dim)
                        if normalization != 0:
                            advantage_vec[:length] = arr[:length] / normalization
                        else:
                            advantage_vec[:length] = arr[:length]
                    else:
                        advantage_vec.fill(value_target)
                    action_index = step.get("action_index")
                    if (
                        advantage_vec.sum() == 0.0
                        and isinstance(action_index, int)
                        and 0 <= action_index < action_dim
                    ):
                        advantage_vec[action_index] = value_target
                    advantage_rows.append(advantage_vec)

                    raw_mask = step.get("legal_action_mask")
                    mask_vec = np.zeros(action_dim, dtype=np.float32)
                    if isinstance(raw_mask, Sequence):
                        arr = np.asarray(raw_mask, dtype=np.float32)
                        length = min(arr.shape[0], action_dim)
                        mask_vec[:length] = arr[:length]
                    legal_indices = mask_vec > 0
                    if legal_indices.any():
                        centered = advantage_vec[legal_indices]
                        mean = centered.mean()
                        std = centered.std()
                        advantage_vec[legal_indices] = centered - mean
                        if std > 1e-3:
                            advantage_vec[legal_indices] /= std
                    raw_policy = step.get("policy_probabilities")
                    policy_vec = np.zeros(action_dim, dtype=np.float32)
                    if isinstance(raw_policy, Sequence):
                        policy_arr = np.asarray(raw_policy, dtype=np.float32)
                        length = min(policy_arr.shape[0], action_dim)
                        policy_vec[:length] = policy_arr[:length]
                    if mask_vec.sum() == 0.0:
                        if isinstance(action_index, int) and 0 <= action_index < action_dim:
                            mask_vec[action_index] = 1.0
                        else:
                            mask_vec[:] = 1.0
                    if policy_vec.sum() == 0.0:
                        legal_indices = np.nonzero(mask_vec)[0]
                        if legal_indices.size > 0:
                            uniform = 1.0 / legal_indices.size
                            policy_vec[legal_indices] = uniform
                    mask_rows.append(mask_vec)
                    policy_rows.append(policy_vec)

        if not public_rows:
            return None
        public_arr = np.stack(public_rows, axis=0)
        private_arr = np.stack(private_rows, axis=0)
        street_arr = np.asarray(streets, dtype=np.int64)
        value_arr = np.asarray(value_targets, dtype=np.float32)
        advantage_arr = np.stack(advantage_rows, axis=0)
        mask_arr = np.stack(mask_rows, axis=0)
        policy_arr = np.stack(policy_rows, axis=0)
        return _TrainingBatch(
            public=public_arr,
            private=private_arr,
            streets=street_arr,
            value_targets=value_arr,
            advantage_targets=advantage_arr,
            legal_action_masks=mask_arr,
            policy_probabilities=policy_arr,
        )

    def report_metrics(
        self,
        *,
        queue_depth: int,
        gpu_utilization: float | None = None,
        gpu_memory_mb: float | None = None,
    ) -> None:
        util = gpu_utilization
        mem = gpu_memory_mb
        if util is None or mem is None:
            sampled_util, sampled_mem = sample_gpu_telemetry(
                self._device if self._device.type == "cuda" else None
            )
            if util is None:
                util = sampled_util
            if mem is None:
                mem = sampled_mem
        util_f = float(util if util is not None else 0.0)
        mem_f = float(mem if mem is not None else 0.0)
        self._control.update_learner_metrics(
            gpu_utilization=util_f,
            gpu_memory_mb=mem_f,
            queue_depth=queue_depth,
            target_queue=self._config.target_queue,
        )


__all__ = ["LearnerClient", "LearnerClientConfig", "TrainingStepMetrics"]
