"""Counterfactual value network used by Deep CFR training."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from env.observers import PRIVATE_OBSERVATION_SPEC, PUBLIC_OBSERVATION_SPEC
from models.common import MLPTrunk, TrunkConfig


@dataclass(frozen=True)
class ValueNetworkConfig:
    """Configuration for the shared observation trunk and scalar head."""

    public_dim: int = PUBLIC_OBSERVATION_SPEC.size
    private_dim: int = PRIVATE_OBSERVATION_SPEC.size
    trunk: TrunkConfig = field(
        default_factory=lambda: TrunkConfig(
            hidden_dim=1536,
            num_input_layers=2,
            num_residual_blocks=6,
            dropout=0.1,
        )
    )

    def __post_init__(self) -> None:
        if self.public_dim <= 0 or self.private_dim <= 0:
            raise ValueError("observation dimensions must be positive")


class ValueNetwork(nn.Module):
    """Predicts counterfactual value estimates conditioned on observations."""

    def __init__(self, config: ValueNetworkConfig | None = None) -> None:
        super().__init__()
        self._config = config or ValueNetworkConfig()
        trunk_cfg = self._config.trunk
        input_dim = self._config.public_dim + self._config.private_dim
        self._trunk = MLPTrunk(
            input_dim=input_dim,
            hidden_dim=trunk_cfg.hidden_dim,
            num_input_layers=trunk_cfg.num_input_layers,
            num_residual_blocks=trunk_cfg.num_residual_blocks,
            dropout=trunk_cfg.dropout,
        )
        self._head = nn.Sequential(
            nn.Linear(trunk_cfg.hidden_dim, trunk_cfg.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(trunk_cfg.hidden_dim // 2, 1),
        )

    def forward(
        self,
        public_obs: torch.Tensor,
        private_obs: torch.Tensor,
    ) -> torch.Tensor:  # type: ignore[override]
        if public_obs.shape[0] != private_obs.shape[0]:
            raise ValueError("public and private observations must share batch size")
        if public_obs.shape[1] != self._config.public_dim:
            raise ValueError("unexpected public observation dimension")
        if private_obs.shape[1] != self._config.private_dim:
            raise ValueError("unexpected private observation dimension")
        fused = torch.cat([public_obs, private_obs], dim=-1)
        hidden = self._trunk(fused)
        return self._head(hidden)


__all__ = ["ValueNetwork", "ValueNetworkConfig"]
