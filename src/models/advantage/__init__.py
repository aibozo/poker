"""Deep CFR-style advantage network with street-specific heads."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence

import torch
import torch.nn as nn

from env.core.constants import Street
from env.observers import PRIVATE_OBSERVATION_SPEC, PUBLIC_OBSERVATION_SPEC
from models.common import MLPTrunk, TrunkConfig

DEFAULT_STREETS: tuple[Street, ...] = (
    Street.PREFLOP,
    Street.FLOP,
    Street.TURN,
    Street.RIVER,
)


@dataclass(frozen=True)
class AdvantageNetworkConfig:
    """Configuration for the shared trunk and street-specific heads."""

    public_dim: int = PUBLIC_OBSERVATION_SPEC.size
    private_dim: int = PRIVATE_OBSERVATION_SPEC.size
    action_dim: int = 32
    trunk: TrunkConfig = field(
        default_factory=lambda: TrunkConfig(
            hidden_dim=2048,
            num_input_layers=2,
            num_residual_blocks=8,
            dropout=0.1,
        )
    )
    streets: Sequence[Street] = DEFAULT_STREETS

    def __post_init__(self) -> None:
        if self.public_dim <= 0 or self.private_dim <= 0:
            raise ValueError("observation dimensions must be positive")
        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive")
        if not self.streets:
            raise ValueError("at least one street must be configured")
        normalized_streets: list[Street] = []
        for street in self.streets:
            if isinstance(street, Street):
                normalized_streets.append(street)
            elif isinstance(street, str):
                normalized_streets.append(Street[street])
            else:
                raise TypeError(f"Unsupported street type: {type(street)!r}")
        object.__setattr__(self, "streets", tuple(normalized_streets))


class AdvantageNetwork(nn.Module):
    """Shared observation encoder with per-street advantage heads."""

    def __init__(self, config: AdvantageNetworkConfig | None = None) -> None:
        super().__init__()
        self._config = config or AdvantageNetworkConfig()
        self._streets: tuple[Street, ...] = tuple(self._config.streets)
        trunk_cfg = self._config.trunk
        input_dim = self._config.public_dim + self._config.private_dim
        self._trunk = MLPTrunk(
            input_dim=input_dim,
            hidden_dim=trunk_cfg.hidden_dim,
            num_input_layers=trunk_cfg.num_input_layers,
            num_residual_blocks=trunk_cfg.num_residual_blocks,
            dropout=trunk_cfg.dropout,
        )
        self._heads = nn.ModuleDict()
        for street in self._streets:
            key = street.name.lower()
            self._heads[key] = nn.Sequential(
                nn.Linear(trunk_cfg.hidden_dim, trunk_cfg.hidden_dim),
                nn.ReLU(),
                nn.Dropout(trunk_cfg.dropout),
                nn.Linear(trunk_cfg.hidden_dim, self._config.action_dim),
            )
        self._street_to_index: Dict[Street, int] = {
            street: idx for idx, street in enumerate(self._streets)
        }

    @property
    def streets(self) -> tuple[Street, ...]:
        return self._streets

    @property
    def street_to_index(self) -> Mapping[Street, int]:
        return self._street_to_index

    @property
    def output_dim(self) -> int:
        return self._config.action_dim

    def forward(
        self,
        public_obs: torch.Tensor,
        private_obs: torch.Tensor,
    ) -> dict[Street, torch.Tensor]:  # type: ignore[override]
        if public_obs.shape[0] != private_obs.shape[0]:
            raise ValueError("public and private observations must share batch size")
        if public_obs.shape[1] != self._config.public_dim:
            raise ValueError("unexpected public observation dimension")
        if private_obs.shape[1] != self._config.private_dim:
            raise ValueError("unexpected private observation dimension")
        fused = torch.cat([public_obs, private_obs], dim=-1)
        hidden = self._trunk(fused)
        outputs: dict[Street, torch.Tensor] = {}
        for street in self._streets:
            outputs[street] = self._heads[street.name.lower()](hidden)
        return outputs


__all__ = ["AdvantageNetwork", "AdvantageNetworkConfig"]
