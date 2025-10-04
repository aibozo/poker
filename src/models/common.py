"""Shared building blocks for poker model architectures."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def _kaiming_init(module: nn.Module) -> None:
    """Apply Kaiming uniform init to linear layers for stable starts."""

    if isinstance(module, nn.Linear):
        nn.init.kaiming_uniform_(module.weight, a=5**0.5)
        if module.bias is not None:
            nn.init.uniform_(module.bias, -0.01, 0.01)


class ResidualBlock(nn.Module):
    """Two-layer residual MLP block with layer norm and dropout."""

    def __init__(self, dim: int, *, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim, dim)
        self.apply(_kaiming_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        residual = x
        out = self.layer_norm(x)
        out = self.linear1(out)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.linear2(out)
        out = self.dropout(out)
        return residual + out


class MLPTrunk(nn.Module):
    """Shared MLP trunk with configurable input stack and residual blocks."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        num_input_layers: int,
        num_residual_blocks: int,
        dropout: float,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(max(num_input_layers, 1)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.input_stack = nn.Sequential(*layers)
        self.residual_blocks = nn.ModuleList(
            ResidualBlock(hidden_dim, dropout=dropout) for _ in range(max(num_residual_blocks, 0))
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.apply(_kaiming_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        activations = self.input_stack(x)
        for block in self.residual_blocks:
            activations = block(activations)
        return self.output_norm(activations)


@dataclass(frozen=True)
class TrunkConfig:
    """Configuration parameters shared across model trunks."""

    hidden_dim: int = 1024
    num_input_layers: int = 2
    num_residual_blocks: int = 4
    dropout: float = 0.1
