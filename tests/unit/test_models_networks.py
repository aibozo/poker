from __future__ import annotations

import torch

from models.advantage import AdvantageNetwork, AdvantageNetworkConfig
from models.value import ValueNetwork, ValueNetworkConfig


def test_advantage_network_produces_per_street_outputs() -> None:
    config = AdvantageNetworkConfig(action_dim=16)
    network = AdvantageNetwork(config)
    batch = 8
    public_obs = torch.randn(batch, config.public_dim)
    private_obs = torch.randn(batch, config.private_dim)
    outputs = network(public_obs, private_obs)
    assert set(outputs.keys()) == set(network.streets)
    for tensor in outputs.values():
        assert tensor.shape == (batch, config.action_dim)
    loss = sum(tensor.mean() for tensor in outputs.values())
    loss.backward()


def test_value_network_returns_scalar_estimate() -> None:
    config = ValueNetworkConfig()
    network = ValueNetwork(config)
    batch = 4
    public_obs = torch.randn(batch, config.public_dim)
    private_obs = torch.randn(batch, config.private_dim)
    output = network(public_obs, private_obs)
    assert output.shape == (batch, 1)
    output.mean().backward()
