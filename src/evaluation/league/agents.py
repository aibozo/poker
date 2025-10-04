"""Adapters for evaluation agents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolicyHandle:
    """Lightweight wrapper for a policy used during evaluation."""

    name: str
    path: str
    kind: str

    def load(self) -> None:  # pragma: no cover - placeholder
        raise NotImplementedError("Policy loading not implemented yet")


__all__ = ["PolicyHandle"]
