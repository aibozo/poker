"""Observation schema definitions for Hold'em table state encodings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ObservationSpec:
    """Specification for a flat observation tensor."""

    name: str
    size: int
    features: tuple[str, ...]

    def validate(self, values: np.ndarray) -> None:
        if values.ndim != 1:
            raise ValueError(f"{self.name} observation must be 1D, got ndim={values.ndim}")
        if values.shape[0] != self.size:
            raise ValueError(
                f"{self.name} observation expected length {self.size}, got {values.shape[0]}"
            )


@dataclass(frozen=True)
class Observation:
    """Container for an encoded observation vector and its schema."""

    spec: ObservationSpec
    values: np.ndarray

    def __post_init__(self) -> None:
        self.spec.validate(self.values)

    @property
    def size(self) -> int:
        return self.values.shape[0]

    def as_numpy(self) -> np.ndarray:
        """Return the underlying NumPy array."""

        return self.values

    def as_list(self) -> list[float]:
        """Return the observation as a Python list."""

        return self.values.tolist()


def one_hot(index: int | None, size: int) -> np.ndarray:
    """Create a one-hot vector with optional null index."""

    vec = np.zeros(size, dtype=np.float32)
    if index is not None and 0 <= index < size:
        vec[index] = 1.0
    return vec


def concat(parts: Iterable[np.ndarray]) -> np.ndarray:
    """Concatenate multiple 1D arrays into a flat vector."""

    return (
        np.concatenate(tuple(parts), dtype=np.float32) if parts else np.array([], dtype=np.float32)
    )


__all__ = ["Observation", "ObservationSpec", "one_hot", "concat"]
