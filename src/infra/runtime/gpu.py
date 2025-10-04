"""Helpers for sampling GPU telemetry."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from typing import Tuple

import torch

try:  # pragma: no cover - optional dependency
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore


@lru_cache(maxsize=1)
def _nvml_available() -> bool:
    """Lazy-check whether NVML is available and initialises it on first use."""

    if pynvml is None:
        return False
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:  # pragma: no cover - depends on system NVML state
        return False
    return True


def _query_with_nvml(index: int) -> Tuple[float, float]:
    """Return (util %, used memory MB) via NVML for the selected GPU."""

    if not _nvml_available():
        return (0.0, 0.0)
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        util_rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = float(util_rates.gpu)
        memory_mb = float(mem_info.used) / (1024.0**2)
        return (util, memory_mb)
    except pynvml.NVMLError:  # pragma: no cover - defensive fallback
        return (0.0, 0.0)


def _query_with_nvidia_smi(index: int) -> Tuple[float, float]:
    """Return (util %, used memory MB) via `nvidia-smi` CLI for the selected GPU."""

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={index}",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return (0.0, 0.0)
    line = result.stdout.strip().splitlines()[0] if result.stdout else ""
    parts = [p.strip() for p in line.split(",") if p.strip()]
    if len(parts) != 2:
        return (0.0, 0.0)
    try:
        util = float(parts[0])
        memory_mb = float(parts[1])
    except ValueError:
        return (0.0, 0.0)
    return (util, memory_mb)


def sample_gpu_telemetry(device: torch.device | None = None) -> Tuple[float, float]:
    """Return (util %, used memory MB) for the selected CUDA device.

    Falls back gracefully to 0.0 metrics when CUDA is unavailable.
    """

    if not torch.cuda.is_available():
        return (0.0, 0.0)
    resolved = device or torch.device("cuda", torch.cuda.current_device())
    if resolved.type != "cuda":
        return (0.0, 0.0)
    index = resolved.index if resolved.index is not None else torch.cuda.current_device()
    util, memory_mb = _query_with_nvml(index)
    if util == 0.0 and memory_mb == 0.0:
        util, memory_mb = _query_with_nvidia_smi(index)
    if memory_mb == 0.0:  # fall back to allocator stats if CLI unavailable
        try:
            memory_mb = float(torch.cuda.memory_allocated(index)) / (1024.0**2)
        except RuntimeError:  # pragma: no cover - defensive fallback
            memory_mb = 0.0
    return (util, memory_mb)


__all__ = ["sample_gpu_telemetry"]
