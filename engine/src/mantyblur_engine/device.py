"""Compute-device selection and memory probes (MPS first, CPU fallback; never CUDA-only)."""

from __future__ import annotations

from dataclasses import dataclass

import psutil
import torch


def select_device(preferred: str = "auto") -> torch.device:
    """Return the compute device. ``auto`` prefers MPS, then CPU.

    CUDA is honoured only if explicitly requested, so no code path depends on it.
    """
    if preferred == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preferred == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available on this machine")
    return torch.device(preferred)


@dataclass
class MemorySample:
    rss_mb: float
    mps_allocated_mb: float
    mps_driver_mb: float


def sample_memory() -> MemorySample:
    rss = psutil.Process().memory_info().rss / 2**20
    alloc = driver = 0.0
    if torch.backends.mps.is_available():
        alloc = torch.mps.current_allocated_memory() / 2**20
        driver = torch.mps.driver_allocated_memory() / 2**20
    return MemorySample(rss, alloc, driver)


class PeakMemory:
    """Tracks peak RSS / MPS memory across explicit ``sample()`` calls."""

    def __init__(self) -> None:
        self.peak = MemorySample(0.0, 0.0, 0.0)

    def sample(self) -> MemorySample:
        s = sample_memory()
        self.peak = MemorySample(
            max(self.peak.rss_mb, s.rss_mb),
            max(self.peak.mps_allocated_mb, s.mps_allocated_mb),
            max(self.peak.mps_driver_mb, s.mps_driver_mb),
        )
        return s


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
