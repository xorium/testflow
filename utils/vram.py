"""VRAM diagnostic and cleanup helpers."""

from __future__ import annotations

import gc
import logging
from typing import Optional

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency guard
    import torch
except Exception:  # noqa: BLE001
    torch = None  # type: ignore[assignment]


def flush() -> None:
    """Release VRAM aggressively between stages."""
    LOGGER.info("Flushing VRAM cache")
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_vram(stage: str) -> None:
    """Log VRAM statistics for the active CUDA device."""
    if torch is None or not torch.cuda.is_available():
        LOGGER.debug("CUDA not available, skipping VRAM log for %s", stage)
        return
    device_index = torch.cuda.current_device()
    stats: Optional[torch.cuda.memory.MemoryStats] = None
    try:
        stats = torch.cuda.memory_stats(device_index)
    except Exception as err:  # noqa: BLE001
        LOGGER.warning("Unable to query VRAM stats for %s: %s", stage, err)
    if stats:
        allocated = stats.get("allocated_bytes.all.current", 0)
        reserved = stats.get("reserved_bytes.all.current", 0)
        LOGGER.info(
            "VRAM stats (%s) - allocated: %.2f GiB, reserved: %.2f GiB",
            stage,
            allocated / 1024**3,
            reserved / 1024**3,
        )
