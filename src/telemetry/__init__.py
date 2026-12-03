"""Hardware telemetry and VRAM monitoring package for General Causal LM 48.5M."""

from .hardware import HardwareMonitor, HardwareTelemetry
from .vram_guard import VRAMAlertLevel, VRAMGuard, VRAMThresholdConfig

__all__ = [
    "HardwareMonitor",
    "HardwareTelemetry",
    "VRAMGuard",
    "VRAMAlertLevel",
    "VRAMThresholdConfig",
]

