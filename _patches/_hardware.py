"""Apple Silicon hardware, memory, and PyTorch capability detection."""

import os
import re
import subprocess
import sys

import torch

_CHIP_RE = re.compile(r"^Apple M(\d+)(?:\s+(\w+))?$")
MATRIX_UNIT_GENERATION = 5


def cpu_brand() -> str:
    """Return machdep.cpu.brand_string (e.g. 'Apple M5 Ultra'), or ''."""
    try:
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
            timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def system_memory_gb() -> float:
    """Return total unified physical memory in GiB, or 0.0 if unreadable."""
    try:
        raw = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "hw.memsize"],
            text=True,
            timeout=2,
        ).strip()
        return int(raw) / (1024**3)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0


def apple_chip(brand: str | None = None):
    """Parse ('Apple M5 Ultra') -> (5, 'Ultra'); unknown -> (None, None)."""
    text = (cpu_brand() if brand is None else brand).strip()
    match = _CHIP_RE.match(text)
    if match is None:
        return None, None
    return int(match[1]), match[2] or ""


def has_matrix_units(brand: str | None = None) -> bool:
    """M5-or-newer GPU required for Metal 4 TensorOps / MPP matmul2d kernels."""
    gen, _ = apple_chip(brand)
    return gen is not None and gen >= MATRIX_UNIT_GENERATION


def is_ultra(brand: str | None = None) -> bool:
    """M5+ Ultra tier (enables Ultra-tuned GEMM schedules)."""
    gen, tier = apple_chip(brand)
    return gen is not None and gen >= MATRIX_UNIT_GENERATION and tier == "Ultra"


def is_mps_available() -> bool:
    return (
        sys.platform == "darwin"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def master_enabled() -> bool:
    """Master kill switch: AITK_MPS_OPT=0 disables all patches cleanly."""
    if not is_mps_available():
        return False
    return os.environ.get("AITK_MPS_OPT", "1") != "0"
