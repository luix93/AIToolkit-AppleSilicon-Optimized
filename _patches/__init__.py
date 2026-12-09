"""Patch registry for AIToolkit-AppleSilicon-Optimized."""

from ._hardware import cpu_brand, is_mps_available, master_enabled, system_memory_gb

TAG = "[aitk-mps]"
_installed = False

PATCH_ORDER = (
    "unified_memory_mps",
    "mps_hygiene",
    "lora_bf16_mps",
    "int_mm_mps",
    "convrot_mps",
    "attention_mps",
    "dit_autograd_mps",
    "conv3d_mps",
    "h3_vsa_mps",
)


def install_all() -> dict[str, bool]:
    global _installed
    if _installed:
        return {}
    import multiprocessing

    if multiprocessing.current_process().name != "MainProcess":
        return {}
    if not master_enabled():
        return {}
    _installed = True

    import torch
    import importlib

    print(
        f"{TAG} Initializing Apple Silicon MPS optimizations "
        f"({cpu_brand()}, {system_memory_gb():.0f} GiB, PyTorch {torch.__version__})"
    )
    results = {}
    for name in PATCH_ORDER:
        try:
            mod = importlib.import_module(f".{name}", package=__name__)
            results[name] = bool(mod.install())
        except Exception as e:
            print(f"{TAG} Patch {name} failed (continuing safely): {e!r}")
            results[name] = False
    return results
