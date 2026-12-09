"""Unified memory support for high-RAM Apple Silicon (macOS MPS).

Upstream `toolkit/util/unified_memory.py` disables module-level `.to('cpu')`
no-ops on `sys.platform == 'darwin'`, and `toolkit/memory_management`
(`layer_offloading: true`) silently falls back to CPU execution in
`LinearLayerMemoryManager.backward` whenever `device.type != 'cuda'`.

On a 128-512 GB unified-memory Mac, CPU offloading frees no physical RAM and
turns offloaded linear layers into CPU matmuls. This patch:
  1. Makes `torch.nn.Module.to('cpu')` / `.cpu()` a no-op (preserving dtype and
     memory_format conversions) when unified RAM >= threshold (default 96 GiB).
  2. Guards `MemoryManager.attach` so `layer_offloading` on MPS refuses to wrap
     modules in the CPU-fallback `LinearLayerMemoryManager` unless explicitly
     forced via `AITK_MPS_ALLOW_CPU_OFFLOAD=1`.

Kill switch: `AITK_MPS_UNIFIED_MEMORY=0` (or `AITK_DISABLE_UNIFIED_MEMORY=1`).
"""

import os
import torch

from ._hardware import cpu_brand, is_mps_available, system_memory_gb

TAG = "[aitk-mps/unified_memory]"
_installed = False


def install() -> bool:
    global _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_DISABLE_UNIFIED_MEMORY", "0") == "1":
        return False
    if os.environ.get("AITK_MPS_UNIFIED_MEMORY", "1") == "0":
        return False

    min_gb = float(os.environ.get("AITK_MPS_UNIFIED_MIN_GB", "96"))
    mem_gb = system_memory_gb()
    if mem_gb < min_gb and os.environ.get("AITK_MPS_UNIFIED_MEMORY") != "1":
        return False

    _installed = True

    # 0. Cap per-process MPS memory fraction so runaway graphs raise a clean
    #    Python OOM instead of starving macOS wired memory.
    mem_frac_str = os.environ.get("AITK_MPS_MEMORY_FRACTION", "0.75")
    try:
        mem_frac = float(mem_frac_str)
        if 0.0 < mem_frac < 1.0 and hasattr(torch.mps, "set_per_process_memory_fraction"):
            torch.mps.set_per_process_memory_fraction(mem_frac)
    except Exception:
        mem_frac = 0.0

    # 1. Patch nn.Module.to / .cpu (mirrors toolkit/util/unified_memory.py)
    orig_to = torch.nn.Module.to

    def _mps_unified_to(self, *args, **kwargs):
        device, dtype, non_blocking, memory_format = torch._C._nn._parse_to(
            *args, **kwargs
        )
        if device is None or device.type != "cpu":
            return orig_to(self, *args, **kwargs)
        new_kwargs = {}
        if dtype is not None:
            new_kwargs["dtype"] = dtype
        if memory_format is not None:
            new_kwargs["memory_format"] = memory_format
        if not new_kwargs:
            return self
        return orig_to(self, non_blocking=non_blocking, **new_kwargs)

    def _mps_unified_cpu(self):
        return self

    torch.nn.Module.to = _mps_unified_to
    torch.nn.Module.cpu = _mps_unified_cpu

    # Also update toolkit.util.unified_memory so callers checking is_unified_memory() see True.
    try:
        import toolkit.util.unified_memory as um

        um._patched = True
        um.is_unified_memory = lambda: True
    except Exception:
        pass

    # 2. Guard MemoryManager.attach against CPU-fallback layer_offloading on MPS.
    if os.environ.get("AITK_MPS_ALLOW_CPU_OFFLOAD", "0") != "1":
        try:
            from toolkit.memory_management.manager import MemoryManager

            orig_attach = MemoryManager.attach.__func__

            @classmethod
            def _guarded_attach(
                cls,
                module,
                device,
                offload_percent=1.0,
                ignore_modules=None,
            ):
                dev = torch.device(device)
                if dev.type == "mps":
                    print(
                        f"{TAG} Skipping MemoryManager.attach on MPS "
                        f"({mem_gb:.0f} GiB unified memory): upstream layer_offloading "
                        f"executes non-CUDA Linear backward on CPU. Keeping module resident on MPS."
                    )
                    module.to(dev)
                    return
                return orig_attach(
                    cls,
                    module,
                    device,
                    offload_percent=offload_percent,
                    ignore_modules=[] if ignore_modules is None else ignore_modules,
                )

            MemoryManager.attach = _guarded_attach
        except Exception as e:
            print(f"{TAG} Could not guard MemoryManager.attach: {e!r}")

    print(
        f"{TAG} Enabled macOS unified memory mode ({cpu_brand()}, "
        f"{mem_gb:.0f} GiB): module .to('cpu') is a no-op and CPU offloading is guarded."
    )
    return True
