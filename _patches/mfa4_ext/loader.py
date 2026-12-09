"""JIT loader for Metal 4.1 FlashAttention-2 forward+backward extension."""

import os
import shutil

from .._hardware import has_matrix_units
from .._native_build import build_root, ensure_ninja_on_path, nospace_torch_lib

TAG = "[aitk-mps/mfa4_ext]"

_mod = None
_tried = False


def module():
    global _mod, _tried
    if _tried:
        return _mod
    _tried = True

    if os.environ.get("AITK_MPS_FLASH_ATTN", "1") == "0":
        return None
    if not has_matrix_units():
        print(f"{TAG} M5-class matrix units not detected; mfa4_ext disabled.")
        return None
    if shutil.which("xcrun") is None:
        print(f"{TAG} xcrun/Metal toolchain not found; mfa4_ext disabled.")
        return None
    if not ensure_ninja_on_path():
        print(f"{TAG} ninja binary not found; mfa4_ext disabled.")
        return None

    try:
        import torch.utils.cpp_extension as cpp
        from torch.utils.cpp_extension import load as cpp_load
    except Exception as e:
        print(f"{TAG} torch.utils.cpp_extension unavailable: {e!r}")
        return None

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "flash_train.mm")
    root = build_root()
    build_dir = os.path.join(root, "mfa4_ext")
    os.makedirs(build_dir, exist_ok=True)

    saved = cpp.TORCH_LIB_PATH
    try:
        cpp.TORCH_LIB_PATH = nospace_torch_lib(root)
        _mod = cpp_load(
            name="aitk_mps_flash_train",
            sources=[src],
            extra_cflags=["-ObjC++"],
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception as e:
        print(f"{TAG} build failed; mfa4_ext disabled: {e!r}")
        _mod = None
    finally:
        cpp.TORCH_LIB_PATH = saved
    return _mod


def available() -> bool:
    return module() is not None
