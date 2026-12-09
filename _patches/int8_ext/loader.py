"""JIT loader for the Metal 4.1 MPP INT8 GEMM extension (int8_gemm.mm)."""

import os
import shutil

from .._hardware import has_matrix_units, is_ultra
from .._native_build import build_root, ensure_ninja_on_path, nospace_torch_lib

TAG = "[aitk-mps/int8_ext]"

_mod = None
_tried = False


def module():
    global _mod, _tried
    if _tried:
        return _mod
    _tried = True

    if os.environ.get("AITK_MPS_INT8_EXT", "1") == "0":
        return None
    if not has_matrix_units():
        print(f"{TAG} M5-class matrix units not detected; int8_ext disabled.")
        return None
    if shutil.which("xcrun") is None:
        print(f"{TAG} xcrun/Metal toolchain not found; int8_ext disabled.")
        return None
    if not ensure_ninja_on_path():
        print(f"{TAG} ninja binary not found; int8_ext disabled.")
        return None

    # Enable M5 Ultra schedule automatically on Ultra silicon unless overridden.
    if is_ultra() and "ASFP8_INT8_ULTRA_SCHEDULE" not in os.environ:
        os.environ["ASFP8_INT8_ULTRA_SCHEDULE"] = "1"

    try:
        import torch.utils.cpp_extension as cpp
        from torch.utils.cpp_extension import load as cpp_load
    except Exception as e:
        print(f"{TAG} torch.utils.cpp_extension unavailable: {e!r}")
        return None

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "int8_gemm.mm")
    root = build_root()
    build_dir = os.path.join(root, "int8_ext")
    os.makedirs(build_dir, exist_ok=True)

    saved = cpp.TORCH_LIB_PATH
    try:
        cpp.TORCH_LIB_PATH = nospace_torch_lib(root)
        _mod = cpp_load(
            name="aitk_mps_int8_gemm",
            sources=[src],
            extra_cflags=["-ObjC++"],
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception as e:
        print(f"{TAG} build failed; int8_ext disabled: {e!r}")
        _mod = None
    finally:
        cpp.TORCH_LIB_PATH = saved
    return _mod


def available() -> bool:
    return module() is not None
