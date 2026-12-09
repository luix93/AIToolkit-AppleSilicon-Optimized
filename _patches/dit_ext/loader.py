"""JIT loader for Metal fused DiT autograd primitives (dit_train.mm)."""

import os
import shutil

from .._hardware import is_mps_available
from .._native_build import build_root, ensure_ninja_on_path, nospace_torch_lib

TAG = "[aitk-mps/dit_ext]"

_mod = None
_tried = False


def module():
    global _mod, _tried
    if _tried:
        return _mod
    _tried = True

    if os.environ.get("AITK_MPS_DIT_EXT", "1") == "0":
        return None
    if not is_mps_available():
        return None
    if shutil.which("xcrun") is None or not ensure_ninja_on_path():
        return None

    try:
        import torch.utils.cpp_extension as cpp
        from torch.utils.cpp_extension import load as cpp_load
    except Exception as e:
        print(f"{TAG} cpp_extension unavailable: {e!r}")
        return None

    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "dit_train.mm")
    root = build_root()
    build_dir = os.path.join(root, "dit_ext")
    os.makedirs(build_dir, exist_ok=True)

    saved = cpp.TORCH_LIB_PATH
    try:
        cpp.TORCH_LIB_PATH = nospace_torch_lib(root)
        _mod = cpp_load(
            name="aitk_mps_dit_train",
            sources=[src],
            extra_cflags=["-ObjC++"],
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception as e:
        print(f"{TAG} build failed; dit_ext disabled: {e!r}")
        _mod = None
    finally:
        cpp.TORCH_LIB_PATH = saved
    return _mod


def available() -> bool:
    return module() is not None
