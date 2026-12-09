"""Runtime-keyed native ObjC++/Metal extension build helpers."""

import hashlib
import os
import shutil

import torch


def build_root() -> str:
    identity = (
        f"{torch.__version__}:{torch.version.git_version}:"
        f"{os.path.realpath(torch.__file__)}"
    )
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return os.path.join("/tmp/aitk_mps_build", suffix)


def ensure_ninja_on_path() -> bool:
    """Make sure the `ninja` binary is discoverable on PATH."""
    if shutil.which("ninja") is not None:
        return True
    try:
        import ninja

        bin_dir = getattr(ninja, "BIN_DIR", None) or os.path.join(
            os.path.dirname(ninja.__file__), "data", "bin"
        )
        if os.path.isdir(bin_dir):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        return False
    return shutil.which("ninja") is not None


def nospace_torch_lib(root: str) -> str:
    """Return a space-free path to torch/lib (cpp_extension leaves -L unquoted)."""
    import torch.utils.cpp_extension as cpp

    real = cpp.TORCH_LIB_PATH
    if " " not in real:
        return real
    os.makedirs(root, exist_ok=True)
    link = os.path.join(root, "torchlib")
    try:
        if os.path.islink(link):
            os.unlink(link)
        os.symlink(real, link)
    except OSError:
        return real
    return link
