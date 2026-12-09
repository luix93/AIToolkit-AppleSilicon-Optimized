#!/usr/bin/env python3
"""Setup & verification helper for AIToolkit-AppleSilicon-Optimized.

Manages the tested PyTorch 2.15.0 profile on macOS Apple Silicon without
touching upstream `ostris/ai-toolkit` files.

Usage:
  python install.py --check          # Read-only status check
  python install.py                  # Install Torch 2.15.0 + build/verify int8_ext
  python install.py --keep-torch     # Keep existing Torch, only verify & build kernels
  python install.py --install-pth    # Also add a site-packages .pth hook for legacy CLI jobs
"""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig

RECOMMENDED_TORCH = {
    "torch": "2.15.0",
    "torchvision": "0.29.2",
    "torchaudio": "2.11.0",
}

PTH_FILENAME = "aitk_applesilicon_optimized.pth"


def _run(cmd):
    print(f"+ {' '.join(cmd)}")
    return subprocess.run(cmd, check=False).returncode


def _check_env():
    print(f"Python:     {sys.executable} ({sys.version.split()[0]})")
    print(f"Platform:   {sys.platform}")
    print(f"xcrun:      {shutil.which('xcrun') or 'MISSING'}")
    print(f"ninja:      {shutil.which('ninja') or 'checking python module...'}")
    try:
        import torch
        import torchvision

        print(f"torch:      {torch.__version__} (mps={torch.backends.mps.is_available()})")
        print(f"torchvision:{torchvision.__version__}")
    except Exception as e:
        print(f"torch:      ERROR ({e!r})")

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, os.path.dirname(here))
    try:
        from _patches._hardware import cpu_brand, has_matrix_units, is_ultra, system_memory_gb

        print(
            f"Hardware:   {cpu_brand()} | {system_memory_gb():.0f} GiB | "
            f"M5+ matrix units={has_matrix_units()} | Ultra={is_ultra()}"
        )
    except Exception as e:
        print(f"Hardware:   {e!r}")


def _install_torch():
    uv = shutil.which("uv")
    pkgs = [f"{k}=={v}" for k, v in RECOMMENDED_TORCH.items()]
    if uv:
        cmd = [uv, "pip", "install", "--python", sys.executable, *pkgs]
    else:
        cmd = [sys.executable, "-m", "pip", "install", *pkgs]
    rc = _run(cmd)
    if rc != 0:
        raise SystemExit(f"Failed to install recommended PyTorch stack (rc={rc})")


def _install_pth():
    ext_dir = os.path.dirname(os.path.abspath(__file__))
    site_dir = sysconfig.get_paths()["purelib"]
    pth_path = os.path.join(site_dir, PTH_FILENAME)
    ext_parent = os.path.dirname(ext_dir)
    pkg_name = os.path.basename(ext_dir)
    line = (
        f"import sys, os; "
        f"os.environ.get('AITK_MPS_OPT', '1') != '0' and "
        f"(sys.path.insert(0, {ext_parent!r}) if {ext_parent!r} not in sys.path else None) or True; "
        f"__import__({pkg_name!r}) if os.environ.get('AITK_MPS_OPT', '1') != '0' else None\n"
    )
    with open(pth_path, "w") as f:
        f.write(line)
    print(f"Wrote {pth_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Read-only environment check")
    ap.add_argument("--keep-torch", action="store_true", help="Do not modify installed Torch")
    ap.add_argument("--install-pth", action="store_true", help="Install site-packages .pth hook")
    args = ap.parse_args()

    if args.check:
        _check_env()
        return

    if sys.platform != "darwin":
        print("Non-macOS platform detected; nothing to install.")
        return

    if not args.keep_torch:
        _install_torch()

    if args.install_pth:
        _install_pth()

    _check_env()

    # Warm up and parity-check native Metal 4.1 int8_ext.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from _patches.int_mm_mps import native_int8_module

    mod = native_int8_module()
    if mod is not None:
        print("Setup verified: Metal 4.1 int8_ext compiled and passed parity canary.")
    else:
        print("Setup finished (native int8_ext unavailable or disabled; fallbacks active).")


if __name__ == "__main__":
    main()
