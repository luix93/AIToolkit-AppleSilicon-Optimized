"""Parity-gated `torch._int_mm` on MPS backed by Metal 4.1 MPP `int8_ext`.

Ported from ComfyUI-AppleSilicon-Optimized (`_patches/int_mm_mps.py`).
Routes `torch._int_mm(a_i8, b_i8)` on MPS through `int8_ext.i8_matmul2d_nt`
(~105-167 TOP/s on M5 Ultra, bit-exact int8 x int8 -> int32) after passing an
adversarial parity canary against int64 CPU reference.
"""

import os
import torch

from ._hardware import is_mps_available

TAG = "[aitk-mps/int_mm]"

_orig = None
_installed = False
_native = None  # module once parity-proven; False = latched off


def native_int8_module():
    """Lazily build and parity-gate `int8_ext`."""
    global _native
    if _native is not None:
        return _native or None
    _native = False
    if os.environ.get("AITK_MPS_INT8_EXT", "1") == "0":
        return None
    try:
        from .int8_ext import module

        mod = module()
        if mod is None or not hasattr(mod, "i8_matmul2d_nt"):
            return None

        # Adversarial parity canary vs exact int64 CPU reference.
        g = torch.Generator().manual_seed(0)
        for M, K, N in ((3, 129, 5), (16, 4096, 32), (128, 3840, 256)):
            a = torch.randint(-128, 128, (M, K), generator=g, dtype=torch.int8)
            b = torch.randint(-128, 128, (K, N), generator=g, dtype=torch.int8)
            a[:, 0] = -128
            b[0, :] = 127
            ref = (a.long() @ b.long()).to(torch.int32)
            out = mod.i8_matmul2d_nt(a.to("mps"), b.t().contiguous().to("mps"))
            torch.mps.synchronize()
            if not torch.equal(out.cpu(), ref):
                print(
                    f"{TAG} int8_ext parity canary FAILED at ({M},{K},{N}); "
                    f"disabling native INT8 GEMM."
                )
                return None

        # Also verify i8_matmul2d_nt_fused_cs + i8_quant_rowwise.
        x = torch.randn(37, 256, generator=g, dtype=torch.bfloat16)
        w_q = torch.randint(-127, 128, (128, 256), generator=g, dtype=torch.int8)
        w_s = (torch.rand(128, generator=g, dtype=torch.float32) * 0.05 + 1e-4)
        xq_m, xs_m = mod.i8_quant_rowwise(x.to("mps"))
        out_fused = mod.i8_matmul2d_nt_fused_cs(
            xq_m, w_q.to("mps"), xs_m.squeeze(-1).contiguous(), w_s.to("mps")
        )
        ref_i32 = (xq_m.cpu().long() @ w_q.t().long()).to(torch.float32)
        ref_bf16 = (ref_i32 * (xs_m.cpu() * w_s.unsqueeze(0))).to(torch.bfloat16)
        torch.mps.synchronize()
        max_diff = (out_fused.cpu().float() - ref_bf16.float()).abs().max().item()
        if max_diff > 1e-2:
            print(
                f"{TAG} i8_matmul2d_nt_fused_cs parity canary FAILED "
                f"(max_diff={max_diff}); disabling native INT8 GEMM."
            )
            return None

        _native = mod
        print(
            f"{TAG} Metal 4.1 int8_ext parity-proven "
            f"(bit-exact _int_mm + fused_cs max_diff={max_diff:.2e})."
        )
    except Exception as e:
        print(f"{TAG} int8_ext probe failed ({e!r}); staying off.")
    return _native or None


def _int_mm_mps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.device.type == "mps" or b.device.type == "mps":
        mod = native_int8_module()
        if (
            mod is not None
            and a.device.type == "mps"
            and b.device.type == "mps"
            and a.dtype == torch.int8
            and b.dtype == torch.int8
            and a.dim() == 2
            and b.dim() == 2
        ):
            try:
                return mod.i8_matmul2d_nt(a.contiguous(), b.t().contiguous())
            except Exception:
                pass
        out = torch.mm(a.to(torch.float32), b.to(torch.float32))
        return out.round_().to(torch.int32)
    return _orig(a, b)


def install() -> bool:
    global _orig, _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_INT_MM", "1") == "0":
        return False
    if not hasattr(torch, "_int_mm"):
        return False

    _orig = torch._int_mm
    torch._int_mm = _int_mm_mps
    _installed = True
    return True
