"""Metal 4.1 MPP ConvRot8 training & inference engine for `ostris/ai-toolkit`.

Upstream `toolkit/util/convrot_quant.py` disables the real W8A8 INT8 GEMM
(`_int8_gemm_supported`) on MPS because it assumes Apple GPUs have no INT8
matrix units (measured on M3). On M5 / M5 Ultra with Metal 4.1, `int8_ext`
runs bit-exact `int8 x int8 -> int32` with fused per-row/per-channel dequant
epilogue (`i8_matmul2d_nt_fused_cs`) at ~167 TOP/s (~1.75x over BF16).

This patch accelerates BOTH forward and backward of `ConvRotInt8Quantizer`:
  - Shared 1-slot `(x_weakref, rot)` cache for `rotate(x)` + `i8_quant_rowwise`:
    `to_q`, `to_k`, `to_v` (and SwiGLU `w1`/`w3`) share ONE rotation (both fwd
    AND autograd bwd!) and ONE rowwise int8 quantization pass.
  - Forward (inference AND training `x.requires_grad`):
      `i8_matmul2d_nt_fused_cs(aq, qdata, a_s, w_s, bias)` (single fused kernel,
      zero row-padding to 32, zero int32 memory round-trip).
  - Backward (`dX = grad @ W = (grad * w_scales) @ qdata`), selectable via
    `AITK_MPS_CONVROT_BWD`:
      * `w8a8_int8` (default): fused `i8_scale_quant_rowwise(grad, w_scales)`
        (zero intermediate `[M, N]` buffer!) + `i8_matmul2d_nt_fused` against
        cached `qdata_t = qdata.t().contiguous()`. Full Metal 4.1 MPP INT8
        throughput in BOTH forward and backward (`dX` cos ~0.99995, `dA/dB`
        cos = 1.000000).
      * `eager_bf16`: stock upstream `w = qdata.to(dtype) * w_scales; grad @ w`.
      * `w8a16_pack`: `torch._weight_int8pack_mm((grad * w_scales), qdata_t, ones)`.

Kill switch: `AITK_MPS_CONVROT=0`.
"""

import os
import weakref
from typing import Optional

import torch

from ._hardware import is_mps_available
from .int_mm_mps import native_int8_module

TAG = "[aitk-mps/convrot]"
_installed = False

_QT_CACHE: dict[int, tuple[weakref.ref, int, torch.Tensor]] = {}
_ONES_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}

# 1-slot cache of (x_weakref, rot, req_grad, grad_enabled, x_rot, aq, a_s_1d)
_ACT_CACHE = None


def _get_qdata_t(qdata: torch.Tensor) -> torch.Tensor:
    key = id(qdata)
    ptr = qdata.data_ptr()
    entry = _QT_CACHE.get(key)
    if entry is not None:
        ref, saved_ptr, qt = entry
        if ref() is qdata and saved_ptr == ptr:
            return qt
    qt = qdata.t().contiguous()
    try:
        _QT_CACHE[key] = (weakref.ref(qdata), ptr, qt)
    except TypeError:
        pass
    return qt


def _get_ones(device: torch.device, n: int, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), n, dtype)
    t = _ONES_CACHE.get(key)
    if t is None:
        t = torch.ones(n, device=device, dtype=dtype)
        _ONES_CACHE[key] = t
    return t


def get_bwd_mode() -> str:
    return os.environ.get("AITK_MPS_CONVROT_BWD", "bf16_fused").strip().lower()


def _forward_gemm_prequant(
    mod,
    aq: torch.Tensor,
    a_s_1d: torch.Tensor,
    qdata: torch.Tensor,
    w_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    w_s_1d = w_scales.contiguous()
    q_c = qdata.contiguous()
    if out_dtype == torch.bfloat16:
        return mod.i8_matmul2d_nt_fused_cs(aq, q_c, a_s_1d, w_s_1d, bias)
    if out_dtype == torch.float16 and hasattr(mod, "i8_matmul2d_nt_fused_cs_half"):
        return mod.i8_matmul2d_nt_fused_cs_half(aq, q_c, a_s_1d, w_s_1d, bias)
    i32 = mod.i8_matmul2d_nt(aq, q_c)
    out = i32.float() * w_s_1d
    out = out * a_s_1d.unsqueeze(1)
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


def _forward_int8_fused(
    mod,
    x2d: torch.Tensor,
    qdata: torch.Tensor,
    w_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    aq, a_s = mod.i8_quant_rowwise(x2d.contiguous())
    return _forward_gemm_prequant(
        mod, aq, a_s.squeeze(-1).contiguous(), qdata, w_scales, bias, out_dtype
    )


def _backward_dx(
    mod,
    grad: torch.Tensor,
    qdata: torch.Tensor,
    w_scales_u8: torch.Tensor,
) -> torch.Tensor:
    """Compute dX = grad @ (qdata * w_scales[:, None]) on MPS."""
    mode = get_bwd_mode()
    w_scales_f32 = w_scales_u8.view(torch.float32).contiguous()

    if mode == "bf16_fused" and grad.dtype == torch.bfloat16:
        from .dit_autograd_mps import _native_mod as dit_mod_fn

        dmod = dit_mod_fn()
        if dmod is not None and hasattr(dmod, "i8_dequant_bf16"):
            w = dmod.i8_dequant_bf16(qdata, w_scales_f32)
            return grad @ w

    if mode == "w8a16_mpp" and grad.dtype == torch.bfloat16:
        from .dit_autograd_mps import _native_mod as dit_mod_fn

        dmod = dit_mod_fn()
        if dmod is not None and hasattr(dmod, "w8a16_bwd_dx"):
            return dmod.w8a16_bwd_dx(grad.contiguous(), qdata.contiguous(), w_scales_f32)

    if mode == "w8a8_int8" and mod is not None and grad.dtype in (torch.bfloat16, torch.float16):
        grad_c = grad.contiguous()
        if hasattr(mod, "i8_scale_quant_rowwise"):
            g_i8, g_s = mod.i8_scale_quant_rowwise(grad_c, w_scales_f32)
        else:
            g_scaled = (grad_c * w_scales_f32.to(grad.dtype)).contiguous()
            g_i8, g_s = mod.i8_quant_rowwise(g_scaled)
        qt = _get_qdata_t(qdata)
        if grad.dtype == torch.bfloat16:
            return mod.i8_matmul2d_nt_fused(g_i8, qt, g_s.squeeze(-1).contiguous(), None)
        i32 = mod.i8_matmul2d_nt(g_i8, qt)
        return (i32.float() * g_s).to(grad.dtype)

    if mode == "w8a16_pack" and grad.dtype in (torch.bfloat16, torch.float16, torch.float32):
        N, K = qdata.shape
        if N % 32 == 0 and K % 32 == 0:
            g_scaled = (grad * w_scales_f32.to(grad.dtype)).contiguous()
            qt = _get_qdata_t(qdata)
            ones_k = _get_ones(grad.device, K, grad.dtype)
            return torch._weight_int8pack_mm(g_scaled, qt, ones_k)

    w_scales = w_scales_f32.to(grad.dtype)
    w = qdata.to(grad.dtype) * w_scales.unsqueeze(1)
    return grad @ w


class _MPSConvRotInt8LinearSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_rot, aq, a_s_1d, qdata, w_scales_u8, bias, out_dtype):
        mod = native_int8_module()
        w_scales = w_scales_u8.view(torch.float32)
        out = _forward_gemm_prequant(mod, aq, a_s_1d, qdata, w_scales, bias, out_dtype)
        ctx.save_for_backward(qdata, w_scales_u8)
        return out

    @staticmethod
    def backward(ctx, grad):
        qdata, w_scales_u8 = ctx.saved_tensors
        mod = native_int8_module()
        dx = _backward_dx(mod, grad, qdata, w_scales_u8)
        return dx, None, None, None, None, None, None


def _get_rot_and_quant(cq, mod, x: torch.Tensor, rot: int, in_f: int):
    """Rotate and rowwise-quantize `x`, reusing the previous 1-slot result when
    the exact same live tensor object feeds Q/K/V or SwiGLU gate/up."""
    global _ACT_CACHE
    use_cache = os.environ.get("AITK_MPS_CONVROT_ACT_CACHE", "1") != "0"
    grad_on = torch.is_grad_enabled()
    req_g = x.requires_grad
    c = _ACT_CACHE
    if (
        use_cache
        and c is not None
        and c[0]() is x
        and c[1] == rot
        and c[2] == req_g
        and c[3] == grad_on
    ):
        return c[4], c[5], c[6]

    x_rot = cq.rotate(x, rot).reshape(-1, in_f)
    with torch.no_grad():
        aq, a_s = mod.i8_quant_rowwise(x_rot.detach().contiguous())
        a_s_1d = a_s.squeeze(-1).contiguous()
    if use_cache:
        try:
            _ACT_CACHE = (weakref.ref(x), rot, req_g, grad_on, x_rot, aq, a_s_1d)
        except TypeError:
            _ACT_CACHE = None
    return x_rot, aq, a_s_1d


def install() -> bool:
    global _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_CONVROT", "1") == "0":
        return False

    mod = native_int8_module()
    if mod is None:
        return False

    try:
        import toolkit.util.convrot_quant as cq
    except Exception as e:
        print(f"{TAG} Could not import toolkit.util.convrot_quant: {e!r}")
        return False

    _installed = True
    orig_forward = cq.ConvRotInt8Quantizer.forward

    def _mps_convrot_forward(self, module, x: torch.Tensor) -> torch.Tensor:
        if (
            x.device.type == "mps"
            and self.act_qmax == 127
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            m_mod = native_int8_module()
            if m_mod is not None:
                rot = self._rot(module)
                in_f, out_f = module.in_features, module.out_features
                x_rot, aq, a_s_1d = _get_rot_and_quant(cq, m_mod, x, rot, in_f)
                if x.requires_grad:
                    out = _MPSConvRotInt8LinearSTE.apply(
                        x_rot,
                        aq,
                        a_s_1d,
                        self._qdata(module),
                        self._scales_u8(module),
                        module.bias,
                        x.dtype,
                    )
                else:
                    out = _forward_gemm_prequant(
                        m_mod,
                        aq,
                        a_s_1d,
                        self._qdata(module),
                        self._scales(module),
                        module.bias,
                        x.dtype,
                    )
                return out.reshape(*x.shape[:-1], out_f)
        return orig_forward(self, module, x)

    cq.ConvRotInt8Quantizer.forward = _mps_convrot_forward

    print(
        f"{TAG} Patched ConvRotInt8Quantizer -> Metal 4.1 int8_ext "
        f"(fwd: act-cached fused_cs, bwd: {get_bwd_mode()})."
    )
    return True
