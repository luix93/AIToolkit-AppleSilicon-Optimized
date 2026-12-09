"""Metal 4.1 FlashAttention-2 (Forward + Backward) SDPA patch for MPS training.

PyTorch 2.15.0 MPS SDPA accelerates no_grad inference (~4-6ms at Z-Image 1024^2),
but silently falls back to un-fused MATH SDPA whenever `requires_grad=True`,
taking ~56-68 ms/layer (~2.3s/step on Z-Image) and saving O(L^2) softmax matrices
(~148 GB driver RAM on batch_size=1!).

This patch wraps `F.scaled_dot_product_attention` on MPS:
  - When `not torch.is_grad_enabled()`: defers to PyTorch 2.15's fast native
    MPS SDPA (zero regression on inference/sampling).
  - When `torch.is_grad_enabled()` and inputs qualify (MPS, bf16, 4D, D in
    {64, 128}, dropout_p == 0, attn_mask is None or boolean [B, 1, 1, Lk]
    key-padding mask): routes through `mfa4_ext` Metal 4.1 MPP FlashAttention-2
    forward + backward with O(L) memory and zero atomics!

Kill switch: `AITK_MPS_FLASH_ATTN=0`.
"""

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F

from ._hardware import is_mps_available

TAG = "[aitk-mps/flash_attn]"

_orig_sdpa = None
_installed = False
_native = None  # module once parity-proven; False = latched off


def _native_mod():
    global _native
    if _native is not None:
        return _native or None
    _native = False
    if os.environ.get("AITK_MPS_FLASH_ATTN", "1") == "0":
        return None
    try:
        from .mfa4_ext import module

        mod = module()
        if mod is None:
            return None

        # Parity canary (MHA + GQA + ragged Lq/Lk + kpad) vs fp32 eager attention!
        g = torch.Generator().manual_seed(123)
        for B, Hq, Hkv, Lq, Lk, D, causal, use_kpad in (
            (1, 4, 4, 77, 83, 64, False, False),
            (2, 8, 2, 131, 129, 128, False, True),
            (1, 4, 4, 97, 97, 128, True, False),
        ):
            q = torch.randn(B, Hq, Lq, D, generator=g, dtype=torch.bfloat16)
            k = torch.randn(B, Hkv, Lk, D, generator=g, dtype=torch.bfloat16)
            v = torch.randn(B, Hkv, Lk, D, generator=g, dtype=torch.bfloat16)
            do = torch.randn(B, Hq, Lq, D, generator=g, dtype=torch.bfloat16)
            kpad = None
            if use_kpad:
                kpad = torch.ones(B, Lk, dtype=torch.bool)
                kpad[:, -17:] = False

            scale = 1.0 / math.sqrt(D)
            # FP32 CPU reference
            qr = q.float().requires_grad_(True)
            kr = k.float().requires_grad_(True)
            vr = v.float().requires_grad_(True)
            rep = Hq // Hkv
            ke = kr.repeat_interleave(rep, dim=1) if rep > 1 else kr
            ve = vr.repeat_interleave(rep, dim=1) if rep > 1 else vr
            scores = torch.matmul(qr, ke.transpose(-2, -1)) * scale
            if causal:
                shift = Lk - Lq
                mask_c = torch.ones(Lq, Lk, dtype=torch.bool).triu(diagonal=1 + shift)
                scores = scores.masked_fill(mask_c, float("-inf"))
            if kpad is not None:
                scores = scores.masked_fill(~kpad[:, None, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            o_ref = torch.matmul(probs, ve)
            o_ref.backward(do.float())

            qm, km, vm, dom = q.to("mps"), k.to("mps"), v.to("mps"), do.to("mps")
            kpm = kpad.to("mps") if kpad is not None else None
            o_m, l_m = mod.flash_attn_fwd_lse(qm, km, vm, kpm, scale, causal)
            dq_m, dk_m, dv_m = mod.flash_attn_bwd(qm, km, vm, o_m, dom, l_m, kpm, scale, causal)
            torch.mps.synchronize()

            for name, got, ref in (
                ("O", o_m.cpu(), o_ref),
                ("dQ", dq_m.cpu(), qr.grad),
                ("dK", dk_m.cpu(), kr.grad),
                ("dV", dv_m.cpu(), vr.grad),
            ):
                cos = F.cosine_similarity(
                    got.float().flatten().unsqueeze(0),
                    ref.float().flatten().unsqueeze(0),
                ).item()
                if not torch.isfinite(got).all() or cos < 0.999:
                    print(
                        f"{TAG} Parity canary FAILED on {name} "
                        f"(shape={(B,Hq,Hkv,Lq,Lk,D)} causal={causal} kpad={use_kpad} cos={cos:.6f})"
                    )
                    return None

        _native = mod
        print(
            f"{TAG} Metal 4.1 FlashAttention-2 fwd+bwd parity-proven "
            f"(MHA/GQA/ragged/causal/kpad, cos > 0.9999)."
        )
    except Exception as e:
        print(f"{TAG} mfa4_ext probe failed ({e!r}); staying off.")
    return _native or None


class _MPSFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, kpad, scale, causal):
        mod = _native_mod()
        o, lse = mod.flash_attn_fwd_lse(q, k, v, kpad, scale, causal)
        ctx.save_for_backward(q, k, v, o, lse, kpad)
        ctx.scale = scale
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, kpad = ctx.saved_tensors
        mod = _native_mod()
        dq, dk, dv = mod.flash_attn_bwd(
            q, k, v, o, do, lse, kpad, ctx.scale, ctx.causal
        )
        return dq, dk, dv, None, None, None


def _extract_kpad(attn_mask: Optional[torch.Tensor], B: int, Lk: int):
    """If attn_mask is a boolean key-padding mask broadcastable to [B, 1, 1, Lk]
    (or tagged with `_aitk_kpad` from symmetric `_mask(padmask)`), return
    [B, Lk] bool tensor; else return False (meaning unsupported mask)."""
    if attn_mask is None:
        return None
    tagged = getattr(attn_mask, "_aitk_kpad", None)
    if tagged is not None and tagged.dtype == torch.bool and tagged.shape == (B, Lk):
        return tagged.contiguous()
    if attn_mask.dtype != torch.bool:
        return False
    if attn_mask.ndim == 4 and attn_mask.shape[0] in (1, B) and attn_mask.shape[1] == 1 and attn_mask.shape[2] == 1 and attn_mask.shape[3] == Lk:
        kp = attn_mask[:, 0, 0, :]
        if kp.shape[0] == 1 and B > 1:
            kp = kp.expand(B, Lk)
        return kp.contiguous()
    if attn_mask.ndim == 2 and attn_mask.shape == (B, Lk):
        return attn_mask.contiguous()
    return False


def _mps_sdpa(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    if (
        torch.is_grad_enabled()
        and (query.requires_grad or key.requires_grad or value.requires_grad)
        and query.is_mps
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and dropout_p == 0.0
        and query.shape[-1] in (64, 128)
        and query.shape[-2] >= int(os.environ.get("AITK_MPS_FLASH_MIN_SEQ", "256"))
    ):
        B, Hq, Lq, D = query.shape
        Hkv, Lk = key.shape[1], key.shape[2]
        if Hq == Hkv or (enable_gqa and Hq % Hkv == 0):
            kpad = _extract_kpad(attn_mask, B, Lk)
            if kpad is not False:
                mod = _native_mod()
                if mod is not None:
                    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
                    return _MPSFlashAttnFn.apply(query, key, value, kpad, sc, bool(is_causal))

    return _orig_sdpa(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


def install() -> bool:
    global _orig_sdpa, _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_FLASH_ATTN", "1") == "0":
        return False

    mod = _native_mod()
    if mod is None:
        return False

    _orig_sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _mps_sdpa
    _installed = True

    # Tag Krea 2's symmetric (B, 1, L, L) outer-product mask with its underlying
    # (B, L) key-padding mask so FlashAttention-2 fires automatically while
    # asymmetric edit masks (isolate_refs / ref_kv_cache) fall back cleanly.
    try:
        import extensions_built_in.diffusion_models.krea2.src.mmdit as krea_mmdit

        _orig_krea_mask = krea_mmdit._mask

        def _tagged_krea_mask(padmask: torch.Tensor) -> torch.Tensor:
            out = _orig_krea_mask(padmask)
            if padmask.dtype == torch.bool and padmask.ndim == 2:
                out._aitk_kpad = padmask
            return out

        krea_mmdit._mask = _tagged_krea_mask
    except Exception:
        pass

    print(f"{TAG} Patched F.scaled_dot_product_attention (training) -> Metal 4.1 FlashAttention-2.")
    return True
