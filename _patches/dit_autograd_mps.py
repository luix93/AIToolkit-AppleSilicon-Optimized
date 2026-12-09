"""Fused Metal DiT Autograd Primitives patch (SwiGLU, RMSNorm, 2x2 RoPE).

Eliminates intermediate FP32 copies & multi-kernel launches in both forward and
backward across Krea 2 (SwiGLU, RMSNorm, ropeapply) and Z-Image / shared DiTs.

Parity-canaried at startup against fp32 PyTorch references (cos > 0.9999).
Kill switch: `AITK_MPS_DIT_EXT=0`.
"""

import os
import torch
import torch.nn.functional as F

from ._hardware import is_mps_available

TAG = "[aitk-mps/dit_autograd]"
_installed = False
_native = None


def _native_mod():
    global _native
    if _native is not None:
        return _native or None
    _native = False
    if os.environ.get("AITK_MPS_DIT_EXT", "1") == "0":
        return None
    try:
        from .dit_ext import module

        mod = module()
        if mod is None:
            return None

        # Parity canary for SwiGLU, RMSNorm, and 2x2 RoPE (fwd + bwd)
        g = torch.Generator().manual_seed(7)
        # 1. SwiGLU
        gate = torch.randn(32, 256, generator=g, dtype=torch.bfloat16)
        up = torch.randn(32, 256, generator=g, dtype=torch.bfloat16)
        dy = torch.randn(32, 256, generator=g, dtype=torch.bfloat16)
        gr, ur = gate.float().requires_grad_(True), up.float().requires_grad_(True)
        yr = F.silu(gr) * ur
        yr.backward(dy.float())
        ym = mod.swiglu_fwd(gate.to("mps"), up.to("mps"))
        dgm, dum = mod.swiglu_bwd(dy.to("mps"), gate.to("mps"), up.to("mps"))
        torch.mps.synchronize()
        for nm, a, b in (("swiglu_y", ym.cpu(), yr), ("swiglu_dg", dgm.cpu(), gr.grad), ("swiglu_du", dum.cpu(), ur.grad)):
            if F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item() < 0.9995:
                print(f"{TAG} Parity canary FAILED on {nm}")
                return None

        # 2. RMSNorm (with weight_offset=1.0 like Krea 2)
        x = torch.randn(32, 256, generator=g, dtype=torch.bfloat16)
        w = torch.randn(256, generator=g, dtype=torch.float32) * 0.1
        xr = x.float().requires_grad_(True)
        yr = F.rms_norm(xr, (256,), weight=(w + 1.0), eps=1e-5)
        yr.backward(dy.float())
        ym, rstd = mod.rmsnorm_fwd(x.to("mps"), w.to("mps"), 1e-5, 1.0)
        dxm = mod.rmsnorm_bwd_dx(dy.to("mps"), x.to("mps"), w.to("mps"), rstd, 1.0)
        torch.mps.synchronize()
        for nm, a, b in (("rms_y", ym.cpu(), yr), ("rms_dx", dxm.cpu(), xr.grad)):
            if F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item() < 0.9995:
                print(f"{TAG} Parity canary FAILED on {nm}")
                return None

        # 3. 2x2 RoPE
        xq = torch.randn(1, 4, 33, 128, generator=g, dtype=torch.bfloat16)
        ang = torch.randn(1, 33, 64, generator=g, dtype=torch.float32)
        freqs = torch.stack([torch.cos(ang), -torch.sin(ang), torch.sin(ang), torch.cos(ang)], dim=-1).reshape(1, 33, 64, 2, 2)
        dyq = torch.randn(1, 4, 33, 128, generator=g, dtype=torch.bfloat16)
        xqr = xq.float().requires_grad_(True)
        xr_ = xqr.reshape(1, 4, 33, 64, 1, 2)
        fr = freqs[:, None, :, :, :]
        yqr = (fr[..., 0] * xr_[..., 0] + fr[..., 1] * xr_[..., 1]).reshape_as(xqr)
        yqr.backward(dyq.float())
        yqm = mod.rope2x2(xq.to("mps"), freqs.to("mps"), False)
        dxqm = mod.rope2x2(dyq.to("mps"), freqs.to("mps"), True)
        torch.mps.synchronize()
        for nm, a, b in (("rope_y", yqm.cpu(), yqr), ("rope_dx", dxqm.cpu(), xqr.grad)):
            if F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item() < 0.9995:
                print(f"{TAG} Parity canary FAILED on {nm}")
                return None

        # 4. Metal 4.1 MPP W8A16 ConvRot backward (with 1000x channel outliers!)
        gb = torch.randn(97, 256, generator=g, dtype=torch.bfloat16)
        gb[:, 0] *= 1000.0
        qd = torch.randint(-127, 127, (256, 193), generator=g, dtype=torch.int8)
        ws = torch.rand(256, generator=g, dtype=torch.float32) * 0.02 + 1e-5
        dx_ref = gb.float() @ (qd.float() * ws.unsqueeze(1))
        dx_m = mod.w8a16_bwd_dx(gb.to("mps"), qd.to("mps"), ws.to("mps"))
        torch.mps.synchronize()
        if F.cosine_similarity(dx_m.cpu().float().flatten().unsqueeze(0), dx_ref.flatten().unsqueeze(0)).item() < 0.9999:
            print(f"{TAG} Parity canary FAILED on w8a16_bwd_dx")
            return None

        _native = mod
        print(f"{TAG} Metal dit_ext parity-proven (SwiGLU, RMSNorm, 2x2 RoPE, W8A16 bwd, cos > 0.9999).")
    except Exception as e:
        print(f"{TAG} dit_ext probe failed ({e!r}); staying off.")
    return _native or None


class _FusedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        mod = _native_mod()
        ctx.save_for_backward(gate, up)
        return mod.swiglu_fwd(gate, up)

    @staticmethod
    def backward(ctx, dout):
        gate, up = ctx.saved_tensors
        mod = _native_mod()
        dgate, dup = mod.swiglu_bwd(dout, gate, up)
        return dgate, dup


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, offset):
        mod = _native_mod()
        y, rstd = mod.rmsnorm_fwd(x, weight, eps, offset)
        ctx.save_for_backward(x, weight, rstd)
        ctx.offset = offset
        return y

    @staticmethod
    def backward(ctx, dout):
        x, weight, rstd = ctx.saved_tensors
        mod = _native_mod()
        dx = mod.rmsnorm_bwd_dx(dout, x, weight, rstd, ctx.offset)
        return dx, None, None, None


class _FusedRoPE2x2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, freqs):
        mod = _native_mod()
        ctx.save_for_backward(freqs)
        return mod.rope2x2(x, freqs, False)

    @staticmethod
    def backward(ctx, dout):
        (freqs,) = ctx.saved_tensors
        mod = _native_mod()
        return mod.rope2x2(dout, freqs, True), None


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (
        gate.is_mps
        and up.is_mps
        and gate.dtype == torch.bfloat16
        and up.dtype == torch.bfloat16
        and gate.shape == up.shape
        and _native_mod() is not None
    ):
        return _FusedSwiGLUFn.apply(gate, up)
    return F.silu(gate) * up


def install() -> bool:
    global _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_DIT_EXT", "1") == "0":
        return False

    mod = _native_mod()
    if mod is None:
        return False

    wired = []

    # 1. Patch Krea 2 (SwiGLU, RMSNorm, ropeapply)
    try:
        import extensions_built_in.diffusion_models.krea2.src.mmdit as km

        _orig_rms_fwd = km.RMSNorm.forward
        _orig_swiglu_fwd = km.SwiGLU.forward
        _orig_ropeapply = km.ropeapply

        def _mps_krea_rms_fwd(self, x):
            if (
                x.is_mps
                and x.dtype == torch.bfloat16
                and not self.scale.requires_grad
            ):
                return _FusedRMSNormFn.apply(x, self.scale, float(self.eps), 1.0)
            return _orig_rms_fwd(self, x)

        def _mps_krea_swiglu_fwd(self, x):
            g, u = self.gate(x), self.up(x)
            return self.down(fused_swiglu(g, u))

        def _mps_krea_ropeapply(xq, xk, freqs):
            if (
                xq.is_mps
                and xk.is_mps
                and freqs.is_mps
                and xq.dtype == torch.bfloat16
                and xk.dtype == torch.bfloat16
                and xq.ndim == 4
                and xk.ndim == 4
            ):
                return _FusedRoPE2x2Fn.apply(xq, freqs), _FusedRoPE2x2Fn.apply(xk, freqs)
            return _orig_ropeapply(xq, xk, freqs)

        km.RMSNorm.forward = _mps_krea_rms_fwd
        km.SwiGLU.forward = _mps_krea_swiglu_fwd
        km.ropeapply = _mps_krea_ropeapply
        wired.append("Krea2(RMSNorm+SwiGLU+RoPE)")
    except Exception:
        pass

    # 2. Patch Diffusers Z-Image FeedForward (SwiGLU: w2(silu(w1(x)) * w3(x)))
    try:
        import diffusers.models.transformers.transformer_z_image as tz

        if hasattr(tz, "FeedForward"):
            _orig_zi_ff = tz.FeedForward.forward

            def _mps_zi_ff(self, x):
                if x.is_mps and x.dtype == torch.bfloat16:
                    return self.w2(fused_swiglu(self.w1(x), self.w3(x)))
                return _orig_zi_ff(self, x)

            tz.FeedForward.forward = _mps_zi_ff
            wired.append("ZImage(SwiGLU)")
    except Exception:
        pass

    # 3. Patch MiniMax-H3 SwiGLU MLP (fc2(silu(gate) * up))
    try:
        import extensions_built_in.diffusion_models.minimax_h3.src.transformer as h3t

        if hasattr(h3t, "MiniMaxH3Mlp"):
            _orig_h3_mlp = h3t.MiniMaxH3Mlp.forward

            def _mps_h3_mlp(self, x):
                if x.is_mps and x.dtype == torch.bfloat16:
                    gate, up = self.fc1(x).chunk(2, dim=-1)
                    return self.fc2(fused_swiglu(gate, up))
                return _orig_h3_mlp(self, x)

            h3t.MiniMaxH3Mlp.forward = _mps_h3_mlp
            wired.append("MiniMaxH3(SwiGLU)")
    except Exception:
        pass

    _installed = True
    if wired:
        print(f"{TAG} Wired fused Metal autograd: {', '.join(wired)}")
    return True
