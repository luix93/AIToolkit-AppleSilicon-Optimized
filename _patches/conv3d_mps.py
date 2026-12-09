"""Conv3d -> sliced Conv2d decomposition on MPS for video VAEs (inference/no_grad).

Ported from `ComfyUI-AppleSilicon-Optimized/_patches/conv3d_mps.py` and adapted
for `ostris/ai-toolkit` (`F.conv3d`, which covers both `nn.Conv3d` in Diffusers
LTX-2.5 / Wan / Qwen-Image VAEs and `CausalConv3d` in MiniMax-H3 VAE).

MPS has no tuned 3D convolution kernel: PyTorch's `F.conv3d` lowers to an
MPSGraph path that runs ~9-14x slower than the mathematically identical
temporal-tap-folded `F.conv2d`:

    out[:, :, t] = conv2d(cat_kt(x[:, :, t*sT + kt*dT - pT]), W_folded)

Because all temporal taps are folded into the conv2d input-channel dimension
when `groups == 1 or kT == 1`, MPS conv2d accumulates all taps in FP32 and
rounds once — exact Conv3d numerics without per-tap rounding drift in recursive
causal video VAEs.

Only active when `not torch.is_grad_enabled()` (latent caching & sample decode)
so any hypothetical trainable 3D conv retains native autograd.
Kill switch: `AITK_MPS_CONV3D=0`.
"""

import os
import sys
import weakref

import torch
import torch.nn.functional as F

from ._hardware import is_mps_available

TAG = "[aitk-mps/conv3d]"

_installed = False
_orig_conv3d = None

# MPSGraph rejects tensors over INT_MAX elements; keep folded conv2d batches safe.
_MAX_ELEMS = 1 << 30
_WEIGHT_CACHE: dict[int, tuple[weakref.ref, tuple, torch.Tensor]] = {}


def _triple(v):
    if isinstance(v, int):
        return (v, v, v)
    return tuple(v)


def _pack_weight(weight, co, kt, ci, groups, kh, kw):
    try:
        ver = weight._version
    except RuntimeError:
        ver = None
    sig = (
        ver,
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.storage_offset(),
        weight.dtype,
        weight.device,
        co,
        kt,
        ci,
        groups,
        kh,
        kw,
    )
    key = id(weight)
    old = _WEIGHT_CACHE.get(key)
    if old is not None and old[0]() is weight and old[1] == sig:
        return old[2]
    packed = weight.transpose(1, 2).reshape(co, kt * (ci // groups), kh, kw).contiguous()
    if len(_WEIGHT_CACHE) > 256:
        _WEIGHT_CACHE.clear()
    try:
        _WEIGHT_CACHE[key] = (weakref.ref(weight), sig, packed)
    except TypeError:
        pass
    return packed


def _conv3d_decomposed(input, weight, bias, stride, padding, dilation, groups):
    B, Ci, T, H, W = input.shape
    Co, _, kT, kH, kW = weight.shape
    sT, sH, sW = stride
    pT, pH, pW = padding
    dT, dH, dW = dilation

    if pT:
        input = F.pad(input, (0, 0, 0, 0, pT, pT))
    T_in = input.shape[2]
    T_out = (T_in - (kT - 1) * dT - 1) // sT + 1
    if T_out <= 0:
        return None

    Ho = (H + 2 * pH - (kH - 1) * dH - 1) // sH + 1
    Wo = (W + 2 * pW - (kW - 1) * dW - 1) // sW + 1
    if Ho <= 0 or Wo <= 0:
        return None

    per_frame = B * max(kT * Ci * H * W, Co * Ho * Wo)
    chunk = max(1, min(T_out, _MAX_ELEMS // max(per_frame, 1)))

    fold = groups == 1 or kT == 1
    if fold:
        wf = _pack_weight(weight, Co, kT, Ci, groups, kH, kW)
    else:
        w2 = [weight[:, :, kt].float().contiguous() for kt in range(kT)]

    outs = []
    for f0 in range(0, T_out, chunk):
        f1 = min(f0 + chunk, T_out)
        n = f1 - f0
        if fold:
            taps = []
            for kt in range(kT):
                t0 = f0 * sT + kt * dT
                xt = input[:, :, t0 : t0 + (n - 1) * sT + 1 : sT]
                taps.append(xt.transpose(1, 2).reshape(B * n, Ci, H, W))
            x2 = taps[0] if kT == 1 else torch.cat(taps, 1)
            acc = F.conv2d(x2, wf, bias, (sH, sW), (pH, pW), (dH, dW), groups)
        else:
            acc = None
            for kt in range(kT):
                t0 = f0 * sT + kt * dT
                xt = input[:, :, t0 : t0 + (n - 1) * sT + 1 : sT]
                x2 = xt.transpose(1, 2).reshape(B * n, Ci, H, W).float()
                y = F.conv2d(x2, w2[kt], None, (sH, sW), (pH, pW), (dH, dW), groups)
                acc = y if acc is None else acc.add_(y)
            if bias is not None:
                acc = acc.add_(bias.float().view(1, -1, 1, 1))
            acc = acc.to(input.dtype)
        outs.append(acc.reshape(B, n, Co, Ho, Wo))

    if len(outs) == 1:
        return outs[0].transpose(1, 2)
    return torch.cat(outs, 1).transpose(1, 2)


def _mps_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if (
        not torch.is_grad_enabled()
        and input.device.type == "mps"
        and input.dim() == 5
        and not isinstance(padding, str)
    ):
        try:
            st = _triple(stride)
            pd = _triple(padding)
            dl = _triple(dilation)
            if len(st) == 3 and len(pd) == 3 and len(dl) == 3:
                out = _conv3d_decomposed(input, weight, bias, st, pd, dl, groups)
                if out is not None:
                    return out
        except Exception as e:
            sys.stderr.write(f"{TAG} decomposition fell back ({e!r})\n")
    return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)


def install() -> bool:
    global _installed, _orig_conv3d
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_CONV3D", "1") == "0":
        return False

    _orig_conv3d = F.conv3d
    F.conv3d = _mps_conv3d
    _installed = True
    print(f"{TAG} Patched F.conv3d (no_grad) -> temporal-folded conv2d on MPS (~10x video VAE speedup).")
    return True
