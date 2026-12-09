"""BF16 LoRA compute patch for MPS (keeps master weights & optimizer in FP32).

Upstream `toolkit/network_mixins.py:310` casts every LoRA input tensor `x`
(bf16, e.g. [4160, 3840]) to `float32`, runs `lora_down` and `lora_up` in
FP32 (missing M5 BF16 matrix acceleration and saving 276 full FP32 activation
copies = ~18 GB RAM), and casts the output back to `bf16`.

On CUDA, `accelerate`'s bf16 autocast overrides `nn.Linear` to run in bf16;
on MPS, `Accelerator()` runs without autocast so every LoRA layer pays full
FP32 matmul cost (~460 ms/step on Z-Image vs ~123 ms/step in bf16 — 3.7x).

This patch runs `lora_down` and `lora_up` matmuls in `x.dtype` (bf16/fp16)
by casting the tiny rank-r weight tensors (`weight.to(x.dtype)`), keeping
master parameters, gradients, and AdamW states in exact FP32!

Kill switch: `AITK_MPS_LORA_BF16=0`.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._hardware import is_mps_available

TAG = "[aitk-mps/lora_bf16]"
_installed = False


def install() -> bool:
    global _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_LORA_BF16", "1") == "0":
        return False

    try:
        import toolkit.network_mixins as nm
        from optimum.quanto import QTensor
    except Exception as e:
        print(f"{TAG} Could not import toolkit.network_mixins: {e!r}")
        return False

    orig_forward = nm.ToolkitModuleMixin.forward
    broadcast_and_multiply = nm.broadcast_and_multiply

    def _mps_lora_forward(self, x, *args, **kwargs):
        network = self.network_ref()
        if (
            network.is_lorm
            or not network.is_active
            or network.is_merged_in
            or network._multiplier == 0
        ):
            return orig_forward(self, x, *args, **kwargs)

        cls_name = self.__class__.__name__
        if (
            cls_name in ("LokrModule", "DoRAModule", "FullModule")
            or not isinstance(getattr(self, "lora_down", None), nn.Linear)
            or not isinstance(getattr(self, "lora_up", None), nn.Linear)
            or getattr(self, "lora_mid", None) is not None
            or not x.is_mps
            or x.dtype not in (torch.bfloat16, torch.float16)
            or isinstance(x, QTensor)
        ):
            return orig_forward(self, x, *args, **kwargs)

        org_forwarded = self.org_forward(x, *args, **kwargs)

        # Module dropout
        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                return org_forwarded

        dt = x.dtype
        lx = F.linear(
            x,
            self.lora_down.weight.to(dt),
            self.lora_down.bias.to(dt) if self.lora_down.bias is not None else None,
        )

        if isinstance(self.dropout, (nn.Dropout, nn.Identity)):
            lx = self.dropout(lx)
        elif self.dropout is not None and self.training:
            lx = F.dropout(lx, p=self.dropout)

        if self.rank_dropout is not None and self.rank_dropout > 0 and self.training:
            mask = torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout
            if lx.ndim == 3:
                mask = mask.unsqueeze(1)
            elif lx.ndim == 4:
                mask = mask.unsqueeze(-1).unsqueeze(-1)
            lx = lx * mask
            scale = self._runtime_scale * (1.0 / (1.0 - self.rank_dropout))
        else:
            scale = self._runtime_scale

        lx = F.linear(
            lx,
            self.lora_up.weight.to(dt),
            self.lora_up.bias.to(dt) if self.lora_up.bias is not None else None,
        )

        if hasattr(self, "scalar"):
            scale = scale * self.scalar

        lora_output = lx * scale.to(dt)
        multiplier = network.torch_multiplier

        lora_output_batch_size = lora_output.size(0)
        multiplier_batch_size = multiplier.size(0)
        if lora_output_batch_size != multiplier_batch_size:
            num_interleaves = lora_output_batch_size // multiplier_batch_size
            multiplier = multiplier.repeat_interleave(num_interleaves)

        scaled_lora_output = broadcast_and_multiply(lora_output, multiplier.to(dt))
        if scaled_lora_output.dtype != org_forwarded.dtype:
            scaled_lora_output = scaled_lora_output.to(org_forwarded.dtype)
        return org_forwarded + scaled_lora_output

    nm.ToolkitModuleMixin.forward = _mps_lora_forward
    _installed = True
    print(f"{TAG} Patched ToolkitModuleMixin.forward -> BF16 LoRA compute (FP32 master weights).")
    return True
