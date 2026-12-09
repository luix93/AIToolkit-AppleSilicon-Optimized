"""Surgical stage & op profiler for one Z-Image ConvRot8 LoRA training step on M5 Ultra."""

import os
import sys
import time
from collections import defaultdict

AITK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "_ai_toolkit"))
if AITK_ROOT not in sys.path:
    sys.path.insert(0, AITK_ROOT)

import torch
import torch.nn.functional as F

from toolkit.extension import get_all_extensions
from toolkit.models.v2.diffusion_models.z_image import ZImageTransformer2DModel
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.config_modules import NetworkConfig


def sync():
    torch.mps.synchronize()


def main():
    get_all_extensions()
    device = torch.device("mps")
    dtype = torch.bfloat16

    models_dir = os.environ.get("MODELS_PATH", "./models")
    ckpt = os.environ.get(
        "ZIMAGE_CKPT",
        os.path.join(models_dir, "diffusion_models/Z-Image-Turbo/z_image_turbo_int8_convrot.safetensors"),
    )
    print("Loading Z-Image ConvRot8 transformer...")
    t0 = time.perf_counter()
    transformer = ZImageTransformer2DModel.load_model(
        ckpt,
        dtype=dtype,
        config_path="Tongyi-MAI/Z-Image-Turbo",
        qtype="convrot8",
        quantize_on_load=False,
    )
    transformer.to(device)
    transformer.requires_grad_(False)
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    nc = NetworkConfig(type="lora", linear=16, linear_alpha=16, transformer_only=True)
    net = LoRASpecialNetwork(
        text_encoder=None,
        unet=transformer,
        lora_dim=16,
        alpha=16,
        train_unet=True,
        train_text_encoder=False,
        network_config=nc,
        network_type="lora",
        transformer_only=True,
        is_transformer=True,
        target_lin_modules=["ZImageTransformer2DModel"],
    )
    net.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    net.force_to(device, dtype=torch.float32)
    net._update_torch_multiplier()
    net.train()
    opt = torch.optim.AdamW(
        net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=1e-4, default_lr=1e-4)[0]["params"],
        lr=1e-4,
    )

    # Synthetic Z-Image 1024x1024 inputs (B=1, C=16, T=1, H=128, W=128) + caption (L=64, D=2560)
    lat = [torch.randn(16, 1, 128, 128, device=device, dtype=dtype)]
    cap = [torch.randn(64, 2560, device=device, dtype=dtype)]
    ts = torch.tensor([0.5], device=device, dtype=dtype)

    with net:
        # 1. Measure coarse Forward / Backward / Optim split (5 warm + 5 timed)
        print("\n--- Coarse step breakdown (1024x1024, B=1, grad_ckpt=False) ---")
        for i in range(6):
            opt.zero_grad(set_to_none=True)
            sync()
            t_f0 = time.perf_counter()
            out = transformer(lat, ts, cap)[0][0]
            sync()
            t_f1 = time.perf_counter()
            loss = (out.float() ** 2).mean()
            loss.backward()
            sync()
            t_b1 = time.perf_counter()
            opt.step()
            sync()
            t_o1 = time.perf_counter()
            if i >= 2:
                print(
                    f"  iter {i}: fwd={(t_f1-t_f0)*1000:7.1f}ms | "
                    f"bwd={(t_b1-t_f1)*1000:7.1f}ms | "
                    f"opt={(t_o1-t_b1)*1000:6.1f}ms | "
                    f"total={(t_o1-t_f0)*1000:7.1f}ms"
                )

    # 2. Instrument ConvRot8 forward/backward, SDPA, LoRA, and rotate separately!
    import toolkit.util.convrot_quant as cq
    import extensions.applesilicon_optimized._patches.convrot_mps as cmps

    timers = defaultdict(float)
    counts = defaultdict(int)

    orig_sdpa = F.scaled_dot_product_attention
    orig_rot = cq.rotate
    orig_bwd_dx = cmps._backward_dx
    orig_fwd_fused = cmps._forward_int8_fused

    def timed_sdpa(*args, **kwargs):
        sync()
        t0 = time.perf_counter()
        res = orig_sdpa(*args, **kwargs)
        sync()
        timers["sdpa_fwd"] += time.perf_counter() - t0
        counts["sdpa_fwd"] += 1
        return res

    def timed_rot(*args, **kwargs):
        sync()
        t0 = time.perf_counter()
        res = orig_rot(*args, **kwargs)
        sync()
        timers["rotate_fwd"] += time.perf_counter() - t0
        counts["rotate_fwd"] += 1
        return res

    def timed_fwd_fused(*args, **kwargs):
        sync()
        t0 = time.perf_counter()
        res = orig_fwd_fused(*args, **kwargs)
        sync()
        timers["int8_gemm_fwd"] += time.perf_counter() - t0
        counts["int8_gemm_fwd"] += 1
        return res

    def timed_bwd_dx(*args, **kwargs):
        sync()
        t0 = time.perf_counter()
        res = orig_bwd_dx(*args, **kwargs)
        sync()
        timers["int8_gemm_bwd"] += time.perf_counter() - t0
        counts["int8_gemm_bwd"] += 1
        return res

    F.scaled_dot_product_attention = timed_sdpa
    cq.rotate = timed_rot
    cmps._forward_int8_fused = timed_fwd_fused
    cmps._backward_dx = timed_bwd_dx

    with net:
        opt.zero_grad(set_to_none=True)
        sync()
        t_all0 = time.perf_counter()
        out = transformer(lat, ts, cap)[0][0]
        sync()
        t_fwd = time.perf_counter() - t_all0
        loss = (out.float() ** 2).mean()
        t_b0 = time.perf_counter()
        loss.backward()
        sync()
        t_bwd = time.perf_counter() - t_b0
        t_o0 = time.perf_counter()
        opt.step()
        sync()
        t_opt = time.perf_counter() - t_o0

    print("\n--- Instrumented 1-step op breakdown (note: syncs add slight overhead) ---")
    print(f"  TOTAL fwd: {t_fwd*1000:7.1f} ms")
    print(f"  TOTAL bwd: {t_bwd*1000:7.1f} ms")
    print(f"  TOTAL opt: {t_opt*1000:7.1f} ms")
    for k in sorted(timers.keys()):
        print(f"    {k:18s}: {timers[k]*1000:7.1f} ms ({counts[k]} calls)")

    # Restore & run PyTorch profiler for top MPS/CPU ops!
    F.scaled_dot_product_attention = orig_sdpa
    cq.rotate = orig_rot
    cmps._forward_int8_fused = orig_fwd_fused
    cmps._backward_dx = orig_bwd_dx

    print("\n--- PyTorch Profiler Top 25 Ops (CPU + MPS) ---")
    opt.zero_grad(set_to_none=True)
    with net, torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
    ) as prof:
        out = transformer(lat, ts, cap)[0][0]
        loss = (out.float() ** 2).mean()
        loss.backward()
        opt.step()
        sync()
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))

    print(
        f"\nPeak MPS memory: allocated={torch.mps.current_allocated_memory()/1e9:.2f} GB, "
        f"driver={torch.mps.driver_allocated_memory()/1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
