"""Surgical profiler + Issue #925 check for one Krea 2 (13.5B GQA, ConvRot8) step on M5 Ultra."""

import os
import sys
import time

AITK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "_ai_toolkit"))
if AITK_ROOT not in sys.path:
    sys.path.insert(0, AITK_ROOT)

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from toolkit.extension import get_all_extensions
from extensions_built_in.diffusion_models.krea2.krea2 import KREA2_MMDIT_CONFIG
from extensions_built_in.diffusion_models.krea2.src.mmdit import SingleMMDiTConfig, SingleStreamDiT
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.config_modules import NetworkConfig


def sync():
    torch.mps.synchronize()


def main():
    # Hard safety cap so PyTorch raises a clean OOM instead of starving macOS!
    mem_frac = float(os.environ.get("AITK_MPS_MEMORY_FRACTION", "0.65"))
    torch.mps.set_per_process_memory_fraction(mem_frac)
    opt_on = os.environ.get("AITK_MPS_OPT", "1") != "0"
    get_all_extensions()
    device = torch.device("mps")
    dtype = torch.bfloat16

    models_dir = os.environ.get("MODELS_PATH", "./models")
    ckpt = os.environ.get(
        "KREA2_CKPT",
        os.path.join(models_dir, "diffusion_models/Krea2/krea2_raw_int8_convrot.safetensors"),
    )
    grad_ckpt = os.environ.get("GRAD_CKPT", "1") == "1"
    print(f"Loading Krea 2 ConvRot8 (AITK_MPS_OPT={int(opt_on)}, grad_ckpt={grad_ckpt}, mem_cap={mem_frac:.2f})...")
    t0 = time.perf_counter()
    sd = load_file(ckpt)
    cfg = SingleMMDiTConfig(**KREA2_MMDIT_CONFIG)
    model = SingleStreamDiT.load_from_state_dict(sd, dtype, config=cfg)
    del sd
    model.to(device)
    model.requires_grad_(False)
    if grad_ckpt:
        model.enable_gradient_checkpointing()
    print(
        f"Loaded in {time.perf_counter() - t0:.2f}s | "
        f"alloc={torch.mps.current_allocated_memory()/1e9:.2f}GB "
        f"driver={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
    )

    nc = NetworkConfig(type="lora", linear=16, linear_alpha=16, transformer_only=True)
    net = LoRASpecialNetwork(
        text_encoder=None,
        unet=model,
        lora_dim=16,
        alpha=16,
        train_unet=True,
        train_text_encoder=False,
        network_config=nc,
        network_type="lora",
        transformer_only=True,
        is_transformer=True,
        target_lin_modules=["SingleStreamDiT"],
    )
    net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    net.force_to(device, dtype=torch.float32)
    net._update_torch_multiplier()
    net.train()
    params = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=1e-4, default_lr=1e-4)[0]["params"]
    opt = torch.optim.AdamW(params, lr=1e-4)

    # Krea 2 1024x1024 latent (B=1, L_img=4096, C*patch^2=64) + 12-layer Qwen3-VL text (L_txt=256, D=2560)
    B, L_img, L_txt = 1, 4096, 256
    img = torch.randn(B, L_img, 16 * 4, device=device, dtype=dtype)
    txt = torch.randn(B, L_txt, 12, 2560, device=device, dtype=dtype)
    pos = torch.zeros(B, L_txt + L_img, 3, device=device, dtype=torch.float32)
    mask = torch.ones(B, L_txt + L_img, device=device, dtype=torch.bool)
    ts = torch.tensor([0.5], device=device, dtype=dtype)

    with net:
        for i in range(5):
            opt.zero_grad(set_to_none=True)
            sync()
            t_f0 = time.perf_counter()
            out = model(img=img, context=txt, t=ts, pos=pos, mask=mask)
            sync()
            t_f1 = time.perf_counter()
            loss = (out.float() ** 2).mean()
            loss.backward()
            sync()
            t_b1 = time.perf_counter()
            if i == 0:
                # Issue #925 check: verify all lora_A / lora_B grads are finite & non-zero!
                b_grads = [
                    m.lora_up.weight.grad.float().norm().item()
                    for m in net.unet_loras
                    if m.lora_up.weight.grad is not None
                ]
                n_zero = sum(1 for v in b_grads if v == 0.0)
                n_nan = sum(1 for v in b_grads if not torch.isfinite(torch.tensor(v)))
                print(
                    f"  [Issue #925 check] lora_B grads: count={len(b_grads)}/{len(net.unet_loras)}, "
                    f"zero={n_zero}, nan={n_nan}, mean_norm={sum(b_grads)/max(1,len(b_grads)):.6f}"
                )
            opt.step()
            sync()
            t_o1 = time.perf_counter()
            if i == 0:
                print(
                    f"  iter 0 (warmup): fwd={(t_f1-t_f0)*1000:7.1f}ms | "
                    f"bwd={(t_b1-t_f1)*1000:7.1f}ms | opt={(t_o1-t_b1)*1000:6.1f}ms | "
                    f"alloc={torch.mps.current_allocated_memory()/1e9:.2f}GB "
                    f"driver={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
                )
            elif i >= 1:
                print(
                    f"  iter {i}: fwd={(t_f1-t_f0)*1000:7.1f}ms | "
                    f"bwd={(t_b1-t_f1)*1000:7.1f}ms | "
                    f"opt={(t_o1-t_b1)*1000:6.1f}ms | "
                    f"total={(t_o1-t_f0)*1000:7.1f}ms"
                )

        if opt_on and os.environ.get("DO_PROF", "1") == "1":
            print("\n--- PyTorch Profiler Top 20 Ops (1 step) ---")
            opt.zero_grad(set_to_none=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out = model(img=img, context=txt, t=ts, pos=pos, mask=mask)
                loss = (out.float() ** 2).mean()
                loss.backward()
                opt.step()
                sync()
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))

    print(
        f"Peak MPS memory: allocated={torch.mps.current_allocated_memory()/1e9:.2f} GB, "
        f"driver={torch.mps.driver_allocated_memory()/1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
