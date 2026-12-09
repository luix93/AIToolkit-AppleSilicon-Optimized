"""Memory-guarded step profiler & parity check for MiniMax-H3 (33B) & FastH3 (33B VSA)."""

import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AITK_ROOT = os.path.join(REPO_ROOT, "_ai_toolkit")
for p in (REPO_ROOT, AITK_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn.functional as F

from toolkit.extension import get_all_extensions
from extensions_built_in.diffusion_models.minimax_h3.src.transformer import MiniMaxH3Transformer
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.config_modules import NetworkConfig


_MODELS_DIR = os.environ.get("MODELS_PATH", "./models")
CKPTS = {
    "dense": os.path.join(_MODELS_DIR, "diffusion_models/Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    "fasth3": os.path.join(_MODELS_DIR, "diffusion_models/Minimax-H3/fastvideo_fasth3_trim_8step_int8_convrot.safetensors"),
    "omniref": os.path.join(_MODELS_DIR, "diffusion_models/Minimax-H3/fasth3_omniref_8step_pruned_int8_convrot.safetensors"),
}


def sync():
    torch.mps.synchronize()


def main():
    mem_frac = float(os.environ.get("AITK_MPS_MEMORY_FRACTION", "0.65"))
    torch.mps.set_per_process_memory_fraction(mem_frac)
    opt_on = os.environ.get("AITK_MPS_OPT", "1") != "0"
    grad_ckpt = os.environ.get("GRAD_CKPT", "1") == "1"
    variant = os.environ.get("H3_VARIANT", "dense")
    if not opt_on and not grad_ckpt:
        raise RuntimeError("Safety guard: refusing AITK_MPS_OPT=0 with GRAD_CKPT=0 on 33B MiniMax-H3!")
    get_all_extensions()

    device = torch.device("mps")
    dtype = torch.bfloat16
    ckpt = CKPTS[variant]
    vsa_sparsity = float(os.environ.get("VSA_SPARSITY", "0.8" if variant != "dense" else "0.0"))

    print(
        f"Loading MiniMax-H3 [{variant}] (AITK_MPS_OPT={int(opt_on)}, grad_ckpt={grad_ckpt}, "
        f"vsa_sparsity={vsa_sparsity}, mem_cap={mem_frac:.2f})..."
    )
    t0 = time.perf_counter()
    model = MiniMaxH3Transformer.load_model(ckpt, dtype=dtype)
    model.to(device)
    model.requires_grad_(False)
    if grad_ckpt:
        model.enable_gradient_checkpointing()
    if vsa_sparsity > 0 and model.params.gate_compress:
        model.vsa_sparsity = vsa_sparsity
    print(
        f"Loaded in {time.perf_counter()-t0:.2f}s (layers={model.params.num_layers}, "
        f"gate_compress={model.params.gate_compress}, vsa_sparsity={model.vsa_sparsity}) | "
        f"alloc={torch.mps.current_allocated_memory()/1e9:.2f}GB "
        f"driver={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
    )

    torch.manual_seed(42)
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
        target_lin_modules=["MiniMaxH3Transformer"],
    )
    net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    net.force_to(device, dtype=torch.float32)
    net._update_torch_multiplier()
    net.train()
    params = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=1e-4, default_lr=1e-4)[0]["params"]
    opt = torch.optim.AdamW(params, lr=1e-4)

    # Packed H3 sequence: [text | audio | video]
    # Default: 128 text + 80 audio + (T=12, H=16, W=24) = 4,608 video -> S = 4,816 tokens (~2.5s @ 512x768)
    vt = int(os.environ.get("VT", "12"))
    vh = int(os.environ.get("VH", "16"))
    vw = int(os.environ.get("VW", "24"))
    nv = vt * vh * vw
    nt = int(os.environ.get("NT", "128"))
    na = int(os.environ.get("NA", "80"))
    S = nt + na + nv
    print(f"Shape: S={S} total (text={nt}, audio={na}, video={nv} [{vt}x{vh}x{vw}])")

    g = torch.Generator().manual_seed(123)
    v_in = torch.randn(1, nv, 96, generator=g, dtype=torch.float32).to(device)
    a_in = torch.randn(1, na, 32, generator=g, dtype=torch.float32).to(device)
    t_in = torch.randn(1, nt, 5120, generator=g, dtype=dtype).to(device)

    text_idx = torch.arange(0, nt, device=device, dtype=torch.long)
    audio_idx = torch.arange(nt, nt + na, device=device, dtype=torch.long)
    video_idx = torch.arange(nt + na, S, device=device, dtype=torch.long)

    token_tags = torch.zeros(1, S, device=device, dtype=torch.long)
    token_tags[:, text_idx] = 1
    token_tags[:, audio_idx] = 2
    token_tags[:, video_idx] = 0

    row_ts = torch.full((1, S), 0.5, device=device, dtype=torch.float32)
    row_ts[:, text_idx] = 1.0
    pos_ids = torch.zeros(1, S, 3, device=device, dtype=torch.float32)

    vsa_grid = (vt, vh, vw) if (vsa_sparsity > 0 and model.params.gate_compress) else None
    pdd_w = None
    if model.params.pdd_steps > 1:
        pw = torch.full((1, model.params.pdd_steps), 1.0 / model.params.pdd_steps, device=device, dtype=torch.float32)
        pdd_w = (pw, pw)
    save_parity = os.environ.get("SAVE_PARITY", "")
    n_iters = 1 if save_parity else int(os.environ.get("N_ITERS", "3"))

    with net:
        for i in range(n_iters):
            opt.zero_grad(set_to_none=True)
            sync()
            t_f0 = time.perf_counter()
            out_v, out_a = model(
                hidden_states=v_in,
                audio_hidden_states=a_in,
                encoder_hidden_states=t_in,
                row_timesteps=row_ts,
                token_tags=token_tags,
                position_ids=pos_ids,
                video_indices=video_idx,
                audio_indices=audio_idx,
                text_indices=text_idx,
                vsa_video_grid=vsa_grid,
                pdd_weights=pdd_w,
            )
            sync()
            t_f1 = time.perf_counter()
            loss = (out_v.float() ** 2).mean() + (out_a.float() ** 2).mean()
            loss.backward()
            sync()
            t_b1 = time.perf_counter()

            if i == 0:
                b_grads = [
                    m.lora_up.weight.grad.float().norm().item()
                    for m in net.unet_loras
                    if m.lora_up.weight.grad is not None
                ]
                n_zero = sum(1 for v in b_grads if v == 0.0)
                n_nan = sum(1 for v in b_grads if not torch.isfinite(torch.tensor(v)))
                print(
                    f"  [Grad check] lora_B: count={len(b_grads)}/{len(net.unet_loras)}, "
                    f"zero={n_zero}, nan={n_nan}, mean_norm={sum(b_grads)/max(1,len(b_grads)):.6f}"
                )
                if save_parity:
                    gcat = torch.cat(
                        [
                            m.lora_up.weight.grad.detach().float().cpu().flatten()
                            for m in net.unet_loras
                            if m.lora_up.weight.grad is not None
                        ]
                    )
                    torch.save(
                        {"out_v": out_v.detach().float().cpu(), "out_a": out_a.detach().float().cpu(), "grads": gcat, "loss": loss.item()},
                        save_parity,
                    )
                    print(f"  Saved parity to {save_parity} (loss={loss.item():.6f}, gnorm={gcat.norm().item():.6f})")

            opt.step()
            sync()
            t_o1 = time.perf_counter()
            tag = "(warmup)" if i == 0 else ""
            print(
                f"  iter {i} {tag:8s}: fwd={(t_f1-t_f0)*1000:7.1f}ms | "
                f"bwd={(t_b1-t_f1)*1000:7.1f}ms | opt={(t_o1-t_b1)*1000:6.1f}ms | "
                f"total={(t_o1-t_f0)*1000:7.1f}ms | "
                f"alloc={torch.mps.current_allocated_memory()/1e9:.2f}GB "
                f"driver={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
            )


if __name__ == "__main__":
    main()
