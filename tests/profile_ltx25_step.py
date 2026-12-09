"""Memory-guarded step profiler & parity check for LTX-2.5 (22B INT8-ConvRot Video+Audio DiT)."""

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
from safetensors.torch import load_file

from toolkit.extension import get_all_extensions
from toolkit.models.v2._mixin import OstrisModelMixin
from toolkit.util.comfy_quant_import import import_comfy_quantized_layers
from toolkit.util.mixed_precision import attach_per_op_casting, pin_stored_fp32
from extensions_built_in.diffusion_models.ltx2.convert_ltx2_to_diffusers import (
    convert_ltx2_transformer,
    get_model_state_dict_from_combined_ckpt,
)
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.config_modules import NetworkConfig


def sync():
    torch.mps.synchronize()


def main():
    mem_frac = float(os.environ.get("AITK_MPS_MEMORY_FRACTION", "0.65"))
    torch.mps.set_per_process_memory_fraction(mem_frac)
    opt_on = os.environ.get("AITK_MPS_OPT", "1") != "0"
    grad_ckpt = os.environ.get("GRAD_CKPT", "1") == "1"
    if not opt_on and not grad_ckpt:
        raise RuntimeError("Safety guard: refusing AITK_MPS_OPT=0 with GRAD_CKPT=0 on 22B LTX-2.5!")
    get_all_extensions()
    if not opt_on:
        # Stock Diffusers LTX2VideoRotaryPosEmbed crashes on MPS with float64;
        # apply ONLY that minimal crash fix so we can measure a stock MPS baseline.
        import diffusers.models.transformers.transformer_ltx2 as _ltx2_tr
        _orig_r = _ltx2_tr.LTX2AudioVideoRotaryPosEmbed.forward
        def _shim_r(self, coords, device=None):
            tgt = torch.device(device) if device is not None else coords.device
            if tgt.type == "mps" and getattr(self, "double_precision", False):
                c, s = _orig_r(self, coords.detach().cpu(), device=torch.device("cpu"))
                return c.to(tgt), s.to(tgt)
            return _orig_r(self, coords, device=device)
        _ltx2_tr.LTX2AudioVideoRotaryPosEmbed.forward = _shim_r

    device = torch.device("mps")
    dtype = torch.bfloat16
    models_dir = os.environ.get("MODELS_PATH", "./models")
    dit_path = os.environ.get(
        "LTX25_DIT",
        os.path.join(models_dir, "diffusion_models/LTX-2/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"),
    )

    print(f"Loading LTX-2.5 22B ConvRot8 (AITK_MPS_OPT={int(opt_on)}, grad_ckpt={grad_ckpt}, mem_cap={mem_frac:.2f})...")
    t0 = time.perf_counter()
    combined = load_file(dit_path)
    dit_sd = get_model_state_dict_from_combined_ckpt(combined, "model.diffusion_model.")
    del combined
    transformer, transformer_sd = convert_ltx2_transformer(dit_sd, version="2.5", load=False)
    del dit_sd
    transformer_sd, n_q = import_comfy_quantized_layers(transformer, transformer_sd, orig_dtype=dtype)
    OstrisModelMixin._load_state_dict_with_quantized(transformer, transformer_sd)
    del transformer_sd
    attach_per_op_casting(transformer)
    pin_stored_fp32(transformer)
    transformer.to(device)
    transformer.requires_grad_(False)
    if grad_ckpt:
        transformer.enable_gradient_checkpointing()
    print(
        f"Loaded in {time.perf_counter()-t0:.2f}s (quantized={n_q}) | "
        f"alloc={torch.mps.current_allocated_memory()/1e9:.2f}GB "
        f"driver={torch.mps.driver_allocated_memory()/1e9:.2f}GB"
    )

    torch.manual_seed(42)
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
        target_lin_modules=["LTX2VideoTransformer3DModel"],
    )
    net.apply_to(None, transformer, apply_text_encoder=False, apply_unet=True)
    net.force_to(device, dtype=torch.float32)
    net._update_torch_multiplier()
    net.train()
    params = net.prepare_optimizer_params(text_encoder_lr=None, unet_lr=1e-4, default_lr=1e-4)[0]["params"]
    opt = torch.optim.AdamW(params, lr=1e-4)

    # Realistic LTX-2.5 22B video+audio training shape:
    # Video: 41 frames @ 512x512 -> latent (F=6, H=16, W=16) = 1536 tokens (or F=11, H=16, W=24 = 4224 tokens!)
    lat_f = int(os.environ.get("LAT_F", "7"))   # 49 pixel frames (~2s @ 24fps)
    lat_h = int(os.environ.get("LAT_H", "16"))  # 512px (f32 spatial)
    lat_w = int(os.environ.get("LAT_W", "24"))  # 768px (f32 spatial) -> 2688 video tokens
    aud_f = int(os.environ.get("AUD_F", "51"))  # ~2s audio latents
    txt_l = int(os.environ.get("TXT_L", "128"))
    n_vid = lat_f * lat_h * lat_w
    cfg = transformer.config
    print(f"Shape: video={n_vid} tok ({lat_f}x{lat_h}x{lat_w}), audio={aud_f} tok, text={txt_l} tok")

    g = torch.Generator().manual_seed(123)
    v_dim = cfg.num_attention_heads * cfg.attention_head_dim
    a_dim = cfg.audio_num_attention_heads * cfg.audio_attention_head_dim
    v_in = torch.randn(1, n_vid, cfg.in_channels, generator=g, dtype=dtype).to(device)
    a_in = torch.randn(1, aud_f, cfg.audio_in_channels, generator=g, dtype=dtype).to(device)
    v_txt = torch.randn(1, txt_l, v_dim, generator=g, dtype=dtype).to(device)
    a_txt = torch.randn(1, txt_l, a_dim, generator=g, dtype=dtype).to(device)
    ts = torch.tensor([500.0], device=device, dtype=torch.float32)

    save_parity = os.environ.get("SAVE_PARITY", "")
    n_iters = 1 if save_parity else int(os.environ.get("N_ITERS", "4"))

    with net:
        for i in range(n_iters):
            opt.zero_grad(set_to_none=True)
            sync()
            t_f0 = time.perf_counter()
            out_v, out_a = transformer(
                hidden_states=v_in,
                audio_hidden_states=a_in,
                encoder_hidden_states=v_txt,
                audio_encoder_hidden_states=a_txt,
                timestep=ts,
                sigma=ts,
                audio_timestep=ts,
                num_frames=lat_f,
                height=lat_h,
                width=lat_w,
                audio_num_frames=aud_f,
                use_cross_timestep=True,
                return_dict=False,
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
                    gcat = torch.cat([m.lora_up.weight.grad.detach().float().cpu().flatten() for m in net.unet_loras])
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

        if opt_on and os.environ.get("DO_PROF", "0") == "1":
            print("\n--- PyTorch Profiler Top 20 Ops (1 step) ---")
            opt.zero_grad(set_to_none=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out_v, out_a = transformer(
                    hidden_states=v_in, audio_hidden_states=a_in,
                    encoder_hidden_states=v_txt, audio_encoder_hidden_states=a_txt,
                    timestep=ts, sigma=ts, audio_timestep=ts,
                    num_frames=lat_f, height=lat_h, width=lat_w, audio_num_frames=aud_f,
                    use_cross_timestep=True, return_dict=False,
                )
                ((out_v.float() ** 2).mean() + (out_a.float() ** 2).mean()).backward()
                opt.step()
                sync()
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))


if __name__ == "__main__":
    main()
