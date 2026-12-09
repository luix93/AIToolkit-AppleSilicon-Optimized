"""Deterministic 1-step parity check for Krea 2 (stock vs opt GC=1 vs opt GC=0)."""

import os
import sys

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


def run_once(grad_ckpt: bool, save_path: str):
    torch.mps.set_per_process_memory_fraction(0.65)
    get_all_extensions()
    device = torch.device("mps")
    dtype = torch.bfloat16

    models_dir = os.environ.get("MODELS_PATH", "./models")
    ckpt = os.environ.get(
        "KREA2_CKPT",
        os.path.join(models_dir, "diffusion_models/Krea2/krea2_raw_int8_convrot.safetensors"),
    )
    sd = load_file(ckpt)
    cfg = SingleMMDiTConfig(**KREA2_MMDIT_CONFIG)
    model = SingleStreamDiT.load_from_state_dict(sd, dtype, config=cfg)
    del sd
    model.to(device)
    model.requires_grad_(False)
    if grad_ckpt:
        model.enable_gradient_checkpointing()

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
        target_lin_modules=["SingleStreamDiT"],
    )
    net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
    net.force_to(device, dtype=torch.float32)
    net._update_torch_multiplier()
    net.train()

    g = torch.Generator().manual_seed(123)
    B, L_img, L_txt = 1, 1024, 128
    img = torch.randn(B, L_img, 64, generator=g, dtype=dtype).to(device)
    txt = torch.randn(B, L_txt, 12, 2560, generator=g, dtype=dtype).to(device)
    pos = torch.zeros(B, L_txt + L_img, 3, device=device, dtype=torch.float32)
    mask = torch.ones(B, L_txt + L_img, device=device, dtype=torch.bool)
    ts = torch.tensor([0.5], device=device, dtype=dtype)

    with net:
        out = model(img=img, context=txt, t=ts, pos=pos, mask=mask)
        loss = (out.float() ** 2).mean()
        loss.backward()
        torch.mps.synchronize()

    grads = torch.cat([m.lora_up.weight.grad.detach().float().cpu().flatten() for m in net.unet_loras])
    torch.save({"out": out.detach().float().cpu(), "grads": grads, "loss": loss.item()}, save_path)
    print(f"Saved {save_path}: loss={loss.item():.6f}, grad_norm={grads.norm().item():.6f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compare":
        ref = torch.load("/tmp/krea2_ref.pt")
        for tag, path in [("opt_gc1", "/tmp/krea2_opt_gc1.pt"), ("opt_gc0", "/tmp/krea2_opt_gc0.pt")]:
            cur = torch.load(path)
            co = F.cosine_similarity(ref["out"].flatten().unsqueeze(0), cur["out"].flatten().unsqueeze(0)).item()
            cg = F.cosine_similarity(ref["grads"].unsqueeze(0), cur["grads"].unsqueeze(0)).item()
            print(
                f"{tag}: loss={cur['loss']:.6f} (ref={ref['loss']:.6f}) | "
                f"out_cos={co:.6f} | lora_B_grad_cos={cg:.6f} | "
                f"grad_norm={cur['grads'].norm().item():.6f} (ref={ref['grads'].norm().item():.6f})"
            )
    else:
        run_once(grad_ckpt=(sys.argv[2] == "1"), save_path=sys.argv[3])
