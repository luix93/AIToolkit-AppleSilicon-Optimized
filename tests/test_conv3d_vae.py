"""Verify conv3d_mps parity and speedup on real LTX-2.5 video VAE (encode + decode)."""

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
from extensions_built_in.diffusion_models.ltx2.convert_ltx2_to_diffusers import convert_ltx2_video_vae


def main():
    torch.mps.set_per_process_memory_fraction(0.65)
    models_dir = os.environ.get("MODELS_PATH", "./models")
    vae_path = os.environ.get(
        "LTX25_VIDEO_VAE",
        os.path.join(models_dir, "vae/ltx-2.5-video-vae-conv-bf16.safetensors"),
    )
    device = torch.device("mps")
    dtype = torch.bfloat16

    vae = convert_ltx2_video_vae(load_file(vae_path), version="2.5").to(device=device, dtype=dtype).eval()
    g = torch.Generator().manual_seed(0)
    # 33 frames @ 512x512 RGB [-1, 1]
    video = torch.randn(1, 3, 33, 512, 512, generator=g, dtype=dtype).to(device)

    with torch.no_grad():
        # Warmup + measure stock F.conv3d
        lat_ref = vae.encode(video).latent_dist.mean
        rec_ref = vae.decode(lat_ref).sample
        torch.mps.synchronize()

        t0 = time.perf_counter()
        lat_ref = vae.encode(video).latent_dist.mean
        torch.mps.synchronize()
        t_enc_stock = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        rec_ref = vae.decode(lat_ref).sample
        torch.mps.synchronize()
        t_dec_stock = (time.perf_counter() - t0) * 1000

    # Now enable our conv3d_mps patch
    from _patches import conv3d_mps
    conv3d_mps.install()

    with torch.no_grad():
        lat_opt = vae.encode(video).latent_dist.mean
        rec_opt = vae.decode(lat_opt).sample
        torch.mps.synchronize()

        t0 = time.perf_counter()
        lat_opt = vae.encode(video).latent_dist.mean
        torch.mps.synchronize()
        t_enc_opt = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        rec_opt = vae.decode(lat_opt).sample
        torch.mps.synchronize()
        t_dec_opt = (time.perf_counter() - t0) * 1000

    enc_cos = F.cosine_similarity(lat_ref.float().flatten()[None], lat_opt.float().flatten()[None]).item()
    dec_cos = F.cosine_similarity(rec_ref.float().flatten()[None], rec_opt.float().flatten()[None]).item()
    print(f"LTX-2.5 Video VAE (1x3x33x512x512 bf16):")
    print(f"  Encode: stock={t_enc_stock:7.1f}ms -> opt={t_enc_opt:7.1f}ms ({t_enc_stock/t_enc_opt:.2f}x) | cos={enc_cos:.6f}")
    print(f"  Decode: stock={t_dec_stock:7.1f}ms -> opt={t_dec_opt:7.1f}ms ({t_dec_stock/t_dec_opt:.2f}x) | cos={dec_cos:.6f}")


if __name__ == "__main__":
    main()
