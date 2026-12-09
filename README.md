# AIToolkit-AppleSilicon-Optimized

Native **PyTorch MPS + Metal 4.1 MPP** drop-in acceleration extension for [`ostris/ai-toolkit`](https://github.com/ostris/ai-toolkit), validated end-to-end across **Z-Image**, **Krea 2**, **LTX-2.5**, and **MiniMax-H3 / FastH3 (VSA)** on **Apple M5 Ultra (80 GPU cores, 256 GB unified memory, macOS 27, PyTorch 2.15.0)**.

Zero fork of `ostris/ai-toolkit` required — clones directly into `<ai-toolkit>/extensions/AIToolkit-AppleSilicon-Optimized/` (already `.gitignore`d by upstream and auto-loaded before built-in trainers and diffusion models). No MLX — 100% native PyTorch MPS + custom Metal 4.1 MPP / ObjC++ kernels.

## Verified Results — Apple M5 Ultra (256 GB, PyTorch 2.15.0)

| Model | Workload / Seq Len | Stock `ai-toolkit` (`GC=on`) | Optimized (`GC=on`) | Optimized (`GC=off`) | Speedup (Best vs Stock) | Peak Driver RAM (Stock → Opt) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Z-Image** (6B) | 1024² image LoRA (`L=4128`) | `5.34 s/it` (`18.7s` sample) | `2.63 s/it` (`6.4s` sample) | **`1.97–2.20 s/it`** (`6.5s` sample) | **`2.4–2.7×` train · `2.9×` sample** | `148.4 GB` → **`48.3 GB`** (`GC=off`) |
| **Krea 2** (13.5B GQA) | 1024² image LoRA (`L=4352`) | `9.87 s/it` (`GC=off` OOMs OS) | **`4.05 s/it`** (`2.44×`) | **`3.05 s/it`** | **`3.23×`** | `41.3 GB` → **`20.5 GB`** / **`46.4 GB`** |
| **LTX-2.5** (22B V+A) | 49f 512×768 + Audio (`2688v+51a`) | Crashes (`float64` RoPE) · `8.17 s/it` w/ shim | **`4.72 s/it`** (`1.73×`) | **`3.51 s/it`** | **`2.33×`** (+ unblocks crash) | `32.9 GB` → **`26.9 GB`** / **`81.6 GB`** |
| **LTX-2.5** (22B V+A) | 121f 512×1024 + Audio (`8192v+125a`) | Crashes (`float64` + `MPSGraph INT_MAX`) | **`16.29 s/it`** | — | **Unblocked (5s clip)** | **`35.8 GB`** |
| **LTX-2.5** (`run.py` E2E) | 33f 512² + Stereo Audio (`do_audio=true`) | Crashes (`float64` + `libtorchcodec`) | **`3.41 s/it`** (`9.8s` 25f V+A sample) | — | **End-to-end verified** | Guarded `<65%` cap |
| **MiniMax-H3** (33B Dense) | 2.5s 512×768 + Audio (`S=4816`) | `19.83 s/it` | **`9.93 s/it`** (`2.00×`) | **`7.81 s/it`** | **`2.54×`** | `57.4 GB` → **`32.8 GB`** / **`116.8 GB`** |
| **FastH3** (33B VSA 80%) | 2.5s 512×768 + Audio (`S=4816`) | `20.14 s/it` (VSA off, 50 gates dead) | **`9.54 s/it`** (`2.11×`) | **`7.25 s/it`** | **`2.78×`** (all 50 gates live) | `57.0 GB` → **`35.2 GB`** / **`119.2 GB`** |
| **FastH3** (33B VSA 80%) | 5.0s 512×768 + Audio (`S=9472`) | Crashes (`MPSGraph INT_MAX` + no Triton) | **`19.39 s/it`** (`1.26×` vs Opt Dense) | — | **Unblocked + `1.26×` VSA win** | **`44.8 GB`** |

Detailed op-level timings, parity verification (`cos > 0.9999` on all Metal kernels), and architecture findings:
- [benchmarks/m5-ultra-phase2-zimage.md](benchmarks/m5-ultra-phase2-zimage.md) — Phase 2 Z-Image report
- [benchmarks/m5-ultra-phases3-5.md](benchmarks/m5-ultra-phases3-5.md) — Phases 3–5 Krea 2, LTX-2.5, and MiniMax-H3 / FastH3 VSA report

## What's Included (Phases 0–5 Complete)

- **`_patches/mfa4_ext/flash_train.mm` + `attention_mps.py`:** Metal 4.1 MPP **FlashAttention-2 forward + backward** for MPS training (`3.45×` faster than PyTorch 2.15 MATH SDPA on Z-Image 1024², `3.23×` on Krea 2 GQA 1024², unlocks `8k–16k+` video sequences where stock PyTorch crashes with `MPSGraph INT_MAX`).
- **`_patches/h3_vsa_ext/vsa_train.mm` + `h3_vsa_mps.py`:** Metal 4.1 MPP **Block-Sparse VSA forward + backward** for **MiniMax-H3 / FastH3** (64-token tiles, zero atomics, ragged & padded batches, `O/dQ/dK/dV/dGate` `cos > 0.9999`, **`2.68×–3.94×` faster** than dense Metal 4.1 FlashAttention-2 at `S=4k–16k`, and enables training all 50 `to_gate_compress` layers without Triton).
- **`_patches/int8_ext/int8_gemm.mm` + `int_mm_mps.py` + `convrot_mps.py`:** Metal 4.1 MPP **ConvRot8 training & inference engine** (M5 Ultra schedule, 1-slot `(x, rot)` activation cache, exact `bf16_fused` single-pass dequant backward preserving `lora_B_grad_cos = 0.989` with zero `qdata_t` memory overhead; optional `w8a16_mpp` and `w8a8_int8` modes).
- **`_patches/dit_ext/dit_train.mm` + `dit_autograd_mps.py`:** Fused Metal autograd DiT primitives — **SwiGLU**, **RMSNorm**, **2×2 RoPE**, **`i8_dequant_rowscale_bf16`**, and **`w8a16_bwd_dx`** (wired to Krea 2, Z-Image, and MiniMax-H3; shaves `730 ms/step` on Krea 2).
- **`_patches/conv3d_mps.py`:** Temporal-folded `F.conv3d → F.conv2d` decomposition (`no_grad`) for video VAEs (`1.15–1.22×` faster on LTX-2.5 121-frame VAE in PyTorch 2.15, up to `10×` on older MPS).
- **`_patches/lora_bf16_mps.py`:** BF16 LoRA compute while keeping master weights & AdamW moments in FP32 (`3.74×` faster LoRA layers, saves ~18 GB).
- **`_patches/unified_memory_mps.py`:** Enforces a hard macOS OOM safety cap (`torch.mps.set_per_process_memory_fraction`, default `0.75`), enables unified-memory module pinning (≥ 96 GB RAM), and guards `layer_offloading` against CPU backward fallback.
- **`_patches/mps_hygiene.py`:** Fixes `torch.cuda.synchronize`/`ipc_collect`/`manual_seed`, `BaseCaptioner` CUDA default (`#815`), Diffusers **LTX-2.5 RoPE `float64` crash on MPS**, and **`torchaudio.load` (`libtorchcodec`)** via transparent PyAV fallback in main & spawned DataLoader workers.

## Installation & Usage

```bash
# Inside your ostris/ai-toolkit checkout:
git clone https://github.com/luix93/AIToolkit-AppleSilicon-Optimized extensions/AIToolkit-AppleSilicon-Optimized

# Install PyTorch 2.15.0 profile & compile/verify Metal 4.1 extensions:
./.venv/bin/python extensions/AIToolkit-AppleSilicon-Optimized/install.py

# Launch Web UI without `manager update --auto` downgrading Torch back to 2.13.0:
./extensions/AIToolkit-AppleSilicon-Optimized/launch_mac_optimized.zsh .
```

### Environment Kill Switches & Memory Guard
- `AITK_MPS_OPT=0` — disable all patches (stock upstream behavior)
- `AITK_MPS_MEMORY_FRACTION=0.75` — hard MPS memory ceiling fraction (e.g. `0.65` for strict headroom)
- `AITK_MPS_FLASH_ATTN=0` — disable Metal 4.1 FlashAttention-2 training SDPA
- `AITK_MPS_H3_VSA=0` — disable Metal 4.1 Block-Sparse VSA for MiniMax-H3 / FastH3
- `AITK_MPS_CONVROT=0` — disable Metal 4.1 ConvRot8 engine
- `AITK_MPS_CONVROT_BWD=bf16_fused|w8a16_mpp|eager_bf16|w8a8_int8` — select ConvRot8 backward mode (default `bf16_fused`)
- `AITK_MPS_DIT_EXT=0` — disable fused Metal DiT autograd primitives (SwiGLU, RMSNorm, 2×2 RoPE)
- `AITK_MPS_CONV3D=0` — disable `F.conv3d → F.conv2d` video VAE patch
- `AITK_MPS_LORA_BF16=0` — revert to FP32 LoRA matmuls
- `AITK_MPS_UNIFIED_MEMORY=0` — disable macOS unified-memory `.to('cpu')` no-op

## Roadmap & Documentation

- [RESEARCH.md](RESEARCH.md) — Code-level audit of `ostris/ai-toolkit` MPS support
- [PLAN.md](PLAN.md) — Full phased implementation plan (Phases 0–6)
- [benchmarks/m5-ultra-phase2-zimage.md](benchmarks/m5-ultra-phase2-zimage.md) — Phase 2 Z-Image report
- [benchmarks/m5-ultra-phases3-5.md](benchmarks/m5-ultra-phases3-5.md) — Phases 3–5 Krea 2, LTX-2.5, MiniMax-H3 & FastH3 VSA report

## License & Attribution

Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for retained permissive notices (`cider`, `mtlflashattn`, `FastVideo`).
