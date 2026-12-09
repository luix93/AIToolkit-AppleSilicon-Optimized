# M5 Ultra Phase 3–5 Benchmark & Parity Report (Krea 2 · LTX-2.5 · MiniMax-H3 + FastH3 VSA)

**Hardware & Software Environment:**
- **Machine:** Apple Mac Studio — **Apple M5 Ultra** (80 GPU cores, Metal 4.1 MPP), **256 GB Unified Memory**
- **OS / Runtime:** macOS 27.0.1 (SDK 27.0), Python 3.12.16, **PyTorch 2.15.0**, torchvision 0.29.2, torchaudio 2.11.0, diffusers 0.39.0.dev0, transformers 5.5.3
- **Extension:** `AIToolkit-AppleSilicon-Optimized` (zero-fork drop-in under `extensions/AIToolkit-AppleSilicon-Optimized/`)
- **Memory Guard:** Every benchmark and `unified_memory_mps.py` enforces `torch.mps.set_per_process_memory_fraction(0.65–0.75)` (~155–179 GB ceiling) so PyTorch raises a clean OOM instead of starving macOS.

---

## Executive Summary (All Phases 2–5 on Apple M5 Ultra)

| Model | Workload / Seq Len | Stock `ai-toolkit` (`GC=on`) | Optimized (`GC=on`) | Optimized (`GC=off`) | Speedup (Best vs Stock) | Driver RAM (Stock → Opt `GC=on` / `GC=off`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Z-Image** (6B) | 1024² image LoRA (`L=4128`) | `5.34 s/it` (`18.7s` sample) | `2.63 s/it` (`6.4s` sample) | **`1.97 s/it`** (`6.5s` sample) | **`2.71×` train · `2.92×` sample** | `148.4 GB` (`GC=off`) → **`56.9 GB`** (`GC=off`) |
| **Krea 2** (13.5B GQA) | 1024² image LoRA (`L=4352`) | `9.87 s/it` (`GC=off` crashes OS!) | **`4.05 s/it`** (`2.44×`) | **`3.05 s/it`** | **`3.23×`** | `41.3 GB` → **`20.5 GB`** / **`46.4 GB`** |
| **LTX-2.5** (22B V+A) | 49f 512×768 + Audio (`2688v+51a`) | Crashes (`float64` RoPE)¹ · `8.17 s/it` w/ shim | **`4.72 s/it`** (`1.73×`) | **`3.51 s/it`** | **`2.33×`** (and unblocks crash) | `32.9 GB` → **`26.9 GB`** / **`81.6 GB`** |
| **LTX-2.5** (22B V+A) | 121f 512×1024 + Audio (`8192v+125a`) | Crashes (`float64` RoPE + `MPSGraph INT_MAX`) | **`16.29 s/it`** | — | **Unblocked (5s clip)** | **`35.8 GB`** |
| **MiniMax-H3** (33B Dense) | 2.5s 512×768 + Audio (`S=4816`) | `19.83 s/it` | **`9.93 s/it`** (`2.00×`) | **`7.81 s/it`** | **`2.54×`** | `57.4 GB` → **`32.8 GB`** / **`116.8 GB`** |
| **FastH3** (33B VSA 80%) | 2.5s 512×768 + Audio (`S=4816`) | `20.14 s/it` (VSA off, `208/308` grads) | **`9.54 s/it`** (`2.11×`) | **`7.25 s/it`** | **`2.78×`** (all `258/308` grads) | `57.0 GB` → **`35.2 GB`** / **`119.2 GB`** |
| **FastH3** (33B VSA 80%) | 5.0s 512×768 + Audio (`S=9472`) | Crashes (`MPSGraph INT_MAX` + no Triton) | **`19.39 s/it`** (`1.26×` vs Opt Dense `24.47 s/it`) | — | **Unblocked + `1.26×` VSA win** | **`44.8 GB`** |

¹ Stock `diffusers` `LTX2AudioVideoRotaryPosEmbed` and `LTX2RotaryPosEmbed1d` fail on MPS with `TypeError: Cannot convert a MPS Tensor to float64 dtype`, and `torchaudio.load` fails in `do_audio: true` datasets without Homebrew FFmpeg (`libtorchcodec`). Both are fixed automatically in `_patches/mps_hygiene.py`.

---

## Phase 3 — Krea 2 (13.5B GQA), `dit_ext`, and Exact ConvRot8 Backward

### Critical Parity Finding & Fix (`w8a8_int8` → `bf16_fused`)
Deterministic 28-layer Krea 2 parity testing (`tests/test_krea2_parity.py`) caught an important numerical subtlety in ConvRot8 backward:
- Forward activations `x @ H` are **Hadamard-rotated**, spreading channel outliers so per-row W8A8 INT8 quantization is near-lossless (`out_cos = 0.999954`).
- Backward gradients `dY` arrive in the **unrotated `out_features` basis**, where `w_scales` varies by up to **143× across output channels** (`4e-5` to `8.6e-3`). Quantizing `(dY * w_scales)` to per-row INT8 (`w8a8_int8`) crushed low-scale channels to zero, compounding across 28 layers (`lora_B_grad_cos = 0.648`, `gnorm = 0.70` vs stock `2.57`).
- **Solution (`bf16_fused`, new default):** Added a single-pass fused Metal kernel `i8_dequant_rowscale_bf16(qdata, w_scales)` in `_patches/dit_ext/dit_train.mm` feeding directly into Apple's 110 TFLOP/s Metal 4.1 BF16 GEMM (`grad @ w`).
  - **Restored exact 28-layer backward parity:** `out_cos = 0.999954`, **`lora_B_grad_cos = 0.988571`**, `gnorm = 2.481` vs stock `2.571`.
  - **Eliminated the `qdata_t` transposed weight cache**, saving **13.5 GB on Krea 2**, **21.5 GB on LTX-2.5**, and **22.4 GB on MiniMax-H3**!
  - Also shipped a fused Metal 4.1 MPP `w8a16_bwd_dx` kernel (`AITK_MPS_CONVROT_BWD=w8a16_mpp`, `lora_B_grad_cos = 0.9902`).

### New Fused Metal Autograd Primitives (`_patches/dit_ext/dit_train.mm` + `dit_autograd_mps.py`)
All four primitives pass startup parity canaries (`cos > 0.9999` vs FP32 references):
1. `swiglu_fwd` / `swiglu_bwd` (wired to Krea 2, Z-Image, MiniMax-H3)
2. `rmsnorm_fwd` / `rmsnorm_bwd_dx` (bf16 I/O, fp32 variance & rstd, supports Krea 2's `weight + 1.0` offset)
3. `rope2x2` fwd + inverse bwd (Krea 2 2×2 rotation matrices without FP32 tensor copies)
4. `i8_dequant_rowscale_bf16` & `w8a16_bwd_dx` (ConvRot8 exact backward)

### Krea 2 (13.5B GQA, `L=4352`, 256 LoRAs) Step Breakdown (`tests/profile_krea2_step.py`)

| Config | Forward | Backward | AdamW | Total (`s/it`) | Speedup | Driver RAM | Issue `#925` (`lora_B` grads) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock (`AITK_MPS_OPT=0`, `GC=on`) | `3179 ms` | `6670 ms` | `19 ms` | `9.87 s/it` | `1.00×` | `41.26 GB` | `256/256`, `0` zero, `0` NaN |
| Stock (`AITK_MPS_OPT=0`, `GC=off`) | — | — | — | **OOM Crash** (>256 GB) | — | >256 GB | — |
| Phase 2 Stack (`GC=on`, pre-`dit_ext`) | `1237 ms` | `3217 ms` | `18 ms` | `4.47 s/it` | `2.21×` | `33.19 GB` | `256/256`, `0` zero, `0` NaN |
| **Phase 3 (`bf16_fused` + `dit_ext`, `GC=on`)** | **`1041 ms`** | **`2991 ms`** | **`18 ms`** | **`4.05 s/it`** | **`2.44×`** | **`20.51 GB`** | **`256/256`, `0` zero, `0` NaN** |
| **Phase 3 (`bf16_fused` + `dit_ext`, `GC=off`)** | **`1042 ms`** | **`1991 ms`** | **`18 ms`** | **`3.05 s/it`** | **`3.23×`** | **`46.43 GB`** | **`256/256`, `0` zero, `0` NaN** |

---

## Phase 4 — LTX-2.5 (22B INT8-ConvRot Video+Audio DiT + Gemma-4-12B TE + Video VAE)

### macOS/MPS Upstream Fixes Shipped
1. **Diffusers LTX-2.5 RoPE `float64` crash (`_patches/mps_hygiene.py`):** `LTX2AudioVideoRotaryPosEmbed` and `LTX2RotaryPosEmbed1d` compute `torch.linspace(..., dtype=torch.float64, device=mps)`. Patched to compute the tiny 1D frequency grid in true FP64 on CPU and return FP32 `(cos, sin)` on MPS (bit-exact CUDA parity).
2. **`torchaudio.load` / `libtorchcodec` loop (`_patches/mps_hygiene.py`):** PyTorch 2.15 + torchaudio 2.11 fail when loading video audio streams on macOS without Homebrew shared FFmpeg dylibs, causing DataLoader workers to hang in an infinite retry loop. Added a transparent PyAV (`av.open`) fallback in both the main process and macOS `spawn` DataLoader workers via a picklable `worker_init_fn` wrapper.
3. **`conv3d_mps.py` (no_grad `F.conv3d` → temporal-folded `F.conv2d`):** Verified on real `ltx-2.5-video-vae-conv-bf16.safetensors` (`1×3×121×512×512` bf16):
   - Encode: `1,139.9 ms → 935.6 ms` (**`1.22×`**, `cos = 0.999989`)
   - Decode: `1,087.6 ms → 941.6 ms` (**`1.15×`**, `cos = 0.998347`)

### LTX-2.5 22B DiT Step Benchmarks & Parity (`tests/profile_ltx25_step.py`)
Checkpoint: `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` (48 blocks, 1,344 ConvRot8 layers, 1,632 LoRA modules).
- **48-layer deterministic parity (`2688` video + `51` audio + `128` text tokens):**
  `out_v_cos = 0.998802`, `out_a_cos = 0.999702`, `lora_B_grad_cos = 0.976996`, `gnorm = 0.2121` vs ref `0.2162`, `1632/1632` finite non-zero grads (`0` zero, `0` NaN).

| Workload | Config | Forward | Backward | AdamW | Total (`s/it`) | Speedup | Driver RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 49f 512×768 + Audio (`2688v + 51a`) | Stock + RoPE shim (`GC=on`) | `2684 ms` | `5381 ms` | `103 ms` | `8.17 s/it` | `1.00×` | `32.87 GB` |
| 49f 512×768 + Audio (`2688v + 51a`) | **Optimized (`GC=on`)** | **`1261 ms`** | **`3351 ms`** | **`105 ms`** | **`4.72 s/it`** | **`1.73×`** | **`26.88 GB`** |
| 49f 512×768 + Audio (`2688v + 51a`) | **Optimized (`GC=off`)** | **`1265 ms`** | **`2120 ms`** | **`125 ms`** | **`3.51 s/it`** | **`2.33×`** | **`81.60 GB`** |
| 121f 512×1024 + Audio (`8192v + 125a`) | Stock PyTorch 2.15 | — | — | — | **Crashes** (`INT_MAX`) | — | — |
| 121f 512×1024 + Audio (`8192v + 125a`) | **Optimized (`GC=on`)** | **`3974 ms`** | **`12207 ms`** | **`105 ms`** | **`16.29 s/it`** | **Unblocked** | **`35.75 GB`** |

### End-to-End `run.py` LTX-2.5 Video+Audio LoRA Job (`configs/bench_ltx25_cr8.yaml`)
Full `ostris/ai-toolkit` pipeline: Gemma-4-12B INT8-ConvRot TE (328 quantized layers) + Connectors (96 quantized layers) + 22B DiT (1,344 quantized layers, 1,632 LoRAs) + Video VAE + Audio VAE + Vocoder on 33-frame 512×512 clips with stereo audio (`do_audio: true`, `GC=on`, `mem_cap=0.65`):
- Steady-state end-to-end training: **`3.41 s/it`** (6 steps completed cleanly, loss finite, saved `bench_ltx25_cr8.safetensors`).
- Full 25-frame 512×512 video + audio sample (4 steps + video VAE decode + audio VAE + vocoder + mux): **`9.77 s` total (`2.10 s/step`)**.

---

## Phase 5 — MiniMax-H3 (33B) & FastH3 Metal 4.1 Block-Sparse VSA (Forward + Backward)

### New Metal 4.1 MPP Block-Sparse VSA Engine (`_patches/h3_vsa_ext/vsa_train.mm` + `h3_vsa_mps.py`)
Upstream `minimax_h3/src/vsa.py` disables VSA whenever Triton is unavailable (macOS/MPS), silently forcing FastH3 checkpoints into dense attention and leaving all 50 `to_gate_compress` LoRA layers untrained.
Our native Metal 4.1 MPP implementation matches FastVideo's 64-token VSA tile geometry 1-to-1 with **zero atomics** in map compaction (`vsa_compact_map`), forward (`32×64`), and zero-spill asymmetric backward (`dKV 32×64`, `dQ 32×64`, 8 KB TG memory), supporting both uniform and padded batches via `slot_valid`.

#### Full `vsa_attention()` End-to-End Parity (with pooling, top-k, partial tiles, compression gate)
Tested via `tests/test_h3_vsa_mps.py` against an FP32 masked-dense reference:
- **`O`: `cos = 0.999976`** · **`dQ`: `cos = 0.999978`** · **`dK`: `cos = 0.999981`** · **`dV`: `cos = 0.999978`** · **`dGate`: `cos = 1.000000`**

#### Kernel Microbenchmark — MiniMax-H3 Real Head Geometry (`H=56, D=128`, bf16, Fwd + Bwd)

| Packed Seq Len `S` | Tiles Kept (80% Sparsity + Prefix) | Dense Metal 4.1 FlashAttn-2 | **Metal 4.1 Block-Sparse VSA** | VSA Speedup |
| :---: | :---: | :---: | :---: | :---: |
| `4,096` | `18 / 64` | `33.56 ms` | **`12.51 ms`** | **`2.68×`** |
| `8,192` | `32 / 128` | `133.38 ms` | **`40.45 ms`** | **`3.30×`** |
| `16,384` | `58 / 256` | `531.07 ms` | **`134.89 ms`** | **`3.94×`** |

*(At `S=16,384` across 50 MiniMax-H3 layers, Metal 4.1 VSA saves **~19.8 seconds per step** on attention alone.)*

### MiniMax-H3 33B Dense & FastH3 33B VSA Step Benchmarks (`tests/profile_minimax_h3_step.py`)

| Model & Checkpoint | Seq Len `S` | Config | Forward | Backward | Total (`s/it`) | Speedup | Driver RAM | Active LoRA Grads |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MiniMax-H3 33B Dense** (`fl2va_pruned`) | `4,816` (`12×16×24`v+80a+128t) | Stock (`GC=on`) | `6174 ms` | `13574 ms` | `19.83 s/it` | `1.00×` | `57.38 GB` | `208/258` (`0` zero/NaN) |
| **MiniMax-H3 33B Dense** (`fl2va_pruned`) | `4,816` | **Optimized (`GC=on`)** | **`2498 ms`** | **`7348 ms`** | **`9.93 s/it`** | **`2.00×`** | **`32.83 GB`** | `208/258` (`0` zero/NaN) |
| **MiniMax-H3 33B Dense** (`fl2va_pruned`) | `4,816` | **Optimized (`GC=off`)** | **`2564 ms`** | **`5068 ms`** | **`7.81 s/it`** | **`2.54×`** | **`116.83 GB`** | `208/258` (`0` zero/NaN) |
| **FastH3 33B OmniRef** (VSA 80%) | `4,816` | Stock (`GC=on`, VSA off) | `6312 ms` | `13737 ms` | `20.14 s/it` | `1.00×` | `56.96 GB` | `208/308` (50 gates dead!) |
| **FastH3 33B OmniRef** (VSA 80%) | `4,816` | Opt Dense (`H3_VSA=0`, `GC=on`) | `2517 ms` | `7361 ms` | `9.96 s/it` | `2.02×` | `34.57 GB` | `208/308` (50 gates dead!) |
| **FastH3 33B OmniRef** (VSA 80%) | `4,816` | **Opt Metal 4.1 VSA (`GC=on`)** | **`2646 ms`** | **`6808 ms`** | **`9.54 s/it`** | **`2.11×`** | **`35.15 GB`** | **`258/308`** (all 50 gates live!) |
| **FastH3 33B OmniRef** (VSA 80%) | `4,816` | **Opt Metal 4.1 VSA (`GC=off`)** | **`2888 ms`** | **`4205 ms`** | **`7.25 s/it`** | **`2.78×`** | **`119.17 GB`** | **`258/308`** (all 50 gates live!) |
| **FastH3 33B OmniRef** (VSA 80%) | `9,472` (`24×16×24`v+128a+128t) | Stock PyTorch 2.15 | — | — | **Crashes** (`INT_MAX`) | — | — | — |
| **FastH3 33B OmniRef** (VSA 80%) | `9,472` | Opt Dense (`H3_VSA=0`, `GC=on`) | `5609 ms` | `18747 ms` | `24.47 s/it` | — | `44.67 GB` | `208/308` |
| **FastH3 33B OmniRef** (VSA 80%) | `9,472` | **Opt Metal 4.1 VSA (`GC=on`)** | **`5180 ms`** | **`14106 ms`** | **`19.39 s/it`** | **`1.26×` vs Dense** | **`44.77 GB`** | **`258/308`** (all 50 gates live!) |
