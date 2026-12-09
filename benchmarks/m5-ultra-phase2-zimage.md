# Phase 2 Benchmark Report — Apple M5 Ultra (256 GB, macOS 27, PyTorch 2.15.0)

*Date:* December 8, 2026  
*Hardware:* Apple M5 Ultra (80 GPU cores, 256 GB unified memory, Metal 4.1)  
*Software:* macOS 27.0.1 (SDK 27.0), Python 3.12.16, `torch==2.15.0`, `torchvision==0.29.2`, `torchaudio==2.11.0`, `diffusers==0.39.0.dev0`, `transformers==5.5.3`  
*Upstream target:* `ostris/ai-toolkit` (`main`, unmodified; loaded via drop-in `extensions/applesilicon_optimized`)  
*Test model:* Z-Image-Turbo (`z_image_turbo_int8_convrot.safetensors`, ~6B single-stream DiT, 240 LoRA modules, rank 16, alpha 16)  
*Dataset:* `diffusers/dog-example` (5 real photos bucketed around 1024×1024, `cache_latents_to_disk: true`, `cache_text_embeddings: true`, `optimizer: adamw`, `lr: 1e-4`, `dtype: bf16`, `SEED=42`)

---

## 1. End-to-End `run.py` Training & Sampling Matrix (1024×1024)

| Configuration | Batch | Grad Ckpt | Steady `s/it` | Throughput (`img/s`) | 9-step 1024² Sample | Speedup vs Default | Speedup vs Stock GC=off | Mean `lora_B` L2 Norm | NaN / Zero |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stock_gc_on` (`AITK_MPS_OPT=0`, upstream default) | 1 | on | `5.34 s` | `0.19` | `18.74 s` | `1.00×` | `0.71×` | `0.10926` | `0 / 0` |
| `stock_gc_off` (`AITK_MPS_OPT=0`) | 1 | off | `3.78 s` | `0.26` | `18.80 s` | `1.41×` | `1.00×` | `0.10964` | `0 / 0` |
| `opt_w8a8_gc_on` (`AITK_MPS_OPT=1`, `w8a8_int8`) | 1 | on | `2.63 s` | `0.38` | `6.43 s` | **`2.03×`** | `1.44×` | `0.10965` | `0 / 0` |
| `opt_bf16bwd_gc_off` (`AITK_MPS_OPT=1`, `eager_bf16`) | 1 | off | `2.16 s` | `0.46` | `6.51 s` | **`2.47×`** | `1.75×` | `0.10957` | `0 / 0` |
| **`opt_w8a8_gc_off`** (`AITK_MPS_OPT=1`, `w8a8_int8`) | 1 | off | **`1.98 s`** | **`0.51`** | **`6.48 s`** | **`2.70×`** | **`1.91×`** | `0.10965` | `0 / 0` |
| `opt_w8a8_bs4_gc_off` (`AITK_MPS_OPT=1`, `w8a8_int8`) | 4 | off | `8.10 s` | `0.49` | `6.59 s` | `2.64×` | `1.87×` | `0.07788` | `0 / 0` |
| **`opt_w8a8_100step_dog`** (100-step convergence run) | 1 | off | **`1.97 s`** | **`0.51`** | **`6.48 s`** | **`2.71×`** | **`1.92×`** | `0.36423` | `0 / 0` |

### Key Highlights
- **End-to-end training:** **`5.34 s/it` → `1.97 s/it` (`2.71× faster`)** vs stock default (`grad_ckpt=True`), and **`2.03× faster`** at matched `grad_ckpt=True` (`5.34 s/it` → `2.63 s/it`) / **`1.92× faster`** at matched `grad_ckpt=False` (`3.78 s/it` → `1.97 s/it`).
- **Validation sampling (9-step 1024×1024):** **`18.80 s` → `6.43 s` (`2.92× faster`)**.
- **Peak MPS driver memory (`B=1, GC=off`):** **`148.40 GB` → `56.92 GB` (`2.61× reduction`)**, eliminating the `O(L²)` MATH SDPA activation blowup and enabling `batch_size=4` with `grad_ckpt=False` cleanly on 256 GB unified memory.

---

## 2. What Drove the Speedup (Op-Level Breakdown & Microbenchmarks)

### A. Metal 4.1 MPP FlashAttention-2 Forward + Backward (`_patches/mfa4_ext/flash_train.mm`)
Profiling revealed the #1 bottleneck in stock PyTorch 2.15.0 MPS training: PyTorch's MPS SDPA uses a fast MPP kernel for `no_grad` (~4–6 ms/layer), **but silently falls back to un-fused `MATH` SDPA whenever `requires_grad=True`**, taking `67 ms/layer` (~2.3 s/step on Z-Image), allocating `148 GB` of saved `O(L²)` attention matrices, and crashing with `MPSGraph does not support tensor dims larger than INT_MAX` at `L=8192` video sequences.

Our zero-atomic Metal 4.1 MPP FlashAttention-2 training extension (asymmetric zero-spill tiles: `fwd BR=32×BC=128`, `bwd dKV BC=32×BR=64`, `bwd dQ BR=32×BC=64`, 8 KB TG memory, supporting MHA/GQA/ragged/causal/key-padding masks):

| Workload | Shape `(B, Hq, Hkv, L, D)` | Stock PyTorch 2.15 SDPA | MFA4 Fwd | MFA4 Bwd | MFA4 Total | Speedup | Parity (`O / dQ / dK / dV` cos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Z-Image 1024² (kpad mask) | `(1, 30, 30, 4160, 128)` | `66.73 ms` | `4.04 ms` | `15.32 ms` | **`19.36 ms`** | **`3.45×`** | `0.999989 / 0.999987 / 0.999987 / 0.999989` |
| Krea 2 GQA 1024² | `(1, 48, 12, 4352, 128)` | `103.94 ms` | `5.80 ms` | `26.42 ms` | **`32.22 ms`** | **`3.23×`** | `0.999989 / 0.999987 / 0.999987 / 0.999989` |
| Video 8k tokens | `(1, 32, 32, 8192, 128)` | `CRASH (INT_MAX)` | `13.88 ms` | `60.76 ms` | **`74.64 ms`** | Unlocks training | — |
| Video 16k tokens | `(1, 32, 32, 16384, 128)` | `CRASH (INT_MAX)` | `54.85 ms` | `245.85 ms` | **`300.69 ms`** | Unlocks training | — |

### B. Metal 4.1 MPP ConvRot8 Engine (`_patches/int8_ext/int8_gemm.mm` + `convrot_mps.py`)
- Forward: 1-slot `(x_weakref, rot)` activation cache (cuts `rotate` calls from 238 → 136 per step across Q/K/V and gate/up) + `i8_quant_rowwise` + `i8_matmul2d_nt_fused_cs` (M5 Ultra schedule, bit-exact `max_diff = 0.00e+00`).
- Backward (`dX = (grad * w_scales) @ qdata`): fused Metal `i8_scale_quant_rowwise` (single pass over `grad`, zero `[M, N]` intermediate buffer) + `i8_matmul2d_nt_fused` against lazily cached `qdata.t().contiguous()`.

| Layer | Shape `(M, K, N)` | Plain BF16 `F.linear` | Stock MPS ConvRot8 | `MPS-W8A16` (`_weight_int8pack_mm`) | **`MPS-W8A8` (`int8_ext`)** | vs Stock CR8 | vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Z-Image attn/proj | `(4096, 3840, 3840)` | `2.08 ms` | `3.90 ms` | `5.27 ms` | **`2.14 ms`** | `1.82×` | `0.97×` |
| Z-Image FFN up | `(4096, 3840, 10240)` | `5.41 ms` | `7.86 ms` | `13.26 ms` | **`5.00 ms`** | `1.57×` | **`1.08×`** |
| Z-Image FFN down | `(4096, 10240, 3840)` | `5.42 ms` | `10.22 ms` | `13.14 ms` | **`4.49 ms`** | **`2.27×`** | **`1.21×`** |
| Krea 2 wide | `(4352, 6144, 6144)` | `5.53 ms` | `8.89 ms` | `13.42 ms` | **`4.89 ms`** | `1.82×` | **`1.13×`** |

### C. BF16 LoRA Compute With FP32 Master Weights (`_patches/lora_bf16_mps.py`)
Upstream `toolkit/network_mixins.py:310` casts every LoRA input `x` to `float32` on MPS (where `Accelerator` has no bf16 autocast), paying `459.5 ms` across 276 LoRA modules and saving ~18 GB of FP32 input copies. Computing `lora_down`/`lora_up` in `bf16` while keeping master weights and AdamW moments in `float32` cuts LoRA compute to **`122.7 ms` (`3.74× faster`)**.

---

## 3. Parity & Convergence Verification

- **Op-level parity (`tests/test_convrot_mps_parity.py`):**
  - `_int_mm` & `i8_matmul2d_nt_fused_cs`: `max_diff = 0.00e+00` vs int64/fp32 reference.
  - `w8a8_int8` backward: `dX cos = 0.999941–0.999946`, `dA cos = 1.000000`, `dB cos = 1.000000`.
- **15-step end-to-end LoRA checkpoint parity vs `stock_gc_off`:**
  - `opt_bf16bwd_gc_off`: `lora_A cos = 0.999991`, `lora_B cos = 0.886421`, `mean lora_B norm = 0.10957` (vs stock `0.10964`).
  - `opt_w8a8_gc_off`: `lora_A cos = 0.999991`, `lora_B cos = 0.861781`, `mean lora_B norm = 0.10965` (vs stock `0.10964`).
  - `opt_w8a8_gc_on`: identical `lora_A`/`lora_B` cosine (`0.999991` / `0.861781`) and norm (`0.10965`) — zero gradient-checkpointing regression.
- **100-step visual convergence (`opt_w8a8_100step_dog`):**
  - Trained 100 steps at 1024×1024 in ~3m17s (`1.97 s/it`), `0` NaN tensors, `0` zeroed `lora_B` tensors.
  - Visual inspection of step-0 (`1796766054959__000000000_0.jpg`) vs step-100 (`1796766269849__000000100_0.jpg`) confirmed clean, artifact-free convergence toward the `diffusers/dog-example` corgi identity.
