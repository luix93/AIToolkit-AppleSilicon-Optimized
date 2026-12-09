# Implementation Plan: `AIToolkit-AppleSilicon-Optimized` (Native MPS / Metal 4.1)

*Target hardware:* **Mac Studio M5 Ultra (80 GPU cores, 256 GB unified memory, macOS 27, Metal 4.1)**  
*Target runtime:* **PyTorch 2.15.0 + torchvision 0.29.2** (native MPS, zero MLX dependency)  
*Delivery model:* **Drop-in `ostris/ai-toolkit` extension** (`extensions/applesilicon_optimized/`), mirroring `ComfyUI-AppleSilicon-Optimized` — zero fork maintenance, idempotent startup patches, source-hash guards, per-route kill switches, and numerical/gradient parity verification.

---

## 0. Architecture & Core Design Decisions

### Why `extensions/applesilicon_optimized/` works (and how we handle Torch 2.15.0)
- `ostris/ai-toolkit`'s `.gitignore` already ignores `/extensions/*` (except `example`).
- `toolkit/extension.py:get_all_extensions()` and `toolkit/util/get_model.py:get_all_models()` import every package in `extensions/` **before** `extensions_built_in/` (`sd_trainer`, `captioner`, all `diffusion_models`).
- **Two manager quirks to handle upfront for PyTorch 2.15.0:**
  1. `run.py` imports `torch` *before* loading `extensions/`, so Torch installation cannot happen inside `__init__.py` (unlike ComfyUI's `prestartup_script.py`). We ship an explicit `install.py` (with `--check`, `--keep-torch`, and a parity self-test) that configures the venv once.
  2. `run_mac.zsh` invokes `python3 -m manager update --auto`, and `manager/env.py:ensure_torch()` forcibly downgrades any non-`2.13.0` Torch back to `manager/spec.py`'s `torch==2.13.0` pin.
     - **Solution:** Provide a thin launcher (`launch_mac_optimized.zsh`, which runs `git pull` + `python3 -m manager launch` without `ensure_torch` clobbering `2.15.0`), **plus** optionally submit a tiny upstream PR to `ostris/ai-toolkit` adding an `AITK_KEEP_TORCH=1` flag in `manager/env.py`.
     - Verify `torchcodec==0.15.0`, `torchaudio==2.11.0`, and `torchao==0.10.0` import cleanly against `torch==2.15.0` in Phase 0 (all three are either torch-agnostic or `>=2.11`, but C++ ABI must be confirmed empirically).
  3. For legacy non-extension CLI jobs (`job: generate`, `job: train`, `job: extract`), `install.py` can optionally drop a 1-line `.pth` bootstrap into the venv's `site-packages` (never touching `sitecustomize.py`, which `manager/env.py` overwrites).

### The Unifying Technical Lever Across Our Target Roadmap
Auditing `ostris/ai-toolkit` revealed that **all of our high-value targets converge on the exact same quantization format (`int8-convrot`)**:
- **Z-Image** (`qfloat8` → auto-remapped to `convrot8` on MPS by `toolkit/config_modules.py:734`)
- **Krea 2** (native `convrot8` + BF16, single-stream GQA MMDiT)
- **LTX-2.5** (ships `ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors` **and** `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` by default!)
- **MiniMax-H3** (ships `minimax_h3_fl2va_pruned_int8_convrot.safetensors` 33B DiT by default!)

Meanwhile, `toolkit/util/convrot_quant.py` **already has an analytic W8A8 STE autograd op (`_int8_linear_ste_op`)** calling `torch._int_mm`, currently gated off on MPS (`if device.type != "cuda": return False`) only because Ostris benchmarked on M3. Wiring your existing **Metal 4.1 MPP `int8_ext` (`i8_matmul2d_nt`, ~105 TF/s, ~1.75× over BF16)** + a fast `dX` backward path into `convrot_quant.py` becomes the **single highest-leverage engine across the entire suite**.

---

## Phase 0 — Environment, Torch 2.15.0 Validation & Benchmark Harness

**Goal:** Establish a clean, reproducible `ostris/ai-toolkit` environment running `torch==2.15.0` on M5 Ultra with a repeatable profiling and gradient-parity test harness.

### Tasks
1. **Provision `ai-toolkit` + Torch 2.15.0 venv**
   - Clone `ostris/ai-toolkit` (clean upstream `main`), create venv via `uv` (Python 3.12), install `torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.0`, then install `requirements.txt` with a Torch constraints file so pip/uv cannot downgrade Torch.
   - Smoke-test imports of `torch`, `torchvision`, `torchaudio`, `torchcodec`, `torchao`, `diffusers`, `transformers`, `optimum.quanto`, `bitsandbytes`, `peft`, `lycoris`. Document any Torch 2.15 incompatibilities immediately.
   - Check macOS wired GPU memory limit (`sysctl iogpu.wired_limit_mb`) and document recommended headroom for 256 GB (e.g., 200–224 GB).
2. **Build the Verification & Benchmark Harness (in this repo)**
   - Fixed-seed synthetic / mini real dataset (e.g. 8–16 images at 1024×1024 for image models; 4 short clips for video models).
   - **Parity test suite (`tests/`):**
     - Op-level: compare custom Metal fwd + bwd (`out`, `grad_x`, `grad_w`) against eager FP32/BF16 PyTorch references (max abs err, cosine similarity, ULP/SNR thresholds).
     - Training-step level: verify `lora_A.grad`, `lora_B.grad` are finite and non-zero (explicitly catching `#925`-class silent zero-grad bugs), and verify 50–100 step loss trajectories match reference.
   - **Profiler script:** Record phase breakdown per step (`s/it`, peak wired RAM, % time in Linear fwd/bwd, Attention fwd/bwd, Norms/RoPE/Activations, Optimizer, DataLoader/Sync) using `torch.mps.synchronize()` + PyTorch profiler / Instruments Metal System Trace.

### Exit Criteria
- `ostris/ai-toolkit` CLI (`run.py`) and Web UI (`python3 -m manager launch`) start cleanly on `torch==2.15.0` without downgrading.
- Repeatable 20-step timing + gradient-check script runs end-to-end.

---

## Phase 1 — Core Extension Scaffold (`extensions/applesilicon_optimized`) & MPS Hygiene

**Goal:** Build the zero-fork extension skeleton and eliminate every stock MPS bug and CUDA-assumption trap before writing training kernels.

### Proposed Repository Layout
```text
aitoolkit-mac/                        # (or cloned into ai-toolkit/extensions/applesilicon_optimized)
├── __init__.py                       # Idempotent patch installer (runs before built-in trainers/models)
├── install.py                        # Torch 2.15.0 profile checker/installer + optional .pth hook
├── launch_mac_optimized.zsh          # Launches UI/CLI without manager downgrading Torch
├── _patches/
│   ├── __init__.py
│   ├── _native_build.py              # Reused from ComfyUI-AppleSilicon-Optimized (Metal 4.1 ObjC++ builder)
│   ├── _hardware.py                  # M5 / Metal 4.1 / unified-memory capability gating
│   ├── unified_memory_mps.py         # Enables module .to("cpu") no-op on high-RAM macOS; guards layer_offloading
│   ├── mps_hygiene.py                # Fixes BaseSDTrainProcess OOM/profiler, BaseCaptioner, hidream_o1, flush()
│   ├── int_mm_mps.py                 # Routes torch._int_mm -> int8_ext.i8_matmul2d_nt (parity-gated)
│   ├── convrot_mps.py                # Enables W8A8 STE + fast dX backward in toolkit/util/convrot_quant.py
│   ├── attention_mps.py              # Zero-grad flash41/SDPA routing + (later) FlashAttn-2 bwd custom_op
│   ├── dit_autograd_mps.py           # Fused RoPE / RMSNorm / AdaLN / SwiGLU fwd+bwd custom ops
│   ├── conv3d_mps.py                 # Sliced Conv3d for video VAEs (zero-grad caching/sampling)
│   ├── adamw_mps.py                  # Fused multi-tensor Metal AdamW (Phase 3+)
│   ├── int8_ext/                     # Metal 4.1 MPP INT8 GEMM (+ fused epilogue + backward dX)
│   ├── mfa4_ext/                     # Metal 4.1 FlashAttention-2 (fwd + bwd)
│   ├── dit_ext/                      # Metal fused DiT primitives (fwd + bwd)
│   └── h3_vsa_ext/                   # Metal 4.1 MiniMax-H3 VSA block-sparse attention (fwd + bwd)
├── configs/                          # Verified 256 GB M5 Ultra reference YAMLs per model
├── benchmarks/                       # Reproducible M5 Ultra timing & parity reports
└── tests/                            # Op parity + gradient + short-run convergence tests
```

### Patch Set #1 (Correctness & Free Speedups)
1. **`unified_memory_mps.py`:**
   - Enable `toolkit/util/unified_memory.py` semantics on macOS when system RAM ≥ 128 GB (respecting `AITK_DISABLE_UNIFIED_MEMORY=1`), eliminating pointless MPS↔CPU module shuffles.
   - Emit a loud warning / auto-guard if `layer_offloading: true` is configured on MPS, preventing `toolkit/memory_management/manager_modules.py:372` from silently running linear backward on CPU.
2. **`mps_hygiene.py`:**
   - Patch `BaseSDTrainProcess.py` OOM handling (catch MPS OOM `RuntimeError`, guard `torch.cuda.ipc_collect()`) and profiler sync (`torch.mps.synchronize()` instead of `torch.cuda.synchronize()`).
   - Patch `BaseCaptioner` default device (`"mps"` on Darwin when unspecified) and disable `cuda_graph` on MPS.
   - Patch `"cuda" if torch.cuda.is_available() else "cpu"` leaks (`hidream_o1_model.py`, `FakeVAE.py`, `toolkit/style.py`, `toolkit/util/mask.py`).
   - Throttle redundant `flush()` / `torch.mps.empty_cache()` calls in hot loops (keep only at phase boundaries like TE → DiT → Sampling).
3. **Zero-grad inference/caching reuse (`torch.is_grad_enabled() == False`):**
   - Route `conv3d_mps` and existing forward-only `flash41` / `dit_ext` / `int8_ext` paths during `cache_latents`, `cache_text_embeddings`, and `sample_every` validation.

### Exit Criteria
- Clean import via `extensions/applesilicon_optimized` with kill switch (`AITK_MPS_OPT=0`).
- Zero regressions when running stock unoptimized training with kill switch on.

---

## Phase 2 — First Fast Test Model: `Z-Image` (~6B) + ConvRot8 `int8_ext` Training Engine

**Why Z-Image first:**
- ~6B single-stream DiT (~12 GB BF16, ~6 GB ConvRot8), standard MHA (no GQA or video 3D tiling complexity), Qwen3-4B TE, standard KLVAE.
- Very fast iteration loops on M5 Ultra (minutes instead of hours), letting us validate the entire training + autograd stack cleanly.

### Tasks
1. **Baseline Matrix on Z-Image (1024×1024, batch 1 & 4, LoRA rank 16/32)**
   - Measure stock `torch 2.13.0` vs `torch 2.15.0`:
     - Unquantized `bf16` + `gradient_checkpointing: true` vs `false` (256 GB allows `false` for ~25–35% free speedup!).
     - `convrot8` (stock MPS fake-quant fallback) vs unquantized `bf16`.
   - Profile exact op-level time breakdown (`Linear fwd`, `Linear bwd`, `SDPA fwd`, `SDPA bwd`, `RMSNorm/RoPE/SwiGLU`, `AdamW`).
2. **Port `int8_ext` + Wire into `toolkit/util/convrot_quant.py` (`convrot_mps.py`)**
   - Port your parity-proven Metal 4.1 MPP `int8_ext` (`i8_matmul2d_nt` + `w8a8_matmul_fused_dequant`).
   - Patch `_int8_gemm_supported` on MPS (gated on M5 + parity canary) so `ConvRot8Quantizer.forward` takes `_int8_linear_ste_op` during training (`x.requires_grad=True`).
   - Replace `_int8_act_quant_padded` + `torch._int_mm` + `_int8_epilogue` with fused Metal activation quant + `w8a8_matmul_fused_dequant` (avoiding the INT32 global-memory round-trip).
   - **Accelerate `_int8_linear_ste_backward` (`dX = grad @ W`):**
     - Baseline `_int8_linear_ste_backward` materializes BF16 `w = qdata.to(grad.dtype) * w_scales` and calls BF16 `mm`.
     - Benchmark two upgrades on 256 GB unified memory:
       - **(a) W8A8 INT8 `dX`:** Dynamically quantize `grad` rows (`int8`), multiply against a cached column-quantized transposed `qdata_T` (`[K, N]`, cached lazily on first backward — cheap on 256 GB!) using `i8_matmul2d_nt` + fused epilogue. Check gradient cosine similarity / loss convergence carefully!
       - **(b) Exact W8A16 `dX`:** Fused Metal 4.1 MPP `bf16 × int8_T → bf16` dequant-on-the-fly backward GEMM (zero quantization noise on gradients, zero BF16 weight materialization).
     - Keep **(b)** as the exact default and **(a)** as an opt-in fast mode if gradient noise is negligible in 500-step LoRA convergence tests.
3. **Verify Convergence & Quality**
   - Compare 200–500 step Z-Image LoRAs trained on: (1) unquantized BF16 reference, (2) `convrot8` + `int8_ext` (exact W8A16 bwd), (3) `convrot8` + `int8_ext` (W8A8 bwd). Verify loss curves, `lora_B` norms, and generated validation samples.

### Exit Criteria
- Verified Z-Image 256 GB M5 Ultra config (`configs/z_image_m5_ultra.yaml`).
- Measured speedup table for `torch 2.13` → `torch 2.15` → `bf16 (no grad ckpt)` → `convrot8 + int8_ext`.
- Bit/ULP-checked forward parity and verified gradient & convergence parity.

---

## Phase 3 — Second Test Model: `Krea 2` (GQA + Issue `#925` + Fused DiT Autograd Primitives)

**Why Krea 2 second:**
- Clean vendored single-stream MMDiT (`extensions_built_in/diffusion_models/krea2/src/mmdit.py`, 615 lines), native **GQA** (`enable_gqa=True`), Qwen3-VL TE, and native **ConvRot8** support — directly overlapping your `krea2_ext` / `krea2_attn_fast` / `krea2_ffn_pair` work.
- Directly tests and resolves community **Issue `#925`** (`lora_B` all zeros on Mac).

### Tasks
1. **Reproduce & Verify Fix for Issue `#925`**
   - Run Krea 2 LoRA training on M5 Ultra (both BF16 and ConvRot8, with/without gradient checkpointing) and confirm `lora_B` gradients stay healthy and finite under our Phase 1–2 stack.
   - Verify PyTorch 2.15.0 MPS GQA SDPA backward correctness against explicit `repeat_interleave` reference!
2. **Build Reusable Fused DiT Autograd Primitives (`dit_ext` + `dit_autograd_mps.py`)**
   - Wrap proven ComfyUI Metal kernels as `torch.library.custom_op` + `register_autograd` with exact backward Metal kernels:
     1. **Fused RoPE (fwd + bwd):** Backward is the exact inverse rotation (`-sin`). Zero extra saved activations.
     2. **Fused RMSNorm / QKNorm (fwd + bwd):** Save `rstd` (`[rows]`, fp32) from forward; 2-pass Metal backward computing `dX` and `dWeight`.
     3. **Fused AdaLN Modulate / Residual Gate (fwd + bwd):** Elementwise forward + row-reduced `dScale`/`dShift`/`dGate` backward.
     4. **Fused SwiGLU (`silu(gate) * up`) (fwd + bwd):** Eliminates storing intermediate `silu(gate)` buffer across every block.
   - Attach cleanly to `krea2/src/mmdit.py` (and `ZImageTransformer2DModel`) with source-hash guards.
3. **Fused Multi-Tensor Metal AdamW (`adamw_mps.py`)**
   - Profile optimizer step time on Krea 2 / Z-Image LoRA; if >5% of step time, implement a single-dispatch batched Metal AdamW kernel for all LoRA parameters (decoupled weight decay, fp32 master moments).

### Exit Criteria
- Krea 2 trains cleanly to convergence on M5 Ultra with zero `#925` gradient anomalies.
- Shared `dit_ext` autograd primitives (RoPE, RMSNorm, AdaLN, SwiGLU) pass `torch.autograd.gradcheck`-style finite-difference & eager-reference parity tests.

---

## Phase 4 — Video Target #1: `LTX-2.5` (22B INT8-ConvRot Video+Audio DiT)

**Goal:** Fast, memory-clean video+audio LoRA training on LTX-2.5 (`arch: ltx2.5`), reusing Phase 2's ConvRot8 `int8_ext` engine across **both** the 22B transformer and Gemma-4-12B text encoder.

### Tasks
1. **Baseline Bring-Up & Profiling on LTX-2.5**
   - Validate loading `ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors` + `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` + `ltx-2.5-video-vae-conv-bf16.safetensors` + `ltx-2.5-audio-vae-bf16.safetensors` on 256 GB MPS.
   - Verify Phase 2's `int8_ext` immediately accelerates **Gemma-4-12B prompt caching** (zero-grad) and **22B DiT training** (fwd + bwd).
   - Check memory footprint on 256 GB with realistic video clip lengths (e.g., 49–121 frames, 512p–768p) — determine whether selective block checkpointing is needed.
2. **Port Video VAE & LTX-2.5 DiT Fusions**
   - Port `conv3d_mps.py` (~10× speedup on video VAE `Conv3d`!) and `ltx25_vae` optimizations for fast latent caching and validation video decoding (`no_grad()`).
   - Port `ltx25_fast.metal` / `ltx_fast` (split-RoPE + fused RMSNorm/modulate with per-frame timestep rows) with autograd backward using Phase 3's pattern.
3. **Long-Sequence Attention Backward (`mfa4_ext` FlashAttention-2 BWD)**
   - Benchmark PyTorch 2.15.0 native MPS SDPA forward + backward at LTX-2.5 video token lengths (`S = 4k, 8k, 16k, 32k+`).
   - **Decision gate:** If PyTorch 2.15 SDPA backward either OOMs, drifts numerically past ~4k tokens, or sits significantly below M5 Ultra's MPP compute ceiling:
     - Extend `mfa4_ext/flash41.mm` to emit fp32 logsumexp `L[B, Hq, Lq]` in forward when `requires_grad=True`.
     - Implement **Metal 4.1 MPP FlashAttention-2 backward** (`D = rowsum(dO * O)`, tiled `dK`/`dV` and split-reduce/atomic `dQ` in fp32 accumulators, GQA-native) wrapped in `torch.library.custom_op("aitk_mps::flash_attn")` + `register_autograd`.
     - Validate `dQ`, `dK`, `dV` against fp32 reference attention across ragged lengths, head dims `64/128`, and GQA ratios.

### Exit Criteria
- Verified `configs/ltx25_m5_ultra.yaml` training video+audio LoRAs end-to-end (latent caching, TE caching, training loop, validation MP4+audio sample decode).
- Measured `s/it` and peak wired memory report vs stock `ai-toolkit`.

---

## Phase 5 — Video Target #2: `MiniMax-H3` (33B INT8-ConvRot + VSA Sparse Attention)

**Goal:** Enable full-speed **MiniMax-H3** (and **FastH3** 80%-sparse VSA) video+audio LoRA training on 256 GB M5 Ultra.

### Tasks
1. **Baseline Bring-Up & Zero-Grad Pipeline**
   - Validate loading `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (33B DiT → ~33 GB in INT8!) + `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` + `minimax_h3_video_vae_fp16.safetensors` + audio VAE.
   - Verify PR `#1125` (`float64` → `float32` position ids) and audit `minimax_h3/src/packing.py` / `transformer.py` / `ref_video_cache.py` for any remaining MPS `float64` or CUDA assumptions.
   - Port `minimax_vae_fast` / `minimax_vae_ext` (1:1 zero-grad reuse for video latent caching & validation decoding).
   - Profile Qwen3-VL-32B NVFP4 AWQ prompt caching on MPS (`convrot_quant.py` NVFP4 fallback) and optimize dequant/caching speed if it's a bottleneck.
2. **DiT Training Kernels for MiniMax-H3**
   - Phase 2's `int8_ext` engine automatically accelerates the 33B INT8-ConvRot DiT!
   - Port `minimax_fast` (fused RMSNorm + partial split-half RoPE) with autograd backward (reusing Phase 3's exact BF16 ULP-matched norm/RoPE rounding).
3. **Metal 4.1 VSA Block-Sparse Attention (Forward + Backward) — The Key FastH3 Unlock**
   - Currently `extensions_built_in/diffusion_models/minimax_h3/src/vsa.py:43` disables VSA whenever `triton` is missing, forcing dense attention and disabling FastH3's trained 80% sparse policy + compression gate.
   - Patch `vsa_is_available()` and register an MPS implementation for `aitk_h3_vsa::block_sparse_attn` (in `vsa_kernels/__init__.py`) backed by:
     - **Forward:** Port your existing `h3_vsa_mps` Metal 4.1 64-token tile sparse attention kernel + emit fp32 logsumexp `M` alongside `O`.
     - **Backward:** Implement the companion **Metal 4.1 Block-Sparse VSA Backward kernel** (reusing `invert_indices` `k2q_idx`/`k2q_num` already computed in `minimax_h3/src/vsa_kernels/index.py`!) — structurally simpler than dense FlashAttn-2 backward because only active 64-token blocks are visited (5× fewer tiles at 80% sparsity!).
   - Verify `O`, `M`, `dQ`, `dK`, `dV` bit/ULP parity against a masked dense PyTorch reference on synthetic H3 packed sequences (`[text | condition | audio | video]`).

### Exit Criteria
- MiniMax-H3 (`fl2va_pruned` / `ref2va_pruned`) and FastH3 (with VSA active!) train LoRAs end-to-end on 256 GB M5 Ultra without dense-attention OOMs.
- Gradient parity verified on `aitk_h3_vsa::block_sparse_attn` MPS fwd+bwd.

---

## Phase 6 — Full Suite Expansion & Regression Matrix

Once Phases 1–5 are complete, the core engines (`int8_ext` ConvRot8 fwd+bwd, `mfa4_ext` FlashAttn-2 fwd+bwd, `dit_ext` RoPE/RMSNorm/AdaLN/SwiGLU fwd+bwd, `conv3d_mps`, `adamw_mps`, `unified_memory_mps`) already cover ~80–90% of every other model in `ostris/ai-toolkit`.

### Expansion Order (Highest Overlap With Existing ComfyUI Kernels First)
1. **Wan 2.2 (14B T2V/I2V):** Inherits `conv3d_mps`, `wan_vae_fast`, `int8_ext` (if ConvRot8) / `mfa4_ext` FlashAttn-2 bwd, plus port `wan_ext` (`wan_fast` per-frame LN+modulate + wide RMSNorm+RoPE) with autograd backward.
2. **FLUX.2 / FLUX.3 Klein:** Inherits `int8_ext`, `mfa4_ext`, plus port `flux_attn_fast` / `rope_fast` / `flux3_fast` with autograd backward.
3. **Qwen-Image 2.1 / Edit:** Inherits `int8_ext`, `mfa4_ext`, `qwen21_fast` autograd fusions, `qwen3vl_decode` for TE caching.
4. **Ideogram 4 / Fibo 2.0 / MOSS-Image:** Inherits `int8_ext`, `mfa4_ext`, plus thin model-specific glue from `ideogram4_exact`, `fibo2_fast`, `moss_fast`.
5. **Audio Models (YuE2 / ACE-Step):** Guard CUDA Graph paths in `yue2/src/pipeline.py`, port `yue2_rope_mps` with backward.

### Continuous Regression Discipline (ComfyUI-Style)
- Maintain `benchmarks/m5-ultra-*.md` reports tracking `s/it`, peak wired RAM, and `lora_B` / loss parity per `ostris/ai-toolkit` commit + PyTorch version.
- Source-hash guard every model-specific patch so upstream `ai-toolkit` refactors degrade gracefully to stock MPS instead of silently corrupting gradients.

---

## Immediate Next Step

**Start with Phase 0 + Phase 2 baseline on `Z-Image`:**
1. Verify `ostris/ai-toolkit` + `torch==2.15.0 + torchvision==0.29.2` installs and imports cleanly on your M5 Ultra (checking `torchcodec`/`torchaudio`/`torchao`).
2. Run a 20-step Z-Image LoRA baseline (`bf16` vs `convrot8`, `gradient_checkpointing` on vs off) and capture the op-level MPS profile.
3. Use those exact profile numbers to confirm the Phase 2 `int8_ext` + `convrot_quant.py` speedup target before writing the first kernel!
