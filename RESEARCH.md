# Research: Native MPS / Metal 4.1 Porting Assessment for `ostris/ai-toolkit` on M5 Ultra (256 GB)

*Updated: December 2026 — grounded in direct source audits of `ostris/ai-toolkit` and `luix93/ComfyUI-AppleSilicon-Optimized`.*

## Executive Summary

1. **Does `ostris/ai-toolkit` already run as-is on Apple Silicon (MPS)?**
   - **Yes, for core LoRA training, Web UI, and standard DiT models** — upstream already ships `run_mac.zsh`, `manager/spec.py` (`backend="mps"`), Mac UI telemetry (`ui/src/server/macstats.ts`), MPS `flush()` (`torch.mps.empty_cache()`), `F.scaled_dot_product_attention` fallbacks across most DiTs, and even an M3-era MPS path in `toolkit/util/convrot_quant.py`.
   - **However, running it as-is hits major performance & correctness traps on an M5 Ultra (256 GB):**
     1. `manager/spec.py` pins **`torch==2.13.0`** (missing PyTorch 2.14+/2.15 native MPS SDPA, native FP8 cast, and Metal 4.1 compatibility).
     2. **`layer_offloading: true` silently falls back to CPU** for both forward and backward (`toolkit/memory_management/manager_modules.py:372`).
     3. **`toolkit/util/unified_memory.py:30` explicitly disables itself on macOS** (`if sys.platform == "darwin": return False`), leaving unnecessary MPS↔CPU module moves active.
     4. **`toolkit/util/convrot_quant.py:1072` disables W8A8 `torch._int_mm` training (`_int8_linear_ste_op`) on MPS** because it was written assuming M3-era Apple GPUs lack INT8 matrix compute.
     5. Several edge paths still hardcode CUDA (`BaseCaptioner.py:41`, `hidream_o1_model.py:96`, `minimax_h3` Triton VSA kernels, `yue2`/`sensenova`/`ming_image` CUDA Graphs, `BaseSDTrainProcess.py` OOM/profiler `torch.cuda.*` calls).

2. **Can the `ComfyUI-AppleSilicon-Optimized` approach (zero-fork drop-in + native PyTorch MPS + Metal 4.1 kernels) be ported to `ai-toolkit`?**
   - **Yes — and the architectural fit is remarkably clean.**
   - **`ai-toolkit` has an auto-discovered `extensions/` folder** (`toolkit/extension.py:28`) loaded by `ExtensionJob` *before* `extensions_built_in/` (where `sd_trainer` and all `diffusion_models` live). A drop-in `extensions/ai_toolkit_applesilicon_optimized/` pack (optionally paired with a venv `sitecustomize.py` / `.pth` hook for non-extension CLI jobs) avoids maintaining a permanent fork of `ostris/ai-toolkit`.
   - **The biggest surprise from auditing both codebases:** Wiring your existing **Metal 4.1 MPP INT8 kernel (`int8_ext.i8_matmul2d_nt`, ~102–105 TF/s, ~1.75× faster than BF16)** directly into `ai-toolkit`'s existing `convrot_quant.py` W8A8 STE seam (`_int8_linear_ste_op`) could make `convrot8` LoRA training on M5 Ultra **faster than unquantized BF16**, while 256 GB unified memory also lets you drop `layer_offloading` and (for image models) `gradient_checkpointing`.

---

## 1. Code-Level Audit: How `ostris/ai-toolkit` Behaves on MPS Today

### What Already Works Out of the Box
- **Bootstrap & UI:** `run_mac.zsh` provisions `uv` + Python 3.12 + macOS PyTorch wheels via `manager/spec.py:_build_spec()` (`backend="mps"`). The Next.js UI detects `darwin`, sets `device: "mps"` (`ui/src/app/jobs/new/jobConfig.ts:164`), and uses `ui/src/server/macstats.ts` instead of `nvidia-smi`.
- **Core trainer:** `jobs/process/BaseSDTrainProcess.py` drives device placement via `self.accelerator.device` (`mps`), uses `self.accelerator.autocast()`, skips `pin_memory` when CUDA isn't available (`toolkit/data_loader.py:898`), and calls `torch.mps.empty_cache()` in `toolkit/basic.py:21`.
- **Model roster overlap:** `extensions_built_in/diffusion_models/` contains almost the exact same DiTs you already optimized in `ComfyUI-AppleSilicon-Optimized`: `flux2`, `flux3`, `wan22`, `ltx2`, `qwen_image` / `qwen_image_2`, `z_image`, `krea2`, `ideogram4`, `fibo2`, `moss_image`, `minimax_h3`, `chroma`, `hidream`, `omnigen2`. Nearly all fall back to `F.scaled_dot_product_attention` when `flash_attn` is absent.
- **ConvRot8 MPS fallback:** `toolkit/config_modules.py:734` automatically converts `qfloat8` → `convrot8` on MPS. `convrot_quant.py` uses `torch._weight_int8pack_mm` for inference (`_mps_int8pack_linear`) and `torch.compile` inductor fusion (`_mps_fused`) for rowwise fake-quant/dequant.

### Concrete Code-Level Bugs & Performance Traps (As-Is)

| File & Line | What Happens on macOS / M5 Ultra | Impact |
| :--- | :--- | :--- |
| `manager/spec.py:58` | Pins `torch==2.13.0`, `torchvision==0.28.0` globally. | Misses PyTorch 2.15.0 native MPS SDPA, 2.3–44× faster native MPS FP8 cast, BF16/FP16 fixes, and Metal 4.1 extension parity. |
| `toolkit/memory_management/manager_modules.py:372-398` | `LinearLayerMemoryManager.backward` checks `if device.type != "cuda":` and executes `go_cpu @ w_mat` **on CPU** (and forward uses CUDA streams/events). | Enabling `layer_offloading: true` on MPS destroys training speed by bouncing every offloaded linear layer to CPU. |
| `toolkit/util/unified_memory.py:29-31` | `if sys.platform == "darwin": return False` disables the DGX Spark unified-memory `.to("cpu")` no-op patch on macOS. | Unnecessary MPS↔CPU module shuffles during phase transitions (caching, sampling, TE/VAE swaps). |
| `toolkit/util/convrot_quant.py:1072, 1494-1519` | `_int8_gemm_supported` hardcodes `if device.type != "cuda": return False`, assuming Apple GPUs lack INT8 matmul. Training (`x.requires_grad`) falls back to `_fake_quant_rows` + weight dequant + BF16 `F.linear`. | Leaves the ~1.75× M5 Metal 4.1 INT8 MPP speedup completely unused during `convrot8` training. |
| `extensions_built_in/captioner/BaseCaptioner.py:41` & `Qwen38Captioner.py:43` | Defaults `device = "cuda"` and `cuda_graph = True`. | Caption jobs fail or fall back to CUDA (Issue `#815`). |
| `extensions_built_in/diffusion_models/minimax_h3/src/vsa_kernels/__init__.py:20` | Triton block-sparse attention (`aitk_h3_vsa`) requires `t.is_cuda` (`device_types="cuda"`). | MiniMax H3 VSA training cannot run on MPS without a Metal backend. |
| `extensions_built_in/diffusion_models/hidream/hidream_o1_model.py:96` | `torch.device("cuda" if torch.cuda.is_available() else "cpu")` (also `FakeVAE.py:31`, `toolkit/style.py:17`, `toolkit/util/mask.py:262`). | Silently runs on CPU instead of MPS. |
| `extensions_built_in/audio_models/yue2/src/pipeline.py:143`, `sensenova/src/pipeline.py:36`, `ming_image/src/text_encoder.py:500` | Unguarded `torch.cuda.Stream()` / `torch.cuda.CUDAGraph()`. | Crashes on MPS if those specific pipelines/encoders are invoked. |
| `jobs/process/BaseSDTrainProcess.py:2654-2677` | Catches `torch.cuda.OutOfMemoryError`, calls `torch.cuda.ipc_collect()` on OOM, and `torch.cuda.synchronize()` when `torch_profiler` is enabled. | Profiler mode crashes on MPS; OOM recovery won't catch MPS OOMs cleanly. |

---

## 2. Porting the `ComfyUI-AppleSilicon-Optimized` Approach to `ai-toolkit`

### A. Drop-In Extension / Injection Architecture (Zero Fork Required)

`ai-toolkit` already mirrors ComfyUI's startup hook pattern:
- `toolkit/extension.py:27-49` scans `['extensions', 'extensions_built_in']` in order and imports every package via `importlib.import_module(f"extensions.{name}")`.
- Every standard training YAML uses `job: extension` (`jobs/ExtensionJob.py`), which calls `get_all_extensions_process_dict()` **before** instantiating `SDTrainer` or importing model classes.
- **Recommended packaging:**
  1. Primary drop-in package at `extensions/ai_toolkit_applesilicon_optimized/` (identical UX to `custom_nodes/ComfyUI-AppleSilicon-Optimized`, with your existing `_native_build.py`, source-hash guards, parity canaries, and kill switches).
  2. Optional tiny `sitecustomize.py` / `.pth` bootstrap installed into the venv by `install.py` so even non-extension entrypoints (`job: generate`, `job: extract`, `ui_scripts/*`) and `torch` version management work before `import torch` — the exact same pattern `manager/spec.py` already uses for RTX Spark.

### B. Training vs. Inference: What Transfers 1:1 vs. What Needs Autograd/Backward Kernels

The key difference between ComfyUI and `ai-toolkit` is **autograd (`requires_grad=True`)**. Even during LoRA training where base weights $W$ are frozen (`requires_grad=False`), every layer in the backbone still needs **activation gradients** ($\frac{\partial L}{\partial X}$) during backward!

#### Tier 1 — Immediate / Low-Effort Wins (Mostly Existing Code & Patches)

1. **Runtime Profile & MPS Hygiene (Drop-in patches, 1–2 days)**
   - Move venv profile from `torch==2.13.0` → **`torch==2.15.0` + `torchvision==0.29.2`** (matching your verified macOS 27 / M5 Ultra profile).
   - Enable `unified_memory.py`-style module-level `.to("cpu")` neutralization on macOS (for ≥128 GB unified RAM) and guard/block `layer_offloading` from falling into `manager_modules.py`'s CPU backward trap.
   - Patch CUDA-assumed spots (`BaseCaptioner`, `BaseSDTrainProcess` profiler/OOM handling, `hidream_o1`, `flush()` throttling so inner loops don't stall on `torch.mps.empty_cache()`).
   - **Zero-grad phases (`cache_latents`, `cache_text_embeddings`, `sample_every`):** All of your existing forward-only Metal kernels (`flash41.mm`, `conv3d_mps`, `wan_vae_fast`, `minimax_vae_fast`, `dit_ext` forward, `int8_ext` forward, `qwen3vl_decode`, `h3_sol`) work **as-is with zero backward code** whenever `not torch.is_grad_enabled()`.

2. **W8A8 INT8 Training via `int8_ext` (`i8_matmul2d_nt`) + `convrot_quant.py` (High ROI, 2–4 days)**
   - `toolkit/util/convrot_quant.py` **already implements the full W8A8 straight-through autograd op**:
     - Forward (`_int8_linear_ste_op`, line 1003): per-row activation quant → `torch._int_mm(aq, qdata.t())` → `_int8_epilogue(...)`.
     - Backward (`_int8_linear_ste_backward`, line 1035): `w = qdata.to(grad.dtype) * w_scales.unsqueeze(1); return grad @ w`.
   - **Patching this seam on M5 Ultra:**
     - Route `torch._int_mm` on MPS to your parity-proven `int8_ext.i8_matmul2d_nt` (~105 TF/s, ~1.75× over BF16) — or fuse `_int8_act_quant_padded` + `i8_matmul2d_nt` + `_int8_epilogue` using your existing fused epilogue (`w8a8_matmul_fused_dequant`)!
     - **Accelerate backward (`dX = grad @ W`) too:** Currently `_int8_linear_ste_backward` materializes a full BF16 dequantized `w` and runs BF16 `grad @ w`. On 256 GB unified memory, you can optionally cache a column-scaled / transposed INT8 copy `qdata_T` (or run a fused W8A16/W8A8 `dX` Metal 4.1 kernel) so **both forward AND backward** run at INT8 MPP speeds with zero BF16 weight materialization!
     - Because ConvRot8 checkpoints are already native to both `ai-toolkit` and ComfyUI (and you already wrote `int8_linear_kernel_mps.py` for Krea2/ComfyUI ConvRot checkpoints), this creates a complete **end-to-end Metal 4.1 INT8 training → inference pipeline**.

#### Tier 2 — Fused DiT Primitives with Exact Autograd Backward (Medium Effort, High Cumulative Gain)

In `ComfyUI-AppleSilicon-Optimized`, your `dit_ext`, `wan_ext`, and `krea2_ext` kernels yield big speedups by eliminating MPSGraph launch overhead and intermediate buffers across:
- **RoPE** (`rope_fast`, `flux_attn_fast`, `ltx_fast`, `wan_fast`, `minimax_fast`)
- **RMSNorm / LayerNorm + AdaLN modulation + residual gate**
- **SwiGLU / GEGLU**

For training, wrap each primitive in a `torch.autograd.Function` / `torch.library.custom_op` with a matching backward Metal kernel:
- **RoPE backward:** Trivial — identical Metal kernel with `sin` negated (inverse 2D rotation). Zero saved activations needed beyond `cos/sin`!
- **RMSNorm / LayerNorm backward:** Standard 2-pass row reduction (save `rstd` from forward). Simple, reusable across *every* DiT (`flux2`, `flux3`, `z_image`, `krea2`, `wan22`, `ltx2`, `qwen_image`, `ideogram4`, `minimax_h3`).
- **AdaLN modulate + residual gate backward & SwiGLU backward:** Pure elementwise / row-sum reductions; small shaders, big memory-bandwidth savings (especially when gradient checkpointing re-runs forward!).

*Bonus:* Because `ai-toolkit` runs `LoRASpecialNetwork` by monkey-patching `org_module.forward`, fusing the LoRA residual (`base_out + scale * ((x @ A.T) @ B.T)`) or keeping the base linear clean avoids breaking `toolkit/lora_special.py` or `lycoris_special.py`.

#### Tier 3 — Attention Backward (`FlashAttention-2` Metal 4.1 BWD) & VSA Backward (Harder, Profile First!)

- **First, benchmark PyTorch 2.15.0 native MPS SDPA forward + backward** on your target training shapes (e.g., FLUX.2 1024px `S≈4608`, Qwen-Image, Wan 2.2 / LTX-2 video `S≈16k–64k`).
  - Remember from your own ComfyUI README: on **M5 + PyTorch 2.15.0**, native PyTorch SDPA is already strong for moderate sequences, though stock MPS SDPA historically had correctness/OOM ceilings past ~4k–8k tokens (which is why `flash_attn_mtl.py` gates on `MTLFLASHATTN_SDPA_MIN_SEQ=4096`).
- **When you DO need custom Metal 4.1 Attention Backward:**
  - Long-sequence video LoRA training (Wan 2.2, LTX-2, MiniMax H3) or high-res image training where PyTorch 2.15 SDPA backward either OOMs, produces incorrect gradients past 4k tokens, or under-utilizes M5 Ultra's 80 GPU cores.
  - Extend `mfa4_ext/flash41.mm` to:
    1. Output logsumexp `L` (`[B, Hq, Lq]`, fp32) alongside `O` during training forward (`requires_grad=True`).
    2. Implement FlashAttention-2 backward in Metal 4.1 MPP `matmul2d`: preprocess `D = rowsum(dO * O)`, then tile over KV blocks to compute `dK`, `dV` and atomic/split-reduce `dQ` in fp32 accumulators (supporting GQA natively for Krea2/Wan/Qwen!).
  - For **MiniMax H3 VSA training**, register an MPS implementation for `aitk_h3_vsa::block_sparse_attn` backed by your existing `h3_vsa_mps` Metal kernels + a block-sparse backward pass.

#### Tier 4 — Training-Only MPS Optimizations (Unique to `ai-toolkit`)

1. **Fused Multi-Tensor Metal AdamW:** PyTorch MPS lacks CUDA's fused multi-tensor AdamW (`fused=True`). LoRA training updates 200–1,000+ small parameter tensors per step; a single batched Metal AdamW kernel eliminates hundreds of small Python/MPS dispatches per optimizer step.
2. **Disable Gradient Checkpointing selectively on 256 GB:** On CUDA 24 GB cards, `gradient_checkpointing: true` is mandatory (adding ~33% extra compute by re-running forward during backward). On 256 GB unified memory, image LoRA training (FLUX.2, Z-Image, Qwen-Image, Krea2) can likely run with **`gradient_checkpointing: false`** for an immediate free ~25–35% speedup — AND sidestepping gradient-checkpointing MPS bugs like Issue `#925`.
3. **Wired Memory Headroom:** On macOS 27 / 256 GB, verify `sysctl iogpu.wired_limit_mb` so PyTorch's MPS allocator can use ~200–224 GB cleanly without premature eviction or thrashing.

---

## 3. Recommended Roadmap (Empirical, Profile-Driven)

1. **Step 1 — Baseline Benchmark on M5 Ultra (Unpatched vs. Torch 2.15 + Clean Config)**
   - Run upstream `ostris/ai-toolkit` on 2–3 representative workloads (e.g., FLUX.2 / Z-Image LoRA + Wan 2.2 or LTX-2 video LoRA).
   - Compare:
     - Stock `run_mac.zsh` (`torch 2.13.0`, default config)
     - Upgraded **`torch 2.15.0`**, `layer_offloading: false`, `unified_memory` enabled for `darwin`, `adamw` (not `adamw8bit`), `gradient_checkpointing: false` vs `true`, plain `bf16` vs `convrot8`.
   - Profile with PyTorch MPS profiler / Instruments Metal System Trace to get exact % time in: **Linear GEMMs (fwd/bwd) · Attention (fwd/bwd) · Norms/RoPE/Activations · Optimizer · DataLoader/Sync**.
2. **Step 2 — Build `extensions/ai_toolkit_applesilicon_optimized` (Tier 1 Pack)**
   - Start with zero-fork drop-in patches: Torch 2.15 profile check, macOS unified memory patch, MPS safety fixes (captioner, OOM, profiler, CPU-fallback device bugs), zero-grad inference/caching/sampling reuse of your ComfyUI Metal kernels, and **`int8_ext` wired into `convrot_quant.py` `_int8_linear_ste_op`**.
   - Add a **parity & convergence test harness** (matching your byte-exact / ULP verification discipline in `ComfyUI-AppleSilicon-Optimized`): verify `grad_input`, `lora_A.grad`, `lora_B.grad`, and 100-step loss curves match eager BF16 reference (specifically catching silent zero-grad bugs like `#925`).
3. **Step 3 — Target the #1 Measured Bottleneck from Step 1**
   - If **Linear GEMMs** dominate: finish fused INT8/W8A16 `dX` backward + check if `na_gemm` MPP BF16 beats PyTorch 2.15 `F.linear` at training batch shapes.
   - If **Attention** dominates (especially video models or >4k seq): build Metal 4.1 FlashAttention-2 backward in `mfa4_ext` with `torch.library.custom_op` + `register_autograd`.
   - If **Elementwise / Launch Overhead** dominates: port `dit_ext` / `wan_ext` / `krea2_ext` RoPE, RMSNorm, AdaLN, SwiGLU with backward kernels + fused Metal AdamW.
