"""Phase 2 End-to-End Z-Image Benchmark & Convergence Suite on M5 Ultra (256 GB).

Runs controlled `ostris/ai-toolkit` `run.py` configurations on `diffusers/dog-example`
(1024x1024) with fixed SEED=42 and records:
  - Steady-state s/it (excluding step 0-2 warmup) and throughput (img/s)
  - 9-step 1024x1024 sample generation time
  - LoRA checkpoint health (non-finite count, zero lora_B count, mean L2 norm, cosine vs stock)
  - 100-step real convergence test (step 0 / 50 / 100 validation images)
"""

import os
import re
import shutil
import subprocess
import sys
import time
import yaml
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AITK_ROOT = os.path.join(REPO_ROOT, "_ai_toolkit")
PYTHON = os.path.join(AITK_ROOT, ".venv", "bin", "python")
OUT_ROOT = os.path.join(REPO_ROOT, "_outputs", "phase2_matrix")
BASE_CFG = os.path.join(REPO_ROOT, "configs", "bench_zimage_cr8.yaml")

STEP_RE = re.compile(r"(\d+)/(\d+)\s+\[.*?,\s*([0-9.]+)(s/it|it/s),.*loss:\s*([0-9.eE+-]+)")
SAMPLE_RE = re.compile(r"Generating Samples:.*?1/1\s+\[.*?,\s*([0-9.]+)s/it\]")


def run_case(name, steps, grad_ckpt, batch_size, env_extra, sample_every=1000, keep_output=False):
    with open(BASE_CFG) as f:
        cfg = yaml.safe_load(f)
    cfg["config"]["name"] = name
    p = cfg["config"]["process"][0]
    p["training_folder"] = OUT_ROOT
    p["train"]["steps"] = steps
    p["train"]["gradient_checkpointing"] = grad_ckpt
    p["train"]["batch_size"] = batch_size
    p["sample"]["sample_every"] = sample_every
    p["save"]["save_every"] = steps

    run_dir = os.path.join(OUT_ROOT, name)
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(OUT_ROOT, exist_ok=True)

    cfg_path = os.path.join(OUT_ROOT, f"{name}.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    env = os.environ.copy()
    env["SEED"] = "42"
    env.update(env_extra)

    print(f"\n>>> Running [{name}] (steps={steps}, bs={batch_size}, grad_ckpt={grad_ckpt}, env={env_extra})", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [PYTHON, "run.py", cfg_path],
        cwd=AITK_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        raise RuntimeError(f"Case {name} failed with rc={proc.returncode}")

    # Parse steady-state s/it from last half of steps (tqdm prints rolling rate per step)
    rates = {}
    losses = {}
    for m in STEP_RE.finditer(proc.stdout):
        step, total, val, unit, loss = int(m.group(1)), int(m.group(2)), float(m.group(3)), m.group(4), float(m.group(5))
        if step > 0 and step < total:
            s_per_it = val if unit == "s/it" else (1.0 / val)
            rates[step] = s_per_it
            losses[step] = loss
    # Steady state: median of steps >= max(4, steps // 2)
    steady_steps = [rates[s] for s in sorted(rates) if s >= max(4, steps // 2)]
    steady_s = sorted(steady_steps)[len(steady_steps) // 2] if steady_steps else float("nan")

    sample_times = [float(x) for x in SAMPLE_RE.findall(proc.stdout)]
    sample_s = sample_times[-1] if sample_times else float("nan")

    ckpt_path = os.path.join(run_dir, f"{name}.safetensors")
    sd = load_file(ckpt_path)
    b_norms = [v.float().norm().item() for k, v in sd.items() if "lora_B" in k]
    n_nan = sum(1 for v in sd.values() if not torch.isfinite(v).all())
    n_zero = sum(1 for x in b_norms if x == 0.0)

    res = {
        "name": name,
        "steps": steps,
        "batch_size": batch_size,
        "grad_ckpt": grad_ckpt,
        "steady_s_it": steady_s,
        "img_per_s": batch_size / steady_s if steady_s > 0 else 0.0,
        "sample_s": sample_s,
        "wall_s": elapsed,
        "mean_lora_b_norm": sum(b_norms) / len(b_norms),
        "non_finite": n_nan,
        "zero_lora_b": n_zero,
        "ckpt_path": ckpt_path,
        "loss_first": losses.get(1, float("nan")),
        "loss_last": losses.get(max(losses), float("nan")) if losses else float("nan"),
    }
    print(
        f"    DONE [{name}]: steady={steady_s:.2f} s/it ({res['img_per_s']:.2f} img/s) | "
        f"sample9={sample_s:.2f}s | lora_B norm={res['mean_lora_b_norm']:.5f} (nan={n_nan}, zero={n_zero})",
        flush=True,
    )
    return res


def compare_ckpt(ref_path, test_path):
    sr, st = load_file(ref_path), load_file(test_path)
    ca, cb = [], []
    for k in sr:
        c = F.cosine_similarity(sr[k].float().flatten().unsqueeze(0), st[k].float().flatten().unsqueeze(0)).item()
        if "lora_A" in k:
            ca.append(c)
        elif "lora_B" in k:
            cb.append(c)
    return sum(ca) / len(ca), sum(cb) / len(cb)


def main():
    cases = [
        # 1. Default stock upstream config (grad_ckpt=True, AITK_MPS_OPT=0)
        ("stock_gc_on", 15, True, 1, {"AITK_MPS_OPT": "0"}),
        # 2. Stock with grad_ckpt=False (already verified 3.81 s/it, re-run 15 steps in same session for exact A/B)
        ("stock_gc_off", 15, False, 1, {"AITK_MPS_OPT": "0"}),
        # 3. Optimized Phase 2 stack with grad_ckpt=True
        ("opt_w8a8_gc_on", 15, True, 1, {"AITK_MPS_OPT": "1", "AITK_MPS_CONVROT_BWD": "w8a8_int8"}),
        # 4. Optimized Phase 2 stack with exact eager_bf16 backward (isolates bwd mode)
        ("opt_bf16bwd_gc_off", 15, False, 1, {"AITK_MPS_OPT": "1", "AITK_MPS_CONVROT_BWD": "eager_bf16"}),
        # 5. Optimized Phase 2 stack with full W8A8 fwd+bwd (grad_ckpt=False)
        ("opt_w8a8_gc_off", 15, False, 1, {"AITK_MPS_OPT": "1", "AITK_MPS_CONVROT_BWD": "w8a8_int8"}),
        # 6. High-throughput batch_size=4 on 256 GB M5 Ultra (grad_ckpt=False)
        ("opt_w8a8_bs4_gc_off", 10, False, 4, {"AITK_MPS_OPT": "1", "AITK_MPS_CONVROT_BWD": "w8a8_int8"}),
        # 7. Real 100-step LoRA convergence test with step-0/50/100 1024^2 validation samples
        ("opt_w8a8_100step_dog", 100, False, 1, {"AITK_MPS_OPT": "1", "AITK_MPS_CONVROT_BWD": "w8a8_int8"}, 50),
    ]

    results = []
    for item in cases:
        if len(item) == 5:
            results.append(run_case(*item))
        else:
            results.append(run_case(*item[:5], sample_every=item[5]))

    ref_ckpt = results[1]["ckpt_path"]  # stock_gc_off (15 steps)
    print("\n================ PHASE 2 Z-IMAGE BENCHMARK SUMMARY (M5 Ultra, 256 GB, Torch 2.15.0) ================")
    print(f"{'Case':22s} | {'BS':>2s} | {'GC':>3s} | {'Steady s/it':>11s} | {'img/s':>6s} | {'Sample9':>7s} | {'vs Default':>10s} | {'vs StockGC0':>11s} | {'lora_B norm':>11s}")
    print("-" * 108)
    base_default = results[0]["steady_s_it"]
    base_gc0 = results[1]["steady_s_it"]
    for r in results:
        sp_def = (r["img_per_s"]) / (1.0 / base_default)
        sp_gc0 = (r["img_per_s"]) / (1.0 / base_gc0)
        print(
            f"{r['name']:22s} | {r['batch_size']:2d} | {'on' if r['grad_ckpt'] else 'off':>3s} | "
            f"{r['steady_s_it']:9.2f} s | {r['img_per_s']:6.2f} | {r['sample_s']:6.2f}s | "
            f"{sp_def:9.2f}x | {sp_gc0:10.2f}x | {r['mean_lora_b_norm']:11.5f}"
        )

    print("\n--- 15-step LoRA Checkpoint Cosine vs stock_gc_off ---")
    for r in results[2:5]:
        ca, cb = compare_ckpt(ref_ckpt, r["ckpt_path"])
        print(f"  {r['name']:22s}: lora_A cos={ca:.6f}, lora_B cos={cb:.6f}")


if __name__ == "__main__":
    main()
