"""Parity & speed benchmark for Metal 4.1 FlashAttention-2 (fwd+bwd) vs PyTorch 2.15 SDPA."""

import math
import os
import sys
import time

AITK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "_ai_toolkit"))
if AITK_ROOT not in sys.path:
    sys.path.insert(0, AITK_ROOT)

import torch
import torch.nn.functional as F

from extensions.applesilicon_optimized._patches import attention_mps


def sync():
    torch.mps.synchronize()


def bench(fn, warmup=2, iters=6):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


def cos_sim(a, b):
    return F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item()


def main():
    attention_mps.install()
    assert attention_mps._installed, "attention_mps failed to install!"
    orig_sdpa = attention_mps._orig_sdpa
    opt_sdpa = F.scaled_dot_product_attention

    print("\n=== 1. Numerical Parity vs Stock PyTorch 2.15 SDPA (bf16 on MPS) ===")
    torch.manual_seed(0)
    for label, B, Hq, Hkv, Lq, Lk, D, use_mask in (
        ("Z-Image 1024^2", 1, 30, 30, 4160, 4160, 128, True),
        ("Krea2 GQA 1024^2", 1, 48, 12, 4352, 4352, 128, False),
    ):
        q0 = torch.randn(B, Hq, Lq, D, device="mps", dtype=torch.bfloat16)
        k0 = torch.randn(B, Hkv, Lk, D, device="mps", dtype=torch.bfloat16)
        v0 = torch.randn(B, Hkv, Lk, D, device="mps", dtype=torch.bfloat16)
        do = torch.randn(B, Hq, Lq, D, device="mps", dtype=torch.bfloat16)
        mask = torch.ones(B, 1, 1, Lk, device="mps", dtype=torch.bool) if use_mask else None
        if mask is not None:
            mask[:, :, :, -32:] = False

        # Stock SDPA
        qs, ks, vs = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        os_out = orig_sdpa(qs, ks, vs, attn_mask=mask, enable_gqa=(Hq != Hkv))
        os_out.backward(do)
        sync()

        # Metal 4.1 FlashAttention-2
        qf, kf, vf = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        of_out = opt_sdpa(qf, kf, vf, attn_mask=mask, enable_gqa=(Hq != Hkv))
        of_out.backward(do)
        sync()

        print(
            f"  {label:18s}: O cos={cos_sim(of_out, os_out):.6f} | "
            f"dQ cos={cos_sim(qf.grad, qs.grad):.6f} | "
            f"dK cos={cos_sim(kf.grad, ks.grad):.6f} | "
            f"dV cos={cos_sim(vf.grad, vs.grad):.6f}"
        )

    print("\n=== 2. Training Speed & Memory Benchmark (Forward + Backward) ===")
    print(f"{'Workload':20s} {'(B,Hq,Hkv,L,D)':22s} | {'Stock SDPA':>11s} | {'MFA4 Fwd':>9s} | {'MFA4 Bwd':>9s} | {'MFA4 Tot':>9s} | {'Speedup':>8s}")
    print("-" * 105)
    for label, B, Hq, Hkv, L, D, use_mask in (
        ("Z-Image 1024^2",     1, 30, 30, 4160,  128, True),
        ("Krea2 GQA 1024^2",   1, 48, 12, 4352,  128, False),
        ("Video 8k tokens",    1, 32, 32, 8192,  128, False),
        ("Video 16k tokens",   1, 32, 32, 16384, 128, False),
    ):
        q0 = torch.randn(B, Hq, L, D, device="mps", dtype=torch.bfloat16)
        k0 = torch.randn(B, Hkv, L, D, device="mps", dtype=torch.bfloat16)
        v0 = torch.randn(B, Hkv, L, D, device="mps", dtype=torch.bfloat16)
        do = torch.randn(B, Hq, L, D, device="mps", dtype=torch.bfloat16)
        mask = torch.ones(B, 1, 1, L, device="mps", dtype=torch.bool) if use_mask else None
        gqa = Hq != Hkv

        # Stock SDPA (catch MPSGraph INT_MAX crash on long video sequences!)
        try:
            def run_stock():
                q, k, v = q0.detach().requires_grad_(True), k0.detach().requires_grad_(True), v0.detach().requires_grad_(True)
                o = orig_sdpa(q, k, v, attn_mask=mask, enable_gqa=gqa)
                o.backward(do)
            t_stock = bench(run_stock, warmup=1, iters=3)
            stock_s = f"{t_stock:8.2f}ms"
        except Exception:
            t_stock = None
            stock_s = "CRASH/INTMAX"

        mod = attention_mps._native_mod()
        scale = 1.0 / math.sqrt(D)
        kpad = mask[:, 0, 0, :].contiguous() if mask is not None else None

        o_tmp, l_tmp = mod.flash_attn_fwd_lse(q0, k0, v0, kpad, scale, False)
        sync()
        t_fwd = bench(lambda: mod.flash_attn_fwd_lse(q0, k0, v0, kpad, scale, False), warmup=2, iters=5)
        t_bwd = bench(lambda: mod.flash_attn_bwd(q0, k0, v0, o_tmp, do, l_tmp, kpad, scale, False), warmup=2, iters=5)
        t_tot = t_fwd + t_bwd
        sp = f"{t_stock / t_tot:6.2f}x" if t_stock is not None else "    N/A"
        print(
            f"{label:20s} {f'({B},{Hq},{Hkv},{L},{D})':22s} | "
            f"{stock_s:>11s} | {t_fwd:7.2f}ms | {t_bwd:7.2f}ms | {t_tot:7.2f}ms | {sp:>8s}"
        )


if __name__ == "__main__":
    main()
