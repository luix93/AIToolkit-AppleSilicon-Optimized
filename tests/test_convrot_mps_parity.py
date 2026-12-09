"""Op-level parity & microbenchmark test for Metal 4.1 ConvRot8 on M5 Ultra.

Tests at Z-Image (3840x3840, 3840x10240, 10240x3840) and Krea 2 (6144x6144)
training shapes:
  1. Forward parity: stock ConvRotInt8Quantizer vs Metal 4.1 int8_ext fused_cs.
  2. Backward parity (dX, lora_A.grad, lora_B.grad):
       - eager_bf16 (reference)
       - w8a16_pack (exact BF16 x INT8 via _weight_int8pack_mm)
       - w8a8_int8  (full W8A8 Metal 4.1 INT8 MPP in backward too)
  3. Wall-clock latency (ms) and effective TOP/s across all modes + plain BF16 F.linear.
"""

import os
import sys
import time

AITK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "_ai_toolkit"))
if AITK_ROOT not in sys.path:
    sys.path.insert(0, AITK_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F

from toolkit.extension import get_all_extensions
from toolkit.util.convrot_quant import ConvRotInt8Quantizer, rotate


def sync():
    torch.mps.synchronize()


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().flatten()
    bf = b.detach().float().flatten()
    return F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    return (af - bf).norm().item() / (bf.norm().item() + 1e-12)


def main():
    # Trigger auto-discovery through ai-toolkit's real extension loader!
    exts = get_all_extensions()
    print(f"Loaded {len(exts)} ai-toolkit extensions (applesilicon_optimized auto-loaded).")
    assert "extensions.applesilicon_optimized" in sys.modules, (
        "Extension was NOT auto-discovered by toolkit.extension.get_all_extensions()!"
    )

    device = torch.device("mps")
    dtype = torch.bfloat16
    torch.manual_seed(42)

    shapes = [
        ("Z-Image attn/proj", 4096, 3840, 3840),
        ("Z-Image FFN up",    4096, 3840, 10240),
        ("Z-Image FFN down",  4096, 10240, 3840),
        ("Krea2 wide",        4352, 6144, 6144),
    ]

    q = ConvRotInt8Quantizer(rot_size=256)

    print("\n=== 1. Forward & Backward Gradient Parity (with LoRA rank=16) ===")
    for label, M, K, N in shapes[:2]:
        lin = nn.Linear(K, N, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            w_fp = lin.weight.detach().float()
            q.quantize_(lin, w_fp)
            lin.weight = None  # quantized module holds only cr8_qdata / cr8_scales

        lora_A = nn.Parameter(torch.randn(16, K, device=device, dtype=dtype) * 0.02)
        lora_B = nn.Parameter(torch.randn(N, 16, device=device, dtype=dtype) * 0.02)
        x_base = torch.randn(M, K, device=device, dtype=dtype)
        g_out = torch.randn(M, N, device=device, dtype=dtype)

        # Reference: unpatched eager BF16 dequant + F.linear
        x_ref = x_base.clone().requires_grad_(True)
        a_ref = lora_A.detach().clone().requires_grad_(True)
        b_ref = lora_B.detach().clone().requires_grad_(True)
        w_dq = (lin.cr8_qdata.float() * lin.cr8_scales.view(torch.float32).unsqueeze(1)).to(dtype)
        y_ref = F.linear(rotate(x_ref, lin.cr8_rot_size), w_dq) + F.linear(F.linear(x_ref, a_ref), b_ref)
        y_ref.backward(g_out)
        sync()

        for mode in ("eager_bf16", "w8a16_pack", "w8a8_int8"):
            os.environ["AITK_MPS_CONVROT_BWD"] = mode
            x_t = x_base.clone().requires_grad_(True)
            a_t = lora_A.detach().clone().requires_grad_(True)
            b_t = lora_B.detach().clone().requires_grad_(True)
            y_t = q.forward(lin, x_t) + F.linear(F.linear(x_t, a_t), b_t)
            y_t.backward(g_out)
            sync()
            print(
                f"  {label:18s} [{mode:10s}] | "
                f"y cos={cosine(y_t, y_ref):.6f} relL2={rel_l2(y_t, y_ref):.4f} | "
                f"dX cos={cosine(x_t.grad, x_ref.grad):.6f} relL2={rel_l2(x_t.grad, x_ref.grad):.4f} | "
                f"dA cos={cosine(a_t.grad, a_ref.grad):.6f} dB cos={cosine(b_t.grad, b_ref.grad):.6f}"
            )

    print("\n=== 2. Training Layer Microbenchmark (Forward + Backward dX) ===")
    print(f"{'Layer':18s} {'Shape (M,K,N)':18s} | {'BF16':>8s} | {'StockCR8':>8s} | {'MPS-W8A16':>9s} | {'MPS-W8A8':>9s} | {'Speedup vs Stock':>16s} | {'vs BF16':>8s}")
    print("-" * 114)

    for label, M, K, N in shapes:
        lin_bf16 = nn.Linear(K, N, bias=False, device=device, dtype=dtype)
        lin_bf16.weight.requires_grad_(False)
        lin_cr8 = nn.Linear(K, N, bias=False, device=device, dtype=dtype)
        with torch.no_grad():
            q.quantize_(lin_cr8, lin_cr8.weight.detach().float())
            lin_cr8.weight = None

        x_base = torch.randn(M, K, device=device, dtype=dtype)
        g_out = torch.randn(M, N, device=device, dtype=dtype)

        def run_bf16():
            x = x_base.detach().requires_grad_(True)
            y = lin_bf16(x)
            y.backward(g_out)

        def run_stock_cr8():
            # Stock MPS training path in convrot_quant.py (fake_quant + dequant + F.linear)
            x = x_base.detach().requires_grad_(True)
            x2d = rotate(x, lin_cr8.cr8_rot_size)
            with torch.no_grad():
                xf = x2d.detach().float()
                sc = xf.abs().amax(dim=1, keepdim=True) / 127.0
                sc = torch.where(sc > 0, sc, torch.ones_like(sc))
                x_dq = (torch.round(xf / sc).clamp_(-127, 127) * sc).to(dtype)
                w = (lin_cr8.cr8_qdata.float() * lin_cr8.cr8_scales.view(torch.float32).unsqueeze(1)).to(dtype)
            x_ste = x2d + (x_dq - x2d).detach()
            y = F.linear(x_ste, w)
            y.backward(g_out)

        def run_opt(mode):
            os.environ["AITK_MPS_CONVROT_BWD"] = mode
            x = x_base.detach().requires_grad_(True)
            y = q.forward(lin_cr8, x)
            y.backward(g_out)

        t_bf16 = bench(run_bf16)
        t_stock = bench(run_stock_cr8)
        t_w8a16 = bench(lambda: run_opt("w8a16_pack"))
        t_w8a8 = bench(lambda: run_opt("w8a8_int8"))

        print(
            f"{label:18s} {f'({M},{K},{N})':18s} | "
            f"{t_bf16:6.2f}ms | {t_stock:6.2f}ms | {t_w8a16:7.2f}ms | {t_w8a8:7.2f}ms | "
            f"{t_stock/t_w8a8:6.2f}x (W8A8)  | {t_bf16/t_w8a8:6.2f}x"
        )


if __name__ == "__main__":
    main()
