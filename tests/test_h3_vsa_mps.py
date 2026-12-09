"""Microbenchmark & parity verification for Metal 4.1 Block-Sparse VSA (MiniMax-H3)."""

import math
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

from toolkit.extension import get_all_extensions


def main():
    torch.mps.set_per_process_memory_fraction(0.65)
    get_all_extensions()

    from extensions_built_in.diffusion_models.minimax_h3.src import vsa as h3_vsa
    from _patches.h3_vsa_mps import _native_mod as vsa_mod_fn, mps_block_sparse_attn
    from _patches.attention_mps import _native_mod as fa_mod_fn

    assert h3_vsa.vsa_is_available(), "vsa_is_available() should be True on M5 MPS!"
    vmod = vsa_mod_fn()
    fmod = fa_mod_fn()

    # 1. End-to-end vsa_attention() parity check (including pooling, topk, compression gate, untiling!)
    device = torch.device("mps")
    B, H, D = 1, 8, 128
    num_text, num_audio = 95, 70
    video_grid = (5, 8, 8)  # 320 video tokens (partial tiles in t=5 -> 4+1!)
    seq_len = num_text + num_audio + 5 * 8 * 8
    g = torch.Generator().manual_seed(7)
    q = torch.randn(B, seq_len, H, D, generator=g, dtype=torch.bfloat16)
    k = torch.randn(B, seq_len, H, D, generator=g, dtype=torch.bfloat16)
    v = torch.randn(B, seq_len, H, D, generator=g, dtype=torch.bfloat16)
    gate = torch.randn(B, seq_len, H, D, generator=g, dtype=torch.bfloat16)
    do = torch.randn(B, seq_len, H, D, generator=g, dtype=torch.bfloat16)
    tags = torch.zeros(B, seq_len, dtype=torch.long)

    # CPU FP32 masked-dense reference of vsa_attention
    ctx_cpu = h3_vsa.build_vsa_context(seq_len, num_text, video_grid, tags, sparsity=0.8, device=torch.device("cpu"))
    geom = ctx_cpu.geometry
    n, TILE, s_pad = geom.n_tiles, h3_vsa.TILE, geom.n_tiles * h3_vsa.TILE
    idx = geom.untile_index
    qr, kr, vr, gr = (t.float().requires_grad_(True) for t in (q, k, v, gate))
    def tr(x):
        buf = x.new_zeros(B, s_pad, H, D); buf[:, idx] = x; return buf
    qt, kt, vt, gt = tr(qr), tr(kr), tr(vr), tr(gr)
    sizes = geom.tile_sizes.float()[None]
    pool = lambda x: (x.view(B, n, TILE, H, D).sum(2) / sizes.clamp(min=1.0)[..., None, None]).permute(0, 2, 1, 3)
    scale = D ** -0.5
    scores = torch.matmul(pool(qt), pool(kt).transpose(-2, -1)) * scale
    npre = geom.num_prefix_tiles
    k_vid = h3_vsa.compute_topk(0.8, geom.num_video_tiles)
    mask = torch.zeros(B, H, n, n, dtype=torch.bool)
    top = scores[..., npre:].topk(k_vid, dim=-1).indices + npre
    mask.scatter_(-1, top, True)
    mask[..., :npre] = True
    mask[:, :, :npre, :] = True
    tok_mask = mask.repeat_interleave(TILE, 2).repeat_interleave(TILE, 3) & geom.slot_valid[None, None, None, :]
    att_s = torch.matmul(qt.permute(0, 2, 1, 3), kt.permute(0, 2, 1, 3).transpose(-2, -1)) * scale
    att_s = att_s.masked_fill(~tok_mask, float("-inf"))
    o_fine = torch.matmul(torch.softmax(att_s, dim=-1), vt.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    oc = torch.matmul(torch.softmax(scores, dim=-1), pool(vt)).permute(0, 2, 1, 3)
    o_ref = (o_fine.view(B, n, TILE, H, D) + oc.unsqueeze(2) * gt.view(B, n, TILE, H, D)).view(B, s_pad, H, D)[:, idx]
    o_ref.backward(do.float())

    # MPS Metal 4.1 VSA
    ctx_mps = h3_vsa.build_vsa_context(seq_len, num_text, video_grid, tags.to(device), sparsity=0.8, device=device)
    qm, km, vm, gm = (t.to(device).requires_grad_(True) for t in (q, k, v, gate))
    o_mps = h3_vsa.vsa_attention(qm, km, vm, gm, ctx_mps)
    o_mps.backward(do.to(device))
    torch.mps.synchronize()

    print("=== Full vsa_attention() End-to-End Parity (with compression gate + partial tiles) ===")
    for nm, got, ref in (
        ("O", o_mps.detach().cpu(), o_ref.detach()),
        ("dQ", qm.grad.cpu(), qr.grad),
        ("dK", km.grad.cpu(), kr.grad),
        ("dV", vm.grad.cpu(), vr.grad),
        ("dGate", gm.grad.cpu(), gr.grad),
    ):
        cos = F.cosine_similarity(got.float().flatten()[None], ref.float().flatten()[None]).item()
        print(f"  {nm:6s}: cos = {cos:.6f}")
        assert cos > 0.999, f"Parity failed on {nm}: {cos}"

    # 2. Speed benchmark: MiniMax-H3 real head count (H=56, D=128) at 80% sparsity vs Dense Metal 4.1 FlashAttention-2!
    print("\n=== MiniMax-H3 Attention Benchmark (H=56, D=128, bf16, 80% VSA sparsity vs Dense FlashAttn-2) ===")
    H_h3 = 56
    for S, npre in ((4096, 6), (8192, 8), (16384, 8)):
        n_tiles = S // 64
        n_vid = n_tiles - npre
        k_vid = max(1, math.ceil(0.20 * n_vid))
        bm = torch.zeros(1, H_h3, n_tiles, n_tiles, dtype=torch.bool, device=device)
        bm[:, :, :npre, :] = True
        bm[:, :, :, :npre] = True
        # Each video tile attends to k_vid video tiles
        r_idx = torch.randint(npre, n_tiles, (1, H_h3, n_vid, k_vid), device=device)
        bm[:, :, npre:, :].scatter_(-1, r_idx, True)
        sv = torch.ones(1, S, dtype=torch.bool, device=device)

        qb = torch.randn(1, H_h3, S, D, device=device, dtype=torch.bfloat16)
        kb = torch.randn(1, H_h3, S, D, device=device, dtype=torch.bfloat16)
        vb = torch.randn(1, H_h3, S, D, device=device, dtype=torch.bfloat16)
        dob = torch.randn(1, H_h3, S, D, device=device, dtype=torch.bfloat16)
        sc = 1.0 / math.sqrt(D)

        # Warmup + time Dense FlashAttn-2
        o_d, l_d = fmod.flash_attn_fwd_lse(qb, kb, vb, None, sc, False)
        _ = fmod.flash_attn_bwd(qb, kb, vb, o_d, dob, l_d, None, sc, False)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            o_d, l_d = fmod.flash_attn_fwd_lse(qb, kb, vb, None, sc, False)
            _ = fmod.flash_attn_bwd(qb, kb, vb, o_d, dob, l_d, None, sc, False)
        torch.mps.synchronize()
        t_dense = (time.perf_counter() - t0) * 1000 / 3

        # Warmup + time Sparse VSA (including compact_block_map!)
        q2k, q2kn, k2q, k2qn = vmod.compact_block_map(bm)
        o_s, l_s = vmod.vsa_fwd_lse(qb, kb, vb, q2k, q2kn, sv, sc)
        _ = vmod.vsa_bwd(qb, kb, vb, o_s, dob, l_s, q2k, q2kn, k2q, k2qn, sv, sc)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            q2k, q2kn, k2q, k2qn = vmod.compact_block_map(bm)
            o_s, l_s = vmod.vsa_fwd_lse(qb, kb, vb, q2k, q2kn, sv, sc)
            _ = vmod.vsa_bwd(qb, kb, vb, o_s, dob, l_s, q2k, q2kn, k2q, k2qn, sv, sc)
        torch.mps.synchronize()
        t_vsa = (time.perf_counter() - t0) * 1000 / 3
        print(f"  S={S:5d} (n_tiles={n_tiles:3d}, keep={k_vid+npre:3d}/{n_tiles:3d}): Dense FA2={t_dense:7.2f}ms | VSA 80%={t_vsa:7.2f}ms | speedup={t_dense/t_vsa:.2f}x")


if __name__ == "__main__":
    main()
