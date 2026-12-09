// ============================================================================
// Metal 4.1 MPP Block-Sparse VSA Attention (Forward + Backward) for MiniMax-H3
//
// Native Apple Silicon replacement for FastVideo's Triton block-sparse kernels
// (`aitk_h3_vsa::block_sparse_attn_triton` + `block_sparse_attn_backward_triton`)
// and PyTorch FlexAttention on MPS (where Triton/Inductor are unavailable).
//
// Matches MiniMax-H3 / FastH3 VSA 64-token tile geometry 1-to-1:
//   - Q, K, V, O, dO, dQ, dK, dV: [B, H, S_pad, D] bf16 (S_pad = n_tiles * 64)
//   - block_map: [B, H, n_tiles, n_tiles] bool/uint8
//   - slot_valid: [B, S_pad] bool/uint8 (1 = live token, 0 = padded slot)
//   - Supports BOTH uniform batches (variable_block_sizes) and padded batches!
//   - Zero atomics in compact_map, forward, AND backward (asymmetric zero-spill
//     tiles: fwd 32x64, bwd dKV 32x64, bwd dQ 32x64, 8 KB TG memory).
// ============================================================================

#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <array>
#include <map>
#include <string>
#include <vector>

using namespace at::mps;

static const char* kVsaTrainSrc = R"MTL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int DD = @DD@;
constant constexpr int TILE = 64;

// Zero-spill tile geometry matching 64-token VSA tiles 1-to-1:
//   - Forward: BR_F=32 (2 TGs/Q-tile), BC_F=64 (1 KV-tile), NSG=4, 4 KB TG mem
//   - Bwd dKV: BC_KV=32 (2 TGs/KV-tile, 64 regs/thr zero-spill), BR_KV=64 (1 Q-tile), 8 KB TG mem
//   - Bwd dQ : BR_Q=32  (2 TGs/Q-tile, 32 regs/thr zero-spill), BC_Q=64 (1 KV-tile), 8 KB TG mem
constant constexpr int BR_F  = 32;
constant constexpr int BC_F  = 64;
constant constexpr int NSG_F = 4;
constant constexpr int RPG_F = BR_F / NSG_F;   // 8 rows / simdgroup
constant constexpr int CCH_F = BC_F / 32;      // 2 chunks of 32 cols

constant constexpr int BR_KV = 64;
constant constexpr int BC_KV = 32;
constant constexpr int BR_Q  = 32;
constant constexpr int BC_Q  = 64;
constant constexpr int NSG_B = 4;

// ----------------------------------------------------------------------------
// 0. Compact bool block_map [BH, N, N] -> q2k_idx/q2k_num & k2q_idx/k2q_num
//    Zero atomics: grid = (N, BH, 2): z=0 builds q2k (row scan), z=1 builds k2q (col scan)
// ----------------------------------------------------------------------------
kernel void vsa_compact_map(
    const device uchar* BM     [[buffer(0)]],  // [BH, N, N]
    device int*         Q2K    [[buffer(1)]],  // [BH, N, N]
    device int*         Q2KN   [[buffer(2)]],  // [BH, N]
    device int*         K2Q    [[buffer(3)]],  // [BH, N, N]
    device int*         K2QN   [[buffer(4)]],  // [BH, N]
    constant int*       SH     [[buffer(5)]],  // [BH, N]
    uint3 gid [[thread_position_in_grid]])
{
    const int BH = SH[0], N = SH[1];
    const int t  = int(gid.x);
    const int bh = int(gid.y);
    const int dir = int(gid.z);
    if (t >= N || bh >= BH) return;

    const ulong bm_bh = ulong(bh) * ulong(N) * ulong(N);
    const ulong idx_base = (ulong(bh) * ulong(N) + ulong(t)) * ulong(N);
    const ulong num_off  = ulong(bh) * ulong(N) + ulong(t);

    int cnt = 0;
    if (dir == 0) {
        // Row t of BM[bh]: which kv tiles j are active for q tile t
        const device uchar* row = BM + bm_bh + ulong(t) * ulong(N);
        device int* out = Q2K + idx_base;
        for (int j = 0; j < N; ++j) {
            if (row[j] != 0) {
                out[cnt++] = j;
            }
        }
        Q2KN[num_off] = cnt;
    } else {
        // Col t of BM[bh]: which q tiles i attend to kv tile t
        const device uchar* base = BM + bm_bh + ulong(t);
        device int* out = K2Q + idx_base;
        for (int i = 0; i < N; ++i) {
            if (base[ulong(i) * ulong(N)] != 0) {
                out[cnt++] = i;
            }
        }
        K2QN[num_off] = cnt;
    }
}

// ----------------------------------------------------------------------------
// 1. Block-Sparse VSA Forward: O [B, H, S_pad, D] bf16, L [B, H, S_pad] fp32
// ----------------------------------------------------------------------------
kernel void vsa_fwd_lse_bf16(
    device bfloat*       Q     [[buffer(0)]],
    device bfloat*       K     [[buffer(1)]],
    device bfloat*       V     [[buffer(2)]],
    device bfloat*       O     [[buffer(3)]],
    device float*        L     [[buffer(4)]],
    const device int*    Q2K   [[buffer(5)]],  // [B*H, N, N]
    const device int*    Q2KN  [[buffer(6)]],  // [B*H, N]
    const device uchar*  SV    [[buffer(7)]],  // [B, S_pad]
    constant int*        SH    [[buffer(8)]],  // [B, H, S_pad, N]
    constant float*      PR    [[buffer(9)]],  // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const int H = SH[1], S = SH[2], N = SH[3];
    const float scale = PR[0];

    const int bh = int(tgid.y);
    const int b  = bh / H;
    const int q0 = int(tgid.x) * BR_F;
    if (q0 >= S) return;

    const int q_tile = q0 >> 6;  // q0 / 64
    const int n_kv   = Q2KN[ulong(bh) * ulong(N) + ulong(q_tile)];
    const device int* kv_list = Q2K + (ulong(bh) * ulong(N) + ulong(q_tile)) * ulong(N);

    device bfloat* Qp = Q + ulong(bh) * ulong(S) * DD + ulong(q0) * DD;
    device bfloat* Kp = K + ulong(bh) * ulong(S) * DD;
    device bfloat* Vp = V + ulong(bh) * ulong(S) * DD;
    const device uchar* SVb = SV + ulong(b) * ulong(S);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_F, BC_F, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_F>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        BR_F, DD, BC_F, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<NSG_F>> pv_op;

    threadgroup bfloat tgS[BR_F * BC_F];  // 4 KB
    threadgroup float  tgCorr[BR_F];
    threadgroup float  tgInvL[BR_F];
    threadgroup int    tgAnyCorr;

    auto mQ = tensor(Qp, dextents<int, 2>{DD, BR_F}, array<int, 2>{1, DD});
    auto tS = tensor(&tgS[0], dextents<int, 2>{BC_F, BR_F}, array<int, 2>{1, BC_F});

    using LeftPV  = __tensor_ops_detail::__remove_addrspace_t<decltype(tS)>;
    using RightPV = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    auto ctO = pv_op.get_destination_cooperative_tensor<LeftPV, RightPV, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctO.get_capacity(); ++i) {
        if (ctO.is_valid_element(i)) ctO[i] = 0.0f;
    }

    float m[RPG_F], l[RPG_F];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPG_F; ++r) { m[r] = -INFINITY; l[r] = 0.0f; }
    const int r0 = int(sgid) * RPG_F;

    for (int ti = 0; ti < n_kv; ++ti) {
        const int kv_tile = kv_list[ti];
        const int j0 = kv_tile * TILE;

        auto mK = tensor(Kp + ulong(j0) * DD, dextents<int, 2>{DD, BC_F}, array<int, 2>{1, DD});
        qk_op.run(mQ, mK, tS);
        if (tid == 0) tgAnyCorr = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int r = 0; r < RPG_F; ++r) {
            const int row = r0 + r;
            float mb = -INFINITY;
            float sreg[CCH_F];
            #pragma clang loop unroll(full)
            for (int cc = 0; cc < CCH_F; ++cc) {
                const int c = cc * 32 + int(lane);
                const int kcol = j0 + c;
                float s = float(tgS[row * BC_F + c]) * scale;
                bool ok = (SVb[kcol] != 0);
                s = ok ? s : -INFINITY;
                sreg[cc] = s;
                mb = max(mb, simd_max(s));
            }
            const float mn = max(m[r], mb);
            const float c  = (mn == -INFINITY) ? 1.0f : exp(m[r] - mn);
            float lsum = 0.0f;
            #pragma clang loop unroll(full)
            for (int cc = 0; cc < CCH_F; ++cc) {
                const float p = (mn == -INFINITY) ? 0.0f : exp(sreg[cc] - mn);
                tgS[row * BC_F + cc * 32 + int(lane)] = bfloat(p);
                lsum += simd_sum(p);
            }
            l[r] = l[r] * c + lsum;
            m[r] = mn;
            tgCorr[row] = c;
            if (c != 1.0f) tgAnyCorr = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tgAnyCorr != 0) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < ctO.get_capacity(); ++i) {
                if (!ctO.is_valid_element(i)) continue;
                auto idx = ctO.get_multidimensional_index(i);
                ctO[i] *= tgCorr[int(idx[1])];
            }
        }
        auto mV = tensor(Vp + ulong(j0) * DD, dextents<int, 2>{DD, BC_F}, array<int, 2>{1, DD});
        pv_op.run(tS, mV, ctO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Lb = L + ulong(bh) * ulong(S);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPG_F; ++r) {
            const int row  = r0 + r;
            const int qrow = q0 + row;
            const bool valid_l = (l[r] > 0.0f);
            tgInvL[row] = valid_l ? (1.0f / l[r]) : 0.0f;
            Lb[qrow] = valid_l ? (m[r] + log(l[r])) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Ob = O + ulong(bh) * ulong(S) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctO.get_capacity(); ++i) {
        if (!ctO.is_valid_element(i)) continue;
        auto idx = ctO.get_multidimensional_index(i);
        const int row = int(idx[1]);
        const int r   = q0 + row;
        const int c   = int(idx[0]);
        if (c >= DD) continue;
        Ob[ulong(r) * DD + c] = bfloat(ctO[i] * tgInvL[row]);
    }
}

// ----------------------------------------------------------------------------
// 2. Backward Preprocess: D[bh, q] = sum_d(dO * O)
// ----------------------------------------------------------------------------
kernel void vsa_bwd_preprocess_bf16(
    const device bfloat* O  [[buffer(0)]],
    const device bfloat* dO [[buffer(1)]],
    device float*        D  [[buffer(2)]],
    constant int*        SH [[buffer(3)]],  // [BH, S]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const int S  = SH[1];
    const int q  = int(tgid.x);
    const int bh = int(tgid.y);
    if (q >= S) return;

    const ulong base = (ulong(bh) * ulong(S) + ulong(q)) * DD;
    float acc = 0.0f;
    for (int d = int(lid); d < DD; d += 128) {
        acc += float(dO[base + d]) * float(O[base + d]);
    }
    float s = simd_sum(acc);
    threadgroup float tg[4];
    if (lane == 0) tg[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        D[ulong(bh) * ulong(S) + ulong(q)] = tg[0] + tg[1] + tg[2] + tg[3];
    }
}

// ----------------------------------------------------------------------------
// 3. Block-Sparse VSA Backward dK, dV (zero atomics, zero spill, 8 KB TG mem)
//    2 TGs per 64-token KV tile (BC_KV=32), sparse loop over k2q_idx (BR_KV=64)
// ----------------------------------------------------------------------------
kernel void vsa_bwd_dkv_bf16(
    device bfloat*       Q     [[buffer(0)]],
    device bfloat*       K     [[buffer(1)]],
    device bfloat*       V     [[buffer(2)]],
    device bfloat*       dO    [[buffer(3)]],
    const device float*  L     [[buffer(4)]],
    const device float*  D     [[buffer(5)]],
    device bfloat*       dK    [[buffer(6)]],
    device bfloat*       dV    [[buffer(7)]],
    const device int*    K2Q   [[buffer(8)]],  // [BH, N, N]
    const device int*    K2QN  [[buffer(9)]],  // [BH, N]
    const device uchar*  SV    [[buffer(10)]], // [B, S]
    constant int*        SH    [[buffer(11)]], // [B, H, S, N]
    constant float*      PR    [[buffer(12)]], // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const int H = SH[1], S = SH[2], N = SH[3];
    const float scale = PR[0];

    const int bh = int(tgid.y);
    const int b  = bh / H;
    const int j0 = int(tgid.x) * BC_KV;
    if (j0 >= S) return;

    const int kv_tile = j0 >> 6;  // j0 / 64
    const int n_q     = K2QN[ulong(bh) * ulong(N) + ulong(kv_tile)];
    const device int* q_list = K2Q + (ulong(bh) * ulong(N) + ulong(kv_tile)) * ulong(N);

    device bfloat* Qp  = Q  + ulong(bh) * ulong(S) * DD;
    device bfloat* dOp = dO + ulong(bh) * ulong(S) * DD;
    device bfloat* Kp  = K  + ulong(bh) * ulong(S) * DD + ulong(j0) * DD;
    device bfloat* Vp  = V  + ulong(bh) * ulong(S) * DD + ulong(j0) * DD;
    const device float*  Lp  = L  + ulong(bh) * ulong(S);
    const device float*  Dp  = D  + ulong(bh) * ulong(S);
    const device uchar*  SVb = SV + ulong(b)  * ulong(S);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_KV, BC_KV, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_B>> qk_op;

    constexpr auto kv_desc = matmul2d_descriptor(
        BC_KV, DD, BR_KV, true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kv_desc, execution_simdgroups<NSG_B>> kv_op;

    threadgroup bfloat tgS[BR_KV * BC_KV];   // 4 KB
    threadgroup bfloat tgDP[BR_KV * BC_KV];  // 4 KB

    auto mK  = tensor(Kp, dextents<int, 2>{DD, BC_KV}, array<int, 2>{1, DD});
    auto mV  = tensor(Vp, dextents<int, 2>{DD, BC_KV}, array<int, 2>{1, DD});
    auto tS  = tensor(&tgS[0],  dextents<int, 2>{BC_KV, BR_KV}, array<int, 2>{1, BC_KV});
    auto tDP = tensor(&tgDP[0], dextents<int, 2>{BC_KV, BR_KV}, array<int, 2>{1, BC_KV});

    using LeftT  = __tensor_ops_detail::__remove_addrspace_t<decltype(tS)>;
    using RightT = __tensor_ops_detail::__remove_addrspace_t<decltype(mK)>;
    auto ctDK = kv_op.get_destination_cooperative_tensor<LeftT, RightT, float>();
    auto ctDV = kv_op.get_destination_cooperative_tensor<LeftT, RightT, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDK.get_capacity(); ++i) {
        if (ctDK.is_valid_element(i)) ctDK[i] = 0.0f;
        if (ctDV.is_valid_element(i)) ctDV[i] = 0.0f;
    }

    for (int ti = 0; ti < n_q; ++ti) {
        const int q_tile = q_list[ti];
        const int q0 = q_tile * TILE;

        auto mQ  = tensor(Qp  + ulong(q0) * DD, dextents<int, 2>{DD, BR_KV}, array<int, 2>{1, DD});
        auto mdO = tensor(dOp + ulong(q0) * DD, dextents<int, 2>{DD, BR_KV}, array<int, 2>{1, DD});

        qk_op.run(mQ,  mK, tS);
        qk_op.run(mdO, mV, tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < BR_KV * BC_KV; idx += 128) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int qrow = q0 + r;
            const int kcol = j0 + c;
            const bool ok = (SVb[kcol] != 0) && (SVb[qrow] != 0);
            if (ok) {
                const float s  = float(tgS[idx]) * scale;
                const float p  = exp(s - Lp[qrow]);
                const float dp = float(tgDP[idx]);
                const float ds = p * (dp - Dp[qrow]) * scale;
                tgS[idx]  = bfloat(p);
                tgDP[idx] = bfloat(ds);
            } else {
                tgS[idx]  = bfloat(0.0f);
                tgDP[idx] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        kv_op.run(tS,  mdO, ctDV);
        kv_op.run(tDP, mQ,  ctDK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dKb = dK + ulong(bh) * ulong(S) * DD + ulong(j0) * DD;
    device bfloat* dVb = dV + ulong(bh) * ulong(S) * DD + ulong(j0) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDK.get_capacity(); ++i) {
        if (!ctDK.is_valid_element(i)) continue;
        auto idx = ctDK.get_multidimensional_index(i);
        const int r = int(idx[1]);
        const int c = int(idx[0]);
        if (c >= DD) continue;
        dKb[ulong(r) * DD + c] = bfloat(ctDK[i]);
        dVb[ulong(r) * DD + c] = bfloat(ctDV[i]);
    }
}

// ----------------------------------------------------------------------------
// 4. Block-Sparse VSA Backward dQ (zero atomics, zero spill, 8 KB TG mem)
//    2 TGs per 64-token Q tile (BR_Q=32), sparse loop over q2k_idx (BC_Q=64)
// ----------------------------------------------------------------------------
kernel void vsa_bwd_dq_bf16(
    device bfloat*       Q     [[buffer(0)]],
    device bfloat*       K     [[buffer(1)]],
    device bfloat*       V     [[buffer(2)]],
    device bfloat*       dO    [[buffer(3)]],
    const device float*  L     [[buffer(4)]],
    const device float*  D     [[buffer(5)]],
    device bfloat*       dQ    [[buffer(6)]],
    const device int*    Q2K   [[buffer(7)]],  // [BH, N, N]
    const device int*    Q2KN  [[buffer(8)]],  // [BH, N]
    const device uchar*  SV    [[buffer(9)]],  // [B, S]
    constant int*        SH    [[buffer(10)]], // [B, H, S, N]
    constant float*      PR    [[buffer(11)]], // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const int H = SH[1], S = SH[2], N = SH[3];
    const float scale = PR[0];

    const int bh = int(tgid.y);
    const int b  = bh / H;
    const int q0 = int(tgid.x) * BR_Q;
    if (q0 >= S) return;

    const int q_tile = q0 >> 6;
    const int n_kv   = Q2KN[ulong(bh) * ulong(N) + ulong(q_tile)];
    const device int* kv_list = Q2K + (ulong(bh) * ulong(N) + ulong(q_tile)) * ulong(N);

    device bfloat* Qp  = Q  + ulong(bh) * ulong(S) * DD + ulong(q0) * DD;
    device bfloat* dOp = dO + ulong(bh) * ulong(S) * DD + ulong(q0) * DD;
    device bfloat* Kp  = K  + ulong(bh) * ulong(S) * DD;
    device bfloat* Vp  = V  + ulong(bh) * ulong(S) * DD;
    const device float* Lp  = L  + ulong(bh) * ulong(S);
    const device float* Dp  = D  + ulong(bh) * ulong(S);
    const device uchar* SVb = SV + ulong(b)  * ulong(S);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_Q, BC_Q, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_B>> qk_op;

    constexpr auto dq_desc = matmul2d_descriptor(
        BR_Q, DD, BC_Q, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dq_desc, execution_simdgroups<NSG_B>> dq_op;

    threadgroup bfloat tgS[BR_Q * BC_Q];   // 4 KB
    threadgroup bfloat tgDP[BR_Q * BC_Q];  // 4 KB

    auto mQ  = tensor(Qp,  dextents<int, 2>{DD, BR_Q}, array<int, 2>{1, DD});
    auto mdO = tensor(dOp, dextents<int, 2>{DD, BR_Q}, array<int, 2>{1, DD});
    auto tS  = tensor(&tgS[0],  dextents<int, 2>{BC_Q, BR_Q}, array<int, 2>{1, BC_Q});
    auto tDP = tensor(&tgDP[0], dextents<int, 2>{BC_Q, BR_Q}, array<int, 2>{1, BC_Q});

    using LeftT  = __tensor_ops_detail::__remove_addrspace_t<decltype(tDP)>;
    using RightT = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;
    auto ctDQ = dq_op.get_destination_cooperative_tensor<LeftT, RightT, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDQ.get_capacity(); ++i) {
        if (ctDQ.is_valid_element(i)) ctDQ[i] = 0.0f;
    }

    for (int ti = 0; ti < n_kv; ++ti) {
        const int kv_tile = kv_list[ti];
        const int j0 = kv_tile * TILE;

        auto mK = tensor(Kp + ulong(j0) * DD, dextents<int, 2>{DD, BC_Q}, array<int, 2>{1, DD});
        auto mV = tensor(Vp + ulong(j0) * DD, dextents<int, 2>{DD, BC_Q}, array<int, 2>{1, DD});

        qk_op.run(mQ,  mK, tS);
        qk_op.run(mdO, mV, tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < BR_Q * BC_Q; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const int qrow = q0 + r;
            const int kcol = j0 + c;
            const bool ok = (SVb[kcol] != 0) && (SVb[qrow] != 0);
            if (ok) {
                const float s  = float(tgS[idx]) * scale;
                const float p  = exp(s - Lp[qrow]);
                const float dp = float(tgDP[idx]);
                const float ds = p * (dp - Dp[qrow]) * scale;
                tgDP[idx] = bfloat(ds);
            } else {
                tgDP[idx] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dq_op.run(tDP, mK, ctDQ);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dQb = dQ + ulong(bh) * ulong(S) * DD + ulong(q0) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDQ.get_capacity(); ++i) {
        if (!ctDQ.is_valid_element(i)) continue;
        auto idx = ctDQ.get_multidimensional_index(i);
        const int r = int(idx[1]);
        const int c = int(idx[0]);
        if (c >= DD) continue;
        dQb[ulong(r) * DD + c] = bfloat(ctDQ[i]);
    }
}
)MTL";

struct VsaPipes {
  id<MTLComputePipelineState> compact_map;
  id<MTLComputePipelineState> fwd;
  id<MTLComputePipelineState> pre;
  id<MTLComputePipelineState> dkv;
  id<MTLComputePipelineState> dq;
};

static std::map<int, VsaPipes> g_vsa_pipes;

static VsaPipes get_vsa_pipes(int D) {
  auto it = g_vsa_pipes.find(D);
  if (it != g_vsa_pipes.end()) return it->second;
  TORCH_CHECK(D == 64 || D == 128, "h3_vsa_ext supports D in {64, 128}, got ", D);

  std::string src(kVsaTrainSrc);
  const std::string token = "@DD@";
  const std::string repl = std::to_string(D);
  for (size_t pos = 0; (pos = src.find(token, pos)) != std::string::npos; pos += repl.size()) {
    src.replace(pos, token.size(), repl);
  }

  id<MTLDevice> dev = MPSDevice::getInstance()->device();
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.languageVersion = MTLLanguageVersion4_0;
  NSError* err = nil;
  NSString* nssrc = [NSString stringWithUTF8String:src.c_str()];
  id<MTLLibrary> lib = [dev newLibraryWithSource:nssrc options:opts error:&err];
  TORCH_CHECK(lib != nil, "h3_vsa Metal compile failed: ",
              err ? [[err localizedDescription] UTF8String] : "unknown");
  auto make_pso = [&](NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    TORCH_CHECK(fn != nil, "Missing Metal fn: ", [name UTF8String]);
    NSError* perr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
    TORCH_CHECK(pso != nil, "PSO failed for ", [name UTF8String]);
    return pso;
  };
  VsaPipes p = {
      make_pso(@"vsa_compact_map"),
      make_pso(@"vsa_fwd_lse_bf16"),
      make_pso(@"vsa_bwd_preprocess_bf16"),
      make_pso(@"vsa_bwd_dkv_bf16"),
      make_pso(@"vsa_bwd_dq_bf16"),
  };
  g_vsa_pipes[D] = p;
  return p;
}

static inline id<MTLBuffer> mtl_buf(const torch::Tensor& t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}
static inline NSUInteger mtl_off(const torch::Tensor& t) {
  return (NSUInteger)(t.storage_offset() * t.element_size());
}

std::vector<torch::Tensor> compact_block_map(torch::Tensor block_map) {
  block_map = block_map.to(torch::kUInt8).contiguous();
  TORCH_CHECK(block_map.is_mps() && block_map.dim() == 4 &&
              block_map.size(2) == block_map.size(3));
  const int B = (int)block_map.size(0);
  const int H = (int)block_map.size(1);
  const int N = (int)block_map.size(2);
  const int BH = B * H;
  auto i32_opts = block_map.options().dtype(torch::kInt32);
  auto q2k  = torch::empty({B, H, N, N}, i32_opts);
  auto q2kn = torch::empty({B, H, N}, i32_opts);
  auto k2q  = torch::empty({B, H, N, N}, i32_opts);
  auto k2qn = torch::empty({B, H, N}, i32_opts);

  VsaPipes p = get_vsa_pipes(128);
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 2> sh = {BH, N};
  id<MTLBuffer> bmB = mtl_buf(block_map), q2kB = mtl_buf(q2k), q2knB = mtl_buf(q2kn);
  id<MTLBuffer> k2qB = mtl_buf(k2q), k2qnB = mtl_buf(k2qn);
  NSUInteger bmO = mtl_off(block_map), q2kO = mtl_off(q2k), q2knO = mtl_off(q2kn);
  NSUInteger k2qO = mtl_off(k2q), k2qnO = mtl_off(k2qn);
  const NSUInteger tg_x = (NSUInteger)std::min(N, 64);
  const NSUInteger tg_y = (NSUInteger)std::min(BH, std::max(1, 256 / (int)tg_x));
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.compact_map];
      [enc setBuffer:bmB   offset:bmO   atIndex:0];
      [enc setBuffer:q2kB  offset:q2kO  atIndex:1];
      [enc setBuffer:q2knB offset:q2knO atIndex:2];
      [enc setBuffer:k2qB  offset:k2qO  atIndex:3];
      [enc setBuffer:k2qnB offset:k2qnO atIndex:4];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:5];
      [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)BH, 2)
          threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    }
  });
  return {q2k, q2kn, k2q, k2qn};
}

std::vector<torch::Tensor> vsa_fwd_lse(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor q2k_idx,
    torch::Tensor q2k_num,
    torch::Tensor slot_valid,
    double scale)
{
  Q = Q.contiguous(); K = K.contiguous(); V = V.contiguous();
  q2k_idx = q2k_idx.to(torch::kInt32).contiguous();
  q2k_num = q2k_num.to(torch::kInt32).contiguous();
  slot_valid = slot_valid.to(torch::kUInt8).contiguous();
  TORCH_CHECK(Q.is_mps() && Q.scalar_type() == torch::kBFloat16 && Q.dim() == 4);
  const int B = (int)Q.size(0), H = (int)Q.size(1), S = (int)Q.size(2), D = (int)Q.size(3);
  TORCH_CHECK(S % 64 == 0 && K.sizes() == Q.sizes() && V.sizes() == Q.sizes());
  const int N = S / 64;
  TORCH_CHECK(slot_valid.size(0) == B && slot_valid.size(1) == S);

  auto O = torch::empty_like(Q);
  auto L = torch::empty({B, H, S}, Q.options().dtype(torch::kFloat32));
  VsaPipes p = get_vsa_pipes(D);
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 4> sh = {B, H, S, N};
  float sc = (float)scale;

  id<MTLBuffer> qB = mtl_buf(Q), kB = mtl_buf(K), vB = mtl_buf(V);
  id<MTLBuffer> oB = mtl_buf(O), lB = mtl_buf(L);
  id<MTLBuffer> idxB = mtl_buf(q2k_idx), numB = mtl_buf(q2k_num), svB = mtl_buf(slot_valid);
  NSUInteger qO = mtl_off(Q), kO = mtl_off(K), vO = mtl_off(V);
  NSUInteger oO = mtl_off(O), lO = mtl_off(L);
  NSUInteger idxO = mtl_off(q2k_idx), numO = mtl_off(q2k_num), svO = mtl_off(slot_valid);

  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.fwd];
      [enc setBuffer:qB   offset:qO   atIndex:0];
      [enc setBuffer:kB   offset:kO   atIndex:1];
      [enc setBuffer:vB   offset:vO   atIndex:2];
      [enc setBuffer:oB   offset:oO   atIndex:3];
      [enc setBuffer:lB   offset:lO   atIndex:4];
      [enc setBuffer:idxB offset:idxO atIndex:5];
      [enc setBuffer:numB offset:numO atIndex:6];
      [enc setBuffer:svB  offset:svO  atIndex:7];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:8];
      [enc setBytes:&sc length:sizeof(sc) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(S / 32), (NSUInteger)(B * H), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return {O, L};
}

std::vector<torch::Tensor> vsa_bwd(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    torch::Tensor O,
    torch::Tensor dO,
    torch::Tensor L,
    torch::Tensor q2k_idx,
    torch::Tensor q2k_num,
    torch::Tensor k2q_idx,
    torch::Tensor k2q_num,
    torch::Tensor slot_valid,
    double scale)
{
  Q = Q.contiguous(); K = K.contiguous(); V = V.contiguous();
  O = O.contiguous(); dO = dO.contiguous(); L = L.contiguous();
  q2k_idx = q2k_idx.to(torch::kInt32).contiguous();
  q2k_num = q2k_num.to(torch::kInt32).contiguous();
  k2q_idx = k2q_idx.to(torch::kInt32).contiguous();
  k2q_num = k2q_num.to(torch::kInt32).contiguous();
  slot_valid = slot_valid.to(torch::kUInt8).contiguous();

  const int B = (int)Q.size(0), H = (int)Q.size(1), S = (int)Q.size(2), D = (int)Q.size(3);
  const int N = S / 64;
  auto dQ = torch::empty_like(Q);
  auto dK = torch::empty_like(K);
  auto dV = torch::empty_like(V);
  auto Delta = torch::empty({B, H, S}, Q.options().dtype(torch::kFloat32));

  VsaPipes p = get_vsa_pipes(D);
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 2> sh_pre = {B * H, S};
  std::array<int, 4> sh = {B, H, S, N};
  float sc = (float)scale;

  id<MTLBuffer> qB = mtl_buf(Q), kB = mtl_buf(K), vB = mtl_buf(V);
  id<MTLBuffer> oB = mtl_buf(O), doB = mtl_buf(dO), lB = mtl_buf(L), delB = mtl_buf(Delta);
  id<MTLBuffer> dqB = mtl_buf(dQ), dkB = mtl_buf(dK), dvB = mtl_buf(dV);
  id<MTLBuffer> q2kB = mtl_buf(q2k_idx), q2knB = mtl_buf(q2k_num);
  id<MTLBuffer> k2qB = mtl_buf(k2q_idx), k2qnB = mtl_buf(k2q_num), svB = mtl_buf(slot_valid);

  NSUInteger qO = mtl_off(Q), kO = mtl_off(K), vO = mtl_off(V);
  NSUInteger oO = mtl_off(O), doO = mtl_off(dO), lO = mtl_off(L), delO = mtl_off(Delta);
  NSUInteger dqO = mtl_off(dQ), dkO = mtl_off(dK), dvO = mtl_off(dV);
  NSUInteger q2kO = mtl_off(q2k_idx), q2knO = mtl_off(q2k_num);
  NSUInteger k2qO = mtl_off(k2q_idx), k2qnO = mtl_off(k2q_num), svO = mtl_off(slot_valid);

  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      // Pass 1: Delta = rowsum(dO * O)
      [enc setComputePipelineState:p.pre];
      [enc setBuffer:oB   offset:oO   atIndex:0];
      [enc setBuffer:doB  offset:doO  atIndex:1];
      [enc setBuffer:delB offset:delO atIndex:2];
      [enc setBytes:sh_pre.data() length:sizeof(sh_pre) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)S, (NSUInteger)(B * H), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Pass 2: dK, dV (2 TGs per 64-token KV tile)
      [enc setComputePipelineState:p.dkv];
      [enc setBuffer:qB    offset:qO    atIndex:0];
      [enc setBuffer:kB    offset:kO    atIndex:1];
      [enc setBuffer:vB    offset:vO    atIndex:2];
      [enc setBuffer:doB   offset:doO   atIndex:3];
      [enc setBuffer:lB    offset:lO    atIndex:4];
      [enc setBuffer:delB  offset:delO  atIndex:5];
      [enc setBuffer:dkB   offset:dkO   atIndex:6];
      [enc setBuffer:dvB   offset:dvO   atIndex:7];
      [enc setBuffer:k2qB  offset:k2qO  atIndex:8];
      [enc setBuffer:k2qnB offset:k2qnO atIndex:9];
      [enc setBuffer:svB   offset:svO   atIndex:10];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:11];
      [enc setBytes:&sc length:sizeof(sc) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(S / 32), (NSUInteger)(B * H), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // Pass 3: dQ (2 TGs per 64-token Q tile)
      [enc setComputePipelineState:p.dq];
      [enc setBuffer:qB    offset:qO    atIndex:0];
      [enc setBuffer:kB    offset:kO    atIndex:1];
      [enc setBuffer:vB    offset:vO    atIndex:2];
      [enc setBuffer:doB   offset:doO   atIndex:3];
      [enc setBuffer:lB    offset:lO    atIndex:4];
      [enc setBuffer:delB  offset:delO  atIndex:5];
      [enc setBuffer:dqB   offset:dqO   atIndex:6];
      [enc setBuffer:q2kB  offset:q2kO  atIndex:7];
      [enc setBuffer:q2knB offset:q2knO atIndex:8];
      [enc setBuffer:svB   offset:svO   atIndex:9];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:10];
      [enc setBytes:&sc length:sizeof(sc) atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(S / 32), (NSUInteger)(B * H), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("compact_block_map", &compact_block_map);
  m.def("vsa_fwd_lse", &vsa_fwd_lse);
  m.def("vsa_bwd", &vsa_bwd);
}
