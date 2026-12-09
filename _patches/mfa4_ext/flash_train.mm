// ============================================================================
// Metal 4.1 MPP FlashAttention-2 (Forward + Backward) for PyTorch MPS (M5+)
//
// Motivation: PyTorch 2.15.0 MPS SDPA has a fast MPP kernel for inference
// (no_grad), but falls back to un-fused MATH SDPA whenever requires_grad=True
// (materializing O(L^2) score/softmax tensors: ~68 ms/layer & 148 GB driver
// RAM on Z-Image 1024^2).
//
// This extension provides a full FlashAttention-2 training pair using
// Metal 4.1 `mpp::tensor_ops::matmul2d` directly on PyTorch's MPSStream:
//   1. flash_attn_fwd_lse(Q, K, V, kpad_opt, scale, causal) -> (O, L)
//   2. flash_attn_bwd(Q, K, V, O, dO, L, kpad_opt, scale, causal) -> (dQ, dK, dV)
//
// Features:
//   - bf16 Q/K/V/O/dO/dQ/dK/dV, fp32 logsumexp L and accumulators
//   - Head dimensions D in {64, 128}
//   - Native GQA (Hq >= Hkv, Hq % Hkv == 0) with zero atomics
//   - Arbitrary ragged Lq, Lk, optional causal masking
//   - Optional boolean key-padding mask kpad [B, Lk] (uint8, 1=keep, 0=mask)
//   - Zero atomics in backward (split preprocess -> dKV -> dQ)
//
// Forward kernel structure adapted from flash41.mm / mtlflashattn (MIT).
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

static const char* kFlashTrainSrc = R"MTL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int DD = @DD@;

// Forward tile geometry (mirrors flash41.mm: BR=32, BC=128, NSG=4)
constant constexpr int BR_F  = 32;
constant constexpr int BC_F  = 128;
constant constexpr int NSG_F = 4;
constant constexpr int RPG_F = BR_F / NSG_F;   // 8 rows / simdgroup
constant constexpr int CCH_F = BC_F / 32;      // 4 chunks of 32 cols

// Backward tile geometry (asymmetric to eliminate register spilling on M5 Ultra):
//   - dKV holds BOTH ctDK and ctDV [BC_KV x DD] fp32: BC_KV=32 keeps them at
//     32+32=64 regs/thread (zero spill, 2x threadgroups on 80 cores) while
//     BR_KV=64 feeds wide K=64 matmul tiles in 8 KB TG memory.
//   - dQ holds only ctDQ [BR_Q x DD] fp32 (32 regs/thread): BR_Q=32, BC_Q=64
//     gives wide KV sweeps with 8 KB TG memory and high residency.
constant constexpr int BR_KV = 64;
constant constexpr int BC_KV = 32;
constant constexpr int BR_Q  = 32;
constant constexpr int BC_Q  = 64;
constant constexpr int NSG_B = 4;

// ----------------------------------------------------------------------------
// 1. Forward: O [B, Hq, Lq, D] (bf16), L [B, Hq, Lq] (fp32 logsumexp)
// ----------------------------------------------------------------------------
kernel void flash_attn_fwd_lse_bf16(
    device bfloat*       Q   [[buffer(0)]],
    device bfloat*       K   [[buffer(1)]],
    device bfloat*       V   [[buffer(2)]],
    device bfloat*       O   [[buffer(3)]],
    device float*        L   [[buffer(4)]],
    const device uchar*  KP  [[buffer(5)]],   // [B, Lk] if has_kpad else dummy
    constant int*        SH  [[buffer(6)]],   // [B, Hq, Hkv, Lq, Lk, causal, has_kpad]
    constant float*      PR  [[buffer(7)]],   // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const int Hq = SH[1], Hkv = SH[2], Lq = SH[3], Lk = SH[4];
    const int causal = SH[5], has_kpad = SH[6];
    const float scale = PR[0];

    const int bh  = int(tgid.y);
    const int b   = bh / Hq;
    const int hq  = bh % Hq;
    const int hkv = hq / (Hq / Hkv);
    const int q0  = int(tgid.x) * BR_F;
    if (q0 >= Lq) return;

    device bfloat* Qp = Q + ulong(bh) * ulong(Lq) * DD;
    device bfloat* Kp = K + ulong(b * Hkv + hkv) * ulong(Lk) * DD;
    device bfloat* Vp = V + ulong(b * Hkv + hkv) * ulong(Lk) * DD;
    const device uchar*  KPb = KP + ulong(b) * ulong(Lk);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_F, BC_F, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_F>> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        BR_F, DD, BC_F, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<NSG_F>> pv_op;

    threadgroup bfloat tgS[BR_F * BC_F];
    threadgroup float  tgCorr[BR_F];
    threadgroup float  tgInvL[BR_F];
    threadgroup int    tgAnyCorr;

    auto mQ = tensor(Qp + ulong(q0) * DD, dextents<int, 2>{DD, min(BR_F, Lq - q0)}, array<int, 2>{1, DD});
    auto tS = tensor(&tgS[0], dextents<int, 2>{BC_F, BR_F}, array<int, 2>{1, BC_F});

    using PvA = __tensor_ops_detail::__remove_addrspace_t<decltype(tS)>;
    using PvB = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;

    auto ctO = pv_op.get_destination_cooperative_tensor<PvA, PvB, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctO.get_capacity(); ++i)
        if (ctO.is_valid_element(i)) ctO[i] = 0.0f;

    const int r0 = int(sgid) * RPG_F;
    float m[RPG_F], l[RPG_F];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RPG_F; ++r) { m[r] = -INFINITY; l[r] = 0.0f; }

    const int shift = Lk - Lq;
    for (int j0 = 0; j0 < Lk; j0 += BC_F) {
        if (causal && j0 > q0 + BR_F - 1 + shift) break;
        if (tid == 0) tgAnyCorr = 0;

        auto mK = tensor(Kp + ulong(j0) * DD, dextents<int, 2>{DD, min(BC_F, Lk - j0)}, array<int, 2>{1, DD});
        qk_op.run(mQ, mK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int r = 0; r < RPG_F; ++r) {
            const int row  = r0 + r;
            const int qrow = q0 + row;
            float sreg[CCH_F];
            float mb = -INFINITY;
            #pragma clang loop unroll(full)
            for (int cc = 0; cc < CCH_F; ++cc) {
                const int j = j0 + cc * 32 + int(lane);
                float s = float(tgS[row * BC_F + cc * 32 + lane]) * scale;
                bool ok = (j < Lk) && (qrow < Lq) && (!causal || j <= qrow + shift);
                if (ok && has_kpad) ok = (KPb[j] != 0);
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
                tgS[row * BC_F + cc * 32 + lane] = bfloat(p);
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
        auto mV = tensor(Vp + ulong(j0) * DD, dextents<int, 2>{DD, min(BC_F, Lk - j0)}, array<int, 2>{1, DD});
        pv_op.run(tS, mV, ctO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* Lb = L + ulong(bh) * ulong(Lq);
    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPG_F; ++r) {
            const int row = r0 + r;
            const int qrow = q0 + row;
            const bool valid_l = (l[r] > 0.0f);
            tgInvL[row] = valid_l ? (1.0f / l[r]) : 0.0f;
            if (qrow < Lq) {
                Lb[qrow] = valid_l ? (m[r] + log(l[r])) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Ob = O + ulong(bh) * ulong(Lq) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctO.get_capacity(); ++i) {
        if (!ctO.is_valid_element(i)) continue;
        auto idx = ctO.get_multidimensional_index(i);
        const int row = int(idx[1]);
        const int r   = q0 + row;
        const int c   = int(idx[0]);
        if (r >= Lq || c >= DD) continue;
        Ob[ulong(r) * DD + c] = bfloat(ctO[i] * tgInvL[row]);
    }
}

// ----------------------------------------------------------------------------
// 2. Backward Preprocess: D[bh, q] = sum_d(float(dO[bh, q, d]) * float(O[bh, q, d]))
// ----------------------------------------------------------------------------
kernel void flash_bwd_preprocess_bf16(
    const device bfloat* O  [[buffer(0)]],
    const device bfloat* dO [[buffer(1)]],
    device float*        D  [[buffer(2)]],
    constant int*        SH [[buffer(3)]],  // [B*Hq, Lq]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]])
{
    const int Lq = SH[1];
    const int q  = int(tgid.x);
    const int bh = int(tgid.y);
    if (q >= Lq) return;

    const ulong base = (ulong(bh) * ulong(Lq) + ulong(q)) * DD;
    float acc = 0.0f;
    for (int d = int(lid); d < DD; d += 128) {
        acc += float(dO[base + d]) * float(O[base + d]);
    }
    float s = simd_sum(acc);
    threadgroup float tg[4];
    if (lane == 0) tg[sgid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        D[ulong(bh) * ulong(Lq) + ulong(q)] = tg[0] + tg[1] + tg[2] + tg[3];
    }
}

// ----------------------------------------------------------------------------
// 3. Backward dK, dV: 1 threadgroup per (kv_block, b, hkv), loops over GQA group
//    Zero atomics, 8 KB TG memory!
// ----------------------------------------------------------------------------
kernel void flash_bwd_dkv_bf16(
    device bfloat*       Q  [[buffer(0)]],
    device bfloat*       K  [[buffer(1)]],
    device bfloat*       V  [[buffer(2)]],
    device bfloat*       dO [[buffer(3)]],
    const device float*  L  [[buffer(4)]],
    const device float*  D  [[buffer(5)]],
    device bfloat*       dK [[buffer(6)]],
    device bfloat*       dV [[buffer(7)]],
    const device uchar*  KP [[buffer(8)]],
    constant int*        SH [[buffer(9)]],   // [B, Hq, Hkv, Lq, Lk, causal, has_kpad]
    constant float*      PR [[buffer(10)]],  // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const int Hq = SH[1], Hkv = SH[2], Lq = SH[3], Lk = SH[4];
    const int causal = SH[5], has_kpad = SH[6];
    const float scale = PR[0];
    const int group = Hq / Hkv;

    const int bhk = int(tgid.y);
    const int b   = bhk / Hkv;
    const int hkv = bhk % Hkv;
    const int j0  = int(tgid.x) * BC_KV;
    if (j0 >= Lk) return;

    const int klen = min(BC_KV, Lk - j0);
    device bfloat* Kp  = K  + ulong(bhk) * ulong(Lk) * DD + ulong(j0) * DD;
    device bfloat* Vp  = V  + ulong(bhk) * ulong(Lk) * DD + ulong(j0) * DD;
    const device uchar*  KPb = KP + ulong(b) * ulong(Lk);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_KV, BC_KV, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_B>> qk_op;

    constexpr auto kv_desc = matmul2d_descriptor(
        BC_KV, DD, BR_KV, true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<kv_desc, execution_simdgroups<NSG_B>> kv_op;

    threadgroup bfloat tgS[BR_KV * BC_KV];   // holds S, then P (4 KB)
    threadgroup bfloat tgDP[BR_KV * BC_KV];  // holds dP, then dS (4 KB)

    auto mK = tensor(Kp, dextents<int, 2>{DD, klen}, array<int, 2>{1, DD});
    auto mV = tensor(Vp, dextents<int, 2>{DD, klen}, array<int, 2>{1, DD});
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

    const int shift = Lk - Lq;
    for (int g = 0; g < group; ++g) {
        const int bh = b * Hq + hkv * group + g;
        device bfloat* Qp  = Q  + ulong(bh) * ulong(Lq) * DD;
        device bfloat* dOp = dO + ulong(bh) * ulong(Lq) * DD;
        const device float*  Lp  = L  + ulong(bh) * ulong(Lq);
        const device float*  Dp  = D  + ulong(bh) * ulong(Lq);

        for (int q0 = 0; q0 < Lq; q0 += BR_KV) {
            if (causal && (q0 + BR_KV - 1 + shift) < j0) continue;
            const int qlen = min(BR_KV, Lq - q0);

            auto mQ  = tensor(Qp  + ulong(q0) * DD, dextents<int, 2>{DD, qlen}, array<int, 2>{1, DD});
            auto mdO = tensor(dOp + ulong(q0) * DD, dextents<int, 2>{DD, qlen}, array<int, 2>{1, DD});

            qk_op.run(mQ,  mK, tS);
            qk_op.run(mdO, mV, tDP);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 128 threads cover BR_KV * BC_KV = 2048 elements (16 elems/thread)
            for (int idx = int(tid); idx < BR_KV * BC_KV; idx += 128) {
                const int r = idx >> 5;
                const int c = idx & 31;
                const int qrow = q0 + r;
                const int kcol = j0 + c;
                bool ok = (qrow < Lq) && (kcol < Lk) && (!causal || kcol <= qrow + shift);
                if (ok && has_kpad) ok = (KPb[kcol] != 0);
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
    }

    device bfloat* dKb = dK + ulong(bhk) * ulong(Lk) * DD + ulong(j0) * DD;
    device bfloat* dVb = dV + ulong(bhk) * ulong(Lk) * DD + ulong(j0) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDK.get_capacity(); ++i) {
        if (!ctDK.is_valid_element(i)) continue;
        auto idx = ctDK.get_multidimensional_index(i);
        const int r = int(idx[1]);
        const int c = int(idx[0]);
        if (r >= klen || c >= DD) continue;
        dKb[ulong(r) * DD + c] = bfloat(ctDK[i]);
        dVb[ulong(r) * DD + c] = bfloat(ctDV[i]);
    }
}

// ----------------------------------------------------------------------------
// 4. Backward dQ: 1 threadgroup per (q_block, b, hq), zero atomics!
// ----------------------------------------------------------------------------
kernel void flash_bwd_dq_bf16(
    device bfloat*       Q  [[buffer(0)]],
    device bfloat*       K  [[buffer(1)]],
    device bfloat*       V  [[buffer(2)]],
    device bfloat*       dO [[buffer(3)]],
    const device float*  L  [[buffer(4)]],
    const device float*  D  [[buffer(5)]],
    device bfloat*       dQ [[buffer(6)]],
    const device uchar*  KP [[buffer(7)]],
    constant int*        SH [[buffer(8)]],   // [B, Hq, Hkv, Lq, Lk, causal, has_kpad]
    constant float*      PR [[buffer(9)]],   // [scale]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const int Hq = SH[1], Hkv = SH[2], Lq = SH[3], Lk = SH[4];
    const int causal = SH[5], has_kpad = SH[6];
    const float scale = PR[0];

    const int bh  = int(tgid.y);
    const int b   = bh / Hq;
    const int hq  = bh % Hq;
    const int hkv = hq / (Hq / Hkv);
    const int q0  = int(tgid.x) * BR_Q;
    if (q0 >= Lq) return;

    const int qlen = min(BR_Q, Lq - q0);
    device bfloat* Qp  = Q  + ulong(bh) * ulong(Lq) * DD + ulong(q0) * DD;
    device bfloat* dOp = dO + ulong(bh) * ulong(Lq) * DD + ulong(q0) * DD;
    device bfloat* Kp  = K  + ulong(b * Hkv + hkv) * ulong(Lk) * DD;
    device bfloat* Vp  = V  + ulong(b * Hkv + hkv) * ulong(Lk) * DD;
    const device float*  Lp  = L  + ulong(bh) * ulong(Lq);
    const device float*  Dp  = D  + ulong(bh) * ulong(Lq);
    const device uchar*  KPb = KP + ulong(b) * ulong(Lk);

    constexpr auto qk_desc = matmul2d_descriptor(
        BR_Q, BC_Q, DD, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG_B>> qk_op;

    constexpr auto dq_desc = matmul2d_descriptor(
        BR_Q, DD, BC_Q, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dq_desc, execution_simdgroups<NSG_B>> dq_op;

    threadgroup bfloat tgS[BR_Q * BC_Q];
    threadgroup bfloat tgDP[BR_Q * BC_Q];

    auto mQ  = tensor(Qp,  dextents<int, 2>{DD, qlen}, array<int, 2>{1, DD});
    auto mdO = tensor(dOp, dextents<int, 2>{DD, qlen}, array<int, 2>{1, DD});
    auto tS  = tensor(&tgS[0],  dextents<int, 2>{BC_Q, BR_Q}, array<int, 2>{1, BC_Q});
    auto tDP = tensor(&tgDP[0], dextents<int, 2>{BC_Q, BR_Q}, array<int, 2>{1, BC_Q});

    using LeftT  = __tensor_ops_detail::__remove_addrspace_t<decltype(tDP)>;
    using RightT = __tensor_ops_detail::__remove_addrspace_t<decltype(mQ)>;

    auto ctDQ = dq_op.get_destination_cooperative_tensor<LeftT, RightT, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDQ.get_capacity(); ++i)
        if (ctDQ.is_valid_element(i)) ctDQ[i] = 0.0f;

    const int shift = Lk - Lq;
    for (int j0 = 0; j0 < Lk; j0 += BC_Q) {
        if (causal && j0 > q0 + BR_Q - 1 + shift) break;
        const int klen = min(BC_Q, Lk - j0);

        auto mK = tensor(Kp + ulong(j0) * DD, dextents<int, 2>{DD, klen}, array<int, 2>{1, DD});
        auto mV = tensor(Vp + ulong(j0) * DD, dextents<int, 2>{DD, klen}, array<int, 2>{1, DD});

        qk_op.run(mQ,  mK, tS);
        qk_op.run(mdO, mV, tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = int(tid); idx < BR_Q * BC_Q; idx += 128) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const int qrow = q0 + r;
            const int kcol = j0 + c;
            bool ok = (qrow < Lq) && (kcol < Lk) && (!causal || kcol <= qrow + shift);
            if (ok && has_kpad) ok = (KPb[kcol] != 0);
            if (ok) {
                const float s  = float(tgS[idx]) * scale;
                const float p  = exp(s - Lp[qrow]);
                const float dp = float(tgDP[idx]);
                tgDP[idx] = bfloat(p * (dp - Dp[qrow]) * scale);
            } else {
                tgDP[idx] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dq_op.run(tDP, mK, ctDQ);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dQb = dQ + ulong(bh) * ulong(Lq) * DD + ulong(q0) * DD;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ctDQ.get_capacity(); ++i) {
        if (!ctDQ.is_valid_element(i)) continue;
        auto idx = ctDQ.get_multidimensional_index(i);
        const int r = int(idx[1]);
        const int c = int(idx[0]);
        if (r >= qlen || c >= DD) continue;
        dQb[ulong(r) * DD + c] = bfloat(ctDQ[i]);
    }
}
)MTL";

struct Pipelines {
  id<MTLComputePipelineState> fwd;
  id<MTLComputePipelineState> pre;
  id<MTLComputePipelineState> dkv;
  id<MTLComputePipelineState> dq;
};

static std::map<int, Pipelines> g_pipes;

static Pipelines get_pipelines(int D) {
  auto it = g_pipes.find(D);
  if (it != g_pipes.end()) return it->second;

  std::string src(kFlashTrainSrc);
  const std::string tok = "@DD@";
  const std::string rep = std::to_string(D);
  size_t pos = 0;
  while ((pos = src.find(tok, pos)) != std::string::npos) {
    src.replace(pos, tok.size(), rep);
    pos += rep.size();
  }

  id<MTLDevice> dev = MPSDevice::getInstance()->device();
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.languageVersion = MTLLanguageVersion4_1;
  NSError* err = nil;
  NSString* nssrc = [NSString stringWithUTF8String:src.c_str()];
  id<MTLLibrary> lib = [dev newLibraryWithSource:nssrc options:opts error:&err];
  TORCH_CHECK(lib != nil, "Metal 4.1 flash_train compile failed: ",
              err ? [[err localizedDescription] UTF8String] : "unknown");

  auto make_pso = [&](NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    TORCH_CHECK(fn != nil, "Missing Metal function: ", [name UTF8String]);
    NSError* perr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
    TORCH_CHECK(pso != nil, "Pipeline build failed for ", [name UTF8String], ": ",
                perr ? [[perr localizedDescription] UTF8String] : "unknown");
    return pso;
  };

  Pipelines p{
      make_pso(@"flash_attn_fwd_lse_bf16"),
      make_pso(@"flash_bwd_preprocess_bf16"),
      make_pso(@"flash_bwd_dkv_bf16"),
      make_pso(@"flash_bwd_dq_bf16"),
  };
  g_pipes[D] = p;
  return p;
}

static inline id<MTLBuffer> mtl_buf(const torch::Tensor& t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}
static inline NSUInteger mtl_off(const torch::Tensor& t) {
  return (NSUInteger)(t.storage_offset() * t.element_size());
}

std::vector<torch::Tensor> flash_attn_fwd_lse(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    c10::optional<torch::Tensor> kpad_opt, double scale, bool causal)
{
  TORCH_CHECK(Q.is_mps() && K.is_mps() && V.is_mps(), "Q/K/V must be on MPS");
  TORCH_CHECK(Q.scalar_type() == torch::kBFloat16 &&
              K.scalar_type() == torch::kBFloat16 &&
              V.scalar_type() == torch::kBFloat16, "Q/K/V must be bfloat16");
  TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "Q/K/V must be 4D [B,H,L,D]");

  Q = Q.contiguous();
  K = K.contiguous();
  V = V.contiguous();

  const int B   = (int)Q.size(0);
  const int Hq  = (int)Q.size(1);
  const int Lq  = (int)Q.size(2);
  const int D   = (int)Q.size(3);
  const int Hkv = (int)K.size(1);
  const int Lk  = (int)K.size(2);

  TORCH_CHECK(D == 64 || D == 128, "Only head_dim 64 and 128 supported, got ", D);
  TORCH_CHECK(Hq % Hkv == 0, "Hq must be a multiple of Hkv");
  TORCH_CHECK(K.size(0) == B && V.size(0) == B && V.size(1) == Hkv &&
              V.size(2) == Lk && K.size(3) == D && V.size(3) == D,
              "K/V shape mismatch");

  const bool has_kpad = kpad_opt.has_value();
  torch::Tensor kpad = has_kpad
      ? kpad_opt.value().to(torch::kUInt8).contiguous()
      : torch::ones({1}, Q.options().dtype(torch::kUInt8));
  if (has_kpad) {
    TORCH_CHECK(kpad.is_mps() && kpad.numel() == (int64_t)B * Lk,
                "kpad must have B*Lk elements on MPS");
  }

  auto O = torch::empty_like(Q);
  auto L = torch::empty({B, Hq, Lq}, Q.options().dtype(torch::kFloat));

  Pipelines p = get_pipelines(D);
  MPSStream* stream = getCurrentMPSStream();

  std::array<int, 7> sh = {B, Hq, Hkv, Lq, Lk, causal ? 1 : 0, has_kpad ? 1 : 0};
  float pr = (float)scale;

  id<MTLBuffer> qB = mtl_buf(Q), kB = mtl_buf(K), vB = mtl_buf(V);
  id<MTLBuffer> oB = mtl_buf(O), lB = mtl_buf(L), kpB = mtl_buf(kpad);
  NSUInteger qO = mtl_off(Q), kO = mtl_off(K), vO = mtl_off(V);
  NSUInteger oO = mtl_off(O), lO = mtl_off(L), kpO = mtl_off(kpad);

  const NSUInteger ntg_x = (NSUInteger)((Lq + 31) / 32);
  const NSUInteger ntg_y = (NSUInteger)(B * Hq);

  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.fwd];
      [enc setBuffer:qB  offset:qO  atIndex:0];
      [enc setBuffer:kB  offset:kO  atIndex:1];
      [enc setBuffer:vB  offset:vO  atIndex:2];
      [enc setBuffer:oB  offset:oO  atIndex:3];
      [enc setBuffer:lB  offset:lO  atIndex:4];
      [enc setBuffer:kpB offset:kpO atIndex:5];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:6];
      [enc setBytes:&pr length:sizeof(pr) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(ntg_x, ntg_y, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });

  return {O, L};
}

std::vector<torch::Tensor> flash_attn_bwd(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor O, torch::Tensor dO, torch::Tensor L,
    c10::optional<torch::Tensor> kpad_opt, double scale, bool causal)
{
  Q  = Q.contiguous();
  K  = K.contiguous();
  V  = V.contiguous();
  O  = O.contiguous();
  dO = dO.contiguous();
  L  = L.contiguous();

  const int B   = (int)Q.size(0);
  const int Hq  = (int)Q.size(1);
  const int Lq  = (int)Q.size(2);
  const int D   = (int)Q.size(3);
  const int Hkv = (int)K.size(1);
  const int Lk  = (int)K.size(2);

  const bool has_kpad = kpad_opt.has_value();
  torch::Tensor kpad = has_kpad
      ? kpad_opt.value().to(torch::kUInt8).contiguous()
      : torch::ones({1}, Q.options().dtype(torch::kUInt8));

  auto D_vec = torch::empty({B, Hq, Lq}, Q.options().dtype(torch::kFloat));
  auto dQ = torch::empty_like(Q);
  auto dK = torch::empty_like(K);
  auto dV = torch::empty_like(V);

  Pipelines p = get_pipelines(D);
  MPSStream* stream = getCurrentMPSStream();

  std::array<int, 2> sh_pre = {B * Hq, Lq};
  std::array<int, 7> sh = {B, Hq, Hkv, Lq, Lk, causal ? 1 : 0, has_kpad ? 1 : 0};
  float pr = (float)scale;

  id<MTLBuffer> qB = mtl_buf(Q), kB = mtl_buf(K), vB = mtl_buf(V);
  id<MTLBuffer> oB = mtl_buf(O), doB = mtl_buf(dO), lB = mtl_buf(L), dvB = mtl_buf(D_vec);
  id<MTLBuffer> dqB = mtl_buf(dQ), dkB = mtl_buf(dK), dvalB = mtl_buf(dV), kpB = mtl_buf(kpad);
  NSUInteger qO = mtl_off(Q), kO = mtl_off(K), vO = mtl_off(V);
  NSUInteger oO = mtl_off(O), doO = mtl_off(dO), lO = mtl_off(L), dvO = mtl_off(D_vec);
  NSUInteger dqO = mtl_off(dQ), dkO = mtl_off(dK), dvalO = mtl_off(dV), kpO = mtl_off(kpad);

  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();

      // 1. Preprocess D = rowsum(dO * O)
      [enc setComputePipelineState:p.pre];
      [enc setBuffer:oB  offset:oO  atIndex:0];
      [enc setBuffer:doB offset:doO atIndex:1];
      [enc setBuffer:dvB offset:dvO atIndex:2];
      [enc setBytes:sh_pre.data() length:sizeof(sh_pre) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)Lq, (NSUInteger)(B * Hq), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // 2. dK, dV (grid over KV blocks x B*Hkv)
      [enc setComputePipelineState:p.dkv];
      [enc setBuffer:qB    offset:qO    atIndex:0];
      [enc setBuffer:kB    offset:kO    atIndex:1];
      [enc setBuffer:vB    offset:vO    atIndex:2];
      [enc setBuffer:doB   offset:doO   atIndex:3];
      [enc setBuffer:lB    offset:lO    atIndex:4];
      [enc setBuffer:dvB   offset:dvO   atIndex:5];
      [enc setBuffer:dkB   offset:dkO   atIndex:6];
      [enc setBuffer:dvalB offset:dvalO atIndex:7];
      [enc setBuffer:kpB   offset:kpO   atIndex:8];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:9];
      [enc setBytes:&pr length:sizeof(pr) atIndex:10];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lk + 31) / 32), (NSUInteger)(B * Hkv), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      // 3. dQ (grid over Q blocks x B*Hq)
      [enc setComputePipelineState:p.dq];
      [enc setBuffer:qB  offset:qO  atIndex:0];
      [enc setBuffer:kB  offset:kO  atIndex:1];
      [enc setBuffer:vB  offset:vO  atIndex:2];
      [enc setBuffer:doB offset:doO atIndex:3];
      [enc setBuffer:lB  offset:lO  atIndex:4];
      [enc setBuffer:dvB offset:dvO atIndex:5];
      [enc setBuffer:dqB offset:dqO atIndex:6];
      [enc setBuffer:kpB offset:kpO atIndex:7];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:8];
      [enc setBytes:&pr length:sizeof(pr) atIndex:9];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lq + 31) / 32), (NSUInteger)(B * Hq), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });

  return {dQ, dK, dV};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("flash_attn_fwd_lse", &flash_attn_fwd_lse,
        "Metal 4.1 FlashAttention-2 forward returning (O, L)",
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"),
        pybind11::arg("kpad") = c10::optional<torch::Tensor>(),
        pybind11::arg("scale") = 0.0,
        pybind11::arg("causal") = false);
  m.def("flash_attn_bwd", &flash_attn_bwd,
        "Metal 4.1 FlashAttention-2 backward returning (dQ, dK, dV)",
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"),
        pybind11::arg("O"), pybind11::arg("dO"), pybind11::arg("L"),
        pybind11::arg("kpad") = c10::optional<torch::Tensor>(),
        pybind11::arg("scale") = 0.0,
        pybind11::arg("causal") = false);
}
