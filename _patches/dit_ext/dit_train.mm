// ============================================================================
// Reusable Metal Fused DiT Autograd Primitives for PyTorch MPS (Apple Silicon)
//
// Eliminates intermediate FP32 copies and multi-kernel launch overhead across
// Krea 2, Z-Image, LTX-2.5, MiniMax-H3, Wan 2.2, Flux.2/3:
//   1. swiglu_fwd / swiglu_bwd       : y = silu(gate) * up (bf16, fp32 math)
//   2. rmsnorm_fwd / rmsnorm_bwd     : y = rms_norm(x, weight + offset, eps)
//                                      (bf16 in/out, fp32 variance & rstd, dX only
//                                      since base norm weights are frozen in LoRA;
//                                      falls back when weight.requires_grad=True)
//   3. rope2x2_fwd / rope2x2_bwd     : 2x2 matrix RoPE on [B, H, L, D] bf16
//                                      with freqs [B, L, D/2, 2, 2] fp32
// ============================================================================

#include <torch/extension.h>
#include <ATen/mps/MPSStream.h>
#include <ATen/mps/MPSDevice.h>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <array>
#include <string>
#include <vector>

using namespace at::mps;

static const char* kDitTrainSrc = R"MTL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ----------------------------------------------------------------------------
// 1. Fused SwiGLU Forward & Backward: y = (gate * sigmoid(gate)) * up
// ----------------------------------------------------------------------------
kernel void swiglu_fwd_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant ulong&      N    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid) * 4;
    if (i + 3 < N) {
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            float g = float(gate[i + k]);
            float u = float(up[i + k]);
            float s = 1.0f / (1.0f + exp(-g));
            out[i + k] = bfloat((g * s) * u);
        }
    } else {
        for (ulong k = i; k < N; ++k) {
            float g = float(gate[k]);
            float u = float(up[k]);
            float s = 1.0f / (1.0f + exp(-g));
            out[k] = bfloat((g * s) * u);
        }
    }
}

kernel void swiglu_bwd_bf16(
    const device bfloat* dout  [[buffer(0)]],
    const device bfloat* gate  [[buffer(1)]],
    const device bfloat* up    [[buffer(2)]],
    device bfloat*       dgate [[buffer(3)]],
    device bfloat*       dup   [[buffer(4)]],
    constant ulong&      N     [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    ulong i = ulong(gid) * 4;
    if (i + 3 < N) {
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            float dy = float(dout[i + k]);
            float g  = float(gate[i + k]);
            float u  = float(up[i + k]);
            float s  = 1.0f / (1.0f + exp(-g));
            float silu_g = g * s;
            float dsilu  = s * (1.0f + g * (1.0f - s));
            dgate[i + k] = bfloat(dy * u * dsilu);
            dup[i + k]   = bfloat(dy * silu_g);
        }
    } else {
        for (ulong k = i; k < N; ++k) {
            float dy = float(dout[k]);
            float g  = float(gate[k]);
            float u  = float(up[k]);
            float s  = 1.0f / (1.0f + exp(-g));
            float silu_g = g * s;
            float dsilu  = s * (1.0f + g * (1.0f - s));
            dgate[k] = bfloat(dy * u * dsilu);
            dup[k]   = bfloat(dy * silu_g);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused RMSNorm Forward & Backward (bf16 in/out, fp32 variance/rstd)
//    y[r, c] = x[r, c] * rstd[r] * (w[c] + offset)
//    dX[r, c] = rstd[r] * (m[c] - x[r, c] * rstd[r]^2 * mean_c(m[c] * x[r, c]))
//      where m[c] = dOut[r, c] * (w[c] + offset)
// ----------------------------------------------------------------------------
kernel void rmsnorm_fwd_bf16(
    const device bfloat* x      [[buffer(0)]],
    const device float*  w      [[buffer(1)]],   // [D] fp32 (or dummy if has_w=0)
    device bfloat*       y      [[buffer(2)]],
    device float*        rstd   [[buffer(3)]],   // [M] fp32
    constant int*        SH     [[buffer(4)]],   // [M, D, has_w]
    constant float*      PR     [[buffer(5)]],   // [eps, offset]
    uint row   [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const int M = SH[0], D = SH[1], has_w = SH[2];
    if (int(row) >= M) return;
    const float eps = PR[0], offset = PR[1];

    const device bfloat* xr = x + ulong(row) * ulong(D);
    device bfloat*       yr = y + ulong(row) * ulong(D);

    float sum_sq = 0.0f;
    for (int i = int(lid); i < D; i += 256) {
        float v = float(xr[i]);
        sum_sq += v * v;
    }
    float sg_sum = simd_sum(sum_sq);
    threadgroup float tg[8];
    if (lane == 0) tg[sgid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = tg[0] + tg[1] + tg[2] + tg[3] + tg[4] + tg[5] + tg[6] + tg[7];
        float rs = rsqrt(tot / float(D) + eps);
        tg[0] = rs;
        rstd[row] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rs = tg[0];

    if (has_w) {
        for (int i = int(lid); i < D; i += 256) {
            yr[i] = bfloat(float(xr[i]) * rs * (w[i] + offset));
        }
    } else {
        for (int i = int(lid); i < D; i += 256) {
            yr[i] = bfloat(float(xr[i]) * rs);
        }
    }
}

kernel void rmsnorm_bwd_dx_bf16(
    const device bfloat* dout   [[buffer(0)]],
    const device bfloat* x      [[buffer(1)]],
    const device float*  w      [[buffer(2)]],
    const device float*  rstd   [[buffer(3)]],
    device bfloat*       dx     [[buffer(4)]],
    constant int*        SH     [[buffer(5)]],   // [M, D, has_w]
    constant float*      PR     [[buffer(6)]],   // [offset]
    uint row   [[threadgroup_position_in_grid]],
    uint lid   [[thread_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]])
{
    const int M = SH[0], D = SH[1], has_w = SH[2];
    if (int(row) >= M) return;
    const float offset = PR[0];
    const float rs = rstd[row];

    const device bfloat* dr = dout + ulong(row) * ulong(D);
    const device bfloat* xr = x    + ulong(row) * ulong(D);
    device bfloat*      dxr = dx   + ulong(row) * ulong(D);

    float dot = 0.0f;
    if (has_w) {
        for (int i = int(lid); i < D; i += 256) {
            float m = float(dr[i]) * (w[i] + offset);
            dot += m * float(xr[i]);
        }
    } else {
        for (int i = int(lid); i < D; i += 256) {
            dot += float(dr[i]) * float(xr[i]);
        }
    }
    float sg_dot = simd_sum(dot);
    threadgroup float tg[8];
    if (lane == 0) tg[sgid] = sg_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float tot = tg[0] + tg[1] + tg[2] + tg[3] + tg[4] + tg[5] + tg[6] + tg[7];
        tg[0] = (tot / float(D)) * rs * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float coeff = tg[0];

    if (has_w) {
        for (int i = int(lid); i < D; i += 256) {
            float m = float(dr[i]) * (w[i] + offset);
            dxr[i] = bfloat(rs * (m - float(xr[i]) * coeff));
        }
    } else {
        for (int i = int(lid); i < D; i += 256) {
            dxr[i] = bfloat(rs * (float(dr[i]) - float(xr[i]) * coeff));
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Fused 2x2 Matrix RoPE Forward & Backward
//    x: [B, H, L, D] bf16, freqs: [B, L, D/2, 2, 2] fp32
//    Forward:  y0 = f00*x0 + f01*x1;  y1 = f10*x0 + f11*x1
//    Backward: dx0 = f00*dy0 + f10*dy1; dx1 = f01*dy0 + f11*dy1
// ----------------------------------------------------------------------------
kernel void rope2x2_bf16(
    const device bfloat* x     [[buffer(0)]],
    const device float*  freqs [[buffer(1)]],
    device bfloat*       y     [[buffer(2)]],
    constant int*        SH    [[buffer(3)]],  // [B, H, L, D_half, inverse]
    uint3 gid [[thread_position_in_grid]])
{
    const int H = SH[1], L = SH[2], Dh = SH[3], inv = SH[4];
    const int d  = int(gid.x);
    const int l  = int(gid.y);
    const int bh = int(gid.z);
    if (d >= Dh || l >= L) return;
    const int b = bh / H;

    const ulong x_idx = ((ulong(bh) * ulong(L) + ulong(l)) * ulong(Dh) + ulong(d)) * 2;
    const ulong f_idx = ((ulong(b)  * ulong(L) + ulong(l)) * ulong(Dh) + ulong(d)) * 4;

    const float x0 = float(x[x_idx]);
    const float x1 = float(x[x_idx + 1]);
    const float f00 = freqs[f_idx + 0];
    const float f01 = freqs[f_idx + 1];
    const float f10 = freqs[f_idx + 2];
    const float f11 = freqs[f_idx + 3];

    if (!inv) {
        y[x_idx]     = bfloat(f00 * x0 + f01 * x1);
        y[x_idx + 1] = bfloat(f10 * x0 + f11 * x1);
    } else {
        y[x_idx]     = bfloat(f00 * x0 + f10 * x1);
        y[x_idx + 1] = bfloat(f01 * x0 + f11 * x1);
    }
}

// ----------------------------------------------------------------------------
// 4. Metal 4.1 MPP W8A16 ConvRot8 Backward GEMM:
//    D[M, N] = (G[M, K] * S[K]) @ float(W[K, N])
//    - Reads W[K, N] directly as row-major int8 (1 B/weight, ZERO qdata_t copy!)
//    - Scales G[m, k] * S[k] on-the-fly in FP32 -> bfloat (ZERO grad quantization,
//      ZERO intermediate [K, N] bf16 weight dequant buffer!)
//    - 64x64x32 zero-spill MPP bf16 matmul (8 KB TG memory, 32 fp32 regs/thread)
// ----------------------------------------------------------------------------
kernel void w8a16_bwd_dx_bf16(
    const device bfloat* G  [[buffer(0)]],   // [M, K]
    const device char*   W  [[buffer(1)]],   // [K, N] int8 row-major
    const device float*  S  [[buffer(2)]],   // [K] fp32 w_scales
    device bfloat*       D  [[buffer(3)]],   // [M, N]
    constant int*        SH [[buffer(4)]],   // [M, N, K, tiles_n]
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32;
    const int M = SH[0], N = SH[1], K = SH[2];

    // 2D L2-friendly tile swizzle (group 4 tile-rows)
    const int n0 = int(tgid.x) * BN;
    const int m0 = int(tgid.y) * BM;
    if (m0 >= M || n0 >= N) return;

    // 8 KB shared buffer: during K-loop split into sA[64x32] + sB[32x64];
    // during epilogue reused as sC[64x64] for coalesced bounds-checked store.
    threadgroup bfloat tg[BM * BN];
    threadgroup bfloat* sA = tg;
    threadgroup bfloat* sB = tg + BM * BK;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ctC = op.get_destination_cooperative_tensor<
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>,
        float>();
    for (ushort i = 0; i < ctC.get_capacity(); ++i) ctC[i] = 0.0f;

    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool full_k = (k0 + BK <= K);
        // Load sA[64, 32] = G[m0+rm, k0+rk] * S[k0+rk] (128 threads, 16 elems/thread)
        if (full_m && full_k) {
            const int rk = int(tid & 31u);
            const float sc = S[k0 + rk];
            const int r_base = int(tid >> 5) * 16;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
                const int rm = r_base + i;
                sA[rm * BK + rk] = bfloat(float(G[ulong(m0 + rm) * ulong(K) + ulong(k0 + rk)]) * sc);
            }
        } else {
            const int rk = int(tid & 31u);
            const int k = k0 + rk;
            const float sc = (k < K) ? S[k] : 0.0f;
            const int r_base = int(tid >> 5) * 16;
            for (int i = 0; i < 16; ++i) {
                const int rm = r_base + i;
                const int m = m0 + rm;
                sA[rm * BK + rk] = (m < M && k < K)
                    ? bfloat(float(G[ulong(m) * ulong(K) + ulong(k)]) * sc)
                    : bfloat(0.0f);
            }
        }

        // Load sB[32, 64] = bfloat(W[k0+rk, n0+rn]) (128 threads, 16 elems/thread, coalesced along N)
        if (full_k && full_n) {
            const int rn0 = int(tid & 15u) * 4;
            const int rk_base = int(tid >> 4) * 4;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const int rk = rk_base + i;
                const device char* wp = W + ulong(k0 + rk) * ulong(N) + ulong(n0 + rn0);
                threadgroup bfloat* sp = sB + rk * BN + rn0;
                sp[0] = bfloat(float(wp[0]));
                sp[1] = bfloat(float(wp[1]));
                sp[2] = bfloat(float(wp[2]));
                sp[3] = bfloat(float(wp[3]));
            }
        } else {
            const int rn0 = int(tid & 15u) * 4;
            const int rk_base = int(tid >> 4) * 4;
            for (int i = 0; i < 4; ++i) {
                const int rk = rk_base + i;
                const int k = k0 + rk;
                threadgroup bfloat* sp = sB + rk * BN + rn0;
                for (int j = 0; j < 4; ++j) {
                    const int n = n0 + rn0 + j;
                    sp[j] = (k < K && n < N)
                        ? bfloat(float(W[ulong(k) * ulong(N) + ulong(n)]))
                        : bfloat(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tA(sA, dextents<int, 2>(BK, BM));
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tB(sB, dextents<int, 2>(BN, BK));
        op.run(tA, tB, ctC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct cooperative_tensor -> device bfloat store (zero TG epilogue round-trip)
    if (full_m && full_n) {
        for (ushort i = 0; i < ctC.get_capacity(); ++i) {
            if (ctC.is_valid_element(i)) {
                auto idx = ctC.get_multidimensional_index(i);
                D[ulong(m0 + idx[1]) * ulong(N) + ulong(n0 + idx[0])] = bfloat(ctC[i]);
            }
        }
    } else {
        for (ushort i = 0; i < ctC.get_capacity(); ++i) {
            if (ctC.is_valid_element(i)) {
                auto idx = ctC.get_multidimensional_index(i);
                const int m = m0 + idx[1];
                const int n = n0 + idx[0];
                if (m < M && n < N) {
                    D[ulong(m) * ulong(N) + ulong(n)] = bfloat(ctC[i]);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Fused INT8 -> BF16 row-scaled weight dequant for Apple 110 TFLOP/s MPP mm:
//    W_bf16[r, c] = bfloat(float(qdata[r, c]) * w_scales[r])
//    1 pass (1B read + 2B write) instead of PyTorch's 2-kernel 5B round-trip!
// ----------------------------------------------------------------------------
kernel void i8_dequant_rowscale_bf16(
    const device char*   Q  [[buffer(0)]],
    const device float*  S  [[buffer(1)]],
    device bfloat*       W  [[buffer(2)]],
    constant int*        SH [[buffer(3)]],   // [R, C]
    uint2 gid [[thread_position_in_grid]])
{
    const int R = SH[0], C = SH[1];
    const int c4 = int(gid.x) * 4;
    const int r  = int(gid.y);
    if (r >= R || c4 >= C) return;
    const float sc = S[r];
    const ulong base = ulong(r) * ulong(C) + ulong(c4);
    if (c4 + 3 < C) {
        W[base + 0] = bfloat(float(Q[base + 0]) * sc);
        W[base + 1] = bfloat(float(Q[base + 1]) * sc);
        W[base + 2] = bfloat(float(Q[base + 2]) * sc);
        W[base + 3] = bfloat(float(Q[base + 3]) * sc);
    } else {
        for (int k = 0; c4 + k < C; ++k) {
            W[base + k] = bfloat(float(Q[base + k]) * sc);
        }
    }
}
)MTL";

struct DitPipes {
  id<MTLComputePipelineState> swiglu_fwd;
  id<MTLComputePipelineState> swiglu_bwd;
  id<MTLComputePipelineState> rms_fwd;
  id<MTLComputePipelineState> rms_bwd;
  id<MTLComputePipelineState> rope2x2;
  id<MTLComputePipelineState> w8a16_bwd;
  id<MTLComputePipelineState> i8_dequant;
};

static bool g_ready = false;
static DitPipes g_pipes;

static DitPipes get_pipes() {
  if (g_ready) return g_pipes;
  id<MTLDevice> dev = MPSDevice::getInstance()->device();
  MTLCompileOptions* opts = [MTLCompileOptions new];
  opts.languageVersion = MTLLanguageVersion4_0;
  NSError* err = nil;
  NSString* nssrc = [NSString stringWithUTF8String:kDitTrainSrc];
  id<MTLLibrary> lib = [dev newLibraryWithSource:nssrc options:opts error:&err];
  TORCH_CHECK(lib != nil, "dit_train Metal compile failed: ",
              err ? [[err localizedDescription] UTF8String] : "unknown");
  auto make_pso = [&](NSString* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    TORCH_CHECK(fn != nil, "Missing Metal fn: ", [name UTF8String]);
    NSError* perr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
    TORCH_CHECK(pso != nil, "PSO failed for ", [name UTF8String]);
    return pso;
  };
  g_pipes = {
      make_pso(@"swiglu_fwd_bf16"),
      make_pso(@"swiglu_bwd_bf16"),
      make_pso(@"rmsnorm_fwd_bf16"),
      make_pso(@"rmsnorm_bwd_dx_bf16"),
      make_pso(@"rope2x2_bf16"),
      make_pso(@"w8a16_bwd_dx_bf16"),
      make_pso(@"i8_dequant_rowscale_bf16"),
  };
  g_ready = true;
  return g_pipes;
}

static inline id<MTLBuffer> mtl_buf(const torch::Tensor& t) {
  return __builtin_bit_cast(id<MTLBuffer>, t.storage().data());
}
static inline NSUInteger mtl_off(const torch::Tensor& t) {
  return (NSUInteger)(t.storage_offset() * t.element_size());
}

torch::Tensor swiglu_fwd(torch::Tensor gate, torch::Tensor up) {
  gate = gate.contiguous();
  up   = up.contiguous();
  TORCH_CHECK(gate.is_mps() && up.is_mps() && gate.scalar_type() == torch::kBFloat16 &&
              up.scalar_type() == torch::kBFloat16 && gate.sizes() == up.sizes());
  auto out = torch::empty_like(gate);
  uint64_t N = (uint64_t)gate.numel();
  if (N == 0) return out;
  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  id<MTLBuffer> gB = mtl_buf(gate), uB = mtl_buf(up), oB = mtl_buf(out);
  NSUInteger gO = mtl_off(gate), uO = mtl_off(up), oO = mtl_off(out);
  NSUInteger nthr = (NSUInteger)((N + 3) / 4);
  NSUInteger tg = 256;
  NSUInteger ntg = (nthr + tg - 1) / tg;
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.swiglu_fwd];
      [enc setBuffer:gB offset:gO atIndex:0];
      [enc setBuffer:uB offset:uO atIndex:1];
      [enc setBuffer:oB offset:oO atIndex:2];
      [enc setBytes:&N length:sizeof(N) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
  });
  return out;
}

std::vector<torch::Tensor> swiglu_bwd(torch::Tensor dout, torch::Tensor gate, torch::Tensor up) {
  dout = dout.contiguous();
  gate = gate.contiguous();
  up   = up.contiguous();
  auto dgate = torch::empty_like(gate);
  auto dup   = torch::empty_like(up);
  uint64_t N = (uint64_t)gate.numel();
  if (N == 0) return {dgate, dup};
  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  id<MTLBuffer> doB = mtl_buf(dout), gB = mtl_buf(gate), uB = mtl_buf(up);
  id<MTLBuffer> dgB = mtl_buf(dgate), duB = mtl_buf(dup);
  NSUInteger doO = mtl_off(dout), gO = mtl_off(gate), uO = mtl_off(up);
  NSUInteger dgO = mtl_off(dgate), duO = mtl_off(dup);
  NSUInteger nthr = (NSUInteger)((N + 3) / 4);
  NSUInteger tg = 256;
  NSUInteger ntg = (nthr + tg - 1) / tg;
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.swiglu_bwd];
      [enc setBuffer:doB offset:doO atIndex:0];
      [enc setBuffer:gB  offset:gO  atIndex:1];
      [enc setBuffer:uB  offset:uO  atIndex:2];
      [enc setBuffer:dgB offset:dgO atIndex:3];
      [enc setBuffer:duB offset:duO atIndex:4];
      [enc setBytes:&N length:sizeof(N) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
  });
  return {dgate, dup};
}

std::vector<torch::Tensor> rmsnorm_fwd(
    torch::Tensor x, c10::optional<torch::Tensor> w_opt, double eps, double offset) {
  x = x.contiguous();
  TORCH_CHECK(x.is_mps() && x.scalar_type() == torch::kBFloat16);
  const int D = (int)x.size(-1);
  const int M = (int)(x.numel() / D);
  const bool has_w = w_opt.has_value();
  torch::Tensor w = has_w
      ? w_opt.value().to(torch::kFloat).contiguous()
      : torch::zeros({1}, x.options().dtype(torch::kFloat));
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat));
  if (M == 0) return {y, rstd};

  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 3> sh = {M, D, has_w ? 1 : 0};
  std::array<float, 2> pr = {(float)eps, (float)offset};
  id<MTLBuffer> xB = mtl_buf(x), wB = mtl_buf(w), yB = mtl_buf(y), rB = mtl_buf(rstd);
  NSUInteger xO = mtl_off(x), wO = mtl_off(w), yO = mtl_off(y), rO = mtl_off(rstd);
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.rms_fwd];
      [enc setBuffer:xB offset:xO atIndex:0];
      [enc setBuffer:wB offset:wO atIndex:1];
      [enc setBuffer:yB offset:yO atIndex:2];
      [enc setBuffer:rB offset:rO atIndex:3];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:4];
      [enc setBytes:pr.data() length:sizeof(pr) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  return {y, rstd};
}

torch::Tensor rmsnorm_bwd_dx(
    torch::Tensor dout, torch::Tensor x, c10::optional<torch::Tensor> w_opt,
    torch::Tensor rstd, double offset) {
  dout = dout.contiguous();
  x    = x.contiguous();
  rstd = rstd.contiguous();
  const int D = (int)x.size(-1);
  const int M = (int)(x.numel() / D);
  const bool has_w = w_opt.has_value();
  torch::Tensor w = has_w
      ? w_opt.value().to(torch::kFloat).contiguous()
      : torch::zeros({1}, x.options().dtype(torch::kFloat));
  auto dx = torch::empty_like(x);
  if (M == 0) return dx;

  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 3> sh = {M, D, has_w ? 1 : 0};
  float off_f = (float)offset;
  id<MTLBuffer> doB = mtl_buf(dout), xB = mtl_buf(x), wB = mtl_buf(w);
  id<MTLBuffer> rB = mtl_buf(rstd), dxB = mtl_buf(dx);
  NSUInteger doO = mtl_off(dout), xO = mtl_off(x), wO = mtl_off(w);
  NSUInteger rO = mtl_off(rstd), dxO = mtl_off(dx);
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.rms_bwd];
      [enc setBuffer:doB offset:doO atIndex:0];
      [enc setBuffer:xB  offset:xO  atIndex:1];
      [enc setBuffer:wB  offset:wO  atIndex:2];
      [enc setBuffer:rB  offset:rO  atIndex:3];
      [enc setBuffer:dxB offset:dxO atIndex:4];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:5];
      [enc setBytes:&off_f length:sizeof(off_f) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  });
  return dx;
}

torch::Tensor rope2x2(torch::Tensor x, torch::Tensor freqs, bool inverse) {
  x = x.contiguous();
  freqs = freqs.to(torch::kFloat).contiguous();
  TORCH_CHECK(x.is_mps() && freqs.is_mps() && x.scalar_type() == torch::kBFloat16 && x.dim() == 4);
  const int B  = (int)x.size(0);
  const int H  = (int)x.size(1);
  const int L  = (int)x.size(2);
  const int Dh = (int)x.size(3) / 2;
  auto y = torch::empty_like(x);
  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 5> sh = {B, H, L, Dh, inverse ? 1 : 0};
  id<MTLBuffer> xB = mtl_buf(x), fB = mtl_buf(freqs), yB = mtl_buf(y);
  NSUInteger xO = mtl_off(x), fO = mtl_off(freqs), yO = mtl_off(y);
  const NSUInteger tg_x = (NSUInteger)std::min(Dh, 64);
  const NSUInteger tg_y = (NSUInteger)std::max(1, 256 / (int)tg_x);
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.rope2x2];
      [enc setBuffer:xB offset:xO atIndex:0];
      [enc setBuffer:fB offset:fO atIndex:1];
      [enc setBuffer:yB offset:yO atIndex:2];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:3];
      [enc dispatchThreads:MTLSizeMake((NSUInteger)Dh, (NSUInteger)L, (NSUInteger)(B * H))
          threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    }
  });
  return y;
}

torch::Tensor w8a16_bwd_dx(torch::Tensor grad, torch::Tensor qdata, torch::Tensor w_scales) {
  grad = grad.contiguous();
  qdata = qdata.contiguous();
  w_scales = w_scales.to(torch::kFloat).contiguous();
  TORCH_CHECK(grad.is_mps() && qdata.is_mps() && w_scales.is_mps() &&
              grad.scalar_type() == torch::kBFloat16 &&
              qdata.scalar_type() == torch::kChar &&
              grad.dim() == 2 && qdata.dim() == 2 &&
              grad.size(1) == qdata.size(0) && w_scales.numel() == qdata.size(0));
  const int M = (int)grad.size(0);
  const int K = (int)grad.size(1);
  const int N = (int)qdata.size(1);
  auto out = torch::empty({M, N}, grad.options());
  if (M == 0 || N == 0 || K == 0) return out;
  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  const int tiles_n = (N + 63) / 64;
  const int tiles_m = (M + 63) / 64;
  std::array<int, 4> sh = {M, N, K, tiles_n};
  id<MTLBuffer> gB = mtl_buf(grad), wB = mtl_buf(qdata), sB = mtl_buf(w_scales), dB = mtl_buf(out);
  NSUInteger gO = mtl_off(grad), wO = mtl_off(qdata), sO = mtl_off(w_scales), dO = mtl_off(out);
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.w8a16_bwd];
      [enc setBuffer:gB offset:gO atIndex:0];
      [enc setBuffer:wB offset:wO atIndex:1];
      [enc setBuffer:sB offset:sO atIndex:2];
      [enc setBuffer:dB offset:dO atIndex:3];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)tiles_n, (NSUInteger)tiles_m, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
  });
  return out;
}

torch::Tensor i8_dequant_bf16(torch::Tensor qdata, torch::Tensor w_scales) {
  qdata = qdata.contiguous();
  w_scales = w_scales.to(torch::kFloat).contiguous();
  TORCH_CHECK(qdata.is_mps() && w_scales.is_mps() &&
              qdata.scalar_type() == torch::kChar && qdata.dim() == 2 &&
              w_scales.numel() == qdata.size(0));
  const int R = (int)qdata.size(0);
  const int C = (int)qdata.size(1);
  auto out = torch::empty({R, C}, qdata.options().dtype(torch::kBFloat16));
  if (R == 0 || C == 0) return out;
  DitPipes p = get_pipes();
  MPSStream* stream = getCurrentMPSStream();
  std::array<int, 2> sh = {R, C};
  id<MTLBuffer> qB = mtl_buf(qdata), sB = mtl_buf(w_scales), wB = mtl_buf(out);
  NSUInteger qO = mtl_off(qdata), sO = mtl_off(w_scales), wO = mtl_off(out);
  const NSUInteger gx = (NSUInteger)((C + 3) / 4);
  const NSUInteger tg_x = (NSUInteger)std::min<NSUInteger>(gx, 64);
  const NSUInteger tg_y = (NSUInteger)std::max<NSUInteger>(1, 256 / tg_x);
  dispatch_sync(stream->queue(), ^(){
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();
      [enc setComputePipelineState:p.i8_dequant];
      [enc setBuffer:qB offset:qO atIndex:0];
      [enc setBuffer:sB offset:sO atIndex:1];
      [enc setBuffer:wB offset:wO atIndex:2];
      [enc setBytes:sh.data() length:sizeof(sh) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(gx, (NSUInteger)R, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
    }
  });
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("swiglu_fwd", &swiglu_fwd);
  m.def("swiglu_bwd", &swiglu_bwd);
  m.def("rmsnorm_fwd", &rmsnorm_fwd,
        pybind11::arg("x"), pybind11::arg("w") = c10::optional<torch::Tensor>(),
        pybind11::arg("eps") = 1e-5, pybind11::arg("offset") = 0.0);
  m.def("rmsnorm_bwd_dx", &rmsnorm_bwd_dx,
        pybind11::arg("dout"), pybind11::arg("x"),
        pybind11::arg("w") = c10::optional<torch::Tensor>(),
        pybind11::arg("rstd"), pybind11::arg("offset") = 0.0);
  m.def("rope2x2", &rope2x2,
        pybind11::arg("x"), pybind11::arg("freqs"), pybind11::arg("inverse") = false);
  m.def("w8a16_bwd_dx", &w8a16_bwd_dx);
  m.def("i8_dequant_bf16", &i8_dequant_bf16);
}
