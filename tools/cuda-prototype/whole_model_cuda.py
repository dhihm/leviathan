"""CUDA source for the standalone whole-model decode driver.

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. Kept byte-for-byte identical to whole_model.cu; whole_model.py
--selftest verifies the sync.
"""

CUDA_SRC = r"""// Standalone CUDA whole-model decode kernels for Leviathan's CUDA provider slice.
// Optimized for Qwen2.5-1.5B Q4_0 autoregressive decode on sm_75 (Tesla T4) and newer.
//
// ===========================================================================
// PERFORMANCE PROFILE / LAUNCH-COUNT ESTIMATE (Qwen2.5-1.5B Q4_0, T4, 40 SMs)
//   28 layers, D=1536 (ng=48), I=8960 (ng=280), H=12/2, head_dim=128, V=151936
//
// BASELINE (measured 131.8 tok/s = 7.59 ms/token; llama.cpp 137.7 = 7.26 ms)
//   Launches per decode token:
//       1   embed_q4_0
//     28*16  per layer: rmsnorm, quant_x, Q, K, V, rope+kv, attn, quant_x,
//             O, rmsnorm, quant_x, gate, up, swiglu, quant_x, down
//       4   out_norm, quant_x, lm_head, argmax
//     = 453 launches/token.  At ~4-6 us of CPU launch+gap per kernel that is
//     ~2.0-2.7 ms/token of pure launch overhead on top of ~5.2 ms of GPU work.
//   Sync: 1 blocking cudaMemcpy(D2H, 4 B) from a PAGEABLE host buffer per token
//     -> full device sync + pageable staging on every token.
//   Grid under-subscription on 40 SMs: K/V = 4 blocks, Q/O/Down = 24 blocks,
//     so 40-90% of SMs idle during 60% of the weight traffic.
//   Weight traffic 965 MB/token (fp32 scales = 4 B per 32 weights = 20 B/group).
//
// OPTIMIZED (this file)
//   1. Fusions: 453 -> 228 launches/token (-50%):
//        rmsnorm + quant_x            -> rmsnorm_quant_f32          (114 -> 57)
//        Q + K + V                    -> dp4a_qkv                   (84 -> 28)
//        attn + quant_x               -> attn_decode_gqa_quant      (56 -> 28)
//        gate + up + swiglu + quant_x -> dp4a_gate_up_swiglu_quant  (112 -> 28)
//        lm_head + argmax             -> dp4a_lm_head_argmax + argmax_stage2
//      per layer = 8 kernels: rmsnorm_quant, qkv, rope+kv, attn_quant, Wo,
//                            rmsnorm_quant, gate_up_swiglu_quant, Wdown
//      + embed + out_norm_quant + lm_head_argmax + argmax_stage2 = 1 + 28*8 + 3 = 228
//   2. CUDA Graph: the whole decode step (8 B pinned H2D of {token_id,pos} +
//      228 kernels + 4 B pinned D2H of next_tok) is captured ONCE into a
//      cudaGraphExec_t and replayed per token. Cycle 1 extends this to K
//      decode steps per graph launch (K = steps_per_launch, 1..16): steps
//      i>0 read their token from the previous step's on-device argmax and
//      their position from the step-0 position, so the per-token host cost
//      (ctypes + cudaGraphLaunch + cudaStreamSynchronize) is paid 1/K as
//      often. The Python driver qualifies K in {1,2,4,8} against a token-
//      exact K=1 oracle and seals the winner in a qualification manifest.
//   3. Grid re-shape for small-M matvecs (M <= 2048): R=4 rows/warp with 2
//      warps/block (8 rows/block) -> 192 blocks (Wo/Wdown) instead of 24,
//      QKV 256 blocks instead of 24+4+4, saturating all 40 T4 SMs.
//   4. Native FP16 weight scales (exact for Q4_0 GGUF; the baseline upcast the
//      fp16 GGUF scales to fp32): 965 -> 868 MB/token (-10% DRAM traffic).
//      Optional fp32 scale mode (scales_f16=0) is also supported.
//   5. int4 (128-bit) activation loads in the dp4a inner loop (was 4x int32).
//   6. Two-stage argmax: 2374 block winners reduced by 1 block instead of one
//      block scanning all 151,936 logits.
//   7. Multi-step graph qualification (cycle 1): bounded K candidates, gate
//      vs K=1 (exact greedy tokens + logits <= 1e-5), measured selection,
//      manifest `lev-qualification-1`.
//   8. Per-shape kernel candidates (cycle 2): the standalone Q4 matvec and the
//      fused gate/up/SwiGLU quant kernel are parameterized by R (rows/warp),
//      U (K-group load unroll) and WPB (warps/block). The Python driver runs a
//      bounded candidate set per (op, m, k) bucket, gates every candidate
//      bitwise against the current kernel on the same buffers, times the
//      survivors with CUDA events, and seals the winner in the qualification
//      manifest (`lev-qualification-2`). U is a LOAD unroll: the per-lane group
//      order and the floating-point accumulation order are unchanged, so every
//      candidate is bit-identical to the current kernel by construction (the
//      gate verifies it on device). The selected schedule travels in
//      LevModelDesc.sched and is baked into the captured decode graph.
//
// Numerical contract: every fusion keeps the per-row dp4a accumulation order
// (lane striding `g += 32`, 32-lane butterfly) and every quantization keeps the
// exact `lrintf(x/s)` + integer-sum math of the verified baseline, so logits are
// bit-identical to whole_model.cu@131.8tok/s for all Q4_0 GGUF layers.
// Cycle 2 candidates preserve the same per-lane group order and accumulation
// order; only the launch geometry and the load scheduling change.
//
// Measured (cycle 1, T4, Qwen2.5-1.5B Q4_0): 187.2 tok/s with the selected K.
// Cycle 2 targets a few percent on top of that via per-shape kernel
// candidates; the exact gain is a manifest measurement, not a claim.
// ===========================================================================
//
// Build shared library for ctypes:
//   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC \
//       tools/cuda-prototype/whole_model.cu -o /tmp/lev_whole_model.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#error "whole_model.cu requires compute capability sm_61 or newer (e.g. -arch=sm_75)"
#endif

static constexpr int LEV_Q4_GROUP_SIZE = 32;
static constexpr int LEV_QUANT_BLOCK_THREADS = 128;
static constexpr int LEV_DP4A_R = 8;  // rows per warp (kept from verified baseline)

// Cycle 2 kernel-candidate encoding. R in {2,4,8,16}, U in {1,2,4};
// cand_id = ri * 3 + ui. WPB (warps/block) is a launch parameter, not part of
// the id, because the kernels derive the warp id from blockDim.x.
static constexpr int LEV_CAND_R[4] = {2, 4, 8, 16};
static constexpr int LEV_CAND_U[3] = {1, 2, 4};
static constexpr int LEV_MAX_CAND = 12;  // 4 R values x 3 U values

static constexpr int lev_cand_id(int r, int u) {
    return (r == 2 ? 0 : r == 4 ? 1 : r == 8 ? 2 : 3) * 3
         + (u == 1 ? 0 : u == 2 ? 1 : 2);
}

__device__ __forceinline__ int32_t clamp_i8_sym(int32_t v) {
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

// One 32-weight group dot product: 8x __dp4a + zero-point correction.
// Accumulation order is identical to the baseline's inline code.
__device__ __forceinline__ int32_t dp4a_group32(
    uint4 v,
    int4 qe,
    int4 qo,
    int32_t neg_8sq
) {
    int32_t sumi = neg_8sq;
    sumi = __dp4a((int)(v.x & 0x0F0F0F0Fu), qe.x, sumi);
    sumi = __dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), qo.x, sumi);
    sumi = __dp4a((int)(v.y & 0x0F0F0F0Fu), qe.y, sumi);
    sumi = __dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), qo.y, sumi);
    sumi = __dp4a((int)(v.z & 0x0F0F0F0Fu), qe.z, sumi);
    sumi = __dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), qo.z, sumi);
    sumi = __dp4a((int)(v.w & 0x0F0F0F0Fu), qe.w, sumi);
    sumi = __dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), qo.w, sumi);
    return sumi;
}

// Scale fetch. `sc` points at the base of this row-group. F16SC selects the
// fp16 (2 B) or fp32 (4 B) scale layout; both hold exactly the same value for
// Q4_0-derived tensors, so results are unchanged.
template<bool F16SC>
__device__ __forceinline__ float lev_ld_scale(const void* sc, size_t idx) {
    if (F16SC) {
        return __half2float(((const __half*)sc)[idx]);
    }
    return ((const float*)sc)[idx];
}

// Warp-parallel symmetric int8 quantization of one group of 32 elements
// (one element per lane). Bit-exact with the scalar quant_x kernel:
//   - max is exact and order independent (fmaxf tree),
//   - the int8 sum is exact integer addition,
//   - lrintf(val / s) is the identical per-element expression.
__device__ __forceinline__ void warp_quantize_group32(
    float val,
    int lane,
    int g,
    int8_t* __restrict__ s_q_warp,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq
) {
    float mx = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    float s = mx / 127.0f;
    if (s == 0.0f) {
        s = 1.0f;
    }

    int32_t q = clamp_i8_sym((int32_t)lrintf(val / s));
    s_q_warp[lane] = (int8_t)q;

    int32_t sum = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    __syncwarp();

    if (lane < 4) {
        int w = lane;
        uint32_t ew = 0;
        uint32_t ow = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int i = w * 8 + b * 2;
            uint32_t qe = (uint32_t)(uint8_t)s_q_warp[i];
            uint32_t qo = (uint32_t)(uint8_t)s_q_warp[i + 1];
            ew |= qe << (b * 8);
            ow |= qo << (b * 8);
        }
        qxe[(size_t)g * 4 + w] = (int32_t)ew;
        qxo[(size_t)g * 4 + w] = (int32_t)ow;
    }
    if (lane == 0) {
        sx[g] = s;
        sumq[g] = sum;
    }
    // Keep lanes 4..31 from racing into the next loop iteration and overwriting
    // s_q_warp before lanes 0..3 finish reading it (sm_75+ independent scheduling).
    __syncwarp();
}

// ---------------------------------------------------------------------------
// 1. Standalone quant_x (fallback for head_dim % 32 != 0 and for the legacy path)
// ---------------------------------------------------------------------------

extern "C" __global__ void quant_x(
    const float* __restrict__ x,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t num_groups
) {
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= num_groups) {
        return;
    }

    const float* xg = x + (size_t)g * LEV_Q4_GROUP_SIZE;
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < LEV_Q4_GROUP_SIZE; ++i) {
        mx = fmaxf(mx, fabsf(xg[i]));
    }

    float s = mx / 127.0f;
    if (s == 0.0f) {
        s = 1.0f;
    }
    sx[g] = s;

    int32_t sum = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t ew = 0;
        uint32_t ow = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int i = w * 8 + b * 2;
            int32_t qe = clamp_i8_sym((int32_t)lrintf(xg[i] / s));
            int32_t qo = clamp_i8_sym((int32_t)lrintf(xg[i + 1] / s));
            sum += qe + qo;
            ew |= ((uint32_t)(qe & 0xFF)) << (b * 8);
            ow |= ((uint32_t)(qo & 0xFF)) << (b * 8);
        }
        qxe[(size_t)g * 4 + w] = (int32_t)ew;
        qxo[(size_t)g * 4 + w] = (int32_t)ow;
    }
    sumq[g] = sum;
}

// ---------------------------------------------------------------------------
// 2. dp4a Q4 matvec building blocks
// ---------------------------------------------------------------------------

// Accumulate R rows of W*x into acc[0..R). `pw`/`sc` are pre-offset to row0.
// FULL=true gives a fully unrolled R-row inner loop (no bounds predicates).
template<int R, bool F16SC, bool FULL>
__device__ __forceinline__ void lev_dot_rows(
    const uint4* __restrict__ pw,
    const void* __restrict__ sc,
    int lane,
    const int4* __restrict__ qxe4,
    const int4* __restrict__ qxo4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    int32_t num_groups,
    int valid,
    float* acc
) {
    for (int g = lane; g < num_groups; g += 32) {
        int4 qe = qxe4[g];
        int4 qo = qxo4[g];
        float s = sx[g];
        int32_t neg_8sq = -(sumq[g] << 3);

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (FULL || r < valid) {
                size_t idx = (size_t)r * (size_t)num_groups + (size_t)g;
                int32_t sumi = dp4a_group32(pw[idx], qe, qo, neg_8sq);
                acc[r] += (float)sumi * lev_ld_scale<F16SC>(sc, idx) * s;
            }
        }
    }
}

// y[row0 + r] (+)= bias + dot(W_row, x). Reduction order matches the baseline.
template<int R, bool FULL>
__device__ __forceinline__ void lev_store_rows(
    const float* __restrict__ bias,
    float* __restrict__ y,
    int row0,
    int lane,
    int valid,
    int add_to_y,
    float* acc
) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (FULL || r < valid) {
            float a = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, o);
            }
            if (lane == 0) {
                if (bias != nullptr) {
                    a += bias[row0 + r];
                }
                if (add_to_y != 0) {
                    y[row0 + r] += a;
                } else {
                    y[row0 + r] = a;
                }
            }
        }
    }
}

// Standalone matvec (Wo, Wdown, legacy gate/up/lm_head).
template<int R, bool F16SC>
__global__ void dp4a_rows_r8(
    const uint4* __restrict__ pw,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t num_groups,
    int32_t add_to_y
) {
    int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row0 = warp * R;
    if (row0 >= m) {
        return;
    }

    const size_t stride = (size_t)num_groups;
    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
    const void* sc_warp = (const char*)scales + (size_t)row0 * stride * (F16SC ? 2 : 4);
    const int4* __restrict__ qxe4 = (const int4*)qxe;
    const int4* __restrict__ qxo4 = (const int4*)qxo;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    if (row0 + R <= m) {
        lev_dot_rows<R, F16SC, true>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, R, acc
        );
        lev_store_rows<R, true>(bias, y, row0, lane, R, add_to_y, acc);
    } else {
        int valid = m - row0;
        lev_dot_rows<R, F16SC, false>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, valid, acc
        );
        lev_store_rows<R, false>(bias, y, row0, lane, valid, add_to_y, acc);
    }
}

// Cycle 2: parameterized standalone matvec. Same per-row arithmetic and the
// same per-lane group order as dp4a_rows_r8, but R rows/warp and a U-deep load
// unroll over K groups. The j loop only prefetches; the accumulation order is
// g = lane, lane+32, lane+64, ... exactly as in lev_dot_rows, so the output is
// bit-identical to the current kernel.
template<int R, int U, bool F16SC, bool FULL>
__device__ __forceinline__ void lev_dot_rows_u(
    const uint4* __restrict__ pw,
    const void* __restrict__ sc,
    int lane,
    const int4* __restrict__ qxe4,
    const int4* __restrict__ qxo4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    int32_t num_groups,
    int valid,
    float* acc
) {
    for (int g0 = lane; g0 < num_groups; g0 += 32 * U) {
        int4 qe[U];
        int4 qo[U];
        float sv[U];
        int32_t neg8[U];
        #pragma unroll
        for (int j = 0; j < U; ++j) {
            int g = g0 + 32 * j;
            if (g < num_groups) {
                qe[j] = qxe4[g];
                qo[j] = qxo4[g];
                sv[j] = sx[g];
                neg8[j] = -(sumq[g] << 3);
            } else {
                qe[j] = make_int4(0, 0, 0, 0);
                qo[j] = make_int4(0, 0, 0, 0);
                sv[j] = 0.0f;
                neg8[j] = 0;
            }
        }
        #pragma unroll
        for (int j = 0; j < U; ++j) {
            int g = g0 + 32 * j;
            if (g < num_groups) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (FULL || r < valid) {
                        size_t idx = (size_t)r * (size_t)num_groups + (size_t)g;
                        int32_t sumi = dp4a_group32(pw[idx], qe[j], qo[j], neg8[j]);
                        acc[r] += (float)sumi * lev_ld_scale<F16SC>(sc, idx) * sv[j];
                    }
                }
            }
        }
    }
}

template<int R, int U, bool F16SC>
__global__ void dp4a_rows_ru(
    const uint4* __restrict__ pw,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t num_groups,
    int32_t add_to_y
) {
    int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row0 = warp * R;
    if (row0 >= m) {
        return;
    }

    const size_t stride = (size_t)num_groups;
    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
    const void* sc_warp = (const char*)scales + (size_t)row0 * stride * (F16SC ? 2 : 4);
    const int4* __restrict__ qxe4 = (const int4*)qxe;
    const int4* __restrict__ qxo4 = (const int4*)qxo;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    if (row0 + R <= m) {
        lev_dot_rows_u<R, U, F16SC, true>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, R, acc
        );
        lev_store_rows<R, true>(bias, y, row0, lane, R, add_to_y, acc);
    } else {
        int valid = m - row0;
        lev_dot_rows_u<R, U, F16SC, false>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, valid, acc
        );
        lev_store_rows<R, false>(bias, y, row0, lane, valid, add_to_y, acc);
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Q + K + V projection (one launch instead of three).
//    Each warp selects its matrix by warp id; the per-row dot product is the
//    same code path as the standalone matvec, so Q/K/V are bit-identical.
// ---------------------------------------------------------------------------

template<int R, bool F16SC>
__global__ void dp4a_qkv(
    const uint4* __restrict__ wq_pw,
    const void* __restrict__ wq_sc,
    const float* __restrict__ bq,
    const uint4* __restrict__ wk_pw,
    const void* __restrict__ wk_sc,
    const float* __restrict__ bk,
    const uint4* __restrict__ wv_pw,
    const void* __restrict__ wv_sc,
    const float* __restrict__ bv,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t q_warps,
    int32_t kv_warps,
    int32_t num_groups
) {
    int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const uint4* pw = nullptr;
    const void* sc = nullptr;
    const float* bias = nullptr;
    float* y = nullptr;
    int32_t m_mat = 0;
    int32_t local_warp = 0;

    if (warp < q_warps) {
        pw = wq_pw; sc = wq_sc; bias = bq; y = q_out; m_mat = q_dim; local_warp = warp;
    } else if (warp < q_warps + kv_warps) {
        pw = wk_pw; sc = wk_sc; bias = bk; y = k_out; m_mat = kv_dim;
        local_warp = warp - q_warps;
    } else if (warp < q_warps + 2 * kv_warps) {
        pw = wv_pw; sc = wv_sc; bias = bv; y = v_out; m_mat = kv_dim;
        local_warp = warp - q_warps - kv_warps;
    } else {
        return;
    }

    int lane = (int)(threadIdx.x & 31);
    int row0 = local_warp * R;
    if (row0 >= m_mat) {
        return;
    }

    const size_t stride = (size_t)num_groups;
    const int4* __restrict__ qxe4 = (const int4*)qxe;
    const int4* __restrict__ qxo4 = (const int4*)qxo;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
    const void* sc_warp = (const char*)sc + (size_t)row0 * stride * (F16SC ? 2 : 4);

    if (row0 + R <= m_mat) {
        lev_dot_rows<R, F16SC, true>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, R, acc
        );
        lev_store_rows<R, true>(bias, y, row0, lane, R, 0, acc);
    } else {
        int valid = m_mat - row0;
        lev_dot_rows<R, F16SC, false>(
            pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, valid, acc
        );
        lev_store_rows<R, false>(bias, y, row0, lane, valid, 0, acc);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Gate + Up + SwiGLU + quantization (4 kernels -> 1, no gate/up temps).
//    Block b computes the 32 output elements of quant group b. Row dot products
//    use the same lane striding as the standalone matvec -> bit-identical.
// ---------------------------------------------------------------------------

template<bool F16SC>
__global__ void dp4a_gate_up_swiglu_quant(
    const uint4* __restrict__ wgate_pw,
    const void* __restrict__ wgate_sc,
    const uint4* __restrict__ wup_pw,
    const void* __restrict__ wup_sc,
    const int32_t* __restrict__ qxe_in,
    const int32_t* __restrict__ qxo_in,
    const float* __restrict__ sx_in,
    const int32_t* __restrict__ sumq_in,
    int32_t* __restrict__ qxe_out,
    int32_t* __restrict__ qxo_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sumq_out,
    int32_t num_groups_in
) {
    __shared__ float s_act[32];
    __shared__ int8_t s_q[32];

    int g_out = (int)blockIdx.x;
    int tid = (int)threadIdx.x;   // 256 threads = 8 warps
    int wid = tid >> 5;
    int lane = tid & 31;

    int row0 = g_out * 32 + wid * 4;   // each warp owns 4 rows
    const size_t stride = (size_t)num_groups_in;
    const int4* __restrict__ qxe4 = (const int4*)qxe_in;
    const int4* __restrict__ qxo4 = (const int4*)qxo_in;

    const uint4* __restrict__ wg_pw = wgate_pw + (size_t)row0 * stride;
    const void* wg_sc = (const char*)wgate_sc + (size_t)row0 * stride * (F16SC ? 2 : 4);
    const uint4* __restrict__ wu_pw = wup_pw + (size_t)row0 * stride;
    const void* wu_sc = (const char*)wup_sc + (size_t)row0 * stride * (F16SC ? 2 : 4);

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = lane; g < num_groups_in; g += 32) {
        int4 qe = qxe4[g];
        int4 qo = qxo4[g];
        float s = sx_in[g];
        int32_t neg_8sq = -(sumq_in[g] << 3);

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            size_t idx = (size_t)r * stride + (size_t)g;
            acc_g[r] += (float)dp4a_group32(wg_pw[idx], qe, qo, neg_8sq)
                      * lev_ld_scale<F16SC>(wg_sc, idx) * s;
            acc_u[r] += (float)dp4a_group32(wu_pw[idx], qe, qo, neg_8sq)
                      * lev_ld_scale<F16SC>(wu_sc, idx) * s;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float gv = acc_g[r];
        float uv = acc_u[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gv += __shfl_down_sync(0xffffffffu, gv, o);
            uv += __shfl_down_sync(0xffffffffu, uv, o);
        }
        if (lane == 0) {
            s_act[wid * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
    __syncthreads();

    if (wid == 0) {
        warp_quantize_group32(
            s_act[lane], lane, g_out, s_q, qxe_out, qxo_out, sx_out, sumq_out
        );
    }
}

// Cycle 2: parameterized gate/up/SwiGLU quant. A block still owns exactly one
// 32-element output group; R rows/warp and WPB = 32/R warps per block cover it.
// U is a load unroll over the K groups; the per-row group order is unchanged,
// so the quantized outputs are bit-identical to the kernel above.
template<int R, int U, bool F16SC>
__global__ void dp4a_gate_up_swiglu_quant_ru(
    const uint4* __restrict__ wgate_pw,
    const void* __restrict__ wgate_sc,
    const uint4* __restrict__ wup_pw,
    const void* __restrict__ wup_sc,
    const int32_t* __restrict__ qxe_in,
    const int32_t* __restrict__ qxo_in,
    const float* __restrict__ sx_in,
    const int32_t* __restrict__ sumq_in,
    int32_t* __restrict__ qxe_out,
    int32_t* __restrict__ qxo_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sumq_out,
    int32_t num_groups_in
) {
    __shared__ float s_act[32];
    __shared__ int8_t s_q[32];

    int g_out = (int)blockIdx.x;
    int tid = (int)threadIdx.x;   // (32 / R) warps per block
    int wid = tid >> 5;
    int lane = tid & 31;

    int row0 = g_out * 32 + wid * R;
    const size_t stride = (size_t)num_groups_in;
    const int4* __restrict__ qxe4 = (const int4*)qxe_in;
    const int4* __restrict__ qxo4 = (const int4*)qxo_in;

    const uint4* __restrict__ wg_pw = wgate_pw + (size_t)row0 * stride;
    const void* wg_sc = (const char*)wgate_sc + (size_t)row0 * stride * (F16SC ? 2 : 4);
    const uint4* __restrict__ wu_pw = wup_pw + (size_t)row0 * stride;
    const void* wu_sc = (const char*)wup_sc + (size_t)row0 * stride * (F16SC ? 2 : 4);

    float acc_g[R];
    float acc_u[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (int g0 = lane; g0 < num_groups_in; g0 += 32 * U) {
        int4 qe[U];
        int4 qo[U];
        float sv[U];
        int32_t neg8[U];
        #pragma unroll
        for (int j = 0; j < U; ++j) {
            int g = g0 + 32 * j;
            if (g < num_groups_in) {
                qe[j] = qxe4[g];
                qo[j] = qxo4[g];
                sv[j] = sx_in[g];
                neg8[j] = -(sumq_in[g] << 3);
            } else {
                qe[j] = make_int4(0, 0, 0, 0);
                qo[j] = make_int4(0, 0, 0, 0);
                sv[j] = 0.0f;
                neg8[j] = 0;
            }
        }
        #pragma unroll
        for (int j = 0; j < U; ++j) {
            int g = g0 + 32 * j;
            if (g < num_groups_in) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    size_t idx = (size_t)r * stride + (size_t)g;
                    acc_g[r] += (float)dp4a_group32(wg_pw[idx], qe[j], qo[j], neg8[j])
                              * lev_ld_scale<F16SC>(wg_sc, idx) * sv[j];
                    acc_u[r] += (float)dp4a_group32(wu_pw[idx], qe[j], qo[j], neg8[j])
                              * lev_ld_scale<F16SC>(wu_sc, idx) * sv[j];
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float gv = acc_g[r];
        float uv = acc_u[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            gv += __shfl_down_sync(0xffffffffu, gv, o);
            uv += __shfl_down_sync(0xffffffffu, uv, o);
        }
        if (lane == 0) {
            s_act[wid * R + r] = (gv / (1.0f + expf(-gv))) * uv;
        }
    }
    __syncthreads();

    if (wid == 0) {
        warp_quantize_group32(
            s_act[lane], lane, g_out, s_q, qxe_out, qxo_out, sx_out, sumq_out
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Fused LM head + block-local argmax.
//    Writes logits[] (for read_logits) and one (max, argmax) pair per block.
//    Block b covers rows [64b, 64b+64) -> 2374 pairs instead of 151,936.
// ---------------------------------------------------------------------------

template<int R, bool F16SC>
__global__ void dp4a_lm_head_argmax(
    const uint4* __restrict__ pw,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    float* __restrict__ logits,
    float* __restrict__ block_max_vals,
    int32_t* __restrict__ block_max_idxs,
    int32_t m,
    int32_t num_groups
) {
    __shared__ float s_vals[8];
    __shared__ int32_t s_idxs[8];

    int tid = (int)threadIdx.x;   // 256 threads = 8 warps
    int wid = tid >> 5;
    int lane = tid & 31;
    int warp = (int)((blockIdx.x * blockDim.x + tid) >> 5);
    int row0 = warp * R;

    float best_v = -1e38f;
    int32_t best_i = 0;

    if (row0 < m) {
        const size_t stride = (size_t)num_groups;
        const int4* __restrict__ qxe4 = (const int4*)qxe;
        const int4* __restrict__ qxo4 = (const int4*)qxo;

        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = 0.0f;
        }

        const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
        const void* sc_warp = (const char*)scales + (size_t)row0 * stride * (F16SC ? 2 : 4);
        int valid = m - row0;
        if (valid > R) {
            valid = R;
        }

        if (valid == R) {
            lev_dot_rows<R, F16SC, true>(
                pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, R, acc
            );
        } else {
            lev_dot_rows<R, F16SC, false>(
                pw_warp, sc_warp, lane, qxe4, qxo4, sx, sumq, num_groups, valid, acc
            );
        }

        for (int r = 0; r < valid; ++r) {
            float a = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, o);
            }
            if (lane == 0) {
                int32_t row = row0 + r;
                logits[row] = a;
                if (a > best_v || (a == best_v && row < best_i)) {
                    best_v = a;
                    best_i = row;
                }
            }
        }
    }

    if (lane == 0) {
        s_vals[wid] = best_v;
        s_idxs[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? s_vals[lane] : -1e38f;
        int32_t idx = (lane < 8) ? s_idxs[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            block_max_vals[blockIdx.x] = v;
            block_max_idxs[blockIdx.x] = idx;
        }
    }
}

// Stage-2 argmax over the per-block winners (2374 pairs vs 151,936 logits).
extern "C" __global__ void argmax_stage2(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_idx,
    int32_t n
) {
    __shared__ float warp_vals[8];
    __shared__ int32_t warp_idxs[8];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = vals[i];
        int32_t id = idxs[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        warp_vals[wid] = best_v;
        warp_idxs[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? warp_vals[lane] : -1e38f;
        int32_t idx = (lane < 8) ? warp_idxs[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_idx[0] = idx;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Utility / fused elementwise & attention kernels
// ---------------------------------------------------------------------------

extern "C" __global__ void set_step_params(
    int32_t* __restrict__ step_params,
    int32_t token_id,
    int32_t pos
) {
    step_params[0] = token_id;
    step_params[1] = pos;
}

extern "C" __global__ void init_rope_inv_freq(
    float* __restrict__ inv_freq,
    int32_t half_dim,
    int32_t head_dim,
    float rope_theta
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < half_dim) {
        inv_freq[i] = 1.0f / powf(rope_theta, (2.0f * (float)i) / (float)head_dim);
    }
}

// Token embedding lookup from cuda-q4-g32-u4off8-v1. token_id is read from
// d_step_params[0] so a captured CUDA Graph stays valid for every token.
template<bool F16SC>
__global__ void embed_q4_0(
    const uint8_t* __restrict__ pw,
    const void* __restrict__ scales,
    float* __restrict__ out,
    const int32_t* __restrict__ step_params,
    int32_t token_id_fallback,
    int32_t hidden_size
) {
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int num_pairs = hidden_size >> 1;
    if (pair >= num_pairs) {
        return;
    }
    int32_t token_id = (step_params != nullptr) ? step_params[0] : token_id_fallback;
    int num_groups = hidden_size >> 5;
    int col_even = pair << 1;
    int g = col_even >> 5;
    uint8_t byte_val = pw[(size_t)token_id * (size_t)num_pairs + (size_t)pair];
    float sc = lev_ld_scale<F16SC>(scales, (size_t)token_id * (size_t)num_groups + (size_t)g);
    int qe = (int)(byte_val & 0x0Fu) - 8;
    int qo = (int)(byte_val >> 4) - 8;
    out[col_even] = (float)qe * sc;
    out[col_even + 1] = (float)qo * sc;
}

// Fused RMSNorm + warp-parallel int8 quantization (single 256-thread block).
// Removes the xn[] global round-trip and one quant_x launch per norm.
extern "C" __global__ void rmsnorm_quant_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t n,
    float eps
) {
    __shared__ float warp_sums[8];
    __shared__ int8_t s_q[8][32];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = x[i];
        sum_sq += v * v;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, o);
    }
    if (lane == 0) {
        warp_sums[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, o);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(v / (float)n + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    int num_groups = n >> 5;
    for (int g = wid; g < num_groups; g += 8) {
        int i = g * 32 + lane;
        float val = x[i] * inv_rms * weight[i];
        warp_quantize_group32(val, lane, g, s_q[wid], qxe, qxo, sx, sumq);
    }
}

// NeoX half-split RoPE on Q & K + FP16 KV-cache append.
// inv_freq[] is precomputed once; pos is read from d_step_params[1].
extern "C" __global__ void rope_and_kv_store(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_cache_layer,
    __half* __restrict__ v_cache_layer,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ step_params,
    int32_t pos_fallback,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float rope_theta
) {
    int half_dim = head_dim >> 1;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total_q_pairs = n_heads * half_dim;
    int total_kv_pairs = n_kv_heads * half_dim;
    if (idx >= total_q_pairs) {
        return;
    }

    int32_t pos = (step_params != nullptr) ? step_params[1] : pos_fallback;
    int h = idx / half_dim;
    int i = idx - h * half_dim;
    float freq = (inv_freq != nullptr)
        ? inv_freq[i]
        : (1.0f / powf(rope_theta, (2.0f * (float)i) / (float)head_dim));
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim;
    float x0 = q[base + i];
    float x1 = q[base + i + half_dim];
    q[base + i] = x0 * c - x1 * s;
    q[base + i + half_dim] = x0 * s + x1 * c;

    if (idx < total_kv_pairs) {
        float k0 = k[base + i];
        float k1 = k[base + i + half_dim];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;

        size_t kv_stride = (size_t)n_kv_heads * (size_t)head_dim;
        size_t dst = (size_t)pos * kv_stride + (size_t)base;
        k_cache_layer[dst + i] = __float2half(rk0);
        k_cache_layer[dst + i + half_dim] = __float2half(rk1);
        v_cache_layer[dst + i] = __float2half(v[base + i]);
        v_cache_layer[dst + i + half_dim] = __float2half(v[base + i + half_dim]);
    }
}

// Fused GQA single-token decode attention + warp-parallel int8 quantization.
// One block per Q head (blockDim.x = head_dim). With head_dim % 32 == 0 each
// warp holds exactly one 32-element output group and quantizes in-register.
extern "C" __global__ void attn_decode_gqa_quant(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_layer,
    const __half* __restrict__ v_cache_layer,
    float* __restrict__ out_fallback,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    const int32_t* __restrict__ step_params,
    int32_t seq_len_fallback,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t fuse_quant
) {
    int qh = (int)blockIdx.x;
    if (qh >= n_heads) {
        return;
    }
    int d = (int)threadIdx.x;
    int lane = d & 31;
    int wid = d >> 5;
    int num_warps = (int)blockDim.x >> 5;

    __shared__ float warp_sums[8];
    __shared__ float s_score;
    __shared__ int8_t s_q[8][32];

    int32_t seq_len = (step_params != nullptr) ? (step_params[1] + 1) : seq_len_fallback;
    int gqa_ratio = n_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;
    float q_val = q[qh * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);

    size_t kv_token_stride = (size_t)n_kv_heads * (size_t)head_dim;
    size_t kv_head_off = (size_t)kvh * (size_t)head_dim + (size_t)d;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t off = (size_t)t * kv_token_stride + kv_head_off;
        float prod = q_val * __half2float(k_cache_layer[off]);

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            prod += __shfl_down_sync(0xffffffffu, prod, o);
        }
        if (lane == 0) {
            warp_sums[wid] = prod;
        }
        __syncthreads();

        if (wid == 0) {
            float v = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                s_score = v * inv_sqrt_hd;
            }
        }
        __syncthreads();

        float score = s_score;
        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m);
        float exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * __half2float(v_cache_layer[off]);
        m = new_m;
    }

    float out_val = acc / l;
    if (fuse_quant != 0) {
        int g = ((qh * head_dim) >> 5) + wid;
        warp_quantize_group32(out_val, lane, g, s_q[wid], qxe, qxo, sx, sumq);
    } else {
        out_fallback[qh * head_dim + d] = out_val;
    }
}

// SwiGLU + warp-parallel quant (legacy non-fused path).
extern "C" __global__ void swiglu_quant_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t num_groups
) {
    __shared__ int8_t s_q[8][32];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = (int)blockIdx.x * 8 + wid;
    if (g >= num_groups) {
        return;
    }
    int i = g * 32 + lane;
    float gv = gate[i];
    float uv = up[i];
    float val = (gv / (1.0f + expf(-gv))) * uv;
    warp_quantize_group32(val, lane, g, s_q[wid], qxe, qxo, sx, sumq);
}

// Standalone single-block argmax (legacy path).
extern "C" __global__ void argmax_f32(
    const float* __restrict__ x,
    int32_t* __restrict__ out_idx,
    int32_t n
) {
    __shared__ float warp_vals[8];
    __shared__ int32_t warp_idxs[8];

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, o);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        warp_vals[wid] = best_v;
        warp_idxs[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? warp_vals[lane] : -1e38f;
        int32_t idx = (lane < 8) ? warp_idxs[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o);
            int32_t oi = __shfl_down_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            out_idx[0] = idx;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. C-callable descriptor, launch helpers and CUDA-Graph decode session
// ---------------------------------------------------------------------------

// Plain C-layout structs (declared at C++ scope so template launch helpers below are valid).

struct LevLayerWeights {
    const float* attn_norm;
    const void* wq_pw;
    const void* wq_sc;   // fp16 scales if LevModelDesc.scales_f16 != 0, else fp32
    const float* bq;
    const void* wk_pw;
    const void* wk_sc;
    const float* bk;
    const void* wv_pw;
    const void* wv_sc;
    const float* bv;
    const void* wo_pw;
    const void* wo_sc;
    const float* ffn_norm;
    const void* wgate_pw;
    const void* wgate_sc;
    const void* wup_pw;
    const void* wup_sc;
    const void* wdown_pw;
    const void* wdown_sc;
};

// Cycle 2: per-shape kernel schedule baked into the decode session.
// -1 selects the current baseline launcher; otherwise a (R, U) candidate id
// (LEV_MAX_CAND values) with an explicit warps/block for the standalone matvec.
// The gate/up candidate derives WPB = 32/R from the candidate id.
struct LevKernelSched {
    int32_t matvec_wo_cand;    // q4_matvec, m = hidden_size, k = q_dim
    int32_t matvec_wo_wpb;
    int32_t matvec_down_cand;  // q4_matvec, m = hidden_size, k = intermediate_size
    int32_t matvec_down_wpb;
    int32_t gate_up_cand;      // q4_gate_up_swiglu, m = intermediate_size, k = hidden_size
};

struct LevModelDesc {
    int32_t n_layers;
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t max_seq;
    float rms_eps;
    float rope_theta;
    int32_t scales_f16;   // 1: all *_sc pointers are fp16, 0: fp32

    const void* tok_emb_pw;
    const void* tok_emb_sc;
    const float* out_norm;
    const void* lm_head_pw;
    const void* lm_head_sc;
    const LevLayerWeights* layers;

    // Device scratch buffers
    float* x;           // [hidden_size]
    float* xn;          // [hidden_size] (legacy scratch, unused by the fused path)
    float* q;           // [n_heads * head_dim]
    float* k;           // [n_kv_heads * head_dim]
    float* v;           // [n_kv_heads * head_dim]
    float* attn_out;    // [n_heads * head_dim]
    float* gate;        // [intermediate_size] (legacy path only)
    float* up;          // [intermediate_size] (legacy path only)
    float* logits;      // [vocab_size]
    int32_t* next_tok;  // [1]

    // Quantization scratch sized for max(hidden_size, intermediate_size) / 32
    int32_t* qxe;
    int32_t* qxo;
    float* sx;
    int32_t* sumq;

    // FP16 KV cache: [n_layers, max_seq, n_kv_heads, head_dim]
    void* k_cache;
    void* v_cache;

    // Cycle 2 kernel candidates selected by the qualification harness.
    LevKernelSched sched;
};

static inline void launch_quant_x(
    const float* x,
    int32_t* qxe,
    int32_t* qxo,
    float* sx,
    int32_t* sumq,
    int32_t k,
    cudaStream_t stream
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t blocks = (ng + LEV_QUANT_BLOCK_THREADS - 1) / LEV_QUANT_BLOCK_THREADS;
    quant_x<<<blocks, LEV_QUANT_BLOCK_THREADS, 0, stream>>>(x, qxe, qxo, sx, sumq, ng);
}

// For small-M projections (M <= 2048, e.g. Wo/Wdown at 1536), R=4 rows/warp
// with 2 warps/block yields 192 blocks across all 40 T4 SMs (identical per-row
// accumulation order to R=8). For large-M (M > 2048), R=8 with 8 warps/block.
template<int R, int WPB, bool F16SC>
static inline void launch_dp4a_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    cudaStream_t stream
) {
    int32_t warps = (m + R - 1) / R;
    int32_t blocks = (warps + WPB - 1) / WPB;
    dp4a_rows_r8<R, F16SC><<<blocks, WPB * 32, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y
    );
}

static inline void launch_dp4a(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    if (m <= 2048) {
        if (scales_f16) {
            launch_dp4a_t<4, 2, true>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        } else {
            launch_dp4a_t<4, 2, false>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        }
    } else {
        if (scales_f16) {
            launch_dp4a_t<LEV_DP4A_R, 8, true>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        } else {
            launch_dp4a_t<LEV_DP4A_R, 8, false>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        }
    }
}

// Fused Q/K/V. R=4 with 2 warps/block -> 256 blocks for 2048 QKV rows on T4.
template<bool F16SC>
static inline void launch_dp4a_qkv_t(
    const LevLayerWeights& lw,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* q_out,
    float* k_out,
    float* v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t k,
    cudaStream_t stream
) {
    constexpr int R = 4;
    constexpr int WPB = 2;
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t q_warps = (q_dim + R - 1) / R;
    int32_t kv_warps = (kv_dim + R - 1) / R;
    int32_t blocks = (q_warps + 2 * kv_warps + WPB - 1) / WPB;
    dp4a_qkv<R, F16SC><<<blocks, WPB * 32, 0, stream>>>(
        (const uint4*)lw.wq_pw, lw.wq_sc, lw.bq,
        (const uint4*)lw.wk_pw, lw.wk_sc, lw.bk,
        (const uint4*)lw.wv_pw, lw.wv_sc, lw.bv,
        qxe, qxo, sx, sumq,
        q_out, k_out, v_out,
        q_dim, kv_dim, q_warps, kv_warps, ng
    );
}

static inline void launch_dp4a_qkv(
    const LevLayerWeights& lw,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* q_out,
    float* k_out,
    float* v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t k,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (scales_f16) {
        launch_dp4a_qkv_t<true>(lw, qxe, qxo, sx, sumq, q_out, k_out, v_out, q_dim, kv_dim, k, stream);
    } else {
        launch_dp4a_qkv_t<false>(lw, qxe, qxo, sx, sumq, q_out, k_out, v_out, q_dim, kv_dim, k, stream);
    }
}

static inline void launch_gate_up_swiglu_quant(
    const LevLayerWeights& lw,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
    int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
    if (scales_f16) {
        dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, stream>>>(
            (const uint4*)lw.wgate_pw, lw.wgate_sc,
            (const uint4*)lw.wup_pw, lw.wup_sc,
            qxe_in, qxo_in, sx_in, sumq_in,
            qxe_out, qxo_out, sx_out, sumq_out, ng_d
        );
    } else {
        dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, stream>>>(
            (const uint4*)lw.wgate_pw, lw.wgate_sc,
            (const uint4*)lw.wup_pw, lw.wup_sc,
            qxe_in, qxo_in, sx_in, sumq_in,
            qxe_out, qxo_out, sx_out, sumq_out, ng_d
        );
    }
}

// ---------------------------------------------------------------------------
// Cycle 2 launchers: runtime dispatch over the bounded (R, U) candidate ids.
// WPB is supplied by the caller (the candidate set sweeps NW = warps/block).
// ---------------------------------------------------------------------------

template<int R, int U, bool F16SC>
static inline void launch_dp4a_ru_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    int32_t wpb,
    cudaStream_t stream
) {
    int32_t warps = (m + R - 1) / R;
    int32_t blocks = (warps + wpb - 1) / wpb;
    dp4a_rows_ru<R, U, F16SC><<<blocks, wpb * 32, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y
    );
}

static inline void launch_dp4a_ru(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (wpb < 1) {
        wpb = 1;
    }
#define LEV_DISPATCH_MATVEC(RR, UU)                                              \
    case lev_cand_id(RR, UU):                                                    \
        if (scales_f16) {                                                        \
            launch_dp4a_ru_t<RR, UU, true>(                                      \
                pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, wpb, stream \
            );                                                                   \
        } else {                                                                 \
            launch_dp4a_ru_t<RR, UU, false>(                                     \
                pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, wpb, stream \
            );                                                                   \
        }                                                                        \
        break;

    switch (cand) {
        LEV_DISPATCH_MATVEC(2, 1)
        LEV_DISPATCH_MATVEC(2, 2)
        LEV_DISPATCH_MATVEC(2, 4)
        LEV_DISPATCH_MATVEC(4, 1)
        LEV_DISPATCH_MATVEC(4, 2)
        LEV_DISPATCH_MATVEC(4, 4)
        LEV_DISPATCH_MATVEC(8, 1)
        LEV_DISPATCH_MATVEC(8, 2)
        LEV_DISPATCH_MATVEC(8, 4)
        LEV_DISPATCH_MATVEC(16, 1)
        LEV_DISPATCH_MATVEC(16, 2)
        LEV_DISPATCH_MATVEC(16, 4)
        default:
            launch_dp4a(pw, sc, qxe, qxo, sx, sumq, bias, y, m,
                        ng * LEV_Q4_GROUP_SIZE, add_to_y, scales_f16, stream);
            break;
    }
#undef LEV_DISPATCH_MATVEC
}

template<int R, int U, bool F16SC>
static inline void launch_gate_up_ru_t(
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t ng_i,
    int32_t ng_d,
    cudaStream_t stream
) {
    constexpr int WPB = 32 / R;
    dp4a_gate_up_swiglu_quant_ru<R, U, F16SC><<<ng_i, WPB * 32, 0, stream>>>(
        (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
        qxe_in, qxo_in, sx_in, sumq_in,
        qxe_out, qxo_out, sx_out, sumq_out, ng_d
    );
}

static inline void launch_gate_up_ru(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
    int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
#define LEV_DISPATCH_GATE_UP(RR, UU)                                             \
    case lev_cand_id(RR, UU):                                                    \
        if (scales_f16) {                                                        \
            launch_gate_up_ru_t<RR, UU, true>(                                   \
                wg_pw, wg_sc, wu_pw, wu_sc, qxe_in, qxo_in, sx_in, sumq_in,      \
                qxe_out, qxo_out, sx_out, sumq_out, ng_i, ng_d, stream           \
            );                                                                   \
        } else {                                                                 \
            launch_gate_up_ru_t<RR, UU, false>(                                  \
                wg_pw, wg_sc, wu_pw, wu_sc, qxe_in, qxo_in, sx_in, sumq_in,      \
                qxe_out, qxo_out, sx_out, sumq_out, ng_i, ng_d, stream           \
            );                                                                   \
        }                                                                        \
        break;

    switch (cand) {
        LEV_DISPATCH_GATE_UP(2, 1)
        LEV_DISPATCH_GATE_UP(2, 2)
        LEV_DISPATCH_GATE_UP(2, 4)
        LEV_DISPATCH_GATE_UP(4, 1)
        LEV_DISPATCH_GATE_UP(4, 2)
        LEV_DISPATCH_GATE_UP(4, 4)
        LEV_DISPATCH_GATE_UP(8, 1)
        LEV_DISPATCH_GATE_UP(8, 2)
        LEV_DISPATCH_GATE_UP(8, 4)
        LEV_DISPATCH_GATE_UP(16, 1)
        LEV_DISPATCH_GATE_UP(16, 2)
        LEV_DISPATCH_GATE_UP(16, 4)
        default:
            if (scales_f16) {
                dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, stream>>>(
                    (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                    qxe_in, qxo_in, sx_in, sumq_in,
                    qxe_out, qxo_out, sx_out, sumq_out, ng_d
                );
            } else {
                dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, stream>>>(
                    (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                    qxe_in, qxo_in, sx_in, sumq_in,
                    qxe_out, qxo_out, sx_out, sumq_out, ng_d
                );
            }
            break;
    }
#undef LEV_DISPATCH_GATE_UP
}

// LM head + 2-stage argmax. R=8, 8 warps/block -> 64 rows/block -> 2374 blocks.
template<bool F16SC>
static inline void launch_lm_head_argmax_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* logits,
    float* block_max_vals,
    int32_t* block_max_idxs,
    int32_t* next_tok,
    int32_t vocab_size,
    int32_t hidden_size,
    cudaStream_t stream
) {
    constexpr int R = LEV_DP4A_R;
    int32_t ng = hidden_size / LEV_Q4_GROUP_SIZE;
    int32_t blocks = (vocab_size + 8 * R - 1) / (8 * R);
    dp4a_lm_head_argmax<R, F16SC><<<blocks, 256, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq,
        logits, block_max_vals, block_max_idxs, vocab_size, ng
    );
    argmax_stage2<<<1, 256, 0, stream>>>(block_max_vals, block_max_idxs, next_tok, blocks);
}

static inline void launch_lm_head_argmax(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* logits,
    float* block_max_vals,
    int32_t* block_max_idxs,
    int32_t* next_tok,
    int32_t vocab_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (scales_f16) {
        launch_lm_head_argmax_t<true>(pw, sc, qxe, qxo, sx, sumq, logits, block_max_vals,
                                      block_max_idxs, next_tok, vocab_size, hidden_size, stream);
    } else {
        launch_lm_head_argmax_t<false>(pw, sc, qxe, qxo, sx, sumq, logits, block_max_vals,
                                       block_max_idxs, next_tok, vocab_size, hidden_size, stream);
    }
}

// ---------------------------------------------------------------------------
// 8. Stateful CUDA-Graph decode session (primary fast path)
// ---------------------------------------------------------------------------

// Fill step i>0 token/pos from the previous step on-device argmax.
// Step 0 token/pos come from the launch-time pinned H2D copy.
__global__ void advance_step_params(
    int32_t* __restrict__ step_params,
    const int32_t* __restrict__ base_pos,
    const int32_t* __restrict__ prev_tok,
    int32_t step
) {
    step_params[0] = prev_tok[0];
    step_params[1] = base_pos[0] + step;
}

extern "C" {

// A session can capture K decode steps into one CUDA Graph (K = steps_per_launch).
// The graph is launched once per K tokens, so the per-token host cost
// (ctypes call + cudaGraphLaunch + cudaStreamSynchronize) is paid K times less
// often. Step i>0 reads its token from the previous step's on-device argmax and
// its position from the step-0 position written by the launch-time H2D copy.
static constexpr int LEV_MAX_STEPS = 16;

struct LevDecodeSession {
    LevModelDesc desc;
    LevLayerWeights* layers_copy;

    cudaStream_t stream;
    int32_t steps_per_launch; // K in [1, LEV_MAX_STEPS]
    int32_t* d_step_params;   // device [LEV_MAX_STEPS * 2]: {token_id, pos} per step
    int32_t* h_step_params;   // pinned host [LEV_MAX_STEPS * 2]
    int32_t* d_next_toks;     // device [LEV_MAX_STEPS]: per-step greedy argmax
    int32_t* h_next_toks;     // pinned host [LEV_MAX_STEPS]
    float* d_inv_freq;        // device [head_dim / 2]
    float* d_argmax_vals;     // device [lm_blocks]
    int32_t* d_argmax_idxs;   // device [lm_blocks]
    int32_t lm_blocks;

    // Second activation-quant buffer: gate/up/swiglu writes it, Wdown reads it,
    // so it never aliases the buffer the current layer's input came from.
    int32_t* qxe2;
    int32_t* qxo2;
    float* sx2;
    int32_t* sumq2;

    cudaGraphExec_t graph_logits;
    int32_t graph_enabled;
    int32_t graph_captured;
};

// Enqueue one full decode step on s->stream. All pointers are baked into the
// captured graph; only d_step_params contents change between launches.
// step_idx selects which {token, pos} pair and which next_tok slot this step
// uses inside a multi-step capture (0 for single-step launches).
static void lev_launch_session_ops(LevDecodeSession* s, int32_t compute_logits, int32_t step_idx) {
    const LevModelDesc* m = &s->desc;
    cudaStream_t stream = s->stream;
    int32_t* step_params = s->d_step_params + (size_t)step_idx * 2;
    int32_t* next_tok = s->d_next_toks + step_idx;
    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const int32_t fuse_attn_quant = ((m->head_dim & 31) == 0) ? 1 : 0;
    const int32_t f16 = m->scales_f16;

    // 1. Token embedding -> x
    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        if (f16) {
            embed_q4_0<true><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, step_params, 0, D
            );
        } else {
            embed_q4_0<false><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, step_params, 0, D
            );
        }
    }

    // 2. Transformer layers: 8 kernels each
    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        __half* kc = (__half*)m->k_cache + (size_t)l * kv_layer_elems;
        __half* vc = (__half*)m->v_cache + (size_t)l * kv_layer_elems;

        // 2a. Pre-attention RMSNorm + quant -> buffer A
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );

        // 2b. Fused Q + K + V projection
        launch_dp4a_qkv(
            lw, m->qxe, m->qxo, m->sx, m->sumq,
            m->q, m->k, m->v, q_dim, kv_dim, D, f16, stream
        );

        // 2c. RoPE + FP16 KV-cache append (pos from d_step_params[1])
        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            rope_and_kv_store<<<blocks, 256, 0, stream>>>(
                m->q, m->k, m->v, kc, vc, s->d_inv_freq,
                step_params, 0,
                m->n_heads, m->n_kv_heads, m->head_dim, m->rope_theta
            );
        }

        // 2d. Fused GQA attention + quant -> buffer A
        attn_decode_gqa_quant<<<m->n_heads, m->head_dim, 0, stream>>>(
            m->q, kc, vc, m->attn_out,
            m->qxe, m->qxo, m->sx, m->sumq,
            step_params, 1,
            m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
        );
        if (!fuse_attn_quant) {
            launch_quant_x(m->attn_out, m->qxe, m->qxo, m->sx, m->sumq, q_dim, stream);
        }

        // 2e. Attention output projection + residual add into x
        if (m->sched.matvec_wo_cand < 0) {
            launch_dp4a(
                lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, m->x, D, q_dim, 1, f16, stream
            );
        } else {
            launch_dp4a_ru(
                m->sched.matvec_wo_cand, m->sched.matvec_wo_wpb,
                lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, m->x, D, q_dim / LEV_Q4_GROUP_SIZE, 1, f16, stream
            );
        }

        // 2f. Pre-MLP RMSNorm + quant -> buffer A
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );

        // 2g. Fused Gate + Up + SwiGLU + quant (buffer A -> buffer B)
        if (m->sched.gate_up_cand < 0) {
            launch_gate_up_swiglu_quant(
                lw, m->qxe, m->qxo, m->sx, m->sumq,
                s->qxe2, s->qxo2, s->sx2, s->sumq2,
                I, D, f16, stream
            );
        } else {
            launch_gate_up_ru(
                m->sched.gate_up_cand,
                lw.wgate_pw, lw.wgate_sc, lw.wup_pw, lw.wup_sc,
                m->qxe, m->qxo, m->sx, m->sumq,
                s->qxe2, s->qxo2, s->sx2, s->sumq2,
                I, D, f16, stream
            );
        }

        // 2h. Down projection (buffer B) + residual add into x
        if (m->sched.matvec_down_cand < 0) {
            launch_dp4a(
                lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
                nullptr, m->x, D, I, 1, f16, stream
            );
        } else {
            launch_dp4a_ru(
                m->sched.matvec_down_cand, m->sched.matvec_down_wpb,
                lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
                nullptr, m->x, D, I / LEV_Q4_GROUP_SIZE, 1, f16, stream
            );
        }
    }

    // 3. Final RMSNorm + fused LM head + 2-stage greedy argmax
    if (compute_logits != 0) {
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, m->out_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_lm_head_argmax(
            m->lm_head_pw, m->lm_head_sc,
            m->qxe, m->qxo, m->sx, m->sumq,
            m->logits, s->d_argmax_vals, s->d_argmax_idxs, next_tok,
            m->vocab_size, D, f16, stream
        );
    }
}

int lev_session_destroy(void* session_ptr);

int lev_session_create_k(
    const LevModelDesc* m,
    int32_t enable_graph,
    int32_t steps_per_launch,
    void** out_session
) {
    if (m == nullptr || out_session == nullptr || m->layers == nullptr || m->n_layers <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (steps_per_launch < 1 || steps_per_launch > LEV_MAX_STEPS) {
        return (int)cudaErrorInvalidValue;
    }
    *out_session = nullptr;

    LevDecodeSession* s = (LevDecodeSession*)calloc(1, sizeof(LevDecodeSession));
    if (s == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    s->desc = *m;
    s->graph_enabled = enable_graph ? 1 : 0;
    s->graph_captured = 0;
    s->steps_per_launch = steps_per_launch;

    size_t layers_bytes = (size_t)m->n_layers * sizeof(LevLayerWeights);
    s->layers_copy = (LevLayerWeights*)malloc(layers_bytes);
    if (s->layers_copy == nullptr) {
        free(s);
        return (int)cudaErrorMemoryAllocation;
    }
    memcpy(s->layers_copy, m->layers, layers_bytes);
    s->desc.layers = s->layers_copy;

    cudaError_t err = cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    int32_t half_dim = m->head_dim >> 1;
    int32_t ng_i = m->intermediate_size / LEV_Q4_GROUP_SIZE;
    s->lm_blocks = (m->vocab_size + 8 * LEV_DP4A_R - 1) / (8 * LEV_DP4A_R);

    if ((err = cudaMalloc((void**)&s->d_step_params, (size_t)LEV_MAX_STEPS * 2 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_step_params, (size_t)LEV_MAX_STEPS * 2 * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_next_toks, (size_t)LEV_MAX_STEPS * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_next_toks, (size_t)LEV_MAX_STEPS * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_inv_freq, (size_t)half_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_vals, (size_t)s->lm_blocks * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_idxs, (size_t)s->lm_blocks * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxe2, (size_t)ng_i * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxo2, (size_t)ng_i * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sx2, (size_t)ng_i * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sumq2, (size_t)ng_i * sizeof(int32_t))) != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    // Precompute RoPE inv_freq once (same powf expression as the inline kernel).
    int32_t freq_blocks = (half_dim + 127) / 128;
    init_rope_inv_freq<<<freq_blocks, 128, 0, s->stream>>>(
        s->d_inv_freq, half_dim, m->head_dim, m->rope_theta
    );
    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    *out_session = (void*)s;
    return 0;
}

int lev_session_create(
    const LevModelDesc* m,
    int32_t enable_graph,
    void** out_session
) {
    return lev_session_create_k(m, enable_graph, 1, out_session);
}

// Capture K decode steps + the H2D/D2H copies into one graph. The graph is
// replayed once per K tokens; only the launch-time H2D contents change.
static cudaError_t lev_capture_graph(LevDecodeSession* s) {
    cudaStream_t stream = s->stream;
    const int32_t K = s->steps_per_launch;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        return err;
    }
    (void)cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream
    );
    for (int32_t i = 0; i < K; ++i) {
        if (i > 0) {
            advance_step_params<<<1, 1, 0, stream>>>(
                s->d_step_params + (size_t)i * 2, s->d_step_params + 1,
                s->d_next_toks + (i - 1), i
            );
        }
        lev_launch_session_ops(s, 1, i);
    }
    (void)cudaMemcpyAsync(
        s->h_next_toks, s->d_next_toks, (size_t)K * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream
    );
    cudaGraph_t graph = nullptr;
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return err;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph_logits, graph, 0);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    cudaError_t inst_err = cudaGraphInstantiateWithFlags(&s->graph_logits, graph, 0);
#else
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph_logits, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess) {
        return inst_err;
    }
    s->graph_captured = 1;
    return cudaSuccess;
}

// Launch one K-step graph (or K single steps when graphs are unavailable).
// out_tokens receives all K greedy tokens; the caller feeds the last one back.
int lev_session_step_k(
    void* session_ptr,
    int32_t token_id,
    int32_t pos,
    int32_t* out_tokens
) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    const int32_t K = s->steps_per_launch;
    if (pos < 0 || pos + K > s->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }

    if (s->graph_enabled && !s->graph_captured) {
        cudaError_t sync_err = cudaStreamSynchronize(s->stream);
        if (sync_err != cudaSuccess) {
            return (int)sync_err;
        }
        cudaError_t cap_err = lev_capture_graph(s);
        if (cap_err != cudaSuccess) {
            s->graph_enabled = 0;
            (void)cudaGetLastError();
        }
    }

    if (s->graph_captured) {
        volatile int32_t* h = s->h_step_params;
        h[0] = token_id;
        h[1] = pos;
        cudaError_t err = cudaGraphLaunch(s->graph_logits, s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        if (out_tokens != nullptr) {
            volatile int32_t* hout = s->h_next_toks;
            for (int32_t i = 0; i < K; ++i) {
                out_tokens[i] = hout[i];
            }
        }
        return 0;
    }

    // Fallback: K sequential single steps; the host feeds each token.
    int32_t tok = token_id;
    for (int32_t i = 0; i < K; ++i) {
        volatile int32_t* h = s->h_step_params;
        h[0] = tok;
        h[1] = pos + i;
        cudaError_t err = cudaMemcpyAsync(
            s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
            cudaMemcpyHostToDevice, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        lev_launch_session_ops(s, 1, 0);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaMemcpyAsync(
            s->h_next_toks, s->d_next_toks, sizeof(int32_t),
            cudaMemcpyDeviceToHost, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        tok = s->h_next_toks[0];
        if (out_tokens != nullptr) {
            out_tokens[i] = tok;
        }
    }
    return 0;
}

int lev_session_step(
    void* session_ptr,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    int32_t* out_next_tok
) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    if (pos < 0 || pos >= s->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }

    // Non-final prefill tokens: enqueue and return without any host sync.
    if (compute_logits == 0) {
        set_step_params<<<1, 1, 0, s->stream>>>(s->d_step_params, token_id, pos);
        lev_launch_session_ops(s, 0, 0);
        return (int)cudaGetLastError();
    }

    // K=1 sessions use the captured graph. K>1 sessions run a single
    // non-graph step (prefill) instead of their multi-step decode graph.
    if (s->steps_per_launch == 1) {
        return lev_session_step_k(s, token_id, pos, out_next_tok);
    }

    volatile int32_t* h = s->h_step_params;
    h[0] = token_id;
    h[1] = pos;
    cudaError_t err = cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    lev_launch_session_ops(s, 1, 0);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaMemcpyAsync(
        s->h_next_toks, s->d_next_toks, sizeof(int32_t),
        cudaMemcpyDeviceToHost, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (out_next_tok != nullptr) {
        *out_next_tok = s->h_next_toks[0];
    }
    return 0;
}

int lev_session_read_logits(void* session_ptr, float* host_dst) {
    if (session_ptr == nullptr || host_dst == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    size_t bytes = (size_t)s->desc.vocab_size * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(
        host_dst, s->desc.logits, bytes, cudaMemcpyDeviceToHost, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_session_sync(void* session_ptr) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_session_graph_active(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    return s->graph_captured ? 1 : 0;
}

int lev_session_destroy(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    if (s->stream != nullptr) {
        cudaStreamSynchronize(s->stream);
    }
    if (s->graph_captured && s->graph_logits != nullptr) {
        cudaGraphExecDestroy(s->graph_logits);
    }
    if (s->stream != nullptr) {
        cudaStreamDestroy(s->stream);
    }
    if (s->d_step_params != nullptr) cudaFree(s->d_step_params);
    if (s->h_step_params != nullptr) cudaFreeHost(s->h_step_params);
    if (s->d_next_toks != nullptr) cudaFree(s->d_next_toks);
    if (s->h_next_toks != nullptr) cudaFreeHost(s->h_next_toks);
    if (s->d_inv_freq != nullptr) cudaFree(s->d_inv_freq);
    if (s->d_argmax_vals != nullptr) cudaFree(s->d_argmax_vals);
    if (s->d_argmax_idxs != nullptr) cudaFree(s->d_argmax_idxs);
    if (s->qxe2 != nullptr) cudaFree(s->qxe2);
    if (s->qxo2 != nullptr) cudaFree(s->qxo2);
    if (s->sx2 != nullptr) cudaFree(s->sx2);
    if (s->sumq2 != nullptr) cudaFree(s->sumq2);
    if (s->layers_copy != nullptr) free(s->layers_copy);
    free(s);
    return 0;
}

// Backward-compatible stateless single-step launcher (same fused kernels, no
// graph). It always uses the baseline launchers; the qualified decode path is
// the CUDA-Graph session (lev_session_*), which reads LevModelDesc.sched.
int lev_decode_step(
    const LevModelDesc* m,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    void* stream_ptr
) {
    if (m == nullptr || pos < 0 || pos >= m->max_seq) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const int32_t fuse_attn_quant = ((m->head_dim & 31) == 0) ? 1 : 0;
    const int32_t f16 = m->scales_f16;

    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        if (f16) {
            embed_q4_0<true><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, nullptr, token_id, D
            );
        } else {
            embed_q4_0<false><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, nullptr, token_id, D
            );
        }
    }

    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        __half* kc = (__half*)m->k_cache + (size_t)l * kv_layer_elems;
        __half* vc = (__half*)m->v_cache + (size_t)l * kv_layer_elems;

        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_dp4a_qkv(
            lw, m->qxe, m->qxo, m->sx, m->sumq,
            m->q, m->k, m->v, q_dim, kv_dim, D, f16, stream
        );

        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            rope_and_kv_store<<<blocks, 256, 0, stream>>>(
                m->q, m->k, m->v, kc, vc, nullptr, nullptr, pos,
                m->n_heads, m->n_kv_heads, m->head_dim, m->rope_theta
            );
        }

        attn_decode_gqa_quant<<<m->n_heads, m->head_dim, 0, stream>>>(
            m->q, kc, vc, m->attn_out,
            m->qxe, m->qxo, m->sx, m->sumq,
            nullptr, pos + 1,
            m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
        );
        if (!fuse_attn_quant) {
            launch_quant_x(m->attn_out, m->qxe, m->qxo, m->sx, m->sumq, q_dim, stream);
        }

        launch_dp4a(
            lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
            nullptr, m->x, D, q_dim, 1, f16, stream
        );

        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_dp4a(lw.wgate_pw, lw.wgate_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    nullptr, m->gate, I, D, 0, f16, stream);
        launch_dp4a(lw.wup_pw, lw.wup_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    nullptr, m->up, I, D, 0, f16, stream);
        {
            int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
            int32_t blocks = (ng_i + 7) / 8;
            swiglu_quant_f32<<<blocks, 256, 0, stream>>>(
                m->gate, m->up, m->qxe, m->qxo, m->sx, m->sumq, ng_i
            );
        }
        launch_dp4a(lw.wdown_pw, lw.wdown_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    nullptr, m->x, D, I, 1, f16, stream);
    }

    if (compute_logits != 0) {
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, m->out_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_dp4a(
            m->lm_head_pw, m->lm_head_sc,
            m->qxe, m->qxo, m->sx, m->sumq,
            nullptr, m->logits, m->vocab_size, D, 0, f16, stream
        );
        argmax_f32<<<1, 256, 0, stream>>>(m->logits, m->next_tok, m->vocab_size);
    }

    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Cycle 2 per-shape qualification entry points.
//
// cand < 0 runs the current baseline launcher (the oracle). cand >= 0 selects
// a bounded (R, U) candidate; for the standalone matvec `wpb` is the swept
// warps/block, for gate/up it is derived from R (32/R warps cover the block's
// 32 output rows). Timed launches use CUDA events around `reps` back-to-back
// launches on the default stream, which is the same serialization the decode
// graph sees.
// ---------------------------------------------------------------------------

int lev_q4_matvec_run(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    if (cand < 0) {
        launch_dp4a(pw, sc, qxe, qxo, sx, sumq, bias, y, m, k, add_to_y,
                    scales_f16, 0);
    } else {
        launch_dp4a_ru(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng,
                       add_to_y, scales_f16, 0);
    }
    return (int)cudaGetLastError();
}

int lev_q4_matvec_bench(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16,
    int32_t reps,
    float* out_ms
) {
    if (out_ms == nullptr || reps <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    *out_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaError_t err = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return (int)err;
    }
    // Warm the instruction cache and the launch path before timing.
    int rc = lev_q4_matvec_run(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y,
                               m, k, add_to_y, scales_f16);
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return (int)err;
    }
    for (int32_t i = 0; i < reps; ++i) {
        int rc2 = lev_q4_matvec_run(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y,
                                    m, k, add_to_y, scales_f16);
        if (rc2 != 0) {
            err = (cudaError_t)rc2;
            break;
        }
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(stop, 0);
    }
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(stop);
    }
    if (err == cudaSuccess) {
        err = cudaEventElapsedTime(out_ms, start, stop);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return (int)err;
}

int lev_gate_up_run(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16
) {
    if (cand < 0) {
        int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
        int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
        if (scales_f16) {
            dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, 0>>>(
                (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                qxe_in, qxo_in, sx_in, sumq_in,
                qxe_out, qxo_out, sx_out, sumq_out, ng_d
            );
        } else {
            dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, 0>>>(
                (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                qxe_in, qxo_in, sx_in, sumq_in,
                qxe_out, qxo_out, sx_out, sumq_out, ng_d
            );
        }
    } else {
        launch_gate_up_ru(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                          qxe_in, qxo_in, sx_in, sumq_in,
                          qxe_out, qxo_out, sx_out, sumq_out,
                          intermediate_size, hidden_size, scales_f16, 0);
    }
    return (int)cudaGetLastError();
}

int lev_gate_up_bench(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    int32_t reps,
    float* out_ms
) {
    if (out_ms == nullptr || reps <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    *out_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaError_t err = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return (int)err;
    }
    int rc = lev_gate_up_run(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                             qxe_in, qxo_in, sx_in, sumq_in,
                             qxe_out, qxo_out, sx_out, sumq_out,
                             intermediate_size, hidden_size, scales_f16);
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return (int)err;
    }
    for (int32_t i = 0; i < reps; ++i) {
        int rc2 = lev_gate_up_run(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                                  qxe_in, qxo_in, sx_in, sumq_in,
                                  qxe_out, qxo_out, sx_out, sumq_out,
                                  intermediate_size, hidden_size, scales_f16);
        if (rc2 != 0) {
            err = (cudaError_t)rc2;
            break;
        }
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(stop, 0);
    }
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(stop);
    }
    if (err == cudaSuccess) {
        err = cudaEventElapsedTime(out_ms, start, stop);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return (int)err;
}

// Thin CUDA runtime helpers so Python driver needs no cupy/torch/pycuda.
int lev_cuda_malloc(void** ptr, size_t bytes) {
    return (int)cudaMalloc(ptr, bytes);
}

int lev_cuda_free(void* ptr) {
    return (int)cudaFree(ptr);
}

int lev_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int lev_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int lev_cuda_memset(void* dst, int value, size_t bytes) {
    return (int)cudaMemset(dst, value, bytes);
}

int lev_cuda_sync(void) {
    return (int)cudaDeviceSynchronize();
}

int lev_cuda_device_name(char* buf, int32_t buf_len) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        return (int)err;
    }
    int i = 0;
    for (; i + 1 < buf_len && prop.name[i] != '\0'; ++i) {
        buf[i] = prop.name[i];
    }
    if (buf_len > 0) {
        buf[i] = '\0';
    }
    return 0;
}

}  // extern "C"
"""
