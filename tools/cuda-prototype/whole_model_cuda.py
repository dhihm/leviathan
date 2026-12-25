"""CUDA source for the standalone whole-model decode driver (part A of 4).

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. Kept byte-for-byte identical to whole_model.cu (device kernels,
batched kernels and model structs); whole_model.py concatenates CUDA_SRC_A +
CUDA_SRC_B + CUDA_SRC_C + CUDA_SRC_D and --selftest verifies the sync against
whole_model.cu + whole_model2.cu + whole_model3.cu + whole_model4.cu.
"""

CUDA_SRC_A = r"""// Standalone CUDA whole-model decode kernels for Leviathan's CUDA provider slice.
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
//   9. Batched decode (cycle 3): a B-sequence decode session (B in {1,2,4,8})
//      keeps one KV-cache slot and one activation row per sequence and applies
//      every weight matrix to all B rows in one pass. The batched kernels keep
//      the per-row accumulation order, so sequence b's greedy output is
//      bit-identical to a B=1 run of the same prompt; the Python driver gates
//      every bounded B candidate against per-sequence B=1 outputs and reports
//      aggregate and per-sequence tok/s (`lev-qualification-3`).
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
// candidates; cycle 3 targets aggregate throughput via batched decode. The
// exact gains are manifest measurements, not claims.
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

// Cycle 6: Q4_K whole-model binding needs the fp32 RMSNorm output as well as
// the int8 quantized copy, because the cycle-5 q4k_matvec kernel consumes
// fp32 activations. This variant is used only when a layer has a native Q4_K
// projection; the Q4_0-only path keeps calling rmsnorm_quant_f32 above, so
// its kernel and launch sequence are unchanged.
extern "C" __global__ void rmsnorm_quant_f32_xn(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    float* __restrict__ xn,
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
        xn[i] = val;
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

// Cycle 6 fix: fused attention that also materializes the fp32 output.
//
// attn_decode_gqa_quant above writes only the int8 quantized activation when
// fuse_quant != 0 (the Q4_0 attn_output consumes the quantized copy), so on
// the fused path (head_dim % 32 == 0, the Qwen case) the fp32 `out_fallback`
// buffer is never written. A native Q4_K attn_output weight instead consumes
// fp32 activations through lev_launch_q4k_matvec; the cycle-5 op-level gate
// fed the kernel an fp32 x from the host and could not see this wiring gap,
// and the result was a decode driven by uninitialized/stale attention output.
// This variant always writes out_fallback (the exact fp32 attention result)
// and additionally quantizes when fuse_quant != 0, so a native Q4_K Wo gets
// the same fp32 values while the Q4_0 path's quantized buffers are unchanged.
extern "C" __global__ void attn_decode_gqa_quant_f32(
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
    // Always materialize the fp32 attention output: a native Q4_K
    // attn_output consumes fp32 activations.
    out_fallback[qh * head_dim + d] = out_val;
    if (fuse_quant != 0) {
        int g = ((qh * head_dim) >> 5) + wid;
        warp_quantize_group32(out_val, lane, g, s_q[wid], qxe, qxo, sx, sumq);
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

// Cycle 6: SwiGLU into an fp32 activation buffer, used when a native Q4_K
// ffn_down weight consumes fp32 activations. The Q4_0 down path keeps the
// fused swiglu_quant_f32 above.
extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ act,
    int32_t num_groups
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_groups * 32) {
        return;
    }
    float gv = gate[idx];
    float uv = up[idx];
    act[idx] = (gv / (1.0f + expf(-gv))) * uv;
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
// 6b. Batched decode kernels (cycle 3): one weight pass serves B sequences.
//
// A batched decode keeps one KV-cache slot and one row of every activation
// buffer per sequence while the weight matrices are read once and applied to
// all B rows. Every kernel preserves the single-sequence per-row numerics:
// the dp4a accumulation still strides `g = lane, lane+32, ...` into a per-row
// accumulator and still reduces with the same 32-lane butterfly, so the
// batched output for sequence b is bit-identical to running B=1 for that
// sequence. B is a compile-time template parameter in {1,2,4,8}.
// ---------------------------------------------------------------------------

// Dot R rows of W with the B activation rows. `pw`/`sc` are pre-offset to
// row0; activation rows have stride max_ng groups. The b loop is tiled by 2 so
// only two activation rows are live at a time; the weight loaded for (r, g) is
// reused by both rows of the tile and stays hot in L1 across the tiles.
template<int R, int B, bool F16SC, bool FULL>
__device__ __forceinline__ void lev_dot_rows_batch(
    const uint4* __restrict__ pw,
    const void* __restrict__ sc,
    int lane,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    int32_t num_groups,
    int32_t max_ng,
    int valid,
    float* acc) {
    const int4* qxe4 = (const int4*)qxe;
    const int4* qxo4 = (const int4*)qxo;
    for (int g = lane; g < num_groups; g += 32) {
        #pragma unroll
        for (int bt = 0; bt < B; bt += 2) {
            int4 qe[2];
            int4 qo[2];
            float sv[2];
            int32_t neg8[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int b = bt + j;
                qe[j] = make_int4(0, 0, 0, 0);
                qo[j] = make_int4(0, 0, 0, 0);
                sv[j] = 0.0f;
                neg8[j] = 0;
                if (b < B) {
                    size_t act = (size_t)b * (size_t)max_ng + (size_t)g;
                    qe[j] = qxe4[act];
                    qo[j] = qxo4[act];
                    sv[j] = sx[act];
                    neg8[j] = -(sumq[act] << 3);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (FULL || r < valid) {
                    size_t idx = (size_t)r * (size_t)num_groups + (size_t)g;
                    uint4 wv = pw[idx];
                    float scv = lev_ld_scale<F16SC>(sc, idx);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        int b = bt + j;
                        if (b < B) {
                            acc[r * B + b] +=
                                (float)dp4a_group32(wv, qe[j], qo[j], neg8[j]) * scv * sv[j];
                        }
                    }
                }
            }
        }
    }
}

// y[b][row0 + r] (+)= bias + dot(W_row, x_b). Same reduction order per row.
template<int R, int B>
__device__ __forceinline__ void lev_store_rows_batch(
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t row0,
    int lane,
    int valid,
    int add_to_y,
    float* acc) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < valid) {
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                float a = acc[r * B + b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a += __shfl_down_sync(0xffffffffu, a, o);
                }
                if (lane == 0) {
                    if (bias != nullptr) {
                        a += bias[row0 + r];
                    }
                    if (add_to_y != 0) {
                        y[(size_t)b * (size_t)m + (size_t)(row0 + r)] += a;
                    } else {
                        y[(size_t)b * (size_t)m + (size_t)(row0 + r)] = a;
                    }
                }
            }
        }
    }
}

// Batched token embedding: token id is read per sequence from step_params.
template<bool F16SC>
__global__ void embed_q4_0_batch(
    const uint8_t* __restrict__ pw,
    const void* __restrict__ scales,
    float* __restrict__ out,
    const int32_t* __restrict__ step_params,
    int32_t hidden_size
) {
    int b = (int)blockIdx.y;
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int num_pairs = hidden_size >> 1;
    if (pair >= num_pairs) {
        return;
    }
    int32_t token_id = step_params[b * 2 + 0];
    int num_groups = hidden_size >> 5;
    int col_even = pair << 1;
    int g = col_even >> 5;
    uint8_t byte_val = pw[(size_t)token_id * (size_t)num_pairs + (size_t)pair];
    float sc = lev_ld_scale<F16SC>(scales, (size_t)token_id * (size_t)num_groups + (size_t)g);
    int qe = (int)(byte_val & 0x0Fu) - 8;
    int qo = (int)(byte_val >> 4) - 8;
    out[(size_t)b * (size_t)hidden_size + (size_t)col_even] = (float)qe * sc;
    out[(size_t)b * (size_t)hidden_size + (size_t)col_even + 1] = (float)qo * sc;
}

// Batched fused RMSNorm + quant: one block per sequence row.
__global__ void rmsnorm_quant_f32_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t n,
    float eps,
    int32_t max_ng
) {
    __shared__ float warp_sums[8];
    __shared__ int8_t s_q[8][32];

    int b = (int)blockIdx.x;
    const float* xb = x + (size_t)b * (size_t)n;
    int32_t* qxe_b = qxe + (size_t)b * (size_t)max_ng * 4;
    int32_t* qxo_b = qxo + (size_t)b * (size_t)max_ng * 4;
    float* sx_b = sx + (size_t)b * (size_t)max_ng;
    int32_t* sumq_b = sumq + (size_t)b * (size_t)max_ng;

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float sum_sq = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = xb[i];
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
        float val = xb[i] * inv_rms * weight[i];
        warp_quantize_group32(val, lane, g, s_q[wid], qxe_b, qxo_b, sx_b, sumq_b);
    }
}

// Batched standalone Q4 matvec (Wo, Wdown): R rows/warp, B sequences.
template<int R, int B, bool F16SC>
__global__ void dp4a_rows_batch(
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
    int32_t max_ng,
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

    float acc[R * B];
    #pragma unroll
    for (int i = 0; i < R * B; ++i) {
        acc[i] = 0.0f;
    }

    int valid = m - row0;
    if (valid > R) {
        valid = R;
    }
    if (valid == R) {
        lev_dot_rows_batch<R, B, F16SC, true>(
            pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, R, acc
        );
    } else {
        lev_dot_rows_batch<R, B, F16SC, false>(
            pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, valid, acc
        );
    }
    lev_store_rows_batch<R, B>(bias, y, m, row0, lane, valid, add_to_y, acc);
}

// Batched fused Q + K + V projection (one launch instead of three).
template<int R, int B, bool F16SC>
__global__ void dp4a_qkv_batch(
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
    int32_t num_groups,
    int32_t max_ng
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
    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
    const void* sc_warp = (const char*)sc + (size_t)row0 * stride * (F16SC ? 2 : 4);

    float acc[R * B];
    #pragma unroll
    for (int i = 0; i < R * B; ++i) {
        acc[i] = 0.0f;
    }

    int valid = m_mat - row0;
    if (valid > R) {
        valid = R;
    }
    if (valid == R) {
        lev_dot_rows_batch<R, B, F16SC, true>(
            pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, R, acc
        );
    } else {
        lev_dot_rows_batch<R, B, F16SC, false>(
            pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, valid, acc
        );
    }
    lev_store_rows_batch<R, B>(bias, y, m_mat, row0, lane, valid, 0, acc);
}

// Batched fused Gate + Up + SwiGLU + quant: a block owns one 32-row output
// group; each warp computes 4 rows for all B sequences. The weight tile for
// (row pair, group) is loaded once and applied to every sequence.
template<int R, int B, bool F16SC>
__global__ void dp4a_gate_up_swiglu_quant_batch(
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
    int32_t num_groups_in,
    int32_t max_ng
) {
    __shared__ float s_act[B][32];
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

    float acc_g[4 * B];
    float acc_u[4 * B];
    #pragma unroll
    for (int i = 0; i < 4 * B; ++i) {
        acc_g[i] = 0.0f;
        acc_u[i] = 0.0f;
    }

    for (int g = lane; g < num_groups_in; g += 32) {
        #pragma unroll
        for (int r0 = 0; r0 < 4; r0 += 2) {
            uint4 wg[2];
            uint4 wu[2];
            float sg[2];
            float su[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int r = r0 + j;
                size_t idx = (size_t)r * stride + (size_t)g;
                wg[j] = wg_pw[idx];
                sg[j] = lev_ld_scale<F16SC>(wg_sc, idx);
                wu[j] = wu_pw[idx];
                su[j] = lev_ld_scale<F16SC>(wu_sc, idx);
            }
            for (int b = 0; b < B; ++b) {
                size_t act = (size_t)b * (size_t)max_ng + (size_t)g;
                int4 qe = qxe4[act];
                int4 qo = qxo4[act];
                float sv = sx_in[act];
                int32_t neg8 = -(sumq_in[act] << 3);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int r = r0 + j;
                    acc_g[r * B + b] +=
                        (float)dp4a_group32(wg[j], qe, qo, neg8) * sg[j] * sv;
                    acc_u[r * B + b] +=
                        (float)dp4a_group32(wu[j], qe, qo, neg8) * su[j] * sv;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        for (int b = 0; b < B; ++b) {
            float gv = acc_g[r * B + b];
            float uv = acc_u[r * B + b];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                gv += __shfl_down_sync(0xffffffffu, gv, o);
                uv += __shfl_down_sync(0xffffffffu, uv, o);
            }
            if (lane == 0) {
                s_act[b][wid * 4 + r] = (gv / (1.0f + expf(-gv))) * uv;
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        for (int b = 0; b < B; ++b) {
            warp_quantize_group32(
                s_act[b][lane], lane, g_out, s_q,
                qxe_out + (size_t)b * (size_t)max_ng * 4,
                qxo_out + (size_t)b * (size_t)max_ng * 4,
                sx_out + (size_t)b * (size_t)max_ng,
                sumq_out + (size_t)b * (size_t)max_ng
            );
        }
    }
}

// Batched fused LM head + block-local argmax. A block covers 8*R vocab rows
// for all B sequences; each sequence gets its own (max, argmax) pair per
// block, reduced by argmax_stage2_batch.
template<int R, int B, bool F16SC>
__global__ void dp4a_lm_head_argmax_batch(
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
    int32_t num_groups,
    int32_t max_ng
) {
    __shared__ float s_vals[8][B];
    __shared__ int32_t s_idxs[8][B];

    int tid = (int)threadIdx.x;   // 256 threads = 8 warps
    int wid = tid >> 5;
    int lane = tid & 31;
    int warp = (int)((blockIdx.x * blockDim.x + tid) >> 5);
    int row0 = warp * R;

    float best_v[B];
    int32_t best_i[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        best_v[b] = -1e38f;
        best_i[b] = 0;
    }

    if (row0 < m) {
        const size_t stride = (size_t)num_groups;
        const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
        const void* sc_warp = (const char*)scales + (size_t)row0 * stride * (F16SC ? 2 : 4);

        float acc[R * B];
        #pragma unroll
        for (int i = 0; i < R * B; ++i) {
            acc[i] = 0.0f;
        }

        int valid = m - row0;
        if (valid > R) {
            valid = R;
        }
        if (valid == R) {
            lev_dot_rows_batch<R, B, F16SC, true>(
                pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, R, acc
            );
        } else {
            lev_dot_rows_batch<R, B, F16SC, false>(
                pw_warp, sc_warp, lane, qxe, qxo, sx, sumq, num_groups, max_ng, valid, acc
            );
        }

        for (int r = 0; r < valid; ++r) {
            for (int b = 0; b < B; ++b) {
                float a = acc[r * B + b];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a += __shfl_down_sync(0xffffffffu, a, o);
                }
                if (lane == 0) {
                    int32_t row = row0 + r;
                    logits[(size_t)b * (size_t)m + (size_t)row] = a;
                    if (a > best_v[b] || (a == best_v[b] && row < best_i[b])) {
                        best_v[b] = a;
                        best_i[b] = row;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            s_vals[wid][b] = best_v[b];
            s_idxs[wid][b] = best_i[b];
        }
    }
    __syncthreads();

    if (wid == 0) {
        for (int b = 0; b < B; ++b) {
            float v = (lane < 8) ? s_vals[lane][b] : -1e38f;
            int32_t idx = (lane < 8) ? s_idxs[lane][b] : 0;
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
                block_max_vals[(size_t)b * (size_t)gridDim.x + (size_t)blockIdx.x] = v;
                block_max_idxs[(size_t)b * (size_t)gridDim.x + (size_t)blockIdx.x] = idx;
            }
        }
    }
}

// Stage-2 argmax over the per-block winners, one block per sequence.
__global__ void argmax_stage2_batch(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_idx,
    int32_t n
) {
    __shared__ float warp_vals[8];
    __shared__ int32_t warp_idxs[8];

    int b = (int)blockIdx.x;
    const float* __restrict__ vals_b = vals + (size_t)b * (size_t)n;
    const int32_t* __restrict__ idxs_b = idxs + (size_t)b * (size_t)n;

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += (int)blockDim.x) {
        float v = vals_b[i];
        int32_t id = idxs_b[i];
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
            out_idx[b] = idx;
        }
    }
}

// NeoX half-split RoPE on Q & K + FP16 KV-cache append for one sequence of a
// batch. `k_cache_layer`/`v_cache_layer` point at this layer's [B][max_seq]
// [kv_dim] slab; the per-sequence offset is b * max_seq * kv_dim.
__global__ void rope_and_kv_store_batch(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_cache_layer,
    __half* __restrict__ v_cache_layer,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ step_params,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float rope_theta,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t max_seq
) {
    int b = (int)blockIdx.y;
    int half_dim = head_dim >> 1;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total_q_pairs = n_heads * half_dim;
    int total_kv_pairs = n_kv_heads * half_dim;
    if (idx >= total_q_pairs) {
        return;
    }

    int32_t pos = step_params[b * 2 + 1];
    float* __restrict__ qb = q + (size_t)b * (size_t)q_dim;
    const float* __restrict__ kb = k + (size_t)b * (size_t)kv_dim;
    const float* __restrict__ vb = v + (size_t)b * (size_t)kv_dim;
    int h = idx / half_dim;
    int i = idx - h * half_dim;
    float freq = inv_freq[i];
    float angle = (float)pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim;
    float x0 = qb[base + i];
    float x1 = qb[base + i + half_dim];
    qb[base + i] = x0 * c - x1 * s;
    qb[base + i + half_dim] = x0 * s + x1 * c;

    if (idx < total_kv_pairs) {
        float k0 = kb[base + i];
        float k1 = kb[base + i + half_dim];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;

        size_t kv_token_stride = (size_t)n_kv_heads * (size_t)head_dim;
        size_t dst = (size_t)b * (size_t)max_seq * kv_token_stride
                   + (size_t)pos * kv_token_stride + (size_t)base;
        k_cache_layer[dst + i] = __float2half(rk0);
        k_cache_layer[dst + i + half_dim] = __float2half(rk1);
        v_cache_layer[dst + i] = __float2half(vb[base + i]);
        v_cache_layer[dst + i + half_dim] = __float2half(vb[base + i + half_dim]);
    }
}

// Fused GQA attention for one (sequence, head) of a batch. Each sequence has
// its own KV-cache slab and its own seq_len.
__global__ void attn_decode_gqa_quant_batch(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_layer,   // [B][max_seq][kv_dim]
    const __half* __restrict__ v_cache_layer,
    float* __restrict__ out_fallback,           // [B][q_dim]
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    const int32_t* __restrict__ step_params,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t fuse_quant,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t max_seq,
    int32_t max_ng
) {
    int qh = (int)blockIdx.x;
    int b = (int)blockIdx.y;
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

    int32_t seq_len = step_params[b * 2 + 1] + 1;
    int gqa_ratio = n_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;
    const float* __restrict__ qb = q + (size_t)b * (size_t)q_dim;
    float q_val = qb[qh * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);

    size_t kv_token_stride = (size_t)n_kv_heads * (size_t)head_dim;
    size_t kv_head_off = (size_t)b * (size_t)max_seq * kv_token_stride
                       + (size_t)kvh * (size_t)head_dim + (size_t)d;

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
        warp_quantize_group32(
            out_val, lane, g, s_q[wid],
            qxe + (size_t)b * (size_t)max_ng * 4,
            qxo + (size_t)b * (size_t)max_ng * 4,
            sx + (size_t)b * (size_t)max_ng,
            sumq + (size_t)b * (size_t)max_ng
        );
    } else {
        out_fallback[(size_t)b * (size_t)q_dim + (size_t)qh * (size_t)head_dim + (size_t)d] = out_val;
    }
}

// Fill step i>0 {token, pos} for every sequence of a batch from the previous
// step's on-device argmax and the step-0 position.
__global__ void advance_step_params_batch(
    int32_t* __restrict__ step_params,
    const int32_t* __restrict__ base_pos,
    const int32_t* __restrict__ prev_tok,
    int32_t B,
    int32_t step
) {
    int b = (int)threadIdx.x;
    if (b >= B) {
        return;
    }
    step_params[b * 2 + 0] = prev_tok[b];
    step_params[b * 2 + 1] = base_pos[b * 2 + 1] + step;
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

    // Cycle 6: native GGML block_q4_K weights (144 B per 256 weights). A
    // non-null pointer selects the cycle-5 q4k_matvec kernel for that
    // projection; the matching *_pw / *_sc pair must then be null. A null
    // pointer keeps the Q4_0 / Q6_K->Q4_0 requant path. Exactly one of the
    // two bindings is active per projection.
    const void* wq_q4k;
    const void* wk_q4k;
    const void* wv_q4k;
    const void* wo_q4k;
    const void* wgate_q4k;
    const void* wup_q4k;
    const void* wdown_q4k;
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

    // Cycle 6: native Q4_K_M whole-model binding.
    float* ffn_act;            // [intermediate_size] fp32 SwiGLU output
    int32_t q4k_mode;          // 1: at least one native block_q4_K weight
    int32_t q4k_rows_per_warp; // sealed q4k_matvec R (4 after cycle 5)
    // Cycle 7: 0 = fp32 activations (sealed cycle-5 kernel), 1 = int8
    // activation dp4a (the cycle-7 candidate). Set from the measured
    // q4k_matvec selection; the decode graph dispatches on it.
    int32_t q4k_variant;
};

"""
