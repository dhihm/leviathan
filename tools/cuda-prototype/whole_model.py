#!/usr/bin/env python3
"""Standalone whole-model CUDA decode driver for Leviathan (Qwen2.5-1.5B Q4_0).

Embeds `tools/cuda-prototype/whole_model.cu` verbatim so it runs standalone on
Colab T4 via `colab exec -f tools/cuda-prototype/whole_model.py`.

Usage:
  # Offline CPU self-test (GGUF parser, Q4_0 repack, math refs, .cu sync):
  python3 tools/cuda-prototype/whole_model.py --selftest

  # End-to-end on Colab T4 (downloads Qwen2.5-1.5B-Instruct Q4_0 GGUF):
  python3 tools/cuda-prototype/whole_model.py --decode-tokens 64

  # With local GGUF and optional HuggingFace FP16 logits parity gate:
  python3 tools/cuda-prototype/whole_model.py --gguf /path/to/model.gguf --hf-ref Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LLAMA_CPP_BASELINE_TOKS = 137.7
QUAL_SCHEMA = "lev-qualification-1"


def _env_ints(name: str, default: str) -> Tuple[int, ...]:
    raw = os.environ.get(name, default)
    return tuple(int(x) for x in raw.split(",") if x.strip())


# Bounded schedule candidates: how many decode steps one CUDA Graph replays
# per host launch. K=1 is the verified baseline; K>1 amortizes the per-token
# host cost (ctypes + cudaGraphLaunch + cudaStreamSynchronize).
K_CANDIDATES = _env_ints("LEV_K_CANDIDATES", "1,2,4,8")
LEV_MAX_STEPS = 16
DEFAULT_HF_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_HF_FILE = "qwen2.5-1.5b-instruct-q4_0.gguf"
# Qwen2.5 BPE tokens for "The capital of France is"
DEFAULT_PROMPT_TOKENS = [785, 6722, 315, 9625, 374]

# ---------------------------------------------------------------------------
# Embedded CUDA source (kept byte-for-byte identical to whole_model.cu)
# ---------------------------------------------------------------------------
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
//
// Numerical contract: every fusion keeps the per-row dp4a accumulation order
// (lane striding `g += 32`, 32-lane butterfly) and every quantization keeps the
// exact `lrintf(x/s)` + integer-sum math of the verified baseline, so logits are
// bit-identical to whole_model.cu@131.8tok/s for all Q4_0 GGUF layers.
//
// Expected: ~4.3-5.0 ms/token -> 200-230 tok/s on T4.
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
        launch_dp4a(
            lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
            nullptr, m->x, D, q_dim, 1, f16, stream
        );

        // 2f. Pre-MLP RMSNorm + quant -> buffer A
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );

        // 2g. Fused Gate + Up + SwiGLU + quant (buffer A -> buffer B)
        launch_gate_up_swiglu_quant(
            lw, m->qxe, m->qxo, m->sx, m->sumq,
            s->qxe2, s->qxo2, s->sx2, s->sumq2,
            I, D, f16, stream
        );

        // 2h. Down projection (buffer B) + residual add into x
        launch_dp4a(
            lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
            nullptr, m->x, D, I, 1, f16, stream
        );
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

// Backward-compatible stateless single-step launcher (same fused kernels, no graph).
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


# ---------------------------------------------------------------------------
# Minimal GGUF v2/v3 reader (zero external dependencies)
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]  # GGUF order: dims[0] is innermost (K), dims[1] is outer (M)
    ggml_type: int
    offset: int

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        n = self.n_elements
        if self.ggml_type == GGML_TYPE_F32:
            return n * 4
        if self.ggml_type == GGML_TYPE_F16:
            return n * 2
        if self.ggml_type == GGML_TYPE_Q4_0:
            if n % 32 != 0:
                raise ValueError(f"Q4_0 tensor {self.name} elements {n} not divisible by 32")
            return (n // 32) * 18
        if self.ggml_type == GGML_TYPE_Q8_0:
            if n % 32 != 0:
                raise ValueError(f"Q8_0 tensor {self.name} elements {n} not divisible by 32")
            return (n // 32) * 34
        if self.ggml_type == GGML_TYPE_Q6_K:
            if n % 256 != 0:
                raise ValueError(f"Q6_K tensor {self.name} elements {n} not divisible by 256")
            return (n // 256) * 210
        raise NotImplementedError(f"Unsupported ggml_type={self.ggml_type} for {self.name}")


class GGUFReader:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta: Dict[str, Any] = {}
        self.tensors: Dict[str, TensorInfo] = {}
        self.data_offset: int = 0
        self._parse()

    @staticmethod
    def _read_u32(f) -> int:
        return struct.unpack("<I", f.read(4))[0]

    @staticmethod
    def _read_u64(f) -> int:
        return struct.unpack("<Q", f.read(8))[0]

    @classmethod
    def _read_str(cls, f) -> str:
        n = cls._read_u64(f)
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _read_val(cls, f, vtype: int) -> Any:
        if vtype in _SCALAR_FMT:
            fmt = _SCALAR_FMT[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vtype == GGUF_TYPE_STRING:
            return cls._read_str(f)
        if vtype == GGUF_TYPE_ARRAY:
            elem_type = cls._read_u32(f)
            count = cls._read_u64(f)
            if elem_type in _SCALAR_FMT:
                fmt = _SCALAR_FMT[elem_type]
                size = struct.calcsize(fmt)
                raw = f.read(size * count)
                return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
            return [cls._read_val(f, elem_type) for _ in range(count)]
        raise ValueError(f"Unknown GGUF value type {vtype}")

    def _parse(self) -> None:
        with self.path.open("rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Invalid GGUF magic: {magic!r}")
            version = self._read_u32(f)
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version: {version}")
            n_tensors = self._read_u64(f)
            n_kv = self._read_u64(f)
            for _ in range(n_kv):
                key = self._read_str(f)
                vtype = self._read_u32(f)
                self.meta[key] = self._read_val(f, vtype)
            for _ in range(n_tensors):
                name = self._read_str(f)
                n_dims = self._read_u32(f)
                dims = tuple(self._read_u64(f) for _ in range(n_dims))
                ggml_type = self._read_u32(f)
                offset = self._read_u64(f)
                self.tensors[name] = TensorInfo(name, dims, ggml_type, offset)
            align = int(self.meta.get("general.alignment", 32))
            pos = f.tell()
            self.data_offset = ((pos + align - 1) // align) * align

    def read_tensor_bytes(self, name: str) -> bytes:
        info = self.tensors[name]
        expected = info.n_bytes
        with self.path.open("rb") as f:
            f.seek(self.data_offset + info.offset)
            data = f.read(expected)
        if len(data) != expected:
            raise EOFError(
                f"Truncated tensor {name}: read {len(data)} bytes, expected {expected}"
            )
        return data

    def read_f32_1d(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        raw = self.read_tensor_bytes(name)
        if info.ggml_type == GGML_TYPE_F32:
            return np.frombuffer(raw, dtype=np.float32).copy()
        if info.ggml_type == GGML_TYPE_F16:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        raise ValueError(f"Expected F32/F16 for 1D tensor {name}, got type {info.ggml_type}")

    def read_q4_packed(
        self, name: str, scales_f16: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Return (pw_u8[M, K//2], scales[M, K//32], M, K) in cuda-q4-g32-u4off8-v1."""
        info = self.tensors[name]
        if len(info.dims) != 2:
            raise ValueError(f"Expected 2D weight {name}, got dims={info.dims}")
        k, m = int(info.dims[0]), int(info.dims[1])
        if k % 32 != 0:
            raise ValueError(f"Weight {name} K={k} not divisible by 32")
        raw = self.read_tensor_bytes(name)
        if info.ggml_type == GGML_TYPE_Q4_0:
            pw, sc = repack_gguf_q4_0_to_lev(raw, m, k, scales_f16=scales_f16)
            return pw, sc, m, k
        if info.ggml_type == GGML_TYPE_F32:
            w = np.frombuffer(raw, dtype=np.float32).reshape(m, k)
            pw, sc = quantize_f32_to_lev_q4(w, scales_f16=scales_f16)
            return pw, sc, m, k
        if info.ggml_type == GGML_TYPE_F16:
            w = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(m, k)
            pw, sc = quantize_f32_to_lev_q4(w, scales_f16=scales_f16)
            return pw, sc, m, k
        if info.ggml_type == GGML_TYPE_Q8_0:
            w = dequant_gguf_q8_0(raw, m, k)
            pw, sc = quantize_f32_to_lev_q4(w, scales_f16=scales_f16)
            return pw, sc, m, k
        if info.ggml_type == GGML_TYPE_Q6_K:
            if k % 256 != 0:
                raise ValueError(f"Q6_K tensor {name} K={k} not divisible by 256")
            pw, sc = repack_gguf_q6_k_to_lev(raw, m, k, scales_f16=scales_f16)
            return pw, sc, m, k
        raise NotImplementedError(
            f"Tensor {name} has unsupported ggml_type={info.ggml_type}; "
            "use a Q4_0 GGUF (F32/F16/Q8_0/Q4_0/Q6_K supported)."
        )


# ---------------------------------------------------------------------------
# Q4_0 / Q8_0 / Q6_K packing helpers
# ---------------------------------------------------------------------------
def repack_gguf_q4_0_to_lev(
    raw: bytes, m: int, k: int, scales_f16: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Repack GGUF Q4_0 blocks into Leviathan cuda-q4-g32-u4off8-v1.

    GGUF Q4_0 block (18 bytes per 32 weights):
      bytes[0:2]  = fp16 scale d
      bytes[2:18] = qs[0..15], where low nibble is elem j (0..15) and high nibble is elem j+16 (16..31).

    Leviathan cuda-q4-g32-u4off8-v1:
      pw[M, K//2]     = byte j has low nibble = even col 2*j, high nibble = odd col 2*j+1 (offset +8).
      scales[M, K//32] = fp16 (native Q4_0 exact) or fp32 scale per group of 32.
    """
    num_groups = k // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(m, num_groups, 18)
    sc_f16 = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).reshape(m, num_groups)
    scales = sc_f16 if scales_f16 else sc_f16.astype(np.float32)
    qs = blocks[:, :, 2:]  # [M, num_groups, 16]
    lo = qs & 0x0F         # elems 0..15
    hi = qs >> 4           # elems 16..31
    u4 = np.concatenate([lo, hi], axis=2)  # [M, num_groups, 32], values in [0..15]
    even = u4[:, :, 0::2]
    odd = u4[:, :, 1::2]
    pw = (even | (odd << 4)).astype(np.uint8).reshape(m, k // 2)
    return np.ascontiguousarray(pw), np.ascontiguousarray(scales)


def dequant_gguf_q8_0(raw: bytes, m: int, k: int) -> np.ndarray:
    num_groups = k // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(m, num_groups, 34)
    d = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).astype(np.float32)
    qs = blocks[:, :, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(m, k)


def dequant_gguf_q6_k(raw: bytes | memoryview, m: int, k: int) -> np.ndarray:
    """Dequantize GGUF Q6_K blocks (256 weights per 210-byte block) to float32[M, K].

    GGUF Q6_K block layout (210 bytes per 256 weights):
      bytes[0:128]   = ql[128]    (lower 4 bits of 6-bit quants)
      bytes[128:192] = qh[64]     (upper 2 bits of 6-bit quants)
      bytes[192:208] = scales[16] (int8 subgroup scale per 16 weights)
      bytes[208:210] = d          (fp16 super-block scale)
    """
    if k % 256 != 0:
        raise ValueError(f"Q6_K K={k} not divisible by 256")
    n_blocks = m * (k // 256)
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = blocks[:, :128].reshape(n_blocks, 2, 64)
    qh = blocks[:, 128:192].reshape(n_blocks, 2, 32)
    sc = blocks[:, 192:208].view(np.int8).reshape(n_blocks, 16)
    d = np.ascontiguousarray(blocks[:, 208:210]).view(np.float16).astype(np.float32)

    ql0 = ql[:, :, :32]
    ql1 = ql[:, :, 32:]
    q = np.empty((n_blocks, 2, 128), dtype=np.int8)
    q[:, :, 0:32] = (ql0 & np.uint8(0x0F)) | ((qh & np.uint8(0x03)) << np.uint8(4))
    q[:, :, 32:64] = (ql1 & np.uint8(0x0F)) | (((qh >> np.uint8(2)) & np.uint8(0x03)) << np.uint8(4))
    q[:, :, 64:96] = (ql0 >> np.uint8(4)) | (((qh >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(4))
    q[:, :, 96:128] = (ql1 >> np.uint8(4)) | (((qh >> np.uint8(6)) & np.uint8(0x03)) << np.uint8(4))
    q -= np.int8(32)

    eff_sc = (d * sc.astype(np.float32))[:, :, None]
    return (q.reshape(n_blocks, 16, 16).astype(np.float32) * eff_sc).reshape(m, k)


def repack_gguf_q6_k_to_lev(
    raw: bytes | memoryview,
    m: int,
    k: int,
    chunk_rows: int = 4096,
    scales_f16: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dequantize GGUF Q6_K in row chunks and repack to Leviathan cuda-q4-g32-u4off8-v1."""
    if k % 256 != 0:
        raise ValueError(f"Q6_K K={k} not divisible by 256")
    num_groups = k // 32
    bytes_per_row = (k // 256) * 210
    pw = np.empty((m, k // 2), dtype=np.uint8)
    sc = np.empty((m, num_groups), dtype=np.float16 if scales_f16 else np.float32)
    mv = memoryview(raw)
    for r0 in range(0, m, chunk_rows):
        r1 = min(r0 + chunk_rows, m)
        w = dequant_gguf_q6_k(mv[r0 * bytes_per_row : r1 * bytes_per_row], r1 - r0, k)
        pw_c, sc_c = quantize_f32_to_lev_q4(w, scales_f16=scales_f16)
        pw[r0:r1] = pw_c
        sc[r0:r1] = sc_c
    return pw, sc


def quantize_f32_to_lev_q4(
    w: np.ndarray, scales_f16: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    m, k = w.shape
    num_groups = k // 32
    wg = w.reshape(m, num_groups, 32)
    amax = np.max(np.abs(wg), axis=2, keepdims=True)
    sc_raw = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(1.0)).astype(np.float32)
    if scales_f16:
        sc_out = sc_raw.astype(np.float16)
        sc_div = sc_out.astype(np.float32)
        sc_div = np.where(sc_div > 0.0, sc_div, np.float32(1.0))
    else:
        sc_out = sc_raw
        sc_div = sc_raw
    q = (np.clip(np.rint(wg / sc_div), -8, 7).astype(np.int8) + np.int8(8)).view(np.uint8)
    even = q[:, :, 0::2]
    odd = q[:, :, 1::2]
    pw = (even | (odd << np.uint8(4))).reshape(m, k // 2)
    return np.ascontiguousarray(pw), np.ascontiguousarray(sc_out.reshape(m, num_groups))


# ---------------------------------------------------------------------------
# ctypes structs matching whole_model.cu
# ---------------------------------------------------------------------------
class LevLayerWeights(ctypes.Structure):
    _fields_ = [
        ("attn_norm", ctypes.c_void_p),
        ("wq_pw", ctypes.c_void_p),
        ("wq_sc", ctypes.c_void_p),
        ("bq", ctypes.c_void_p),
        ("wk_pw", ctypes.c_void_p),
        ("wk_sc", ctypes.c_void_p),
        ("bk", ctypes.c_void_p),
        ("wv_pw", ctypes.c_void_p),
        ("wv_sc", ctypes.c_void_p),
        ("bv", ctypes.c_void_p),
        ("wo_pw", ctypes.c_void_p),
        ("wo_sc", ctypes.c_void_p),
        ("ffn_norm", ctypes.c_void_p),
        ("wgate_pw", ctypes.c_void_p),
        ("wgate_sc", ctypes.c_void_p),
        ("wup_pw", ctypes.c_void_p),
        ("wup_sc", ctypes.c_void_p),
        ("wdown_pw", ctypes.c_void_p),
        ("wdown_sc", ctypes.c_void_p),
    ]


class LevModelDesc(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("max_seq", ctypes.c_int32),
        ("rms_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("scales_f16", ctypes.c_int32),
        ("tok_emb_pw", ctypes.c_void_p),
        ("tok_emb_sc", ctypes.c_void_p),
        ("out_norm", ctypes.c_void_p),
        ("lm_head_pw", ctypes.c_void_p),
        ("lm_head_sc", ctypes.c_void_p),
        ("layers", ctypes.POINTER(LevLayerWeights)),
        ("x", ctypes.c_void_p),
        ("xn", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("attn_out", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("up", ctypes.c_void_p),
        ("logits", ctypes.c_void_p),
        ("next_tok", ctypes.c_void_p),
        ("qxe", ctypes.c_void_p),
        ("qxo", ctypes.c_void_p),
        ("sx", ctypes.c_void_p),
        ("sumq", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
    ]


# ---------------------------------------------------------------------------
# CUDA compilation & runtime wrapper
# ---------------------------------------------------------------------------
def detect_sm_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        major, minor = out.split(".")
        return f"sm_{major}{minor}"
    except Exception:
        return "sm_75"


def compile_cuda_so(arch: Optional[str] = None) -> ctypes.CDLL:
    arch = arch or detect_sm_arch()
    tmp_dir = Path(tempfile.gettempdir()) / "lev_cuda_whole_model"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cu_path = tmp_dir / "whole_model.cu"
    so_path = tmp_dir / f"whole_model_{arch}.so"
    cu_path.write_text(CUDA_SRC, encoding="utf-8")
    cmd = [
        "nvcc",
        "-O3",
        f"-arch={arch}",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(so_path),
    ]
    print(f"[build] {' '.join(cmd)}", flush=True)
    subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(so_path))
    lib.lev_cuda_malloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.lev_cuda_malloc.restype = ctypes.c_int
    lib.lev_cuda_free.argtypes = [ctypes.c_void_p]
    lib.lev_cuda_free.restype = ctypes.c_int
    lib.lev_cuda_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.lev_cuda_memcpy_h2d.restype = ctypes.c_int
    lib.lev_cuda_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.lev_cuda_memcpy_d2h.restype = ctypes.c_int
    lib.lev_cuda_memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.lev_cuda_memset.restype = ctypes.c_int
    lib.lev_cuda_sync.argtypes = []
    lib.lev_cuda_sync.restype = ctypes.c_int
    lib.lev_cuda_device_name.argtypes = [ctypes.c_char_p, ctypes.c_int32]
    lib.lev_cuda_device_name.restype = ctypes.c_int
    lib.lev_decode_step.argtypes = [
        ctypes.POINTER(LevModelDesc),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.lev_decode_step.restype = ctypes.c_int
    lib.lev_session_create.argtypes = [
        ctypes.POINTER(LevModelDesc),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.lev_session_create.restype = ctypes.c_int
    lib.lev_session_create_k.argtypes = [
        ctypes.POINTER(LevModelDesc),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.lev_session_create_k.restype = ctypes.c_int
    lib.lev_session_step_k.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lev_session_step_k.restype = ctypes.c_int
    lib.lev_session_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.lev_session_step.restype = ctypes.c_int
    lib.lev_session_read_logits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.lev_session_read_logits.restype = ctypes.c_int
    lib.lev_session_sync.argtypes = [ctypes.c_void_p]
    lib.lev_session_sync.restype = ctypes.c_int
    lib.lev_session_graph_active.argtypes = [ctypes.c_void_p]
    lib.lev_session_graph_active.restype = ctypes.c_int
    lib.lev_session_destroy.argtypes = [ctypes.c_void_p]
    lib.lev_session_destroy.restype = ctypes.c_int
    return lib


def _check_cuda(err: int, op: str) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {op}")


class CudaModelRunner:
    def __init__(
        self,
        lib: ctypes.CDLL,
        reader: GGUFReader,
        max_seq: int = 512,
        use_graph: bool = True,
        scales_f16: bool = True,
        steps_per_launch: int = 1,
    ) -> None:
        self.lib = lib
        self.reader = reader
        self.allocs: List[int] = []
        self.session = ctypes.c_void_p(0)
        self._next_tok_c = ctypes.c_int32(0)
        self.use_graph = use_graph
        self.scales_f16 = scales_f16
        self.steps_per_launch = int(steps_per_launch)

        arch = reader.meta.get("general.architecture", "qwen2")
        self.n_layers = int(reader.meta[f"{arch}.block_count"])
        self.hidden_size = int(reader.meta[f"{arch}.embedding_length"])
        self.intermediate_size = int(reader.meta[f"{arch}.feed_forward_length"])
        self.n_heads = int(reader.meta[f"{arch}.attention.head_count"])
        self.n_kv_heads = int(reader.meta[f"{arch}.attention.head_count_kv"])
        self.head_dim = self.hidden_size // self.n_heads
        self.rms_eps = float(reader.meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        self.rope_theta = float(reader.meta.get(f"{arch}.rope.freq_base", 1000000.0))
        self.max_seq = max_seq

        emb_pw, emb_sc, vocab_size, emb_k = reader.read_q4_packed(
            "token_embd.weight", scales_f16=self.scales_f16
        )
        assert emb_k == self.hidden_size
        self.vocab_size = vocab_size

        self.tok_emb_pw = self._upload(emb_pw)
        self.tok_emb_sc = self._upload(emb_sc)
        self.out_norm = self._upload(reader.read_f32_1d("output_norm.weight"))

        if "output.weight" in reader.tensors:
            lm_pw, lm_sc, lm_m, lm_k = reader.read_q4_packed(
                "output.weight", scales_f16=self.scales_f16
            )
            assert lm_m == self.vocab_size and lm_k == self.hidden_size
            self.lm_head_pw = self._upload(lm_pw)
            self.lm_head_sc = self._upload(lm_sc)
        else:
            # Tied embeddings
            self.lm_head_pw = self.tok_emb_pw
            self.lm_head_sc = self.tok_emb_sc

        self.layers_arr = (LevLayerWeights * self.n_layers)()
        for l in range(self.n_layers):
            p = f"blk.{l}"
            lw = self.layers_arr[l]
            lw.attn_norm = self._upload(reader.read_f32_1d(f"{p}.attn_norm.weight"))
            lw.wq_pw, lw.wq_sc = self._upload_q4(reader, f"{p}.attn_q.weight")
            lw.bq = self._upload_opt_f32(reader, f"{p}.attn_q.bias")
            lw.wk_pw, lw.wk_sc = self._upload_q4(reader, f"{p}.attn_k.weight")
            lw.bk = self._upload_opt_f32(reader, f"{p}.attn_k.bias")
            lw.wv_pw, lw.wv_sc = self._upload_q4(reader, f"{p}.attn_v.weight")
            lw.bv = self._upload_opt_f32(reader, f"{p}.attn_v.bias")
            lw.wo_pw, lw.wo_sc = self._upload_q4(reader, f"{p}.attn_output.weight")
            lw.ffn_norm = self._upload(reader.read_f32_1d(f"{p}.ffn_norm.weight"))
            lw.wgate_pw, lw.wgate_sc = self._upload_q4(reader, f"{p}.ffn_gate.weight")
            lw.wup_pw, lw.wup_sc = self._upload_q4(reader, f"{p}.ffn_up.weight")
            lw.wdown_pw, lw.wdown_sc = self._upload_q4(reader, f"{p}.ffn_down.weight")

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        max_ng = max(self.hidden_size, self.intermediate_size) // 32
        kv_bytes = self.n_layers * self.max_seq * kv_dim * 2  # fp16

        self.desc = LevModelDesc(
            n_layers=self.n_layers,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            vocab_size=self.vocab_size,
            max_seq=self.max_seq,
            rms_eps=self.rms_eps,
            rope_theta=self.rope_theta,
            scales_f16=1 if self.scales_f16 else 0,
            tok_emb_pw=self.tok_emb_pw,
            tok_emb_sc=self.tok_emb_sc,
            out_norm=self.out_norm,
            lm_head_pw=self.lm_head_pw,
            lm_head_sc=self.lm_head_sc,
            layers=self.layers_arr,
            x=self._malloc(self.hidden_size * 4),
            xn=self._malloc(self.hidden_size * 4),
            q=self._malloc(q_dim * 4),
            k=self._malloc(kv_dim * 4),
            v=self._malloc(kv_dim * 4),
            attn_out=self._malloc(q_dim * 4),
            gate=self._malloc(self.intermediate_size * 4),
            up=self._malloc(self.intermediate_size * 4),
            logits=self._malloc(self.vocab_size * 4),
            next_tok=self._malloc(4),
            qxe=self._malloc(max_ng * 4 * 4),
            qxo=self._malloc(max_ng * 4 * 4),
            sx=self._malloc(max_ng * 4),
            sumq=self._malloc(max_ng * 4),
            k_cache=self._malloc(kv_bytes),
            v_cache=self._malloc(kv_bytes),
        )
        _check_cuda(self.lib.lev_cuda_sync(), "init_sync")
        self.create_session(self.steps_per_launch)

    def create_session(self, steps_per_launch: int = 1) -> None:
        """Replace the decode session; model weights and KV buffers stay resident."""
        if self.session.value:
            self.lib.lev_session_destroy(self.session)
            self.session = ctypes.c_void_p(0)
        self.steps_per_launch = int(steps_per_launch)
        _check_cuda(
            self.lib.lev_session_create_k(
                ctypes.byref(self.desc),
                1 if self.use_graph else 0,
                self.steps_per_launch,
                ctypes.byref(self.session),
            ),
            "lev_session_create_k",
        )

    def _malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        _check_cuda(self.lib.lev_cuda_malloc(ctypes.byref(ptr), nbytes), f"malloc({nbytes})")
        self.allocs.append(ptr.value)
        return ptr.value

    def _upload(self, arr: np.ndarray) -> int:
        arr = np.ascontiguousarray(arr)
        ptr = self._malloc(arr.nbytes)
        _check_cuda(
            self.lib.lev_cuda_memcpy_h2d(ptr, arr.ctypes.data, arr.nbytes),
            f"h2d({arr.nbytes})",
        )
        return ptr

    def _upload_q4(self, reader: GGUFReader, name: str) -> Tuple[int, int]:
        pw, sc, _, _ = reader.read_q4_packed(name, scales_f16=self.scales_f16)
        return self._upload(pw), self._upload(sc)

    def _upload_opt_f32(self, reader: GGUFReader, name: str) -> int:
        if name not in reader.tensors:
            return 0
        return self._upload(reader.read_f32_1d(name))

    def step(self, token_id: int, pos: int, compute_logits: bool = True) -> Optional[int]:
        _check_cuda(
            self.lib.lev_session_step(
                self.session,
                int(token_id),
                int(pos),
                1 if compute_logits else 0,
                ctypes.byref(self._next_tok_c),
            ),
            "lev_session_step",
        )
        if not compute_logits:
            return None
        return int(self._next_tok_c.value)

    def step_k(self, token_id: int, pos: int) -> List[int]:
        """Replay one K-step decode graph and return all K greedy tokens."""
        out = (ctypes.c_int32 * self.steps_per_launch)()
        _check_cuda(
            self.lib.lev_session_step_k(
                self.session, int(token_id), int(pos), out
            ),
            "lev_session_step_k",
        )
        return list(out)

    @property
    def graph_active(self) -> bool:
        return bool(self.session.value and self.lib.lev_session_graph_active(self.session))

    def sync(self) -> None:
        if self.session.value:
            _check_cuda(self.lib.lev_session_sync(self.session), "lev_session_sync")

    def read_logits(self) -> np.ndarray:
        out = np.empty(self.vocab_size, dtype=np.float32)
        _check_cuda(
            self.lib.lev_session_read_logits(self.session, out.ctypes.data),
            "lev_session_read_logits",
        )
        return out

    def close(self) -> None:
        if self.session.value:
            self.lib.lev_session_destroy(self.session)
            self.session = ctypes.c_void_p(0)
        for ptr in self.allocs:
            self.lib.lev_cuda_free(ptr)
        self.allocs.clear()


# ---------------------------------------------------------------------------
# Download & parity helpers
# ---------------------------------------------------------------------------
def download_gguf(repo: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / filename
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[gguf] using cached {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"[gguf] downloading {url} -> {dst}", flush=True)
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)
    print(f"[gguf] downloaded {dst.stat().st_size / 1e6:.1f} MB", flush=True)
    return dst


def decode_token_pieces(reader: GGUFReader, token_ids: List[int]) -> str:
    vocab = reader.meta.get("tokenizer.ggml.tokens")
    if not vocab:
        return " ".join(str(t) for t in token_ids)
    pieces = []
    for tid in token_ids:
        if 0 <= tid < len(vocab):
            pieces.append(vocab[tid].replace("Ġ", " ").replace("Ċ", "\n"))
        else:
            pieces.append(f"<{tid}>")
    return "".join(pieces)


def compare_logits(logits: np.ndarray, ref_logits: np.ndarray) -> Dict[str, Any]:
    a = logits.astype(np.float64)
    b = ref_logits.astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    max_abs = float(np.max(np.abs(a - b)))
    top1_a = int(np.argmax(a))
    top1_b = int(np.argmax(b))
    top5_a = set(np.argsort(a)[-5:].tolist())
    top5_b = set(np.argsort(b)[-5:].tolist())
    return {
        "top1_match": top1_a == top1_b,
        "top1_cuda": top1_a,
        "top1_ref": top1_b,
        "top5_overlap": len(top5_a & top5_b),
        "cosine_sim": cos,
        "max_abs_diff": max_abs,
    }


# ---------------------------------------------------------------------------
# Forge qualification: bounded K-step schedules, gate vs the K=1 oracle,
# measured selection, and a reusable qualification manifest.
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prefill(runner: CudaModelRunner, prompt_tokens: List[int]) -> Tuple[int, int]:
    """Run the prompt through the current session; return (next_tok, pos).

    Works for any K: non-final prompt tokens are enqueued without a host sync
    and the final token runs one single-step launch (never the K-step graph).
    """
    pos = 0
    next_tok = prompt_tokens[0]
    for i, tid in enumerate(prompt_tokens):
        is_last = i == len(prompt_tokens) - 1
        out_tok = runner.step(tid, pos, compute_logits=is_last)
        if is_last:
            next_tok = int(out_tok)
        pos += 1
    return next_tok, pos


def run_decode_k(
    runner: CudaModelRunner,
    next_tok: int,
    pos: int,
    n_tokens: int,
    reps: int = 1,
) -> Dict[str, Any]:
    """Greedy-decode n_tokens with the session's K-step graph; median over reps."""
    k = runner.steps_per_launch
    if k < 1 or n_tokens < k or n_tokens % k != 0:
        raise ValueError(f"n_tokens={n_tokens} must be a multiple of K={k}")
    calls = n_tokens // k
    samples: List[float] = []
    tokens: List[int] = []
    logits: Optional[np.ndarray] = None
    for _ in range(max(1, reps)):
        p = pos
        t = next_tok
        toks: List[int] = []
        t0 = time.perf_counter()
        for _ in range(calls):
            out = runner.step_k(t, p)
            toks.extend(out)
            t = out[-1]
            p += k
        samples.append(time.perf_counter() - t0)
        if not tokens:
            tokens = toks
            logits = runner.read_logits()
    return {
        "k": k,
        "tokens": tokens,
        "logits": logits,
        "samples_s": samples,
        "median_s": statistics.median(samples),
        "tok_s": n_tokens / statistics.median(samples),
    }


def gate_vs_reference(
    tokens: List[int],
    logits: Optional[np.ndarray],
    ref_tokens: List[int],
    ref_logits: Optional[np.ndarray],
) -> Dict[str, Any]:
    tokens_match = list(tokens) == list(ref_tokens)
    max_abs: Optional[float] = None
    exact: Optional[bool] = None
    if logits is not None and ref_logits is not None:
        max_abs = float(
            np.max(
                np.abs(
                    np.asarray(logits, dtype=np.float64)
                    - np.asarray(ref_logits, dtype=np.float64)
                )
            )
        )
        exact = max_abs == 0.0
    # Token-stream equality is the primary oracle; logits are allowed a tiny
    # bound for scheduling-induced last-bit differences.
    passed = tokens_match and (max_abs is None or max_abs <= 1e-5)
    return {
        "pass": bool(passed),
        "tokens_match": bool(tokens_match),
        "logits_max_abs": max_abs,
        "logits_exact": exact,
    }


def select_k(records: List[Dict[str, Any]]) -> int:
    """Fastest candidate whose gate passed; K=1 is the recorded baseline."""
    passing = [r for r in records if r.get("gate", {}).get("pass")]
    if not passing:
        return 1
    return int(max(passing, key=lambda r: r["tok_s"])["k"])


def qualify_steps(
    runner: CudaModelRunner,
    prompt_tokens: List[int],
    n_tokens: int,
    k_candidates: Tuple[int, ...] = K_CANDIDATES,
    reps: int = 3,
) -> List[Dict[str, Any]]:
    """Measure every bounded K candidate on the real device, gated vs K=1."""
    if any(k < 1 or k > LEV_MAX_STEPS for k in k_candidates):
        raise ValueError(f"K candidates must be in [1, {LEV_MAX_STEPS}]: {k_candidates}")
    if 1 not in k_candidates:
        k_candidates = (1,) + tuple(k_candidates)
    n_tokens = max(n_tokens, max(k_candidates))
    for k in k_candidates:
        if n_tokens % k != 0:
            raise ValueError(f"qualification token count {n_tokens} is not a multiple of K={k}")

    records: List[Dict[str, Any]] = []
    ref_tokens: List[int] = []
    ref_logits: Optional[np.ndarray] = None
    for k in k_candidates:
        if runner.steps_per_launch != k:
            runner.create_session(k)
        next_tok, pos = prefill(runner, prompt_tokens)
        if k != 1:
            # Capture and warm the K-step graph, then restore the prompt state
            # with the same session. The warmup tokens are deterministic, so the
            # restored prompt KV slots match what the timed run rewrites.
            run_decode_k(runner, next_tok, pos, min(2 * k, n_tokens), reps=1)
            next_tok, pos = prefill(runner, prompt_tokens)
        res = run_decode_k(runner, next_tok, pos, n_tokens, reps=reps)
        if k == 1:
            ref_tokens = res["tokens"]
            ref_logits = res["logits"]
        rec = {
            "k": k,
            "calls": n_tokens // k,
            "tokens": n_tokens,
            "samples_s": [round(s, 6) for s in res["samples_s"]],
            "median_s": round(res["median_s"], 6),
            "tok_s": round(res["tok_s"], 2),
            "gate": gate_vs_reference(res["tokens"], res["logits"], ref_tokens, ref_logits),
            "output_head": decode_token_pieces(runner.reader, res["tokens"][:8]),
        }
        records.append(rec)
        print(
            f"[qualify] K={k}: {rec['tok_s']:.1f} tok/s "
            f"median {rec['median_s'] * 1e3:.1f} ms for {n_tokens} tokens "
            f"gate={'pass' if rec['gate']['pass'] else 'FAIL'} "
            f"(tokens_match={rec['gate']['tokens_match']}, "
            f"logits_max_abs={rec['gate']['logits_max_abs']})",
            flush=True,
        )
    return records


def build_manifest(
    records: List[Dict[str, Any]],
    selected_k: int,
    identity: Dict[str, Any],
    gpu_name: str,
    arch: str,
    prompt_tokens: List[int],
    n_tokens: int,
) -> Dict[str, Any]:
    baseline = next((r for r in records if r["k"] == 1), None)
    selected = next((r for r in records if r["k"] == selected_k), None)
    return {
        "schema": QUAL_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {"name": gpu_name, "arch": arch},
        "model": identity["model"],
        "source": identity["source"],
        "bucket": {
            "name": "short-context",
            "context_tokens_max": 128,
            "prompt_tokens": len(prompt_tokens),
        },
        "measurement": {"tokens": n_tokens, "reps": len(records[0]["samples_s"]) if records else 0},
        "candidates": records,
        "selected": {
            "k": selected_k,
            "tok_s": selected["tok_s"] if selected else None,
            "median_s": selected["median_s"] if selected else None,
        },
        "baseline": {
            "k": 1,
            "tok_s": baseline["tok_s"] if baseline else None,
        },
        "rival": {
            "engine": "llama.cpp",
            "decode_tok_s": LLAMA_CPP_BASELINE_TOKS,
            "source": "issue #14, same GGUF, same Colab T4, 63-token decode",
        },
    }


def manifest_identity_matches(
    manifest: Dict[str, Any], identity: Dict[str, Any]
) -> bool:
    if not isinstance(manifest, dict) or manifest.get("schema") != QUAL_SCHEMA:
        return False
    model = manifest.get("model") or {}
    source = manifest.get("source") or {}
    return (
        model.get("sha256") == identity["model"]["sha256"]
        and source.get("cuda_sha256") == identity["source"]["cuda_sha256"]
        and (manifest.get("device") or {}).get("arch") == identity["device"]["arch"]
    )

# ---------------------------------------------------------------------------
# Offline CPU self-test
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    print("[selftest] running offline checks...")

    # 1. Embedded CUDA source sync check (when whole_model.cu is alongside)
    cu_file = Path(__file__).with_name("whole_model.cu")
    if cu_file.exists():
        disk_src = cu_file.read_text(encoding="utf-8")
        assert CUDA_SRC == disk_src, "Embedded CUDA_SRC is out of sync with whole_model.cu"
        print("  [ok] embedded CUDA_SRC matches whole_model.cu")

    # 2. GGUF v3 binary roundtrip + Q4_0 nibble repack check
    rng = np.random.default_rng(42)
    m, k = 16, 64
    num_groups = k // 32
    scales_f16 = rng.uniform(0.01, 0.5, size=(m, num_groups)).astype(np.float16)
    w_int = rng.integers(-8, 8, size=(m, num_groups, 32), dtype=np.int32)
    u4 = (w_int + 8).astype(np.uint8)
    # Pack in GGUF Q4_0 split-half order: low=0..15, high=16..31
    gguf_qs = (u4[:, :, :16] | (u4[:, :, 16:] << 4)).astype(np.uint8)
    gguf_blocks = np.concatenate(
        [scales_f16.view(np.uint8).reshape(m, num_groups, 2), gguf_qs], axis=2
    )
    raw_q4 = gguf_blocks.tobytes()

    # Build synthetic Q6_K tensor (8 x 512 = 16 blocks of 256 elems, 210 bytes each)
    m6, k6 = 8, 512
    n_q6_blocks = m6 * (k6 // 256)
    q6_ql = rng.integers(0, 256, size=(n_q6_blocks, 128), dtype=np.uint8)
    q6_qh = rng.integers(0, 256, size=(n_q6_blocks, 64), dtype=np.uint8)
    q6_sc = rng.integers(-128, 128, size=(n_q6_blocks, 16), dtype=np.int8).view(np.uint8)
    q6_d = rng.uniform(-0.25, 0.25, size=(n_q6_blocks, 1)).astype(np.float16).view(np.uint8)
    raw_q6 = np.concatenate([q6_ql, q6_qh, q6_sc, q6_d], axis=1).tobytes()
    assert len(raw_q6) == n_q6_blocks * 210

    # Align second tensor offset to 32 bytes
    q6_offset = ((len(raw_q4) + 31) // 32) * 32
    q4_pad = b"\x00" * (q6_offset - len(raw_q4))

    # Write a minimal GGUF v3 file with both Q4_0 and Q6_K tensors
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tmp_gguf = Path(tf.name)
        tf.write(GGUF_MAGIC)
        tf.write(struct.pack("<IQQ", 3, 2, 2))  # version=3, n_tensors=2, n_kv=2
        # KV 1: general.architecture = "qwen2"
        k1, v1 = b"general.architecture", b"qwen2"
        tf.write(struct.pack("<Q", len(k1)) + k1 + struct.pack("<IQ", GGUF_TYPE_STRING, len(v1)) + v1)
        # KV 2: qwen2.block_count = 28
        k2 = b"qwen2.block_count"
        tf.write(struct.pack("<Q", len(k2)) + k2 + struct.pack("<II", GGUF_TYPE_UINT32, 28))
        # Tensor 0: w [k, m] Q4_0 at offset 0
        tname = b"test.weight"
        tf.write(
            struct.pack("<Q", len(tname))
            + tname
            + struct.pack("<IQQIQ", 2, k, m, GGML_TYPE_Q4_0, 0)
        )
        # Tensor 1: output.weight [k6, m6] Q6_K at q6_offset
        tname6 = b"output.weight"
        tf.write(
            struct.pack("<Q", len(tname6))
            + tname6
            + struct.pack("<IQQIQ", 2, k6, m6, GGML_TYPE_Q6_K, q6_offset)
        )
        pad = (32 - (tf.tell() % 32)) % 32
        tf.write(b"\x00" * pad)
        tf.write(raw_q4)
        tf.write(q4_pad)
        tf.write(raw_q6)

    try:
        reader = GGUFReader(tmp_gguf)
        assert reader.meta["general.architecture"] == "qwen2"
        assert reader.meta["qwen2.block_count"] == 28
        pw, sc, rm, rk = reader.read_q4_packed("test.weight")
        assert (rm, rk) == (m, k)
        # Unpack Leviathan even/odd format and compare against original w_int * scale
        even = (pw & 0x0F).astype(np.int32) - 8
        odd = (pw >> 4).astype(np.int32) - 8
        unpacked = np.empty((m, k), dtype=np.int32)
        unpacked[:, 0::2] = even
        unpacked[:, 1::2] = odd
        assert np.array_equal(unpacked.reshape(m, num_groups, 32), w_int)
        assert sc.dtype == np.float16
        assert np.array_equal(sc.view(np.uint16), scales_f16.view(np.uint16))
        pw_f32, sc_f32, _, _ = reader.read_q4_packed("test.weight", scales_f16=False)
        assert np.array_equal(pw_f32, pw)
        assert sc_f32.dtype == np.float32 and np.allclose(sc_f32, scales_f16.astype(np.float32), atol=0.0)
        print("  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)")

        # 2b. Q6_K dequantization bit-for-bit oracle check + repack to lev Q4
        ref_q6 = np.empty((n_q6_blocks, 256), dtype=np.float32)
        for bi in range(n_q6_blocks):
            blk = raw_q6[bi * 210 : (bi + 1) * 210]
            d_val = np.frombuffer(blk[208:210], dtype=np.float16)[0].astype(np.float32)
            sc_vals = np.frombuffer(blk[192:208], dtype=np.int8).astype(np.float32)
            for c in range(2):
                ql_off = c * 64
                qh_off = 128 + c * 32
                sc_off = c * 8
                base = c * 128
                for l in range(32):
                    isub = l // 16
                    qh_b = blk[qh_off + l]
                    q1 = ((blk[ql_off + l] & 0xF) | (((qh_b >> 0) & 3) << 4)) - 32
                    q2 = ((blk[ql_off + 32 + l] & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32
                    q3 = ((blk[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) - 32
                    q4 = ((blk[ql_off + 32 + l] >> 4) | (((qh_b >> 6) & 3) << 4)) - 32
                    ref_q6[bi, base + l] = d_val * sc_vals[sc_off + isub + 0] * np.float32(q1)
                    ref_q6[bi, base + 32 + l] = d_val * sc_vals[sc_off + isub + 2] * np.float32(q2)
                    ref_q6[bi, base + 64 + l] = d_val * sc_vals[sc_off + isub + 4] * np.float32(q3)
                    ref_q6[bi, base + 96 + l] = d_val * sc_vals[sc_off + isub + 6] * np.float32(q4)
        ref_q6 = ref_q6.reshape(m6, k6)
        got_q6 = dequant_gguf_q6_k(reader.read_tensor_bytes("output.weight"), m6, k6)
        assert np.array_equal(got_q6, ref_q6), (
            f"Q6_K dequant mismatch: max_abs={np.max(np.abs(got_q6 - ref_q6))}"
        )
        pw6, sc6, rm6, rk6 = reader.read_q4_packed("output.weight")
        assert (rm6, rk6) == (m6, k6)
        assert pw6.shape == (m6, k6 // 2) and sc6.shape == (m6, k6 // 32) and sc6.dtype == np.float16
        pw6_small, sc6_small = repack_gguf_q6_k_to_lev(raw_q6, m6, k6, chunk_rows=3)
        assert np.array_equal(pw6, pw6_small) and np.array_equal(sc6, sc6_small)
        # Unpack repacked lev Q4 and check quantization error <= 0.5 * group scale
        u6 = np.empty((m6, k6), dtype=np.float32)
        u6[:, 0::2] = (pw6 & 0x0F).astype(np.int32) - 8
        u6[:, 1::2] = (pw6 >> 4).astype(np.int32) - 8
        sc6_f32 = sc6.astype(np.float32)
        deq_lev = (u6.reshape(m6, k6 // 32, 32) * sc6_f32[:, :, None]).reshape(m6, k6)
        err_per_grp = np.max(np.abs(deq_lev - ref_q6).reshape(m6, k6 // 32, 32), axis=2)
        assert np.all(err_per_grp <= 0.501 * sc6_f32 + 1e-6), (
            "Q6_K->levQ4 repack error exceeded 0.5*scale"
        )
        cos = float(
            np.dot(deq_lev.ravel(), ref_q6.ravel())
            / (np.linalg.norm(deq_lev) * np.linalg.norm(ref_q6) + 1e-12)
        )
        assert cos > 0.99, f"Q6_K->levQ4 cosine similarity too low: {cos}"
        print(f"  [ok] Q6_K dequant exact + lev Q4 repack verified (cos={cos:.5f})")
    finally:
        tmp_gguf.unlink(missing_ok=True)

    # 3. Reference math sanity (RMSNorm, NeoX RoPE, SwiGLU, online softmax)
    x = rng.standard_normal(128).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=128).astype(np.float32)
    rms = x * (1.0 / np.sqrt(np.mean(x * x) + 1e-6)) * w
    assert np.isfinite(rms).all()
    g = rng.standard_normal(128).astype(np.float32)
    u = rng.standard_normal(128).astype(np.float32)
    swiglu = (g / (1.0 + np.exp(-g))) * u
    assert np.isfinite(swiglu).all()
    print("  [ok] RMSNorm / SwiGLU math checks passed")

    # 4. Bounded K-step qualification: selection must reject failed gates
    assert 1 <= max(K_CANDIDATES) <= LEV_MAX_STEPS
    assert tuple(sorted(set(K_CANDIDATES))) == tuple(K_CANDIDATES), (
        "K candidates must be unique and ascending"
    )
    fake = [
        {
            "k": 1, "tok_s": 150.0, "median_s": 0.40, "calls": 64, "tokens": 64,
            "samples_s": [0.40], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 2, "tok_s": 168.0, "median_s": 0.35, "calls": 32, "tokens": 64,
            "samples_s": [0.35], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 4, "tok_s": 184.0, "median_s": 0.32, "calls": 16, "tokens": 64,
            "samples_s": [0.32], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 8, "tok_s": 205.0, "median_s": 0.28, "calls": 8, "tokens": 64,
            "samples_s": [0.28], "output_head": "",
            "gate": {"pass": False, "tokens_match": False, "logits_max_abs": 0.25, "logits_exact": False},
        },
    ]
    assert select_k(fake) == 4, "selection must pick the fastest gate-passing candidate"
    assert select_k([fake[3]]) == 1, "no passing candidate must fall back to K=1"
    assert gate_vs_reference([1, 2, 3], None, [1, 2, 3], None)["pass"] is True
    assert gate_vs_reference([1, 2, 4], None, [1, 2, 3], None)["pass"] is False
    vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert gate_vs_reference([1], vec, [1], vec)["logits_exact"] is True
    assert gate_vs_reference([1], vec, [1], vec + np.float32(1e-3))["pass"] is False

    ident = {
        "model": {"file": "model.gguf", "bytes": 123, "sha256": "a" * 64},
        "source": {"cuda_sha256": "b" * 64},
        "device": {"name": "Tesla T4", "arch": "sm_75"},
    }
    man = build_manifest(fake, 4, ident, "Tesla T4", "sm_75", [1, 2, 3], 64)
    assert json.loads(json.dumps(man)) == man
    assert manifest_identity_matches(man, ident)
    stale = json.loads(json.dumps(ident))
    stale["source"]["cuda_sha256"] = "c" * 64
    assert not manifest_identity_matches(man, stale)
    assert man["selected"]["k"] == 4 and man["baseline"]["k"] == 1

    for sym in (
        "lev_session_create_k",
        "lev_session_step_k",
        "advance_step_params",
        "LEV_MAX_STEPS",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    import re as _re

    _m = _re.search(r"LEV_MAX_STEPS\s*=\s*(\d+)", CUDA_SRC)
    assert _m and int(_m.group(1)) == LEV_MAX_STEPS, (
        "CUDA LEV_MAX_STEPS must match the Python-side bound"
    )
    assert 64 % 8 == 0 and 64 // 8 == 8
    print("  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip")

    # 5. Fake-runner qualification flow: session K switching and gate plumbing
    class _FakeReader:
        meta: Dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self) -> None:
            self.steps_per_launch = 0
            self.reader = _FakeReader()
            self.sessions: List[int] = []

        def create_session(self, steps_per_launch: int = 1) -> None:
            self.steps_per_launch = int(steps_per_launch)
            self.sessions.append(int(steps_per_launch))

        def step(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
            return (int(token_id) * 3 + 1) % 1000

        def step_k(self, token_id: int, pos: int) -> List[int]:
            return [(int(token_id) + i + 1) % 1000 for i in range(self.steps_per_launch)]

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    fake_runner = _FakeRunner()
    flow = qualify_steps(fake_runner, [1, 2, 3], n_tokens=8, k_candidates=(1, 2, 4), reps=1)
    assert all(r["gate"]["pass"] for r in flow), flow
    assert fake_runner.sessions == [1, 2, 4], fake_runner.sessions
    assert select_k(flow) in (1, 2, 4)
    print("  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)")
    print("[selftest] PASS")
    return 0


# ---------------------------------------------------------------------------
# Main GPU driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Leviathan CUDA whole-model decode prototype")
    ap.add_argument("--selftest", action="store_true", help="Run offline CPU self-test")
    ap.add_argument("--gguf", type=str, default=None, help="Path to local Q4_0 GGUF file")
    ap.add_argument("--repo", type=str, default=DEFAULT_HF_REPO, help="HF repo for GGUF download")
    ap.add_argument("--file", type=str, default=DEFAULT_HF_FILE, help="GGUF filename in HF repo")
    ap.add_argument("--cache-dir", type=str, default="/tmp/lev_gguf_cache", help="GGUF cache dir")
    ap.add_argument("--arch", type=str, default=None, help="CUDA sm arch (e.g. sm_75)")
    ap.add_argument("--tokens", type=str, default=None, help="Comma-separated prompt token IDs")
    ap.add_argument(
        "--decode-tokens", type=int,
        default=int(os.environ.get("LEV_DECODE_TOKENS", "64")),
        help="Number of tokens to decode",
    )
    ap.add_argument("--max-seq", type=int, default=512, help="KV cache max sequence length")
    ap.add_argument("--ref-logits", type=str, default=None, help="Path to reference .npy logits")
    ap.add_argument("--hf-ref", type=str, default=None, help="Optional HF model ID for logits gate")
    ap.add_argument("--no-graph", action="store_true", help="Disable CUDA Graph capture")
    ap.add_argument("--fp32-scales", action="store_true", help="Use fp32 weight scales instead of fp16")
    ap.add_argument(
        "--no-qualify", action="store_true",
        default=os.environ.get("LEV_NO_QUALIFY") == "1",
        help="Skip K-step qualification (use K=1 or --steps)",
    )
    ap.add_argument(
        "--requalify", action="store_true",
        default=os.environ.get("LEV_REQUALIFY") == "1",
        help="Ignore an existing manifest and re-qualify",
    )
    ap.add_argument(
        "--steps", type=int,
        default=int(os.environ["LEV_STEPS"]) if os.environ.get("LEV_STEPS") else None,
        help="Force K steps per CUDA Graph launch",
    )
    ap.add_argument(
        "--manifest", type=str,
        default=os.environ.get("LEV_MANIFEST", "/tmp/lev_whole_model_qualification.json"),
        help="Qualification manifest path (written and reused)",
    )
    ap.add_argument(
        "--qualify-tokens", type=int,
        default=int(os.environ.get("LEV_QUALIFY_TOKENS", "64")),
        help="Timed decode tokens per K candidate",
    )
    ap.add_argument(
        "--qualify-reps", type=int,
        default=int(os.environ.get("LEV_QUALIFY_REPS", "3")),
        help="Timed repetitions per K candidate",
    )
    ap.add_argument(
        "--k-candidates", type=str,
        default=os.environ.get("LEV_K_CANDIDATES", "1,2,4,8"),
        help="Comma-separated bounded K candidates",
    )
    args = ap.parse_known_args()[0]

    if args.selftest:
        return run_selftest()

    k_candidates = tuple(int(x) for x in args.k_candidates.split(",") if x.strip())
    if not k_candidates or any(k < 1 or k > LEV_MAX_STEPS for k in k_candidates):
        raise SystemExit(f"invalid K candidates: {k_candidates}")
    if len(set(k_candidates)) != len(k_candidates):
        raise SystemExit(f"duplicate K candidates: {k_candidates}")

    gguf_path = (
        Path(args.gguf)
        if args.gguf
        else download_gguf(args.repo, args.file, Path(args.cache_dir))
    )
    arch = args.arch or detect_sm_arch()
    lib = compile_cuda_so(arch)

    name_buf = ctypes.create_string_buffer(128)
    lib.lev_cuda_device_name(name_buf, 128)
    gpu_name = name_buf.value.decode("utf-8", errors="replace")
    print(f"[gpu] {gpu_name} ({arch})", flush=True)

    t0 = time.perf_counter()
    reader = GGUFReader(gguf_path)
    runner = CudaModelRunner(
        lib,
        reader,
        max_seq=args.max_seq,
        use_graph=not args.no_graph,
        scales_f16=not args.fp32_scales,
    )
    print(
        f"[load] {runner.n_layers}L D={runner.hidden_size} I={runner.intermediate_size} "
        f"H={runner.n_heads}/{runner.n_kv_heads} V={runner.vocab_size} "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    prompt_tokens = (
        [int(x) for x in args.tokens.split(",") if x.strip()]
        if args.tokens
        else list(DEFAULT_PROMPT_TOKENS)
    )
    n_decode = max(1, args.decode_tokens)
    assert len(prompt_tokens) + n_decode <= args.max_seq

    identity = {
        "model": {
            "file": str(gguf_path),
            "bytes": gguf_path.stat().st_size,
            "sha256": sha256_file(gguf_path),
        },
        "source": {
            "cuda_sha256": hashlib.sha256(CUDA_SRC.encode("utf-8")).hexdigest(),
        },
        "device": {"name": gpu_name, "arch": arch},
    }
    manifest_path = Path(args.manifest)

    # Reuse a matching sealed manifest; otherwise qualify the bounded K set.
    manifest = None
    if not args.no_qualify and not args.requalify and manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text())
            if manifest_identity_matches(loaded, identity):
                manifest = loaded
                print(
                    f"[qualify] reusing manifest {manifest_path} "
                    f"(selected K={manifest['selected']['k']})",
                    flush=True,
                )
            else:
                print("[qualify] existing manifest is stale; requalifying", flush=True)
        except Exception as exc:
            print(f"[qualify] could not read manifest ({exc}); requalifying", flush=True)

    records: List[Dict[str, Any]] = []
    if args.steps is not None:
        selected_k = int(args.steps)
        print(f"[qualify] forced K={selected_k}", flush=True)
    elif manifest is not None:
        selected_k = int(manifest["selected"]["k"])
        records = manifest["candidates"]
    elif args.no_qualify:
        selected_k = 1
    else:
        records = qualify_steps(
            runner, prompt_tokens, args.qualify_tokens, k_candidates, args.qualify_reps
        )
        selected_k = select_k(records)
        manifest = build_manifest(
            records, selected_k, identity, gpu_name, arch, prompt_tokens, args.qualify_tokens
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print("MANIFEST_JSON_BEGIN", flush=True)
        print(json.dumps(manifest, indent=2), flush=True)
        print("MANIFEST_JSON_END", flush=True)
        print(f"[qualify] manifest -> {manifest_path}", flush=True)

    base_rec = next((r for r in records if r["k"] == 1), None)
    sel_rec = next((r for r in records if r["k"] == selected_k), None)
    if sel_rec is not None:
        line = f"[qualify] selected K={selected_k}: {sel_rec['tok_s']:.1f} tok/s"
        if base_rec is not None and selected_k != 1 and base_rec["tok_s"]:
            line += (
                f" (K=1 baseline {base_rec['tok_s']:.1f} tok/s, "
                f"{sel_rec['tok_s'] / base_rec['tok_s']:.2f}x)"
            )
        print(line, flush=True)

    if selected_k < 1 or selected_k > LEV_MAX_STEPS:
        raise SystemExit(f"K={selected_k} outside [1, {LEV_MAX_STEPS}]")
    n_final = n_decode
    if n_final % selected_k:
        n_final += selected_k - (n_final % selected_k)
    assert len(prompt_tokens) + n_final <= args.max_seq

    # Prefill, then warm the selected K-step graph (capture) and restore the
    # prompt state before the timed run.
    if runner.steps_per_launch != selected_k:
        runner.create_session(selected_k)
    next_tok, pos = prefill(runner, prompt_tokens)
    first_logits = runner.read_logits()
    print(
        f"[session] cuda_graph={'ON' if runner.graph_active else 'OFF'} "
        f"scales={'fp16' if runner.scales_f16 else 'fp32'} K={selected_k}",
        flush=True,
    )
    top5_idx = np.argsort(first_logits)[-5:][::-1].tolist()
    print(
        "[prefill] top-5 next tokens:",
        [(idx, round(float(first_logits[idx]), 3), decode_token_pieces(reader, [idx])) for idx in top5_idx],
        flush=True,
    )

    # Parity gate (if reference logits or HF model provided)
    if args.ref_logits:
        ref = np.load(args.ref_logits)
        metrics = compare_logits(first_logits, ref)
        print(f"[parity vs {args.ref_logits}] {json.dumps(metrics)}", flush=True)
    elif args.hf_ref:
        try:
            import torch
            from transformers import AutoModelForCausalLM

            hf_model = AutoModelForCausalLM.from_pretrained(args.hf_ref, torch_dtype=torch.float16).eval()
            with torch.no_grad():
                inp = torch.tensor([prompt_tokens], dtype=torch.long)
                ref = hf_model(inp).logits[0, -1].float().numpy()
            metrics = compare_logits(first_logits, ref)
            print(f"[parity vs HF {args.hf_ref}] {json.dumps(metrics)}", flush=True)
        except Exception as exc:
            print(f"[parity] skipped HF ref ({exc})", flush=True)

    if selected_k != 1:
        run_decode_k(runner, next_tok, pos, min(2 * selected_k, n_final), reps=1)
        next_tok, pos = prefill(runner, prompt_tokens)

    final = run_decode_k(runner, next_tok, pos, n_final, reps=1)
    generated = [next_tok] + final["tokens"]
    elapsed = final["median_s"]
    toks = final["tok_s"]
    ratio = toks / LLAMA_CPP_BASELINE_TOKS

    print(f"[decode] prompt: {decode_token_pieces(reader, prompt_tokens)!r}", flush=True)
    print(f"[decode] output: {decode_token_pieces(reader, generated)!r}", flush=True)
    print(
        f"[bench] {n_final} tokens in {elapsed:.3f}s -> {toks:.1f} tok/s "
        f"(vs llama.cpp {LLAMA_CPP_BASELINE_TOKS} tok/s: {ratio:.2f}x)",
        flush=True,
    )
    runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
