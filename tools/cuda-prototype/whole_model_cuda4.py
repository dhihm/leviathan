"""CUDA source for the standalone whole-model decode driver (part D).

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. Kept byte-for-byte identical to whole_model4.cu (cycle 5 Q4_K
matvec slice 1: the q4k_matvec_rows candidate kernels and the
lev_q4k_matvec_create / _run / _bench / _destroy entry points; the cycle-6
whole-model stream launcher lev_launch_q4k_matvec; and the cycle-7 int8
activation-quantized dp4a variant q4k_matvec_dp4a_rows /
lev_launch_q4k_matvec_dp4a); whole_model.py
concatenates CUDA_SRC_A + CUDA_SRC_B + CUDA_SRC_C + CUDA_SRC_D, writes the
result to a temporary .cu and compiles it with nvcc.

Byte-for-byte sync with whole_model4.cu is checked by --selftest.
"""

CUDA_SRC_D = r"""// ---------------------------------------------------------------------------
// 11. Q4_K matvec (cycle 5, AUTONOMOUS_LOOP backlog #5, slice 1; cycle 6
//     adds the whole-model launcher; cycle 7 adds the int8 dp4a variant).
//
// Catalog op: q4k_matvec. The cycle-5 part is the weight-side Q4_K kernel
// candidate set. Cycle 6 adds lev_launch_q4k_matvec, the stream launcher the
// decode graph uses for whole-model Q4_K_M binding; the op-level entry points
// keep their memset+sync semantics and their sealed R selection. Cycle 7 adds
// the int8 activation-quantized dp4a candidate:
//
//   variant fp32 (sealed cycle-5 kernel, R=4): the kernel dequantizes Q4_K
//     in registers and consumes fp32 activations.
//   variant dp4a (cycle-7 candidate, R in {2,4,8}): activations are quantized
//     per 32-element group by the existing decode-graph quant kernels
//     (rmsnorm_quant_f32 / attn_decode_gqa_quant / swiglu_quant_f32), and the
//     kernel consumes the int8 group values, the fp32 group scale sx and the
//     int32 group sum sumq. Because a Q4_K sub-block is exactly 32 elements,
//     the activation group g = super-block*8 + sub-block aligns exactly with
//     the (d*scale, dmin*min) pair, so each sub-block contributes
//
//       y += sx * (d*sc * sum(q_i * xq_i) - dmin*mn * sum(xq_i))
//
//     The nibble product is 8x __dp4a per sub-block (4 nibbles per byte) and
//     the int8 activation bytes are reconstructed in-register from the
//     lev-Q4_0 even/odd quant layout with __byte_perm. This replaces 32
//     scalar FMAs per sub-block per row by 8 dp4a per sub-block per row plus
//     a single scale-aware FMA, so the kernel is no longer instruction-bound.
//
// GGML block_q4_K (144 bytes per 256 weights):
//   bytes [0:2]    d      fp16 super-block scale
//   bytes [2:4]    dmin   fp16 super-block min scale
//   bytes [4:16]   scales/mins, 8 x 6-bit scales + 8 x 6-bit mins
//   bytes [16:144] qs     128 nibble bytes
//
// The nibble layout is the GGML Q4_K layout: for every pair of 32-weight
// sub-blocks (elements j..j+31 and j+32..j+63, j in {0,64,128,192}), byte l
// of qs holds the quant of element j+l in its LOW nibble and the quant of
// element j+32+l in its HIGH nibble. This is the same order the GGML
// reference dequantize_row_q4_K / ggml_vec_dot_q4_K_q8_K walk, and the host
// oracle in whole_model_q4k.py reproduces it exactly.
//
// Dequant value for subgroup j, element l:
//   w = d * scale[j] * q - dmin * min[j]
//
// Kernel shape (bounded candidates): R rows per warp, R in {2, 4, 8}. The 32
// lanes of a warp split the 8 sub-blocks of a 256-weight super-block
// (sub = lane & 7) and stride the super-blocks (sb = lane >> 3, += 4). Every
// lane loads its 32 quants and the 32 activation values once, reuses them for
// all R rows, and accumulates in fp32. The per-row 32-lane butterfly is the
// same reduction shape as lev_store_rows; the accumulation order is NOT the
// host oracle's order, so the gate is a stated tolerance, never bitwise.
//
// Entry points:
//   lev_q4k_matvec_create(m, k, w, x, y, &ctx)             bind fp32 buffers
//   lev_q4k_matvec_create_dp4a(m, k, w, qxe, qxo, sx, sumq, y, &ctx)
//                                                          bind dp4a buffers
//   lev_q4k_matvec_run(ctx, rows_per_warp)      memset y + launch + sync
//   lev_q4k_matvec_bench(ctx, rows_per_warp, reps, out_ms)
//   lev_q4k_matvec_destroy(ctx)
//   lev_launch_q4k_matvec(w, x, y, m, k, R, bias, add_to_y, stream)
//     cycle-6 whole-model launcher (no memset, no sync; optional bias and
//     residual add, null/0 for the sealed op-level path)
//   lev_launch_q4k_matvec_dp4a(w, qxe, qxo, sx, sumq, y, m, k, R, bias,
//                              add_to_y, stream)
//     cycle-7 whole-model launcher for the int8 activation variant.
// ---------------------------------------------------------------------------

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

constexpr int LEV_Q4K_QK = 256;
constexpr int LEV_Q4K_BLOCK_BYTES = 144;
constexpr int LEV_Q4K_MAX_R = 8;

// GGML get_scale_min_k4: unpack one 6-bit scale and one 6-bit min from the
// 12-byte packed scale array. `q` points at block byte 4 (the scale array).
__device__ __forceinline__ void lev_q4k_get_scale_min(
    int j, const uint8_t* q, uint8_t* sc, uint8_t* mn
) {
    if (j < 4) {
        *sc = q[j] & 63u;
        *mn = q[j + 4] & 63u;
    } else {
        *sc = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct LevQ4KCtx {
    int32_t m;
    int32_t k;
    int32_t blocks_per_row;
    const uint8_t* w;      // device, [m * blocks_per_row, 144]
    const float* x;        // device, [k] (variant 0: fp32 activations)
    const int32_t* qxe;    // device, [(k/32)*4] (variant 1: even int8 bytes)
    const int32_t* qxo;    // device, [(k/32)*4] (variant 1: odd int8 bytes)
    const float* sx;       // device, [k/32] (variant 1: group scale)
    const int32_t* sumq;   // device, [k/32] (variant 1: sum of int8 values)
    float* y;              // device, [m]
    int32_t variant;       // 0: fp32 (sealed), 1: int8 dp4a (cycle 7)
};

// Butterfly + bias/residual epilogue shared by both variants. It is the same
// reduction order as lev_store_rows, so a warp produces the same row dot for
// a given per-lane partial sum regardless of the variant.
template<int R>
__device__ __forceinline__ void lev_q4k_store_rows(
    const float* __restrict__ bias,
    float* __restrict__ y,
    int row0,
    int lane,
    int nr,
    int add_to_y,
    const float* acc
) {
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nr) {
            float a = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, o);
            }
            if (lane == 0) {
                float out = a;
                if (bias != nullptr) {
                    out += bias[row0 + r];
                }
                if (add_to_y != 0) {
                    out += y[row0 + r];
                }
                y[row0 + r] = out;
            }
        }
    }
}

}  // namespace

// One warp owns R rows. Lane (sub, sb) accumulates subgroup `sub` across the
// super-blocks sb, sb+4, ... and the warp butterfly produces the row dot.
// This is the sealed cycle-5 fp32 kernel; its arithmetic is unchanged.
template<int R>
__global__ void q4k_matvec_rows(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m,
    int blocks_per_row,
    int add_to_y
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = warp_id * R;
    if (row0 >= m) {
        return;
    }
    const int nr = min(R, m - row0);
    const int sub = lane & 7;
    const int sb0 = lane >> 3;
    const int sb_step = 4;  // 32 lanes / 8 subgroups
    const int pair = sub >> 1;
    const int high = sub & 1;
    const int q_off = 16 + pair * 32;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int sb = sb0; sb < blocks_per_row; sb += sb_step) {
        const float* xb = x + (size_t)sb * LEV_Q4K_QK + sub * 32;
        float xv[32];
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            xv[l] = xb[l];
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                const uint8_t* blk =
                    w + ((size_t)(row0 + r) * (size_t)blocks_per_row + (size_t)sb) *
                        (size_t)LEV_Q4K_BLOCK_BYTES;
                const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
                const __half* hd = reinterpret_cast<const __half*>(&hdr);
                const float d = __half2float(hd[0]);
                const float dmin = __half2float(hd[1]);
                uint8_t sc = 0;
                uint8_t mn = 0;
                lev_q4k_get_scale_min(
                    sub, reinterpret_cast<const uint8_t*>(&hdr) + 4, &sc, &mn
                );
                const float dsub = d * (float)sc;
                const float msub = dmin * (float)mn;
                const uint4 q0 = *reinterpret_cast<const uint4*>(blk + q_off);
                const uint4 q1 = *reinterpret_cast<const uint4*>(blk + q_off + 16);
                const uint8_t* qb0 = reinterpret_cast<const uint8_t*>(&q0);
                const uint8_t* qb1 = reinterpret_cast<const uint8_t*>(&q1);
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const int q = high ? (qb0[l] >> 4) : (qb0[l] & 0x0F);
                    acc[r] += (dsub * (float)q - msub) * xv[l];
                }
                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    const int q = high ? (qb1[l] >> 4) : (qb1[l] & 0x0F);
                    acc[r] += (dsub * (float)q - msub) * xv[16 + l];
                }
            }
        }
    }

    lev_q4k_store_rows<R>(bias, y, row0, lane, nr, add_to_y, acc);
}

// Cycle 7: int8 activation-quantized dp4a variant. Same warp/row/lane
// partition and the same epilogue as q4k_matvec_rows; only the per-sub-block
// arithmetic changes.
//
// The activation group g = sb*8 + sub is exactly the 32-element group the
// decode-graph quant kernels produce, so sx[g] and sumq[g] apply to the whole
// sub-block. qxe/qxo hold the lev-Q4_0 even/odd int8 layout:
//   qxe[g*4+w].byte b = xq[8w + 2b],  qxo[g*4+w].byte b = xq[8w + 2b + 1]
// __byte_perm interleaves each (even, odd) word pair back into natural order:
//   0x5140 -> xq[8w+0..3], 0x7362 -> xq[8w+4..7]
// The Q4_K nibbles for sub-block `sub` are the low (sub even) or high (sub
// odd) nibbles of the 32 chunk bytes, i.e. natural order too, so each 4-byte
// nibble word lines up with one natural-order activation word for __dp4a.
//
// The nibble shift is a per-lane value (`high` varies with lane), so it is
// computed as a variable shift rather than an if/else; a branch would be
// divergent within the warp and would double the dp4a instruction count.
template<int R>
__global__ void q4k_matvec_dp4a_rows(
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    float* __restrict__ y,
    const float* __restrict__ bias,
    int m,
    int blocks_per_row,
    int add_to_y
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = warp_id * R;
    if (row0 >= m) {
        return;
    }
    const int nr = min(R, m - row0);
    const int sub = lane & 7;
    const int sb0 = lane >> 3;
    const int sb_step = 4;  // 32 lanes / 8 subgroups
    const int pair = sub >> 1;
    const int high = sub & 1;
    const int q_off = 16 + pair * 32;
    const uint32_t nshift = (uint32_t)high * 4u;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }

    for (int sb = sb0; sb < blocks_per_row; sb += sb_step) {
        const int g = sb * 8 + sub;
        const float s = sx[g];
        const float ssum = (float)sumq[g];
        const int4 qe4 = *reinterpret_cast<const int4*>(qxe + (size_t)g * 4);
        const int4 qo4 = *reinterpret_cast<const int4*>(qxo + (size_t)g * 4);
        // Natural-order int8 activation words (elements 0..31 of group g).
        const int32_t xa0 = (int32_t)__byte_perm((uint32_t)qe4.x, (uint32_t)qo4.x, 0x5140);
        const int32_t xb0 = (int32_t)__byte_perm((uint32_t)qe4.x, (uint32_t)qo4.x, 0x7362);
        const int32_t xa1 = (int32_t)__byte_perm((uint32_t)qe4.y, (uint32_t)qo4.y, 0x5140);
        const int32_t xb1 = (int32_t)__byte_perm((uint32_t)qe4.y, (uint32_t)qo4.y, 0x7362);
        const int32_t xa2 = (int32_t)__byte_perm((uint32_t)qe4.z, (uint32_t)qo4.z, 0x5140);
        const int32_t xb2 = (int32_t)__byte_perm((uint32_t)qe4.z, (uint32_t)qo4.z, 0x7362);
        const int32_t xa3 = (int32_t)__byte_perm((uint32_t)qe4.w, (uint32_t)qo4.w, 0x5140);
        const int32_t xb3 = (int32_t)__byte_perm((uint32_t)qe4.w, (uint32_t)qo4.w, 0x7362);

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                const uint8_t* blk =
                    w + ((size_t)(row0 + r) * (size_t)blocks_per_row + (size_t)sb) *
                        (size_t)LEV_Q4K_BLOCK_BYTES;
                const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
                const __half* hd = reinterpret_cast<const __half*>(&hdr);
                const float d = __half2float(hd[0]);
                const float dmin = __half2float(hd[1]);
                uint8_t sc = 0;
                uint8_t mn = 0;
                lev_q4k_get_scale_min(
                    sub, reinterpret_cast<const uint8_t*>(&hdr) + 4, &sc, &mn
                );
                const float dsub = d * (float)sc;
                const float msub = dmin * (float)mn;
                const uint4 q0 = *reinterpret_cast<const uint4*>(blk + q_off);
                const uint4 q1 = *reinterpret_cast<const uint4*>(blk + q_off + 16);
                int32_t dot = 0;
                dot = __dp4a((int)((q0.x >> nshift) & 0x0F0F0F0Fu), xa0, dot);
                dot = __dp4a((int)((q0.y >> nshift) & 0x0F0F0F0Fu), xb0, dot);
                dot = __dp4a((int)((q0.z >> nshift) & 0x0F0F0F0Fu), xa1, dot);
                dot = __dp4a((int)((q0.w >> nshift) & 0x0F0F0F0Fu), xb1, dot);
                dot = __dp4a((int)((q1.x >> nshift) & 0x0F0F0F0Fu), xa2, dot);
                dot = __dp4a((int)((q1.y >> nshift) & 0x0F0F0F0Fu), xb2, dot);
                dot = __dp4a((int)((q1.z >> nshift) & 0x0F0F0F0Fu), xa3, dot);
                dot = __dp4a((int)((q1.w >> nshift) & 0x0F0F0F0Fu), xb3, dot);
                acc[r] += s * (dsub * (float)dot - msub * ssum);
            }
        }
    }

    lev_q4k_store_rows<R>(bias, y, row0, lane, nr, add_to_y, acc);
}

static int lev_q4k_launch(LevQ4KCtx* p, int32_t rows_per_warp) {
    cudaError_t err = cudaMemsetAsync(p->y, 0, (size_t)p->m * sizeof(float), 0);
    if (err != cudaSuccess) {
        return (int)err;
    }
    const int block_threads = 128;  // 4 warps
    const int warps = (p->m + rows_per_warp - 1) / rows_per_warp;
    const int blocks = (warps + 3) / 4;
    if (p->variant != 0) {
        switch (rows_per_warp) {
            case 2:
                q4k_matvec_dp4a_rows<2><<<blocks, block_threads>>>(
                    p->w, p->qxe, p->qxo, p->sx, p->sumq, p->y, nullptr,
                    p->m, p->blocks_per_row, 0
                );
                break;
            case 4:
                q4k_matvec_dp4a_rows<4><<<blocks, block_threads>>>(
                    p->w, p->qxe, p->qxo, p->sx, p->sumq, p->y, nullptr,
                    p->m, p->blocks_per_row, 0
                );
                break;
            case 8:
                q4k_matvec_dp4a_rows<8><<<blocks, block_threads>>>(
                    p->w, p->qxe, p->qxo, p->sx, p->sumq, p->y, nullptr,
                    p->m, p->blocks_per_row, 0
                );
                break;
            default:
                return (int)cudaErrorInvalidValue;
        }
        return (int)cudaGetLastError();
    }
    switch (rows_per_warp) {
        case 2:
            q4k_matvec_rows<2><<<blocks, block_threads>>>(
                p->w, p->x, p->y, nullptr, p->m, p->blocks_per_row, 0
            );
            break;
        case 4:
            q4k_matvec_rows<4><<<blocks, block_threads>>>(
                p->w, p->x, p->y, nullptr, p->m, p->blocks_per_row, 0
            );
            break;
        case 8:
            q4k_matvec_rows<8><<<blocks, block_threads>>>(
                p->w, p->x, p->y, nullptr, p->m, p->blocks_per_row, 0
            );
            break;
        default:
            return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

// Cycle 6: whole-model Q4_K_M binding launcher (fp32 activations). The decode
// graph calls this directly on the session stream (no memset, no sync).
// `bias` and `add_to_y` are optional; the op-level path above passes null/0,
// so the cycle-5 sealed kernel arithmetic and its R selection are unchanged.
int lev_launch_q4k_matvec(
    const void* w,
    const float* x,
    float* y,
    int32_t m,
    int32_t k,
    int32_t rows_per_warp,
    const float* bias,
    int32_t add_to_y,
    cudaStream_t stream
) {
    if (w == nullptr || x == nullptr || y == nullptr || m <= 0 || k <= 0 ||
        (k % LEV_Q4K_QK) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int blocks_per_row = k / LEV_Q4K_QK;
    const int block_threads = 128;  // 4 warps, same as the sealed op path
    const int warps = (m + rows_per_warp - 1) / rows_per_warp;
    const int blocks = (warps + 3) / 4;
    switch (rows_per_warp) {
        case 2:
            q4k_matvec_rows<2><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, x, y, bias, m, blocks_per_row, add_to_y
            );
            break;
        case 4:
            q4k_matvec_rows<4><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, x, y, bias, m, blocks_per_row, add_to_y
            );
            break;
        case 8:
            q4k_matvec_rows<8><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, x, y, bias, m, blocks_per_row, add_to_y
            );
            break;
        default:
            return (int)cudaErrorInvalidValue;
    }
    // Do not call cudaGetLastError() here: the decode session checks the
    // stream error once after enqueueing all of its launches, and clearing it
    // in this helper would mask a launch failure from that check.
    return 0;
}

// Cycle 7: whole-model launcher for the int8 activation variant. No memset,
// no sync; the caller has already produced qxe/qxo/sx/sumq for the activation
// buffer in the decode graph.
int lev_launch_q4k_matvec_dp4a(
    const void* w,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* y,
    int32_t m,
    int32_t k,
    int32_t rows_per_warp,
    const float* bias,
    int32_t add_to_y,
    cudaStream_t stream
) {
    if (w == nullptr || qxe == nullptr || qxo == nullptr || sx == nullptr ||
        sumq == nullptr || y == nullptr || m <= 0 || k <= 0 ||
        (k % LEV_Q4K_QK) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int blocks_per_row = k / LEV_Q4K_QK;
    const int block_threads = 128;  // 4 warps, same as the sealed op path
    const int warps = (m + rows_per_warp - 1) / rows_per_warp;
    const int blocks = (warps + 3) / 4;
    switch (rows_per_warp) {
        case 2:
            q4k_matvec_dp4a_rows<2><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, qxe, qxo, sx, sumq, y, bias, m,
                blocks_per_row, add_to_y
            );
            break;
        case 4:
            q4k_matvec_dp4a_rows<4><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, qxe, qxo, sx, sumq, y, bias, m,
                blocks_per_row, add_to_y
            );
            break;
        case 8:
            q4k_matvec_dp4a_rows<8><<<blocks, block_threads, 0, stream>>>(
                (const uint8_t*)w, qxe, qxo, sx, sumq, y, bias, m,
                blocks_per_row, add_to_y
            );
            break;
        default:
            return (int)cudaErrorInvalidValue;
    }
    // Do not call cudaGetLastError() here (same reason as the fp32 launcher).
    return 0;
}

extern "C" int lev_q4k_matvec_create(
    int32_t m,
    int32_t k,
    const void* w,
    const void* x,
    void* y,
    void** out_ctx
) {
    if (out_ctx == nullptr || w == nullptr || x == nullptr || y == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (m <= 0 || k <= 0 || (k % LEV_Q4K_QK) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    LevQ4KCtx* p = (LevQ4KCtx*)calloc(1, sizeof(LevQ4KCtx));
    if (p == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    p->m = m;
    p->k = k;
    p->blocks_per_row = k / LEV_Q4K_QK;
    p->w = (const uint8_t*)w;
    p->x = (const float*)x;
    p->y = (float*)y;
    p->variant = 0;
    *out_ctx = p;
    return 0;
}

extern "C" int lev_q4k_matvec_create_dp4a(
    int32_t m,
    int32_t k,
    const void* w,
    const void* qxe,
    const void* qxo,
    const void* sx,
    const void* sumq,
    void* y,
    void** out_ctx
) {
    if (out_ctx == nullptr || w == nullptr || qxe == nullptr ||
        qxo == nullptr || sx == nullptr || sumq == nullptr || y == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (m <= 0 || k <= 0 || (k % LEV_Q4K_QK) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    LevQ4KCtx* p = (LevQ4KCtx*)calloc(1, sizeof(LevQ4KCtx));
    if (p == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    p->m = m;
    p->k = k;
    p->blocks_per_row = k / LEV_Q4K_QK;
    p->w = (const uint8_t*)w;
    p->qxe = (const int32_t*)qxe;
    p->qxo = (const int32_t*)qxo;
    p->sx = (const float*)sx;
    p->sumq = (const int32_t*)sumq;
    p->y = (float*)y;
    p->variant = 1;
    *out_ctx = p;
    return 0;
}

extern "C" int lev_q4k_matvec_run(void* ctx, int32_t rows_per_warp) {
    LevQ4KCtx* p = (LevQ4KCtx*)ctx;
    if (p == nullptr || rows_per_warp < 1 || rows_per_warp > LEV_Q4K_MAX_R) {
        return (int)cudaErrorInvalidValue;
    }
    int rc = lev_q4k_launch(p, rows_per_warp);
    if (rc != 0) {
        return rc;
    }
    return (int)cudaStreamSynchronize(0);
}

// out_ms receives `reps` per-launch samples (each one event-timed around a
// single memset+kernel launch on the default stream). The host computes the
// median so the CUDA side stays a pure timer.
extern "C" int lev_q4k_matvec_bench(
    void* ctx, int32_t rows_per_warp, int32_t reps, float* out_ms
) {
    LevQ4KCtx* p = (LevQ4KCtx*)ctx;
    if (p == nullptr || out_ms == nullptr || reps <= 0 || reps > 64) {
        return (int)cudaErrorInvalidValue;
    }
    if (rows_per_warp < 1 || rows_per_warp > LEV_Q4K_MAX_R) {
        return (int)cudaErrorInvalidValue;
    }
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
    int rc = lev_q4k_matvec_run(ctx, rows_per_warp);  // warmup + sync
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    for (int32_t i = 0; i < reps; ++i) {
        out_ms[i] = 0.0f;
    }
    for (int32_t i = 0; i < reps; ++i) {
        err = cudaEventRecord(start, 0);
        if (err != cudaSuccess) {
            break;
        }
        rc = lev_q4k_launch(p, rows_per_warp);
        if (rc != 0) {
            err = (cudaError_t)rc;
            break;
        }
        err = cudaEventRecord(stop, 0);
        if (err != cudaSuccess) {
            break;
        }
        err = cudaEventSynchronize(stop);
        if (err != cudaSuccess) {
            break;
        }
        err = cudaEventElapsedTime(&out_ms[i], start, stop);
        if (err != cudaSuccess) {
            break;
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return (int)err;
}

extern "C" int lev_q4k_matvec_destroy(void* ctx) {
    free(ctx);
    return 0;
}
"""
