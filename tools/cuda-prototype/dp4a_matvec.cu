// Standalone CUDA source for Leviathan's first CUDA provider slice:
// group-32 Q4 matvec with int8 activation quantization and dp4a (R = 8 rows/warp).
//
// Derived from the M1 winning prototype (tools/cuda-prototype/m1_beat_llama.py,
// measured at 52.2 us / 200.8 GB/s effective on Colab T4 at 4096x4096 incl. quant).
//
// Weight layout (`cuda-q4-g32-u4off8-v1`):
//   - Signed 4-bit weights w_int in [-8, 7], shape [M, K], K % 32 == 0.
//   - Packed as uint8[M, K/2]: byte j holds even column 2*j in low nibble
//     (w_even + 8) and odd column 2*j + 1 in high nibble ((w_odd + 8) << 4).
//   - Viewed by dp4a_rows_r8 as uint4[M, K/32] (16 bytes per group of 32 cols;
//     requires 16-byte base alignment, guaranteed by cudaMalloc / cuMemAlloc).
//   - Per-group fp32 scales, shape [M, K/32], row-major.
//
// Activation quantization scratch (for K columns, num_groups = K / 32):
//   - qxe, qxo : int32[num_groups * 4] (packed even/odd int8x4 words)
//   - sx       : float[num_groups]     (per-group max(|x|) / 127, or 1 if zero)
//   - sumq     : int32[num_groups]     (per-group sum of quantized int8 values)
//
// Build PTX for rust/crates/lev-cuda (sm_75 = Turing/T4; forward-JITs on sm_80+):
//   nvcc -O3 -arch=sm_75 --ptx tools/cuda-prototype/dp4a_matvec.cu -o rust/crates/lev-cuda/src/dp4a_matvec.ptx
//
// Build optional shared library with extern "C" host launchers:
//   nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC tools/cuda-prototype/dp4a_matvec.cu -o dp4a_matvec.so

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#error "dp4a_matvec.cu requires compute capability sm_61 or newer (e.g. -arch=sm_75)"
#endif

static constexpr int LEV_Q4_GROUP_SIZE = 32;
static constexpr int LEV_DP4A_ROWS_PER_WARP = 8;
static constexpr int LEV_DP4A_WARPS_PER_BLOCK = 8;
static constexpr int LEV_DP4A_BLOCK_THREADS = 256;
static constexpr int LEV_QUANT_BLOCK_THREADS = 128;

__device__ __forceinline__ int32_t clamp_i8_sym(int32_t v) {
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

// Quantize fp32 activation vector x[0..num_groups*32] into per-group-32 symmetric
// int8 words split by even/odd column index to match packed Q4 nibble layout.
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

// Compute y[0..m] = W * x for R = 8 output rows per warp.
// Each warp's 32 lanes stride across groups g = lane, lane + 32, ..., loading
// 16 bytes (one group of 32 weights) per row via uint4 and accumulating signed
// int8x4 dot products via __dp4a with -8 * sumq[g] zero-point correction.
extern "C" __global__ void dp4a_rows_r8(
    const uint4* __restrict__ pw,
    const float* __restrict__ scales,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    float* __restrict__ y,
    int32_t m,
    int32_t num_groups
) {
    constexpr int R = LEV_DP4A_ROWS_PER_WARP;
    int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row0 = warp * R;
    if (row0 >= m) {
        return;
    }

    const size_t stride = (size_t)num_groups;
    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * stride;
    const float* __restrict__ sc_warp = scales + (size_t)row0 * stride;

    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (row0 + R <= m) {
        for (int g = lane; g < num_groups; g += 32) {
            int32_t qe[4];
            int32_t qo[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                qe[w] = qxe[(size_t)g * 4 + w];
                qo[w] = qxo[(size_t)g * 4 + w];
            }
            float s = sx[g];
            int32_t sq = sumq[g];

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                size_t idx = (size_t)r * stride + (size_t)g;
                uint4 v = pw_warp[idx];
                uint32_t words[4] = {v.x, v.y, v.z, v.w};
                int32_t sumi = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sumi = __dp4a((int)(words[w] & 0x0F0F0F0Fu), qe[w], sumi);
                    sumi = __dp4a((int)((words[w] >> 4) & 0x0F0F0F0Fu), qo[w], sumi);
                }
                sumi -= 8 * sq;
                acc[r] += (float)sumi * sc_warp[idx] * s;
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, o);
            }
            if (lane == 0) {
                y[row0 + r] = a;
            }
        }
    } else {
        int valid = m - row0;
        for (int g = lane; g < num_groups; g += 32) {
            int32_t qe[4];
            int32_t qo[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                qe[w] = qxe[(size_t)g * 4 + w];
                qo[w] = qxo[(size_t)g * 4 + w];
            }
            float s = sx[g];
            int32_t sq = sumq[g];

            for (int r = 0; r < valid; ++r) {
                size_t idx = (size_t)r * stride + (size_t)g;
                uint4 v = pw_warp[idx];
                uint32_t words[4] = {v.x, v.y, v.z, v.w};
                int32_t sumi = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    sumi = __dp4a((int)(words[w] & 0x0F0F0F0Fu), qe[w], sumi);
                    sumi = __dp4a((int)((words[w] >> 4) & 0x0F0F0F0Fu), qo[w], sumi);
                }
                sumi -= 8 * sq;
                acc[r] += (float)sumi * sc_warp[idx] * s;
            }
        }

        for (int r = 0; r < valid; ++r) {
            float a = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, o);
            }
            if (lane == 0) {
                y[row0 + r] = a;
            }
        }
    }
}

extern "C" int lev_launch_quant_x(
    const float* x,
    int32_t* qxe,
    int32_t* qxo,
    float* sx,
    int32_t* sumq,
    int32_t k,
    void* stream
) {
    if (k <= 0 || (k % LEV_Q4_GROUP_SIZE) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int32_t num_groups = k / LEV_Q4_GROUP_SIZE;
    int32_t blocks = (num_groups + LEV_QUANT_BLOCK_THREADS - 1) / LEV_QUANT_BLOCK_THREADS;
    quant_x<<<blocks, LEV_QUANT_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        x, qxe, qxo, sx, sumq, num_groups
    );
    return (int)cudaGetLastError();
}

extern "C" int lev_launch_dp4a_rows_r8(
    const void* pw,
    const float* scales,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* y,
    int32_t m,
    int32_t k,
    void* stream
) {
    if (m <= 0 || k <= 0 || (k % LEV_Q4_GROUP_SIZE) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int32_t num_groups = k / LEV_Q4_GROUP_SIZE;
    int32_t warps = (m + LEV_DP4A_ROWS_PER_WARP - 1) / LEV_DP4A_ROWS_PER_WARP;
    int32_t blocks = (warps + LEV_DP4A_WARPS_PER_BLOCK - 1) / LEV_DP4A_WARPS_PER_BLOCK;
    dp4a_rows_r8<<<blocks, LEV_DP4A_BLOCK_THREADS, 0, (cudaStream_t)stream>>>(
        (const uint4*)pw, scales, qxe, qxo, sx, sumq, y, m, num_groups
    );
    return (int)cudaGetLastError();
}

extern "C" int lev_launch_dp4a_matvec_r8(
    const void* pw,
    const float* scales,
    const float* x,
    float* y,
    int32_t* qxe,
    int32_t* qxo,
    float* sx,
    int32_t* sumq,
    int32_t m,
    int32_t k,
    int32_t quant,
    void* stream
) {
    if (m <= 0 || k <= 0 || (k % LEV_Q4_GROUP_SIZE) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (quant != 0) {
        int err = lev_launch_quant_x(x, qxe, qxo, sx, sumq, k, stream);
        if (err != (int)cudaSuccess) {
            return err;
        }
    }
    return lev_launch_dp4a_rows_r8(pw, scales, qxe, qxo, sx, sumq, y, m, k, stream);
}
