#!/usr/bin/env python3
"""Host-side g++ syntax pass over the concatenated CUDA source.

The Colab run is the only place that can validate kernel launch syntax and
device semantics, but a g++ pass still catches declaration, type and scope
errors in the ~200 KB of CUDA source before a GPU session is spent. This
script writes minimal stub ``cuda_runtime.h`` / ``cuda_fp16.h`` headers to a
temporary directory, rewrites the ``<<<...>>>`` launch syntax to a plain call
(which is exactly what g++ cannot parse), and runs ``g++ -fsyntax-only``.

  python3 tools/cuda-prototype/host_syntax_check.py
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ("whole_model.cu", "whole_model2.cu", "whole_model3.cu", "whole_model4.cu")

CUDA_FP16_H = r"""
#ifndef LEV_STUB_CUDA_FP16_H
#define LEV_STUB_CUDA_FP16_H
#include <cstdint>
struct __half { unsigned short x; };
inline float __half2float(const __half& h) {
    unsigned int sign = (h.x >> 15) & 0x1u;
    unsigned int exp = (h.x >> 10) & 0x1fu;
    unsigned int man = h.x & 0x3ffu;
    unsigned int f;
    if (exp == 0) {
        if (man == 0) f = sign << 31;
        else { f = (man << 13); }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        f = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}
inline __half __float2half(float f) {
    unsigned int u;
    __builtin_memcpy(&u, &f, 4);
    unsigned int sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    unsigned int man = u & 0x7fffffu;
    unsigned short out;
    if (exp <= 0) out = (unsigned short)sign;
    else if (exp >= 31) out = (unsigned short)(sign | 0x7c00u);
    else out = (unsigned short)(sign | (exp << 10) | (man >> 13));
    __half h; h.x = out; return h;
}
#endif
"""

CUDA_RUNTIME_H = r"""
#ifndef LEV_STUB_CUDA_RUNTIME_H
#define LEV_STUB_CUDA_RUNTIME_H
#include <cstddef>
#include <cstdint>
#define CUDART_VERSION 12000
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
#define __restrict__
#define __launch_bounds__(...)
struct uint4 { unsigned int x, y, z, w; };
struct int4 { int x, y, z, w; };
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int xx = 1, unsigned int yy = 1, unsigned int zz = 1) : x(xx), y(yy), z(zz) {}
};
inline dim3 make_dim3(unsigned int x, unsigned int y, unsigned int z) { return dim3(x, y, z); }
inline int4 make_int4(int x, int y, int z, int w) { int4 v; v.x = x; v.y = y; v.z = z; v.w = w; return v; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 v; v.x = x; v.y = y; v.z = z; v.w = w; return v; }
inline float rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
__device__ inline int min(int a, int b) { return a < b ? a : b; }
__device__ inline int max(int a, int b) { return a > b ? a : b; }
__device__ inline float min(float a, float b) { return a < b ? a : b; }
__device__ inline float max(float a, float b) { return a > b ? a : b; }
enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotSupported = 801
};
typedef enum cudaError cudaError_t;
enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
struct cudaStream_t_;
typedef struct cudaStream_t_* cudaStream_t;
struct cudaEvent_t_;
typedef struct cudaEvent_t_* cudaEvent_t;
struct cudaGraph_t_;
typedef struct cudaGraph_t_* cudaGraph_t;
struct cudaGraphExec_t_;
typedef struct cudaGraphExec_t_* cudaGraphExec_t;
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int multiProcessorCount;
    int major;
    int minor;
    int maxThreadsPerBlock;
    int warpSize;
};
#define cudaHostAllocDefault 0x00u
#define cudaStreamNonBlocking 0x01u
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int ordinal);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaGetLastError(void);
cudaError_t cudaMalloc(void** ptr, size_t size);
cudaError_t cudaFree(void* ptr);
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags);
cudaError_t cudaMemset(void* ptr, int value, size_t count);
cudaError_t cudaMemsetAsync(void* ptr, int value, size_t count, cudaStream_t stream);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags);
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags);
cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t exec);
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop);
__device__ inline int __dp4a(int a, int b, int c) {
    int s = 0;
    for (int i = 0; i < 4; ++i) {
        int aa = (a >> (8 * i)) & 0xff;
        int bb = (b >> (8 * i)) & 0xff;
        if (aa & 0x80) aa -= 256;
        if (bb & 0x80) bb -= 256;
        s += aa * bb;
    }
    return s + c;
}
__device__ inline unsigned int __byte_perm(unsigned int a, unsigned int b, unsigned int s) {
    unsigned int r = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned int sel = (s >> (4 * i)) & 0x7u;
        unsigned int byte = (sel < 4) ? ((a >> (8 * sel)) & 0xffu)
                                      : ((b >> (8 * (sel - 4))) & 0xffu);
        r |= byte << (8 * i);
    }
    return r;
}
__device__ inline void __syncthreads(void) {}
__device__ inline void __syncwarp(unsigned int mask = 0xffffffffu) { (void)mask; }
template<typename T> __device__ inline T __shfl_down_sync(unsigned int mask, T var, int delta) { (void)mask; (void)delta; return var; }
template<typename T> __device__ inline T __shfl_xor_sync(unsigned int mask, T var, int laneMask) { (void)mask; (void)laneMask; return var; }
static dim3 blockIdx;
static dim3 blockDim;
static dim3 threadIdx;
static dim3 gridDim;
#endif
"""


def main() -> int:
    src = "".join((HERE / name).read_text(encoding="utf-8") for name in PARTS)
    n_launches = len(re.findall(r"<<<", src))
    # g++ cannot parse the CUDA launch syntax; rewrite it to a plain call.
    host_src = re.sub(r"<<<[^;]*?>>>\s*\(", "(", src, flags=re.S)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "cuda_fp16.h").write_text(CUDA_FP16_H, encoding="utf-8")
        (tmp_path / "cuda_runtime.h").write_text(CUDA_RUNTIME_H, encoding="utf-8")
        host_cu = tmp_path / "whole_model_host.cpp"
        host_cu.write_text(host_src, encoding="utf-8")
        cmd = [
            "g++", "-fsyntax-only", "-std=c++17",
            f"-I{tmp_path}", "-x", "c++", str(host_cu),
        ]
        print("[syntax] " + " ".join(cmd), flush=True)
        print(f"[syntax] {len(src)} bytes of CUDA source, {n_launches} launches rewritten", flush=True)
        rc = subprocess.call(cmd)
    if rc != 0:
        print("[syntax] FAIL", flush=True)
        return rc
    print("[syntax] PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
