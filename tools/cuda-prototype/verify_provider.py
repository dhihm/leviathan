#!/usr/bin/env python3
"""Verification harness for Leviathan's CUDA dp4a Q4 matvec provider slice.

Verifies the full CUDA provider stack:
  1. Compiles `tools/cuda-prototype/dp4a_matvec.cu` to PTX via `nvcc` (or loads
     a pre-compiled PTX via `--ptx`).
  2. Loads the PTX via the CUDA Driver API (`libcuda.so.1`) using the exact
     `cuModuleLoadDataEx` / `cuModuleGetFunction` / `cuLaunchKernel` contract
     implemented in `rust/crates/lev-cuda`.
  3. Checks correctness across standard, non-multiple-of-8 tail-row, multi-block,
     and zero-activation shapes against both an exact float64 reference and an
     int8-quantized dp4a CPU oracle.
  4. Benchmarks `4096x4096` (`+quant` and `noquant`) via CUDA events.
  5. When `cargo` is present (unless `--skip-rust`), runs `lev-cuda` unit tests
     and executes `cargo run --release -p lev-cuda --example matvec_q4` on GPU
     fixtures to verify end-to-end Rust FFI parity.

Offline mode (no NVIDIA GPU / CUDA SDK required):
  python3 tools/cuda-prototype/verify_provider.py --selftest

Colab / GPU host verification:
  python3 tools/cuda-prototype/verify_provider.py
  python3 tools/cuda-prototype/verify_provider.py --emit-ptx rust/crates/lev-cuda/src/dp4a_matvec.ptx
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CU_PATH = Path(__file__).resolve().parent / "dp4a_matvec.cu"
RUST_MANIFEST = REPO_ROOT / "rust" / "Cargo.toml"

PROVIDER_NAME = "cuda"
PROVIDER_VERSION = "0.1.0"
WEIGHT_LAYOUT_ID = "cuda-q4-g32-u4off8-v1"
GATE_VERSION = "gate-cuda-dp4a-q4-1"

Q4_GROUP_SIZE = 32
DP4A_ROWS_PER_WARP = 8
DP4A_WARPS_PER_BLOCK = 8
DP4A_BLOCK_THREADS = 256
QUANT_BLOCK_THREADS = 128

# Reference M1 T4 measurement from tools/cuda-prototype/m1_beat_llama.py.
M1_T4_QUANT_US = 52.2
M1_T4_QUANT_GB_S = 200.8

# Two-tier correctness tolerances:
# 1) vs float64 dequantized reference (per-group symmetric int8 activation quant)
F64_REL_L2_TOL = 0.025
F64_REL_LINF_TOL = 0.045
# 2) vs CPU dp4a simulation oracle (exact same arithmetic; only fp32 rounding diffs)
SIM_MAX_ABS_TOL = 1e-4
SIM_REL_L2_TOL = 1e-5
# 3) Rust lev-cuda vs Python libcuda driver parity (same PTX on same GPU)
RUST_PARITY_MAX_ABS_TOL = 1e-6

# Shapes exercising single row, tail rows (M % 8 != 0), multi-warp, multi-block
# (>64 rows), multi-quant-block (>128 groups = >4096 cols), M1 canonical 4096^2,
# and non-power-of-two FFN dimensions.
GPU_CORRECTNESS_SHAPES: list[tuple[int, int, bool]] = [
    (1, 32, False),
    (7, 64, False),
    (8, 128, False),
    (9, 1024, False),
    (17, 1056, False),
    (65, 4128, False),
    (17, 128, True),  # zero activation vector guard
    (4096, 4096, False),
    (4096, 11008, False),
]

SELFTEST_SHAPES: list[tuple[int, int, bool]] = [
    (1, 32, False),
    (7, 64, False),
    (8, 128, False),
    (9, 1024, False),
    (17, 1056, False),
    (65, 4128, False),
    (17, 128, True),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def quant_x_grid(k: int) -> tuple[int, int]:
    if k <= 0 or k % Q4_GROUP_SIZE != 0:
        raise ValueError(f"k={k} must be a positive multiple of {Q4_GROUP_SIZE}")
    num_groups = k // Q4_GROUP_SIZE
    blocks = (num_groups + QUANT_BLOCK_THREADS - 1) // QUANT_BLOCK_THREADS
    return blocks, QUANT_BLOCK_THREADS


def dp4a_rows_r8_grid(m: int, k: int) -> tuple[int, int]:
    if m <= 0:
        raise ValueError(f"m={m} must be positive")
    if k <= 0 or k % Q4_GROUP_SIZE != 0:
        raise ValueError(f"k={k} must be a positive multiple of {Q4_GROUP_SIZE}")
    warps = (m + DP4A_ROWS_PER_WARP - 1) // DP4A_ROWS_PER_WARP
    blocks = (warps + DP4A_WARPS_PER_BLOCK - 1) // DP4A_WARPS_PER_BLOCK
    return blocks, DP4A_BLOCK_THREADS


def pack_q4_weights(w_int: np.ndarray) -> np.ndarray:
    if w_int.ndim != 2:
        raise ValueError(f"w_int must be 2D, got shape {w_int.shape}")
    m, k = w_int.shape
    if m <= 0 or k <= 0 or k % Q4_GROUP_SIZE != 0:
        raise ValueError(f"invalid weight shape {w_int.shape}")
    if int(w_int.min()) < -8 or int(w_int.max()) > 7:
        raise ValueError("w_int values must be in [-8, 7]")
    even = (w_int[:, 0::2].astype(np.int16) + 8).astype(np.uint8)
    odd = (w_int[:, 1::2].astype(np.int16) + 8).astype(np.uint8)
    return np.ascontiguousarray(even | (odd << np.uint8(4)), dtype=np.uint8)


def unpack_q4_weights(packed: np.ndarray, m: int, k: int) -> np.ndarray:
    if packed.shape != (m, k // 2) or packed.dtype != np.uint8:
        raise ValueError(f"packed must be uint8[{(m, k // 2)}], got {packed.dtype}{packed.shape}")
    out = np.empty((m, k), dtype=np.int8)
    out[:, 0::2] = (packed & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    out[:, 1::2] = ((packed >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
    return out


def make_fixture(
    m: int, k: int, seed: int, zero_x: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_int = rng.integers(-8, 8, size=(m, k), dtype=np.int8)
    packed = pack_q4_weights(w_int)
    scales = (rng.random((m, k // Q4_GROUP_SIZE), dtype=np.float32) * np.float32(0.02) + np.float32(0.005)).astype(
        np.float32
    )
    if zero_x:
        x = np.zeros((k,), dtype=np.float32)
    else:
        x = rng.standard_normal((k,)).astype(np.float32)
    return w_int, packed, np.ascontiguousarray(scales), np.ascontiguousarray(x)


def ref_matvec_f64(w_int: np.ndarray, scales: np.ndarray, x: np.ndarray) -> np.ndarray:
    m, k = w_int.shape
    num_groups = k // Q4_GROUP_SIZE
    x64 = x.astype(np.float64).reshape(num_groups, Q4_GROUP_SIZE)
    y = np.empty((m,), dtype=np.float32)
    chunk = 256
    for r0 in range(0, m, chunk):
        r1 = min(r0 + chunk, m)
        w_blk = w_int[r0:r1].astype(np.float64).reshape(r1 - r0, num_groups, Q4_GROUP_SIZE)
        s_blk = scales[r0:r1].astype(np.float64)[:, :, None]
        y[r0:r1] = np.sum(w_blk * s_blk * x64[None, :, :], axis=(1, 2)).astype(np.float32)
    return y


def ref_matvec_dp4a_sim(packed: np.ndarray, scales: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact CPU simulation of `quant_x` + `dp4a_rows_r8`."""
    m, half_k = packed.shape
    k = half_k * 2
    num_groups = k // Q4_GROUP_SIZE
    xg = x.astype(np.float32).reshape(num_groups, Q4_GROUP_SIZE)
    mx = np.max(np.abs(xg), axis=1).astype(np.float32)
    sx = (mx / np.float32(127.0)).astype(np.float32)
    sx = np.where(sx == np.float32(0.0), np.float32(1.0), sx)

    q = np.clip(np.rint(xg / sx[:, None]), -127.0, 127.0).astype(np.int32)
    sumq = np.sum(q, axis=1, dtype=np.int32)
    qe = q[:, 0::2]  # [num_groups, 16]
    qo = q[:, 1::2]  # [num_groups, 16]

    y = np.empty((m,), dtype=np.float32)
    chunk = 256
    for r0 in range(0, m, chunk):
        r1 = min(r0 + chunk, m)
        p_blk = packed[r0:r1].reshape(r1 - r0, num_groups, 16)
        ue = (p_blk & np.uint8(0x0F)).astype(np.int32)
        uo = ((p_blk >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32)
        sumi = np.sum(ue * qe[None, :, :] + uo * qo[None, :, :], axis=2, dtype=np.int32)
        sumi -= 8 * sumq[None, :]
        term = (sumi.astype(np.float32) * scales[r0:r1] * sx[None, :]).astype(np.float32)

        # Match lane striding (g = lane, lane+32, ...) + warp shuffle-down tree.
        lane_acc = np.zeros((r1 - r0, 32), dtype=np.float32)
        for lane in range(32):
            g = lane
            acc = np.zeros((r1 - r0,), dtype=np.float32)
            while g < num_groups:
                acc = (acc + term[:, g]).astype(np.float32)
                g += 32
            lane_acc[:, lane] = acc
        for offset in (16, 8, 4, 2, 1):
            lane_acc[:, :offset] = (lane_acc[:, :offset] + lane_acc[:, offset : 2 * offset]).astype(
                np.float32
            )
        y[r0:r1] = lane_acc[:, 0]
    return y


def error_metrics(actual: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    if not np.all(np.isfinite(actual)):
        return {"finite": 0.0, "max_abs": float("inf"), "rel_l2": float("inf"), "rel_linf": float("inf")}
    diff = actual.astype(np.float64) - ref.astype(np.float64)
    ref64 = ref.astype(np.float64)
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    l2_diff = float(np.linalg.norm(diff))
    l2_ref = float(np.linalg.norm(ref64))
    max_ref = float(np.max(np.abs(ref64))) if ref64.size else 0.0
    rel_l2 = l2_diff / (l2_ref + 1e-12) if l2_ref > 0.0 else (0.0 if l2_diff == 0.0 else float("inf"))
    rel_linf = max_abs / max(max_ref, 1.0)
    return {"finite": 1.0, "max_abs": max_abs, "rel_l2": rel_l2, "rel_linf": rel_linf}


def check_gate(
    actual: np.ndarray,
    ref_f64: np.ndarray,
    ref_sim: np.ndarray,
    zero_x: bool,
) -> tuple[bool, list[str], dict[str, Any]]:
    m_f64 = error_metrics(actual, ref_f64)
    m_sim = error_metrics(actual, ref_sim)
    reasons: list[str] = []
    if m_f64["finite"] == 0.0:
        reasons.append("output contains NaN or Inf")
    if zero_x:
        if m_f64["max_abs"] != 0.0:
            reasons.append(f"zero-x expected exact 0.0, got max_abs={m_f64['max_abs']:.3e}")
    else:
        if m_f64["rel_l2"] > F64_REL_L2_TOL:
            reasons.append(f"f64 rel_l2={m_f64['rel_l2']:.4e} > {F64_REL_L2_TOL}")
        if m_f64["rel_linf"] > F64_REL_LINF_TOL:
            reasons.append(f"f64 rel_linf={m_f64['rel_linf']:.4e} > {F64_REL_LINF_TOL}")
    if m_sim["max_abs"] > SIM_MAX_ABS_TOL:
        reasons.append(f"dp4a-sim max_abs={m_sim['max_abs']:.4e} > {SIM_MAX_ABS_TOL}")
    if m_sim["rel_l2"] > SIM_REL_L2_TOL:
        reasons.append(f"dp4a-sim rel_l2={m_sim['rel_l2']:.4e} > {SIM_REL_L2_TOL}")
    return len(reasons) == 0, reasons, {"vs_f64": m_f64, "vs_dp4a_sim": m_sim}


# --- Minimal libcuda Driver API wrapper (mirrors rust/crates/lev-cuda) ---

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_JIT_INFO_LOG_BUFFER = 3
CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6


class CudaDriverError(RuntimeError):
    pass


class CudaDriver:
    def __init__(self, device_index: int = 0) -> None:
        candidates: list[str] = []
        env_lib = os.environ.get("LEV_CUDA_LIB")
        if env_lib:
            candidates.append(env_lib)
        sys_name = platform.system()
        if sys_name == "Windows":
            candidates.append("nvcuda.dll")
        elif sys_name == "Darwin":
            candidates.extend(["libcuda.dylib", "/usr/local/cuda/lib/libcuda.dylib"])
        else:
            candidates.extend(["libcuda.so.1", "libcuda.so"])

        lib = None
        errors = []
        for cand in candidates:
            try:
                lib = ctypes.CDLL(cand)
                self.library_name = cand
                break
            except OSError as exc:
                errors.append(f"{cand}: {exc}")
        if lib is None:
            raise CudaDriverError(f"failed to load libcuda ({'; '.join(errors)})")
        self.lib = lib
        self._bind()

        self._check("cuInit", self.lib.cuInit(0))
        drv = ctypes.c_int(0)
        self._check("cuDriverGetVersion", self.lib.cuDriverGetVersion(ctypes.byref(drv)))
        self.driver_version = drv.value

        cnt = ctypes.c_int(0)
        self._check("cuDeviceGetCount", self.lib.cuDeviceGetCount(ctypes.byref(cnt)))
        if device_index < 0 or device_index >= cnt.value:
            raise CudaDriverError(f"device index {device_index} out of range (found {cnt.value})")

        self.device = ctypes.c_int(0)
        self._check("cuDeviceGet", self.lib.cuDeviceGet(ctypes.byref(self.device), device_index))

        name_buf = ctypes.create_string_buffer(256)
        self._check("cuDeviceGetName", self.lib.cuDeviceGetName(name_buf, 256, self.device))
        self.device_name = name_buf.value.decode("utf-8", errors="replace")
        self.major = self._attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        self.minor = self._attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        self.sm_count = self._attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        self.sm = self.major * 10 + self.minor

        self.ctx = ctypes.c_void_p(0)
        self._check(
            "cuDevicePrimaryCtxRetain",
            self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.device),
        )
        self._check("cuCtxSetCurrent", self.lib.cuCtxSetCurrent(self.ctx))

    def _sym(self, primary: str, fallback: str | None = None):
        try:
            return getattr(self.lib, primary)
        except AttributeError:
            if fallback is not None:
                return getattr(self.lib, fallback)
            raise

    def _bind(self) -> None:
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_size_t = ctypes.c_size_t
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_float = ctypes.c_float

        self.lib.cuInit.argtypes = [c_uint]
        self.lib.cuInit.restype = c_int
        self.lib.cuDriverGetVersion.argtypes = [ctypes.POINTER(c_int)]
        self.lib.cuDriverGetVersion.restype = c_int
        self.lib.cuGetErrorName.argtypes = [c_int, ctypes.POINTER(c_char_p)]
        self.lib.cuGetErrorName.restype = c_int
        self.lib.cuGetErrorString.argtypes = [c_int, ctypes.POINTER(c_char_p)]
        self.lib.cuGetErrorString.restype = c_int
        self.lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(c_int)]
        self.lib.cuDeviceGetCount.restype = c_int
        self.lib.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
        self.lib.cuDeviceGet.restype = c_int
        self.lib.cuDeviceGetName.argtypes = [c_char_p, c_int, c_int]
        self.lib.cuDeviceGetName.restype = c_int
        self.lib.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
        self.lib.cuDeviceGetAttribute.restype = c_int
        self.lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(c_void_p), c_int]
        self.lib.cuDevicePrimaryCtxRetain.restype = c_int
        self.fn_primary_ctx_release = self._sym(
            "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"
        )
        self.fn_primary_ctx_release.argtypes = [c_int]
        self.fn_primary_ctx_release.restype = c_int
        self.lib.cuCtxSetCurrent.argtypes = [c_void_p]
        self.lib.cuCtxSetCurrent.restype = c_int
        self.lib.cuCtxSynchronize.argtypes = []
        self.lib.cuCtxSynchronize.restype = c_int
        self.lib.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(c_void_p),
            c_void_p,
            c_uint,
            ctypes.POINTER(c_int),
            ctypes.POINTER(c_void_p),
        ]
        self.lib.cuModuleLoadDataEx.restype = c_int
        self.lib.cuModuleUnload.argtypes = [c_void_p]
        self.lib.cuModuleUnload.restype = c_int
        self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, c_char_p]
        self.lib.cuModuleGetFunction.restype = c_int
        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_size_t), c_size_t]
        self.lib.cuMemAlloc_v2.restype = c_int
        self.lib.cuMemFree_v2.argtypes = [c_size_t]
        self.lib.cuMemFree_v2.restype = c_int
        self.lib.cuMemcpyHtoD_v2.argtypes = [c_size_t, c_void_p, c_size_t]
        self.lib.cuMemcpyHtoD_v2.restype = c_int
        self.lib.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_size_t, c_size_t]
        self.lib.cuMemcpyDtoH_v2.restype = c_int
        self.lib.cuLaunchKernel.argtypes = [
            c_void_p,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_void_p,
            ctypes.POINTER(c_void_p),
            ctypes.POINTER(c_void_p),
        ]
        self.lib.cuLaunchKernel.restype = c_int
        self.lib.cuEventCreate.argtypes = [ctypes.POINTER(c_void_p), c_uint]
        self.lib.cuEventCreate.restype = c_int
        self.fn_event_destroy = self._sym("cuEventDestroy_v2", "cuEventDestroy")
        self.fn_event_destroy.argtypes = [c_void_p]
        self.fn_event_destroy.restype = c_int
        self.lib.cuEventRecord.argtypes = [c_void_p, c_void_p]
        self.lib.cuEventRecord.restype = c_int
        self.lib.cuEventSynchronize.argtypes = [c_void_p]
        self.lib.cuEventSynchronize.restype = c_int
        self.lib.cuEventElapsedTime.argtypes = [ctypes.POINTER(c_float), c_void_p, c_void_p]
        self.lib.cuEventElapsedTime.restype = c_int

    def _check(self, op: str, rc: int) -> None:
        if rc == 0:
            return
        name = ctypes.c_char_p(None)
        desc = ctypes.c_char_p(None)
        self.lib.cuGetErrorName(rc, ctypes.byref(name))
        self.lib.cuGetErrorString(rc, ctypes.byref(desc))
        n = name.value.decode("utf-8", errors="replace") if name.value else "CUDA_ERROR_UNKNOWN"
        d = desc.value.decode("utf-8", errors="replace") if desc.value else "unknown error"
        raise CudaDriverError(f"{op} failed: {n} ({rc}): {d}")

    def _attr(self, attr: int) -> int:
        val = ctypes.c_int(0)
        self._check("cuDeviceGetAttribute", self.lib.cuDeviceGetAttribute(ctypes.byref(val), attr, self.device))
        return val.value

    def load_ptx(self, ptx_bytes: bytes) -> ctypes.c_void_p:
        trimmed = ptx_bytes[:-1] if ptx_bytes.endswith(b"\x00") else ptx_bytes
        c_ptx = ctypes.create_string_buffer(trimmed)
        info_buf = ctypes.create_string_buffer(65536)
        err_buf = ctypes.create_string_buffer(65536)
        opts = (ctypes.c_int * 4)(
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        )
        vals = (ctypes.c_void_p * 4)(
            ctypes.cast(info_buf, ctypes.c_void_p).value,
            len(info_buf),
            ctypes.cast(err_buf, ctypes.c_void_p).value,
            len(err_buf),
        )
        mod = ctypes.c_void_p(0)
        rc = self.lib.cuModuleLoadDataEx(
            ctypes.byref(mod), ctypes.cast(c_ptx, ctypes.c_void_p), 4, opts, vals
        )
        if rc != 0:
            log = err_buf.value.decode("utf-8", errors="replace").strip()
            try:
                self._check("cuModuleLoadDataEx", rc)
            except CudaDriverError as exc:
                raise CudaDriverError(f"{exc}\nJIT error log:\n{log}" if log else str(exc)) from None
        return mod

    def get_function(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p(0)
        self._check("cuModuleGetFunction", self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()))
        return fn

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_size_t(0)
        self._check("cuMemAlloc_v2", self.lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes))
        return ptr.value

    def free(self, ptr: int) -> None:
        if ptr:
            self.lib.cuMemFree_v2(ctypes.c_size_t(ptr))

    def htod(self, dst: int, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        self._check("cuMemcpyHtoD_v2", self.lib.cuMemcpyHtoD_v2(dst, arr.ctypes.data, arr.nbytes))

    def dtoh(self, dst: np.ndarray, src: int) -> None:
        assert dst.flags["C_CONTIGUOUS"]
        self._check("cuMemcpyDtoH_v2", self.lib.cuMemcpyDtoH_v2(dst.ctypes.data, src, dst.nbytes))

    def sync(self) -> None:
        self._check("cuCtxSynchronize", self.lib.cuCtxSynchronize())

    def launch(self, fn: ctypes.c_void_p, grid_x: int, block_x: int, args: list[Any]) -> None:
        ptrs = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        self._check(
            "cuLaunchKernel",
            self.lib.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, None, ptrs, None),
        )

    def run_matvec(
        self,
        fn_quant: ctypes.c_void_p,
        fn_dp4a: ctypes.c_void_p,
        packed: np.ndarray,
        scales: np.ndarray,
        x: np.ndarray,
        bench: bool = False,
        warmups: int = 20,
        iters: int = 200,
        repeats: int = 5,
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        m, half_k = packed.shape
        k = half_k * 2
        num_groups = k // Q4_GROUP_SIZE
        q_grid, q_blk = quant_x_grid(k)
        d_grid, d_blk = dp4a_rows_r8_grid(m, k)

        allocs: list[int] = []
        ev_start = ctypes.c_void_p(0)
        ev_end = ctypes.c_void_p(0)
        try:
            d_pw = self.alloc(packed.nbytes); allocs.append(d_pw)
            d_sc = self.alloc(scales.nbytes); allocs.append(d_sc)
            d_x = self.alloc(x.nbytes); allocs.append(d_x)
            d_y = self.alloc(m * 4); allocs.append(d_y)
            d_qxe = self.alloc(num_groups * 16); allocs.append(d_qxe)
            d_qxo = self.alloc(num_groups * 16); allocs.append(d_qxo)
            d_sx = self.alloc(num_groups * 4); allocs.append(d_sx)
            d_sumq = self.alloc(num_groups * 4); allocs.append(d_sumq)

            if d_pw % 16 != 0:
                raise CudaDriverError(f"d_pw=0x{d_pw:x} is not 16-byte aligned")
            self.htod(d_pw, packed)
            self.htod(d_sc, scales)
            self.htod(d_x, x)

            a_pw = ctypes.c_size_t(d_pw)
            a_sc = ctypes.c_size_t(d_sc)
            a_x = ctypes.c_size_t(d_x)
            a_y = ctypes.c_size_t(d_y)
            a_qxe = ctypes.c_size_t(d_qxe)
            a_qxo = ctypes.c_size_t(d_qxo)
            a_sx = ctypes.c_size_t(d_sx)
            a_sumq = ctypes.c_size_t(d_sumq)
            a_m = ctypes.c_int32(m)
            a_ng = ctypes.c_int32(num_groups)

            q_args = [a_x, a_qxe, a_qxo, a_sx, a_sumq, a_ng]
            d_args = [a_pw, a_sc, a_qxe, a_qxo, a_sx, a_sumq, a_y, a_m, a_ng]

            self.launch(fn_quant, q_grid, q_blk, q_args)
            self.launch(fn_dp4a, d_grid, d_blk, d_args)
            self.sync()

            y = np.empty((m,), dtype=np.float32)
            self.dtoh(y, d_y)

            timing = None
            if bench:
                self._check("cuEventCreate", self.lib.cuEventCreate(ctypes.byref(ev_start), 0))
                self._check("cuEventCreate", self.lib.cuEventCreate(ctypes.byref(ev_end), 0))
                wb = packed.nbytes + scales.nbytes

                def measure(with_quant: bool) -> dict[str, Any]:
                    for _ in range(warmups):
                        if with_quant:
                            self.launch(fn_quant, q_grid, q_blk, q_args)
                        self.launch(fn_dp4a, d_grid, d_blk, d_args)
                    self.sync()
                    samples: list[float] = []
                    for _ in range(repeats):
                        self._check("cuEventRecord", self.lib.cuEventRecord(ev_start, None))
                        for _ in range(iters):
                            if with_quant:
                                self.launch(fn_quant, q_grid, q_blk, q_args)
                            self.launch(fn_dp4a, d_grid, d_blk, d_args)
                        self._check("cuEventRecord", self.lib.cuEventRecord(ev_end, None))
                        self._check("cuEventSynchronize", self.lib.cuEventSynchronize(ev_end))
                        ms = ctypes.c_float(0.0)
                        self._check(
                            "cuEventElapsedTime",
                            self.lib.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end),
                        )
                        samples.append(float(ms.value) * 1000.0 / iters)
                    med = statistics.median(samples)
                    return {
                        "median_us": round(med, 3),
                        "samples_us": [round(s, 3) for s in samples],
                        "effective_gb_s": round(wb / med / 1e3, 2) if med > 0 else 0.0,
                    }

                timing = {
                    "weight_bytes": wb,
                    "warmups": warmups,
                    "iters": iters,
                    "repeats": repeats,
                    "with_quant": measure(True),
                    "no_quant": measure(False),
                }
            return y, timing
        finally:
            if ev_start.value:
                self.fn_event_destroy(ev_start)
            if ev_end.value:
                self.fn_event_destroy(ev_end)
            for p in reversed(allocs):
                self.free(p)

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        if mod.value:
            self.lib.cuModuleUnload(mod)

    def close(self) -> None:
        if self.ctx.value:
            self.fn_primary_ctx_release(self.device)
            self.ctx = ctypes.c_void_p(0)


def compile_cu_to_ptx(cu_path: Path, arch: str, out_path: Path) -> bytes:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found on PATH; pass --ptx <file> or run --selftest")
    cmd = [nvcc, "-O3", f"-arch={arch}", "--ptx", str(cu_path), "-o", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc failed ({proc.returncode}):\n{proc.stdout}{proc.stderr}")
    return out_path.read_bytes()


def cargo_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(Path(tempfile.gettempdir()) / "lev-cuda-target"))
    return env


def run_rust_unit_tests() -> dict[str, Any]:
    cmd = ["cargo", "test", "--manifest-path", str(RUST_MANIFEST), "-p", "lev-cuda"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=cargo_env())
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def run_rust_gpu_case(
    ptx_path: Path,
    packed: np.ndarray,
    scales: np.ndarray,
    x: np.ndarray,
    device: int,
    bench: bool,
    warmups: int,
    iters: int,
    repeats: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    m, half_k = packed.shape
    k = half_k * 2
    with tempfile.TemporaryDirectory(prefix="lev_cuda_fixture_") as tmp:
        tmp_dir = Path(tmp)
        w_file = tmp_dir / "weights.u8"
        s_file = tmp_dir / "scales.f32"
        x_file = tmp_dir / "x.f32"
        y_file = tmp_dir / "y.f32"
        packed.tofile(w_file)
        scales.astype("<f4", copy=False).tofile(s_file)
        x.astype("<f4", copy=False).tofile(x_file)

        cmd = [
            "cargo",
            "run",
            "--release",
            "--manifest-path",
            str(RUST_MANIFEST),
            "-p",
            "lev-cuda",
            "--example",
            "matvec_q4",
            "--",
            "--ptx",
            str(ptx_path),
            "--m",
            str(m),
            "--k",
            str(k),
            "--weights-u8",
            str(w_file),
            "--scales-f32",
            str(s_file),
            "--x-f32",
            str(x_file),
            "--out-f32",
            str(y_file),
            "--device",
            str(device),
            "--warmups",
            str(warmups),
            "--iters",
            str(iters),
            "--repeats",
            str(repeats),
        ]
        if bench:
            cmd.append("--bench")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=cargo_env())
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rust lev-cuda example failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        json_line = proc.stdout.strip().splitlines()[-1]
        meta = json.loads(json_line)
        y = np.fromfile(y_file, dtype="<f4").astype(np.float32, copy=False)
        if y.shape != (m,):
            raise RuntimeError(f"Rust output shape {y.shape} != expected {(m,)}")
        return y, meta


def run_selftest(run_rust: bool) -> dict[str, Any]:
    all_ok = True
    cases: list[dict[str, Any]] = []

    # 1) Launch grid checks matching dp4a_matvec.cu
    assert quant_x_grid(32) == (1, 128)
    assert quant_x_grid(4096) == (1, 128)
    assert quant_x_grid(4128) == (2, 128)
    assert dp4a_rows_r8_grid(1, 32) == (1, 256)
    assert dp4a_rows_r8_grid(64, 32) == (1, 256)
    assert dp4a_rows_r8_grid(65, 32) == (2, 256)
    assert dp4a_rows_r8_grid(4096, 4096) == (64, 256)

    # 2) Pack/unpack roundtrip and simulation vs float64 oracle
    for idx, (m, k, zero_x) in enumerate(SELFTEST_SHAPES):
        w_int, packed, scales, x = make_fixture(m, k, seed=100 + idx, zero_x=zero_x)
        unpacked = unpack_q4_weights(packed, m, k)
        if not np.array_equal(unpacked, w_int):
            raise AssertionError(f"pack/unpack mismatch for {m}x{k}")
        y_f64 = ref_matvec_f64(w_int, scales, x)
        y_sim = ref_matvec_dp4a_sim(packed, scales, x)
        ok, reasons, metrics = check_gate(y_sim, y_f64, y_sim, zero_x=zero_x)
        all_ok &= ok
        cases.append(
            {
                "shape": [m, k],
                "zero_x": zero_x,
                "ok": ok,
                "reasons": reasons,
                "vs_f64": metrics["vs_f64"],
            }
        )

    # 3) Negative gate check: tampered output must be rejected
    w_int, packed, scales, x = make_fixture(16, 128, seed=999)
    y_f64 = ref_matvec_f64(w_int, scales, x)
    y_sim = ref_matvec_dp4a_sim(packed, scales, x)
    tampered = y_sim.copy()
    tampered[0] += np.float32(5.0)
    tampered_ok, tampered_reasons, _ = check_gate(tampered, y_f64, y_sim, zero_x=False)
    if tampered_ok:
        all_ok = False
        raise AssertionError("negative check failed: tampered vector unexpectedly passed gate")

    nan_vec = y_sim.copy()
    nan_vec[0] = np.float32("nan")
    nan_ok, nan_reasons, _ = check_gate(nan_vec, y_f64, y_sim, zero_x=False)
    if nan_ok:
        all_ok = False
        raise AssertionError("negative check failed: NaN vector unexpectedly passed gate")

    rust_test = None
    if run_rust:
        if shutil.which("cargo") is not None and RUST_MANIFEST.exists():
            rust_test = run_rust_unit_tests()
            all_ok &= rust_test["ok"]
        else:
            rust_test = {"skipped": True, "reason": "cargo not found on PATH"}

    cu_sha = sha256_bytes(DEFAULT_CU_PATH.read_bytes()) if DEFAULT_CU_PATH.exists() else None
    return {
        "mode": "selftest",
        "provider": PROVIDER_NAME,
        "provider_version": PROVIDER_VERSION,
        "weight_layout": WEIGHT_LAYOUT_ID,
        "gate_version": GATE_VERSION,
        "cu_sha256": cu_sha,
        "ok": all_ok,
        "cases": cases,
        "negative_checks": {
            "tampered_rejected": not tampered_ok,
            "tampered_reasons": tampered_reasons,
            "nan_rejected": not nan_ok,
            "nan_reasons": nan_reasons,
        },
        "rust_unit_tests": rust_test,
    }


def run_gpu_verification(args: argparse.Namespace) -> dict[str, Any]:
    cu_path = Path(args.cu).resolve()
    cu_sha = sha256_bytes(cu_path.read_bytes()) if cu_path.exists() else None

    drv = CudaDriver(device_index=args.device)
    mod = ctypes.c_void_p(0)
    tmp_ptx_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if drv.sm < 61:
            raise CudaDriverError(
                f"device `{drv.device_name}` (sm_{drv.sm}) does not support __dp4a (need sm_61+)"
            )

        arch = args.arch or f"sm_{drv.sm}"
        if args.ptx:
            ptx_path = Path(args.ptx).resolve()
            ptx_bytes = ptx_path.read_bytes()
        else:
            if args.emit_ptx:
                ptx_path = Path(args.emit_ptx).resolve()
                ptx_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                tmp_ptx_dir = tempfile.TemporaryDirectory(prefix="lev_cuda_ptx_")
                ptx_path = Path(tmp_ptx_dir.name) / "dp4a_matvec.ptx"
            ptx_bytes = compile_cu_to_ptx(cu_path, arch, ptx_path)

        ptx_sha = sha256_bytes(ptx_bytes)
        mod = drv.load_ptx(ptx_bytes)
        fn_quant = drv.get_function(mod, "quant_x")
        fn_dp4a = drv.get_function(mod, "dp4a_rows_r8")

        all_ok = True
        cases: list[dict[str, Any]] = []
        bench_result: dict[str, Any] | None = None
        saved_for_rust: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        for idx, (m, k, zero_x) in enumerate(GPU_CORRECTNESS_SHAPES):
            w_int, packed, scales, x = make_fixture(m, k, seed=200 + idx, zero_x=zero_x)
            ref_f64 = ref_matvec_f64(w_int, scales, x)
            ref_sim = ref_matvec_dp4a_sim(packed, scales, x)
            do_bench = (m, k) == (4096, 4096) and not zero_x
            y_gpu, timing = drv.run_matvec(
                fn_quant,
                fn_dp4a,
                packed,
                scales,
                x,
                bench=do_bench,
                warmups=args.warmups,
                iters=args.iters,
                repeats=args.repeats,
            )
            ok, reasons, metrics = check_gate(y_gpu, ref_f64, ref_sim, zero_x=zero_x)
            all_ok &= ok
            entry: dict[str, Any] = {
                "shape": [m, k],
                "zero_x": zero_x,
                "ok": ok,
                "reasons": reasons,
                "vs_f64": metrics["vs_f64"],
                "vs_dp4a_sim": metrics["vs_dp4a_sim"],
            }
            if timing is not None:
                entry["timing"] = timing
                bench_result = timing
            cases.append(entry)

            if (m, k) in {(65, 4128), (4096, 4096)} and not zero_x:
                saved_for_rust[(m, k)] = (packed, scales, x, y_gpu, ref_f64, ref_sim)

        rust_report: dict[str, Any]
        want_rust = args.rust or (not args.skip_rust and shutil.which("cargo") is not None)
        if want_rust and RUST_MANIFEST.exists():
            unit = run_rust_unit_tests()
            all_ok &= unit["ok"]
            rust_cases: list[dict[str, Any]] = []
            for (m, k), (packed, scales, x, y_py, ref_f64, ref_sim) in saved_for_rust.items():
                y_rs, meta = run_rust_gpu_case(
                    ptx_path=ptx_path,
                    packed=packed,
                    scales=scales,
                    x=x,
                    device=args.device,
                    bench=(m, k) == (4096, 4096),
                    warmups=args.warmups,
                    iters=args.iters,
                    repeats=args.repeats,
                )
                ok_rs, reasons_rs, metrics_rs = check_gate(y_rs, ref_f64, ref_sim, zero_x=False)
                parity = error_metrics(y_rs, y_py)
                if parity["max_abs"] > RUST_PARITY_MAX_ABS_TOL:
                    ok_rs = False
                    reasons_rs.append(
                        f"rust vs python driver max_abs={parity['max_abs']:.3e} > {RUST_PARITY_MAX_ABS_TOL}"
                    )
                all_ok &= ok_rs
                rust_cases.append(
                    {
                        "shape": [m, k],
                        "ok": ok_rs,
                        "reasons": reasons_rs,
                        "vs_python_driver": parity,
                        "vs_f64": metrics_rs["vs_f64"],
                        "runner_meta": meta,
                    }
                )
            rust_report = {"ran": True, "unit_tests_ok": unit["ok"], "cases": rust_cases}
        else:
            rust_report = {
                "ran": False,
                "reason": "skipped via --skip-rust" if args.skip_rust else "cargo not found on PATH",
            }

        return {
            "mode": "gpu",
            "provider": PROVIDER_NAME,
            "provider_version": PROVIDER_VERSION,
            "weight_layout": WEIGHT_LAYOUT_ID,
            "gate_version": GATE_VERSION,
            "device": {
                "index": args.device,
                "name": drv.device_name,
                "sm": drv.sm,
                "sm_count": drv.sm_count,
                "driver_version": drv.driver_version,
                "library": drv.library_name,
            },
            "ptx": {
                "arch": arch,
                "cu_sha256": cu_sha,
                "ptx_sha256": ptx_sha,
                "ptx_bytes": len(ptx_bytes),
            },
            "ok": all_ok,
            "cases": cases,
            "benchmark_4096x4096": bench_result,
            "m1_t4_reference": {
                "quant_median_us": M1_T4_QUANT_US,
                "quant_effective_gb_s": M1_T4_QUANT_GB_S,
            },
            "rust_lev_cuda": rust_report,
        }
    finally:
        drv.unload_module(mod)
        drv.close()
        if tmp_ptx_dir is not None:
            tmp_ptx_dir.cleanup()


def print_summary(report: dict[str, Any]) -> None:
    mode = report["mode"]
    status = "PASS" if report["ok"] else "FAIL"
    print(
        f"=== lev-cuda provider verification ({mode}) [{status}] ===\n"
        f"provider={report['provider']} version={report['provider_version']} "
        f"layout={report['weight_layout']} gate={report['gate_version']}"
    )
    if mode == "gpu":
        dev = report["device"]
        print(
            f"device={dev['name']} sm_{dev['sm']} ({dev['sm_count']} SMs) "
            f"driver={dev['driver_version']} lib={dev['library']}"
        )
    for c in report["cases"]:
        m, k = c["shape"]
        tag = "zero_x" if c["zero_x"] else "std"
        f64 = c["vs_f64"]
        line = (
            f"  [{ 'OK' if c['ok'] else 'FAIL' }] {m:5d}x{k:<5d} ({tag:6s}) "
            f"vs_f64: max_abs={f64['max_abs']:.3e} rel_l2={f64['rel_l2']:.3e}"
        )
        if "vs_dp4a_sim" in c:
            sim = c["vs_dp4a_sim"]
            line += f" | vs_sim: max_abs={sim['max_abs']:.3e}"
        if c["reasons"]:
            line += f" | reasons={c['reasons']}"
        print(line)
    if report.get("benchmark_4096x4096"):
        b = report["benchmark_4096x4096"]
        wq = b["with_quant"]
        nq = b["no_quant"]
        print(
            f"  bench 4096x4096 ({b['weight_bytes']} B): "
            f"+quant {wq['median_us']:.1f} us ({wq['effective_gb_s']:.1f} GB/s), "
            f"noquant {nq['median_us']:.1f} us ({nq['effective_gb_s']:.1f} GB/s) "
            f"[M1 T4 ref: {M1_T4_QUANT_US} us / {M1_T4_QUANT_GB_S} GB/s]"
        )
    if mode == "gpu":
        rs = report["rust_lev_cuda"]
        if rs.get("ran"):
            print(f"  rust lev-cuda: unit_tests_ok={rs['unit_tests_ok']}")
            for rc in rs["cases"]:
                m, k = rc["shape"]
                p = rc["vs_python_driver"]
                meta = rc["runner_meta"]
                extra = ""
                if meta.get("quant_median_us") is not None:
                    extra = (
                        f" | +quant {meta['quant_median_us']:.1f} us ({meta['quant_gb_s']:.1f} GB/s)"
                        f" noquant {meta['noquant_median_us']:.1f} us ({meta['noquant_gb_s']:.1f} GB/s)"
                    )
                print(
                    f"    [{ 'OK' if rc['ok'] else 'FAIL' }] rust {m}x{k} "
                    f"vs_py_driver max_abs={p['max_abs']:.3e}{extra}"
                )
        else:
            print(f"  rust lev-cuda: skipped ({rs.get('reason')})")
    elif report.get("rust_unit_tests"):
        rt = report["rust_unit_tests"]
        if rt.get("skipped"):
            print(f"  rust unit tests: skipped ({rt['reason']})")
        else:
            print(f"  rust unit tests: {'PASS' if rt['ok'] else 'FAIL'}")

    print("VERIFY_JSON_BEGIN")
    print(json.dumps(report, indent=2, sort_keys=True))
    print("VERIFY_JSON_END")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Verify Leviathan CUDA dp4a Q4 matvec provider")
    ap.add_argument("--selftest", action="store_true", help="Run offline verification without GPU/nvcc")
    ap.add_argument("--cu", default=str(DEFAULT_CU_PATH), help="Path to dp4a_matvec.cu")
    ap.add_argument("--ptx", default=None, help="Use an existing PTX file instead of invoking nvcc")
    ap.add_argument("--emit-ptx", default=None, help="Write compiled PTX to this path")
    ap.add_argument("--arch", default=None, help="Override nvcc -arch (default: device sm_XY)")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    ap.add_argument("--warmups", type=int, default=20, help="Benchmark warmup iterations")
    ap.add_argument("--iters", type=int, default=200, help="Iterations per timed sample")
    ap.add_argument("--repeats", type=int, default=5, help="Timed sample groups (median taken)")
    ap.add_argument("--rust", action="store_true", help="Force running Rust lev-cuda verification")
    ap.add_argument("--skip-rust", action="store_true", help="Skip Rust cargo tests/example")
    ap.add_argument("--json-out", default=None, help="Write JSON report to this file")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        report = run_selftest(run_rust=not args.skip_rust)
    else:
        report = run_gpu_verification(args)
    print_summary(report)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
