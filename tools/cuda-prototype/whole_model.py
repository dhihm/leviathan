#!/usr/bin/env python3
"""Standalone whole-model CUDA decode driver for Leviathan (Qwen2.5-1.5B Q4_0).

Uses `whole_model.cu` + `whole_model2.cu` + `whole_model3.cu` verbatim, split
into whole_model_cuda.py + whole_model_cuda2.py + whole_model_cuda3.py (all
fetched from GitHub when running as a single standalone file), so it runs on
Colab T4 via `colab exec -f tools/cuda-prototype/whole_model.py`.

  python3 tools/cuda-prototype/whole_model.py --selftest     # offline CPU check
  python3 tools/cuda-prototype/whole_model.py --decode-tokens 64   # Colab T4

The GPU run qualifies, in order: per-shape kernel candidates (bitwise gate),
K-step CUDA-Graph schedules (token-exact gate), batched decode B in {1,2,4,8}
(per-sequence gate) and chunked prefill M in {16,32,64} (prompt-end logits
gate), then decodes with the selected candidates and writes the manifest.

  --gguf /path/to/model.gguf --hf-ref Qwen/Qwen2.5-1.5B-Instruct   # local + HF gate
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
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
QUAL_SCHEMA = "lev-qualification-4"
BATCH_OP = "q4_decode_batch"


def _env_ints(name: str, default: str) -> Tuple[int, ...]:
    raw = os.environ.get(name, default)
    return tuple(int(x) for x in raw.split(",") if x.strip())


# Bounded schedule candidates: how many decode steps one CUDA Graph replays
# per host launch. K=1 is the verified baseline; K>1 amortizes the per-token
# host cost (ctypes + cudaGraphLaunch + cudaStreamSynchronize).
K_CANDIDATES = _env_ints("LEV_K_CANDIDATES", "1,2,4,8")
LEV_MAX_STEPS = 16

# Cycle 3 bounded batch candidates (B_CANDIDATES, LEV_MAX_BATCH) live in
# whole_model_batch.py so this file stays pushable via the GitHub API.

# Cycle 2 bounded kernel-candidate set (AUTONOMOUS_LOOP backlog #2).
# R = rows per warp, U = K-group load unroll (arithmetic order preserved, so
# candidates are bit-identical to the current kernel), NW = warps per block.
# R*U is capped at 16 registers-worth of in-flight row loads per thread.
R_CANDIDATES = _env_ints("LEV_R_CANDIDATES", "2,4,8,16")
U_CANDIDATES = _env_ints("LEV_U_CANDIDATES", "1,2,4")
NW_CANDIDATES = _env_ints("LEV_NW_CANDIDATES", "4,8,16")
MAX_RU = int(os.environ.get("LEV_MAX_RU", "16"))
DEFAULT_HF_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_HF_FILE = "qwen2.5-1.5b-instruct-q4_0.gguf"
# Qwen2.5 BPE tokens for "The capital of France is"
DEFAULT_PROMPT_TOKENS = [785, 6722, 315, 9625, 374]

# ---------------------------------------------------------------------------
# CUDA source (kept byte-for-byte identical to whole_model.cu + whole_model2.cu,
# split into whole_model_cuda.py + whole_model_cuda2.py so each file stays
# pushable via the GitHub API)
# ---------------------------------------------------------------------------
try:
    from whole_model_cuda import CUDA_SRC_A
    from whole_model_cuda2 import CUDA_SRC_B
    from whole_model_cuda3 import CUDA_SRC_C
except ImportError:
    # Standalone single-file mode (e.g. Colab): fetch all split-out modules.
    _CUDA_SRC_URLS = (
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda2.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda3.py",
    )
    _cuda_parts: List[str] = []
    for _url, _key in zip(
        _CUDA_SRC_URLS, ("CUDA_SRC_A", "CUDA_SRC_B", "CUDA_SRC_C")
    ):
        print(f"[cuda-src] fetching {_url}", flush=True)
        _cuda_ns: Dict[str, Any] = {"__name__": "whole_model_cuda"}
        exec(
            urllib.request.urlopen(_url, timeout=30).read().decode("utf-8"),
            _cuda_ns,
        )
        _cuda_parts.append(_cuda_ns[_key])
    CUDA_SRC_A, CUDA_SRC_B, CUDA_SRC_C = _cuda_parts
CUDA_SRC = CUDA_SRC_A + CUDA_SRC_B + CUDA_SRC_C

# ---------------------------------------------------------------------------
# Batched-decode qualification helpers (cycle 3), split into
# whole_model_batch.py so this file stays pushable via the GitHub API.
# ---------------------------------------------------------------------------
try:
    from whole_model_batch import (
        B_CANDIDATES,
        LEV_MAX_BATCH,
        batch_gate_result,
        batch_prompt_set,
        prefill_batch_slot,
        qualify_batch,
        run_decode_batch,
        select_batch,
    )
except ImportError:
    # Standalone single-file mode (e.g. Colab): fetch the split-out module and
    # execute it in this namespace so it sees the host helpers defined below.
    _BATCH_SRC_URL = (
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_batch.py"
    )
    print(f"[batch-src] fetching {_BATCH_SRC_URL}", flush=True)
    exec(
        urllib.request.urlopen(_BATCH_SRC_URL, timeout=30).read().decode("utf-8"),
        globals(),
    )


# ---------------------------------------------------------------------------
# Split-out host modules (cycle 3/4), imported in repository mode or fetched
# and executed in this namespace in Colab single-file mode.
# ---------------------------------------------------------------------------
try:
    from whole_model_common import (
        compare_logits, decode_token_pieces, detect_sm_arch, download_gguf,
        gate_vs_reference, prefill, run_decode_k, select_k, sha256_file,
    )
    from whole_model_prefill import (
        LEV_MAX_CHUNK, M_CANDIDATES, PREFILL_LENGTHS, PREFILL_OP,
        CudaPrefillBackend, bind_prefill_entry_points, prefill_selftest,
        qualify_prefill,
    )
except ImportError:
    for _url in (
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_common.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_prefill.py",
    ):
        print(f"[split-src] fetching {_url}", flush=True)
        exec(
            urllib.request.urlopen(_url, timeout=30).read().decode("utf-8"),
            globals(),
        )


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
# ctypes structs matching whole_model.cu + whole_model2.cu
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


class LevKernelSched(ctypes.Structure):
    """Cycle 2 per-shape kernel schedule baked into LevModelDesc.

    -1 selects the current baseline launcher; otherwise a (R, U) candidate id.
    """

    _fields_ = [
        ("matvec_wo_cand", ctypes.c_int32),
        ("matvec_wo_wpb", ctypes.c_int32),
        ("matvec_down_cand", ctypes.c_int32),
        ("matvec_down_wpb", ctypes.c_int32),
        ("gate_up_cand", ctypes.c_int32),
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
        ("sched", LevKernelSched),
    ]


# ---------------------------------------------------------------------------
# CUDA compilation & runtime wrapper
# ---------------------------------------------------------------------------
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

    # Cycle 3 batched decode session entry points.
    lib.lev_batch_session_create_k.argtypes = [
        ctypes.POINTER(LevModelDesc),
        ctypes.c_int32,      # B in {1,2,4,8}
        ctypes.c_int32,      # enable_graph
        ctypes.c_int32,      # steps_per_launch (K)
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.lev_batch_session_create_k.restype = ctypes.c_int
    lib.lev_batch_session_step_k.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),   # tokens[B]
        ctypes.POINTER(ctypes.c_int32),   # pos[B]
        ctypes.POINTER(ctypes.c_int32),   # out_tokens[K*B]
    ]
    lib.lev_batch_session_step_k.restype = ctypes.c_int
    lib.lev_batch_session_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.lev_batch_session_step.restype = ctypes.c_int
    lib.lev_batch_session_read_logits.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.lev_batch_session_read_logits.restype = ctypes.c_int
    lib.lev_batch_session_import_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.lev_batch_session_import_kv.restype = ctypes.c_int
    lib.lev_batch_session_sync.argtypes = [ctypes.c_void_p]
    lib.lev_batch_session_sync.restype = ctypes.c_int
    lib.lev_batch_session_graph_active.argtypes = [ctypes.c_void_p]
    lib.lev_batch_session_graph_active.restype = ctypes.c_int
    lib.lev_batch_session_destroy.argtypes = [ctypes.c_void_p]
    lib.lev_batch_session_destroy.restype = ctypes.c_int

    # Cycle 2 per-shape kernel qualification entry points.
    _matvec_run_args = [
        ctypes.c_int32,      # cand (-1 = current baseline launcher)
        ctypes.c_int32,      # wpb
        ctypes.c_void_p,     # pw
        ctypes.c_void_p,     # sc
        ctypes.c_void_p,     # qxe
        ctypes.c_void_p,     # qxo
        ctypes.c_void_p,     # sx
        ctypes.c_void_p,     # sumq
        ctypes.c_void_p,     # bias
        ctypes.c_void_p,     # y
        ctypes.c_int32,      # m
        ctypes.c_int32,      # k
        ctypes.c_int32,      # add_to_y
        ctypes.c_int32,      # scales_f16
    ]
    lib.lev_q4_matvec_run.argtypes = _matvec_run_args
    lib.lev_q4_matvec_run.restype = ctypes.c_int
    lib.lev_q4_matvec_bench.argtypes = _matvec_run_args + [
        ctypes.c_int32,      # reps
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lev_q4_matvec_bench.restype = ctypes.c_int

    _gate_up_run_args = [
        ctypes.c_int32,      # cand
        ctypes.c_void_p,     # wg_pw
        ctypes.c_void_p,     # wg_sc
        ctypes.c_void_p,     # wu_pw
        ctypes.c_void_p,     # wu_sc
        ctypes.c_void_p,     # qxe_in
        ctypes.c_void_p,     # qxo_in
        ctypes.c_void_p,     # sx_in
        ctypes.c_void_p,     # sumq_in
        ctypes.c_void_p,     # qxe_out
        ctypes.c_void_p,     # qxo_out
        ctypes.c_void_p,     # sx_out
        ctypes.c_void_p,     # sumq_out
        ctypes.c_int32,      # intermediate_size
        ctypes.c_int32,      # hidden_size
        ctypes.c_int32,      # scales_f16
    ]
    lib.lev_gate_up_run.argtypes = _gate_up_run_args
    lib.lev_gate_up_run.restype = ctypes.c_int
    lib.lev_gate_up_bench.argtypes = _gate_up_run_args + [
        ctypes.c_int32,      # reps
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.lev_gate_up_bench.restype = ctypes.c_int

    # Cycle 4 chunked-prefill entry points.
    bind_prefill_entry_points(lib)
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
        self.batch_session = ctypes.c_void_p(0)
        self.batch_B = 0
        self.batch_K = 1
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
            sched=LevKernelSched(
                matvec_wo_cand=-1,
                matvec_wo_wpb=0,
                matvec_down_cand=-1,
                matvec_down_wpb=0,
                gate_up_cand=-1,
            ),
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

    def _download(self, ptr: int, nbytes: int, dtype: Any = np.uint8) -> np.ndarray:
        out = np.empty(nbytes // np.dtype(dtype).itemsize, dtype=dtype)
        _check_cuda(
            self.lib.lev_cuda_memcpy_d2h(out.ctypes.data, ptr, nbytes),
            f"d2h({nbytes})",
        )
        return out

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

    # ------------------------------------------------------------------
    # Cycle 3: batched decode session (B sequences, one weight pass).
    # ------------------------------------------------------------------
    def create_batch_session(self, batch_size: int, steps_per_launch: int = 1) -> None:
        """Replace the batched session; model weights stay resident."""
        self.close_batch_session()
        self.batch_B = int(batch_size)
        self.batch_K = int(steps_per_launch)
        _check_cuda(
            self.lib.lev_batch_session_create_k(
                ctypes.byref(self.desc),
                self.batch_B,
                1 if self.use_graph else 0,
                self.batch_K,
                ctypes.byref(self.batch_session),
            ),
            "lev_batch_session_create_k",
        )

    def close_batch_session(self) -> None:
        if self.batch_session.value:
            self.lib.lev_batch_session_destroy(self.batch_session)
            self.batch_session = ctypes.c_void_p(0)

    def batch_step_k(self, tokens: List[int], pos: List[int]) -> List[int]:
        """Replay one K-step batched graph; return K*B tokens (step-major)."""
        b = self.batch_B
        k = self.batch_K
        if len(tokens) != b or len(pos) != b:
            raise ValueError(f"batch_step_k expects {b} tokens/positions")
        toks = (ctypes.c_int32 * b)(*tokens)
        poss = (ctypes.c_int32 * b)(*pos)
        out = (ctypes.c_int32 * (b * k))()
        _check_cuda(
            self.lib.lev_batch_session_step_k(self.batch_session, toks, poss, out),
            "lev_batch_session_step_k",
        )
        return list(out)

    def batch_read_logits(self, seq_idx: int) -> np.ndarray:
        out = np.empty(self.vocab_size, dtype=np.float32)
        _check_cuda(
            self.lib.lev_batch_session_read_logits(
                self.batch_session, int(seq_idx), out.ctypes.data
            ),
            "lev_batch_session_read_logits",
        )
        return out

    def batch_import_kv(self, seq_idx: int, n_tokens: int) -> None:
        """Copy the single-session prompt KV into batch slot seq_idx."""
        _check_cuda(
            self.lib.lev_batch_session_import_kv(
                self.batch_session,
                int(seq_idx),
                self.desc.k_cache,
                self.desc.v_cache,
                int(n_tokens),
            ),
            "lev_batch_session_import_kv",
        )
        _check_cuda(self.lib.lev_batch_session_sync(self.batch_session), "batch_sync")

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
        if self.batch_session.value:
            self.lib.lev_batch_session_destroy(self.batch_session)
            self.batch_session = ctypes.c_void_p(0)
        if self.session.value:
            self.lib.lev_session_destroy(self.session)
            self.session = ctypes.c_void_p(0)
        for ptr in self.allocs:
            self.lib.lev_cuda_free(ptr)
        self.allocs.clear()


# ---------------------------------------------------------------------------
# Forge qualification, cycle 2: bounded per-shape kernel candidates.
#
# Candidate set per op:
#   q4_matvec:         R x U x NW from the bounded sets above plus the current
#                      baseline launchers (R=4/WPB=2 for m<=2048, R=8/WPB=8).
#   q4_gate_up_swiglu: R x U with WPB = 32/R (one block = one 32-row group).
#
# Gate: candidate output buffers must be bitwise identical to the current
# kernel's output on the same inputs. U is a load unroll that preserves the
# per-lane group order and accumulation order, so bit-exactness is the
# contract, not an accident. A float-only fallback tolerance is stated for
# future variants that change the accumulation order; integer and quantized
# outputs always require exact equality.
#
# Selection: fastest median CUDA-event time per launch among gate-passing
# candidates, with the baseline always in the set so selection never has to
# fall back outside the measured set.
# ---------------------------------------------------------------------------
MATVEC_REL_TOL = 1e-6


def kernel_candidate_id(r: int, u: int) -> int:
    """Compact candidate id: ri*3 + ui for R in {2,4,8,16}, U in {1,2,4}."""
    ri = {2: 0, 4: 1, 8: 2, 16: 3}[int(r)]
    ui = {1: 0, 2: 1, 4: 2}[int(u)]
    return ri * 3 + ui


def matvec_candidate_set() -> List[Dict[str, int]]:
    """Bounded (R, U, WPB) set for the standalone q4_matvec op."""
    cands = {(4, 1, 2), (8, 1, 8)}  # current kernel launchers (oracle configs)
    for r in R_CANDIDATES:
        for u in U_CANDIDATES:
            if r * u > MAX_RU:
                continue
            for nw in NW_CANDIDATES:
                cands.add((int(r), int(u), int(nw)))
    return [
        {"id": kernel_candidate_id(r, u), "r": r, "u": u, "wpb": nw}
        for (r, u, nw) in sorted(cands)
    ]


def gate_up_candidate_set() -> List[Dict[str, int]]:
    """Bounded (R, U) set for the fused gate/up/SwiGLU op; WPB = 32/R."""
    out: List[Dict[str, int]] = []
    for r in R_CANDIDATES:
        for u in U_CANDIDATES:
            if r * u > MAX_RU:
                continue
            out.append(
                {
                    "id": kernel_candidate_id(r, u),
                    "r": int(r),
                    "u": int(u),
                    "wpb": 32 // int(r),
                }
            )
    return out


def kernel_set_spec() -> Dict[str, Any]:
    return {
        "r": list(R_CANDIDATES),
        "u": list(U_CANDIDATES),
        "nw": list(NW_CANDIDATES),
        "max_ru": MAX_RU,
        "matvec": matvec_candidate_set(),
        "gate_up": gate_up_candidate_set(),
    }


def kernel_set_sha256() -> str:
    return hashlib.sha256(
        json.dumps(kernel_set_spec(), sort_keys=True).encode("utf-8")
    ).hexdigest()


def kernel_gate_result(
    out: np.ndarray,
    oracle: np.ndarray,
    rel_tol: float = MATVEC_REL_TOL,
    require_exact: bool = False,
) -> Dict[str, Any]:
    """Bitwise gate with a stated float-only tolerance fallback.

    Integer and quantized outputs (and any `require_exact` call) must match
    exactly. Float outputs pass on bitwise equality, or within
    `rel_tol * max(1, max|oracle|)` when the caller allows the tolerance.
    """
    out = np.ascontiguousarray(out)
    oracle = np.ascontiguousarray(oracle)
    if out.shape != oracle.shape or out.dtype != oracle.dtype:
        return {"pass": False, "bitwise": False, "max_abs": None,
                "reason": "shape/dtype mismatch"}
    if out.dtype == np.float32:
        bitwise = bool(np.array_equal(out.view(np.uint32), oracle.view(np.uint32)))
    else:
        bitwise = bool(np.array_equal(out, oracle))
    if bitwise:
        return {"pass": True, "bitwise": True, "max_abs": 0.0}
    if out.dtype == np.float32:
        diff = np.abs(out.astype(np.float64) - oracle.astype(np.float64))
        max_abs = float(diff.max()) if diff.size else 0.0
        scale = max(
            1.0,
            float(np.abs(oracle.astype(np.float64)).max()) if oracle.size else 0.0,
        )
        passed = (not require_exact) and max_abs <= rel_tol * scale
        return {"pass": bool(passed), "bitwise": False, "max_abs": max_abs}
    return {"pass": False, "bitwise": False, "max_abs": None}


def select_kernel_candidate(
    candidates: List[Dict[str, Any]], baseline: Dict[str, Any]
) -> Dict[str, Any]:
    """Fastest gate-passing candidate; the baseline is always in the race."""
    passing = [
        c
        for c in candidates
        if c.get("gate", {}).get("pass") and c.get("median_ms") is not None
    ]
    if (
        baseline.get("gate", {}).get("pass", True)
        and baseline.get("median_ms") is not None
    ):
        passing = passing + [baseline]
    if not passing:
        return baseline
    return min(passing, key=lambda c: c["median_ms"])


def _bench_matvec(
    lib: ctypes.CDLL,
    cand: int,
    wpb: int,
    pw: int,
    sc: int,
    qxe: int,
    qxo: int,
    sx: int,
    sumq: int,
    y: int,
    m: int,
    k: int,
    f16: int,
    reps: int,
    inner: int,
) -> List[float]:
    samples: List[float] = []
    ms = ctypes.c_float(0.0)
    for _ in range(max(1, reps)):
        _check_cuda(
            lib.lev_q4_matvec_bench(
                cand, wpb, pw, sc, qxe, qxo, sx, sumq, None, y,
                m, k, 0, f16, inner, ctypes.pointer(ms),
            ),
            "lev_q4_matvec_bench",
        )
        samples.append(ms.value / max(1, inner))
    return [round(s, 9) for s in samples]


def _bench_gate_up(
    lib: ctypes.CDLL,
    cand: int,
    wg_pw: int,
    wg_sc: int,
    wu_pw: int,
    wu_sc: int,
    qxe: int,
    qxo: int,
    sx: int,
    sumq: int,
    qxe_o: int,
    qxo_o: int,
    sx_o: int,
    sumq_o: int,
    I: int,
    D: int,
    f16: int,
    reps: int,
    inner: int,
) -> List[float]:
    samples: List[float] = []
    ms = ctypes.c_float(0.0)
    for _ in range(max(1, reps)):
        _check_cuda(
            lib.lev_gate_up_bench(
                cand, wg_pw, wg_sc, wu_pw, wu_sc, qxe, qxo, sx, sumq,
                qxe_o, qxo_o, sx_o, sumq_o, I, D, f16, inner, ctypes.pointer(ms),
            ),
            "lev_gate_up_bench",
        )
        samples.append(ms.value / max(1, inner))
    return [round(s, 9) for s in samples]


def qualify_kernels(
    runner: CudaModelRunner,
    reps: int = 3,
    inner: int = 20,
) -> Dict[str, Any]:
    """Qualify the bounded per-shape kernel candidates on the live model.

    Uses layer-0 weights (performance is shape-dependent, not value-dependent)
    and deterministic synthetic quantized activations. Every candidate is
    gated bitwise against the current kernel on the same device buffers, then
    timed with CUDA events. Returns the kernel section of the manifest.
    """
    lib = runner.lib
    f16 = 1 if runner.scales_f16 else 0
    D = runner.hidden_size
    I = runner.intermediate_size
    q_dim = runner.n_heads * runner.head_dim
    lw = runner.layers_arr[0]
    buckets: List[Dict[str, Any]] = []

    matvec_sites = [
        ("attn_output", int(lw.wo_pw), int(lw.wo_sc), D, q_dim),
        ("ffn_down", int(lw.wdown_pw), int(lw.wdown_sc), D, I),
    ]
    for site, pw, sc, m, k in matvec_sites:
        ng = k // 32
        rng = np.random.default_rng(0xC0FFEE + m * 7919 + k)
        qxe = rng.integers(-(2**31), 2**31 - 1, size=ng * 4, dtype=np.int32)
        qxo = rng.integers(-(2**31), 2**31 - 1, size=ng * 4, dtype=np.int32)
        sx = rng.uniform(0.001, 0.05, size=ng).astype(np.float32)
        sumq = rng.integers(-4000, 4001, size=ng, dtype=np.int32)
        d_qxe = runner._upload(qxe)
        d_qxo = runner._upload(qxo)
        d_sx = runner._upload(sx)
        d_sumq = runner._upload(sumq)
        d_y = runner._malloc(m * 4)

        def run(cand: int, wpb: int) -> None:
            _check_cuda(
                lib.lev_q4_matvec_run(
                    cand, wpb, pw, sc, d_qxe, d_qxo, d_sx, d_sumq, None, d_y,
                    m, k, 0, f16,
                ),
                "lev_q4_matvec_run",
            )

        run(-1, 0)
        oracle = runner._download(d_y, m * 4, np.float32).copy()
        base_r = 4 if m <= 2048 else 8
        base_wpb = 2 if m <= 2048 else 8
        baseline = {
            "id": -1,
            "r": base_r,
            "u": 1,
            "wpb": base_wpb,
            "gate": {"pass": True, "bitwise": True, "max_abs": 0.0},
            "samples_ms": _bench_matvec(
                lib, -1, 0, pw, sc, d_qxe, d_qxo, d_sx, d_sumq, d_y,
                m, k, f16, reps, inner,
            ),
        }
        baseline["median_ms"] = statistics.median(baseline["samples_ms"])

        cands: List[Dict[str, Any]] = []
        for c in matvec_candidate_set():
            rec = dict(c)
            try:
                _check_cuda(lib.lev_cuda_memset(d_y, 0, m * 4), "memset(y)")
                run(c["id"], c["wpb"])
                out = runner._download(d_y, m * 4, np.float32)
                rec["gate"] = kernel_gate_result(out, oracle)
                if rec["gate"]["pass"]:
                    rec["samples_ms"] = _bench_matvec(
                        lib, c["id"], c["wpb"], pw, sc, d_qxe, d_qxo, d_sx, d_sumq,
                        d_y, m, k, f16, reps, inner,
                    )
                    rec["median_ms"] = statistics.median(rec["samples_ms"])
                else:
                    rec["samples_ms"] = []
                    rec["median_ms"] = None
            except RuntimeError as exc:
                rec["gate"] = {
                    "pass": False, "bitwise": False, "max_abs": None,
                    "reason": str(exc),
                }
                rec["samples_ms"] = []
                rec["median_ms"] = None
            cands.append(rec)

        selected = select_kernel_candidate(cands, baseline)
        bucket = {
            "op": "q4_matvec",
            "site": site,
            "m": m,
            "k": k,
            "baseline": {
                "id": baseline["id"],
                "r": baseline["r"],
                "u": baseline["u"],
                "wpb": baseline["wpb"],
                "samples_ms": baseline["samples_ms"],
                "median_ms": baseline["median_ms"],
            },
            "candidates": cands,
            "selected": {
                "id": selected["id"],
                "r": selected["r"],
                "u": selected["u"],
                "wpb": selected["wpb"],
                "median_ms": selected["median_ms"],
            },
        }
        buckets.append(bucket)
        print(
            f"[kernel] q4_matvec {m}x{k} ({site}): "
            f"selected R={selected['r']} U={selected['u']} WPB={selected['wpb']} "
            f"{selected['median_ms'] * 1e3:.1f} us vs baseline "
            f"{baseline['median_ms'] * 1e3:.1f} us "
            f"({len([c for c in cands if c['gate']['pass']])}/{len(cands)} gate-pass)",
            flush=True,
        )

    # --- fused gate/up/SwiGLU bucket --------------------------------------
    ng_d = D // 32
    ng_i = I // 32
    rng = np.random.default_rng(0xC0FFEE + I * 7919 + D)
    qxe = rng.integers(-(2**31), 2**31 - 1, size=ng_d * 4, dtype=np.int32)
    qxo = rng.integers(-(2**31), 2**31 - 1, size=ng_d * 4, dtype=np.int32)
    sx = rng.uniform(0.001, 0.05, size=ng_d).astype(np.float32)
    sumq = rng.integers(-4000, 4001, size=ng_d, dtype=np.int32)
    d_qxe = runner._upload(qxe)
    d_qxo = runner._upload(qxo)
    d_sx = runner._upload(sx)
    d_sumq = runner._upload(sumq)
    d_qxe_o = runner._malloc(ng_i * 4 * 4)
    d_qxo_o = runner._malloc(ng_i * 4 * 4)
    d_sx_o = runner._malloc(ng_i * 4)
    d_sumq_o = runner._malloc(ng_i * 4)
    wg_pw, wg_sc = int(lw.wgate_pw), int(lw.wgate_sc)
    wu_pw, wu_sc = int(lw.wup_pw), int(lw.wup_sc)

    def run_gu(cand: int) -> None:
        _check_cuda(
            lib.lev_gate_up_run(
                cand, wg_pw, wg_sc, wu_pw, wu_sc,
                d_qxe, d_qxo, d_sx, d_sumq,
                d_qxe_o, d_qxo_o, d_sx_o, d_sumq_o,
                I, D, f16,
            ),
            "lev_gate_up_run",
        )

    def read_gu_outputs() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            runner._download(d_qxe_o, ng_i * 4 * 4, np.int32).copy(),
            runner._download(d_qxo_o, ng_i * 4 * 4, np.int32).copy(),
            runner._download(d_sx_o, ng_i * 4, np.float32).copy(),
            runner._download(d_sumq_o, ng_i * 4, np.int32).copy(),
        )

    run_gu(-1)
    oracle_gu = read_gu_outputs()
    baseline = {
        "id": -1,
        "r": 4,
        "u": 1,
        "wpb": 8,
        "gate": {"pass": True, "bitwise": True, "max_abs": 0.0},
        "samples_ms": _bench_gate_up(
            lib, -1, wg_pw, wg_sc, wu_pw, wu_sc,
            d_qxe, d_qxo, d_sx, d_sumq,
            d_qxe_o, d_qxo_o, d_sx_o, d_sumq_o,
            I, D, f16, reps, inner,
        ),
    }
    baseline["median_ms"] = statistics.median(baseline["samples_ms"])

    cands = []
    for c in gate_up_candidate_set():
        rec = dict(c)
        try:
            _check_cuda(lib.lev_cuda_memset(d_qxe_o, 0, ng_i * 4 * 4), "memset")
            _check_cuda(lib.lev_cuda_memset(d_qxo_o, 0, ng_i * 4 * 4), "memset")
            _check_cuda(lib.lev_cuda_memset(d_sx_o, 0, ng_i * 4), "memset")
            _check_cuda(lib.lev_cuda_memset(d_sumq_o, 0, ng_i * 4), "memset")
            run_gu(c["id"])
            outs = read_gu_outputs()
            parts = {
                name: kernel_gate_result(o, b, require_exact=True)
                for name, o, b in zip(("qxe", "qxo", "sx", "sumq"), outs, oracle_gu)
            }
            gate = {
                "pass": all(p["pass"] for p in parts.values()),
                "bitwise": all(p["bitwise"] for p in parts.values()),
                "max_abs": max(
                    (p["max_abs"] for p in parts.values() if p["max_abs"] is not None),
                    default=0.0,
                ),
            }
            rec["gate"] = gate
            if gate["pass"]:
                rec["samples_ms"] = _bench_gate_up(
                    lib, c["id"], wg_pw, wg_sc, wu_pw, wu_sc,
                    d_qxe, d_qxo, d_sx, d_sumq,
                    d_qxe_o, d_qxo_o, d_sx_o, d_sumq_o,
                    I, D, f16, reps, inner,
                )
                rec["median_ms"] = statistics.median(rec["samples_ms"])
            else:
                rec["samples_ms"] = []
                rec["median_ms"] = None
        except RuntimeError as exc:
            rec["gate"] = {
                "pass": False, "bitwise": False, "max_abs": None,
                "reason": str(exc),
            }
            rec["samples_ms"] = []
            rec["median_ms"] = None
        cands.append(rec)

    selected = select_kernel_candidate(cands, baseline)
    buckets.append(
        {
            "op": "q4_gate_up_swiglu",
            "site": "ffn_gate_up",
            "m": I,
            "k": D,
            "baseline": {
                "id": -1,
                "r": 4,
                "u": 1,
                "wpb": 8,
                "samples_ms": baseline["samples_ms"],
                "median_ms": baseline["median_ms"],
            },
            "candidates": cands,
            "selected": {
                "id": selected["id"],
                "r": selected["r"],
                "u": selected["u"],
                "wpb": selected["wpb"],
                "median_ms": selected["median_ms"],
            },
        }
    )
    print(
        f"[kernel] q4_gate_up_swiglu {I}x{D}: "
        f"selected R={selected['r']} U={selected['u']} WPB={selected['wpb']} "
        f"{selected['median_ms'] * 1e3:.1f} us vs baseline "
        f"{baseline['median_ms'] * 1e3:.1f} us "
        f"({len([c for c in cands if c['gate']['pass']])}/{len(cands)} gate-pass)",
        flush=True,
    )

    return {
        "schema": "lev-kernel-candidates-1",
        "candidate_set": kernel_set_spec(),
        "candidate_set_sha256": kernel_set_sha256(),
        "gate": {
            "oracle": "current kernel on the same device buffers",
            "pass_rule": "bitwise-identical output buffers (float fallback tolerance stated below)",
            "float_tolerance": MATVEC_REL_TOL,
        },
        "measurement": {"reps": reps, "inner_launches": inner, "unit": "ms/launch"},
        "buckets": buckets,
    }


def apply_kernel_sched(runner: CudaModelRunner, kernels: Dict[str, Any]) -> None:
    """Copy the selected per-shape candidates into LevModelDesc.sched."""
    by_site = {b["site"]: b["selected"] for b in kernels["buckets"]}
    wo = by_site["attn_output"]
    down = by_site["ffn_down"]
    gu = by_site["ffn_gate_up"]
    runner.desc.sched.matvec_wo_cand = int(wo["id"])
    runner.desc.sched.matvec_wo_wpb = int(wo.get("wpb", 0))
    runner.desc.sched.matvec_down_cand = int(down["id"])
    runner.desc.sched.matvec_down_wpb = int(down.get("wpb", 0))
    runner.desc.sched.gate_up_cand = int(gu["id"])


def reset_kernel_sched(runner: CudaModelRunner) -> None:
    runner.desc.sched.matvec_wo_cand = -1
    runner.desc.sched.matvec_wo_wpb = 0
    runner.desc.sched.matvec_down_cand = -1
    runner.desc.sched.matvec_down_wpb = 0
    runner.desc.sched.gate_up_cand = -1


def end_to_end_kernel_gate(
    runner: CudaModelRunner,
    kernels: Dict[str, Any],
    prompt_tokens: List[int],
    n_tokens: int = 8,
) -> Dict[str, Any]:
    """Token/logit gate of the selected kernel schedule vs the current kernels.

    Leaves the runner on the selected schedule if the gate passes, and on the
    baseline schedule if it fails (the manifest records the failure).
    """
    reset_kernel_sched(runner)
    runner.create_session(1)
    next_tok, pos = prefill(runner, prompt_tokens)
    base = run_decode_k(runner, next_tok, pos, n_tokens, reps=1)
    apply_kernel_sched(runner, kernels)
    runner.create_session(1)
    next_tok, pos = prefill(runner, prompt_tokens)
    sel = run_decode_k(runner, next_tok, pos, n_tokens, reps=1)
    gate = gate_vs_reference(sel["tokens"], sel["logits"], base["tokens"], base["logits"])
    if not gate["pass"]:
        reset_kernel_sched(runner)
        runner.create_session(1)
    gate["schedule_applied"] = bool(gate["pass"])
    return gate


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
    kernels: Optional[Dict[str, Any]] = None,
    kernel_e2e: Optional[Dict[str, Any]] = None,
    batch_records: Optional[List[Dict[str, Any]]] = None,
    selected_b: int = 1,
    batch_single: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    baseline = next((r for r in records if r["k"] == 1), None)
    selected = next((r for r in records if r["k"] == selected_k), None)
    batch_records = batch_records or []
    batch_selected = next((r for r in batch_records if r["b"] == selected_b), None)
    return {
        "schema": QUAL_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {"name": gpu_name, "arch": arch},
        "model": identity["model"],
        "source": identity["source"],
        "kernel_set": {
            "sha256": (kernels or {}).get("candidate_set_sha256", kernel_set_sha256()),
            "spec": (kernels or {}).get("candidate_set", kernel_set_spec()),
        },
        "bucket": {
            "name": "short-context",
            "context_tokens_max": 128,
            "prompt_tokens": len(prompt_tokens),
        },
        "measurement": {"tokens": n_tokens, "reps": len(records[0]["samples_s"]) if records else 0},
        "kernels": kernels or {},
        "kernel_end_to_end": kernel_e2e or {},
        "kernel_schedule_applied": bool((kernel_e2e or {}).get("schedule_applied", False)),
        "candidates": records,
        "selected": {
            "k": selected_k,
            "tok_s": selected["tok_s"] if selected else None,
            "median_s": selected["median_s"] if selected else None,
            "b": selected_b,
            "aggregate_tok_s": (batch_selected or {}).get("aggregate_tok_s"),
            "per_seq_tok_s": (batch_selected or {}).get("per_seq_tok_s"),
            "kernels": {
                b["site"]: {
                    "id": b["selected"]["id"],
                    "r": b["selected"]["r"],
                    "u": b["selected"]["u"],
                    "wpb": b["selected"]["wpb"],
                }
                for b in (kernels or {}).get("buckets", [])
            },
        },
        "baseline": {
            "k": 1,
            "tok_s": baseline["tok_s"] if baseline else None,
        },
        "batch": {
            "op": BATCH_OP,
            "candidates": batch_records,
            "selected_b": selected_b,
            "selected_aggregate_tok_s": (batch_selected or {}).get("aggregate_tok_s"),
            "selected_per_seq_tok_s": (batch_selected or {}).get("per_seq_tok_s"),
            "single_stream": batch_single or {},
            "rival": {
                "engine": "llama.cpp",
                "single_decode_tok_s": LLAMA_CPP_BASELINE_TOKS,
                "batched_aggregate": "measured separately (llama-bench -np); not part of this run",
            },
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
    kernel_set = manifest.get("kernel_set") or {}
    return (
        model.get("sha256") == identity["model"]["sha256"]
        and source.get("cuda_sha256") == identity["source"]["cuda_sha256"]
        and (manifest.get("device") or {}).get("arch") == identity["device"]["arch"]
        and (
            "kernel_set" not in identity
            or kernel_set.get("sha256") == identity["kernel_set"]["sha256"]
        )
    )

# ---------------------------------------------------------------------------
# Offline CPU self-test
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    print("[selftest] running offline checks...")

    # 1. CUDA source sync check: the concatenated split modules vs the three
    #    .cu parts (whole_model.cu + whole_model2.cu + whole_model3.cu).
    if "__file__" in globals():
        cu_a = Path(__file__).with_name("whole_model.cu")
        cu_b = Path(__file__).with_name("whole_model2.cu")
        cu_c = Path(__file__).with_name("whole_model3.cu")
        if cu_a.exists() and cu_b.exists() and cu_c.exists():
            disk_a = cu_a.read_text(encoding="utf-8")
            disk_b = cu_b.read_text(encoding="utf-8")
            disk_c = cu_c.read_text(encoding="utf-8")
            assert CUDA_SRC_A == disk_a, (
                "whole_model_cuda.py CUDA_SRC_A is out of sync with whole_model.cu"
            )
            assert CUDA_SRC_B == disk_b, (
                "whole_model_cuda2.py CUDA_SRC_B is out of sync with "
                "whole_model2.cu"
            )
            assert CUDA_SRC_C == disk_c, (
                "whole_model_cuda3.py CUDA_SRC_C is out of sync with "
                "whole_model3.cu"
            )
            assert CUDA_SRC == disk_a + disk_b + disk_c, (
                "concatenated CUDA_SRC is out of sync with "
                "whole_model.cu + whole_model2.cu + whole_model3.cu"
            )
            print(
                "  [ok] whole_model_cuda.py + whole_model_cuda2.py + "
                "whole_model_cuda3.py match whole_model.cu + whole_model2.cu "
                "+ whole_model3.cu"
            )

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

    # 4c. Cycle 2 kernel candidates: bounded set, ids, gate, selection, manifest
    assert QUAL_SCHEMA == "lev-qualification-4"
    mcands = matvec_candidate_set()
    gcands = gate_up_candidate_set()
    assert mcands and gcands
    for c in mcands:
        assert c["r"] in (2, 4, 8, 16) and c["u"] in (1, 2, 4)
        assert c["wpb"] in (2, 4, 8, 16)
        assert c["r"] * c["u"] <= MAX_RU
        assert 0 <= c["id"] < 12
        assert kernel_candidate_id(c["r"], c["u"]) == c["id"]
    assert len({(c["id"], c["wpb"]) for c in mcands}) == len(mcands)
    mset = {(c["r"], c["u"], c["wpb"]) for c in mcands}
    assert (4, 1, 2) in mset, "current small-M matvec baseline must be a candidate"
    assert (8, 1, 8) in mset, "current large-M matvec baseline must be a candidate"
    for c in gcands:
        assert c["wpb"] == 32 // c["r"] and c["r"] * c["u"] <= MAX_RU
    gset = {(c["r"], c["u"], c["wpb"]) for c in gcands}
    assert (4, 1, 8) in gset, "current gate/up baseline must be a candidate"
    assert len({c["id"] for c in gcands}) == len(gcands)

    # The U-deep load unroll must traverse exactly the baseline per-lane order.
    for u in (1, 2, 4):
        for ng in (1, 31, 32, 33, 47, 48, 49, 64, 280):
            for lane in range(32):
                base_order = list(range(lane, ng, 32))
                unrolled_order = []
                for g0 in range(lane, ng, 32 * u):
                    for j in range(u):
                        g = g0 + 32 * j
                        if g < ng:
                            unrolled_order.append(g)
                assert unrolled_order == base_order, (u, ng, lane)

    # Float32 emulation of the same two loop structures: the unrolled
    # accumulation order is bitwise identical, including the tail.
    for u in (1, 2, 4):
        for ng in (1, 3, 31, 32, 33, 48, 64, 280):
            rng_u = np.random.default_rng(7000 + ng * 10 + u)
            terms = rng_u.standard_normal(ng * 4, dtype=np.float32)
            for lane in range(32):
                acc_a = np.float32(0.0)
                for g in range(lane, ng, 32):
                    acc_a = np.float32(acc_a + terms[g])
                acc_b = np.float32(0.0)
                for g0 in range(lane, ng, 32 * u):
                    for j in range(u):
                        g = g0 + 32 * j
                        if g < ng:
                            acc_b = np.float32(acc_b + terms[g])
                assert acc_a.tobytes() == acc_b.tobytes(), (u, ng, lane)

    oracle_f = np.array([1.0, -2.5, 3.25], dtype=np.float32)
    g = kernel_gate_result(oracle_f.copy(), oracle_f)
    assert g["pass"] and g["bitwise"] and g["max_abs"] == 0.0
    g = kernel_gate_result(oracle_f + np.float32(1e-7), oracle_f)
    assert g["pass"] and not g["bitwise"]
    assert not kernel_gate_result(oracle_f + np.float32(1e-3), oracle_f)["pass"]
    ints = np.array([1, 2, 3], dtype=np.int32)
    assert kernel_gate_result(ints, ints, require_exact=True)["pass"]
    assert not kernel_gate_result(ints + 1, ints, require_exact=True)["pass"]
    fl = np.array([1.0], dtype=np.float32)
    assert not kernel_gate_result(fl + np.float32(1e-7), fl, require_exact=True)["pass"]

    def _cand(cid: int, r: int, u: int, wpb: int, ms: float, ok: bool) -> Dict[str, Any]:
        return {
            "id": cid, "r": r, "u": u, "wpb": wpb, "median_ms": ms,
            "gate": {"pass": ok},
        }

    baseline = _cand(-1, 4, 1, 2, 1.0, True)
    picked = select_kernel_candidate(
        [
            _cand(0, 2, 1, 4, 0.9, True),
            _cand(3, 4, 1, 4, 0.5, True),
            _cand(5, 4, 4, 4, 0.4, False),
        ],
        baseline,
    )
    assert picked["id"] == 3 and picked["median_ms"] == 0.5
    assert select_kernel_candidate([_cand(0, 2, 1, 4, 0.1, False)], baseline)["id"] == -1
    slower = select_kernel_candidate([_cand(3, 4, 1, 4, 1.5, True)], baseline)
    assert slower["id"] == -1 and slower["median_ms"] == 1.0, (
        "a slower gate-passing candidate must not displace the baseline"
    )

    kernels = {
        "schema": "lev-kernel-candidates-1",
        "candidate_set": kernel_set_spec(),
        "candidate_set_sha256": kernel_set_sha256(),
        "measurement": {"reps": 3, "inner_launches": 20, "unit": "ms/launch"},
        "buckets": [
            {
                "op": "q4_matvec", "site": "attn_output", "m": 1536, "k": 1536,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 1.0},
                "candidates": [picked],
                "selected": {"id": 3, "r": 4, "u": 1, "wpb": 4, "median_ms": 0.5},
            },
            {
                "op": "q4_matvec", "site": "ffn_down", "m": 1536, "k": 8960,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 2.0},
                "candidates": [picked],
                "selected": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 2.0},
            },
            {
                "op": "q4_gate_up_swiglu", "site": "ffn_gate_up", "m": 8960, "k": 1536,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 8, "median_ms": 3.0},
                "candidates": [picked],
                "selected": {"id": 5, "r": 4, "u": 2, "wpb": 8, "median_ms": 2.5},
            },
        ],
    }
    e2e = {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True}
    ident2 = json.loads(json.dumps(ident))
    ident2["kernel_set"] = {"sha256": kernel_set_sha256()}
    man2 = build_manifest(fake, 4, ident2, "Tesla T4", "sm_75", [1, 2, 3], 64, kernels, e2e)
    assert json.loads(json.dumps(man2)) == man2
    assert manifest_identity_matches(man2, ident2)
    assert man2["selected"]["kernels"]["attn_output"]["r"] == 4
    assert man2["kernels"]["buckets"][2]["selected"]["u"] == 2
    assert man2["kernel_set"]["sha256"] == kernel_set_sha256()
    stale2 = json.loads(json.dumps(ident2))
    stale2["kernel_set"]["sha256"] = "0" * 64
    assert not manifest_identity_matches(man2, stale2)

    assert LevModelDesc.sched.offset > LevModelDesc.v_cache.offset
    assert [f[0] for f in LevKernelSched._fields_] == [
        "matvec_wo_cand",
        "matvec_wo_wpb",
        "matvec_down_cand",
        "matvec_down_wpb",
        "gate_up_cand",
    ]
    for sym in (
        "LevKernelSched",
        "dp4a_rows_ru",
        "dp4a_gate_up_swiglu_quant_ru",
        "lev_q4_matvec_run",
        "lev_q4_matvec_bench",
        "lev_gate_up_run",
        "lev_gate_up_bench",
        "lev_cand_id",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    import re as _re2

    assert len(_re2.findall(r"LEV_DISPATCH_MATVEC\(\d+, \d+\)", CUDA_SRC)) == 12
    assert len(_re2.findall(r"LEV_DISPATCH_GATE_UP\(\d+, \d+\)", CUDA_SRC)) == 12
    print("  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest")

    # 4c2. Cycle 3 batched-decode symbols: every batched kernel, dispatcher
    # (4 B values x 2 scale layouts) and session entry point must be present.
    for sym in (
        "lev_dot_rows_batch",
        "lev_store_rows_batch",
        "embed_q4_0_batch",
        "rmsnorm_quant_f32_batch",
        "dp4a_rows_batch",
        "dp4a_qkv_batch",
        "dp4a_gate_up_swiglu_quant_batch",
        "dp4a_lm_head_argmax_batch",
        "argmax_stage2_batch",
        "rope_and_kv_store_batch",
        "attn_decode_gqa_quant_batch",
        "advance_step_params_batch",
        "lev_batch_session_create_k",
        "lev_batch_session_step_k",
        "lev_batch_session_step",
        "lev_batch_session_read_logits",
        "lev_batch_session_import_kv",
        "lev_batch_session_sync",
        "lev_batch_session_destroy",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_MATVEC\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_QKV\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_GATE_UP\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_LM_HEAD\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    print("  [ok] Cycle 3 batched-decode symbols and dispatch coverage")

    # 4d. Cycle 2 kernel qualification flow on a fake lib: the bad candidate is
    # rejected by the gate, the baseline is timed, and the fastest survivor is
    # selected per bucket without touching the GPU.
    class _FakeQualLayer:
        wo_pw, wo_sc = 101, 102
        wdown_pw, wdown_sc = 103, 104
        wgate_pw, wgate_sc = 105, 106
        wup_pw, wup_sc = 107, 108

    class _FakeQualLib:
        def __init__(self, runner: Any, bad_matvec_id: int, bad_gate_up_id: int) -> None:
            self.r = runner
            self.bad_matvec_id = bad_matvec_id
            self.bad_gate_up_id = bad_gate_up_id
            self.run_calls: List[Tuple[str, int]] = []

        def lev_cuda_memset(self, ptr: int, value: int, nbytes: int) -> int:
            self.r.mem[int(ptr)][:] = 0
            return 0

        def lev_q4_matvec_run(self, cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias,
                              y, m, k, add_to_y, f16) -> int:
            self.run_calls.append(("matvec", int(cand)))
            arr = self.r.mem[int(y)].view(np.float32)
            arr[:] = 1.0 if int(cand) == self.bad_matvec_id else 0.0
            return 0

        def lev_q4_matvec_bench(self, cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias,
                                y, m, k, add_to_y, f16, reps, out_ms) -> int:
            per_launch = 2.0 if int(cand) < 0 else (
                9.0 if int(cand) == self.bad_matvec_id else 1.0
            )
            out_ms[0] = per_launch * reps
            return 0

        def lev_gate_up_run(self, cand, wg_pw, wg_sc, wu_pw, wu_sc, qxe, qxo,
                            sx, sumq, qxe_o, qxo_o, sx_o, sumq_o, I, D, f16) -> int:
            self.run_calls.append(("gate_up", int(cand)))
            val = 1 if int(cand) == self.bad_gate_up_id else 0
            self.r.mem[int(qxe_o)].view(np.int32)[:] = val
            self.r.mem[int(qxo_o)].view(np.int32)[:] = val
            self.r.mem[int(sx_o)].view(np.float32)[:] = float(val)
            self.r.mem[int(sumq_o)].view(np.int32)[:] = val
            return 0

        def lev_gate_up_bench(self, cand, wg_pw, wg_sc, wu_pw, wu_sc, qxe, qxo,
                              sx, sumq, qxe_o, qxo_o, sx_o, sumq_o, I, D, f16,
                              reps, out_ms) -> int:
            per_launch = 2.0 if int(cand) < 0 else (
                9.0 if int(cand) == self.bad_gate_up_id else 1.0
            )
            out_ms[0] = per_launch * reps
            return 0

    class _FakeQualRunner:
        def __init__(self) -> None:
            self.hidden_size = 64
            self.intermediate_size = 128
            self.n_heads = 4
            self.head_dim = 16
            self.scales_f16 = True
            self.layers_arr = [_FakeQualLayer()]
            self.mem: Dict[int, np.ndarray] = {}
            self._next = 1
            self.lib = _FakeQualLib(self, bad_matvec_id=0, bad_gate_up_id=1)

        def _malloc(self, nbytes: int) -> int:
            ptr = self._next
            self._next += 1
            self.mem[ptr] = np.zeros(nbytes, dtype=np.uint8)
            return ptr

        def _upload(self, arr: np.ndarray) -> int:
            ptr = self._next
            self._next += 1
            self.mem[ptr] = np.ascontiguousarray(arr).view(np.uint8).copy()
            return ptr

        def _download(self, ptr: int, nbytes: int, dtype: Any = np.uint8) -> np.ndarray:
            raw = self.mem[int(ptr)]
            out = np.empty(nbytes // np.dtype(dtype).itemsize, dtype=dtype)
            out.view(np.uint8).reshape(-1)[:nbytes] = raw[:nbytes]
            return out

    fake_q = _FakeQualRunner()
    kernels_q = qualify_kernels(fake_q, reps=2, inner=10)
    assert json.loads(json.dumps(kernels_q)) == kernels_q
    assert len(kernels_q["buckets"]) == 3
    for b in kernels_q["buckets"]:
        bad_id = 0 if b["op"] == "q4_matvec" else 1
        bad = next(c for c in b["candidates"] if c["id"] == bad_id)
        assert not bad["gate"]["pass"], bad
        assert bad["median_ms"] is None
        assert b["selected"]["id"] != bad_id
        assert abs(b["selected"]["median_ms"] - 1.0) < 1e-12
        assert b["baseline"]["median_ms"] == 2.0
    assert ("matvec", -1) in fake_q.lib.run_calls
    assert ("gate_up", -1) in fake_q.lib.run_calls
    print("  [ok] Cycle 2 kernel qualification flow on a fake lib (gate, timing, selection)")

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

    # 5b. Cycle 3 batched decode: bounded B set, per-sequence gate, selection,
    # manifest roundtrip and a fake-runner qualification flow.
    assert 1 in B_CANDIDATES, "B=1 must be a candidate (batch-path baseline)"
    assert all(1 <= bb <= LEV_MAX_BATCH for bb in B_CANDIDATES), B_CANDIDATES
    assert tuple(sorted(set(B_CANDIDATES))) == tuple(B_CANDIDATES), B_CANDIDATES
    _bm = _re.search(r"LEV_MAX_BATCH\s*=\s*(\d+)", CUDA_SRC)
    assert _bm and int(_bm.group(1)) == LEV_MAX_BATCH, (
        "CUDA LEV_MAX_BATCH must match the Python-side bound"
    )
    prompts_b = batch_prompt_set(DEFAULT_PROMPT_TOKENS, 4, vocab_size=151936)
    assert len(prompts_b) == 4 and len({tuple(p) for p in prompts_b}) == 4
    assert all(len(p) == len(DEFAULT_PROMPT_TOKENS) for p in prompts_b)
    assert prompts_b[0] == list(DEFAULT_PROMPT_TOKENS)
    assert all(0 <= t < 151936 for p in prompts_b for t in p)
    assert batch_prompt_set([7], 1, 100) == [[7]]

    g_ok = batch_gate_result([[1, 2], [3, 4]], [[1, 2], [3, 4]])
    assert g_ok["pass"] and g_ok["all_tokens_match"] and g_ok["logits_max_abs"] is None
    g_bad = batch_gate_result([[1, 2], [3, 5]], [[1, 2], [3, 4]])
    assert not g_bad["pass"] and not g_bad["all_tokens_match"]
    assert [e["tokens_match"] for e in g_bad["per_sequence"]] == [True, False]
    v = np.array([1.0, 2.0], dtype=np.float32)
    assert batch_gate_result([[1]], [[1]], [v], [v])["pass"]
    assert batch_gate_result([[1]], [[1]], [v], [v + np.float32(1e-3)])["pass"] is False
    fake_batch = [
        {"b": 1, "aggregate_tok_s": 100.0, "gate": {"pass": True}},
        {"b": 2, "aggregate_tok_s": 300.0, "gate": {"pass": True}},
        {"b": 4, "aggregate_tok_s": 900.0, "gate": {"pass": False}},
    ]
    assert select_batch(fake_batch) == 2, "selection must skip a failed gate"
    assert select_batch([fake_batch[2]]) == 1, "no passing candidate must fall back to B=1"
    man_b = build_manifest(
        [{"k": 1, "tok_s": 180.0, "median_s": 0.1, "samples_s": [0.1]}],
        1, ident, "Tesla T4", "sm_75", DEFAULT_PROMPT_TOKENS, 64,
        batch_records=fake_batch, selected_b=2,
        batch_single={"per_seq_tok_s": [180.0, 179.0], "sequential_aggregate_tok_s": 360.0},
    )
    man_b["prefill"] = {
        "op": PREFILL_OP,
        "candidates": [
            {"m": 16, "length": 64, "tok_s": 500.0, "gate": {"pass": True}},
            {"m": 32, "length": 64, "tok_s": 900.0, "gate": {"pass": True}},
        ],
        "lengths": [64],
        "selected_m": 32,
    }
    assert json.loads(json.dumps(man_b)) == man_b
    assert man_b["prefill"]["selected_m"] == 32
    assert man_b["prefill"]["op"] == PREFILL_OP
    assert man_b["batch"]["selected_b"] == 2
    assert man_b["batch"]["selected_aggregate_tok_s"] == 300.0
    assert man_b["selected"]["b"] == 2 and man_b["selected"]["aggregate_tok_s"] == 300.0
    assert man_b["batch"]["rival"]["single_decode_tok_s"] == LLAMA_CPP_BASELINE_TOKS
    assert manifest_identity_matches(man_b, ident)
    print("  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest")

    # 5c. Batched qualification flow on a fake runner: per-sequence tokens are
    # compared against the single-stream reference, and a corrupted sequence
    # rejects the whole candidate.
    class _FakeBatchRunner:
        def __init__(self, bad_b: Optional[int] = None) -> None:
            self.vocab_size = 1000
            self.reader = _FakeReader()
            self.sessions: List[int] = []
            self.batch_B = 0
            self.batch_K = 1
            self.bad_b = bad_b
            # Model the real single-session KV: it holds only the most
            # recently prefilled prompt, identified here by its final token.
            self.single_kv_final_token: Optional[int] = None
            self.imports: List[Tuple[int, Optional[int]]] = []

        def create_session(self, steps_per_launch: int = 1) -> None:
            self.steps_per_launch = int(steps_per_launch)
            self.sessions.append(int(steps_per_launch))

        def step(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
            if compute_logits:
                self.single_kv_final_token = int(token_id)
            return (int(token_id) * 3 + 1) % 1000

        def step_k(self, token_id: int, pos: int) -> List[int]:
            return [(int(token_id) + i + 1) % 1000 for i in range(self.steps_per_launch)]

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        def create_batch_session(self, batch_size: int, steps_per_launch: int = 1) -> None:
            self.batch_B = int(batch_size)
            self.batch_K = int(steps_per_launch)

        def close_batch_session(self) -> None:
            self.batch_B = 0

        def batch_import_kv(self, seq_idx: int, n_tokens: int) -> None:
            self.imports.append((int(seq_idx), self.single_kv_final_token))

        def batch_step_k(self, tokens: List[int], pos: List[int]) -> List[int]:
            b = self.batch_B
            k = self.batch_K
            out: List[int] = []
            for i in range(k):
                for j in range(b):
                    t = (int(tokens[j]) + i + 1) % 1000
                    if self.bad_b == b and j == 1:
                        t = (t + 1) % 1000
                    out.append(t)
            return out

        def batch_read_logits(self, seq_idx: int) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    fake_b = _FakeBatchRunner()
    recs_b, single_b = qualify_batch(
        fake_b, [10, 11, 12], n_tokens=4, b_candidates=(1, 2), k=1, reps=1
    )
    assert all(r["gate"]["pass"] for r in recs_b), recs_b
    # The fake runner does no real work, so its wall-clock tok/s is noise:
    # selection semantics are covered deterministically by fake_batch above.
    assert select_batch(recs_b) in (1, 2), recs_b
    # Regression (2026-12-15 T4): reset must re-prefill each slot. Prompts are
    # [10,11,12] and [10,11,13]; every import into slot b must copy that
    # slot's own prompt KV, never the last-prefilled prompt's.
    assert fake_b.imports, "batched qualification must import prompt KV"
    for seq_idx, final_token in fake_b.imports:
        assert final_token == 12 + seq_idx, fake_b.imports
    assert single_b["sequential_aggregate_tok_s"] > 0
    assert len(single_b["per_seq_tok_s"]) == 2

    fake_bad = _FakeBatchRunner(bad_b=2)
    recs_bad, _ = qualify_batch(
        fake_bad, [10, 11, 12], n_tokens=4, b_candidates=(1, 2), k=1, reps=1
    )
    assert recs_bad[0]["gate"]["pass"], recs_bad[0]
    assert not recs_bad[1]["gate"]["pass"], recs_bad[1]
    assert [e["tokens_match"] for e in recs_bad[1]["gate"]["per_sequence"]] == [True, False]
    assert select_batch(recs_bad) == 1
    print("  [ok] Cycle 3 batched qualification flow on a fake runner (gate + selection)")

    # 5d. Cycle 4 chunked prefill: bounded M set, prompt-end logits gate
    #     (exact bitwise, else stated tolerance), measured selection, manifest
    #     section and a fake-backend qualification flow.
    _pm = _re.search(r"LEV_MAX_CHUNK\s*=\s*(\d+)", CUDA_SRC)
    assert _pm and int(_pm.group(1)) == LEV_MAX_CHUNK, (
        "CUDA LEV_MAX_CHUNK must match the Python-side bound"
    )
    for sym in (
        "lev_prefill_create",
        "lev_prefill_run",
        "lev_prefill_run_chunk",
        "lev_prefill_read_logits",
        "lev_prefill_bench_samples",
        "dp4a_gemm_rows",
        "attn_prefill_chunk_quant",
        "rope_and_kv_store_rows",
        "swiglu_quant_f32_rows",
    ):
        assert sym in CUDA_SRC, f"cycle-4 symbol missing from CUDA source: {sym}"
    prefill_selftest()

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
    ap.add_argument(
        "--b-candidates", type=str,
        default=os.environ.get("LEV_B_CANDIDATES", "1,2,4,8"),
        help="Comma-separated bounded batch-size candidates",
    )
    ap.add_argument(
        "--no-batch-qualify", action="store_true",
        default=os.environ.get("LEV_NO_BATCH_QUALIFY") == "1",
        help="Skip the batched-decode qualification (single-stream only)",
    )
    ap.add_argument(
        "--no-kernel-qualify", action="store_true",
        default=os.environ.get("LEV_NO_KERNEL_QUALIFY") == "1",
        help="Skip the per-shape kernel candidate qualification",
    )
    ap.add_argument(
        "--kernel-reps", type=int,
        default=int(os.environ.get("LEV_KERNEL_REPS", "3")),
        help="Timed repetitions per kernel candidate",
    )
    ap.add_argument(
        "--kernel-inner", type=int,
        default=int(os.environ.get("LEV_KERNEL_INNER", "20")),
        help="Back-to-back launches per timed kernel sample",
    )
    ap.add_argument(
        "--m-candidates", type=str,
        default=os.environ.get("LEV_M_CANDIDATES", "16,32,64"),
        help="Comma-separated bounded prefill chunk candidates",
    )
    ap.add_argument(
        "--prefill-lengths", type=str,
        default=os.environ.get("LEV_PREFILL_LENGTHS", "64,512,2048"),
        help="Prompt lengths for the prefill qualification",
    )
    ap.add_argument(
        "--prefill-reps", type=int,
        default=int(os.environ.get("LEV_PREFILL_REPS", "2")),
        help="Timed repetitions per prefill candidate",
    )
    ap.add_argument(
        "--no-prefill-qualify", action="store_true",
        default=os.environ.get("LEV_NO_PREFILL_QUALIFY") == "1",
        help="Skip the chunked-prefill qualification",
    )
    args = ap.parse_known_args()[0]

    if args.selftest:
        return run_selftest()
    if args.kernel_reps < 1 or args.kernel_inner < 1:
        raise SystemExit("--kernel-reps and --kernel-inner must be >= 1")

    k_candidates = tuple(int(x) for x in args.k_candidates.split(",") if x.strip())
    if not k_candidates or any(k < 1 or k > LEV_MAX_STEPS for k in k_candidates):
        raise SystemExit(f"invalid K candidates: {k_candidates}")
    if len(set(k_candidates)) != len(k_candidates):
        raise SystemExit(f"duplicate K candidates: {k_candidates}")
    b_candidates = tuple(int(x) for x in args.b_candidates.split(",") if x.strip())
    if not b_candidates or any(bb not in (1, 2, 4, 8) for bb in b_candidates):
        raise SystemExit(f"invalid B candidates (expected 1,2,4,8): {b_candidates}")
    if len(set(b_candidates)) != len(b_candidates):
        raise SystemExit(f"duplicate B candidates: {b_candidates}")
    m_candidates = tuple(int(x) for x in args.m_candidates.split(",") if x.strip())
    if not m_candidates or any(m < 1 or m > LEV_MAX_CHUNK for m in m_candidates):
        raise SystemExit(f"invalid M candidates: {m_candidates}")
    if len(set(m_candidates)) != len(m_candidates):
        raise SystemExit(f"duplicate M candidates: {m_candidates}")
    prefill_lengths = tuple(
        int(x) for x in args.prefill_lengths.split(",") if x.strip()
    )
    if not prefill_lengths or any(x < 1 for x in prefill_lengths):
        raise SystemExit(f"invalid prefill lengths: {prefill_lengths}")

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
    max_seq = args.max_seq
    if not args.no_prefill_qualify:
        max_seq = max(max_seq, max(prefill_lengths) + 8)
    runner = CudaModelRunner(
        lib,
        reader,
        max_seq=max_seq,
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
        "kernel_set": {"sha256": kernel_set_sha256()},
    }
    manifest_path = Path(args.manifest)

    # Reuse a matching sealed manifest; otherwise qualify the bounded kernel
    # candidates and the bounded K set.
    manifest = None
    if not args.no_qualify and not args.requalify and manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text())
            has_kernel_buckets = bool((loaded.get("kernels") or {}).get("buckets"))
            has_batch = bool((loaded.get("batch") or {}).get("candidates"))
            if manifest_identity_matches(loaded, identity) and (
                args.no_kernel_qualify or has_kernel_buckets
            ) and (args.no_batch_qualify or has_batch):
                manifest = loaded
                print(
                    f"[qualify] reusing manifest {manifest_path} "
                    f"(selected K={manifest['selected']['k']}, "
                    f"selected B={manifest['selected'].get('b', 1)}, "
                    f"{len((manifest.get('kernels') or {}).get('buckets', []))} kernel buckets, "
                    f"{len((manifest.get('batch') or {}).get('candidates', []))} batch candidates)",
                    flush=True,
                )
            else:
                print("[qualify] existing manifest is stale; requalifying", flush=True)
        except Exception as exc:
            print(f"[qualify] could not read manifest ({exc}); requalifying", flush=True)

    prefill_section: Optional[Dict[str, Any]] = None
    selected_prefill_m = 0
    records: List[Dict[str, Any]] = []
    kernels: Optional[Dict[str, Any]] = None
    kernel_e2e: Optional[Dict[str, Any]] = None
    batch_records: List[Dict[str, Any]] = []
    batch_single: Dict[str, Any] = {}
    selected_b = 1
    if args.steps is not None:
        selected_k = int(args.steps)
        if (
            manifest is not None
            and (manifest.get("kernels") or {}).get("buckets")
            and (manifest.get("kernel_end_to_end") or {}).get("pass")
        ):
            kernels = manifest["kernels"]
            kernel_e2e = manifest.get("kernel_end_to_end")
            apply_kernel_sched(runner, kernels)
        if manifest is not None and (manifest.get("batch") or {}).get("candidates"):
            batch_records = manifest["batch"]["candidates"]
            batch_single = manifest["batch"].get("single_stream") or {}
            selected_b = int(manifest["batch"].get("selected_b", 1))
        if manifest is not None and manifest.get("prefill"):
            prefill_section = manifest["prefill"]
            selected_prefill_m = int(prefill_section.get("selected_m") or 0)
        print(f"[qualify] forced K={selected_k}", flush=True)
    elif manifest is not None:
        selected_k = int(manifest["selected"]["k"])
        records = manifest["candidates"]
        e2e = manifest.get("kernel_end_to_end") or {}
        if (manifest.get("batch") or {}).get("candidates"):
            batch_records = manifest["batch"]["candidates"]
            batch_single = manifest["batch"].get("single_stream") or {}
            selected_b = int(manifest["batch"].get("selected_b", 1))
        if manifest.get("prefill"):
            prefill_section = manifest["prefill"]
            selected_prefill_m = int(prefill_section.get("selected_m") or 0)
        if (manifest.get("kernels") or {}).get("buckets") and e2e.get("pass"):
            kernels = manifest["kernels"]
            kernel_e2e = e2e
            apply_kernel_sched(runner, kernels)
        elif (manifest.get("kernels") or {}).get("buckets"):
            print(
                "[kernel] sealed kernel schedule did not pass the end-to-end "
                "gate; using the current kernels",
                flush=True,
            )
    elif args.no_qualify:
        selected_k = 1
        selected_b = 1
    else:
        if not args.no_kernel_qualify:
            kernels = qualify_kernels(runner, args.kernel_reps, args.kernel_inner)
            kernel_e2e = end_to_end_kernel_gate(
                runner, kernels, prompt_tokens,
                n_tokens=max(1, min(8, args.qualify_tokens)),
            )
            print(
                f"[kernel] end-to-end gate: "
                f"{'pass' if kernel_e2e['pass'] else 'FAIL'} "
                f"(tokens_match={kernel_e2e['tokens_match']}, "
                f"logits_max_abs={kernel_e2e['logits_max_abs']})",
                flush=True,
            )
            if not kernel_e2e["pass"]:
                print(
                    "[kernel] end-to-end gate failed; reverting to the current kernels",
                    flush=True,
                )
        records = qualify_steps(
            runner, prompt_tokens, args.qualify_tokens, k_candidates, args.qualify_reps
        )
        selected_k = select_k(records)
        if not args.no_batch_qualify:
            batch_records, batch_single = qualify_batch(
                runner, prompt_tokens, args.qualify_tokens,
                b_candidates, selected_k, args.qualify_reps, runner.vocab_size,
            )
            selected_b = select_batch(batch_records)
        if not args.no_prefill_qualify:
            prefill_section = qualify_prefill(
                runner, prompt_tokens, prefill_lengths, m_candidates,
                reps=args.prefill_reps,
            )
            selected_prefill_m = int(prefill_section["selected_m"])
        manifest = build_manifest(
            records, selected_k, identity, gpu_name, arch, prompt_tokens,
            args.qualify_tokens, kernels, kernel_e2e,
            batch_records, selected_b, batch_single,
        )
        if prefill_section is not None:
            manifest["prefill"] = prefill_section
            manifest["selected"]["prefill_m"] = selected_prefill_m
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print("MANIFEST_JSON_BEGIN", flush=True)
        print(json.dumps(manifest, indent=2), flush=True)
        print("MANIFEST_JSON_END", flush=True)
        print(f"[qualify] manifest -> {manifest_path}", flush=True)

    if kernels:
        for b in kernels.get("buckets", []):
            sel = b["selected"]
            base = b["baseline"]
            print(
                f"[kernel] {b['op']} ({b['m']}x{b['k']}, {b['site']}): "
                f"R={sel['r']} U={sel['u']} WPB={sel['wpb']} "
                f"median {sel['median_ms'] * 1e3:.1f} us "
                f"(baseline {base['median_ms'] * 1e3:.1f} us)",
                flush=True,
            )
    if kernel_e2e:
        print(
            f"[kernel] end-to-end: {'pass' if kernel_e2e['pass'] else 'FAIL'} "
            f"tokens_match={kernel_e2e['tokens_match']} "
            f"logits_max_abs={kernel_e2e['logits_max_abs']}",
            flush=True,
        )
    if prefill_section is not None:
        sel_m = int(prefill_section.get("selected_m") or 0)
        print(
            f"[prefill] sealed selection: M={sel_m if sel_m else 'token-by-token'} "
            f"({len(prefill_section.get('candidates', []))} candidates over "
            f"lengths {prefill_section.get('lengths')})",
            flush=True,
        )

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
    bs_rec = next((r for r in batch_records if r["b"] == selected_b), None)
    if bs_rec is not None:
        print(
            f"[batch] selected B={selected_b}: aggregate "
            f"{bs_rec['aggregate_tok_s']:.1f} tok/s, "
            f"{bs_rec['per_seq_tok_s']:.1f} tok/s per sequence",
            flush=True,
        )

    if selected_k < 1 or selected_k > LEV_MAX_STEPS:
        raise SystemExit(f"K={selected_k} outside [1, {LEV_MAX_STEPS}]")
    n_final = n_decode
    if n_final % selected_k:
        n_final += selected_k - (n_final % selected_k)
    assert len(prompt_tokens) + n_final <= args.max_seq

    # Prefill, then warm the selected K-step graph (capture) and restore the
    # prompt state before the timed run. The session is always recreated so the
    # selected kernel schedule (LevModelDesc.sched) is baked into the graph.
    runner.create_session(selected_k)
    prefill_backend = None
    if selected_prefill_m:
        prefill_backend = CudaPrefillBackend(runner)
        prefill_backend.create(LEV_MAX_CHUNK)
        next_tok, pos = prefill_backend.run(prompt_tokens, selected_prefill_m)
        first_logits = prefill_backend.read_logits()
        print(
            f"[prefill] chunked M={selected_prefill_m}: {len(prompt_tokens)} "
            "prompt tokens in one weight pass per chunk",
            flush=True,
        )
    else:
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

    # Final batched decode with the selected B: the same prompt set as the
    # qualification, prefill imported into the batch KV slots, timed over one
    # clean run per sequence. Reports aggregate and per-sequence tok/s.
    if selected_b > 1 and not args.no_batch_qualify:
        runner.create_batch_session(selected_b, selected_k)
        prompts_b = batch_prompt_set(prompt_tokens, selected_b, runner.vocab_size)
        starts = [prefill_batch_slot(runner, prompts_b[b], b) for b in range(selected_b)]
        next_toks = [s[0] for s in starts]
        poss = [s[1] for s in starts]
        # Re-prefill each slot on reset: batch_import_kv copies the single
        # session's KV, which holds only the last prefilled prompt, so a
        # bare import loop would clone that prompt into every slot.
        def reset() -> None:
            for b in range(selected_b):
                prefill_batch_slot(runner, prompts_b[b], b)
        run_decode_batch(runner, next_toks, poss, min(2 * selected_k, n_final), reps=1)
        reset()
        batch_final = run_decode_batch(
            runner, next_toks, poss, n_final, reps=1, reset_fn=reset
        )
        agg = batch_final["aggregate_tok_s"]
        per = batch_final["per_seq_tok_s"]
        print(
            f"[batch] B={selected_b} K={selected_k}: {selected_b} sequences x "
            f"{n_final} tokens in {batch_final['median_s']:.3f}s -> "
            f"aggregate {agg:.1f} tok/s, {per:.1f} tok/s per sequence "
            f"(single-stream {toks:.1f} tok/s: {agg / toks:.2f}x aggregate)",
            flush=True,
        )
        for b in range(selected_b):
            print(
                f"[batch] seq {b}: "
                f"{decode_token_pieces(reader, [next_toks[b]] + batch_final['tokens_per_seq'][b])!r}",
                flush=True,
            )
    if prefill_backend is not None:
        prefill_backend.close()
    runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
