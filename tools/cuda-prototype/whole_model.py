#!/usr/bin/env python3
"""Standalone whole-model CUDA decode driver for Leviathan (Qwen2.5-1.5B).

Uses `whole_model.cu` + `whole_model2.cu` + `whole_model3.cu` +
`whole_model4.cu` verbatim, split into whole_model_cuda.py +
whole_model_cuda2.py + whole_model_cuda3.py + whole_model_cuda4.py (all
fetched from GitHub when running as a single standalone file), so it runs on
Colab T4 via `colab exec -f tools/cuda-prototype/whole_model.py`.

  python3 tools/cuda-prototype/whole_model.py --selftest     # offline CPU check
  python3 tools/cuda-prototype/whole_model.py --decode-tokens 64   # Colab T4
  LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py --decode-tokens 64

The GPU run qualifies, in order: per-shape kernel candidates (bitwise gate),
K-step CUDA-Graph schedules (token-exact gate), batched decode B in {1,2,4,8}
(per-sequence gate) and chunked prefill M in {16,32,64} (prompt-end logits
gate), then decodes with the selected candidates and writes the manifest.
With `--quant q4_k_m` (or `LEV_QUANT=q4_k_m`) the Q4_K_M GGUF is loaded, Q4_K
tensors are bound natively through the cycle-5 `q4k_matvec` kernel (sealed
R=4), Q6_K/F16/F32 tensors keep the dequant->requant Q4_0 path, a Q4_K
`token_embd`/`output` takes the labeled `q4k_dequant_requant` fallback (its
embedding/lm_head kernels are lev-Q4_0-only), and batched decode / chunked
prefill fall back to the single-stream token-by-token path.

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
QUAL_SCHEMA = "lev-qualification-7"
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
Q4KM_HF_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
QUANT_FILES = {"q4_0": DEFAULT_HF_FILE, "q4_k_m": Q4KM_HF_FILE}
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
    from whole_model_cuda4 import CUDA_SRC_D
except ImportError:
    # Standalone single-file mode (e.g. Colab): fetch all split-out modules.
    _CUDA_SRC_URLS = (
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda2.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda3.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_cuda4.py",
    )
    _cuda_parts: List[str] = []
    for _url, _key in zip(
        _CUDA_SRC_URLS, ("CUDA_SRC_A", "CUDA_SRC_B", "CUDA_SRC_C", "CUDA_SRC_D")
    ):
        print(f"[cuda-src] fetching {_url}", flush=True)
        _cuda_ns: Dict[str, Any] = {"__name__": "whole_model_cuda"}
        exec(
            urllib.request.urlopen(_url, timeout=30).read().decode("utf-8"),
            _cuda_ns,
        )
        _cuda_parts.append(_cuda_ns[_key])
    CUDA_SRC_A, CUDA_SRC_B, CUDA_SRC_C, CUDA_SRC_D = _cuda_parts
CUDA_SRC = CUDA_SRC_A + CUDA_SRC_B + CUDA_SRC_C + CUDA_SRC_D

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
        build_manifest, compare_logits, decode_token_pieces, detect_sm_arch,
        download_gguf, gate_vs_reference, prefill, qualify_steps,
        run_decode_k, select_k, sha256_file,
    )
    from whole_model_prefill import (
        LEV_MAX_CHUNK, M_CANDIDATES, PREFILL_LENGTHS, PREFILL_OP,
        CudaPrefillBackend, bind_prefill_entry_points, prefill_selftest,
        qualify_prefill,
    )
    from whole_model_q4k import (
        Q4K_BLOCK_BYTES, Q4K_GGML_TYPE, Q4K_OP, Q4K_QK,
        add_q4k_args, bind_q4k_entry_points,
        dequant_gguf_q4_k, parse_q4k_args, q4k_block_bytes, q4k_parser_check,
        q4k_selftest,
        qualify_q4k, classify_weight_binding, q4km_logits_gate,
        q4km_model_weight_gate, q4km_token_stream_check,
        q4km_whole_model_section,
    )
except ImportError:
    for _url in (
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_common.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_prefill.py",
        "https://raw.githubusercontent.com/dhihm/leviathan/main/"
        "tools/cuda-prototype/whole_model_q4k.py",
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
GGML_TYPE_Q4_K = 12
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
        if self.ggml_type == GGML_TYPE_Q4_K:
            if n % 256 != 0:
                raise ValueError(f"Q4_K tensor {self.name} elements {n} not divisible by 256")
            return (n // 256) * 144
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
        if info.ggml_type == GGML_TYPE_Q4_K:
            # Q4_K is never requantized. The cycle-6 whole-model Q4_K_M path
            # binds the raw blocks through read_q4k_blocks()/q4k_matvec; this
            # helper only produces lev-Q4_0 (or Q6_K->Q4_0) weights.
            raise NotImplementedError(
                f"Tensor {name} is Q4_K (ggml_type=12); Q4_K is never "
                "requantized. Use read_q4k_blocks() for native whole-model "
                "binding (--quant q4_k_m), or a Q4_0 GGUF for the Q4_0 path. "
                "Only token_embd/output may use the labeled "
                "read_q4k_dequant_to_lev_q4 fallback (their kernels are "
                "lev-Q4_0-only)."
            )
        raise NotImplementedError(
            f"Tensor {name} has unsupported ggml_type={info.ggml_type}; "
            "use a Q4_0 or Q4_K_M GGUF (F32/F16/Q8_0/Q4_0/Q4_K/Q6_K "
            "supported; unsupported types fail loudly)."
        )

    def read_q4k_dequant_to_lev_q4(
        self, name: str, scales_f16: bool = True, chunk_rows: int = 2048
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Labeled fallback: Q4_K blocks dequantized and requantized to lev-Q4_0.

        Used only for `token_embd.weight` / `output.weight`, whose consumers
        (the embedding-lookup and lm_head kernels) are lev-Q4_0-only. The
        Q4_K matrix path stays native (`read_q4k_blocks`); this method is an
        accuracy approximation and the whole-model loader records it as a
        `q4k_dequant_requant` fallback binding.

        Returns (pw_u8[M, K//2], scales[M, K//32], M, K) in
        cuda-q4-g32-u4off8-v1, the same layout `read_q4_packed` returns.
        """
        info = self.tensors[name]
        if info.ggml_type != GGML_TYPE_Q4_K:
            raise ValueError(
                f"read_q4k_dequant_to_lev_q4({name}) expects ggml_type=12, "
                f"got {info.ggml_type}"
            )
        if len(info.dims) != 2:
            raise ValueError(
                f"Expected 2D Q4_K weight {name}, got dims={info.dims}"
            )
        k, m = int(info.dims[0]), int(info.dims[1])
        if k % Q4K_QK != 0:
            raise ValueError(
                f"Q4_K tensor {name} K={k} not divisible by {Q4K_QK}"
            )
        raw = self.read_tensor_bytes(name)
        expected = m * (k // Q4K_QK) * Q4K_BLOCK_BYTES
        if len(raw) != expected:
            raise ValueError(
                f"Q4_K tensor {name} has {len(raw)} bytes, expected {expected}"
            )
        pw, sc = repack_gguf_q4_k_to_lev_q4(
            raw, m, k, chunk_rows=chunk_rows, scales_f16=scales_f16
        )
        return pw, sc, m, k

    def read_q4k_blocks(self, name: str) -> Tuple[np.ndarray, int, int]:
        """Return raw GGML block_q4_K bytes as uint8[m*(k//256)*144], m, k.

        This is the native whole-model Q4_K_M binding (cycle 6): the bytes go
        to the device unchanged and the cycle-5 q4k_matvec kernel dequantizes
        them in-kernel. It never requantizes Q4_K; calling it on any other
        ggml type fails loudly.
        """
        info = self.tensors[name]
        if info.ggml_type != GGML_TYPE_Q4_K:
            raise ValueError(
                f"read_q4k_blocks({name}) expects ggml_type=12, got "
                f"{info.ggml_type}"
            )
        if len(info.dims) != 2:
            raise ValueError(f"Expected 2D Q4_K weight {name}, got dims={info.dims}")
        k, m = int(info.dims[0]), int(info.dims[1])
        if k % 256 != 0:
            raise ValueError(f"Q4_K tensor {name} K={k} not divisible by 256")
        raw = self.read_tensor_bytes(name)
        expected = m * (k // 256) * 144
        if len(raw) != expected:
            raise ValueError(
                f"Q4_K tensor {name} has {len(raw)} bytes, expected {expected}"
            )
        return np.frombuffer(raw, dtype=np.uint8).copy(), m, k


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


def repack_gguf_q4_k_to_lev_q4(
    raw: bytes | memoryview | np.ndarray,
    m: int,
    k: int,
    chunk_rows: int = 2048,
    scales_f16: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dequantize GGUF Q4_K in row chunks and repack to lev-Q4_0.

    This is the **labeled fallback** for Q4_K tensors whose consumers are
    lev-Q4_0-only (token_embd / lm_head): the Q4_K blocks are dequantized
    with the cycle-5 GGML host oracle and requantized to
    `cuda-q4-g32-u4off8-v1`. It is an approximation (Q4_0 cannot represent
    the Q4_K super-block scales/mins), never used for the native Q4_K weight
    matrices, and the binding is recorded in the manifest as a
    `q4k_dequant_requant` fallback.

    Row chunking bounds host memory: a Q4_K embedding is
    `vocab x hidden` blocks (about 131 MB raw, about 0.9 GB as fp32).
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K tensor K={k} not divisible by {Q4K_QK}")
    if m <= 0 or k <= 0:
        raise ValueError(f"Q4_K tensor has empty shape [{m}x{k}]")
    num_groups = k // 32
    bytes_per_row = (k // Q4K_QK) * Q4K_BLOCK_BYTES
    pw = np.empty((m, k // 2), dtype=np.uint8)
    sc = np.empty((m, num_groups), dtype=np.float16 if scales_f16 else np.float32)
    buf = (
        np.frombuffer(raw, dtype=np.uint8).reshape(-1)
        if isinstance(raw, (bytes, bytearray, memoryview))
        else np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    )
    expected = m * bytes_per_row
    if buf.size != expected:
        raise ValueError(
            f"Q4_K raw size {buf.size} != {m}x{k} = {expected} bytes"
        )
    chunk = max(1, int(chunk_rows))
    for r0 in range(0, m, chunk):
        r1 = min(r0 + chunk, m)
        w = dequant_gguf_q4_k(
            buf[r0 * bytes_per_row : r1 * bytes_per_row], r1 - r0, k
        )
        if not np.isfinite(w).all():
            raise ValueError(
                f"Q4_K tensor dequantized to non-finite values in rows "
                f"[{r0}, {r1}); refusing to bind it"
            )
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
        ("wq_q4k", ctypes.c_void_p),
        ("wk_q4k", ctypes.c_void_p),
        ("wv_q4k", ctypes.c_void_p),
        ("wo_q4k", ctypes.c_void_p),
        ("wgate_q4k", ctypes.c_void_p),
        ("wup_q4k", ctypes.c_void_p),
        ("wdown_q4k", ctypes.c_void_p),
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
        ("ffn_act", ctypes.c_void_p),
        ("q4k_mode", ctypes.c_int32),
        ("q4k_rows_per_warp", ctypes.c_int32),
        ("q4k_variant", ctypes.c_int32),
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
    # Cycle 5 Q4_K matvec entry points.
    bind_q4k_entry_points(lib)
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
        native_q4k: bool = True,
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
        self.native_q4k = bool(native_q4k)
        self.q4k_bindings: List[Tuple[str, int, int]] = []
        self.q4k_tensors: List[str] = []
        self.fallback_bindings: List[Tuple[str, int]] = []
        self.q4k_requant_bindings: List[Tuple[str, int, int]] = []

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

        # Cycle 6 follow-up: the Qwen Q4_K_M GGUF stores token_embd as Q4_K
        # (type 12), not Q6_K. The embedding-lookup and lm_head kernels are
        # lev-Q4_0-only, so a Q4_K embedding/lm_head takes the labeled
        # Q4_K dequant->lev-Q4_0 requant fallback (an approximation, recorded
        # in fallback_bindings/q4k_requant_bindings and in the manifest).
        # Q4_K weight matrices elsewhere keep the native q4k_matvec path.
        emb_pw, emb_sc, vocab_size, emb_k = self._read_embed_or_head(
            reader, "token_embd.weight"
        )
        assert emb_k == self.hidden_size
        self.vocab_size = vocab_size

        self.tok_emb_pw = self._upload(emb_pw)
        self.tok_emb_sc = self._upload(emb_sc)
        self.out_norm = self._upload(reader.read_f32_1d("output_norm.weight"))

        if "output.weight" in reader.tensors:
            lm_pw, lm_sc, lm_m, lm_k = self._read_embed_or_head(
                reader, "output.weight"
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
            lw.wq_q4k, lw.wq_pw, lw.wq_sc = self._upload_mat(
                reader, f"{p}.attn_q.weight",
                self.n_heads * self.head_dim, self.hidden_size
            )
            lw.bq = self._upload_opt_f32(reader, f"{p}.attn_q.bias")
            lw.wk_q4k, lw.wk_pw, lw.wk_sc = self._upload_mat(
                reader, f"{p}.attn_k.weight", self.n_kv_heads * self.head_dim, self.hidden_size
            )
            lw.bk = self._upload_opt_f32(reader, f"{p}.attn_k.bias")
            lw.wv_q4k, lw.wv_pw, lw.wv_sc = self._upload_mat(
                reader, f"{p}.attn_v.weight", self.n_kv_heads * self.head_dim, self.hidden_size
            )
            lw.bv = self._upload_opt_f32(reader, f"{p}.attn_v.bias")
            lw.wo_q4k, lw.wo_pw, lw.wo_sc = self._upload_mat(
                reader, f"{p}.attn_output.weight", self.hidden_size, self.n_heads * self.head_dim
            )
            lw.ffn_norm = self._upload(reader.read_f32_1d(f"{p}.ffn_norm.weight"))
            lw.wgate_q4k, lw.wgate_pw, lw.wgate_sc = self._upload_mat(
                reader, f"{p}.ffn_gate.weight", self.intermediate_size, self.hidden_size
            )
            lw.wup_q4k, lw.wup_pw, lw.wup_sc = self._upload_mat(
                reader, f"{p}.ffn_up.weight", self.intermediate_size, self.hidden_size
            )
            lw.wdown_q4k, lw.wdown_pw, lw.wdown_sc = self._upload_mat(
                reader, f"{p}.ffn_down.weight", self.hidden_size, self.intermediate_size
            )

        self.q4k_mode = 1 if self.q4k_bindings else 0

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
            ffn_act=self._malloc(self.intermediate_size * 4),
            q4k_mode=self.q4k_mode,
            q4k_rows_per_warp=4,
            q4k_variant=0,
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

    def _read_embed_or_head(
        self, reader: GGUFReader, name: str
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Read token_embd/output, with the labeled Q4_K requant fallback.

        The embedding-lookup and lm_head kernels consume lev-Q4_0 weights
        (`tok_emb_pw`/`tok_emb_sc`, `lm_head_pw`/`lm_head_sc`), so a Q4_K
        `token_embd.weight`/`output.weight` cannot use the native
        `q4k_matvec` path. It is dequantized with the cycle-5 GGML host
        oracle and requantized to lev-Q4_0. The binding is appended to
        `fallback_bindings` and `q4k_requant_bindings`, and the manifest
        labels it `q4k_dequant_requant` (an accuracy approximation, not a
        native Q4_K embedding/lm_head). Every other supported type keeps
        `read_q4_packed`; `read_q4_packed` itself still refuses Q4_K.
        """
        info = reader.tensors[name]
        if info.ggml_type == GGML_TYPE_Q4_K:
            pw, sc, m, k = reader.read_q4k_dequant_to_lev_q4(
                name, scales_f16=self.scales_f16
            )
            self.fallback_bindings.append((name, int(info.ggml_type)))
            self.q4k_requant_bindings.append((name, int(m), int(k)))
            print(
                f"[q4km] {name} is Q4_K; the embedding/lm_head kernels are "
                f"lev-Q4_0-only, so it takes the labeled Q4_K "
                f"dequant->lev-Q4_0 requant fallback (approximation, "
                f"[{m}x{k}])",
                flush=True,
            )
            return pw, sc, m, k
        return reader.read_q4_packed(name, scales_f16=self.scales_f16)

    def _upload_mat(
        self, reader: GGUFReader, name: str, m: int, k: int
    ) -> Tuple[int, int, int]:
        """Bind one 2D weight: native Q4_K blocks or the Q4_0/Q6_K path.

        Returns (native_q4k_ptr, q4_pw_ptr, q4_sc_ptr). Exactly one path is
        active: Q4_K goes to the cycle-5 q4k_matvec kernel as raw blocks and
        is never requantized; every other supported type keeps the existing
        lev-Q4_0 (or Q6_K->Q4_0) binding. A Q4_K tensor with native binding
        disabled fails loudly.
        """
        info = reader.tensors[name]
        binding = classify_weight_binding(info)
        if binding == "unsupported":
            raise NotImplementedError(
                f"Weight {name} has unsupported ggml_type={info.ggml_type}; "
                "the whole-model loader refuses it instead of silently "
                "requantizing."
            )
        if binding == "q4k_native":
            if not self.native_q4k:
                raise NotImplementedError(
                    f"Tensor {name} is Q4_K and native_q4k=False; the Q4_K_M "
                    "reference-requant path is not implemented (it would "
                    "silently requantize Q4_K)."
                )
            raw, rm, rk = reader.read_q4k_blocks(name)
            if (rm, rk) != (int(m), int(k)):
                raise ValueError(
                    f"Q4_K tensor {name} is [{rm}x{rk}], expected [{m}x{k}]"
                )
            self.q4k_bindings.append((name, int(m), int(k)))
            self.q4k_tensors.append(name)
            return self._upload(raw), 0, 0
        pw, sc, rm, rk = reader.read_q4_packed(name, scales_f16=self.scales_f16)
        if (rm, rk) != (int(m), int(k)):
            raise ValueError(
                f"Weight {name} is [{rm}x{rk}], expected [{m}x{k}]"
            )
        self.fallback_bindings.append((name, int(info.ggml_type)))
        return 0, self._upload(pw), self._upload(sc)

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

    Cycle 6: a native Q4_K weight is bound as raw ``block_q4_K`` bytes and has
    no lev-Q4_0 packed pointers (ctypes reads the null ``c_void_p`` as
    ``None``). The per-shape candidates here are lev-Q4_0-only, so a native
    site is skipped and recorded under ``skipped`` instead of dereferencing a
    null pointer; the cycle-5 ``q4k_matvec`` qualification covers that path.
    A Q6_K/F16/F32 fallback site still has packed pointers and is qualified.
    """
    lib = runner.lib
    f16 = 1 if runner.scales_f16 else 0
    D = runner.hidden_size
    I = runner.intermediate_size
    q_dim = runner.n_heads * runner.head_dim
    lw = runner.layers_arr[0]
    buckets: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    matvec_sites = [
        ("attn_output", getattr(lw, "wo_q4k", None), lw.wo_pw, lw.wo_sc, D, q_dim),
        ("ffn_down", getattr(lw, "wdown_q4k", None), lw.wdown_pw, lw.wdown_sc, D, I),
    ]
    for site, q4k_ptr, pw, sc, m, k in matvec_sites:
        if q4k_ptr is not None and int(q4k_ptr) != 0:
            skipped.append(
                {
                    "op": "q4_matvec",
                    "site": site,
                    "m": m,
                    "k": k,
                    "reason": (
                        "native Q4_K weight has no lev-Q4_0 packed pointers; "
                        "handled by the q4k_matvec path"
                    ),
                }
            )
            print(
                f"[kernel] q4_matvec {m}x{k} ({site}): skipped "
                "(native Q4_K weight; no lev-Q4_0 packed pointers)",
                flush=True,
            )
            continue
        pw = int(pw or 0)
        sc = int(sc or 0)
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

    def kernel_section() -> Dict[str, Any]:
        return {
            "schema": "lev-kernel-candidates-1",
            "candidate_set": kernel_set_spec(),
            "candidate_set_sha256": kernel_set_sha256(),
            "gate": {
                "oracle": "current kernel on the same device buffers",
                "pass_rule": "bitwise-identical output buffers (float fallback tolerance stated below)",
                "float_tolerance": MATVEC_REL_TOL,
            },
            "measurement": {
                "reps": reps,
                "inner_launches": inner,
                "unit": "ms/launch",
            },
            "buckets": buckets,
            "skipped": skipped,
        }

    # A fused gate/up candidate is lev-Q4_0-only and is dispatched only when
    # the whole MLP is on the Q4_0 path (no native gate/up/down weight). If
    # any of them is native Q4_K there are no packed pointers to feed the
    # candidate, and lev_launch_q4k_matvec handles the MLP instead.
    gate_up_native = any(
        getattr(lw, name, None) is not None
        and int(getattr(lw, name)) != 0
        for name in ("wgate_q4k", "wup_q4k", "wdown_q4k")
    )
    if gate_up_native:
        skipped.append(
            {
                "op": "q4_gate_up_swiglu",
                "site": "ffn_gate_up",
                "m": I,
                "k": D,
                "reason": (
                    "native Q4_K gate/up/down weight has no lev-Q4_0 packed "
                    "pointers; the fused gate/up candidate is not on the "
                    "active path"
                ),
            }
        )
        print(
            f"[kernel] q4_gate_up_swiglu {I}x{D}: skipped "
            "(native Q4_K gate/up weight; no lev-Q4_0 packed pointers)",
            flush=True,
        )
        return kernel_section()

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

    return kernel_section()


def apply_kernel_sched(runner: CudaModelRunner, kernels: Dict[str, Any]) -> None:
    """Copy the selected per-shape candidates into LevModelDesc.sched.

    Sites absent from ``buckets`` (cycle 6: native Q4_K weights, which have no
    lev-Q4_0 packed pointers) keep the baseline schedule ``-1``. The per-shape
    candidates are lev-Q4_0-only and are never applied to a native Q4_K site.
    """
    by_site = {b["site"]: b["selected"] for b in kernels.get("buckets", [])}
    reset_kernel_sched(runner)
    if "attn_output" in by_site:
        wo = by_site["attn_output"]
        runner.desc.sched.matvec_wo_cand = int(wo["id"])
        runner.desc.sched.matvec_wo_wpb = int(wo.get("wpb", 0))
    if "ffn_down" in by_site:
        down = by_site["ffn_down"]
        runner.desc.sched.matvec_down_cand = int(down["id"])
        runner.desc.sched.matvec_down_wpb = int(down.get("wpb", 0))
    if "ffn_gate_up" in by_site:
        gu = by_site["ffn_gate_up"]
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

    Cycle 6: when every per-shape site is a native Q4_K weight there is no
    lev-Q4_0 schedule to gate; the baseline schedule is left in place and the
    gate reports that it was skipped (not passed on device evidence).
    """
    if not kernels.get("buckets"):
        reset_kernel_sched(runner)
        runner.create_session(1)
        return {
            "pass": True,
            "tokens_match": True,
            "logits_max_abs": 0.0,
            "schedule_applied": False,
            "skipped": "native Q4_K weights: no per-shape lev-Q4_0 buckets",
        }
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
            "quant" not in model
            or model.get("quant") == identity["model"].get("quant")
        )
        and (
            "kernel_set" not in identity
            or kernel_set.get("sha256") == identity["kernel_set"]["sha256"]
        )
    )

# ---------------------------------------------------------------------------
# Offline CPU self-test
# ---------------------------------------------------------------------------
def run_selftest() -> int:
    """Delegate to whole_model_selftest.py (keeps this file under 120 KB).

    In standalone single-file mode the module is fetched and executed in this
    namespace, exactly like the other split-out modules.
    """
    try:
        from whole_model_selftest import run_selftest as _run
    except ImportError:
        _url = (
            "https://raw.githubusercontent.com/dhihm/leviathan/main/"
            "tools/cuda-prototype/whole_model_selftest.py"
        )
        print(f"[selftest-src] fetching {_url}", flush=True)
        exec(urllib.request.urlopen(_url, timeout=30).read().decode("utf-8"), globals())
        _run = globals()["run_selftest"]
    return _run()


# ---------------------------------------------------------------------------
# Main GPU driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Leviathan CUDA whole-model decode prototype")
    ap.add_argument("--selftest", action="store_true", help="Run offline CPU self-test")
    ap.add_argument("--gguf", type=str, default=None, help="Path to local Q4_0/Q4_K_M GGUF file")
    ap.add_argument("--repo", type=str, default=DEFAULT_HF_REPO, help="HF repo for GGUF download")
    ap.add_argument("--file", type=str, default=None, help="GGUF filename in HF repo")
    ap.add_argument(
        "--quant", type=str,
        default=os.environ.get("LEV_QUANT", "q4_0"),
        choices=("q4_0", "q4_k_m"),
        help=(
            "Model quant for the default HF file (default q4_0; q4_k_m "
            "binds Q4_K natively, with a labeled dequant->lev-Q4_0 fallback "
            "for a Q4_K token_embd/output)"
        ),
    )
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
    add_q4k_args(ap)
    args = ap.parse_known_args()[0]
    quant = str(args.quant).lower()
    if args.file is None:
        args.file = QUANT_FILES[quant]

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
    q4k_shapes, q4k_r_candidates = parse_q4k_args(args)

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
    if not args.no_prefill_qualify and quant != "q4_k_m":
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
    if runner.q4k_mode and quant != "q4_k_m":
        print(
            "[quant] Q4_K tensors detected in the GGUF; recording "
            "quant=q4_k_m for this run",
            flush=True,
        )
        quant = "q4_k_m"
    if not runner.q4k_mode and quant == "q4_k_m":
        raise SystemExit(
            "--quant q4_k_m was selected but the GGUF has no Q4_K tensors; "
            "refusing to mislabel a non-Q4_K_M run"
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
            "quant": quant,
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
            kernels_loaded = loaded.get("kernels") or {}
            has_kernel_buckets = bool(kernels_loaded.get("buckets"))
            # Cycle 6: a native-Q4_K model may legitimately have no per-shape
            # lev-Q4_0 buckets, only skipped sites. Such a manifest is still
            # reusable for the same model/quant/kernel set.
            has_kernel_skips = bool(kernels_loaded.get("skipped"))
            has_batch = bool((loaded.get("batch") or {}).get("candidates"))
            # Q4_K_M: batched decode is Q4_0-only and is skipped, so its
            # manifest legitimately has no batch candidates.
            allow_no_batch = args.no_batch_qualify or runner.q4k_mode
            if manifest_identity_matches(loaded, identity) and (
                args.no_kernel_qualify or has_kernel_buckets or has_kernel_skips
            ) and (allow_no_batch or has_batch):
                manifest = loaded
                print(
                    f"[qualify] reusing manifest {manifest_path} "
                    f"(selected K={manifest['selected']['k']}, "
                    f"selected B={manifest['selected'].get('b', 1)}, "
                    f"{len(kernels_loaded.get('buckets', []))} kernel buckets, "
                    f"{len((manifest.get('batch') or {}).get('candidates', []))} batch candidates)",
                    flush=True,
                )
            else:
                print("[qualify] existing manifest is stale; requalifying", flush=True)
        except Exception as exc:
            print(f"[qualify] could not read manifest ({exc}); requalifying", flush=True)

    prefill_section: Optional[Dict[str, Any]] = None
    selected_prefill_m = 0
    q4k_section: Optional[Dict[str, Any]] = None
    q4km_section: Optional[Dict[str, Any]] = None
    q4km_weight_gate_result: Optional[Dict[str, Any]] = None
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
        if manifest is not None and manifest.get("q4k"):
            q4k_section = manifest["q4k"]
        q4km_section = (manifest or {}).get("q4k_whole_model")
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
        if manifest.get("q4k"):
            q4k_section = manifest["q4k"]
        q4km_section = manifest.get("q4k_whole_model")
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
            if kernels.get("buckets"):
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
                        "[kernel] end-to-end gate failed; reverting to the "
                        "current kernels",
                        flush=True,
                    )
            else:
                print(
                    "[kernel] end-to-end gate skipped: no per-shape "
                    "lev-Q4_0 buckets (all sites are native Q4_K; "
                    "q4k_matvec is qualified separately)",
                    flush=True,
                )
        records = qualify_steps(
            runner, prompt_tokens, args.qualify_tokens, k_candidates, args.qualify_reps
        )
        selected_k = select_k(records)
        if not args.no_batch_qualify and not runner.q4k_mode:
            batch_records, batch_single = qualify_batch(
                runner, prompt_tokens, args.qualify_tokens,
                b_candidates, selected_k, args.qualify_reps, runner.vocab_size,
            )
            selected_b = select_batch(batch_records)
        elif runner.q4k_mode:
            print(
                "[batch] skipped: Q4_K_M whole-model batched decode is "
                "Q4_0-only; using the single-stream session",
                flush=True,
            )
        if not args.no_prefill_qualify and not runner.q4k_mode:
            prefill_section = qualify_prefill(
                runner, prompt_tokens, prefill_lengths, m_candidates,
                reps=args.prefill_reps,
            )
            selected_prefill_m = int(prefill_section["selected_m"])
        elif runner.q4k_mode:
            print(
                "[prefill] skipped: Q4_K_M chunked prefill is Q4_0-only; "
                "using token-by-token decode-path prefill",
                flush=True,
            )
        if not args.no_q4k_qualify:
            q4k_section = qualify_q4k(
                runner, q4k_shapes, q4k_r_candidates, reps=args.q4k_reps
            )
        if runner.q4k_mode:
            _q4k_sel_variant = str(
                (q4k_section or {}).get("selected_variant") or "fp32"
            )
            runner.desc.q4k_variant = 1 if _q4k_sel_variant == "dp4a" else 0
            runner.desc.q4k_rows_per_warp = int(
                (q4k_section or {}).get("selected_r") or 4
            )
            q4km_weight_gate_result = q4km_model_weight_gate(
                runner, runner.desc.q4k_rows_per_warp,
                variant=_q4k_sel_variant,
            )
            q4km_section = q4km_whole_model_section(
                runner, quant, q4k_section,
                weight_gate=q4km_weight_gate_result,
            )
        manifest = build_manifest(
            records, selected_k, identity, gpu_name, arch, prompt_tokens,
            args.qualify_tokens, kernels, kernel_e2e,
            batch_records, selected_b, batch_single,
            q4k=q4k_section,
        )
        if q4km_section is not None:
            manifest["q4k_whole_model"] = q4km_section
            manifest["selected"]["q4km_r"] = q4km_section.get("sealed_r")
            manifest["selected"]["q4km_variant"] = q4km_section.get(
                "sealed_variant"
            )
            manifest["selected"]["quant"] = q4km_section.get("quant")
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
        for b in kernels.get("skipped", []):
            print(
                f"[kernel] {b['op']} ({b['m']}x{b['k']}, {b['site']}): "
                f"skipped ({b['reason']})",
                flush=True,
            )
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
    if q4k_section is not None:
        sel_r = int(q4k_section.get("selected_r") or 0)
        sel_v = str(q4k_section.get("selected_variant") or "fp32")
        print(
            f"[q4k] sealed selection: variant={sel_v} "
            f"R={sel_r if sel_r else 'none'} "
            f"({len(q4k_section.get('candidates', []))} candidates over "
            f"{len(q4k_section.get('shapes', []))} shapes; op-level only; "
            "whole-model Q4_K_M is recorded in q4k_whole_model)",
            flush=True,
        )

    if runner.q4k_mode:
        _q4k_sel_variant = str(
            (q4k_section or {}).get("selected_variant") or "fp32"
        )
        if q4km_section is None or not (
            q4km_section.get("weight_gate") or {}
        ).get("pass"):
            runner.desc.q4k_variant = (
                1 if _q4k_sel_variant == "dp4a" else 0
            )
            runner.desc.q4k_rows_per_warp = int(
                (q4k_section or {}).get("selected_r") or 4
            )
            if q4km_weight_gate_result is None:
                q4km_weight_gate_result = q4km_model_weight_gate(
                    runner, runner.desc.q4k_rows_per_warp,
                    variant=_q4k_sel_variant,
                )
            q4km_section = q4km_whole_model_section(
                runner, quant, q4k_section,
                weight_gate=q4km_weight_gate_result,
            )
        else:
            runner.desc.q4k_variant = (
                1 if q4km_section.get("sealed_variant") == "dp4a" else 0
            )
            runner.desc.q4k_rows_per_warp = int(
                q4km_section.get("sealed_r") or 4
            )
        fb = q4km_section.get("tensors", {}).get("fallback", {})
        print(
            f"[q4km] whole-model binding: {len(runner.q4k_bindings)} native "
            f"Q4_K tensors, sealed variant="
            f"{q4km_section.get('sealed_variant')} "
            f"R={runner.desc.q4k_rows_per_warp}, fallback={fb}",
            flush=True,
        )
        _rq = q4km_section.get("tensors", {}).get("q4k_dequant_requant") or []
        if _rq:
            print(
                "[q4km] labeled fallback: Q4_K token_embd/output "
                "dequant->lev-Q4_0 requant "
                + ", ".join(
                    f"{r['name']} [{r['m']}x{r['k']}]" for r in _rq
                )
                + " (approximation; not native Q4_K)",
                flush=True,
            )
        if (
            str((q4k_section or {}).get("selected_variant") or "fp32") != "fp32"
            or int((q4k_section or {}).get("selected_r") or 4) != 4
        ):
            print(
                "[q4km] note: the current q4k qualification selected "
                f"variant={q4k_section.get('selected_variant')} "
                f"R={q4k_section.get('selected_r')}; the cycle-5 T4 sealed "
                "selection was fp32 R=4. The whole-model binding uses the "
                "current selection; this is a requalification, not the "
                "cycle-5 seal.",
                flush=True,
            )
        if q4km_weight_gate_result is not None:
            print(
                f"[q4km] real-weight q4k_matvec gate: "
                f"{'pass' if q4km_weight_gate_result['pass'] else 'FAIL'} "
                f"({len(q4km_weight_gate_result['records'])} shapes)",
                flush=True,
            )
            if not q4km_weight_gate_result["pass"]:
                if manifest is None:
                    manifest = {
                        "schema": QUAL_SCHEMA,
                        "model": identity["model"],
                        "source": identity["source"],
                        "device": identity["device"],
                    }
                manifest["q4k_whole_model"] = q4km_section
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                raise SystemExit(
                    "[q4km] real-weight q4k_matvec gate FAILED; "
                    "refusing to time the Q4_K_M path"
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
    ref_logits: Optional[np.ndarray] = None
    if args.ref_logits:
        ref_logits = np.load(args.ref_logits)
        metrics = compare_logits(first_logits, ref_logits)
        print(f"[parity vs {args.ref_logits}] {json.dumps(metrics)}", flush=True)
    elif args.hf_ref:
        try:
            import torch
            from transformers import AutoModelForCausalLM

            hf_model = AutoModelForCausalLM.from_pretrained(args.hf_ref, torch_dtype=torch.float16).eval()
            with torch.no_grad():
                inp = torch.tensor([prompt_tokens], dtype=torch.long)
                ref_logits = hf_model(inp).logits[0, -1].float().numpy()
            metrics = compare_logits(first_logits, ref_logits)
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
    if runner.q4k_mode:
        print(
            f"[bench] {n_final} tokens in {elapsed:.3f}s -> {toks:.1f} tok/s "
            "(Q4_K_M; llama.cpp Q4_K_M is not measured in this run)",
            flush=True,
        )
    else:
        print(
            f"[bench] {n_final} tokens in {elapsed:.3f}s -> {toks:.1f} tok/s "
            f"(vs llama.cpp {LLAMA_CPP_BASELINE_TOKS} tok/s: {ratio:.2f}x)",
            flush=True,
        )

    # Cycle 6 Q4_K_M correctness gates. The token gate proves the greedy
    # stream is well-formed (in-vocab, non-degenerate, decodable); it does
    # not prove the answer is correct. The optional logits gate compares the
    # prompt-end logits against an external stated reference (for example
    # llama.cpp Q4_K_M on the same prompt) with a stated tolerance.
    if runner.q4k_mode:
        text = decode_token_pieces(reader, generated)
        token_gate = q4km_token_stream_check(generated, runner.vocab_size, text)
        logits_gate: Optional[Dict[str, Any]] = None
        if ref_logits is not None:
            logits_gate = q4km_logits_gate(first_logits, ref_logits)
        if q4km_section is None:
            q4km_section = q4km_whole_model_section(runner, quant, q4k_section)
        q4km_section["token_gate"] = token_gate
        q4km_section["logits_gate"] = logits_gate or {}
        if not token_gate["pass"]:
            q4km_section["status"] = "T4 measurement recorded; token gate FAILED"
        elif logits_gate is not None and not logits_gate["pass"]:
            q4km_section["status"] = "T4 measurement recorded; logits gate FAILED"
        elif logits_gate is None:
            q4km_section["status"] = (
                "T4 measurement recorded; token gate passed; "
                "optional logits gate skipped"
            )
        else:
            q4km_section["status"] = (
                "T4 measurement recorded; token and logits gates passed"
            )
        if manifest is None:
            manifest = {
                "schema": QUAL_SCHEMA,
                "model": identity["model"],
                "source": identity["source"],
                "device": identity["device"],
            }
        manifest["q4k_whole_model"] = q4km_section
        manifest.setdefault("selected", {})["q4km_r"] = q4km_section.get("sealed_r")
        manifest.setdefault("selected", {})["q4km_variant"] = (
            q4km_section.get("sealed_variant")
        )
        manifest["selected"]["quant"] = q4km_section.get("quant")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(
            f"[q4km] token-stream sanity: "
            f"{'pass' if token_gate['pass'] else 'FAIL'} "
            f"(tokens={token_gate['n_tokens']}, "
            f"distinct={token_gate['distinct_tokens']}, "
            f"printable={token_gate['printable_chars']})",
            flush=True,
        )
        if logits_gate is not None:
            print(
                f"[q4km] logits gate vs reference: "
                f"{'pass' if logits_gate['pass'] else 'FAIL'} "
                f"(top1={logits_gate['top1_match']}, "
                f"cos={logits_gate['cosine_sim']:.6f}, "
                f"max_abs={logits_gate['max_abs_diff']:.6g})",
                flush=True,
            )
        print("Q4KM_JSON_BEGIN", flush=True)
        print(json.dumps(q4km_section, indent=2), flush=True)
        print("Q4KM_JSON_END", flush=True)
        if not token_gate["pass"]:
            raise SystemExit(
                "[q4km] token-stream sanity gate FAILED; the Q4_K_M decode "
                "is not sane and the measurement must not be used"
            )
        if logits_gate is not None and not logits_gate["pass"]:
            raise SystemExit(
                "[q4km] stated-tolerance logits gate FAILED; the Q4_K_M "
                "measurement must not be used"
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
