"""Q4_K matvec qualification helpers (cycle 5, backlog #5, slice 1).

Split out of whole_model.py so each file stays small enough to push through
the GitHub API. whole_model.py imports this module in repository mode; in
standalone single-file mode it fetches this file and executes it in its own
namespace.

Scope: the cycle-5 Q4_K **weight-side** kernel (slice 1) plus the cycle-6
whole-model Q4_K_M binding helpers (slice 2). The host oracle is an exact
implementation of the GGML ``block_q4_K`` dequantization algorithm, and the
CUDA ``q4k_matvec`` candidates are gated against it. The whole-model loader
lives in whole_model.py; this module provides the raw-block reader checks, the
binding classifier, the gates and the manifest section.

GGML block_q4_K layout (144 bytes per 256 weights):
  [0:2]   d      fp16 super-block scale
  [2:4]   dmin   fp16 super-block min scale
  [4:16]  12 packed bytes: 8 x 6-bit scales + 8 x 6-bit mins (get_scale_min_k4)
  [16:144] 128 nibble bytes

Nibble order (the GGML reference order): for each pair of 32-weight
sub-blocks (elements j..j+31 and j+32..j+63, j in {0,64,128,192}), byte l
holds element j+l in the LOW nibble and element j+32+l in the HIGH nibble.

  w[j*32 + l] = d * scale[j] * q[j][l] - dmin * min[j]
"""

from __future__ import annotations

import ctypes
import math
import os
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _q4k_env_ints(name: str, default: str) -> Tuple[int, ...]:
    raw = os.environ.get(name, default)
    return tuple(int(x) for x in raw.split(",") if x.strip())


def _q4k_env_shapes(name: str, default: str) -> Tuple[Tuple[int, int], ...]:
    raw = os.environ.get(name, default)
    out: List[Tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        m_s, k_s = item.lower().split("x")
        out.append((int(m_s), int(k_s)))
    return tuple(out)


# Cycle 5 bounded candidate set (AUTONOMOUS_LOOP backlog #5, slice 1), extended
# in cycle 7 with the int8 dp4a variant.
#
# Variant "fp32": the sealed cycle-5 kernel; R is fixed at the sealed 4.
# Variant "dp4a": the cycle-7 int8 activation-quantized kernel; R = rows per
# warp in {2, 4, 8} (default candidates; 8 is compiled).
Q4K_OP = "q4k_matvec"
Q4K_GGML_TYPE = 12
Q4K_QK = 256
Q4K_BLOCK_BYTES = 144
Q4K_MAX_R = 8
Q4K_FP32_VARIANT = "fp32"
Q4K_DP4A_VARIANT = "dp4a"
Q4K_VARIANTS = (Q4K_FP32_VARIANT, Q4K_DP4A_VARIANT)
Q4K_FP32_R = 4  # sealed cycle-5 fp32 selection
Q4K_DP4A_R_CANDIDATES = _q4k_env_ints("LEV_Q4K_DP4A_R_CANDIDATES", "2,4,8")
# Backward-compatible alias: the CLI knob --q4k-r-candidates selects the dp4a
# R set; the sealed fp32 R=4 baseline is always included.
Q4K_R_CANDIDATES = Q4K_DP4A_R_CANDIDATES
Q4K_SHAPES = _q4k_env_shapes(
    "LEV_Q4K_SHAPES", "1536x1536,256x1536,8960x1536,1536x8960"
)
Q4K_GATE_RTOL = 1e-4
Q4K_GATE_ATOL = 1e-4


# ---------------------------------------------------------------------------
# GGML Q4_K reference dequantization (host oracle)
# ---------------------------------------------------------------------------
def _get_scale_min_k4(j: int, q: Sequence[int]) -> Tuple[int, int]:
    """GGML get_scale_min_k4, byte-for-byte (q is the 12-byte scale array)."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (
        (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    )


def _q4k_bytes(raw) -> np.ndarray:
    """Return a flat contiguous uint8 view of bytes / memoryview / ndarray."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)


def dequant_gguf_q4_k(
    raw: bytes | memoryview | np.ndarray, m: int, k: int
) -> np.ndarray:
    """Vectorized GGML Q4_K dequantization to float32[M, K].

    This is the host oracle: the arithmetic (fp32 d*scale, fp32 d*min, then
    ``d1*q - m1``) follows the GGML reference algorithm exactly.
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
    blocks_per_row = k // Q4K_QK
    n_blocks = m * blocks_per_row
    buf = _q4k_bytes(raw)
    if buf.size != n_blocks * Q4K_BLOCK_BYTES:
        raise ValueError(
            f"Q4_K raw size {buf.size} != {n_blocks} blocks x {Q4K_BLOCK_BYTES} B"
        )
    blocks = buf.reshape(n_blocks, Q4K_BLOCK_BYTES)
    d = (
        np.ascontiguousarray(blocks[:, 0:2])
        .view(np.float16)
        .astype(np.float32)
        .reshape(n_blocks)
    )
    dmin = (
        np.ascontiguousarray(blocks[:, 2:4])
        .view(np.float16)
        .astype(np.float32)
        .reshape(n_blocks)
    )
    sb = blocks[:, 4:16]
    scales = np.empty((n_blocks, 8), dtype=np.uint8)
    mins = np.empty((n_blocks, 8), dtype=np.uint8)
    scales[:, 0:4] = sb[:, 0:4] & np.uint8(63)
    mins[:, 0:4] = sb[:, 4:8] & np.uint8(63)
    scales[:, 4:8] = (sb[:, 8:12] & np.uint8(0x0F)) | (
        (sb[:, 0:4] >> np.uint8(6)) << np.uint8(4)
    )
    mins[:, 4:8] = (sb[:, 8:12] >> np.uint8(4)) | (
        (sb[:, 4:8] >> np.uint8(6)) << np.uint8(4)
    )
    qs = blocks[:, 16:144].reshape(n_blocks, 4, 32)
    q = np.empty((n_blocks, 8, 32), dtype=np.float32)
    q[:, 0::2, :] = qs & np.uint8(0x0F)
    q[:, 1::2, :] = qs >> np.uint8(4)
    w = (
        (d[:, None, None] * scales[:, :, None].astype(np.float32)) * q
        - (dmin[:, None, None] * mins[:, :, None].astype(np.float32))
    )
    return np.ascontiguousarray(w.reshape(m, k), dtype=np.float32)


def dequant_gguf_q4_k_scalar(raw, m: int, k: int) -> np.ndarray:
    """Independent pure-Python GGML dequantize_row_q4_K reference.

    Deliberately written as the literal GGML loop (64-element pair, low/high
    nibble, q += 32) rather than as vectorized numpy, so the two
    implementations must agree bitwise.
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
    buf = _q4k_bytes(raw)
    blocks_per_row = k // Q4K_QK
    out = np.empty((m, k), dtype=np.float32)
    for row in range(m):
        for sbi in range(blocks_per_row):
            base = (row * blocks_per_row + sbi) * Q4K_BLOCK_BYTES
            d = np.float32(np.frombuffer(buf, dtype="<f2", count=1, offset=base)[0])
            dmin = np.float32(
                np.frombuffer(buf, dtype="<f2", count=1, offset=base + 2)[0]
            )
            sc_arr = buf[base + 4 : base + 16]
            qoff = base + 16
            isub = 0
            for j in range(0, Q4K_QK, 64):
                sc, mn = _get_scale_min_k4(isub, sc_arr)
                d1 = np.float32(d * np.float32(sc))
                m1 = np.float32(dmin * np.float32(mn))
                sc, mn = _get_scale_min_k4(isub + 1, sc_arr)
                d2 = np.float32(d * np.float32(sc))
                m2 = np.float32(dmin * np.float32(mn))
                for l in range(32):
                    b = int(buf[qoff + l])
                    out[row, sbi * Q4K_QK + j + l] = np.float32(
                        d1 * np.float32(b & 0x0F) - m1
                    )
                    out[row, sbi * Q4K_QK + j + 32 + l] = np.float32(
                        d2 * np.float32((b >> 4) & 0x0F) - m2
                    )
                qoff += 32
                isub += 2
    return out


# ---------------------------------------------------------------------------
# Block construction helpers (selftest vectors + synthetic qualification weights)
# ---------------------------------------------------------------------------
def q4k_pack_scales(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """Pack 8 x 6-bit scales + 8 x 6-bit mins into the 12-byte GGML layout."""
    scales = np.asarray(scales, dtype=np.uint8)
    mins = np.asarray(mins, dtype=np.uint8)
    if scales.shape != mins.shape or scales.shape[-1] != 8:
        raise ValueError(f"expected (..., 8) scales/mins, got {scales.shape}")
    if np.any(scales > 63) or np.any(mins > 63):
        raise ValueError("Q4_K scales/mins must fit in 6 bits")
    q = np.zeros(scales.shape[:-1] + (12,), dtype=np.uint8)
    q[..., 0:4] = (scales[..., 0:4] & np.uint8(63)) | (
        (scales[..., 4:8] >> np.uint8(4)) << np.uint8(6)
    )
    q[..., 4:8] = (mins[..., 0:4] & np.uint8(63)) | (
        (mins[..., 4:8] >> np.uint8(4)) << np.uint8(6)
    )
    q[..., 8:12] = (scales[..., 4:8] & np.uint8(0x0F)) | (
        (mins[..., 4:8] & np.uint8(0x0F)) << np.uint8(4)
    )
    return q


def q4k_unpack_scales(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of q4k_pack_scales (selftest round-trip check)."""
    q = np.asarray(q, dtype=np.uint8)
    scales = np.empty(q.shape[:-1] + (8,), dtype=np.uint8)
    mins = np.empty_like(scales)
    scales[..., 0:4] = q[..., 0:4] & np.uint8(63)
    mins[..., 0:4] = q[..., 4:8] & np.uint8(63)
    scales[..., 4:8] = (q[..., 8:12] & np.uint8(0x0F)) | (
        (q[..., 0:4] >> np.uint8(6)) << np.uint8(4)
    )
    mins[..., 4:8] = (q[..., 8:12] >> np.uint8(4)) | (
        (q[..., 4:8] >> np.uint8(6)) << np.uint8(4)
    )
    return scales, mins


def q4k_block_bytes(
    d: np.ndarray,
    dmin: np.ndarray,
    scales: np.ndarray,
    mins: np.ndarray,
    quants: np.ndarray,
) -> np.ndarray:
    """Build GGML block_q4_K bytes [n_blocks, 144].

    quants is [n_blocks, 8, 32] with values in 0..15, one row per 32-weight
    subgroup. The nibble interleave (low = even subgroup, high = odd subgroup
    of each 64-element pair) is the GGML layout.
    """
    d = np.asarray(d, dtype=np.float16).reshape(-1, 1)
    dmin = np.asarray(dmin, dtype=np.float16).reshape(-1, 1)
    scales = np.asarray(scales, dtype=np.uint8).reshape(-1, 8)
    mins = np.asarray(mins, dtype=np.uint8).reshape(-1, 8)
    quants = np.asarray(quants, dtype=np.uint8).reshape(-1, 8, 32)
    n_blocks = d.shape[0]
    if not (dmin.shape[0] == scales.shape[0] == mins.shape[0] == quants.shape[0] == n_blocks):
        raise ValueError("Q4_K block arrays disagree on block count")
    if np.any(quants > 15):
        raise ValueError("Q4_K quants must fit in 4 bits")
    qs = (
        (quants[:, 0::2, :] & np.uint8(0x0F))
        | ((quants[:, 1::2, :] & np.uint8(0x0F)) << np.uint8(4))
    ).reshape(n_blocks, 128)
    return np.concatenate(
        [
            d.view(np.uint8).reshape(n_blocks, 2),
            dmin.view(np.uint8).reshape(n_blocks, 2),
            q4k_pack_scales(scales, mins),
            qs,
        ],
        axis=1,
    )


def make_synthetic_q4k_weights(m: int, k: int, seed: int = 0x51C5) -> np.ndarray:
    """Deterministic synthetic Q4_K blocks for the op-level T4 qualification.

    The values are synthetic (this is not a model), but the layout is the real
    GGUF block layout, so the kernel, the gate and the timing all run on the
    exact byte stream a Q4_K_M GGUF would provide.
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
    n_blocks = m * (k // Q4K_QK)
    rng = np.random.default_rng(seed + m * 7919 + k)
    d = rng.uniform(0.005, 0.05, size=(n_blocks, 1)).astype(np.float16)
    dmin = rng.uniform(0.0, 0.01, size=(n_blocks, 1)).astype(np.float16)
    scales = rng.integers(0, 64, size=(n_blocks, 8), dtype=np.uint8)
    mins = rng.integers(0, 64, size=(n_blocks, 8), dtype=np.uint8)
    quants = rng.integers(0, 16, size=(n_blocks, 8, 32), dtype=np.uint8)
    return q4k_block_bytes(d, dmin, scales, mins, quants).reshape(-1)


def q4k_matvec_oracle(
    weights, x: np.ndarray, m: int, k: int
) -> np.ndarray:
    """FP32 dequant oracle: GGML Q4_K dequant, then a float64 matvec."""
    w = dequant_gguf_q4_k(weights, m, k)
    xv = np.asarray(x, dtype=np.float64).reshape(k)
    return (w.astype(np.float64) @ xv).astype(np.float32)


# ---------------------------------------------------------------------------
# Cycle 7: int8 activation quantization and the dp4a oracle.
#
# The decode graph already quantizes activations per 32-element group with
# ``warp_quantize_group32`` (symmetric int8: s = max|x|/127, q = lrintf(x/s),
# clipped to [-127,127]) and stores the even/odd lev-Q4_0 layout plus the
# group scale ``sx`` and the int32 group sum ``sumq``. A Q4_K sub-block is
# exactly 32 elements, so the group g = super-block*8 + sub-block aligns with
# the (d*scale, dmin*min) pair and the dot is
#
#   y += sx * (d*sc * sum(q_i * xq_i) - dmin*mn * sum(xq_i)).
#
# The functions below are host copies of that arithmetic so the dp4a kernel
# can be gated against an oracle that includes its own stated int8 activation
# approximation (rather than being failed against the fp32 oracle for the
# quantization error it deliberately introduces).
# ---------------------------------------------------------------------------
def quantize_act_i8(
    x: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Host copy of ``warp_quantize_group32`` / ``quant_x``.

    Returns ``(qxe, qxo, sx, sumq)`` with the exact lev-Q4_0 even/odd int8
    layout the CUDA quant kernels write:

      qxe[g, w].byte b = q[8w + 2b],  qxo[g, w].byte b = q[8w + 2b + 1]

    ``sx[g] = max|x|/127`` in fp32 (1.0 for an all-zero group), ``q`` is
    ``lrintf(x / sx)`` clipped to [-127, 127], and ``sumq[g] = sum(q)`` in
    int32. This is bit-exact with the device quantization: the max is
    order-independent, the division and rounding are IEEE fp32 with the
    default round-to-nearest-even, and the sum is exact integer addition.
    """
    xv = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if xv.size == 0 or (xv.size % 32) != 0:
        raise ValueError(
            f"activation size {xv.size} is not a positive multiple of 32"
        )
    ng = xv.size // 32
    xg = xv.reshape(ng, 32)
    mx = np.max(np.abs(xg), axis=1).astype(np.float32)
    s = (mx / np.float32(127.0)).astype(np.float32)
    s = np.where(s == 0.0, np.float32(1.0), s).astype(np.float32)
    q = np.rint(xg / s[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int32)
    qe = np.zeros((ng, 4), dtype=np.int32)
    qo = np.zeros((ng, 4), dtype=np.int32)
    for w in range(4):
        for b in range(4):
            i = w * 8 + b * 2
            qe[:, w] |= (q[:, i] & 0xFF) << (b * 8)
            qo[:, w] |= (q[:, i + 1] & 0xFF) << (b * 8)
    sumq = q.sum(axis=1, dtype=np.int32)
    return qe, qo, s, sumq


def unpack_act_i8(qxe: np.ndarray, qxo: np.ndarray) -> np.ndarray:
    """Inverse of the even/odd packing: natural-order int8 values [g, 32]."""
    qe = np.asarray(qxe, dtype=np.int32).reshape(-1, 4)
    qo = np.asarray(qxo, dtype=np.int32).reshape(-1, 4)
    if qe.shape != qo.shape:
        raise ValueError(f"qxe/qxo shape mismatch: {qe.shape} vs {qo.shape}")
    ng = qe.shape[0]
    out = np.empty((ng, 32), dtype=np.int32)
    for w in range(4):
        for b in range(4):
            out[:, w * 8 + b * 2] = (qe[:, w] >> (b * 8)) & 0xFF
            out[:, w * 8 + b * 2 + 1] = (qo[:, w] >> (b * 8)) & 0xFF
    return np.where(out >= 128, out - 256, out)


def q4k_dp4a_oracle(
    weights, x: np.ndarray, m: int, k: int
) -> np.ndarray:
    """dp4a oracle: GGML Q4_K dequant @ the dequantized int8 activation.

    This is the correct reference for the dp4a candidate: the same weights as
    ``q4k_matvec_oracle``, but the activation is passed through the exact
    per-32 int8 quantization the decode graph performs (``quantize_act_i8``).
    A gate against this oracle proves the kernel implements the stated int8
    arithmetic; the distance to ``q4k_matvec_oracle`` (the fp32-activation
    reference) is recorded separately as the quantization approximation.
    """
    w = dequant_gguf_q4_k(weights, m, k).astype(np.float64)
    qxe, qxo, sx, _sumq = quantize_act_i8(x)
    q = unpack_act_i8(qxe, qxo)
    xdq = (q.astype(np.float64) * sx.astype(np.float64)[:, None]).reshape(-1)
    return (w @ xdq).astype(np.float32)


def _q4k_dequant_act(x: np.ndarray) -> np.ndarray:
    """Dequantized int8 activation (float64) for the dp4a host references."""
    qxe, qxo, sx, _sumq = quantize_act_i8(x)
    q = unpack_act_i8(qxe, qxo)
    return (
        q.astype(np.float64) * sx.astype(np.float64)[:, None]
    ).reshape(-1)


def q4k_emulate_matvec_dp4a(
    raw,
    x,
    m: int,
    k: int,
    rows_per_warp: int = 4,
    bias: Optional[np.ndarray] = None,
    add_to_y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Host transcription of ``q4k_matvec_dp4a_rows``.

    Mirrors the CUDA kernel's warp -> row mapping, lane -> (subgroup,
    super-block) mapping, 6-bit scale/min unpack, GGML nibble interleave, the
    int8 activation group reconstruction and the optional bias/residual
    epilogue. The per-sub-block integer dot is an exact int32 sum (the same
    as __dp4a), and the fp32 accumulation order is the kernel's per-lane
    order; the final 32-lane butterfly is a float32 sum. ``rows_per_warp``
    only changes the warp -> row partition, never the per-row arithmetic.
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
    bpr = k // Q4K_QK
    buf = _q4k_bytes(raw)
    if buf.size != m * bpr * Q4K_BLOCK_BYTES:
        raise ValueError(
            f"Q4_K raw size {buf.size} != {m}x{k} blocks "
            f"({m * bpr * Q4K_BLOCK_BYTES} B)"
        )
    blocks = buf.reshape(m * bpr, Q4K_BLOCK_BYTES)
    qxe, qxo, sx, sumq = quantize_act_i8(x)
    xq = unpack_act_i8(qxe, qxo)
    if add_to_y is None:
        y = np.zeros(m, dtype=np.float32)
    else:
        y = np.array(add_to_y, dtype=np.float32).reshape(m).copy()
    bsv = (
        None
        if bias is None
        else np.ascontiguousarray(bias, dtype=np.float32).reshape(m)
    )
    warps = (m + int(rows_per_warp) - 1) // int(rows_per_warp)
    written = np.zeros(m, dtype=bool)
    for warp in range(warps):
        row0 = warp * int(rows_per_warp)
        if row0 >= m:
            continue
        nr = min(int(rows_per_warp), m - row0)
        for r in range(nr):
            row = row0 + r
            lane_acc = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                sub = lane & 7
                sb0 = lane >> 3
                pair = sub >> 1
                high = sub & 1
                q_off = 16 + pair * 32
                a = np.float32(0.0)
                for sb in range(sb0, bpr, 4):
                    blk = blocks[row * bpr + sb]
                    d = np.float32(
                        np.frombuffer(bytes(blk[0:2]), dtype="<f2")[0]
                    )
                    dmin = np.float32(
                        np.frombuffer(bytes(blk[2:4]), dtype="<f2")[0]
                    )
                    sc, mn = _q4k_get_scale_min_cuda(
                        sub, blk[4:16].tolist()
                    )
                    dsub = np.float32(d * np.float32(sc))
                    msub = np.float32(dmin * np.float32(mn))
                    g = sb * 8 + sub
                    b0 = blk[q_off : q_off + 16]
                    b1 = blk[q_off + 16 : q_off + 32]
                    if high:
                        nib0 = (b0 >> 4).astype(np.int32)
                        nib1 = (b1 >> 4).astype(np.int32)
                    else:
                        nib0 = (b0 & 0x0F).astype(np.int32)
                        nib1 = (b1 & 0x0F).astype(np.int32)
                    xg = xq[g]
                    # The same 4-byte grouping __dp4a uses: nibbles of bytes
                    # 4i..4i+3 against natural-order xq[4i..4i+3].
                    dot = 0
                    for wi in range(4):
                        dot += int(np.sum(nib0[wi * 4 : wi * 4 + 4] * xg[wi * 4 : wi * 4 + 4], dtype=np.int64))
                        dot += int(np.sum(nib1[wi * 4 : wi * 4 + 4] * xg[16 + wi * 4 : 16 + wi * 4 + 4], dtype=np.int64))
                    a = np.float32(
                        a + np.float32(sx[g]) * np.float32(
                            np.float32(dsub * np.float32(dot))
                            - np.float32(msub * np.float32(sumq[g]))
                        )
                    )
                lane_acc[lane] = a
            total = np.float32(np.sum(lane_acc, dtype=np.float32))
            if bsv is not None:
                total = np.float32(total + bsv[row])
            y[row] = total if add_to_y is None else np.float32(y[row] + total)
            written[row] = True
    assert written.all(), (
        "q4k dp4a emulator left rows unwritten; "
        "warp->row partition is wrong"
    )
    return y


def _q4k_get_scale_min_cuda(j: int, q: Sequence[int]) -> Tuple[int, int]:
    """Byte-for-byte transcription of CUDA ``lev_q4k_get_scale_min``.

    Deliberately separate from ``_get_scale_min_k4`` (the GGML oracle): the
    native-path checks compare the two, so a scale/min unpack drift in either
    implementation is caught offline instead of on the T4.
    """
    if j < 4:
        return int(q[j]) & 63, int(q[j + 4]) & 63
    return (
        (int(q[j + 4]) & 0x0F) | ((int(q[j - 4]) >> 6) << 4),
        (int(q[j + 4]) >> 4) | ((int(q[j]) >> 6) << 4),
    )


def q4k_emulate_matvec(
    raw,
    x,
    m: int,
    k: int,
    rows_per_warp: int = 4,
    bias: Optional[np.ndarray] = None,
    add_to_y: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Host transcription of ``q4k_matvec_rows`` including the fused epilogue.

    Mirrors the CUDA kernel's warp -> row mapping, lane -> (subgroup,
    super-block) mapping, 6-bit scale/min unpack, GGML nibble interleave and
    the optional bias / residual-add epilogue. Accumulation is numpy float32
    in the kernel's per-lane order; the final 32-lane butterfly is a float32
    sum, so the result is not bitwise to the device kernel (the device gate
    covers that) but is exact enough for the scale-aware ``q4k_gate_result``.

    This is intentionally independent of ``dequant_gguf_q4_k``: it reads the
    raw 144-byte blocks exactly like the kernel. ``rows_per_warp`` only
    changes the warp -> row partition, never the per-row arithmetic; the
    check asserts that all sealed R in {2,4,8} produce the same host result.
    """
    if k % Q4K_QK != 0:
        raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
    bpr = k // Q4K_QK
    buf = _q4k_bytes(raw)
    if buf.size != m * bpr * Q4K_BLOCK_BYTES:
        raise ValueError(
            f"Q4_K raw size {buf.size} != {m}x{k} blocks "
            f"({m * bpr * Q4K_BLOCK_BYTES} B)"
        )
    blocks = buf.reshape(m * bpr, Q4K_BLOCK_BYTES)
    xv = np.ascontiguousarray(x, dtype=np.float32).reshape(k)
    if add_to_y is None:
        y = np.zeros(m, dtype=np.float32)
    else:
        y = np.array(add_to_y, dtype=np.float32).reshape(m).copy()
    bsv = (
        None
        if bias is None
        else np.ascontiguousarray(bias, dtype=np.float32).reshape(m)
    )
    warps = (m + int(rows_per_warp) - 1) // int(rows_per_warp)
    written = np.zeros(m, dtype=bool)
    for warp in range(warps):
        row0 = warp * int(rows_per_warp)
        if row0 >= m:
            continue
        nr = min(int(rows_per_warp), m - row0)
        for r in range(nr):
            row = row0 + r
            lane_acc = np.zeros(32, dtype=np.float32)
            for lane in range(32):
                sub = lane & 7
                sb0 = lane >> 3
                pair = sub >> 1
                high = sub & 1
                q_off = 16 + pair * 32
                a = np.float32(0.0)
                for sb in range(sb0, bpr, 4):
                    blk = blocks[row * bpr + sb]
                    d = np.float32(
                        np.frombuffer(bytes(blk[0:2]), dtype="<f2")[0]
                    )
                    dmin = np.float32(
                        np.frombuffer(bytes(blk[2:4]), dtype="<f2")[0]
                    )
                    sc, mn = _q4k_get_scale_min_cuda(
                        sub, blk[4:16].tolist()
                    )
                    dsub = np.float32(d * np.float32(sc))
                    msub = np.float32(dmin * np.float32(mn))
                    b0 = blk[q_off : q_off + 16]
                    b1 = blk[q_off + 16 : q_off + 32]
                    if high:
                        nib0 = (b0 >> 4).astype(np.float32)
                        nib1 = (b1 >> 4).astype(np.float32)
                    else:
                        nib0 = (b0 & 0x0F).astype(np.float32)
                        nib1 = (b1 & 0x0F).astype(np.float32)
                    x0 = xv[sb * Q4K_QK + sub * 32 : sb * Q4K_QK + sub * 32 + 16]
                    x1 = xv[
                        sb * Q4K_QK + sub * 32 + 16 :
                        sb * Q4K_QK + sub * 32 + 32
                    ]
                    a = np.float32(
                        a + np.sum((dsub * nib0 - msub) * x0, dtype=np.float32)
                    )
                    a = np.float32(
                        a + np.sum((dsub * nib1 - msub) * x1, dtype=np.float32)
                    )
                lane_acc[lane] = a
            total = np.float32(np.sum(lane_acc, dtype=np.float32))
            if bsv is not None:
                total = np.float32(total + bsv[row])
            y[row] = total if add_to_y is None else np.float32(y[row] + total)
            written[row] = True
    assert written.all(), (
        "q4k_matvec emulator left rows unwritten; "
        "warp->row partition is wrong"
    )
    return y


def q4k_parser_check(
    reader: Any,
    raw_q4k: bytes,
    n_blocks: int,
    m: int,
    k: int,
    d: np.ndarray,
    dmin: np.ndarray,
    scales: np.ndarray,
    mins: np.ndarray,
) -> None:
    """Offline check of Q4_K parser recognition and the dequant oracle.

    ``reader`` is a GGUFReader over a synthetic file containing a Q4_K tensor
    named ``q4k.weight``. The check asserts type recognition, the byte count,
    an exact known-scale dequant (vectorized and scalar), and that the
    whole-model loader rejects Q4_K with the explicit slice-2 message.
    """
    info = reader.tensors["q4k.weight"]
    assert info.ggml_type == Q4K_GGML_TYPE, info
    assert info.n_bytes == n_blocks * Q4K_BLOCK_BYTES
    raw_rt = reader.read_tensor_bytes("q4k.weight")
    assert len(raw_rt) == n_blocks * Q4K_BLOCK_BYTES
    assert raw_rt == raw_q4k
    expected = np.empty((n_blocks, Q4K_QK), dtype=np.float32)
    for b in range(n_blocks):
        for j in range(8):
            expected[b, j * 32 : (j + 1) * 32] = np.float32(
                np.float32(d[b])
                * np.float32(scales[b, j])
                * np.float32(j)
                - np.float32(dmin[b]) * np.float32(mins[b, j])
            )
    got = dequant_gguf_q4_k(raw_rt, m, k).reshape(n_blocks, Q4K_QK)
    got_scalar = dequant_gguf_q4_k_scalar(raw_rt, m, k).reshape(
        n_blocks, Q4K_QK
    )
    assert np.array_equal(got, expected), (
        f"Q4_K dequant mismatch: max_abs={np.max(np.abs(got - expected))}"
    )
    assert np.array_equal(got, got_scalar), (
        "Q4_K vectorized and scalar dequant must be bitwise equal"
    )
    try:
        reader.read_q4_packed("q4k.weight")
        raise AssertionError(
            "Q4_K whole-model load must not be silently requantized"
        )
    except NotImplementedError as exc:
        assert "never" in str(exc) and "read_q4k_blocks" in str(exc), str(exc)
    # Cycle 6: the native binding returns the exact raw byte stream.
    raw_native, nm, nk = reader.read_q4k_blocks("q4k.weight")
    assert (nm, nk) == (m, k), (nm, nk, m, k)
    assert np.array_equal(
        raw_native, np.frombuffer(raw_q4k, dtype=np.uint8)
    ), "read_q4k_blocks must return the exact GGUF block bytes"
    assert classify_weight_binding(reader.tensors["q4k.weight"]) == "q4k_native"
    # Mixed-quant fixture: Q4_0 and Q6_K stay on the dequant->requant path.
    assert classify_weight_binding(reader.tensors["test.weight"]) == "fallback"
    assert classify_weight_binding(reader.tensors["output.weight"]) == "fallback"
    # A non-Q4_K tensor must not be accepted by read_q4k_blocks.
    try:
        reader.read_q4k_blocks("test.weight")
        raise AssertionError("read_q4k_blocks must reject non-Q4_K tensors")
    except ValueError:
        pass
    print(
        "  [ok] Q4_K (type 12) parser recognized; dequant exact vs GGML "
        "reference; native binding returns raw blocks; no silent requant"
    )


# ---------------------------------------------------------------------------
# Gate, selection and manifest section
# ---------------------------------------------------------------------------
def q4k_gate_result(
    y: np.ndarray,
    ref: np.ndarray,
    rtol: float = Q4K_GATE_RTOL,
    atol: float = Q4K_GATE_ATOL,
) -> Dict[str, Any]:
    """Scale-aware gate of a kernel output against the FP32 dequant oracle.

    Pass means the worst element satisfies
    ``max|y - ref| <= atol + rtol * max|ref|``. The relative term is
    vector-wide (not per-element) so a legitimate near-zero output caused by
    cancellation is not failed by an absolute-only bound. Bitwise equality is
    reported as ``mode: exact``; a pass without bitwise equality is
    ``mode: tolerance``; anything else is ``failed``.
    """
    a = np.ascontiguousarray(y, dtype=np.float32)
    b = np.ascontiguousarray(ref, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        return {
            "pass": False,
            "mode": "failed",
            "exact": False,
            "max_abs": float("inf"),
            "max_rel": float("inf"),
            "rtol": float(rtol),
            "atol": float(atol),
            "cosine_sim": 0.0,
            "shape_mismatch": [list(a.shape), list(b.shape)],
        }
    exact = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = np.abs(af - bf)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    scale = max(1e-12, float(np.max(np.abs(bf)))) if bf.size else 1.0
    max_rel = float(max_abs / scale)
    within = bool(max_abs <= (float(atol) + float(rtol) * scale))
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12)
    cos = float(np.dot(af.ravel(), bf.ravel()) / denom)
    passed = exact or within
    mode = "exact" if exact else ("tolerance" if within else "failed")
    return {
        "pass": bool(passed),
        "mode": mode,
        "exact": exact,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "rtol": float(rtol),
        "atol": float(atol),
        "cosine_sim": cos,
    }


def _q4k_vs_fp32_metrics(
    y: np.ndarray, ref_fp32: np.ndarray
) -> Dict[str, Any]:
    """Informational distance to the fp32-activation oracle.

    Deliberately excludes ``pass``/``mode``: the int8 activation quantization
    is expected to exceed the kernel gate tolerance, and this field is a
    recorded approximation metric, not a second gate.
    """
    g = q4k_gate_result(y, ref_fp32)
    return {
        "max_abs": g["max_abs"],
        "max_rel": g["max_rel"],
        "cosine_sim": g["cosine_sim"],
    }


def _q4k_variant(rec: Dict[str, Any]) -> str:
    """Records from the cycle-5 manifest have no variant field: fp32."""
    v = rec.get("variant", Q4K_FP32_VARIANT)
    return str(v) if v else Q4K_FP32_VARIANT


def select_q4k_candidate(
    records: List[Dict[str, Any]], shapes: Sequence[Tuple[int, int]]
) -> Tuple[Optional[Tuple[str, int]], Dict[str, Optional[Dict[str, Any]]]]:
    """Fastest gate-passing (variant, R) per shape and overall.

    A candidate is eligible overall only if it passes the gate in every shape
    bucket; the winner is the highest geometric-mean achieved GB/s across
    shapes. Ties are broken deterministically by the sorted (variant, R) key.
    ``None`` means no candidate passed.
    """
    per_shape: Dict[str, Optional[Dict[str, Any]]] = {}
    for m, k in shapes:
        passing = [
            r for r in records
            if r.get("m") == m and r.get("k") == k and (r.get("gate") or {}).get("pass")
            and r.get("median_ms") is not None
        ]
        key = f"{m}x{k}"
        if passing:
            best = min(
                passing,
                key=lambda r: (float(r["median_ms"]), _q4k_variant(r), int(r["r"])),
            )
            per_shape[key] = {
                "variant": _q4k_variant(best),
                "r": int(best["r"]),
                "median_ms": float(best["median_ms"]),
            }
        else:
            per_shape[key] = None
    pairs = sorted(
        {(_q4k_variant(rec), int(rec["r"])) for rec in records}
    )
    best_pair = None
    best_score = -1.0
    for pair in pairs:
        rs = [
            rec for rec in records
            if (_q4k_variant(rec), int(rec["r"])) == pair
        ]
        if len(rs) != len(shapes) or not all(
            (rec.get("gate") or {}).get("pass")
            and rec.get("gb_s") is not None
            for rec in rs
        ):
            continue
        score = math.exp(
            sum(math.log(max(1e-9, float(rec["gb_s"]))) for rec in rs) / len(rs)
        )
        if score > best_score:
            best_score = score
            best_pair = pair
    return best_pair, per_shape


def select_q4k_r(
    records: List[Dict[str, Any]], shapes: Sequence[Tuple[int, int]]
) -> Tuple[int, Dict[str, int]]:
    """Backward-compatible wrapper over ``select_q4k_candidate`` (fp32 only).

    Returns the selected R (0 when nothing passed) and a per-shape R map.
    Cycle-5 manifests have no ``variant`` field and are treated as fp32.
    """
    fp32 = [
        dict(rec, variant=Q4K_FP32_VARIANT)
        for rec in records
        if _q4k_variant(rec) == Q4K_FP32_VARIANT
    ]
    pair, per_shape = select_q4k_candidate(fp32, shapes)
    per_shape_r = {
        key: (int(val["r"]) if val else 0) for key, val in per_shape.items()
    }
    return (int(pair[1]) if pair else 0), per_shape_r


def q4k_manifest_section(
    records: List[Dict[str, Any]],
    selected: Optional[Tuple[str, int]],
    selected_per_shape: Dict[str, Optional[Dict[str, Any]]],
    shapes: Sequence[Tuple[int, int]],
    weights_source: str = "synthetic deterministic Q4_K blocks (not a model)",
    status: str = "T4 measurement recorded (cycle 5): sealed R=4, op-level only",
) -> Dict[str, Any]:
    sel_variant = str(selected[0]) if selected else None
    sel_r = int(selected[1]) if selected else 0
    per_shape: Dict[str, Any] = {}
    for key, val in selected_per_shape.items():
        per_shape[key] = (
            None
            if val is None
            else {"variant": str(val["variant"]), "r": int(val["r"])}
        )
    return {
        "op": Q4K_OP,
        "slice": 1,
        "shapes": [{"m": int(m), "k": int(k)} for m, k in shapes],
        "candidates": records,
        "selected_variant": sel_variant,
        "selected_r": sel_r,
        "selected_per_shape": per_shape,
        "gate": {
            "oracle": (
                "GGML Q4_K dequant to fp32, then float64 matvec; the dp4a "
                "variant uses the same weights and the exact per-32 int8 "
                "activation quantization the decode graph produces "
                "(quantize_act_i8), so the gate proves the stated int8 "
                "arithmetic. The distance to the fp32-activation oracle is "
                "recorded per candidate as vs_fp32 (informational)."
            ),
            "mode": "exact bitwise, else stated scale-aware tolerance",
            "rtol": Q4K_GATE_RTOL,
            "atol": Q4K_GATE_ATOL,
            "rule": "max|y - ref| <= atol + rtol * max|ref| (vector-wide scale)",
        },
        "variants": {
            "fp32": "sealed cycle-5 kernel, fp32 activations, R=4",
            "dp4a": "cycle-7 int8 activation-quantized kernel, R in {2,4,8}",
        },
        "weights": weights_source,
        "layout": (
            "gguf block_q4_K: 144 B per 256 weights "
            "(d fp16, dmin fp16, 12 B 6-bit scales/mins, 128 B nibbles)"
        ),
        "status": status,
        "scope": (
            "op-level kernel qualification only; the cycle-6 whole-model "
            "Q4_K_M binding and the cycle-7 variant selection are recorded "
            "separately in q4k_whole_model"
        ),
        "rival": {
            "engine": "llama.cpp",
            "quant": "Q4_K_M",
            "decode_tok_s": "not measured in slice 1; slice 2 T4 run pending",
        },
    }


# ---------------------------------------------------------------------------
# CLI plumbing (kept here so whole_model.py stays under the file-size bound)
# ---------------------------------------------------------------------------
def add_q4k_args(ap: Any) -> None:
    """Add the bounded q4k_matvec qualification knobs to the parser."""
    ap.add_argument(
        "--q4k-shapes", type=str,
        default=os.environ.get(
            "LEV_Q4K_SHAPES",
            "1536x1536,256x1536,8960x1536,1536x8960",
        ),
        help="Comma-separated MxK shapes for the q4k_matvec qualification",
    )
    ap.add_argument(
        "--q4k-r-candidates", type=str,
        default=os.environ.get("LEV_Q4K_R_CANDIDATES", "2,4,8"),
        help=(
            "Comma-separated bounded rows-per-warp candidates for the dp4a "
            "q4k_matvec variant; the sealed fp32 R=4 is always included"
        ),
    )
    ap.add_argument(
        "--q4k-reps", type=int,
        default=int(os.environ.get("LEV_Q4K_REPS", "2")),
        help="Timed repetitions per q4k_matvec candidate",
    )
    ap.add_argument(
        "--no-q4k-qualify", action="store_true",
        default=os.environ.get("LEV_NO_Q4K_QUALIFY") == "1",
        help="Skip the Q4_K matvec kernel qualification",
    )


def parse_q4k_args(
    args: Any,
) -> Tuple[List[Tuple[int, int]], Tuple[int, ...]]:
    """Validate and return (shapes, r_candidates) from parsed CLI args."""
    shapes: List[Tuple[int, int]] = []
    for item in args.q4k_shapes.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            m_s, k_s = item.lower().split("x")
            shapes.append((int(m_s), int(k_s)))
        except ValueError:
            raise SystemExit(f"invalid q4k shape {item!r} (expected MxK)")
    if not shapes or any(m < 1 or k < Q4K_QK or k % Q4K_QK != 0 for m, k in shapes):
        raise SystemExit(
            f"invalid q4k shapes (K must be a positive multiple of 256): {shapes}"
        )
    r_candidates = tuple(
        int(x) for x in args.q4k_r_candidates.split(",") if x.strip()
    )
    if not r_candidates or any(r not in (2, 4, 8) for r in r_candidates):
        raise SystemExit(
            f"invalid q4k R candidates (expected 2,4,8): {r_candidates}"
        )
    if len(set(r_candidates)) != len(r_candidates):
        raise SystemExit(f"duplicate q4k R candidates: {r_candidates}")
    return shapes, r_candidates


# ---------------------------------------------------------------------------
# ctypes bindings and the real CUDA backend
# ---------------------------------------------------------------------------
def _q4k_check(err: int, op: str) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {op}")


def bind_q4k_entry_points(lib: ctypes.CDLL) -> None:
    lib.lev_q4k_matvec_create.argtypes = [
        ctypes.c_int32,                   # m
        ctypes.c_int32,                   # k
        ctypes.c_void_p,                  # weights (device)
        ctypes.c_void_p,                  # x (device)
        ctypes.c_void_p,                  # y (device)
        ctypes.POINTER(ctypes.c_void_p),  # ctx out
    ]
    lib.lev_q4k_matvec_create.restype = ctypes.c_int
    lib.lev_q4k_matvec_create_dp4a.argtypes = [
        ctypes.c_int32,                   # m
        ctypes.c_int32,                   # k
        ctypes.c_void_p,                  # weights (device)
        ctypes.c_void_p,                  # qxe (device)
        ctypes.c_void_p,                  # qxo (device)
        ctypes.c_void_p,                  # sx (device)
        ctypes.c_void_p,                  # sumq (device)
        ctypes.c_void_p,                  # y (device)
        ctypes.POINTER(ctypes.c_void_p),  # ctx out
    ]
    lib.lev_q4k_matvec_create_dp4a.restype = ctypes.c_int
    lib.lev_q4k_matvec_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,                   # rows_per_warp
    ]
    lib.lev_q4k_matvec_run.restype = ctypes.c_int
    lib.lev_q4k_matvec_bench.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,                   # rows_per_warp
        ctypes.c_int32,                   # reps
        ctypes.POINTER(ctypes.c_float),   # samples out (reps floats)
    ]
    lib.lev_q4k_matvec_bench.restype = ctypes.c_int
    lib.lev_q4k_matvec_destroy.argtypes = [ctypes.c_void_p]
    lib.lev_q4k_matvec_destroy.restype = ctypes.c_int


class CudaQ4KBackend:
    """Q4_K matvec on the real CUDA context owned by the runner."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.ctx: Optional[ctypes.c_void_p] = None
        self.m = 0
        self.k = 0
        self.variant = Q4K_FP32_VARIANT

    def create(
        self, weights: np.ndarray, x: np.ndarray, m: int, k: int,
        variant: str = Q4K_FP32_VARIANT,
    ) -> None:
        self.close()
        w = np.ascontiguousarray(weights, dtype=np.uint8).reshape(-1)
        if k % Q4K_QK != 0:
            raise ValueError(f"Q4_K K={k} not divisible by {Q4K_QK}")
        expected = m * (k // Q4K_QK) * Q4K_BLOCK_BYTES
        if w.size != expected:
            raise ValueError(f"Q4_K weights {w.size} B, expected {expected} B")
        xv = np.ascontiguousarray(x, dtype=np.float32).reshape(k)
        variant = str(variant)
        if variant not in Q4K_VARIANTS:
            raise ValueError(
                f"unknown q4k_matvec variant {variant!r}; expected one of "
                f"{Q4K_VARIANTS}"
            )
        self.variant = variant
        self.w_ptr = self.runner._upload(w)
        self.y_ptr = self.runner._malloc(m * 4)
        self.m = int(m)
        self.k = int(k)
        ctx = ctypes.c_void_p(0)
        if variant == Q4K_DP4A_VARIANT:
            # The op-level gate quantizes the host x with the exact device
            # quantization and uploads the int8 group buffers. In the decode
            # graph those buffers are produced by the fused quant kernels, so
            # this host quantization is not part of the timed kernel.
            qxe, qxo, sx, sumq = quantize_act_i8(xv)
            self.x_ptr = 0
            self.qxe_ptr = self.runner._upload(
                np.ascontiguousarray(qxe, dtype=np.int32)
            )
            self.qxo_ptr = self.runner._upload(
                np.ascontiguousarray(qxo, dtype=np.int32)
            )
            self.sx_ptr = self.runner._upload(
                np.ascontiguousarray(sx, dtype=np.float32)
            )
            self.sumq_ptr = self.runner._upload(
                np.ascontiguousarray(sumq, dtype=np.int32)
            )
            rc = self.runner.lib.lev_q4k_matvec_create_dp4a(
                int(m), int(k),
                ctypes.c_void_p(self.w_ptr),
                ctypes.c_void_p(self.qxe_ptr),
                ctypes.c_void_p(self.qxo_ptr),
                ctypes.c_void_p(self.sx_ptr),
                ctypes.c_void_p(self.sumq_ptr),
                ctypes.c_void_p(self.y_ptr),
                ctypes.byref(ctx),
            )
            _q4k_check(rc, "lev_q4k_matvec_create_dp4a")
        else:
            self.x_ptr = self.runner._upload(xv)
            rc = self.runner.lib.lev_q4k_matvec_create(
                int(m), int(k),
                ctypes.c_void_p(self.w_ptr),
                ctypes.c_void_p(self.x_ptr),
                ctypes.c_void_p(self.y_ptr),
                ctypes.byref(ctx),
            )
            _q4k_check(rc, "lev_q4k_matvec_create")
        self.ctx = ctx

    def run(self, rows_per_warp: int) -> np.ndarray:
        if self.ctx is None or not self.ctx.value:
            raise RuntimeError("q4k_matvec context not created")
        _q4k_check(
            self.runner.lib.lev_q4k_matvec_run(self.ctx, int(rows_per_warp)),
            "lev_q4k_matvec_run",
        )
        return self.runner._download(self.y_ptr, self.m * 4, np.float32)

    def bench(self, rows_per_warp: int, reps: int = 2) -> Dict[str, Any]:
        if self.ctx is None or not self.ctx.value:
            raise RuntimeError("q4k_matvec context not created")
        nr = max(1, min(int(reps), 32))
        out = (ctypes.c_float * nr)()
        _q4k_check(
            self.runner.lib.lev_q4k_matvec_bench(
                self.ctx, int(rows_per_warp), nr, out
            ),
            "lev_q4k_matvec_bench",
        )
        samples_ms = [float(out[i]) for i in range(nr)]
        return {
            "samples_ms": samples_ms,
            "median_ms": statistics.median(samples_ms),
            "device": True,
        }

    def close(self) -> None:
        if self.ctx is not None and self.ctx.value:
            self.runner.lib.lev_q4k_matvec_destroy(self.ctx)
        self.ctx = ctypes.c_void_p(0)


# ---------------------------------------------------------------------------
# Qualification: gate every R against the FP32 dequant oracle, then time it.
# ---------------------------------------------------------------------------
def qualify_q4k(
    runner: Any,
    shapes: Sequence[Tuple[int, int]] = Q4K_SHAPES,
    r_candidates: Sequence[int] = Q4K_R_CANDIDATES,
    reps: int = 2,
    backend_factory: Optional[Any] = None,
    seed: int = 0x51C5,
    verbose: bool = True,
    status: str = "device measurement recorded in this run",
    fp32_r: int = Q4K_FP32_R,
) -> Dict[str, Any]:
    """Gate and time the bounded Q4_K kernel candidate set (cycle 7).

    The candidate set is the sealed fp32 kernel (R=``fp32_r``, default the
    cycle-5 sealed 4) plus the cycle-7 int8 dp4a kernel at every R in
    ``r_candidates`` (default 2,4,8). For every (m, k) shape bucket each
    candidate runs the real kernel and is gated against its own stated oracle
    (GGML Q4_K dequant @ fp32 activations for fp32, @ the exact per-32 int8
    activation quantization for dp4a). A candidate is timed only if the gate
    passes. For dp4a the distance to the fp32-activation oracle is recorded
    as ``vs_fp32`` (informational, not a gate).
    """
    if not shapes:
        raise ValueError("Q4_K shapes must not be empty")
    if not r_candidates:
        raise ValueError("Q4_K R candidates must not be empty")
    if any(r not in (2, 4, 8) for r in r_candidates):
        raise ValueError(
            f"Q4_K R candidates must be in {{2,4,8}}: {r_candidates}"
        )
    if len(set(r_candidates)) != len(r_candidates):
        raise ValueError(f"duplicate Q4_K R candidates: {r_candidates}")
    if int(fp32_r) not in (2, 4, 8):
        raise ValueError(f"Q4_K fp32 R must be in {{2,4,8}}: {fp32_r}")
    for m, k in shapes:
        if m < 1 or k < Q4K_QK or k % Q4K_QK != 0:
            raise ValueError(f"invalid Q4_K shape m={m} k={k}")
    if backend_factory is None:
        backend_factory = lambda: CudaQ4KBackend(runner)  # noqa: E731

    records: List[Dict[str, Any]] = []
    shapes_t = [(int(m), int(k)) for m, k in shapes]
    candidates: List[Tuple[str, int]] = [(Q4K_FP32_VARIANT, int(fp32_r))]
    candidates.extend((Q4K_DP4A_VARIANT, int(r)) for r in r_candidates)
    for m, k in shapes_t:
        weights = make_synthetic_q4k_weights(m, k, seed=seed)
        x = np.random.default_rng(seed ^ (m * 7919 + k)).standard_normal(
            k
        ).astype(np.float32)
        ref_fp32 = q4k_matvec_oracle(weights, x, m, k)
        weight_bytes = m * (k // Q4K_QK) * Q4K_BLOCK_BYTES
        if verbose:
            print(
                f"[q4k] oracle {m}x{k}: {weight_bytes / 1e6:.2f} MB of Q4_K weights",
                flush=True,
            )
        backend = backend_factory()
        try:
            for variant, r in candidates:
                gate = {"pass": False, "mode": "failed", "reason": "not run"}
                median_ms: Optional[float] = None
                samples: List[float] = []
                vs_fp32: Optional[Dict[str, Any]] = None
                try:
                    backend.create(weights, x, m, k, variant=variant)
                    y = backend.run(r)
                    if variant == Q4K_DP4A_VARIANT:
                        ref = q4k_dp4a_oracle(weights, x, m, k)
                    else:
                        ref = ref_fp32
                    gate = q4k_gate_result(y, ref)
                    if variant == Q4K_DP4A_VARIANT:
                        # Informational: the deliberate int8 activation
                        # quantization error. Never used as a pass/fail gate.
                        vs_fp32 = _q4k_vs_fp32_metrics(y, ref_fp32)
                    if gate["pass"]:
                        bench = backend.bench(r, reps)
                        samples = [float(s) for s in bench["samples_ms"]]
                        median_ms = float(bench["median_ms"])
                except RuntimeError as exc:
                    gate = {
                        "pass": False, "mode": "failed", "reason": str(exc),
                    }
                gb_s = (
                    float(weight_bytes / (median_ms * 1e-3) / 1e9)
                    if median_ms else None
                )
                rec = {
                    "op": Q4K_OP,
                    "variant": variant,
                    "r": r,
                    "m": m,
                    "k": k,
                    "samples_ms": [round(s, 9) for s in samples],
                    "median_ms": round(median_ms, 9) if median_ms is not None else None,
                    "weight_bytes": int(weight_bytes),
                    "gb_s": round(gb_s, 3) if gb_s is not None else None,
                    "gate": gate,
                    "vs_fp32": vs_fp32,
                }
                records.append(rec)
                if verbose:
                    print(
                    f"[q4k] {variant} R={r} {m}x{k}: "
                    f"{(median_ms * 1e3) if median_ms else float('nan'):.1f} us "
                    f"{(gb_s if gb_s else float('nan')):.1f} GB/s "
                    f"gate={'pass' if gate['pass'] else 'FAIL'} "
                    f"mode={gate['mode']} max_abs={gate.get('max_abs', float('nan')):.3e}"
                    + (
                        f" vs_fp32={vs_fp32['max_abs']:.3e}"
                        if vs_fp32 is not None else ""
                    ),
                    flush=True,
                )
        finally:
            backend.close()

    selected, per_shape = select_q4k_candidate(records, shapes_t)
    if verbose:
        if selected is None:
            sel_txt = "none"
        else:
            sel_txt = f"{selected[0]} R={selected[1]}"
        print(
            f"[q4k] selected {sel_txt} "
            f"(per shape: {per_shape})",
            flush=True,
        )
    return q4k_manifest_section(
        records, selected, per_shape, shapes_t, status=status
    )


# ---------------------------------------------------------------------------
# Offline selftest for the cycle-5 helpers (no GPU)
# ---------------------------------------------------------------------------
def q4k_selftest(cuda_src: Optional[str] = None) -> int:
    if cuda_src is not None:
        import re as _re

        maxr = _re.search(r"LEV_Q4K_MAX_R\s*=\s*(\d+)", cuda_src)
        assert maxr and int(maxr.group(1)) == Q4K_MAX_R, (
            "CUDA LEV_Q4K_MAX_R must match the Python-side bound"
        )
        for sym in (
            "lev_q4k_matvec_create",
            "lev_q4k_matvec_create_dp4a",
            "lev_q4k_matvec_run",
            "lev_q4k_matvec_bench",
            "lev_q4k_matvec_destroy",
            "q4k_matvec_rows",
            "q4k_matvec_dp4a_rows",
            "lev_q4k_get_scale_min",
            "lev_launch_q4k_matvec_dp4a",
        ):
            assert sym in cuda_src, f"cycle-5 symbol missing from CUDA source: {sym}"

    assert all(r in (2, 4, 8) for r in Q4K_R_CANDIDATES), Q4K_R_CANDIDATES
    assert tuple(sorted(set(Q4K_R_CANDIDATES))) == tuple(Q4K_R_CANDIDATES)
    assert all(m >= 1 and k % Q4K_QK == 0 for m, k in Q4K_SHAPES), Q4K_SHAPES

    # 1. 6-bit scale/min pack -> unpack round-trip over the full domain.
    vals = np.arange(64, dtype=np.uint8).reshape(8, 8)
    packed = q4k_pack_scales(vals, vals[:, ::-1].copy())
    got_sc, got_mn = q4k_unpack_scales(packed)
    assert np.array_equal(got_sc, vals) and np.array_equal(
        got_mn, vals[:, ::-1]
    ), "Q4_K 6-bit scale/min packing must round-trip"

    # 2. Known scale/min case: exact expected dequant values.
    n_blocks = 3
    d = np.array([1.0, 2.0, 0.5], dtype=np.float16)
    dmin = np.array([0.0, 1.0, 0.25], dtype=np.float16)
    scales = np.array(
        [
            [1] * 8,
            [1, 2, 3, 4, 5, 6, 7, 8],
            [17, 18, 19, 20, 21, 22, 23, 24],  # exercises the high 2 bits
        ],
        dtype=np.uint8,
    )
    mins = np.array(
        [
            [0] * 8,
            [8, 7, 6, 5, 4, 3, 2, 1],
            [40, 41, 42, 43, 44, 45, 46, 47],
        ],
        dtype=np.uint8,
    )
    quants = np.tile(np.arange(8, dtype=np.uint8)[:, None], (n_blocks, 1, 32))
    blk = q4k_block_bytes(d, dmin, scales, mins, quants)
    assert blk.shape == (n_blocks, Q4K_BLOCK_BYTES)
    expected = np.empty((n_blocks, Q4K_QK), dtype=np.float32)
    for b in range(n_blocks):
        for j in range(8):
            w = np.float32(d[b]) * np.float32(scales[b, j]) * np.float32(j) - (
                np.float32(dmin[b]) * np.float32(mins[b, j])
            )
            expected[b, j * 32 : (j + 1) * 32] = w
    got = dequant_gguf_q4_k(blk.reshape(-1), 1, n_blocks * Q4K_QK).reshape(
        n_blocks, Q4K_QK
    )
    got_scalar = dequant_gguf_q4_k_scalar(
        blk.reshape(-1), 1, n_blocks * Q4K_QK
    ).reshape(n_blocks, Q4K_QK)
    assert np.array_equal(got, got_scalar), (
        "vectorized and scalar Q4_K dequant must be bitwise equal"
    )
    assert np.array_equal(got, expected), (
        f"Q4_K known-scale dequant mismatch: max_abs={np.max(np.abs(got - expected))}"
    )
    # Round-trip: with d=1, dmin=0, scales=1, mins=0, dequant returns quants.
    rt_q = np.tile(
        (np.arange(32, dtype=np.uint8) % 16)[None, None, :], (n_blocks, 8, 1)
    )
    rt_blk = q4k_block_bytes(
        np.ones(n_blocks, dtype=np.float16),
        np.zeros(n_blocks, dtype=np.float16),
        np.ones((n_blocks, 8), dtype=np.uint8),
        np.zeros((n_blocks, 8), dtype=np.uint8),
        rt_q,
    )
    rt = dequant_gguf_q4_k(rt_blk.reshape(-1), 1, n_blocks * Q4K_QK).reshape(
        n_blocks, 8, 32
    )
    assert np.array_equal(rt, rt_q.astype(np.float32)), (
        "Q4_K quants must round-trip through the nibble interleave"
    )

    # 3. Random blocks: vectorized oracle == literal GGML loop, bitwise.
    rng = np.random.default_rng(0x5EED)
    m_r, k_r = 5, 512
    n_r = m_r * (k_r // Q4K_QK)
    raw_r = make_synthetic_q4k_weights(m_r, k_r, seed=0x5EED)
    assert raw_r.size == n_r * Q4K_BLOCK_BYTES
    vec = dequant_gguf_q4_k(raw_r, m_r, k_r)
    sca = dequant_gguf_q4_k_scalar(raw_r, m_r, k_r)
    assert vec.shape == (m_r, k_r) and sca.shape == (m_r, k_r)
    assert np.array_equal(vec, sca), (
        f"Q4_K vectorized/scalar mismatch: max_abs={np.max(np.abs(vec - sca))}"
    )
    assert np.isfinite(vec).all()

    # 3b. Cycle 7 int8 activation quantization: exact even/odd packing,
    #     natural-order round-trip, and the dp4a oracle vs the transcribed
    #     kernel arithmetic.
    x_q = rng.standard_normal(512).astype(np.float32)
    qxe, qxo, sx, sumq = quantize_act_i8(x_q)
    assert qxe.shape == qxo.shape == (16, 4)
    assert sx.shape == sumq.shape == (16,)
    q_nat = unpack_act_i8(qxe, qxo)
    assert q_nat.shape == (16, 32)
    # The packing must be a bijection: re-encode the natural order and
    # compare with the original packed words.
    qe2 = np.zeros_like(qxe)
    qo2 = np.zeros_like(qxo)
    for w in range(4):
        for b in range(4):
            qe2[:, w] |= (q_nat[:, w * 8 + b * 2] & 0xFF) << (b * 8)
            qo2[:, w] |= (q_nat[:, w * 8 + b * 2 + 1] & 0xFF) << (b * 8)
    assert np.array_equal(qe2, qxe) and np.array_equal(qo2, qxo), (
        "int8 even/odd packing must round-trip through natural order"
    )
    # The group scale and sum are the quantization-kernel values.
    mx_ref = np.max(np.abs(x_q.reshape(16, 32)), axis=1).astype(np.float32)
    s_ref = (mx_ref / np.float32(127.0)).astype(np.float32)
    s_ref = np.where(s_ref == 0.0, np.float32(1.0), s_ref).astype(np.float32)
    assert np.array_equal(sx, s_ref), "group scale must match max|x|/127"
    assert np.array_equal(
        sumq, q_nat.sum(axis=1, dtype=np.int32)
    ), "sumq must be the int32 group sum"
    raw_q = make_synthetic_q4k_weights(4, 512, seed=0x77)
    y_emu_q = q4k_emulate_matvec_dp4a(raw_q, x_q, 4, 512, rows_per_warp=4)
    y_orc_q = q4k_dp4a_oracle(raw_q, x_q, 4, 512)
    g_q = q4k_gate_result(y_emu_q, y_orc_q)
    assert g_q["pass"], f"dp4a emulator vs oracle failed: {g_q}"
    y_fp_q = q4k_matvec_oracle(raw_q, x_q, 4, 512)
    g_q_fp = q4k_gate_result(y_emu_q, y_fp_q)
    assert not g_q_fp["pass"] and g_q_fp["max_abs"] > 0, (
        "dp4a must differ from the fp32-activation oracle by the stated "
        "int8 quantization error (otherwise the approximation is not real)"
    )

    # 4. Gate semantics: exact, tolerance, failed.
    ref = rng.standard_normal(256).astype(np.float32)
    g_exact = q4k_gate_result(ref.copy(), ref)
    assert g_exact["pass"] and g_exact["mode"] == "exact" and g_exact["exact"]
    g_tol = q4k_gate_result(ref + np.float32(1e-6), ref)
    assert g_tol["pass"] and g_tol["mode"] == "tolerance" and not g_tol["exact"]
    g_bad = q4k_gate_result(ref + np.float32(1e-1), ref)
    assert not g_bad["pass"] and g_bad["mode"] == "failed"

    # 5. Selection: a candidate that fails one shape must not be selected
    #    overall, per-shape selection keeps the fastest passing (variant, R),
    #    and the cycle-7 variant must be selected when it is faster.
    recs = [
        {"variant": "fp32", "r": 4, "m": 64, "k": 256, "median_ms": 0.30, "gb_s": 20.0, "gate": {"pass": True}},
        {"variant": "dp4a", "r": 2, "m": 64, "k": 256, "median_ms": 0.20, "gb_s": 30.0, "gate": {"pass": True}},
        {"variant": "dp4a", "r": 4, "m": 64, "k": 256, "median_ms": 0.10, "gb_s": 60.0, "gate": {"pass": True}},
        {"variant": "fp32", "r": 4, "m": 32, "k": 256, "median_ms": 0.25, "gb_s": 10.0, "gate": {"pass": True}},
        {"variant": "dp4a", "r": 2, "m": 32, "k": 256, "median_ms": 0.15, "gb_s": 16.0, "gate": {"pass": True}},
        {"variant": "dp4a", "r": 4, "m": 32, "k": 256, "median_ms": 0.05, "gb_s": 25.0, "gate": {"pass": False}},
    ]
    sel, per_shape = select_q4k_candidate(recs, ((64, 256), (32, 256)))
    assert sel == ("dp4a", 2), f"overall selection must skip a failed shape, got {sel}"
    assert per_shape["64x256"]["variant"] == "dp4a"
    assert per_shape["64x256"]["r"] == 4
    assert per_shape["32x256"]["variant"] == "dp4a"
    assert per_shape["32x256"]["r"] == 2
    recs_ok = [dict(r) for r in recs]
    recs_ok[5]["gate"] = {"pass": True}
    assert select_q4k_candidate(recs_ok, ((64, 256), (32, 256)))[0] == (
        "dp4a", 4
    )
    assert select_q4k_candidate([], ((64, 256),))[0] is None
    # Backward-compatible fp32-only wrapper (cycle-5 records have no variant).
    legacy = [
        {"r": 2, "m": 64, "k": 256, "median_ms": 0.20, "gb_s": 10.0, "gate": {"pass": True}},
        {"r": 4, "m": 64, "k": 256, "median_ms": 0.10, "gb_s": 20.0, "gate": {"pass": True}},
        {"r": 2, "m": 32, "k": 256, "median_ms": 0.15, "gb_s": 12.0, "gate": {"pass": True}},
        {"r": 4, "m": 32, "k": 256, "median_ms": 0.05, "gb_s": 25.0, "gate": {"pass": False}},
    ]
    sel_legacy, per_legacy = select_q4k_r(legacy, ((64, 256), (32, 256)))
    assert sel_legacy == 2, sel_legacy
    assert per_legacy == {"64x256": 4, "32x256": 2}, per_legacy

    section = q4k_manifest_section(
        recs, sel, per_shape, ((64, 256), (32, 256)), status="selftest"
    )
    import json as _json

    assert _json.loads(_json.dumps(section)) == section
    assert section["op"] == Q4K_OP and section["selected_r"] == 2
    assert section["selected_variant"] == "dp4a"
    assert section["gate"]["rtol"] == Q4K_GATE_RTOL
    assert "q4k_whole_model" in section["scope"]

    # 6. Fake-backend qualification flow: a corrupted dp4a R=4 must be
    #    rejected (and never timed); the sealed fp32 R=4 and the clean dp4a
    #    R=2 must pass. A clean fake run selects the faster passing variant.
    class _FakeBackend:
        def __init__(
            self, bad_r: Optional[int] = None,
            bad_variant: str = "dp4a",
            fast_variant: str = "dp4a", fast_r: int = 4,
        ) -> None:
            self.bad_r = bad_r
            self.bad_variant = bad_variant
            self.fast_variant = fast_variant
            self.fast_r = fast_r
            self.created = 0
            self.ref: Optional[np.ndarray] = None
            self.variant = Q4K_FP32_VARIANT

        def create(self, weights, x, m, k, variant: str = "fp32") -> None:
            self.created += 1
            self.variant = str(variant)
            if self.variant == Q4K_DP4A_VARIANT:
                self.ref = q4k_dp4a_oracle(weights, x, m, k)
            else:
                self.ref = q4k_matvec_oracle(weights, x, m, k)

        def run(self, rows_per_warp: int) -> np.ndarray:
            y = self.ref.copy()
            if (
                self.bad_r is not None
                and int(rows_per_warp) == self.bad_r
                and self.variant == self.bad_variant
            ):
                y[0] += np.float32(1.0)
            return y

        def bench(self, rows_per_warp: int, reps: int = 2) -> Dict[str, Any]:
            t = (
                0.02
                if (
                    int(rows_per_warp) == self.fast_r
                    and self.variant == self.fast_variant
                )
                else 0.04
            )
            return {
                "samples_ms": [t] * max(1, reps),
                "median_ms": t,
                "device": True,
            }

        def close(self) -> None:
            pass

    class _FakeRunner:
        pass

    fake = _FakeBackend(bad_r=4, fast_r=4)
    got_bad = qualify_q4k(
        _FakeRunner(), shapes=((4, 512),), r_candidates=(2, 4), reps=1,
        backend_factory=lambda: fake, seed=7, verbose=False, status="selftest",
    )
    assert [r["gate"]["pass"] for r in got_bad["candidates"]] == [
        True, True, False
    ], got_bad["candidates"]
    assert got_bad["selected_variant"] == "dp4a"
    assert got_bad["selected_r"] == 2, got_bad
    assert got_bad["candidates"][2]["median_ms"] is None, (
        "a failed candidate must never be timed"
    )

    clean = _FakeBackend(fast_r=4)
    got_ok = qualify_q4k(
        _FakeRunner(), shapes=((4, 512),), r_candidates=(2, 4), reps=1,
        backend_factory=lambda: clean, seed=7, verbose=False, status="selftest",
    )
    assert all(r["gate"]["pass"] for r in got_ok["candidates"]), got_ok
    assert got_ok["selected_variant"] == "dp4a"
    assert got_ok["selected_r"] == 4, got_ok

    # 7. Cycle 6 whole-model Q4_K_M binding helpers.
    class _Info:
        def __init__(self, ggml_type: int) -> None:
            self.ggml_type = ggml_type

    assert classify_weight_binding(_Info(12)) == "q4k_native"
    assert classify_weight_binding(_Info(14)) == "fallback"
    assert classify_weight_binding(_Info(2)) == "fallback"
    assert classify_weight_binding(_Info(1)) == "fallback"
    assert classify_weight_binding(_Info(3)) == "unsupported"

    good = q4km_token_stream_check([1, 2, 3, 4, 5], 100, "hello world")
    assert good["pass"] and good["all_in_vocab"] and good["distinct_tokens"] == 5
    bad_range = q4km_token_stream_check([1, 2, 999], 100, "hello")
    assert not bad_range["pass"] and not bad_range["all_in_vocab"]
    bad_collapsed = q4km_token_stream_check([7] * 8, 100, "aaaa")
    assert not bad_collapsed["pass"] and bad_collapsed["distinct_tokens"] == 1
    bad_empty = q4km_token_stream_check([], 100, "")
    assert not bad_empty["pass"]

    ref = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    lg = q4km_logits_gate(ref, ref)
    assert lg["pass"] and lg["top1_match"] and lg["cosine_sim"] > 0.999999
    lg_bad = q4km_logits_gate(ref + np.float32(1.0), ref)
    assert not lg_bad["pass"] and lg_bad["top1_match"] and not lg_bad["within_tolerance"]

    class _R:
        q4k_bindings = [("a", 4, 256)]
        fallback_bindings = [("b", 14), ("c", 2)]
        q4k_requant_bindings = []

    sec = q4km_whole_model_section(
        _R(), "q4_k_m", {"selected_r": 4},
        weight_gate={"pass": True}, token_gate=good,
    )
    assert sec["slice"] == Q4KM_SLICE and sec["quant"] == "Q4_K_M"
    assert sec["sealed_r"] == 4 and sec["ggml_type"] == Q4K_GGML_TYPE
    assert sec["sealed_variant"] == Q4K_FP32_VARIANT
    assert sec["tensors"]["q4k_native"] == 1
    assert sec["tensors"]["fallback"] == {"Q6_K": 1, "Q4_0": 1}
    assert sec["tensors"]["q4k_dequant_requant"] == []
    assert _json.loads(_json.dumps(sec)) == sec
    sec_dp4a = q4km_whole_model_section(
        _R(), "q4_k_m",
        {"selected_variant": "dp4a", "selected_r": 8},
        weight_gate={"pass": True},
    )
    assert sec_dp4a["sealed_variant"] == "dp4a"
    assert sec_dp4a["sealed_r"] == 8

    class _RQ:
        q4k_bindings = [("a", 4, 256)]
        fallback_bindings = [("b", 14), ("token_embd.weight", 12)]
        q4k_requant_bindings = [("token_embd.weight", 151936, 1536)]

    sec_q = q4km_whole_model_section(_RQ(), "q4_k_m", {"selected_r": 4})
    assert sec_q["tensors"]["fallback"] == {"Q6_K": 1, "Q4_K": 1}
    assert sec_q["tensors"]["q4k_dequant_requant"] == [
        {"name": "token_embd.weight", "m": 151936, "k": 1536}
    ]
    assert "q4k_dequant_requant" in sec_q["tensors"]["fallback_note"]
    assert _json.loads(_json.dumps(sec_q)) == sec_q

    print("  [ok] Cycle 5 Q4_K dequant oracle: exact vs GGML reference loop, known scales, round-trips")
    print("  [ok] Cycle 5/7 q4k_matvec: fp32 R=4 sealed + dp4a R in {2,4,8}, tolerance gate, selection, manifest")
    print("  [ok] Cycle 7 int8 activation quantization: exact even/odd packing, dp4a oracle vs transcribed kernel")
    print("  [ok] Cycle 5/7 q4k_matvec qualification flow on a fake backend (corrupted dp4a candidate rejected)")
    print("  [ok] Cycle 6 Q4_K_M binding: classify, raw blocks, token/logits gates, manifest section")

    # 8. Cycle 6 native-path math vs the dequant oracle for the fused
    #    variants (bias/add_to_y epilogue, fp32 activation flow, mixed MLP).
    #    The op-level gate only exercised bias=null/add_to_y=0 with an fp32
    #    x supplied by the host; these checks cover the decode-graph wiring.
    q4k_native_path_selftest(cuda_src)
    return 0


# ---------------------------------------------------------------------------
# Cycle 6: whole-model Q4_K_M binding (backlog #5, slice 2).
#
# Q4_K tensors are bound as raw GGML blocks and dequantized in-kernel by the
# cycle-5 q4k_matvec kernel with the sealed R. Q6_K tensors and F16/F32
# tensors keep the existing dequant->requant / lev-Q4_0 path and are
# explicitly not native yet (native Q6_K is backlog #7). A Q4_K
# token_embd/output (the Qwen Q4_K_M GGUF stores the embedding as Q4_K) is
# also a fallback: its embedding/lm_head kernels are lev-Q4_0-only, so it is
# dequant->requant bound through read_q4k_dequant_to_lev_q4 and recorded as
# the labeled `q4k_dequant_requant` fallback in the manifest.
# ---------------------------------------------------------------------------
Q4KM_SLICE = 2
Q4KM_QUANT = "Q4_K_M"
Q4KM_FALLBACK_TYPES = (0, 1, 2, 8, 14)  # F32, F16, Q4_0, Q8_0, Q6_K


def classify_weight_binding(info: Any) -> str:
    """Classify one GGUF weight for the whole-model loader.

    Returns ``q4k_native`` for ggml type 12 (raw block_q4_K, never requantized),
    ``fallback`` for the existing dequant->requant / lev-Q4_0 types, and
    ``unsupported`` for anything else. The loader must fail loudly on
    ``unsupported``; it must never silently requantize a Q4_K tensor.
    """
    ggml_type = int(getattr(info, "ggml_type"))
    if ggml_type == Q4K_GGML_TYPE:
        return "q4k_native"
    if ggml_type in Q4KM_FALLBACK_TYPES:
        return "fallback"
    return "unsupported"


def q4km_binding_counts(runner: Any) -> Dict[str, int]:
    """Count fallback tensors by ggml type name (native Q4_K separately).

    A Q4_K token_embd/output on the labeled dequant->requant path is counted
    under ``Q4_K`` here; ``runner.q4k_requant_bindings`` names them
    explicitly so the fallback is never mistaken for native Q4_K.
    """
    names = {
        0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K",
    }
    counts: Dict[str, int] = {}
    for _name, ggml_type in getattr(runner, "fallback_bindings", []):
        key = names.get(int(ggml_type), f"type_{int(ggml_type)}")
        counts[key] = counts.get(key, 0) + 1
    return counts


def q4km_whole_model_section(
    runner: Any,
    quant: str,
    q4k_section: Optional[Dict[str, Any]],
    weight_gate: Optional[Dict[str, Any]] = None,
    token_gate: Optional[Dict[str, Any]] = None,
    logits_gate: Optional[Dict[str, Any]] = None,
    status: str = "T4 measurement pending",
) -> Dict[str, Any]:
    """Manifest section for the native Q4_K_M whole-model binding."""
    q4k = q4k_section or {}
    sealed_variant = str(q4k.get("selected_variant") or Q4K_FP32_VARIANT)
    requant = [
        {"name": n, "m": int(rm), "k": int(rk)}
        for n, rm, rk in getattr(runner, "q4k_requant_bindings", [])
    ]
    return {
        "op": Q4K_OP,
        "slice": Q4KM_SLICE,
        "quant": quant.upper() if quant.lower() == "q4_k_m" else quant.lower(),
        "ggml_type": Q4K_GGML_TYPE,
        "sealed_variant": sealed_variant,
        "sealed_r": int(q4k.get("selected_r") or 4),
        "binding": (
            "native raw block_q4_K in LevLayerWeights; the selected "
            "q4k_matvec variant (fp32 activations for the sealed cycle-5 "
            "kernel, int8 per-32 activations for the cycle-7 dp4a kernel) "
            "dequantizes in-kernel"
        ),
        "tensors": {
            "q4k_native": len(getattr(runner, "q4k_bindings", [])),
            "fallback": q4km_binding_counts(runner),
            "q4k_dequant_requant": requant,
            "fallback_note": (
                "Q6_K/F16/F32 keep the dequant->requant Q4_0 path; native "
                "Q6_K is backlog #7, not this cycle. A Q4_K token_embd/output "
                "takes the labeled q4k_dequant_requant fallback (its "
                "embedding/lm_head kernels are lev-Q4_0-only), not native Q4_K"
            ),
        },
        "weight_gate": weight_gate or {},
        "token_gate": token_gate or {},
        "logits_gate": logits_gate or {},
        "status": status,
        "scope": (
            "whole-model Q4_K_M decode on the single-stream session; batched "
            "decode and chunked prefill are Q4_0-only and fall back to "
            "single-stream/token-by-token"
        ),
    }


def q4km_token_stream_check(
    tokens: Sequence[int],
    vocab_size: int,
    text: str,
    min_distinct: int = 4,
) -> Dict[str, Any]:
    """Sanity gate for a greedy token stream (not a quality oracle).

    Passes when every id is inside the vocab, the stream is non-empty, at
    least ``min_distinct`` distinct ids appear (or all ids when the stream is
    shorter), and the decoded text contains at least one non-whitespace
    character. This rejects out-of-range ids, empty streams and a collapsed
    repeated-token stream; it does not prove the answer is correct.
    """
    toks = [int(t) for t in tokens]
    valid = len(toks) > 0 and all(0 <= t < int(vocab_size) for t in toks)
    distinct = len(set(toks))
    need = min(int(min_distinct), max(1, len(toks)))
    printable = sum(1 for ch in text if ch.strip())
    passed = bool(valid and distinct >= need and printable > 0)
    return {
        "pass": passed,
        "n_tokens": len(toks),
        "distinct_tokens": distinct,
        "min_distinct": need,
        "all_in_vocab": bool(valid),
        "printable_chars": printable,
        "head": text[:160],
    }


def q4km_logits_gate(
    logits: np.ndarray,
    ref_logits: np.ndarray,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    min_cosine: Optional[float] = None,
) -> Dict[str, Any]:
    """Stated-tolerance logits comparison against an external reference.

    The reference is expected to come from the same prompt in llama.cpp
    Q4_K_M (or another stated engine). Pass requires top-1 agreement,
    cosine >= ``min_cosine`` and ``max_abs <= atol + rtol * max|ref|``. The
    thresholds are gate parameters, not measured results; the observed
    metrics are recorded so a T4 run can accept or reject them explicitly.
    """
    rtol = float(os.environ.get("LEV_Q4KM_LOGITS_RTOL", "5e-3")) if rtol is None else float(rtol)
    atol = float(os.environ.get("LEV_Q4KM_LOGITS_ATOL", "5e-3")) if atol is None else float(atol)
    min_cosine = (
        float(os.environ.get("LEV_Q4KM_LOGITS_MIN_COSINE", "0.999"))
        if min_cosine is None else float(min_cosine)
    )
    try:
        from whole_model_common import compare_logits
    except ImportError:  # standalone single-file mode
        compare_logits = globals()["compare_logits"]
    metrics = compare_logits(logits, ref_logits)
    ref = np.asarray(ref_logits, dtype=np.float64)
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    within = float(metrics["max_abs_diff"]) <= (float(atol) + float(rtol) * scale)
    passed = bool(
        metrics["top1_match"] and metrics["cosine_sim"] >= min_cosine and within
    )
    metrics.update(
        {
            "pass": passed,
            "rtol": float(rtol),
            "atol": float(atol),
            "min_cosine": float(min_cosine),
            "within_tolerance": bool(within),
        }
    )
    return metrics


def q4km_model_weight_gate(
    runner: Any,
    rows_per_warp: int,
    variant: str = Q4K_FP32_VARIANT,
    seed: int = 0x51C6,
) -> Dict[str, Any]:
    """Gate the real model's Q4_K tensors through the selected q4k_matvec.

    One representative tensor per (m, k) shape is read from the GGUF, run on
    the device with the selected variant and R, and compared to the matching
    oracle (fp32 activations for the fp32 variant, the exact per-32 int8
    activation quantization for the dp4a variant). This validates the kernel
    on the actual model bytes; it does not by itself validate the
    decode-graph wiring or the generated text.
    """
    variant = str(variant)
    if variant not in Q4K_VARIANTS:
        raise ValueError(
            f"unknown q4k_matvec variant {variant!r}; expected one of "
            f"{Q4K_VARIANTS}"
        )
    by_shape: Dict[Tuple[int, int], str] = {}
    for name, m, k in getattr(runner, "q4k_bindings", []):
        by_shape.setdefault((int(m), int(k)), name)
    records: List[Dict[str, Any]] = []
    for (m, k), name in sorted(by_shape.items()):
        raw, rm, rk = runner.reader.read_q4k_blocks(name)
        assert (rm, rk) == (m, k), (name, rm, rk, m, k)
        rng = np.random.default_rng(seed ^ (m * 7919 + k))
        x = rng.standard_normal(k).astype(np.float32)
        ref_fp32 = q4k_matvec_oracle(raw, x, m, k)
        ref = (
            q4k_dp4a_oracle(raw, x, m, k)
            if variant == Q4K_DP4A_VARIANT
            else ref_fp32
        )
        backend = CudaQ4KBackend(runner)
        try:
            backend.create(raw, x, m, k, variant=variant)
            y = backend.run(int(rows_per_warp))
        finally:
            backend.close()
        gate = q4k_gate_result(y, ref)
        vs_fp32 = (
            _q4k_vs_fp32_metrics(y, ref_fp32)
            if variant == Q4K_DP4A_VARIANT
            else None
        )
        records.append(
            {
                "tensor": name,
                "m": int(m),
                "k": int(k),
                "r": int(rows_per_warp),
                "variant": variant,
                "weight_bytes": int(raw.size),
                "gate": gate,
                "vs_fp32": vs_fp32,
            }
        )
    passed = bool(records) and all(rec["gate"]["pass"] for rec in records)
    return {
        "pass": passed,
        "variant": variant,
        "sealed_r": int(rows_per_warp),
        "oracle": (
            "GGML Q4_K dequant to fp32, then float64 matvec; the dp4a "
            "variant uses the exact per-32 int8 activation quantization"
        ),
        "rule": "q4k_gate_result: max|y-ref| <= 1e-4 + 1e-4*max|ref|",
        "records": records,
        "scope": (
            "real model bytes through the selected kernel variant; one "
            "representative tensor per shape; not an end-to-end token or "
            "perplexity gate"
        ),
    }


# ---------------------------------------------------------------------------
# Cycle 6 fix: offline native-path checks (no GPU).
#
# The cycle-5 op-level gate feeds q4k_matvec an fp32 x from the host with
# bias=null / add_to_y=0. The whole-model decode graph uses fused variants
# instead: rmsnorm_quant_f32_xn / attn_decode_gqa_quant_f32 / swiglu_f32
# produce the fp32 activations, and the launcher adds bias and/or the
# residual. Those wiring variants were not covered by the op gate; the first
# T4 run decoded garbage because the fused attention kernel wrote only the
# int8 quantized copy while the native Q4_K Wo read the unwritten fp32
# attn_out. The checks below transcribe the kernel math and the per-layer
# dispatch on the host so this class of bug is caught by --selftest.
# ---------------------------------------------------------------------------


# Activation buffer dtypes as the decode graph uses them. A native Q4_K
# matvec consumes fp32 only; the int8 buffers feed the lev-Q4_0 dp4a path.
_Q4KM_BUFFER_DTYPE = {
    "x": "fp32",
    "xn": "fp32",
    "q": "fp32",
    "k": "fp32",
    "v": "fp32",
    "attn_out": "fp32",
    "gate": "fp32",
    "up": "fp32",
    "ffn_act": "fp32",
    "quant": "int8",
    "quant2": "int8",
}


def q4km_dispatch_trace(
    binding: Dict[str, str], fuse_attn_quant: int = 1,
    variant: str = Q4K_FP32_VARIANT,
) -> List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]]:
    """Host transcription of the cycle-6/cycle-7 per-layer dispatch.

    ``binding`` maps each of ``q,k,v,wo,gate,up,down`` to ``"q4k"`` (native
    raw blocks) or ``"q4_0"`` (lev-Q4_0 / dequant-requant). Returns the
    ordered kernel steps as ``(step, reads, writes)`` over the named
    activation buffers, mirroring the exact dispatch conditions:

    - ``variant="fp32"`` (sealed cycle-5 kernel): a layer with any native
      Q4_K Q/K/V uses ``rmsnorm_quant_f32_xn`` (it also writes the fp32
      ``xn`` the kernel consumes); a native Q4_K ``wo`` uses
      ``attn_decode_gqa_quant_f32`` so the fp32 attention output is
      materialized; a native Q4_K ``gate``/``up`` materializes fp32 gate/up,
      then either keeps fp32 for a native Q4_K down or quantizes for a Q4_0
      down.
    - ``variant="dp4a"`` (cycle-7 int8 kernel): every native Q4_K matvec
      reads the int8 quant buffer instead, so the norm/attention producers
      use their quant-only variants and a native Q4_K down consumes the
      int8 SwiGLU output from buffer B. No fp32 ``xn``/``attn_out``/``ffn_act``
      is needed on this path.

    This is the write-set oracle for ``q4km_dispatch_check``: the check
    asserts that every buffer read by a step was written by an earlier step
    in the same layer, and that every q4k matvec reads the buffer dtype its
    variant requires.
    """
    b = {name: binding.get(name, "q4_0") for name in ("q", "k", "v", "wo", "gate", "up", "down")}
    for name, kind in b.items():
        if kind not in ("q4k", "q4_0"):
            raise ValueError(f"binding[{name}]={kind!r}, expected 'q4k' or 'q4_0'")
    variant = str(variant)
    if variant not in Q4K_VARIANTS:
        raise ValueError(
            f"unknown q4km dispatch variant {variant!r}; expected one of "
            f"{Q4K_VARIANTS}"
        )
    int8 = variant == Q4K_DP4A_VARIANT
    q4k_attn = any(b[n] == "q4k" for n in ("q", "k", "v"))
    q4k_mlp_in = any(b[n] == "q4k" for n in ("gate", "up"))
    q4k_mlp_out = b["down"] == "q4k"
    q4k_in = "quant" if int8 else "xn"

    steps: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]] = []
    # 2a. Pre-attention RMSNorm (+ fp32 xn when a native Q4_K Q/K/V follows
    # on the fp32 variant).
    if q4k_attn and not int8:
        steps.append(("rmsnorm_attn_xn", ("x",), ("quant", "xn")))
    else:
        steps.append(("rmsnorm_attn", ("x",), ("quant",)))
    # 2b. Q / K / V projections (fused QKV in the all-Q4_0 case; the write
    # set is identical to the three separate launches).
    for name in ("q", "k", "v"):
        if b[name] == "q4k":
            steps.append((f"q4k_{name}", (q4k_in,), (name,)))
        else:
            steps.append((f"dp4a_{name}", ("quant",), (name,)))
    # 2c. RoPE + KV-cache append (in-place on q/k/v).
    steps.append(("rope_kv", ("q", "k", "v"), ("q", "k", "v")))
    # 2d. Attention. On the fp32 variant a native Q4_K Wo needs the fp32
    # output, so the f32 variant is dispatched; the dp4a variant and the
    # Q4_0 Wo consume the quantized copy from the plain fused kernel.
    if b["wo"] == "q4k" and not int8:
        writes = {"attn_out"}
        if fuse_attn_quant:
            writes.add("quant")
        steps.append(("attn_decode_gqa_quant_f32", ("q",), tuple(sorted(writes))))
    else:
        writes = {"quant"} if fuse_attn_quant else {"attn_out"}
        steps.append(("attn_decode_gqa_quant", ("q",), tuple(sorted(writes))))
    if not fuse_attn_quant:
        steps.append(("quant_x", ("attn_out",), ("quant",)))
    # 2e. Attention output projection + residual add.
    if b["wo"] == "q4k":
        steps.append(
            ("q4k_wo", ("quant" if int8 else "attn_out",), ("x",))
        )
    else:
        steps.append(("dp4a_wo", ("quant",), ("x",)))
    # 2f. Pre-MLP RMSNorm (+ fp32 xn when a native Q4_K gate/up follows on
    # the fp32 variant).
    if q4k_mlp_in and not int8:
        steps.append(("rmsnorm_mlp_xn", ("x",), ("quant", "xn")))
    else:
        steps.append(("rmsnorm_mlp", ("x",), ("quant",)))
    # 2g. Gate / Up (+ SwiGLU).
    for name in ("gate", "up"):
        if b[name] == "q4k":
            steps.append((f"q4k_{name}", (q4k_in,), (name,)))
        else:
            steps.append((f"dp4a_{name}", ("quant",), (name,)))
    if q4k_mlp_out:
        if int8:
            steps.append(("swiglu_quant", ("gate", "up"), ("quant2",)))
            # 2h. Down projection + residual add (int8 activations).
            steps.append(("q4k_down", ("quant2",), ("x",)))
        else:
            steps.append(("swiglu_f32", ("gate", "up"), ("ffn_act",)))
            # 2h. Down projection + residual add (fp32 activations).
            steps.append(("q4k_down", ("ffn_act",), ("x",)))
    else:
        steps.append(("swiglu_quant", ("gate", "up"), ("quant2",)))
        steps.append(("dp4a_down", ("quant2",), ("x",)))
    return steps


def q4km_dispatch_check() -> Dict[str, Any]:
    """Validate the native-path dispatch over every binding mix and fuse mode.

    For all 2^7 native/fallback combinations, ``fuse_attn_quant`` in {0,1}
    and both variants (fp32/dp4a), replay the per-layer dispatch and assert:

    1. every buffer read by a kernel was written earlier in the layer
       (``x`` is the residual stream, written by the embedding before it);
    2. every native Q4_K matvec reads the buffer dtype its variant requires
       (fp32 for the sealed kernel, int8 for the dp4a candidate);
    3. a native Q4_K Wo is fed by the attention variant its variant requires
       (fp32-writing on fp32, quant-writing on dp4a).
    """
    names = ("q", "k", "v", "wo", "gate", "up", "down")
    failures: List[str] = []
    traces = 0
    for bits in range(1 << len(names)):
        binding = {
            name: ("q4k" if (bits >> i) & 1 else "q4_0")
            for i, name in enumerate(names)
        }
        for variant in Q4K_VARIANTS:
            for fuse in (0, 1):
                traces += 1
                steps = q4km_dispatch_trace(binding, fuse, variant=variant)
                failures.extend(
                    _q4km_trace_failures(binding, fuse, steps, variant)
                )
    return {
        "pass": not failures,
        "traces": traces,
        "binding_names": list(names),
        "variants": list(Q4K_VARIANTS),
        "failures": failures,
    }


def _q4km_trace_failures(
    binding: Dict[str, str], fuse: int,
    steps: List[Tuple[str, Tuple[str, ...], Tuple[str, ...]]],
    variant: str = Q4K_FP32_VARIANT,
) -> List[str]:
    """Write-set and variant-dtype check for one replayed per-layer trace."""
    failures: List[str] = []
    variant = str(variant)
    want = "fp32" if variant == Q4K_FP32_VARIANT else "int8"
    written = {"x"}
    for step, reads, writes in steps:
        missing = sorted(set(reads) - written)
        if missing:
            failures.append(
                f"{binding} fuse={fuse}: {step} reads unwritten {missing}"
            )
        for buf in reads:
            if step.startswith("q4k_") and _Q4KM_BUFFER_DTYPE.get(buf) != want:
                failures.append(
                    f"{binding} fuse={fuse} variant={variant}: {step} reads "
                    f"non-{want} {buf}"
                )
        written |= set(writes)
    if binding.get("wo") == "q4k":
        attn = [s for s, _, _ in steps if s.startswith("attn_decode")]
        want_attn = (
            "attn_decode_gqa_quant_f32"
            if variant == Q4K_FP32_VARIANT
            else "attn_decode_gqa_quant"
        )
        if attn != [want_attn]:
            failures.append(
                f"{binding} fuse={fuse} variant={variant}: native Q4_K Wo "
                f"must use {want_attn}, got {attn}"
            )
    if binding.get("down") == "q4k":
        swiglu = [s for s, _, _ in steps if s.startswith("swiglu")]
        want_swiglu = (
            "swiglu_f32" if variant == Q4K_FP32_VARIANT else "swiglu_quant"
        )
        if swiglu != [want_swiglu]:
            failures.append(
                f"{binding} fuse={fuse} variant={variant}: native Q4_K down "
                f"must use {want_swiglu}, got {swiglu}"
            )
    return failures


def q4km_cuda_dispatch_source_check(cuda_src: str) -> Dict[str, Any]:
    """Tie the host dispatch model to the actual CUDA dispatch source.

    ``cuda_src`` is the concatenated CUDA source. The check finds the two
    single-stream dispatch bodies (``lev_launch_session_ops`` and
    ``lev_decode_step``) and asserts that each dispatches on
    ``m->q4k_variant``:

    - the fp32-writing attention variant is guarded by
      ``lw.wo_q4k != nullptr && q4k_variant == 0`` and precedes the plain
      quant-only attention launch;
    - every native Q4_K site goes through ``lev_launch_q4k_site`` so the
      variant is applied uniformly;
    - the dp4a down path uses ``swiglu_quant_f32`` (int8 buffer B) while the
      fp32 down path keeps ``swiglu_f32``.

    The concatenated source must also define the dp4a launcher. The batched
    and prefill paths are Q4_0-only and are deliberately not included.
    """
    import re as _re

    failures: List[str] = []
    bodies: List[Tuple[str, str]] = []
    for fn in ("lev_launch_session_ops", "lev_decode_step"):
        start = cuda_src.find(fn)
        if start < 0:
            failures.append(f"dispatch function {fn} missing from CUDA source")
            continue
        # Function body ends at the first line that is exactly "}" after the
        # opening brace; both functions are top-level and use this style.
        brace = cuda_src.find("{", start)
        end = cuda_src.find("\n}\n", brace)
        if brace < 0 or end < 0:
            failures.append(f"could not locate the body of {fn}")
            continue
        bodies.append((fn, cuda_src[brace:end]))

    if "int32_t q4k_variant;" not in cuda_src:
        failures.append("LevModelDesc is missing the q4k_variant field")
    if "int lev_launch_q4k_matvec_dp4a(" not in cuda_src:
        failures.append("missing lev_launch_q4k_matvec_dp4a definition")

    for fn, body in bodies:
        if "m->q4k_variant" not in body:
            failures.append(f"{fn}: dispatch does not read m->q4k_variant")
        if "lev_launch_q4k_site(" not in body:
            failures.append(f"{fn}: native Q4_K sites do not use lev_launch_q4k_site")
        if "attn_decode_gqa_quant_f32<<<" not in body:
            failures.append(f"{fn}: missing attn_decode_gqa_quant_f32 launch")
        if "attn_decode_gqa_quant<<<" not in body:
            failures.append(f"{fn}: missing attn_decode_gqa_quant launch")
        if "lw.wo_q4k, m->attn_out, m->qxe, m->qxo, m->sx" not in body:
            failures.append(
                f"{fn}: native Q4_K Wo does not pass both activation buffers"
            )
        # The f32 variant must be selected by the wo_q4k && fp32 guard: the
        # guard text precedes the f32 launch, and the plain launch follows it
        # in the else branch.
        wo_pos = body.find("lw.wo_q4k != nullptr && q4k_variant == 0")
        f32_pos = body.find("attn_decode_gqa_quant_f32<<<")
        plain_pos = body.find("attn_decode_gqa_quant<<<")
        if not (0 <= wo_pos < f32_pos < plain_pos):
            failures.append(
                f"{fn}: attention variant dispatch order is wrong "
                f"(wo_q4k@{wo_pos}, f32@{f32_pos}, plain@{plain_pos})"
            )
        # A native Q4_K gate/up needs the fp32 RMSNorm output on the fp32
        # variant, and the quant-only variant on dp4a.
        if "rmsnorm_quant_f32_xn<<<" not in body:
            failures.append(f"{fn}: missing rmsnorm_quant_f32_xn launch")
        if "swiglu_f32<<<" not in body:
            failures.append(f"{fn}: missing swiglu_f32 launch")
        if "swiglu_quant_f32<<<" not in body:
            failures.append(f"{fn}: missing swiglu_quant_f32 launch")
        # The dp4a down path: an `if (q4k_variant != 0)` must guard the
        # swiglu_quant_f32 launch, and it must sit after the mlp_out branch.
        mlp_pos = body.find("if (q4k_mlp_out)")
        dp4a_swig = body.find("if (q4k_variant != 0)", mlp_pos)
        swig_pos = body.find("swiglu_quant_f32<<<", mlp_pos)
        if not (0 <= mlp_pos < dp4a_swig < swig_pos):
            failures.append(
                f"{fn}: dp4a SwiGLU dispatch order is wrong "
                f"(mlp_out@{mlp_pos}, dp4a_guard@{dp4a_swig}, "
                f"swiglu_quant@{swig_pos})"
            )
    return {"pass": not failures, "bodies": [fn for fn, _ in bodies], "failures": failures}


def _lev_q4_dequant(
    pw: np.ndarray, scales: np.ndarray, m: int, k: int
) -> np.ndarray:
    """Dequantize lev-Q4_0 (cuda-q4-g32-u4off8-v1) to fp32 [m, k]."""
    b = np.asarray(pw, dtype=np.uint8).reshape(m, k // 2)
    sc = np.asarray(scales, dtype=np.float32).reshape(m, k // 32)
    w = np.empty((m, k), dtype=np.float32)
    w[:, 0::2] = ((b & 0x0F).astype(np.int16) - 8).astype(np.float32)
    w[:, 1::2] = ((b >> 4).astype(np.int16) - 8).astype(np.float32)
    return w * np.repeat(sc, 32, axis=1)


def _lev_q4_quantize_act(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Host copy of warp_quantize_group32 (symmetric int8, lrintf, clamp)."""
    g = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    mx = np.max(np.abs(g), axis=1)
    s = (mx / np.float32(127.0)).astype(np.float32)
    s = np.where(s == 0.0, np.float32(1.0), s).astype(np.float32)
    q = np.clip(np.rint(g / s[:, None]).astype(np.int32), -127, 127)
    return q, s


def _lev_q4_matvec(
    pw: np.ndarray,
    scales: np.ndarray,
    q: np.ndarray,
    s: np.ndarray,
    m: int,
    k: int,
) -> np.ndarray:
    """Host copy of the dp4a lev-Q4_0 matvec on an int8-quantized activation."""
    b = np.asarray(pw, dtype=np.uint8).reshape(m, k // 2)
    sc = np.asarray(scales, dtype=np.float32).reshape(m, k // 32)
    wq = np.empty((m, k), dtype=np.int32)
    wq[:, 0::2] = (b & 0x0F).astype(np.int32) - 8
    wq[:, 1::2] = (b >> 4).astype(np.int32) - 8
    wq = wq.reshape(m, k // 32, 32)
    qg = np.asarray(q, dtype=np.int32).reshape(k // 32, 32)
    # dot per (row, group), exactly the dp4a integer sum.
    dots = np.einsum("rgl,gl->rg", wq, qg)
    per_group = dots.astype(np.float32) * sc * s[None, :]
    return np.sum(per_group, axis=1, dtype=np.float32)


def q4km_fused_mlp_check() -> Dict[str, Any]:
    """Native-path MLP math vs the dequant oracle (no GPU).

    Four fused variants, all on synthetic Q4_K blocks:

    1. all-native: ``rmsnorm_quant_f32_xn`` -> q4k gate/up (fp32) ->
       ``swiglu_f32`` -> q4k down with residual add.
    2. Qwen Q4_K_M mixed MLP: q4k gate/up -> ``swiglu_quant_f32`` -> the
       lev-Q4_0 dp4a down (the Q6_K fallback path) with residual add.
    3. all-native dp4a: ``rmsnorm_quant_f32`` -> q4k gate/up (int8) ->
       ``swiglu_quant_f32`` -> q4k down (int8) with residual add.
    4. mixed dp4a: q4k gate/up (int8) -> ``swiglu_quant_f32`` -> the
       lev-Q4_0 dp4a down.

    Each result is compared with the GGML Q4_K dequant + float64 matvec
    oracle (variant 2 compares against the lev-Q4_0 dequant of the same
    packed weights and the same quantized activation; variants 3/4 compare
    against the same weights and the same int8 activation quantization, so
    the checks isolate the dataflow, not activation-quantization error).
    """
    rng = np.random.default_rng(0xC6C6)
    # Q4_K blocks span 256 weights, so both dims must be multiples of 256.
    D, I = 256, 512
    eps = np.float32(1e-6)
    x = rng.standard_normal(D).astype(np.float32)
    norm = rng.uniform(0.5, 1.5, size=D).astype(np.float32)
    inv_rms = np.float32(1.0 / np.sqrt(np.float32(np.mean(x * x)) + eps))
    xn = (x * inv_rms * norm).astype(np.float32)
    raw_g = make_synthetic_q4k_weights(I, D, seed=0x6A09)
    raw_u = make_synthetic_q4k_weights(I, D, seed=0xBB67)
    raw_d = make_synthetic_q4k_weights(D, I, seed=0x3C6E)

    gate = q4k_emulate_matvec(raw_g, xn, I, D)
    up = q4k_emulate_matvec(raw_u, xn, I, D)
    act = (gate / (np.float32(1.0) + np.exp(-gate)) * up).astype(np.float32)
    y_native = q4k_emulate_matvec(raw_d, act, D, I, add_to_y=x)

    wg = dequant_gguf_q4_k(raw_g, I, D).astype(np.float64)
    wu = dequant_gguf_q4_k(raw_u, I, D).astype(np.float64)
    wd = dequant_gguf_q4_k(raw_d, D, I).astype(np.float64)
    xn64 = xn.astype(np.float64)
    act64 = (
        (wg @ xn64) / (1.0 + np.exp(-(wg @ xn64))) * (wu @ xn64)
    )
    ref_native = (x.astype(np.float64) + wd @ act64).astype(np.float32)
    gate_native = q4k_gate_result(y_native, ref_native)

    # Mixed variant: q4k gate/up -> quantized activation -> lev-Q4_0 down.
    w_down = rng.standard_normal((D, I)).astype(np.float32) * np.float32(0.05)
    pw_d, sc_d = _lev_q4_pack(w_down)
    q_act, s_act = _lev_q4_quantize_act(act)
    y_mixed = _lev_q4_matvec(pw_d, sc_d, q_act, s_act, D, I) + x
    w_dq = _lev_q4_dequant(pw_d, sc_d, D, I).astype(np.float64)
    act_q_deq = (q_act.astype(np.float32) * s_act[:, None]).reshape(-1).astype(np.float64)
    ref_mixed = (x.astype(np.float64) + w_dq @ act_q_deq).astype(np.float32)
    gate_mixed = q4k_gate_result(y_mixed, ref_mixed)

    # All-native dp4a: the norm/attention producers write only the int8
    # quant buffers, and every q4k matvec consumes them.
    xn_act = _q4k_dequant_act(xn)
    gate_q = q4k_emulate_matvec_dp4a(raw_g, xn, I, D)
    up_q = q4k_emulate_matvec_dp4a(raw_u, xn, I, D)
    act_q = (gate_q / (np.float32(1.0) + np.exp(-gate_q)) * up_q).astype(
        np.float32
    )
    y_native_q = q4k_emulate_matvec_dp4a(
        raw_d, act_q, D, I, add_to_y=x
    )
    gate_ref_q = wg @ xn_act
    up_ref_q = wu @ xn_act
    act_ref_q = (
        (gate_ref_q / (1.0 + np.exp(-gate_ref_q)) * up_ref_q)
        .astype(np.float32)
        .astype(np.float64)
    )
    ref_native_q = (
        x.astype(np.float64) + wd @ _q4k_dequant_act(act_ref_q.astype(np.float32))
    ).astype(np.float32)
    gate_native_q = q4k_gate_result(y_native_q, ref_native_q)

    # Mixed dp4a: q4k gate/up (int8) -> quantized activation -> lev-Q4_0 down.
    q_act_q, s_act_q = _lev_q4_quantize_act(act_q)
    y_mixed_q = (
        _lev_q4_matvec(
            pw_d, sc_d, q_act_q, s_act_q, D, I
        )
        + x
    )
    act_q_deq = (
        q_act_q.astype(np.float32) * s_act_q[:, None]
    ).reshape(-1).astype(np.float64)
    ref_mixed_q = (
        x.astype(np.float64) + w_dq @ act_q_deq
    ).astype(np.float32)
    gate_mixed_q = q4k_gate_result(y_mixed_q, ref_mixed_q)

    return {
        "pass": bool(
            gate_native["pass"]
            and gate_mixed["pass"]
            and gate_native_q["pass"]
            and gate_mixed_q["pass"]
        ),
        "native": gate_native,
        "mixed_down_q4_0": gate_mixed,
        "native_dp4a": gate_native_q,
        "mixed_dp4a_down_q4_0": gate_mixed_q,
        "shape": {"hidden": D, "intermediate": I},
    }


def _lev_q4_pack(
    w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack fp32 weights into lev-Q4_0 (host copy of quantize_f32_to_lev_q4)."""
    m, k = w.shape
    wg = np.asarray(w, dtype=np.float32).reshape(m, k // 32, 32)
    amax = np.max(np.abs(wg), axis=2, keepdims=True)
    sc_raw = np.where(
        amax > 0.0, amax / np.float32(7.0), np.float32(1.0)
    ).astype(np.float32)
    q = (
        np.clip(np.rint(wg / sc_raw), -8, 7).astype(np.int8) + np.int8(8)
    ).view(np.uint8)
    pw = (q[:, :, 0::2] | (q[:, :, 1::2] << np.uint8(4))).reshape(m, k // 2)
    return np.ascontiguousarray(pw), np.ascontiguousarray(
        sc_raw.reshape(m, k // 32)
    )


def q4k_native_path_selftest(cuda_src: Optional[str] = None) -> Dict[str, Any]:
    """Run every offline native-path check; raise AssertionError on failure."""
    # 1. q4k_matvec fused epilogue math vs the dequant oracle.
    rng = np.random.default_rng(0x51C6)
    epilogue_records: List[Dict[str, Any]] = []
    for m, k in ((5, 512), (8, 768)):
        raw = make_synthetic_q4k_weights(m, k, seed=0xC6 + m * 7919 + k)
        x = rng.standard_normal(k).astype(np.float32)
        bias = (rng.standard_normal(m) * np.float32(0.25)).astype(np.float32)
        y0 = rng.standard_normal(m).astype(np.float32)
        base = q4k_matvec_oracle(raw, x, m, k)
        variants = {
            "plain": (None, None, base),
            "bias": (bias, None, (base + bias).astype(np.float32)),
            "add_to_y": (None, y0, (base + y0).astype(np.float32)),
            "bias_add_to_y": (
                bias,
                y0,
                (base + bias + y0).astype(np.float32),
            ),
        }
        for name, (b, y_init, ref) in variants.items():
            results = []
            for r in (2, 4, 8):
                y = q4k_emulate_matvec(
                    raw, x, m, k, rows_per_warp=r, bias=b, add_to_y=y_init
                )
                gate = q4k_gate_result(y, ref)
                assert gate["pass"], (
                    f"q4k fused epilogue {name} m={m} k={k} R={r} "
                    f"failed vs dequant oracle: {gate}"
                )
                results.append(y)
            # R only changes the warp -> row partition; the host math must be
            # R-independent (the device op gate covers the launch variants).
            for y in results[1:]:
                assert np.array_equal(results[0], y), (
                    f"q4k emulator must be R-independent ({name}, {m}x{k})"
                )
            epilogue_records.append(
                {"m": m, "k": k, "variant": name, "pass": True}
            )

    # 1b. Cycle 7 dp4a epilogue math vs the int8-activation dequant oracle.
    dp4a_records: List[Dict[str, Any]] = []
    for m, k in ((5, 512), (8, 768)):
        raw = make_synthetic_q4k_weights(m, k, seed=0xD4 + m * 7919 + k)
        x = rng.standard_normal(k).astype(np.float32)
        bias = (rng.standard_normal(m) * np.float32(0.25)).astype(np.float32)
        y0 = rng.standard_normal(m).astype(np.float32)
        base = q4k_dp4a_oracle(raw, x, m, k)
        variants = {
            "plain": (None, None, base),
            "bias": (bias, None, (base + bias).astype(np.float32)),
            "add_to_y": (None, y0, (base + y0).astype(np.float32)),
            "bias_add_to_y": (
                bias,
                y0,
                (base + bias + y0).astype(np.float32),
            ),
        }
        for name, (b, y_init, ref) in variants.items():
            results = []
            for r in (2, 4, 8):
                y = q4k_emulate_matvec_dp4a(
                    raw, x, m, k, rows_per_warp=r, bias=b, add_to_y=y_init
                )
                gate = q4k_gate_result(y, ref)
                assert gate["pass"], (
                    f"q4k dp4a epilogue {name} m={m} k={k} R={r} failed "
                    f"vs the int8-activation oracle: {gate}"
                )
                results.append(y)
            for y in results[1:]:
                assert np.array_equal(results[0], y), (
                    f"q4k dp4a emulator must be R-independent "
                    f"({name}, {m}x{k})"
                )
            dp4a_records.append(
                {"m": m, "k": k, "variant": name, "pass": True}
            )

    # 2. Dispatch write-set validation over every binding mix, fuse mode and
    #    variant (fp32/dp4a).
    dispatch = q4km_dispatch_check()
    assert dispatch["pass"], f"native dispatch check failed: {dispatch}"
    # Negative control: replay the pre-fix dispatch for a native Q4_K Wo.
    # The old plain fused attention kernel wrote only the int8 copy when
    # head_dim % 32 == 0, so the native Wo read an unwritten fp32 buffer.
    # The write-set rule must reject exactly that (this is the run-3 root
    # cause, kept as a regression guard for the check itself).
    legacy_steps = [
        (
            step,
            reads,
            (("quant",) if step == "attn_decode_gqa_quant_f32" else writes),
        )
        for step, reads, writes in q4km_dispatch_trace({"wo": "q4k"}, 1)
    ]
    legacy_failures = _q4km_trace_failures({"wo": "q4k"}, 1, legacy_steps)
    assert any("attn_out" in f for f in legacy_failures), (
        "dispatch write-set check must reject the pre-fix attention "
        f"write set: {legacy_failures}"
    )
    # Negative control (cycle 7): a dp4a native Wo fed by the fp32-writing
    # attention variant must be rejected; the dp4a kernel reads the int8
    # buffer, so the fp32 attn_out write is the wrong dataflow.
    dp4a_steps = q4km_dispatch_trace({"wo": "q4k"}, 1, variant="dp4a")
    dp4a_legacy = [
        (
            "attn_decode_gqa_quant_f32" if step == "attn_decode_gqa_quant" else step,
            reads,
            writes,
        )
        for step, reads, writes in dp4a_steps
    ]
    dp4a_failures = _q4km_trace_failures(
        {"wo": "q4k"}, 1, dp4a_legacy, "dp4a"
    )
    assert any("attn_decode_gqa_quant" in f for f in dp4a_failures), (
        "dispatch check must reject a dp4a Wo fed by the fp32 attention "
        f"variant: {dp4a_failures}"
    )
    # Negative control (cycle 7): a dp4a q4k matvec reading the fp32 xn
    # buffer must be rejected by the dtype rule.
    dp4a_bad_steps = [
        (
            step,
            (("xn",) if step.startswith("q4k_") else reads),
            writes,
        )
        for step, reads, writes in dp4a_steps
    ]
    dp4a_bad_failures = _q4km_trace_failures(
        {"wo": "q4k"}, 1, dp4a_bad_steps, "dp4a"
    )
    assert any("non-int8" in f for f in dp4a_bad_failures), (
        "dispatch dtype check must reject a dp4q matvec reading fp32 xn: "
        f"{dp4a_bad_failures}"
    )

    # 3. The CUDA source must select the fp32 attention variant for a
    #    native Q4_K Wo (this is the exact first-T4 failure).
    source: Dict[str, Any] = {"pass": True, "skipped": True}
    if cuda_src is not None:
        source = q4km_cuda_dispatch_source_check(cuda_src)
        assert source["pass"], f"native dispatch source check failed: {source}"
        # Negative control: replacing the fp32-writing attention launch with
        # the plain kernel (the pre-fix dispatch) must fail the source check.
        mutant = cuda_src.replace(
            "attn_decode_gqa_quant_f32<<<", "attn_decode_gqa_quant<<<"
        )
        assert mutant != cuda_src, "source negative control did not apply"
        mutant_result = q4km_cuda_dispatch_source_check(mutant)
        assert not mutant_result["pass"], (
            "source check must reject the pre-fix attention dispatch: "
            f"{mutant_result}"
        )
        # Negative control (cycle 7): flipping the fp32 attention guard to
        # dp4a must fail, because a dp4a Wo must use the quant-only
        # attention kernel.
        mutant_dp4a = cuda_src.replace(
            "lw.wo_q4k != nullptr && q4k_variant == 0",
            "lw.wo_q4k != nullptr && q4k_variant != 0",
        )
        assert mutant_dp4a != cuda_src, "dp4a guard negative control did not apply"
        mutant_dp4a_result = q4km_cuda_dispatch_source_check(mutant_dp4a)
        assert not mutant_dp4a_result["pass"], (
            "source check must reject the flipped dp4a attention guard: "
            f"{mutant_dp4a_result}"
        )
        # Negative control (cycle 7): removing the dp4a SwiGLU guard must
        # fail (the fp32 SwiGLU would be used for an int8 down).
        mutant_swig = cuda_src.replace(
            "if (q4k_variant != 0)", "if (q4k_variant == 0)"
        )
        assert mutant_swig != cuda_src, "dp4a SwiGLU negative control did not apply"
        mutant_swig_result = q4km_cuda_dispatch_source_check(mutant_swig)
        assert not mutant_swig_result["pass"], (
            "source check must reject the flipped dp4a SwiGLU guard: "
            f"{mutant_swig_result}"
        )

    # 4. Native-path MLP math vs dequant oracle (fp32 and dp4a, all-native
    #    and mixed Q4_0 down).
    mlp = q4km_fused_mlp_check()
    assert mlp["pass"], f"native MLP path check failed: {mlp}"

    print(
        "  [ok] Cycle 6 q4k_matvec fused epilogue math vs dequant oracle "
        "(bias/add_to_y, R=2/4/8)"
    )
    print(
        "  [ok] Cycle 7 q4k_matvec dp4a epilogue math vs the int8-activation "
        "oracle (bias/add_to_y, R=2/4/8)"
    )
    print(
        "  [ok] Cycle 6/7 native dispatch: fp32 and int8 activation flows "
        f"covered for {dispatch['traces']} binding/fuse/variant traces"
    )
    if not source.get("skipped"):
        print(
            "  [ok] Cycle 6/7 native dispatch source: fp32/dp4a attention and "
            "SwiGLU variants are guarded per q4k_variant"
        )
    print(
        "  [ok] Cycle 6/7 native MLP path vs dequant oracle (fp32/dp4a, "
        "all-native and mixed Q4_0 down)"
    )
    return {
        "epilogue": epilogue_records,
        "epilogue_dp4a": dp4a_records,
        "dispatch": dispatch,
        "source": source,
        "mlp": mlp,
    }
