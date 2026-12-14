"""M2 TPU prototype: fused bf16 transformer decode step vs per-op baseline.

Gating evidence (Colab TPU v5e, 2026-12-12, m2_probe.py):
  - Execution model: step-level fused jax.jit beats per-op jit dispatch across
    4-block MLP steps by 1.17x / 1.54x / 1.59x at B=1/8/32 (407.5 / 521.6 /
    474.7 GB/s weight BW). Single-block B=1 is the only case per-op wins.
  - Numerics: bf16 first. Int8 weight-only beats bf16 only at B=1 (181.4 vs
    250.4 us) and loses at B=8/32 (245.2/217.2 vs 191.1/162.4 us) on dequant
    cost.
  - Tolerance scale: single MLP block bf16 vs float32 reference max abs error
    is 0.0354, requiring an explicit bf16 step tolerance rather than 1e-3.

This prototype implements the first M2 slice:
  1. Consumes a canonical lev-catalog-1 Program (op semantics / numerics /
     weight layout axes from M0) covering rmsnorm, dense q/k/v/o/gate/up/down
     matvec projections, attn_prep (QK-norm, RoPE, static KV write),
     attn_decode (static-masked GQA decode), and swiglu across L layers.
  2. Compiles ONE fused jax.jit step with donated KV cache state for static
     padded buckets B=1/8/32 (no per-op dispatch inside the step).
  3. Compiles and times a fair per-op jax.jit baseline walking the exact same
     catalog Program (donated per-layer KV updates, single end-of-step sync)
     so the fused-step claim stays falsifiable.
  4. Records compile time (.lower().compile()) separately from steady-state
     step time, runs a float32 reference + KV-mutation + padding-isolation
     fixture gate, measures padding waste at B=8/32, and emits a
     lev-manifest-1 JSON block between MANIFEST_JSON_BEGIN / MANIFEST_JSON_END.

Run on Colab TPU v5e via:
  colab exec -f tools/tpu-prototype/m2_step.py

Optional offline check (catalog validation + float32/bf16 reference math only,
no fake manifest emitted):
  python3 tools/tpu-prototype/m2_step.py --catalog-selftest
"""

from dataclasses import dataclass
import hashlib
import json
import math
import os
import sys
import time

import numpy as np


# ---------------------------------------------------------------------- config
CATALOG_FORMAT = "lev-catalog-1"
MANIFEST_FORMAT = "lev-manifest-1"
PROVIDER_NAME = "tpu-jax-prototype"
PROVIDER_VERSION = "m2-step-1"
GATE_VERSION = "gate-m2-bf16-step-f32-ref-2"

LAYERS = int(os.environ.get("LEV_LAYERS", "4"))
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 6144
NUM_Q_HEADS = 16
NUM_KV_HEADS = 4
HEAD_DIM = 128
MAX_PAST = int(os.environ.get("LEV_MAX_PAST", "1024"))
BUCKETS = tuple(
    sorted(int(x) for x in os.environ.get("LEV_BUCKETS", "1,8,32").split(",") if x.strip())
)
EPS = 1e-6
ROPE_THETA = 10000.0
SEED = 0

WARMUP = int(os.environ.get("LEV_WARMUP", "10"))
ITERS = int(os.environ.get("LEV_ITERS", "50"))
MARGIN_BP = 500
TPU_V5E_PEAK_BPS = 819e9  # informational roofline reference only

# Explicit bf16 step tolerances anchored in IEEE/bfloat16 ULP arithmetic:
# - bf16 has 7 explicit mantissa bits -> machine epsilon eps = 2^-7 = 0.0078125.
# - In binade [2^e, 2^(e+1)), 1 bf16 ULP = 2^(e - 7):
#     [2, 4):  1 ULP = 2^-6 = 0.015625  (B=1 observed max |y| = 3.90)
#     [4, 8):  1 ULP = 2^-5 = 0.031250  (B=8/32 observed max |y| = 4.27, |kv| = 4.77)
#     [8, 16): 1 ULP = 2^-4 = 0.062500  (1 ULP near 8.0; SwiGLU ffn_act reaches ~10.5)
# - Against the exact float32 reference, 4-layer residual propagation (~49 ops)
#   yields max abs 0.056 for per-op (bf16 rounded at every HBM op boundary) and
#   0.009-0.031 for XLA fused (f32 retained across fused epilogues), with rel-L2
#   ~0.005. Setting abs <= 0.10, rel-L2 <= 0.015 (~2 * eps), and kv_abs <= 0.08
#   catches any semantic/layout/mask bug while accommodating honest bf16 tails.
# - For fused-vs-perop parity (and cross-bucket B=1 parity), a fixed 0.05 raw-abs
#   cap is mathematically inconsistent with the f32-ref gate: even an exact float32
#   oracle rounded once to bf16 (y[0,860]: 3.89710 -> 3.890625) differs from per-op
#   (3.953125, +0.05602 drift across 49 bf16 boundaries) by 0.06250 (4 ULP in [2,4),
#   2 ULP in [4,8), 1 ULP near 8.0), so fixed 0.05 rejects fused for being MORE
#   accurate than per-op. We instead enforce a scale-aware two-part relative gate:
#     1. rel_l2 = ||a - b||_2 / (max(||a||_2, ||b||_2) + 1e-12) <= 0.015 (~2 * eps)
#        Catches global drift (observed/simulated ~0.004-0.006).
#     2. rel_linf = max_abs / max(max_mag, 1.0) <= 3 * eps = 0.0234375:
#        - unit/small scale (max_mag <= 1.0): abs cap = 0.0234 (>2x tighter than 0.05)
#        - B=1 (max_mag = 3.95):              abs cap = 0.0927 (v5e 0.04688 -> 0.0119)
#        - B=8/32 (max_mag = 4.28):           abs cap = 0.1003 (v5e 0.06250 -> 0.0146)
#        - near 8.0 (1 ULP = 0.0625):         abs cap = 0.1875 (3 bf16 ULP)
#        Catches single-element outliers that rel_l2 alone could mask while staying
#        consistent with BF16_ABS_TOL=0.10 and bf16 ULP scaling.
BF16_EPS = 2.0**-7  # 0.0078125 (7-bit mantissa machine epsilon)
BF16_ABS_TOL = 0.10
BF16_REL_L2_TOL = 0.015
BF16_KV_ABS_TOL = 0.08
FUSED_VS_PEROP_REL_L2_TOL = BF16_REL_L2_TOL  # 0.015 (~2 * BF16_EPS)
FUSED_VS_PEROP_REL_LINF_TOL = 3.0 * BF16_EPS  # 0.0234375 (3 * 2^-7)


@dataclass(frozen=True)
class ModelConfig:
    layers: int = LAYERS
    hidden_size: int = HIDDEN_SIZE
    intermediate_size: int = INTERMEDIATE_SIZE
    num_q_heads: int = NUM_Q_HEADS
    num_kv_heads: int = NUM_KV_HEADS
    head_dim: int = HEAD_DIM
    max_past: int = MAX_PAST
    eps: float = EPS
    rope_theta: float = ROPE_THETA

    @property
    def gqa_group(self) -> int:
        assert self.num_q_heads % self.num_kv_heads == 0
        return self.num_q_heads // self.num_kv_heads


# ----------------------------------------------------------- lev-catalog-1 IR
VALID_OPS = {
    "embed",
    "rmsnorm",
    "matvec",
    "swiglu",
    "ssm_conv",
    "ssm_qk_norm",
    "ssm_delta",
    "attn_prep",
    "attn_decode",
    "argmax",
}
LAYER_OPS = {"ssm_conv", "ssm_qk_norm", "ssm_delta", "attn_prep", "attn_decode"}
NO_NUMERICS_OPS = {"embed", "argmax"}
OP_WEIGHT_ROLES = {
    "embed": ("weight",),
    "rmsnorm": ("weight",),
    "matvec": ("weight",),
    "ssm_conv": ("weight",),
    "ssm_delta": ("dt_bias", "a", "norm"),
    "attn_prep": ("q_norm", "k_norm"),
    "swiglu": (),
    "ssm_qk_norm": (),
    "attn_decode": (),
    "argmax": (),
}
VALID_LAYOUTS = {"single", "ragged", "paged", "padded_static"}
VALID_DTYPES = {"f32", "f16", "bf16", "int8_grouped"}
VALID_TOLERANCES = {"exact", "one_ulp", "quantized"}
VALID_WEIGHT_LAYOUTS = {
    "gguf_blocks",
    "f32",
    "bf16_row_major",
    "int8_weight_only",
    "provider_tiled",
}


@dataclass(frozen=True)
class CatalogNumerics:
    activation: str
    accumulation: str
    tolerance: str


@dataclass(frozen=True)
class CatalogWeightRef:
    role: str
    name: str
    layout: str


@dataclass(frozen=True)
class CatalogNode:
    op: str
    layer: int | None
    numerics: CatalogNumerics | None
    weights: tuple[CatalogWeightRef, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class CatalogBucket:
    columns: int
    layout: str
    max_past: int


@dataclass(frozen=True)
class CatalogProgram:
    bucket: CatalogBucket
    nodes: tuple[CatalogNode, ...]

    def validate(self, external_inputs: tuple[str, ...] = ("residual",)) -> None:
        if self.bucket.columns <= 0:
            raise ValueError("bucket columns must be positive")
        if self.bucket.max_past <= 0:
            raise ValueError("bucket max_past must be positive")
        if self.bucket.layout not in VALID_LAYOUTS:
            raise ValueError(f"invalid bucket layout: {self.bucket.layout}")
        if not self.nodes:
            raise ValueError("catalog program has no nodes")

        produced = set(external_inputs)
        for idx, node in enumerate(self.nodes):
            if node.op not in VALID_OPS:
                raise ValueError(f"node {idx}: unknown catalog op {node.op}")
            needs_layer = node.op in LAYER_OPS
            if needs_layer and node.layer is None:
                raise ValueError(f"node {idx}: catalog op {node.op} requires a layer")
            if not needs_layer and node.layer is not None:
                raise ValueError(f"node {idx}: catalog op {node.op} must not carry a layer")
            needs_num = node.op not in NO_NUMERICS_OPS
            if needs_num and node.numerics is None:
                raise ValueError(f"node {idx}: catalog op {node.op} requires numerics")
            if not needs_num and node.numerics is not None:
                raise ValueError(f"node {idx}: catalog op {node.op} must not carry numerics")
            if node.numerics is not None:
                if node.numerics.activation not in VALID_DTYPES:
                    raise ValueError(f"node {idx}: invalid activation dtype")
                if node.numerics.accumulation not in VALID_DTYPES:
                    raise ValueError(f"node {idx}: invalid accumulation dtype")
                if node.numerics.tolerance not in VALID_TOLERANCES:
                    raise ValueError(f"node {idx}: invalid tolerance class")

            required_roles = OP_WEIGHT_ROLES[node.op]
            for role in required_roles:
                count = sum(1 for w in node.weights if w.role == role)
                if count == 0:
                    raise ValueError(f"node {idx}: op {node.op} missing weight role {role}")
                if count > 1:
                    raise ValueError(f"node {idx}: op {node.op} repeats weight role {role}")
            for w in node.weights:
                if w.role not in required_roles:
                    raise ValueError(f"node {idx}: op {node.op} unknown weight role {w.role}")
                if not w.name:
                    raise ValueError(f"node {idx}: op {node.op} empty weight name")
                if w.layout not in VALID_WEIGHT_LAYOUTS:
                    raise ValueError(f"node {idx}: op {node.op} invalid weight layout {w.layout}")

            for name in node.inputs + node.outputs:
                if not name:
                    raise ValueError(f"node {idx}: op {node.op} empty operand name")
            for inp in node.inputs:
                if inp not in produced:
                    raise ValueError(f"node {idx} ({node.op}): reads unproduced value {inp}")
            produced.update(node.outputs)

    def op_inventory(self) -> list[str]:
        return sorted({node.op for node in self.nodes})

    def to_canonical_json(self, external_inputs: tuple[str, ...] = ("residual",)) -> str:
        """Exact lev-catalog-1 canonical JSON matching rust/crates/lev-catalog/src/canonical.rs."""
        self.validate(external_inputs=external_inputs)

        def esc(s: str) -> str:
            out = ['"']
            for ch in s:
                code = ord(ch)
                if ch == '"':
                    out.append('\\"')
                elif ch == "\\":
                    out.append("\\\\")
                elif ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    out.append("\\r")
                elif ch == "\t":
                    out.append("\\t")
                elif code < 0x20:
                    out.append(f"\\u{code:04x}")
                else:
                    out.append(ch)
            out.append('"')
            return "".join(out)

        def str_list(items: tuple[str, ...]) -> str:
            return "[" + ",".join(esc(x) for x in items) + "]"

        parts = [
            '{"format":',
            esc(CATALOG_FORMAT),
            ',"bucket":{"columns":',
            str(self.bucket.columns),
            ',"layout":',
            esc(self.bucket.layout),
            ',"max_past":',
            str(self.bucket.max_past),
            '},"nodes":[',
        ]
        for idx, node in enumerate(self.nodes):
            if idx > 0:
                parts.append(",")
            parts.append('{"op":')
            parts.append(esc(node.op))
            parts.append(',"layer":')
            parts.append("null" if node.layer is None else str(node.layer))
            parts.append(',"numerics":')
            if node.numerics is None:
                parts.append("null")
            else:
                parts.append(
                    '{"activation":'
                    + esc(node.numerics.activation)
                    + ',"accumulation":'
                    + esc(node.numerics.accumulation)
                    + ',"tolerance":'
                    + esc(node.numerics.tolerance)
                    + "}"
                )
            weights_sorted = sorted(node.weights, key=lambda w: (w.role, w.name, w.layout))
            parts.append(',"weights":[')
            for w_idx, w in enumerate(weights_sorted):
                if w_idx > 0:
                    parts.append(",")
                parts.append(
                    '{"role":'
                    + esc(w.role)
                    + ',"name":'
                    + esc(w.name)
                    + ',"layout":'
                    + esc(w.layout)
                    + "}"
                )
            parts.append('],"inputs":')
            parts.append(str_list(node.inputs))
            parts.append(',"outputs":')
            parts.append(str_list(node.outputs))
            parts.append("}")
        parts.append("]}")
        return "".join(parts)

    def digest(self, external_inputs: tuple[str, ...] = ("residual",)) -> str:
        raw = self.to_canonical_json(external_inputs=external_inputs).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def build_decode_program(columns: int, cfg: ModelConfig) -> CatalogProgram:
    """Build the canonical lev-catalog-1 decode step program for one static bucket.

    Note on catalog expressiveness:
      - Tolerance uses existing lev-catalog-1 enum 'one_ulp' without extending
        the format; the step-level bf16 gate tolerances are recorded in the
        qualification manifest.
      - External input is 'residual' (layer-stack subprogram without embed).
    """
    num = CatalogNumerics(activation="bf16", accumulation="f32", tolerance="one_ulp")
    w_layout = "bf16_row_major"

    def wref(role: str, name: str) -> CatalogWeightRef:
        return CatalogWeightRef(role=role, name=name, layout=w_layout)

    nodes: list[CatalogNode] = []
    for layer in range(cfg.layers):
        # Pre-attention rmsnorm (layers > 0 absorb previous layer's FFN residual add)
        if layer == 0:
            nodes.append(
                CatalogNode(
                    op="rmsnorm",
                    layer=None,
                    numerics=num,
                    weights=(wref("weight", f"blk.{layer}.attn_norm"),),
                    inputs=("residual",),
                    outputs=("norm_out",),
                )
            )
        else:
            nodes.append(
                CatalogNode(
                    op="rmsnorm",
                    layer=None,
                    numerics=num,
                    weights=(wref("weight", f"blk.{layer}.attn_norm"),),
                    inputs=("residual", "down_out"),
                    outputs=("residual", "norm_out"),
                )
            )
        # Q, K, V dense projections
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.attn_q"),),
                inputs=("norm_out",),
                outputs=("q_raw",),
            )
        )
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.attn_k"),),
                inputs=("norm_out",),
                outputs=("k_raw",),
            )
        )
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.attn_v"),),
                inputs=("norm_out",),
                outputs=("v_raw",),
            )
        )
        # QK-norm, RoPE, and static KV cache write (mutates KV state for layer)
        nodes.append(
            CatalogNode(
                op="attn_prep",
                layer=layer,
                numerics=num,
                weights=(
                    wref("q_norm", f"blk.{layer}.attn_q_norm"),
                    wref("k_norm", f"blk.{layer}.attn_k_norm"),
                ),
                inputs=("q_raw", "k_raw", "v_raw"),
                outputs=("q_prep",),
            )
        )
        # Static-masked GQA decode attention over layer KV cache
        nodes.append(
            CatalogNode(
                op="attn_decode",
                layer=layer,
                numerics=num,
                weights=(),
                inputs=("q_prep",),
                outputs=("attn_out",),
            )
        )
        # Output projection
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.attn_output"),),
                inputs=("attn_out",),
                outputs=("o_out",),
            )
        )
        # Post-attention residual add + FFN rmsnorm
        nodes.append(
            CatalogNode(
                op="rmsnorm",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.ffn_norm"),),
                inputs=("residual", "o_out"),
                outputs=("residual", "norm_out"),
            )
        )
        # SwiGLU MLP: gate, up, swiglu, down
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.ffn_gate"),),
                inputs=("norm_out",),
                outputs=("gate_out",),
            )
        )
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.ffn_up"),),
                inputs=("norm_out",),
                outputs=("up_out",),
            )
        )
        nodes.append(
            CatalogNode(
                op="swiglu",
                layer=None,
                numerics=num,
                weights=(),
                inputs=("gate_out", "up_out"),
                outputs=("ffn_act",),
            )
        )
        nodes.append(
            CatalogNode(
                op="matvec",
                layer=None,
                numerics=num,
                weights=(wref("weight", f"blk.{layer}.ffn_down"),),
                inputs=("ffn_act",),
                outputs=("down_out",),
            )
        )

    # Final residual add + output rmsnorm
    nodes.append(
        CatalogNode(
            op="rmsnorm",
            layer=None,
            numerics=num,
            weights=(wref("weight", "output_norm"),),
            inputs=("residual", "down_out"),
            outputs=("residual", "hidden_out"),
        )
    )

    program = CatalogProgram(
        bucket=CatalogBucket(columns=columns, layout="padded_static", max_past=cfg.max_past),
        nodes=tuple(nodes),
    )
    program.validate(external_inputs=("residual",))
    return program


# ------------------------------------------- exact bf16 rounding & fixtures
def np_round_to_bf16(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16.

    Returns (f32_exact_bf16_values, uint16_raw_bf16_bits).
    """
    x32 = np.ascontiguousarray(arr, dtype=np.float32)
    u = x32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u_rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    f32_val = u_rounded.view(np.float32).copy()
    nan_mask = np.isnan(x32)
    if np.any(nan_mask):
        f32_val = np.where(nan_mask, np.float32(np.nan), f32_val)
    bf16_bits = (f32_val.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    return f32_val, bf16_bits


def build_weights_host(cfg: ModelConfig, seed: int = SEED):
    """Materialize deterministic bf16-rounded weights on host and hash their bytes."""
    rng = np.random.default_rng(seed)
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    q_dim = cfg.num_q_heads * cfg.head_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    s_h = 1.0 / math.sqrt(h)
    s_o = 1.0 / math.sqrt(q_dim * 2 * cfg.layers)
    s_d = 1.0 / math.sqrt(inter * 2 * cfg.layers)

    weights_f32: dict[str, np.ndarray] = {}
    weight_hasher = hashlib.sha256()

    def add_w(name: str, raw: np.ndarray) -> None:
        val_f32, bits_u16 = np_round_to_bf16(raw)
        weights_f32[name] = val_f32
        weight_hasher.update(name.encode("utf-8"))
        weight_hasher.update(b"\x00")
        weight_hasher.update(bits_u16.tobytes())

    for layer in range(cfg.layers):
        add_w(f"blk.{layer}.attn_norm", 1.0 + rng.standard_normal((h,)).astype(np.float32) * 0.05)
        add_w(f"blk.{layer}.attn_q", rng.standard_normal((h, q_dim)).astype(np.float32) * s_h)
        add_w(f"blk.{layer}.attn_k", rng.standard_normal((h, kv_dim)).astype(np.float32) * s_h)
        add_w(f"blk.{layer}.attn_v", rng.standard_normal((h, kv_dim)).astype(np.float32) * s_h)
        add_w(
            f"blk.{layer}.attn_q_norm",
            1.0 + rng.standard_normal((cfg.head_dim,)).astype(np.float32) * 0.05,
        )
        add_w(
            f"blk.{layer}.attn_k_norm",
            1.0 + rng.standard_normal((cfg.head_dim,)).astype(np.float32) * 0.05,
        )
        add_w(f"blk.{layer}.attn_output", rng.standard_normal((q_dim, h)).astype(np.float32) * s_o)
        add_w(f"blk.{layer}.ffn_norm", 1.0 + rng.standard_normal((h,)).astype(np.float32) * 0.05)
        add_w(f"blk.{layer}.ffn_gate", rng.standard_normal((h, inter)).astype(np.float32) * s_h)
        add_w(f"blk.{layer}.ffn_up", rng.standard_normal((h, inter)).astype(np.float32) * s_h)
        add_w(f"blk.{layer}.ffn_down", rng.standard_normal((inter, h)).astype(np.float32) * s_d)

    add_w("output_norm", 1.0 + rng.standard_normal((h,)).astype(np.float32) * 0.05)

    weight_names = tuple(sorted(weights_f32.keys()))
    weight_index = {name: idx for idx, name in enumerate(weight_names)}
    weight_bytes = sum(weights_f32[name].size * 2 for name in weight_names)
    return weights_f32, weight_names, weight_index, weight_bytes, weight_hasher.hexdigest()


def build_fixtures_host(cfg: ModelConfig, max_b: int, weight_digest: str, seed: int = SEED + 1):
    """Build deterministic bf16-rounded step inputs and KV caches for up to max_b slots."""
    rng = np.random.default_rng(seed)
    x_f32, x_bits = np_round_to_bf16(rng.standard_normal((max_b, cfg.hidden_size)).astype(np.float32))
    adv_x_f32, _ = np_round_to_bf16(
        rng.standard_normal((max_b, cfg.hidden_size)).astype(np.float32) * 10.0
    )

    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    fix_hasher = hashlib.sha256()
    fix_hasher.update(
        json.dumps(
            {
                "seed": seed,
                "max_b": max_b,
                "layers": cfg.layers,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_q_heads": cfg.num_q_heads,
                "num_kv_heads": cfg.num_kv_heads,
                "head_dim": cfg.head_dim,
                "max_past": cfg.max_past,
                "weight_digest": weight_digest,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    fix_hasher.update(x_bits.tobytes())

    for _ in range(cfg.layers):
        k_f32, k_bits = np_round_to_bf16(
            rng.standard_normal((max_b, cfg.num_kv_heads, cfg.max_past, cfg.head_dim)).astype(
                np.float32
            )
            * 0.5
        )
        v_f32, v_bits = np_round_to_bf16(
            rng.standard_normal((max_b, cfg.num_kv_heads, cfg.max_past, cfg.head_dim)).astype(
                np.float32
            )
            * 0.5
        )
        k_list.append(k_f32)
        v_list.append(v_f32)
        fix_hasher.update(k_bits.tobytes())
        fix_hasher.update(v_bits.tobytes())

    base_pos = min(255, max(0, cfg.max_past // 4))
    span = max(1, cfg.max_past - base_pos)
    positions = np.array(
        [min(base_pos + (b * 23) % span, cfg.max_past - 1) for b in range(max_b)],
        dtype=np.int32,
    )
    fix_hasher.update(positions.tobytes())

    return x_f32, adv_x_f32, tuple(k_list), tuple(v_list), positions, fix_hasher.hexdigest()


# -------------------------------------------- float32 NumPy reference oracle
def _np_stable_sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float32)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _np_apply_rope(x: np.ndarray, positions: np.ndarray, cfg: ModelConfig) -> np.ndarray:
    half = cfg.head_dim // 2
    inv_freq = 1.0 / (
        cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float32) / float(cfg.head_dim))
    )
    angles = positions[:, None].astype(np.float32) * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(np.float32)


def run_reference_f32(
    program: CatalogProgram,
    x_in: np.ndarray,
    k_caches: tuple[np.ndarray, ...],
    v_caches: tuple[np.ndarray, ...],
    positions: np.ndarray,
    valid_mask: np.ndarray,
    weights_f32: dict[str, np.ndarray],
    cfg: ModelConfig,
    simulate_bf16: bool = False,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Evaluate a lev-catalog-1 Program in float32 (or optional bf16 simulation)."""
    cast = (lambda a: np_round_to_bf16(a)[0]) if simulate_bf16 else (lambda a: a.astype(np.float32))
    bsz = x_in.shape[0]
    env: dict[str, np.ndarray] = {"residual": x_in.astype(np.float32).copy()}
    k_out = [k.astype(np.float32).copy() for k in k_caches]
    v_out = [v.astype(np.float32).copy() for v in v_caches]

    t_idx = np.arange(cfg.max_past, dtype=np.int32)[None, :]
    kv_mask = t_idx <= positions[:, None]
    scale = np.float32(1.0 / math.sqrt(cfg.head_dim))

    for node in program.nodes:
        w_by_role = {w.role: weights_f32[w.name] for w in node.weights}
        if node.op == "rmsnorm":
            w = w_by_role["weight"]
            if len(node.inputs) == 1:
                x_f32 = env[node.inputs[0]].astype(np.float32)
                ms = np.mean(x_f32 * x_f32, axis=-1, keepdims=True)
                norm_out = cast(x_f32 / np.sqrt(ms + cfg.eps) * w)
                env[node.outputs[0]] = norm_out
            else:
                res_f32 = env[node.inputs[0]].astype(np.float32) + env[node.inputs[1]].astype(
                    np.float32
                )
                ms = np.mean(res_f32 * res_f32, axis=-1, keepdims=True)
                norm_out = cast(res_f32 / np.sqrt(ms + cfg.eps) * w)
                env[node.outputs[0]] = cast(res_f32)
                env[node.outputs[1]] = norm_out
        elif node.op == "matvec":
            x = env[node.inputs[0]].astype(np.float32)
            w = w_by_role["weight"]
            env[node.outputs[0]] = cast(np.matmul(x, w))
        elif node.op == "attn_prep":
            assert node.layer is not None
            layer = node.layer
            q_raw = env[node.inputs[0]].reshape(bsz, cfg.num_q_heads, cfg.head_dim).astype(
                np.float32
            )
            k_raw = env[node.inputs[1]].reshape(bsz, cfg.num_kv_heads, cfg.head_dim).astype(
                np.float32
            )
            v_raw = env[node.inputs[2]].reshape(bsz, cfg.num_kv_heads, cfg.head_dim).astype(
                np.float32
            )
            qn = (
                q_raw
                / np.sqrt(np.mean(q_raw * q_raw, axis=-1, keepdims=True) + cfg.eps)
                * w_by_role["q_norm"]
            )
            kn = (
                k_raw
                / np.sqrt(np.mean(k_raw * k_raw, axis=-1, keepdims=True) + cfg.eps)
                * w_by_role["k_norm"]
            )
            q_prep = cast(_np_apply_rope(qn, positions, cfg))
            k_rot = cast(_np_apply_rope(kn, positions, cfg))
            v_val = cast(v_raw)
            for b in range(bsz):
                if valid_mask[b]:
                    p = int(positions[b])
                    k_out[layer][b, :, p, :] = k_rot[b]
                    v_out[layer][b, :, p, :] = v_val[b]
            env[node.outputs[0]] = q_prep
        elif node.op == "attn_decode":
            assert node.layer is not None
            layer = node.layer
            q_g = env[node.inputs[0]].reshape(bsz, cfg.num_kv_heads, cfg.gqa_group, cfg.head_dim)
            scores = np.matmul(q_g, np.swapaxes(k_out[layer], -1, -2)) * scale
            masked = np.where(kv_mask[:, None, None, :], scores, -np.inf)
            m = np.max(masked, axis=-1, keepdims=True)
            ex = np.exp(masked - m)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            if simulate_bf16:
                probs = cast(probs)
            attn_g = np.matmul(probs, v_out[layer])
            env[node.outputs[0]] = cast(attn_g.reshape(bsz, cfg.num_q_heads * cfg.head_dim))
        elif node.op == "swiglu":
            gate = env[node.inputs[0]].astype(np.float32)
            up = env[node.inputs[1]].astype(np.float32)
            act = (gate * _np_stable_sigmoid(gate)) * up
            env[node.outputs[0]] = cast(act)
        else:
            raise ValueError(f"unsupported op in reference evaluator: {node.op}")

    return env["hidden_out"], tuple(k_out), tuple(v_out)


# ---------------------------------------------- gate metrics & selection rule
def bf16_ulp(magnitude: float) -> float:
    """1 bf16 ULP at |magnitude|: 2^(floor(log2(|v|)) - 7)."""
    mag = abs(float(magnitude))
    if mag == 0.0:
        return 0.0
    return float(2.0 ** (math.floor(math.log2(mag)) - 7))


def evaluate_parity(
    a: np.ndarray,
    b: np.ndarray,
    rel_l2_tol: float = FUSED_VS_PEROP_REL_L2_TOL,
    rel_linf_tol: float = FUSED_VS_PEROP_REL_LINF_TOL,
) -> dict:
    """Scale-aware bf16 parity check between two candidate outputs (e.g. fused vs per-op)."""
    af = np.asarray(a, dtype=np.float32).ravel()
    bf = np.asarray(b, dtype=np.float32).ravel()
    finite = bool(np.all(np.isfinite(af)) and np.all(np.isfinite(bf)))
    if not finite:
        return {
            "pass": False,
            "finite": False,
            "max_abs": None,
            "max_mag": None,
            "rel_linf": None,
            "rel_l2": None,
            "ulp_at_max_mag": None,
            "max_abs_in_peak_ulps": None,
            "rejection_reason": "non_finite_parity_operand",
        }
    diff = np.abs(af - bf)
    max_abs = float(diff.max()) if diff.size else 0.0
    max_mag = float(max(np.abs(af).max(), np.abs(bf).max())) if diff.size else 0.0
    rel_linf = max_abs / max(max_mag, 1.0)
    denom_l2 = max(float(np.linalg.norm(af)), float(np.linalg.norm(bf))) + 1e-12
    rel_l2 = float(np.linalg.norm(af - bf) / denom_l2) if diff.size else 0.0
    ulp = bf16_ulp(max_mag)
    max_abs_in_peak_ulps = (max_abs / ulp) if ulp > 0.0 else 0.0

    reasons: list[str] = []
    if rel_l2 > rel_l2_tol:
        reasons.append(f"rel_l2 {rel_l2:.5f} > {rel_l2_tol}")
    if rel_linf > rel_linf_tol:
        reasons.append(
            f"rel_linf {rel_linf:.5f} > {rel_linf_tol:.7f} "
            f"(max_abs={max_abs:.5f}, max_mag={max_mag:.4f})"
        )
    return {
        "pass": bool(len(reasons) == 0),
        "finite": True,
        "max_abs": round(max_abs, 6),
        "max_mag": round(max_mag, 6),
        "rel_linf": round(rel_linf, 6),
        "rel_l2": round(rel_l2, 6),
        "ulp_at_max_mag": round(ulp, 6),
        "max_abs_in_peak_ulps": round(max_abs_in_peak_ulps, 2),
        "rejection_reason": "; ".join(reasons) if reasons else None,
    }


def evaluate_gate(
    got_y: np.ndarray,
    got_k: tuple[np.ndarray, ...],
    got_v: tuple[np.ndarray, ...],
    ref_y: np.ndarray,
    ref_k: tuple[np.ndarray, ...],
    ref_v: tuple[np.ndarray, ...],
    init_k: tuple[np.ndarray, ...],
    init_v: tuple[np.ndarray, ...],
    positions: np.ndarray,
    valid_mask: np.ndarray,
) -> dict:
    finite = bool(
        np.all(np.isfinite(got_y))
        and all(np.all(np.isfinite(k)) for k in got_k)
        and all(np.all(np.isfinite(v)) for v in got_v)
    )
    active = valid_mask.astype(bool)
    gy = got_y[active]
    ry = ref_y[active]
    diff_y = np.abs(gy - ry)
    y_max_abs = float(diff_y.max()) if gy.size else 0.0
    ref_max = float(np.abs(ry).max()) if ry.size else 0.0
    y_rel_linf = y_max_abs / (ref_max + 1e-12)
    y_rel_l2 = float(np.linalg.norm(gy - ry) / (np.linalg.norm(ry) + 1e-12)) if gy.size else 0.0

    kv_written_max = 0.0
    kv_untouched_max = 0.0
    bsz = positions.shape[0]
    for layer in range(len(got_k)):
        k_diff_init = np.abs(got_k[layer] - init_k[layer])
        v_diff_init = np.abs(got_v[layer] - init_v[layer])
        for b in range(bsz):
            if active[b]:
                p = int(positions[b])
                kv_written_max = max(
                    kv_written_max,
                    float(np.abs(got_k[layer][b, :, p, :] - ref_k[layer][b, :, p, :]).max()),
                    float(np.abs(got_v[layer][b, :, p, :] - ref_v[layer][b, :, p, :]).max()),
                )
                k_diff_init[b, :, p, :] = 0.0
                v_diff_init[b, :, p, :] = 0.0
        kv_untouched_max = max(
            kv_untouched_max,
            float(k_diff_init.max()),
            float(v_diff_init.max()),
        )

    reasons: list[str] = []
    if not finite:
        reasons.append("non_finite_output_or_kv")
    if y_max_abs > BF16_ABS_TOL:
        reasons.append(f"y_max_abs {y_max_abs:.4f} > {BF16_ABS_TOL}")
    if y_rel_l2 > BF16_REL_L2_TOL:
        reasons.append(f"y_rel_l2 {y_rel_l2:.5f} > {BF16_REL_L2_TOL}")
    if kv_written_max > BF16_KV_ABS_TOL:
        reasons.append(f"kv_written_max_abs {kv_written_max:.4f} > {BF16_KV_ABS_TOL}")
    if kv_untouched_max != 0.0:
        reasons.append(f"kv_untouched_max_abs {kv_untouched_max:.4e} != 0.0")

    return {
        "pass": bool(len(reasons) == 0),
        "rejection_reason": "; ".join(reasons) if reasons else None,
        "finite": finite,
        "y_max_abs": round(y_max_abs, 6),
        "y_rel_linf": round(y_rel_linf, 6),
        "y_rel_l2": round(y_rel_l2, 6),
        "kv_written_max_abs": round(kv_written_max, 6),
        "kv_untouched_max_abs": float(kv_untouched_max),
    }


def select_candidate(results: list[dict], margin_bp: int = MARGIN_BP) -> tuple[int | None, str | None]:
    """Exact integer margin selection matching lev-catalog QualificationManifest::select."""
    qualified = [(r["index"], int(r["median_ns"])) for r in results if r["outcome"] == "qualified"]
    if not qualified:
        return None, None
    best_index, best_ns = min(qualified, key=lambda pair: (pair[1], pair[0]))
    by_idx = {r["index"]: r for r in results}
    if best_index == 0:
        return 0, by_idx[0]["schedule"]
    base = next((ns for idx, ns in qualified if idx == 0), None)
    if base is None:
        return best_index, by_idx[best_index]["schedule"]
    threshold = base - (base * margin_bp) // 10_000
    chosen = best_index if best_ns < threshold else 0
    return chosen, by_idx[chosen]["schedule"]


# ------------------------------------------- JAX TPU fused & per-op execution
def build_jax_runtime(jax, jnp, cfg: ModelConfig):
    """Build JAX bf16-activation / f32-accumulation op primitives."""
    half_d = cfg.head_dim // 2
    scale = jnp.float32(1.0 / math.sqrt(cfg.head_dim))
    eps_f32 = jnp.float32(cfg.eps)
    rope_theta_f32 = jnp.float32(cfg.rope_theta)
    head_dim_f32 = jnp.float32(cfg.head_dim)

    def op_rmsnorm(x, w):
        xf = x.astype(jnp.float32)
        ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
        return (xf * jax.lax.rsqrt(ms + eps_f32) * w.astype(jnp.float32)).astype(jnp.bfloat16)

    def op_rmsnorm_res(residual, delta, w):
        res_f32 = residual.astype(jnp.float32) + delta.astype(jnp.float32)
        ms = jnp.mean(res_f32 * res_f32, axis=-1, keepdims=True)
        norm_out = (res_f32 * jax.lax.rsqrt(ms + eps_f32) * w.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        return res_f32.astype(jnp.bfloat16), norm_out

    def op_matvec(x, w):
        return jax.lax.dot_general(
            x,
            w,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _apply_rope(x_f32, positions):
        inv_freq = jnp.float32(1.0) / (
            rope_theta_f32 ** (jnp.arange(0, cfg.head_dim, 2, dtype=jnp.float32) / head_dim_f32)
        )
        angles = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
        cos = jnp.cos(angles)[:, None, :]
        sin = jnp.sin(angles)[:, None, :]
        x1, x2 = x_f32[..., :half_d], x_f32[..., half_d:]
        return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

    def _head_rmsnorm_f32(t, w):
        tf = t.astype(jnp.float32)
        ms = jnp.mean(tf * tf, axis=-1, keepdims=True)
        return tf * jax.lax.rsqrt(ms + eps_f32) * w.astype(jnp.float32)

    def op_attn_prep(q_raw, k_raw, v_raw, q_norm, k_norm, k_cache_l, v_cache_l, positions, valid_mask):
        bsz = q_raw.shape[0]
        q_h = q_raw.reshape(bsz, cfg.num_q_heads, cfg.head_dim)
        k_h = k_raw.reshape(bsz, cfg.num_kv_heads, cfg.head_dim)
        v_h = v_raw.reshape(bsz, cfg.num_kv_heads, cfg.head_dim)

        q_prep = _apply_rope(_head_rmsnorm_f32(q_h, q_norm), positions).astype(jnp.bfloat16)
        k_rot = _apply_rope(_head_rmsnorm_f32(k_h, k_norm), positions).astype(jnp.bfloat16)

        # Unique per-batch scatter enables XLA in-place mutation on donated KV buffers.
        b_idx = jnp.arange(bsz, dtype=jnp.int32)
        old_k = k_cache_l[b_idx, :, positions, :]
        old_v = v_cache_l[b_idx, :, positions, :]
        new_k = jnp.where(valid_mask[:, None, None], k_rot, old_k)
        new_v = jnp.where(valid_mask[:, None, None], v_h, old_v)
        k_cache_new = k_cache_l.at[b_idx, :, positions, :].set(new_k, unique_indices=True)
        v_cache_new = v_cache_l.at[b_idx, :, positions, :].set(new_v, unique_indices=True)
        return q_prep, k_cache_new, v_cache_new

    def op_attn_decode(q_prep, k_cache_l, v_cache_l, positions):
        bsz = q_prep.shape[0]
        q_g = q_prep.reshape(bsz, cfg.num_kv_heads, cfg.gqa_group, cfg.head_dim)
        scores = (
            jax.lax.dot_general(
                q_g,
                k_cache_l,
                dimension_numbers=(((3,), (3,)), ((0, 1), (0, 1))),
                preferred_element_type=jnp.float32,
            )
            * scale
        )
        t_idx = jnp.arange(cfg.max_past, dtype=jnp.int32)[None, :]
        kv_mask = t_idx <= positions[:, None]
        masked_scores = jnp.where(kv_mask[:, None, None, :], scores, jnp.float32(-jnp.inf))
        probs = jax.nn.softmax(masked_scores, axis=-1).astype(jnp.bfloat16)
        attn_g = jax.lax.dot_general(
            probs,
            v_cache_l,
            dimension_numbers=(((3,), (2,)), ((0, 1), (0, 1))),
            preferred_element_type=jnp.float32,
        )
        return attn_g.reshape(bsz, cfg.num_q_heads * cfg.head_dim).astype(jnp.bfloat16)

    def op_swiglu(gate, up):
        return (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(jnp.bfloat16)

    def _resolve_plan(program: CatalogProgram, weight_index: dict[str, int]):
        plan = []
        for node in program.nodes:
            w_roles = {w.role: weight_index[w.name] for w in node.weights}
            plan.append((node.op, node.layer, w_roles, node.inputs, node.outputs))
        return tuple(plan)

    def compile_fused_step(
        program: CatalogProgram,
        weight_index: dict[str, int],
        sample_args: tuple,
    ):
        plan = _resolve_plan(program, weight_index)

        def step_fn(x, k_caches, v_caches, positions, valid_mask, weights_tuple):
            env = {"residual": x}
            k_list = list(k_caches)
            v_list = list(v_caches)
            for op, layer, w_roles, inputs, outputs in plan:
                if op == "rmsnorm":
                    w = weights_tuple[w_roles["weight"]]
                    if len(inputs) == 1:
                        env[outputs[0]] = op_rmsnorm(env[inputs[0]], w)
                    else:
                        res_new, norm_out = op_rmsnorm_res(env[inputs[0]], env[inputs[1]], w)
                        env[outputs[0]] = res_new
                        env[outputs[1]] = norm_out
                elif op == "matvec":
                    env[outputs[0]] = op_matvec(env[inputs[0]], weights_tuple[w_roles["weight"]])
                elif op == "attn_prep":
                    q_prep, k_list[layer], v_list[layer] = op_attn_prep(
                        env[inputs[0]],
                        env[inputs[1]],
                        env[inputs[2]],
                        weights_tuple[w_roles["q_norm"]],
                        weights_tuple[w_roles["k_norm"]],
                        k_list[layer],
                        v_list[layer],
                        positions,
                        valid_mask,
                    )
                    env[outputs[0]] = q_prep
                elif op == "attn_decode":
                    env[outputs[0]] = op_attn_decode(
                        env[inputs[0]], k_list[layer], v_list[layer], positions
                    )
                elif op == "swiglu":
                    env[outputs[0]] = op_swiglu(env[inputs[0]], env[inputs[1]])
                else:
                    raise ValueError(f"unsupported catalog op in fused step: {op}")
            return env["hidden_out"], tuple(k_list), tuple(v_list)

        jitted = jax.jit(step_fn, donate_argnums=(1, 2))
        t0 = time.perf_counter()
        compiled = jitted.lower(*sample_args).compile()
        compile_ms = (time.perf_counter() - t0) * 1e3
        return compiled, compile_ms

    def compile_per_op_step(
        program: CatalogProgram,
        weight_index: dict[str, int],
        sample_args: tuple,
    ):
        """AOT-compile each unique (op, arg_shapes) executable for a fair per-op baseline."""
        plan = _resolve_plan(program, weight_index)
        x_s, k_s, v_s, pos_s, mask_s, w_s = sample_args

        def sds(arr):
            return jax.ShapeDtypeStruct(arr.shape, arr.dtype)

        def key_of(tag: str, args: tuple):
            return (tag, tuple((a.shape, str(a.dtype)) for a in args))

        j_rmsnorm = jax.jit(op_rmsnorm)
        j_rmsnorm_res = jax.jit(op_rmsnorm_res)
        j_matvec = jax.jit(op_matvec)
        j_attn_prep = jax.jit(op_attn_prep, donate_argnums=(5, 6))
        j_attn_decode = jax.jit(op_attn_decode)
        j_swiglu = jax.jit(op_swiglu)

        cache = {}
        compile_ms = 0.0

        def get_compiled(tag: str, jitted_fn, args_sds: tuple):
            nonlocal compile_ms
            k = key_of(tag, args_sds)
            if k not in cache:
                t0 = time.perf_counter()
                cache[k] = jitted_fn.lower(*args_sds).compile()
                compile_ms += (time.perf_counter() - t0) * 1e3
            return cache[k]

        bsz = x_s.shape[0]
        env_sds = {"residual": sds(x_s)}
        k_sds = [sds(a) for a in k_s]
        v_sds = [sds(a) for a in v_s]
        pos_sds = sds(pos_s)
        mask_sds = sds(mask_s)
        w_sds = tuple(sds(a) for a in w_s)

        exec_plan = []
        for op, layer, w_roles, inputs, outputs in plan:
            if op == "rmsnorm":
                w_idx = w_roles["weight"]
                if len(inputs) == 1:
                    fn = get_compiled("rmsnorm", j_rmsnorm, (env_sds[inputs[0]], w_sds[w_idx]))
                    env_sds[outputs[0]] = env_sds[inputs[0]]
                    exec_plan.append(("rmsnorm1", fn, layer, w_idx, inputs, outputs))
                else:
                    fn = get_compiled(
                        "rmsnorm_res",
                        j_rmsnorm_res,
                        (env_sds[inputs[0]], env_sds[inputs[1]], w_sds[w_idx]),
                    )
                    env_sds[outputs[0]] = env_sds[inputs[0]]
                    env_sds[outputs[1]] = env_sds[inputs[0]]
                    exec_plan.append(("rmsnorm2", fn, layer, w_idx, inputs, outputs))
            elif op == "matvec":
                w_idx = w_roles["weight"]
                fn = get_compiled("matvec", j_matvec, (env_sds[inputs[0]], w_sds[w_idx]))
                out_dim = w_sds[w_idx].shape[1]
                env_sds[outputs[0]] = jax.ShapeDtypeStruct((bsz, out_dim), jnp.bfloat16)
                exec_plan.append(("matvec", fn, layer, w_idx, inputs, outputs))
            elif op == "attn_prep":
                qn_idx, kn_idx = w_roles["q_norm"], w_roles["k_norm"]
                fn = get_compiled(
                    "attn_prep",
                    j_attn_prep,
                    (
                        env_sds[inputs[0]],
                        env_sds[inputs[1]],
                        env_sds[inputs[2]],
                        w_sds[qn_idx],
                        w_sds[kn_idx],
                        k_sds[layer],
                        v_sds[layer],
                        pos_sds,
                        mask_sds,
                    ),
                )
                env_sds[outputs[0]] = jax.ShapeDtypeStruct(
                    (bsz, cfg.num_q_heads, cfg.head_dim), jnp.bfloat16
                )
                exec_plan.append(("attn_prep", fn, layer, (qn_idx, kn_idx), inputs, outputs))
            elif op == "attn_decode":
                fn = get_compiled(
                    "attn_decode",
                    j_attn_decode,
                    (env_sds[inputs[0]], k_sds[layer], v_sds[layer], pos_sds),
                )
                env_sds[outputs[0]] = jax.ShapeDtypeStruct(
                    (bsz, cfg.num_q_heads * cfg.head_dim), jnp.bfloat16
                )
                exec_plan.append(("attn_decode", fn, layer, None, inputs, outputs))
            elif op == "swiglu":
                fn = get_compiled("swiglu", j_swiglu, (env_sds[inputs[0]], env_sds[inputs[1]]))
                env_sds[outputs[0]] = env_sds[inputs[0]]
                exec_plan.append(("swiglu", fn, layer, None, inputs, outputs))
            else:
                raise ValueError(f"unsupported catalog op in per-op baseline: {op}")

        compiled_plan = tuple(exec_plan)

        def run_per_op(x, k_caches, v_caches, positions, valid_mask, weights_tuple):
            env = {"residual": x}
            k_list = list(k_caches)
            v_list = list(v_caches)
            for kind, fn, layer, w_meta, inputs, outputs in compiled_plan:
                if kind == "rmsnorm1":
                    env[outputs[0]] = fn(env[inputs[0]], weights_tuple[w_meta])
                elif kind == "rmsnorm2":
                    env[outputs[0]], env[outputs[1]] = fn(
                        env[inputs[0]], env[inputs[1]], weights_tuple[w_meta]
                    )
                elif kind == "matvec":
                    env[outputs[0]] = fn(env[inputs[0]], weights_tuple[w_meta])
                elif kind == "attn_prep":
                    qn_idx, kn_idx = w_meta
                    env[outputs[0]], k_list[layer], v_list[layer] = fn(
                        env[inputs[0]],
                        env[inputs[1]],
                        env[inputs[2]],
                        weights_tuple[qn_idx],
                        weights_tuple[kn_idx],
                        k_list[layer],
                        v_list[layer],
                        positions,
                        valid_mask,
                    )
                elif kind == "attn_decode":
                    env[outputs[0]] = fn(env[inputs[0]], k_list[layer], v_list[layer], positions)
                elif kind == "swiglu":
                    env[outputs[0]] = fn(env[inputs[0]], env[inputs[1]])
            return env["hidden_out"], tuple(k_list), tuple(v_list)

        return run_per_op, compile_ms, len(cache)

    def bench_step(step_fn, x, k_caches, v_caches, positions, valid_mask, weights_tuple):
        k_cur, v_cur = k_caches, v_caches
        for _ in range(WARMUP):
            y, k_cur, v_cur = step_fn(x, k_cur, v_cur, positions, valid_mask, weights_tuple)
            jax.block_until_ready((y, k_cur, v_cur))
        times_ns = []
        for _ in range(ITERS):
            t0 = time.perf_counter_ns()
            y, k_cur, v_cur = step_fn(x, k_cur, v_cur, positions, valid_mask, weights_tuple)
            jax.block_until_ready((y, k_cur, v_cur))
            times_ns.append(time.perf_counter_ns() - t0)
        times_ns.sort()
        return times_ns[len(times_ns) // 2], k_cur, v_cur

    return compile_fused_step, compile_per_op_step, bench_step


# ------------------------------------------------ offline catalog self-test
def run_catalog_selftest() -> None:
    """Offline check for catalog validation, canonical JSON, and float32/bf16 reference math."""
    cfg = ModelConfig(layers=2, max_past=64)
    p1 = build_decode_program(1, cfg)
    p8 = build_decode_program(8, cfg)
    assert p1.digest() != p8.digest(), "distinct buckets must produce distinct program digests"
    assert p1.op_inventory() == ["attn_decode", "attn_prep", "matvec", "rmsnorm", "swiglu"]

    weights_f32, _, _, w_bytes, w_digest = build_weights_host(cfg, seed=SEED)
    x_all, _, k_all, v_all, pos_all, fix_digest = build_fixtures_host(cfg, 8, w_digest, seed=SEED + 1)
    valid = np.array([True, True, False, False, False, False, False, False], dtype=bool)
    ref_y, ref_k, ref_v = run_reference_f32(
        p8, x_all, k_all, v_all, pos_all, valid, weights_f32, cfg, simulate_bf16=False
    )
    bf_y, bf_k, bf_v = run_reference_f32(
        p8, x_all, k_all, v_all, pos_all, valid, weights_f32, cfg, simulate_bf16=True
    )
    gate = evaluate_gate(bf_y, bf_k, bf_v, ref_y, ref_k, ref_v, k_all, v_all, pos_all, valid)
    assert gate["pass"], f"offline bf16 simulation failed gate: {gate}"

    # Verify bf16 ULP arithmetic and scale-aware parity gate (positive + negative cases)
    assert bf16_ulp(1.0) == 2.0**-7
    assert bf16_ulp(3.8971) == 2.0**-6
    assert bf16_ulp(4.2736) == 2.0**-5
    assert bf16_ulp(8.0) == 2.0**-4  # 0.0625
    ref_y_bf16, _ = np_round_to_bf16(ref_y)
    parity_ok = evaluate_parity(ref_y_bf16[valid], bf_y[valid])
    assert parity_ok["pass"], f"exact bf16(ref) vs simulated per-op failed parity: {parity_ok}"
    # Single-element outlier must be rejected by rel_linf even if rel_l2 stays small
    corrupt_outlier = bf_y[valid].copy()
    corrupt_outlier[0, 0] += 0.25
    assert not evaluate_parity(ref_y_bf16[valid], corrupt_outlier)["pass"]
    # Global scale drift must be rejected by rel_l2
    assert not evaluate_parity(ref_y_bf16[valid], bf_y[valid] * 1.03)["pass"]
    # Small-magnitude error above 3*eps (0.0234) must be rejected (tighter than old 0.05)
    assert not evaluate_parity(
        np.zeros(16, dtype=np.float32), np.full(16, 0.03, dtype=np.float32)
    )["pass"]

    sel_idx, sel_sched = select_candidate(
        [
            {"index": 0, "schedule": "base", "outcome": "qualified", "median_ns": 1000},
            {"index": 1, "schedule": "fused", "outcome": "qualified", "median_ns": 949},
        ],
        margin_bp=500,
    )
    assert sel_idx == 1 and sel_sched == "fused"
    sel_idx2, _ = select_candidate(
        [
            {"index": 0, "schedule": "base", "outcome": "qualified", "median_ns": 1000},
            {"index": 1, "schedule": "fused", "outcome": "qualified", "median_ns": 950},
        ],
        margin_bp=500,
    )
    assert sel_idx2 == 0, "margin_bp=500 requires strictly faster than 95% of baseline"
    print(
        json.dumps(
            {
                "selftest": "CATALOG_SELFTEST_OK",
                "weight_bytes": w_bytes,
                "program_digest_b1": p1.digest(),
                "program_digest_b8": p8.digest(),
                "fixture_digest": fix_digest,
                "simulated_bf16_gate": gate,
                "simulated_parity_y": parity_ok,
            },
            indent=2,
        ),
        flush=True,
    )


# ---------------------------------------------------------------------- main
def main() -> None:
    if "--catalog-selftest" in sys.argv:
        run_catalog_selftest()
        return

    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    backend = jax.default_backend()
    device_name = getattr(devices[0], "device_kind", str(devices[0])) if devices else "unknown"
    print(
        f"M2 TPU prototype | jax={jax.__version__} backend={backend} "
        f"device={device_name} devices={devices}",
        flush=True,
    )

    cfg = ModelConfig()
    max_b = max(BUCKETS)

    t_init0 = time.perf_counter()
    weights_f32, weight_names, weight_index, weight_bytes, weight_digest = build_weights_host(
        cfg, seed=SEED
    )
    x_all_f32, adv_x_all_f32, k_all_f32, v_all_f32, pos_all_np, fixture_digest = build_fixtures_host(
        cfg, max_b=max_b, weight_digest=weight_digest, seed=SEED + 1
    )
    weights_dev = tuple(jnp.asarray(weights_f32[name], dtype=jnp.bfloat16) for name in weight_names)
    jax.block_until_ready(weights_dev)
    t_init_s = time.perf_counter() - t_init0

    print(
        f"Model: L={cfg.layers} H={cfg.hidden_size} I={cfg.intermediate_size} "
        f"nq={cfg.num_q_heads} nkv={cfg.num_kv_heads} D={cfg.head_dim} max_past={cfg.max_past} | "
        f"weights={weight_bytes / 1e6:.2f} MB (v5e 819 GB/s weight floor={weight_bytes / TPU_V5E_PEAK_BPS * 1e6:.1f} us) | "
        f"init={t_init_s:.2f}s",
        flush=True,
    )

    compile_fused_step, compile_per_op_step, bench_step = build_jax_runtime(jax, jnp, cfg)

    def kv_to_dev(k_host: tuple[np.ndarray, ...], v_host: tuple[np.ndarray, ...]):
        kd = tuple(jnp.asarray(a, dtype=jnp.bfloat16) for a in k_host)
        vd = tuple(jnp.asarray(a, dtype=jnp.bfloat16) for a in v_host)
        jax.block_until_ready((kd, vd))
        return kd, vd

    def kv_to_host(k_dev, v_dev):
        return (
            tuple(np.asarray(a, dtype=np.float32) for a in k_dev),
            tuple(np.asarray(a, dtype=np.float32) for a in v_dev),
        )

    bucket_entries: list[dict] = []
    b1_fused_y0: np.ndarray | None = None
    all_gates_pass = True

    for idx_b, bsz in enumerate(BUCKETS):
        program = build_decode_program(bsz, cfg)
        prog_digest = program.digest()
        kv_bytes = 2 * cfg.layers * bsz * cfg.num_kv_heads * cfg.max_past * cfg.head_dim * 2
        total_hbm_bytes = weight_bytes + kv_bytes

        x_b_host = x_all_f32[:bsz]
        k_b_host = tuple(k[:bsz] for k in k_all_f32)
        v_b_host = tuple(v[:bsz] for v in v_all_f32)
        pos_b_host = pos_all_np[:bsz]
        valid_full_host = np.ones((bsz,), dtype=bool)

        print(
            f"\n=== Bucket B={bsz} (padded_static, max_past={cfg.max_past}) | "
            f"KV={kv_bytes / 1e6:.2f} MB | total_HBM={total_hbm_bytes / 1e6:.2f} MB "
            f"(floor={total_hbm_bytes / TPU_V5E_PEAK_BPS * 1e6:.1f} us) | "
            f"program={prog_digest[:12]} ===",
            flush=True,
        )

        # Float32 reference oracle on host
        t_ref0 = time.perf_counter()
        ref_y, ref_k, ref_v = run_reference_f32(
            program,
            x_b_host,
            k_b_host,
            v_b_host,
            pos_b_host,
            valid_full_host,
            weights_f32,
            cfg,
            simulate_bf16=False,
        )
        ref_s = time.perf_counter() - t_ref0

        # Prepare device inputs & compile BOTH candidates (compile time recorded separately)
        x_dev = jnp.asarray(x_b_host, dtype=jnp.bfloat16)
        pos_dev = jnp.asarray(pos_b_host, dtype=jnp.int32)
        valid_full_dev = jnp.asarray(valid_full_host, dtype=jnp.bool_)
        k_sample_dev, v_sample_dev = kv_to_dev(k_b_host, v_b_host)
        sample_args = (x_dev, k_sample_dev, v_sample_dev, pos_dev, valid_full_dev, weights_dev)

        per_op_fn, per_op_compile_ms, per_op_unique_kernels = compile_per_op_step(
            program, weight_index, sample_args
        )
        fused_fn, fused_compile_ms = compile_fused_step(program, weight_index, sample_args)
        del sample_args, k_sample_dev, v_sample_dev
        print(
            f"compile: per_op={per_op_compile_ms:.1f} ms ({per_op_unique_kernels} unique kernels / "
            f"{len(program.nodes)} dispatches) | fused={fused_compile_ms:.1f} ms (1 dispatch) | "
            f"f32_ref={ref_s:.2f}s",
            flush=True,
        )

        # Gate candidate 0: per-op baseline (fresh KV buffers)
        k_po_dev, v_po_dev = kv_to_dev(k_b_host, v_b_host)
        po_y_dev, po_k_dev, po_v_dev = per_op_fn(
            x_dev, k_po_dev, v_po_dev, pos_dev, valid_full_dev, weights_dev
        )
        jax.block_until_ready((po_y_dev, po_k_dev, po_v_dev))
        po_y_host = np.asarray(po_y_dev, dtype=np.float32)
        po_k_host, po_v_host = kv_to_host(po_k_dev, po_v_dev)
        gate_po = evaluate_gate(
            po_y_host, po_k_host, po_v_host, ref_y, ref_k, ref_v, k_b_host, v_b_host, pos_b_host, valid_full_host
        )
        del po_y_dev, po_k_dev, po_v_dev

        # Gate candidate 1: fused step (fresh KV buffers)
        k_fu_dev, v_fu_dev = kv_to_dev(k_b_host, v_b_host)
        fu_y_dev, fu_k_dev, fu_v_dev = fused_fn(
            x_dev, k_fu_dev, v_fu_dev, pos_dev, valid_full_dev, weights_dev
        )
        jax.block_until_ready((fu_y_dev, fu_k_dev, fu_v_dev))
        fu_y_host = np.asarray(fu_y_dev, dtype=np.float32)
        fu_k_host, fu_v_host = kv_to_host(fu_k_dev, fu_v_dev)
        gate_fu = evaluate_gate(
            fu_y_host, fu_k_host, fu_v_host, ref_y, ref_k, ref_v, k_b_host, v_b_host, pos_b_host, valid_full_host
        )
        del fu_y_dev, fu_k_dev, fu_v_dev

        # Fused vs per-op parity check (scale-aware relative L2 + peak-normalized L-inf)
        parity_y = evaluate_parity(fu_y_host, po_y_host)
        fu_kv_written = np.concatenate(
            [
                arr
                for l in range(cfg.layers)
                for b in range(bsz)
                for arr in (
                    fu_k_host[l][b, :, int(pos_b_host[b]), :].ravel(),
                    fu_v_host[l][b, :, int(pos_b_host[b]), :].ravel(),
                )
            ]
        )
        po_kv_written = np.concatenate(
            [
                arr
                for l in range(cfg.layers)
                for b in range(bsz)
                for arr in (
                    po_k_host[l][b, :, int(pos_b_host[b]), :].ravel(),
                    po_v_host[l][b, :, int(pos_b_host[b]), :].ravel(),
                )
            ]
        )
        parity_kv = evaluate_parity(fu_kv_written, po_kv_written)
        del fu_kv_written, po_kv_written

        if parity_y["finite"] and parity_kv["finite"]:
            fused_vs_perop_max: float | None = round(
                max(parity_y["max_abs"], parity_kv["max_abs"]), 6
            )
            fused_vs_perop_rel_linf: float | None = round(
                max(parity_y["rel_linf"], parity_kv["rel_linf"]), 6
            )
            fused_vs_perop_rel_l2: float | None = round(
                max(parity_y["rel_l2"], parity_kv["rel_l2"]), 6
            )
        else:
            fused_vs_perop_max = fused_vs_perop_rel_linf = fused_vs_perop_rel_l2 = None
        fused_vs_perop_pass = parity_y["pass"] and parity_kv["pass"]

        if bsz == 1:
            b1_fused_y0 = fu_y_host[0].copy()

        # Padding isolation test for B > 1 (same compiled binary: zero-padded vs adversarial-noise-padded)
        pad_iso_y_max = 0.0
        pad_iso_kv_max = 0.0
        pad_iso_untouched_max = 0.0
        pad_iso_finite = True
        pad_iso_pass = True
        cross_bucket_b1_parity: dict | None = None
        cross_bucket_b1_max: float | None = None
        cross_bucket_b1_pass = True

        if bsz > 1:
            valid_one_host = np.zeros((bsz,), dtype=bool)
            valid_one_host[0] = True
            valid_one_dev = jnp.asarray(valid_one_host, dtype=jnp.bool_)

            x_zero_host = np.zeros_like(x_b_host)
            x_zero_host[0] = x_all_f32[0]
            pos_zero_host = np.zeros((bsz,), dtype=np.int32)
            pos_zero_host[0] = pos_all_np[0]

            x_adv_host = adv_x_all_f32[:bsz].copy()
            x_adv_host[0] = x_all_f32[0]
            pos_adv_host = np.full((bsz,), cfg.max_past - 1, dtype=np.int32)
            pos_adv_host[0] = pos_all_np[0]

            ka_dev, va_dev = kv_to_dev(k_b_host, v_b_host)
            ya_dev, ka_out, va_out = fused_fn(
                jnp.asarray(x_zero_host, dtype=jnp.bfloat16),
                ka_dev,
                va_dev,
                jnp.asarray(pos_zero_host, dtype=jnp.int32),
                valid_one_dev,
                weights_dev,
            )
            jax.block_until_ready((ya_dev, ka_out, va_out))
            ya_host = np.asarray(ya_dev, dtype=np.float32)
            ka_host, va_host = kv_to_host(ka_out, va_out)
            del ya_dev, ka_out, va_out

            kb_dev, vb_dev = kv_to_dev(k_b_host, v_b_host)
            yb_dev, kb_out, vb_out = fused_fn(
                jnp.asarray(x_adv_host, dtype=jnp.bfloat16),
                kb_dev,
                vb_dev,
                jnp.asarray(pos_adv_host, dtype=jnp.int32),
                valid_one_dev,
                weights_dev,
            )
            jax.block_until_ready((yb_dev, kb_out, vb_out))
            yb_host = np.asarray(yb_dev, dtype=np.float32)
            kb_host, vb_host = kv_to_host(kb_out, vb_out)
            del yb_dev, kb_out, vb_out

            pad_iso_finite = bool(np.all(np.isfinite(ya_host)) and np.all(np.isfinite(yb_host)))
            pad_iso_y_max = float(np.abs(ya_host[0] - yb_host[0]).max())
            p0 = int(pos_all_np[0])
            for layer in range(cfg.layers):
                pad_iso_kv_max = max(
                    pad_iso_kv_max,
                    float(np.abs(ka_host[layer][0, :, p0, :] - kb_host[layer][0, :, p0, :]).max()),
                    float(np.abs(va_host[layer][0, :, p0, :] - vb_host[layer][0, :, p0, :]).max()),
                )
                # Padded slots 1..B-1 must be bit-for-bit untouched in BOTH runs
                pad_iso_untouched_max = max(
                    pad_iso_untouched_max,
                    float(np.abs(ka_host[layer][1:] - k_b_host[layer][1:]).max()),
                    float(np.abs(va_host[layer][1:] - v_b_host[layer][1:]).max()),
                    float(np.abs(kb_host[layer][1:] - k_b_host[layer][1:]).max()),
                    float(np.abs(vb_host[layer][1:] - v_b_host[layer][1:]).max()),
                )
            pad_iso_pass = (
                pad_iso_finite
                and pad_iso_y_max == 0.0
                and pad_iso_kv_max == 0.0
                and pad_iso_untouched_max == 0.0
            )
            if b1_fused_y0 is not None:
                cross_bucket_b1_parity = evaluate_parity(ya_host[0], b1_fused_y0)
                cross_bucket_b1_max = cross_bucket_b1_parity["max_abs"]
                cross_bucket_b1_pass = cross_bucket_b1_parity["pass"]
            del ya_host, ka_host, va_host, yb_host, kb_host, vb_host

        fused_all_ok = (
            gate_fu["pass"] and fused_vs_perop_pass and pad_iso_pass and cross_bucket_b1_pass
        )
        per_op_all_ok = gate_po["pass"]
        if not (fused_all_ok and per_op_all_ok):
            all_gates_pass = False

        print(
            f"gate per_op: max_abs={gate_po['y_max_abs']:.5f} rel_l2={gate_po['y_rel_l2']:.5f} "
            f"kv_max={gate_po['kv_written_max_abs']:.5f} untouched={gate_po['kv_untouched_max_abs']:.1e} "
            f"{'PASS' if per_op_all_ok else 'FAIL'}",
            flush=True,
        )
        vs_abs_str = f"{fused_vs_perop_max:.5f}" if fused_vs_perop_max is not None else "nonfinite"
        vs_rinf_str = (
            f"{fused_vs_perop_rel_linf:.5f}"
            if fused_vs_perop_rel_linf is not None
            else "nonfinite"
        )
        vs_rl2_str = (
            f"{fused_vs_perop_rel_l2:.5f}" if fused_vs_perop_rel_l2 is not None else "nonfinite"
        )
        print(
            f"gate fused : max_abs={gate_fu['y_max_abs']:.5f} rel_l2={gate_fu['y_rel_l2']:.5f} "
            f"kv_max={gate_fu['kv_written_max_abs']:.5f} untouched={gate_fu['kv_untouched_max_abs']:.1e} "
            f"vs_perop(abs={vs_abs_str},rel_linf={vs_rinf_str},rel_l2={vs_rl2_str}) "
            f"pad_iso={pad_iso_y_max:.1e}/{pad_iso_untouched_max:.1e} "
            f"{'PASS' if fused_all_ok else 'FAIL'}",
            flush=True,
        )

        # Steady-state timing: per-op baseline vs fused step (full bucket)
        k_bpo, v_bpo = kv_to_dev(k_b_host, v_b_host)
        per_op_ns, k_bpo, v_bpo = bench_step(
            per_op_fn, x_dev, k_bpo, v_bpo, pos_dev, valid_full_dev, weights_dev
        )
        del k_bpo, v_bpo

        k_bfu, v_bfu = kv_to_dev(k_b_host, v_b_host)
        fused_ns, k_bfu, v_bfu = bench_step(
            fused_fn, x_dev, k_bfu, v_bfu, pos_dev, valid_full_dev, weights_dev
        )
        del k_bfu, v_bfu

        per_op_us = per_op_ns / 1e3
        fused_us = fused_ns / 1e3
        speedup = per_op_ns / fused_ns
        per_op_w_gbps = weight_bytes / per_op_ns
        per_op_hbm_gbps = total_hbm_bytes / per_op_ns
        fused_w_gbps = weight_bytes / fused_ns
        fused_hbm_gbps = total_hbm_bytes / fused_ns

        print(
            f"timing B={bsz}: per_op={per_op_us:7.1f} us (weight {per_op_w_gbps:5.1f} GB/s, "
            f"HBM {per_op_hbm_gbps:5.1f} GB/s) | fused={fused_us:7.1f} us "
            f"(weight {fused_w_gbps:5.1f} GB/s, HBM {fused_hbm_gbps:5.1f} GB/s) | "
            f"speedup={speedup:.2f}x",
            flush=True,
        )

        # Padding waste measurement at B > 1 (worst-case routed active count = prev_bucket + 1)
        min_routed_active = 1 if idx_b == 0 else BUCKETS[idx_b - 1] + 1
        worst_slot_waste = (bsz - min_routed_active) / bsz
        worst_kv_waste = int(kv_bytes * (bsz - min_routed_active) // bsz)
        worst_hbm_waste = worst_kv_waste / total_hbm_bytes

        measured_active_cases = []
        if bsz > 1:
            valid_worst_host = np.zeros((bsz,), dtype=bool)
            valid_worst_host[:min_routed_active] = True
            valid_worst_dev = jnp.asarray(valid_worst_host, dtype=jnp.bool_)
            k_bw, v_bw = kv_to_dev(k_b_host, v_b_host)
            fused_worst_ns, k_bw, v_bw = bench_step(
                fused_fn, x_dev, k_bw, v_bw, pos_dev, valid_worst_dev, weights_dev
            )
            del k_bw, v_bw
            fused_worst_us = fused_worst_ns / 1e3
            measured_active_cases.append(
                {
                    "active_columns": min_routed_active,
                    "slot_waste_frac": round(worst_slot_waste, 4),
                    "kv_waste_bytes": worst_kv_waste,
                    "hbm_waste_frac": round(worst_hbm_waste, 4),
                    "fused_step_us": round(fused_worst_us, 1),
                    "us_per_active_token": round(fused_worst_us / min_routed_active, 1),
                }
            )
            print(
                f"padding waste B={bsz}: worst_active={min_routed_active}/{bsz} -> "
                f"slot_waste={worst_slot_waste * 100:.1f}% kv_waste={worst_kv_waste / 1e6:.1f} MB "
                f"hbm_waste={worst_hbm_waste * 100:.1f}% | "
                f"step={fused_worst_us:.1f} us ({fused_worst_us / min_routed_active:.1f} us/active vs "
                f"{fused_us / bsz:.1f} us/full)",
                flush=True,
            )

        measured_active_cases.append(
            {
                "active_columns": bsz,
                "slot_waste_frac": 0.0,
                "kv_waste_bytes": 0,
                "hbm_waste_frac": 0.0,
                "fused_step_us": round(fused_us, 1),
                "us_per_active_token": round(fused_us / bsz, 1),
            }
        )

        # Build lev-manifest-1 candidate entries
        po_reasons = [gate_po["rejection_reason"]] if gate_po["rejection_reason"] else []
        fu_reasons = []
        if gate_fu["rejection_reason"]:
            fu_reasons.append(gate_fu["rejection_reason"])
        if not fused_vs_perop_pass:
            p_reasons = []
            if parity_y["rejection_reason"]:
                p_reasons.append(f"y({parity_y['rejection_reason']})")
            if parity_kv["rejection_reason"]:
                p_reasons.append(f"kv({parity_kv['rejection_reason']})")
            fu_reasons.append(f"fused_vs_perop {'; '.join(p_reasons)}")
        if not pad_iso_pass:
            fu_reasons.append(
                f"padding_isolation y={pad_iso_y_max:.3e} kv={pad_iso_kv_max:.3e} "
                f"untouched={pad_iso_untouched_max:.3e} finite={pad_iso_finite}"
            )
        if not cross_bucket_b1_pass and cross_bucket_b1_parity is not None:
            fu_reasons.append(f"cross_bucket_b1 {cross_bucket_b1_parity['rejection_reason']}")

        cand_per_op = {
            "index": 0,
            "schedule": "jax-per-op-baseline",
            "outcome": "qualified" if per_op_all_ok else "rejected",
            "median_ns": int(per_op_ns),
            "step_us": round(per_op_us, 1),
            "compile_ms": round(per_op_compile_ms, 1),
            "unique_kernels": per_op_unique_kernels,
            "dispatches_per_step": len(program.nodes),
            "weight_gbps": round(per_op_w_gbps, 1),
            "effective_gbps": round(per_op_w_gbps, 1),
            "total_hbm_gbps": round(per_op_hbm_gbps, 1),
        }
        if po_reasons:
            cand_per_op["rejection_reason"] = "; ".join(po_reasons)

        cand_fused = {
            "index": 1,
            "schedule": "jax-fused-step-donated-kv",
            "outcome": "qualified" if fused_all_ok else "rejected",
            "median_ns": int(fused_ns),
            "step_us": round(fused_us, 1),
            "compile_ms": round(fused_compile_ms, 1),
            "unique_kernels": 1,
            "dispatches_per_step": 1,
            "weight_gbps": round(fused_w_gbps, 1),
            "effective_gbps": round(fused_w_gbps, 1),
            "total_hbm_gbps": round(fused_hbm_gbps, 1),
            "speedup_vs_baseline": round(speedup, 2),
        }
        if fu_reasons:
            cand_fused["rejection_reason"] = "; ".join(fu_reasons)

        results = [cand_per_op, cand_fused]
        sel_idx, sel_sched = select_candidate(results, margin_bp=MARGIN_BP)

        bucket_entries.append(
            {
                "bucket": {"columns": bsz, "layout": "padded_static", "max_past": cfg.max_past},
                "program_digest": prog_digest,
                "kv_bytes": kv_bytes,
                "total_hbm_bytes": total_hbm_bytes,
                "gate": {
                    "per_op": gate_po,
                    "fused": gate_fu,
                    "fused_vs_perop_max_abs": fused_vs_perop_max,
                    "fused_vs_perop_rel_linf": fused_vs_perop_rel_linf,
                    "fused_vs_perop_rel_l2": fused_vs_perop_rel_l2,
                    "fused_vs_perop_y": parity_y,
                    "fused_vs_perop_kv": parity_kv,
                    "fused_vs_perop_pass": fused_vs_perop_pass,
                    "padding_isolation_y_max_abs": pad_iso_y_max,
                    "padding_isolation_kv_max_abs": pad_iso_kv_max,
                    "padding_isolation_untouched_max_abs": pad_iso_untouched_max,
                    "padding_isolation_pass": pad_iso_pass,
                    "cross_bucket_b1_max_abs": cross_bucket_b1_max,
                    "cross_bucket_b1_parity": cross_bucket_b1_parity,
                    "cross_bucket_b1_pass": cross_bucket_b1_pass,
                },
                "results": results,
                "selected_index": sel_idx,
                "selected_schedule": sel_sched,
                "padding_waste": {
                    "bucket_columns": bsz,
                    "min_routed_active": min_routed_active,
                    "worst_case_slot_waste_frac": round(worst_slot_waste, 4),
                    "worst_case_kv_waste_bytes": worst_kv_waste,
                    "worst_case_hbm_waste_frac": round(worst_hbm_waste, 4),
                    "measured_active_cases": measured_active_cases,
                },
            }
        )
        del ref_y, ref_k, ref_v, po_y_host, po_k_host, po_v_host, fu_y_host, fu_k_host, fu_v_host
        del x_dev, pos_dev, valid_full_dev, per_op_fn, fused_fn

    proto_prog = build_decode_program(BUCKETS[0], cfg)
    manifest = {
        "format": MANIFEST_FORMAT,
        "catalog_format": CATALOG_FORMAT,
        "provider": PROVIDER_NAME,
        "provider_version": PROVIDER_VERSION,
        "device": device_name,
        "backend": backend,
        "jax_version": jax.__version__,
        "gate_version": GATE_VERSION,
        "tolerance": {
            "catalog_class": "one_ulp",
            "bf16_eps": BF16_EPS,
            "bf16_abs_tol": BF16_ABS_TOL,
            "bf16_rel_l2_tol": BF16_REL_L2_TOL,
            "bf16_kv_abs_tol": BF16_KV_ABS_TOL,
            "fused_vs_perop_rel_l2_tol": FUSED_VS_PEROP_REL_L2_TOL,
            "fused_vs_perop_rel_linf_tol": FUSED_VS_PEROP_REL_LINF_TOL,
            "justification": (
                "Float32-reference gate uses BF16_ABS_TOL=0.10, BF16_REL_L2_TOL=0.015 "
                "(~2*eps_bf16), BF16_KV_ABS_TOL=0.08, and exact 0.0 untouched-KV / "
                "padding-isolation invariants. Fused-vs-perop parity uses scale-aware "
                "relative bounds (rel_l2 <= 0.015 ~ 2*2^-7, rel_linf = max_abs/max(max_mag,1) "
                "<= 3*2^-7 = 0.0234375) because per-op truncates to bf16 across 49 HBM "
                "boundaries (0.056 max abs vs f32 ref) while XLA fused stays closer to f32 "
                "(0.009-0.031); the resulting 0.0625 bf16-grid difference is 4 ULP in [2,4), "
                "2 ULP in [4,8), 1 ULP near 8.0, and rel_linf 0.0146 <= 0.0234375."
            ),
        },
        "fixture_digest": fixture_digest,
        "weight_digest": weight_digest,
        "sample_count": ITERS,
        "warmup_count": WARMUP,
        "margin_bp": MARGIN_BP,
        "model": {
            "layers": cfg.layers,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_q_heads": cfg.num_q_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "max_past": cfg.max_past,
            "eps": cfg.eps,
            "rope_theta": cfg.rope_theta,
            "activation_dtype": "bf16",
            "accumulation_dtype": "f32",
            "weight_layout": "bf16_row_major",
            "kv_layout": "[B, num_kv_heads, max_past, head_dim] per layer (donated tuple)",
        },
        "weight_bytes": weight_bytes,
        "op_inventory": proto_prog.op_inventory(),
        "node_count": len(proto_prog.nodes),
        "all_gates_pass": all_gates_pass,
        "buckets": bucket_entries,
    }

    print(
        f"\nGATE SUMMARY: {'ALL PASSED' if all_gates_pass else 'FAILURES DETECTED'}",
        flush=True,
    )
    print("MANIFEST_JSON_BEGIN", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    print("MANIFEST_JSON_END", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
