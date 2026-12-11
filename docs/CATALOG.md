# Catalog (`lev-catalog-1`): M0 inventory

Status: M0 first slice, 2026-12-11. Types live in
`rust/crates/lev-catalog`; no provider consumes them yet, and no existing
behavior changes.

## Why

The Vulkan lowering (`lev-model::lower::KOp`) is already a catalog, but a
Vulkan-shaped one: `Matvec` is defined as int8 activation x GGUF weight,
and operands are named GPU buffers (`Slot`). Adding CUDA and TPU
providers on that contract would bake one backend's choices into every
other backend. The catalog separates three axes:

1. **Op semantics** — what is computed, including state effects.
2. **Numerics profile** — activation/accumulation dtypes and the named
   tolerance class the correctness gate enforces.
3. **Weight layout** — how weights are materialized per provider
   (GGUF blocks, bf16 row-major, int8 weight-only, provider-tiled).
   Materialized bytes are hashed into artifact identity.

## Op inventory

Derived from the Rust lowering; Swift counterparts noted where the Mac
path expresses the same semantics (conformance fixtures are the M0 check
that this list is not Vulkan-centric).

| Catalog op | Rust `KOp` today | Swift counterpart | Mutates state |
| :--- | :--- | :--- | :--- |
| `embed` | `Embed` | Gemma4 embedding | no |
| `rmsnorm` | `NormQuant` (norm part; quantize is numerics) | `RMSLowering`, `RMSCooperative` | no |
| `matvec` | `Matvec` (+ `Quant`/`SwigluQuant` activation quant) | `Q4Lowering`, `Q6`, MoE lowering | no |
| `swiglu` | `SwigluQuant` (gate part) | Gemma4 FFN | no |
| `ssm_conv` | `SsmConv`, `SsmConvBatch` | — (no SSM model on Mac yet) | yes |
| `ssm_qk_norm` | `SsmQkNorm` | — | no |
| `ssm_delta` | `SsmDelta`, `SsmDeltaBatch` | — | yes |
| `attn_prep` | `AttnPrep`, `AttnPrepBatch`, `AttnPrepPaged` | `AttentionLowering` | yes (KV write) |
| `attn_decode` | `AttnDecode`, `AttnDecodeBatch`, `AttnDecodePaged` | `AttentionLowering` | no |
| `argmax` | `Argmax` | serving epilogue | no |

Batch variants (`*Batch`, `*Paged`) are not separate ops: they are the
same semantics under a different `BatchLayout` in the bucket
(`Single`, `Ragged`, `Paged`, `PaddedStatic` for TPU step programs).

## Buckets

A bucket is `(columns, layout, max_past)`, provider-declared.
`max_past` is a mandatory context bound for every layout: existing
providers bake the context length into kernels and cache allocation,
and TPU additionally pads to a static program. Column count matches exactly.
Today's implicit grid (`BATCH_SIZES = [1,2,4,8,64]` vs kernel indices
accepting 1,2,3,4,8,16) becomes an explicit provider bucket table in
the next M0 step.

Notes from review: `KOp::Embed` carries no weight (implicit
`token_embd`); the catalog makes it explicit. Prefill/chunked programs
are out of M0 scope. `WeightLayout::GgufBlocks` relies on the GGUF
tensor type being part of weight identity; `ProviderTiled` naming and
versioning live in the qualification manifest. Colab measurements in
the design doc are provisional until raw logs are committed as
evidence.

## Next M0 steps

1. Canonical serialization + hashing of `Program` (identity input).
2. Lower `KOp` streams to catalog programs and extend `steps_equal`
   parity to catalog-lowered streams for every column count.
3. Provider/candidate interface with manifest schema (qualification
   manifest distinct from sealed artifact).
4. Metal conformance fixtures against the op contracts.
5. Remove the automatic IR-to-hand-written fallback in `gpu.rs`
   (currently logged, not silent).
