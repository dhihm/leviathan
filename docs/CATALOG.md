# Catalog (`lev-catalog-1`): M0 inventory

Status: M0, 2026-12-11. Types live in `rust/crates/lev-catalog`;
`lev-model::catalog` lowers a `KOp` stream to a catalog program. No
provider consumes the result yet, and no existing behavior changes.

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

## KOp lowering parity

`lev_model::catalog::catalog_program` expresses a `KOp` stream as a
catalog program for a bucket. `NormQuant` becomes `rmsnorm` and
`SwigluQuant` becomes `swiglu` (the quantize half is the following
matvec's numerics); `Quant` folds into the next matvec's activation
input; `Embed` names `token_embd.weight` explicitly; `SsmQkNorm` takes
its layer from the preceding `SsmConv`. A stream whose batch variants
disagree with the bucket layout is an error.

One finding from the fixtures: a paged-KV program still runs its SSM
layers as ragged batch variants (the state pool is ragged; only KV is
paged), so `BatchLayout` names the KV layout and the state pool
follows it. Tests cover the tiny single/ragged/paged fixtures and all three
bundled Ornith streams (single, ragged, paged) (468 `KOp`s -> 436 catalog nodes; the 32 `Quant`
ops fold away), and the Ornith program exercises all 10 catalog ops.

## Canonical form

`Program::to_canonical_json` is the `lev-catalog-1` byte format:
compact JSON, no whitespace, decimal integers, fixed key order
(format, bucket, nodes; per node op, layer, numerics, weights,
inputs, outputs), weights sorted by (role, name, layout), node and
operand order preserved. Strings escape quote and backslash, use
short escapes for newline/carriage-return/tab, lowercase `\u00xx`
for other C0 controls, raw UTF-8 elsewhere. `Program::digest` is
SHA-256 of those bytes. Validation includes dataflow (every input
produced by an earlier node or the external `token`), so an invalid
program has no canonical form or digest. The exact GGUF block type
is weight identity outside this format and does not change the
digest.

## Provider and qualification contracts

`lev_catalog::provider` defines `ProviderDecl` (declared ops and
buckets), `Candidate`s (baseline first), and `QualificationManifest`
(`lev-manifest-1`) — gate evidence for one (program digest,
provider, bucket), with fixture digest, sample count and rejection
reasons recorded. `validate_against` binds a manifest to its
provider declaration and program (coverage, bucket, digest);
`validate` alone only checks the manifest is well-formed. Selection
is deterministic: fastest qualified candidate, but the baseline is
kept unless beaten by more than the manifest margin (a rejected
baseline has no margin protection); ties go to the lower index. The
manifest has a canonical form and digest, and is evidence, not a
servable artifact; sealing additionally binds the selected
candidate, materialized weights and toolchain.

## Next M0 steps

1. Extend `steps_equal` parity to catalog-lowered streams for every
   column count.
2. Metal conformance fixtures against the op contracts.
3. Remove the automatic IR-to-hand-written fallback in `gpu.rs`
   (currently logged, not silent).
