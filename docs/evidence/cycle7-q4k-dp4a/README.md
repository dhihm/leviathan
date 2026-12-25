# Cycle 7 evidence: int8 dp4a `q4k_matvec` (backlog #5, slice 3)

Status: **measured on Colab T4 (2026-12-17).** Qwen2.5-1.5B-Instruct
Q4_K_M decode: 64 tokens in 0.457 s = **139.9 tok/s**, vs the cycle-6 fp32
path at 68.4 tok/s — **2.04x against Leviathan's own previous kernel**.
Sealed selection: `q4k_matvec` variant **dp4a R=2** (16 candidates over
4 shapes); real-weight gate pass (4 shapes); token-stream sanity pass
(65 tokens, 23 distinct, 252 printable); optional logits gate skipped.
The same-T4 llama.cpp Q4_K_M number was measured on 2026-12-18:
**135.15 tok/s** median of 5 reps [134.5, 135.15, 135.64, 135.62, 134.0],
GPU offload verified (`llama_supports_gpu_offload()` true, cu124 wheel
forced by direct URL after `--extra-index-url` silently installed PyPI's
newer CPU wheel). That puts Leviathan at **139.9 / 135.15 = 1.04x** vs
llama.cpp Q4_K_M on T4. Caveat: the two sides were measured in different
Colab sessions (Leviathan 2026-12-17 single 64-token run; llama.cpp
2026-12-18 median of 5), so a same-session head-to-head median on both
sides is still owed before this margin is treated as settled.

## Diagnosis

Cycle-6 run 4 decoded Qwen2.5-1.5B-Instruct Q4_K_M at 68.4 tok/s (64 tokens
in 0.936 s). The cycle-5 `q4k_matvec_rows` kernel consumes fp32 activations
and, for every 32-weight Q4_K sub-block and every row, extracts 32 nibbles
and issues 32 scalar FMAs. The kernel is instruction-bound, not
bandwidth-bound: the effective rate is about 68 GB/s against the T4's ~320
GB/s. The Q4_0 path reaches 176.7 tok/s because its dp4a kernel already does
4 int8 MACs per instruction. The fix is the same idea for Q4_K: quantize the
activation to int8 per 32-element group and use `__dp4a` on the raw nibbles.

## Candidate

A new catalog candidate `q4k_matvec` variant **dp4a**, R in {2, 4, 8}, next
to the sealed **fp32 R=4** cycle-5 kernel. Selection is measured; the
manifest records both variants and the per-shape winner. A failed candidate
is never timed.

### Arithmetic

The decode graph already quantizes activations per 32-element group with
`warp_quantize_group32`:

- `sx[g] = max|x| / 127` (fp32; 1.0 for an all-zero group),
- `xq[i] = lrintf(x[i] / sx[g])`, clipped to [-127, 127],
- `sumq[g] = sum(xq)` in int32,
- `qxe`/`qxo` hold the lev-Q4_0 even/odd int8 layout
  (`qxe[g,w].byte b = xq[8w+2b]`, `qxo[g,w].byte b = xq[8w+2b+1]`).

A Q4_K sub-block is exactly 32 weights, so the activation group
`g = super-block * 8 + sub-block` aligns exactly with the `(d*scale, dmin*min)`
pair. With `w_i = d*sc*q_i - dmin*mn` and `x_i ≈ sx*xq_i`, each sub-block
contributes

```
y += sx * ( (d*sc) * sum(q_i * xq_i) - (dmin*mn) * sum(xq_i) )
```

The integer dot is 8x `__dp4a` per sub-block (4 nibbles per byte; 32
elements), and the `sum(xq)` term is the already-precomputed `sumq[g]`.

### Layout reconstruction

The nibbles are the low (even sub-block) or high (odd sub-block) nibbles of
the 32 chunk bytes, in natural element order. The activation int8 bytes are
stored even/odd, so the kernel reconstructs natural-order 4-byte words with
`__byte_perm`:

```
__byte_perm(qxe_word, qxo_word, 0x5140) -> xq[8w+0 .. 8w+3]
__byte_perm(qxe_word, qxo_word, 0x7362) -> xq[8w+4 .. 8w+7]
```

The nibble shift is `high * 4` (a per-lane variable shift), not an `if/else`:
`high` varies across the 32 lanes, so a branch would be divergent and would
double the dp4a instruction count.

### No extra decode-graph launches

The existing producers already write the int8 buffers:

- `rmsnorm_quant_f32` writes `qxe/qxo/sx/sumq` for the Q/K/V and gate/up
  inputs (the fp32 `xn` store is only needed by the fp32 variant);
- `attn_decode_gqa_quant` writes the quantized attention output for the Wo
  input (the fp32 `attn_out` variant is only needed by the fp32 variant);
- `swiglu_quant_f32` writes `qxe2/qxo2/sx2/sumq2` for the down input. The
  fp32 path used `swiglu_f32`; the dp4a path switches to the existing
  quantized SwiGLU kernel, so the kernel count is unchanged.

The fp32 variant keeps `rmsnorm_quant_f32_xn`, `attn_decode_gqa_quant_f32`
and `swiglu_f32`, so the cycle-5/6 arithmetic and its sealed R=4 are
unchanged.

## What was implemented

- `tools/cuda-prototype/whole_model4.cu` (+ mirror `whole_model_cuda4.py`)
  - `q4k_matvec_dp4a_rows<R>`: int8 activation dp4a kernel, same warp/row
    partition and epilogue as the sealed fp32 kernel.
  - `LevQ4KCtx.variant`, `lev_q4k_matvec_create_dp4a`, and variant dispatch
    in `lev_q4k_matvec_run` / `_bench`.
  - `lev_launch_q4k_matvec_dp4a`: stream launcher for the decode graph.
- `tools/cuda-prototype/whole_model2.cu` (+ mirror `whole_model_cuda2.py`)
  - `LevModelDesc.q4k_variant` (0 = fp32, 1 = dp4a).
  - `lev_launch_q4k_site`: one variant-aware launch per native Q4_K site.
  - Per-layer dispatch selects the quant-only or fp32 producer per variant
    in both single-stream bodies (`lev_launch_session_ops` and
    `lev_decode_step`).
- `tools/cuda-prototype/whole_model_q4k.py`
  - `quantize_act_i8`, `unpack_act_i8`, `q4k_dp4a_oracle`,
    `q4k_emulate_matvec_dp4a`.
  - `CudaQ4KBackend.create(..., variant=...)`.
  - `qualify_q4k` runs the sealed fp32 R=4 plus dp4a R in {2,4,8}, gates
    each against its own oracle, times only gate-passing candidates, and
    selects the fastest per shape and overall; the whole-model binding uses
    the overall winner and the manifest records the per-shape winners.
  - `q4km_model_weight_gate(..., variant=...)` gates the real model bytes
    through the selected variant.
  - Dispatch write-set and CUDA source checks cover both variants.
- `tools/cuda-prototype/whole_model.py`
  - `q4k_variant` in the ctypes `LevModelDesc`, schema
    `lev-qualification-7`, selected variant/R plumbing, manifest fields.
- `tools/cuda-prototype/whole_model_common.py`
  - `build_manifest` records `selected.q4k_variant` next to `q4k_r`.
- `tools/cuda-prototype/host_syntax_check.py`
  - `__byte_perm` stub for the g++ host syntax pass.

## Correctness gates

### Offline (`--selftest`, no GPU)

- The int8 even/odd packing round-trips through natural order, and the group
  scale/sum are the exact `max|x|/127` and int32 sum.
- `q4k_emulate_matvec_dp4a` (the transcribed kernel arithmetic, including
  bias/residual epilogue) passes the scale-aware gate against
  `q4k_dp4a_oracle` for R in {2,4,8} and all epilogue variants, and is
  R-independent.
- The dp4a result differs from the fp32-activation oracle by the stated
  quantization error; this is asserted so the approximation cannot be
  silently replaced by an exact fp32 path.
- The per-layer dispatch write-set check covers all 2^7 binding mixes x
  fuse modes x both variants (512 traces). Negative controls prove the check
  rejects a dp4a Wo fed by the fp32 attention variant and a dp4a matvec
  reading the fp32 `xn` buffer.
- The CUDA source check proves both dispatch bodies read
  `m->q4k_variant`, use `lev_launch_q4k_site`, guard the fp32 attention
  variant with `wo_q4k && q4k_variant == 0`, and guard the dp4a down with
  `if (q4k_variant != 0)`. Negative controls flip those guards and must
  fail.
- The MLP dataflow (all-native and mixed Q4_0 down, fp32 and dp4a) matches
  the dequant oracle.

### On GPU, before the timed decode

The real model's Q4_K tensors (one per `(m,k)` shape) run through the
selected variant and are gated against the matching oracle with the
scale-aware rule `max|y-ref| <= 1e-4 + 1e-4*max|ref|`:

- fp32 variant: GGML Q4_K dequant + float64 matvec with fp32 activations;
- dp4a variant: the same weights with the exact per-32 int8 activation
  quantization the decode graph produces.

The distance to the fp32-activation oracle is recorded as `vs_fp32`
(informational; the deliberate int8 quantization error, not a pass/fail).

### On GPU, after the decode

The greedy token stream must be in-vocab, non-empty, non-degenerate and
decodable. The optional `--ref-logits` gate compares the prompt-end logits
with a stated tolerance against a llama.cpp Q4_K_M reference. A failing gate
aborts before the measurement is used. The logits gate may fail even when
the kernel is correct because Q6_K tensors still use the dequant->requant
Q4_0 fallback and the Q4_K token_embd/output uses the labeled requant
fallback; the gate is recorded, not hidden.

## Offline verification (this repository, no GPU)

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  ...
  [ok] Cycle 5 Q4_K dequant oracle: exact vs GGML reference loop, known scales, round-trips
  [ok] Cycle 5/7 q4k_matvec: fp32 R=4 sealed + dp4a R in {2,4,8}, tolerance gate, selection, manifest
  [ok] Cycle 7 int8 activation quantization: exact even/odd packing, dp4a oracle vs transcribed kernel
  [ok] Cycle 5/7 q4k_matvec qualification flow on a fake backend (corrupted dp4a candidate rejected)
  [ok] Cycle 6 Q4_K_M binding: classify, raw blocks, token/logits gates, manifest section
  [ok] Cycle 6 q4k_matvec fused epilogue math vs dequant oracle (bias/add_to_y, R=2/4/8)
  [ok] Cycle 7 q4k_matvec dp4a epilogue math vs the int8-activation oracle (bias/add_to_y, R=2/4/8)
  [ok] Cycle 6/7 native dispatch: fp32 and int8 activation flows covered for 512 binding/fuse/variant traces
  [ok] Cycle 6/7 native dispatch source: fp32/dp4a attention and SwiGLU variants are guarded per q4k_variant
  [ok] Cycle 6/7 native MLP path vs dequant oracle (fp32/dp4a, all-native and mixed Q4_0 down)
[selftest] PASS

$ python3 tools/cuda-prototype/host_syntax_check.py
[syntax] 221701 bytes of CUDA source, 80 launches rewritten
[syntax] PASS
```

The g++ pass is a host syntax pass only: it rewrites `<<<...>>>` launch
syntax and cannot validate device semantics.

## T4 protocol (pending)

```bash
# 1. Leviathan Q4_K_M with the cycle-7 candidate set:
#    fp32 R=4 (sealed) + dp4a R in {2,4,8} over 4 model shapes.
LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_dp4a_qualification.json

# 2. Valid same-T4 llama.cpp Q4_K_M decode (GPU offload verified):
tools/cuda-prototype/llama_q4km_bench.sh /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

The T4 run must record: the per-candidate gate/median for both variants and
all R, the selected variant/R per shape and overall, the real-weight gate for
the selected variant, the token gate, the optional logits gate, the decode
tok/s, the GPU/driver/CUDA/toolchain, the GGUF SHA-256, and the llama.cpp Q4_K_M
decode tok/s from the same machine and GGUF (interleaved A/B/A/B where
possible). The manifest schema is `lev-qualification-7`; `selected.q4km_variant`
records the whole-model variant.

**No cycle-7 number is quoted until that run exists.** If the dp4a candidate
loses to the sealed fp32 R=4 on the measured shapes, the fp32 kernel stays
selected and the cycle is reported as a negative result.

## Out of scope

- A fused gate/up dp4a variant (the current path still runs gate and up as
  two matvecs; fusing them is a follow-up only if the dp4a matvec lands and
  time permits).
- Native Q6_K (backlog #7), Q4_K_M chunked prefill, Q4_K_M batched decode,
  and any model other than Qwen2.5-1.5B-Instruct.
