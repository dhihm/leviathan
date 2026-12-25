# Cycle 6 evidence: whole-model Q4_K_M decode (backlog #5, slice 2)

Status: **T4 run 4 is valid: 68.4 tok/s, token gate pass**. The first three
attempts are recorded below as the failure history (load, qualification and
garbage-output fixes). Run 4 (2026-12-16, Colab Tesla T4) loaded the Q4_K_M
GGUF, passed the real-weight `q4k_matvec` gate on all four model shapes
(`max_abs <= 1.38e-6` against the GGML Q4_K dequant + float64 matvec
oracle), passed the token-stream sanity gate (65 tokens, 23 distinct, 252
printable characters, every id in vocab) and decoded 64 tokens in 0.936 s:
**68.4 tok/s**. The optional logits gate was skipped (no llama.cpp Q4_K_M
reference was supplied). The decoded text is coherent:
`' Paris. The capital of France is also the capital of which country?\nThe
capital of France is Paris. The capital of France is also the capital of
France. There is no other country that is the capital of France. The capital
of France is the city of Paris, located in the country of France. Therefore,
the answer'`. The final `q4k_whole_model` section is saved as
`docs/evidence/cycle6-q4k-whole-model/q4km-run4.json`.

The 68.4 tok/s is correct but slow: the cycle-5 `q4k_matvec_rows` consumes
fp32 activations and does 32 scalar FMAs per 32-weight sub-block per row, so
the decode is instruction-bound (~68 GB/s effective against the T4's ~320
GB/s). That is the cycle-7 target (an int8 dp4a variant); the fp32 kernel
stays in the catalog as the sealed cycle-5 candidate.

**The llama.cpp Q4_K_M number is still missing.** The 6.6 tok/s reading that
circulated was a CPU run (the model was not offloaded to the GPU) and is
invalid as a same-T4 rival. No Q4_K_M multiplier is claimed. The only valid
same-T4 comparison in this repository is the Q4_0 result: 176.7 tok/s vs
llama.cpp Q4_0 137.7 tok/s (1.28x), which is Q4_0, not Q4_K_M.

This is slice 2 of backlog #5 in `docs/AUTONOMOUS_LOOP.md`: a whole-model
Q4_K_M decode path for Qwen2.5-1.5B-Instruct, using the cycle-5 `q4k_matvec`
kernel with its **sealed R=4**.

## What was implemented

- **Quant selection.** `--quant q4_k_m` (or `LEV_QUANT=q4_k_m`) selects the
  Q4_K_M GGUF `qwen2.5-1.5b-instruct-q4_k_m.gguf` from the same HF repo as the
  Q4_0 path (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`) through the existing download
  and cache mechanism. The default remains `q4_0` and the Q4_0 path is
  unchanged.
- **Native Q4_K binding.** GGML Q4_K tensors (ggml type 12) are read as raw
  `block_q4_K` bytes (`GGUFReader.read_q4k_blocks`) and bound into
  `LevLayerWeights` (`wq_q4k`, `wk_q4k`, `wv_q4k`, `wo_q4k`, `wgate_q4k`,
  `wup_q4k`, `wdown_q4k`). The decode graph calls the cycle-5 kernel through
  `lev_launch_q4k_matvec` with the sealed R=4. Q4_K is never requantized:
  `read_q4_packed` still refuses type 12, `read_q4k_blocks` fails on any
  non-Q4_K tensor, and a Q4_K embedding/lm_head is never bound natively: the
  embedding-lookup and lm_head kernels are lev-Q4_0-only, so a Q4_K
  `token_embd.weight`/`output.weight` takes the **labeled
  `q4k_dequant_requant` fallback** (GGML Q4_K dequant -> lev-Q4_0, recorded
  in `fallback_bindings`, `q4k_requant_bindings` and the manifest).
- **Mixed Q4_K_M tensors.** The Qwen Q4_K_M GGUF stores `token_embd` as
  Q4_K (this is what the first T4 run hit: the previous code assumed Q6_K
  and failed with `NotImplementedError: token_embd.weight is Q4_K`). The
  loader classifies every tensor: Q6_K (type 14) and F16/F32 keep the
  existing dequant->requant / lev-Q4_0 path, and a Q4_K embedding/lm_head
  uses the labeled fallback above. Neither is native: native Q6_K is
  backlog #7 and native Q4_K embedding/lm_head is not implemented (the
  labeled fallback is the stated approximation).
- **Decode-path changes.** `rmsnorm_quant_f32_xn` writes the fp32 RMSNorm
  output as well as the int8 quantized copy, because `q4k_matvec` consumes
  fp32 activations. `swiglu_f32` writes an fp32 SwiGLU activation for a
  native Q4_K `ffn_down`; a Q4_0 down keeps `swiglu_quant_f32`. The per-layer
  dispatch selects the native q4k launcher or the existing dp4a/ru launcher
  per projection. A layer with native Q4_K Q/K/V uses separate q4k/dp4a
  launches instead of the fused QKV kernel; a native Q4_K `attn_output` uses
  the q4k launcher with residual add.
- **Honest prefill.** Chunked prefill and batched decode are Q4_0-only.
  `lev_prefill_create` and `lev_batch_session_create_k` fail loudly on a
  Q4_K_M model; the driver skips those qualifications and uses the
  single-stream token-by-token decode-path prefill. **No Q4_K_M chunked
  prefill or batched-decode claim is made.**
- **Per-shape kernel qualification.** The cycle-2 `q4_matvec` /
  `q4_gate_up_swiglu` candidates are lev-Q4_0-only. `qualify_kernels` now
  skips a site whose layer-0 weight is native Q4_K (no packed pointers) and
  records it under `kernels.skipped`; a Q6_K/F16/F32 fallback site (for
  example Qwen's Q6_K `ffn_down`) still has packed pointers and is qualified
  and schedulable. This fixes the second T4 failure
  (`TypeError: int() argument must be ... not 'NoneType'` on `wo_pw`).
- **Fused attention fp32 output (run-3 fix).** The native Q4_K
  `attn_output` matvec consumes fp32 activations, but the fused
  `attn_decode_gqa_quant` writes only the int8 quantized copy when
  `head_dim % 32 == 0` (the Qwen case); `m->attn_out` stayed unwritten and
  the decode emitted garbage. `attn_decode_gqa_quant_f32` always writes the
  fp32 attention output (and still quantizes when fused); both single-stream
  dispatch sites select it when `lw.wo_q4k != nullptr`.
- **Manifest.** The cycle-6 schema is `lev-qualification-6`; cycle 7 bumps
  it to `lev-qualification-7` and adds `sealed_variant`. A
  `q4k_whole_model` section records the op (`q4k_matvec`), slice 2, quant
  `Q4_K_M`, ggml type 12, sealed variant/R, native/fallback tensor counts,
  the real-weight gate, the token gate, the optional logits gate and the
  status. `selected.q4km_r`, `selected.q4km_variant` and `selected.quant`
  are set.

## Files changed

- `tools/cuda-prototype/whole_model.cu` (+ mirror `whole_model_cuda.py`)
  - `rmsnorm_quant_f32_xn`, `swiglu_f32`, Q4_K pointers in
    `LevLayerWeights`, `ffn_act`/`q4k_mode`/`q4k_rows_per_warp` in
    `LevModelDesc`, and `attn_decode_gqa_quant_f32` (run-3 fix: fp32
    attention output for a native Q4_K Wo).
- `tools/cuda-prototype/whole_model2.cu` (+ mirror `whole_model_cuda2.py`)
  - `lev_launch_q4k_matvec` forward declaration, per-layer native-Q4_K
    dispatch in `lev_launch_session_ops` and `lev_decode_step`, and the
    Q4_K_M guard in `lev_batch_session_create_k`; the native Q4_K Wo branch
    dispatches `attn_decode_gqa_quant_f32` (run-3 fix).
- `tools/cuda-prototype/whole_model3.cu` (+ mirror `whole_model_cuda3.py`)
  - Q4_K_M guard in `lev_prefill_create`.
- `tools/cuda-prototype/whole_model4.cu` (+ mirror `whole_model_cuda4.py`)
  - optional `bias` / `add_to_y` on `q4k_matvec_rows` (null/0 on the sealed
    op-level path) and the `lev_launch_q4k_matvec` stream launcher.
- `tools/cuda-prototype/whole_model.py`
  - `--quant` / `LEV_QUANT`, `read_q4k_blocks`, `_upload_mat`, native binding
    in `CudaModelRunner`, Q4_K_M gate plumbing, manifest section, and the
    `run_selftest` split-out.
  - Q4_K embedding/lm_head fix: `repack_gguf_q4_k_to_lev_q4` (row-chunked),
    `GGUFReader.read_q4k_dequant_to_lev_q4` (labeled fallback; only
    token_embd/output) and `CudaModelRunner._read_embed_or_head`, which
    records `fallback_bindings`/`q4k_requant_bindings`. The previous
    fail-loudly branch is removed; the Q4_K matrix path is unchanged
    (`read_q4_packed` still refuses type 12).
- `tools/cuda-prototype/whole_model_q4k.py`
  - `classify_weight_binding`, `q4km_whole_model_section`,
  `q4km_token_stream_check`, `q4km_logits_gate`, `q4km_model_weight_gate`,
    updated `q4k_manifest_section` scope, `q4k_dequant_requant` in the
    manifest tensors block, and the cycle-6 selftest.
  - Run-3 offline native-path checks: `q4k_emulate_matvec` (transcribed
    kernel math incl. bias/residual epilogue) vs the dequant oracle for
    R=2/4/8; `q4km_dispatch_trace`/`q4km_dispatch_check` (fp32 activation
    flow over all 2^7 binding mixes x fuse modes);
    `q4km_cuda_dispatch_source_check` (the fp32 attention variant guards the
    native Wo); `q4km_fused_mlp_check` (all-native and mixed Q4_0 down MLP
    vs the dequant oracle). Both dispatch checks carry negative controls that
    replay the pre-fix write set / attention launch and assert the check
    rejects them, so `--selftest` proves the checks would have caught run 3.
- `tools/cuda-prototype/whole_model_selftest.py`
  - `run_selftest` moved out of `whole_model.py` so every file stays under
    120 KB; same checks, now including the cycle-6 binding checks and the
    labeled Q4_K embedding requant fallback (synthetic Q4_K token_embd).
- `docs/AUTONOMOUS_LOOP.md`, `docs/evidence/cycle5-q4k-weights/` and this
  directory.

## Manifest section (cycle-6 schema `lev-qualification-6`; cycle 7 adds
`sealed_variant`)

The run adds a `q4k_whole_model` section (abbreviated; `<...>` is filled at
runtime). The qualification manifest is printed between
`MANIFEST_JSON_BEGIN`/`MANIFEST_JSON_END`; after the decode gates, the final
`q4k_whole_model` section (with the gates) is printed between
`Q4KM_JSON_BEGIN`/`Q4KM_JSON_END` and written to the manifest file.

```json
{
  "q4k_whole_model": {
    "op": "q4k_matvec",
    "slice": 2,
    "quant": "Q4_K_M",
    "ggml_type": 12,
    "sealed_variant": "fp32",
    "sealed_r": 4,
    "tensors": {
      "q4k_native": "<count>",
      "fallback": {"Q6_K": "<count>", "Q4_0": "<count>", "Q4_K": "<count>"},
      "q4k_dequant_requant": [
        {"name": "token_embd.weight", "m": "<vocab>", "k": "<hidden>"}
      ],
      "fallback_note": "Q6_K/F16/F32 keep the dequant->requant Q4_0 path; native Q6_K is backlog #7. A Q4_K token_embd/output takes the labeled q4k_dequant_requant fallback (its embedding/lm_head kernels are lev-Q4_0-only), not native Q4_K"
    },
    "weight_gate": {"pass": "<bool>", "records": "<one per (m,k) shape>"},
    "token_gate": {"pass": "<bool>", "distinct_tokens": "<n>"},
    "logits_gate": {"pass": "<bool or empty if no --ref-logits>"},
    "status": "T4 measurement recorded; token gate passed; optional logits gate skipped"
  },
  "selected": {"q4km_r": 4, "q4km_variant": "fp32", "quant": "Q4_K_M"}
}
```

## Correctness gates: what they prove and do not prove

### Offline (`--selftest`, no GPU)

A synthetic mixed-quant GGUF fixture goes through the loader binding logic:

- Q4_K (type 12) returns the exact raw `block_q4_K` bytes from
  `read_q4k_blocks`; `read_q4_packed` still refuses it (no silent requant).
- Q4_0 and Q6_K stay on the fallback path; an unsupported ggml type is
  classified as unsupported.
- A Q4_K `token_embd` takes the labeled `read_q4k_dequant_to_lev_q4`
  fallback: the requant is checked against the cycle-5 dequant oracle
  (error <= 0.5 group scale, cosine > 0.99), is chunk-size independent,
  rejects non-Q4_K tensors, and the loader records the fallback binding
  explicitly. Q4_0/Q6_K embeddings/heads keep `read_q4_packed`.
- The cycle-5 GGML Q4_K dequant oracle is checked bitwise against a literal
  reference loop, and the token/logits gate helpers are checked on good and
  bad inputs.

This proves the **binding logic and the host oracle**, not device execution,
not the decode graph, and not model quality.

### On GPU, before the timed decode

The real model's Q4_K tensors (one representative per `(m, k)` shape) run
through the sealed `q4k_matvec` and are gated against the GGML Q4_K dequant +
float64 matvec oracle with the cycle-5 scale-aware rule
`max|y - ref| <= 1e-4 + 1e-4 * max|ref|`.

This proves the kernel's dot product on the **actual model bytes**. The
real-weight gate uses `bias=null`/`add_to_y=0` (the op-level entry points);
the optional bias and residual-add variants are exercised by the end-to-end
decode gates below, not by this op-level gate. It does not prove the
decode-graph wiring or the generated text.

### On GPU, after the decode

The greedy token stream must be well-formed: every id in vocab, non-empty, at
least 4 distinct ids unless the stream is shorter, and at least one
non-whitespace decoded character. This rejects out-of-range, empty and
collapsed repeated-token streams; it does not prove the answer is correct.

### On GPU, optional (`--ref-logits`)

With `--ref-logits <reference.npy>`, the prompt-end logits are compared with a
stated tolerance: top-1 match, cosine >= 0.999, and
`max_abs <= 5e-3 + 5e-3 * max|ref|`. These are gate parameters, not measured
results; the observed metrics are recorded. A failing gate aborts the run
before the measurement is used. The reference should be llama.cpp Q4_K_M on
the same prompt, same GGUF SHA-256 and same machine. The tolerance is
overridable with `LEV_Q4KM_LOGITS_RTOL`, `LEV_Q4KM_LOGITS_ATOL` and
`LEV_Q4KM_LOGITS_MIN_COSINE` (defaults `5e-3`, `5e-3`, `0.999`); the manifest
records the values actually used.

**Known limitation:** Q6_K (attn_v, ffn_down, and output/token_embd when the
GGUF stores them as Q6_K) still uses the dequant->requant Q4_0 fallback, and
a Q4_K token_embd/output uses the labeled `q4k_dequant_requant` fallback.
Both are accuracy approximations, so a llama.cpp Q4_K_M logits gate may fail
even when the Q4_K kernel is correct. The gate is recorded, not hidden;
native Q6_K (backlog #7) and a native Q4_K embedding/lm_head are the fix.

## How to run the Q4_K_M decode on T4

```bash
# Q4_K_M whole-model decode; native Q4_K binding with sealed R=4.
# The Q4_K_M GGUF is downloaded from Qwen/Qwen2.5-1.5B-Instruct-GGUF and cached.
LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_qualification.json

# Or on Colab (env knobs, no positional args):
colab run --gpu T4 --timeout 0 \
  --env LEV_QUANT=q4_k_m --env LEV_DECODE_TOKENS=64 \
  --env LEV_MANIFEST=/tmp/lev_q4km_qualification.json \
  tools/cuda-prototype/whole_model.py

# With a llama.cpp Q4_K_M prompt-end logits reference (recommended):
LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_qualification.json \
  --ref-logits /tmp/llama_q4km_prompt_logits.npy
```

The default remains Q4_0:

```bash
python3 tools/cuda-prototype/whole_model.py --decode-tokens 64
```

Batched decode and chunked prefill are skipped automatically for Q4_K_M; the
run prints the reason and uses token-by-token prefill. A Q4_K_M model passed to
the batched or chunked-prefill entry points fails loudly.

## Offline verification (this repository, no GPU)

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] whole_model_cuda.py + whole_model_cuda2.py + whole_model_cuda3.py + whole_model_cuda4.py match whole_model.cu + whole_model2.cu + whole_model3.cu + whole_model4.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] Q4_K (type 12) parser recognized; dequant exact vs GGML reference; native binding returns raw blocks; no silent requant
  [ok] Q4_K token_embd/output: labeled dequant->lev-Q4_0 requant fallback (cos=0.99789), binding recorded
  [ok] CudaModelRunner load with Q4_K token_embd/output (mock CUDA lib): native layer Q4_K + labeled requant
  [ok] Cycle 6 mixed-quant loader binding: Q4_K native raw blocks, Q4_0/Q6_K fallback
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip
  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest
  [ok] Cycle 6 native Q4_K sites skip per-shape kernel qualification (no null-pointer deref)
  [ok] Cycle 3 batched-decode symbols and dispatch coverage
  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest
  [ok] Cycle 4 chunked prefill: bounded M set, logits gate, selection, manifest
  [ok] Cycle 4 chunked prefill qualification flow on a fake backend (gate + selection)
  [ok] Cycle 5 Q4_K dequant oracle: exact vs GGML reference loop, known scales, round-trips
  [ok] Cycle 5 q4k_matvec: bounded R set, tolerance gate, selection, manifest
  [ok] Cycle 5 q4k_matvec qualification flow on a fake backend (corrupted candidate rejected)
  [ok] Cycle 6 Q4_K_M binding: classify, raw blocks, token/logits gates, manifest section
  [ok] Cycle 6 q4k_matvec fused epilogue math vs dequant oracle (bias/add_to_y, R=2/4/8)
  [ok] Cycle 6 native dispatch: fp32 activation flow covered for 256 binding/fuse traces
  [ok] Cycle 6 native dispatch source: fp32 attention variant guards the Q4_K Wo
  [ok] Cycle 6 native MLP path vs dequant oracle (all-native and mixed Q4_0 down)
[selftest] PASS

$ python3 tools/cuda-prototype/host_syntax_check.py
[syntax] 206922 bytes of CUDA source, 72 launches rewritten
[syntax] PASS
```

The g++ pass is a host syntax pass only: it rewrites `<<<...>>>` launch syntax
and cannot validate device semantics.

> **Bootstrap note:** the Colab single-file path fetches the split modules
> (`whole_model_cuda*.py`, `whole_model_common.py`,
> `whole_model_prefill.py`, `whole_model_batch.py`, `whole_model_q4k.py`,
> `whole_model_selftest.py`) from `main`. The new/changed files must be
> committed and pushed before that bootstrap run; the repository-mode commands
> above work from the working tree.

## What remains for the Q4_K_M comparison

1. **Done (run 4):** the Q4_K_M decode is valid on the T4 — 68.4 tok/s,
   real-weight gate pass, token gate pass, coherent output. The
   `q4k_whole_model` section is in `q4km-run4.json`. The run-3 67.3 tok/s is
   invalid (garbage output) and must not be quoted.
2. **Still missing:** a valid llama.cpp Q4_K_M decode number on the same T4,
   same GGUF SHA-256, same prompt and generation settings, with GPU offload
   verified in the log. The 6.6 tok/s reading was CPU-only and invalid.
   Run `tools/cuda-prototype/llama_q4km_bench.sh <gguf>` on the same Colab
   T4; it fails loudly unless the model is offloaded to the GPU and prints
   the commit, driver, GGUF SHA-256 and the decode tok/s.
3. Optional: record llama.cpp Q4_K_M prompt-end logits for `--ref-logits` (or
   state that the optional logits gate was skipped, as run 4 did).
4. Cycle 7 (`docs/evidence/cycle7-q4k-dp4a/`) is the speed fix for the
   68.4 tok/s fp32 kernel: an int8 dp4a `q4k_matvec` candidate. No cycle-7
   tok/s is claimed until its T4 run passes the same gates.

Out of scope for this cycle: native Q6_K (backlog #7), Q4_K_M chunked prefill,
Q4_K_M batched decode, and any other model/architecture.
