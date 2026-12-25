# Cycle 4 evidence: chunked prefill

Status: **measured on Colab T4 (2026-12-16)**. The gate passed exactly for
all 9 candidates (3 lengths x 3 M values); selected M=64. Prefill at length
512 is 523.34 tok/s vs 105.94 tok/s token-by-token (4.94x); at length 2048 it
is 363.5 tok/s vs 39.46 tok/s (9.21x). Token-by-token prefill at length 64
was 201.73 tok/s. llama.cpp prefill was **not** measured in this run; the
rival comparison remains open.

This directory is the evidence slot for backlog #4 in
`docs/AUTONOMOUS_LOOP.md`: turning the prefill chunk size M into a bounded,
gated, measured candidate set so a prompt chunk is projected through every
weight matrix in one pass instead of one decode step per token.

## What changed

- `tools/cuda-prototype/whole_model3.cu` (new; mirrored byte-for-byte in
  `whole_model_cuda3.py`, concatenated after `whole_model2.cu`)
  - `dp4a_gemm_rows<R, MT, NWROW, F16SC>`: chunk projection GEMM. One warp owns
    R=8 output rows x MT=4 token columns; the 32 lanes still stride the K
    groups and reduce with the same butterfly as the decode matvec, so the
    per-element accumulation order is unchanged and the weight is reused by
    all four columns.
  - `embed_q4_0_rows`, `rope_and_kv_store_rows`,
    `attn_prefill_chunk_quant`, `swiglu_quant_f32_rows`: the verified decode
    kernels applied row-for-row (attention keeps the sequential online-softmax
    loop over `t = 0..pos`).
  - `LevPrefillCtx` and `lev_prefill_create` / `_destroy` / `_run` /
    `_run_chunk` / `_read_logits` / `_sync` / `_bench_samples`.
- `tools/cuda-prototype/whole_model_prefill.py` (new): bounded M set, prompt
  builder, exact-or-tolerance logits gate, per-bucket + overall selection,
  manifest section, `CudaPrefillBackend`, ctypes bindings and selftest.
- `tools/cuda-prototype/whole_model_common.py` (new): host helpers moved out
  of `whole_model.py` so every file stays under 120 KB.
- `tools/cuda-prototype/whole_model.py`: schema `lev-qualification-4`,
  `prefill` manifest section, new knobs, `max_seq` widened to the longest
  qualified prompt, demo prefill switched to the selected M.

## Candidate set

| op | candidates | notes |
| :-- | :-- | :-- |
| `q4_prefill_chunk` | M in {16, 32, 64} | chunk rows per weight pass; the oracle is the production token-by-token prefill |

## Gate

- Oracle: the production token-by-token prefill of the same prompt (K=1
  session, final logits + argmax), measured in the same run.
- Pass: prompt-end logits bitwise equal (`mode: exact`) or within the stated
  `1e-5` bound (`mode: tolerance`); a candidate above the bound is `failed`
  and is never timed.
- The gate is stated in the manifest (`prefill.gate`).

## Measurement

- Prefill tok/s = `prompt_tokens / median_time`, median over `--prefill-reps`
  samples, per prompt length bucket (64 / 512 / 2048).
- The token-by-token baseline is measured in the same run with the same prompt
  and the same final logits + argmax work, so the ratio is like-for-like.
- Chunked timing uses CUDA events around the whole prompt (all chunks + the
  final norm/LM head/argmax); the baseline uses the production Python path
  (wall clock, which is what the engine actually pays today).

## Measured result (Colab T4, 2026-12-16)

| length | token-by-token tok/s | chunked tok/s | speedup | gate |
| :-- | --: | --: | --: | :-- |
| 64 | 201.73 | not in the merged record | - | exact (all candidates) |
| 512 | 105.94 | 523.34 | 4.94x | exact |
| 2048 | 39.46 | 363.5 | 9.21x | exact |

Selection: M=64, the fastest passing candidate in every length bucket; the
prompt-end logits gate was `mode: exact` for all 9 candidates. The gain grows
with prompt length, as expected for a weight pass amortized over a larger
chunk; the 2048 bucket is still bounded by the chunk attention re-reading the
KV cache per query row, which is the structural expectation stated in §12 of
`docs/AUTONOMOUS_LOOP.md`.

**Rival gap:** llama.cpp prefill (`llama-bench -p 64/512/2048`) was not run in
this session. It must be measured on the same T4 and reported next to these
numbers before any relative prefill claim is filed; it is not inferred from
the decode number.

## Reproduce

```bash
python3 tools/cuda-prototype/whole_model.py --selftest

# Fresh Colab T4 (qualifies kernels, K, B and M; writes the manifest; decodes
# single-stream and batched):
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py

# Or on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Prefill qualification only (skip the kernel sweep):
colab run --gpu T4 --timeout 0 \
  --env LEV_NO_KERNEL_QUALIFY=1 \
  tools/cuda-prototype/whole_model.py
```

> **Bootstrap note:** `colab run` pushes only `whole_model.py`. In single-file
> mode that file fetches the split modules (`whole_model_cuda*.py`,
> `whole_model_common.py`, `whole_model_prefill.py`, `whole_model_batch.py`)
> from the `main` branch, so the new files must be committed and pushed before
> the bootstrap run (or the run must use repository mode with the directory
> uploaded). Offline verification of that single-file path is in
> `docs/AUTONOMOUS_LOOP.md` §12.

The manifest is written to `/tmp/lev_whole_model_qualification.json` and
printed between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`. Copy it here as
`qualification.json`, fill in the measured fields in `issue-report.md`, and
file the issue.

Manifest shape (`lev-qualification-4`, abbreviated):

```json
{
  "schema": "lev-qualification-4",
  "device": {"name": "Tesla T4", "arch": "sm_75"},
  "model": {"sha256": "..."},
  "source": {"cuda_sha256": "..."},
  "selected": {"k": 8, "b": 8, "prefill_m": 64, "prefill_tok_s": 0.0},
  "prefill": {
    "op": "q4_prefill_chunk",
    "lengths": [64, 512, 2048],
    "token_by_token": {"64": {"tok_s": 190.0}, "512": {"tok_s": 190.0}},
    "candidates": [
      {"m": 16, "length": 64, "tok_s": 0.0, "speedup": 0.0,
       "gate": {"pass": true, "mode": "exact", "logits_max_abs": 0.0}}
    ],
    "selected_m": 64,
    "selected_per_length": {"64": 64, "512": 64, "2048": 64},
    "gate": {"oracle": "token-by-token prefill prompt-end logits",
             "tolerance": 1e-05},
    "rival": {"engine": "llama.cpp", "prefill_tok_s": "measured separately"}
  }
}
```

## Rival

llama.cpp prefill must be measured separately on the same machine with
`llama-bench -p 64`, `-p 512` and `-p 2048` (same GGUF, same quant) and
reported next to Leviathan's prefill tok/s; it is **not** part of this run and
must not be inferred from the decode number.
