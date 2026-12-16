# Cycle 3 evidence: batched decode

Status: B>1 candidates FAILED the per-sequence gate on Colab T4 on
2026-12-15 (aggregate 347/596/776 tok/s at B=2/4/8, but only the last
sequence matched its oracle; selected B=1 at 185.4 tok/s). Root cause: the
qualification reset copied the single session's KV — which holds only the
most recently prefilled prompt — into every batch slot. Fixed 2026-12-16 by
re-prefilling each slot on reset (qualification and final batched decode),
with a fake-runner regression test modelling single-session KV ownership.
The 776 tok/s figure is not a valid result. T4 re-verification pending.

This directory is the evidence slot for backlog #3 in
`docs/AUTONOMOUS_LOOP.md`: turning decode batch size B into a bounded, gated,
measured candidate set so one weight pass serves B sequences.

## What changed

- `tools/cuda-prototype/whole_model.cu`
  - Batched kernels (`embed_q4_0_batch`, `rmsnorm_quant_f32_batch`,
    `dp4a_qkv_batch`, `rope_and_kv_store_batch`,
    `attn_decode_gqa_quant_batch`, `dp4a_rows_batch`,
    `dp4a_gate_up_swiglu_quant_batch`, `dp4a_lm_head_argmax_batch`,
    `argmax_stage2_batch`, `advance_step_params_batch`) built on
    `lev_dot_rows_batch` / `lev_store_rows_batch`.
  - `LevBatchSession` with B in {1,2,4,8}, K steps per CUDA Graph, B KV-cache
    slots and B rows of every activation buffer; entry points
    `lev_batch_session_create_k` / `_step_k` / `_step` / `_read_logits` /
    `_import_kv` / `_sync` / `_destroy`.
- `tools/cuda-prototype/whole_model.py`
  - Batched runner methods, prompt/gate/selection/decode helpers,
    `qualify_batch`, manifest `lev-qualification-3`, CLI/env knobs, selftest.

## Candidate set

| op | candidates | notes |
| :-- | :-- | :-- |
| `q4_decode_batch` | B in {1,2,4,8} | B=1 is the batch-path baseline; the oracle is the production single-sequence session at K=1 |

The batched kernels keep the single-sequence per-row accumulation order (lane
striding `g += 32`, per-row accumulator, same 32-lane butterfly), so sequence
b's output is bit-identical to a B=1 run of the same prompt. The gate verifies
this on device before any candidate is timed.

## Gate

- Oracle: the production single-sequence session decoding each prompt alone
  with K=1 (the same path used for the single-stream baseline).
- Pass: exact greedy token stream for **every** sequence (the first token from
  prefill plus all decoded tokens) and final logits within `1e-5`.
- A mismatch in one sequence rejects the whole candidate.
- The batched prefill imports the single-session prompt KV into each batch slot
  (`cudaMemcpy2D`, all layers in one copy), so the batch starts from exactly
  the oracle's prompt state.

## Measurement

- Aggregate tok/s = `B * n_tokens / median_time`.
- Per-sequence tok/s = `n_tokens / median_time` (the batch is lockstep, so all
  sequences advance at the same rate).
- The single-stream reference is measured in the same run: per-sequence tok/s
  and a sequential aggregate over the same prompt set.
- `reps` samples per candidate with the prompt KV restored before every timed
  rep; the median is reported.
- TTFT is **not** claimed in this cycle: the batched prefill reuses the
  single-sequence prompt path and imports its KV, so the measured prefill cost
  is not a batched-prefill number. Chunked/batched prefill is backlog #4.

## Reproduce

```bash
python3 tools/cuda-prototype/whole_model.py --selftest

# Fresh Colab T4 (qualifies kernels, K, then B; writes the manifest; decodes
# single-stream and with the selected B):
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py

# Or on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Batched qualification only (skip the kernel sweep):
colab run --gpu T4 --timeout 0 \
  --env LEV_NO_KERNEL_QUALIFY=1 \
  tools/cuda-prototype/whole_model.py
```

The manifest is written to `/tmp/lev_whole_model_qualification.json` and
printed between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`. Copy it here as
`qualification.json`, fill in the measured fields in `issue-report.md`, and
file the issue.

Manifest shape (`lev-qualification-3`, abbreviated):

```json
{
  "schema": "lev-qualification-3",
  "device": {"name": "Tesla T4", "arch": "sm_75"},
  "model": {"sha256": "..."},
  "source": {"cuda_sha256": "..."},
  "candidates": [{"k": 1, "tok_s": 184.0, "gate": {"pass": true}}],
  "selected": {"k": 8, "tok_s": 184.0, "b": 8, "aggregate_tok_s": 1200.0, "per_seq_tok_s": 150.0},
  "batch": {
    "op": "q4_decode_batch",
    "candidates": [
      {"b": 1, "k": 8, "aggregate_tok_s": 184.0, "per_seq_tok_s": 184.0,
       "gate": {"pass": true, "all_tokens_match": true, "logits_max_abs": 0.0,
                "per_sequence": [{"seq": 0, "tokens_match": true}]}}
    ],
    "selected_b": 8,
    "single_stream": {"per_seq_tok_s": [184.0], "sequential_aggregate_tok_s": 184.0},
    "rival": {"engine": "llama.cpp", "single_decode_tok_s": 137.7,
              "batched_aggregate": "measured separately (llama-bench -np)"}
  },
  "rival": {"engine": "llama.cpp", "decode_tok_s": 137.7}
}
```

## Rival

llama.cpp parallel decode: the single-stream reference is 137.7 tok/s (issue
#14, same GGUF, same Colab T4). The batched aggregate must be measured
separately on the same machine with `llama-bench -np 8` (and `-np 2`, `-np 4`)
and reported next to Leviathan's aggregate; it is **not** part of this run and
must not be inferred from the single-stream number.
