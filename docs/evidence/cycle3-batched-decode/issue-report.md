# [experiment] Qwen2.5-1.5B Q4_0 on T4: batched decode B in {1,2,4,8} — aggregate <RESULT> vs llama.cpp

> Prepared report. Fill every `<...>` from the Colab manifest before filing.
> Do not file with placeholders.

## Claim

Batched decode (one weight pass serves B sequences) improves Leviathan's
aggregate greedy decode throughput from `<BASELINE_TOKS>` tok/s single-stream to
`<SELECTED_AGGREGATE_TOKS>` tok/s at B=`<SELECTED_B>` on Qwen2.5-1.5B-Instruct
Q4_0 on a Colab Tesla T4, with `<PER_SEQ_TOKS>` tok/s per sequence, versus
llama.cpp at `<RIVAL_SINGLE_TOKS>` tok/s single-stream and
`<RIVAL_BATCH_AGGREGATE_TOKS>` tok/s batched aggregate.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Rival: llama.cpp `<LLAMA_COMMIT>`, CUDA build, `<LLAMA_COMMAND>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Manifest: `docs/evidence/cycle3-batched-decode/qualification.json`

## Model

- Repo/file: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_0.gguf`
- SHA-256: `<GGUF_SHA>`
- Quant: Q4_0 weights, fp16 scales, fp16 KV cache
- Prompts: `The capital of France is` plus B-1 distinct equal-length variants
  (final token varied per sequence); greedy, `<N_TOKENS>` decode tokens
  per sequence, max_seq 512
- Context bucket: `<PROMPT_TOKENS>` prompt tokens, `<N_TOKENS>` decode tokens

## Change (Forge)

- Catalog op: `q4_decode_batch` (one weight pass serves B sequences).
- Bounded candidates: B in {1,2,4,8}; K from the cycle-1/2 manifest.
- Oracle: the production single-sequence session decoding each prompt alone
  with K=1.
- Gate: exact greedy token stream for **every** sequence (prefill token plus
  all decoded tokens) and final logits <= `1e-5`.
- Selection: fastest median aggregate tok/s among gate-passing candidates.
- Manifest schema: `lev-qualification-3`.

## Measurement

- Warmup: graph capture + one warmup decode, then the prompt KV is restored
  before every timed rep.
- Runs: `<REPS>` samples per candidate, median reported.
- Interleaving: `<YES/NO>` (A/B/A/B against llama.cpp where possible).

### Batch candidates

| B | K | median s | aggregate tok/s | per-seq tok/s | per-seq token match | logits max abs |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | `<K>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 2 | `<K>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 4 | `<K>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 8 | `<K>` | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

Selected: B=`<SELECTED_B>`, aggregate `<SELECTED_AGGREGATE_TOKS>` tok/s,
`<PER_SEQ_TOKS>` tok/s per sequence.

### Rival

| engine | single tok/s | batched aggregate tok/s | command |
| :-- | :-- | :-- | :-- |
| llama.cpp | `<RIVAL_SINGLE_TOKS>` | `<RIVAL_BATCH_AGGREGATE_TOKS>` | `llama-bench -m <gguf> -n 64 -np <B> -ngl 99` |
| Leviathan | `<BASELINE_TOKS>` | `<SELECTED_AGGREGATE_TOKS>` | `whole_model.py` |

## Correctness

- Per-sequence oracle result: `<PASS/FAIL>` per candidate; all timed candidates
  reproduced every sequence's greedy token stream exactly.
- Output text: `<OUTPUT_HEAD>` for sequence 0 at the selected B.
- Caveats: lockstep batch (all sequences advance at the same rate); equal-length
  prompts; one model, one context bucket.

## Reproduction

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
# or
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py
```

## Evidence

- Manifest: `docs/evidence/cycle3-batched-decode/qualification.json`
- Logs: `<...>`
