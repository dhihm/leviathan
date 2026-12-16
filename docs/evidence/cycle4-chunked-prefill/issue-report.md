# [experiment] Qwen2.5-1.5B Q4_0 on T4: chunked prefill M in {16,32,64} — <RESULT> vs token-by-token prefill

> Prepared report. Fill every `<...>` from the Colab manifest before filing.
> Do not file with placeholders.

## Claim

Chunked prefill (M prompt rows per weight pass) improves Leviathan's prefill
throughput from `<BASELINE_TOKS>` tok/s token-by-token to
`<SELECTED_TOKS>` tok/s at M=`<SELECTED_M>` on Qwen2.5-1.5B-Instruct Q4_0 on a
Colab Tesla T4, with prompt-end logits `<EXACT_OR_TOLERANCE>` vs token-by-token
prefill. llama.cpp prefill is reported separately at `<RIVAL_PREFILL_TOKS>`.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Rival: llama.cpp `<LLAMA_COMMIT>`, CUDA build, `llama-bench -p <P>` with P in
  {64, 512, 2048}, same GGUF SHA-256
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Manifest: `docs/evidence/cycle4-chunked-prefill/qualification.json`

## Model

- Repo/file: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_0.gguf`
- SHA-256: `<GGUF_SHA>`
- Quant: Q4_0 weights, fp16 scales, fp16 KV cache
- Prompt: `The capital of France is` extended deterministically to
  `<PROMPT_TOKENS>` tokens per bucket; greedy, `max_seq` `<MAX_SEQ>`

## Change (Forge)

- Catalog op: `q4_prefill_chunk` (M prompt rows per weight pass).
- Bounded candidates: M in {16, 32, 64}; K and B from the cycle-1/3 manifest.
- Oracle: the production token-by-token prefill of the same prompt (K=1
  session, final logits + argmax).
- Gate: prompt-end logits bitwise equal (`mode: exact`) or within the stated
  `1e-5` (`mode: tolerance`); a failed candidate is never timed.
- Selection: per prompt length bucket, fastest median prefill tok/s among
  gate-passing candidates; overall winner must pass every bucket.
- Manifest schema: `lev-qualification-4`.

## Measurement

- Warmup: one untimed run per candidate, then `--prefill-reps` timed samples;
  the median is reported.
- Chunked timing: CUDA events around the whole prompt (all chunks + final
  norm/LM head/argmax). Baseline: the production token-by-token Python path,
  wall clock, same prompt and same final work.

### Prefill candidates

| M | prompt tokens | median s | prefill tok/s | speedup vs token-by-token | gate | logits max abs |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 16 | 64 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 32 | 64 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 64 | 64 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 16 | 512 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 32 | 512 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 64 | 512 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 16 | 2048 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 32 | 2048 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 64 | 2048 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

Selected: M=`<SELECTED_M>`, `<SELECTED_TOKS>` tok/s at the `<BUCKET>` bucket
(`<SPEEDUP>`x token-by-token `<BASELINE_TOKS>` tok/s).

## Correctness

- Gate mode: `<EXACT_OR_TOLERANCE>`; max abs prompt-end logits difference
  `<MAX_ABS>`; top-1 next token `<MATCH_OR_NOT>`.
- The chunked path is bit-exact by construction: the projection GEMM keeps the
  decode kernel's lane-strided group order and 32-lane butterfly, attention
  keeps the sequential online-softmax loop over `t = 0..pos`, and RoPE /
  RMSNorm / SwiGLU / LM head are the verified decode kernels applied per row.
- Any `mode: tolerance` result is reported with its `logits_max_abs`; a
  `mode: failed` candidate is rejected before timing.

## Rival

llama.cpp prefill on the same machine, same GGUF SHA-256, same quant:
`llama-bench -p 64`, `-p 512`, `-p 2048` → `<RIVAL_PREFILL_TOKS>` tok/s.
Measured separately from this run; never inferred from the decode number.

## Reproduction

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
```

Manifest: `docs/evidence/cycle4-chunked-prefill/qualification.json`
(`MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END` in the Colab log).

## Evidence

- Manifest JSON: `docs/evidence/cycle4-chunked-prefill/qualification.json`
- Colab log: `docs/evidence/cycle4-chunked-prefill/colab.log`
- CUDA source SHA-256 `<CUDA_SHA>`, Python SHA-256 `<PY_SHA>`
- Rival output: `docs/evidence/cycle4-chunked-prefill/llama-bench.txt`
