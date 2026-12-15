# [experiment] Qwen2.5-1.5B Q4_0 on T4: multi-token CUDA graph — decode <RESULT> vs llama.cpp

> Prepared report. Fill every `<...>` from the Colab manifest before filing.
> Do not file with placeholders.

## Claim

Replaying K>1 decode steps per CUDA Graph launch improves Leviathan's
single-stream greedy decode from `<K1_TOKS>` tok/s (K=1 baseline) to
`<SELECTED_TOKS>` tok/s (K=<SELECTED_K>) on Qwen2.5-1.5B-Instruct Q4_0 on a
Colab Tesla T4, versus llama.cpp at `<RIVAL_TOKS>` tok/s: `<RATIO_VS_K1>`x the
K=1 baseline and `<RATIO_VS_RIVAL>`x llama.cpp.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Rival: llama.cpp `<LLAMA_COMMIT>`, CUDA build, `<LLAMA_COMMAND>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Manifest: `docs/evidence/cycle1-kstep-qualification/qualification.json`

## Model

- Repo/file: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_0.gguf`
- SHA-256: `<GGUF_SHA>`
- Prompt: `The capital of France is` (tokens `[785, 6722, 315, 9625, 374]`)
- Context bucket: 64 decode tokens, prompt 5 tokens, greedy, max_seq 512

## Change (Forge)

- Catalog program: the fused decode step (embed, 28 x 8 layer kernels, final
  norm, lm_head + argmax), unchanged.
- Bounded candidates: K in {1, 2, 4, 8} decode steps per graph launch.
- Oracle: the K=1 schedule, same prompt, same GGUF.
- Gate: exact greedy token stream for all timed tokens + final logits
  `max abs <= 1e-5`.
- Selection: fastest gate-passing K; K=1 remains the baseline.
- Manifest schema: `lev-qualification-1`.

## Measurement

- Warmup: 2 full graph launches per K (plus the prompt prefill).
- Runs: `<REPS>` per K, 64 timed tokens per run, median reported.
- Interleaving: `<YES/NO>` (A/B/A/B against llama.cpp where possible).

| K | median s | tok/s | gate | token match | logits max abs |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | `<...>` | `<...>` | pass | yes | `<...>` |
| 2 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 4 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| 8 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

Selected: K=`<SELECTED_K>` at `<SELECTED_TOKS>` tok/s.

## Correctness

- Oracle result: token stream `<MATCH/DIVERGED at token N>`; final logits
  max abs `<...>` (bound 1e-5).
- Output text: `<OUTPUT_HEAD>`.
- Caveats: single prompt, single 64-token bucket; long-context K selection is
  a separate bucket and is not claimed here.

## Reproduction

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
```

## Evidence

- Manifest: `docs/evidence/cycle1-kstep-qualification/qualification.json`
- Log: `docs/evidence/cycle1-kstep-qualification/colab-run.log`
