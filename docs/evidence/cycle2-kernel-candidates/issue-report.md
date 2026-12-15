# [experiment] Qwen2.5-1.5B Q4_0 on T4: per-shape kernel candidates — decode <RESULT> vs llama.cpp

> Prepared report. Fill every `<...>` from the Colab manifest before filing.
> Do not file with placeholders.

## Claim

Per-shape selection of `(R, U, NW)` kernel candidates for `q4_matvec` and
`q4_gate_up_swiglu` improves Leviathan's single-stream greedy decode from
`<BASELINE_TOKS>` tok/s (cycle-1 selected K, current kernels) to
`<SELECTED_TOKS>` tok/s on Qwen2.5-1.5B-Instruct Q4_0 on a Colab Tesla T4,
versus llama.cpp at `<RIVAL_TOKS>` tok/s: `<RATIO_VS_BASELINE>`x the kernel
baseline and `<RATIO_VS_RIVAL>`x llama.cpp.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Rival: llama.cpp `<LLAMA_COMMIT>`, CUDA build, `<LLAMA_COMMAND>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`, kernel-set SHA-256 `<KERNEL_SET_SHA>`
- Manifest: `docs/evidence/cycle2-kernel-candidates/qualification.json`

## Model

- Repo/file: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` / `qwen2.5-1.5b-instruct-q4_0.gguf`
- SHA-256: `<GGUF_SHA>`
- Prompt: `The capital of France is` (tokens `[785, 6722, 315, 9625, 374]`)
- Context bucket: 64 decode tokens, prompt 5 tokens, greedy, max_seq 512

## Change (Forge)

- Catalog ops: `q4_matvec` (Wo, Wdown), `q4_gate_up_swiglu`.
- Bounded candidates: `q4_matvec` R in {2,4,8,16}, U in {1,2,4},
  NW in {4,8,16}, `R*U <= 16`; `q4_gate_up_swiglu` R in {2,4,8,16},
  U in {1,2,4}, NW = 32/R.
- Oracle: the current kernel on the same device buffers, per `(op, m, k)`
  bucket.
- Gate: bitwise-identical output buffers (float-only 1e-6 relative tolerance
  is stated and recorded if used); end-to-end token-exact + logits <= 1e-5.
- Selection: fastest median CUDA-event us/launch among gate-passing
  candidates; the current baseline is always in the race.
- Manifest schema: `lev-qualification-2`.

## Measurement

- Warmup: one launch per candidate bench call, plus the end-to-end gate.
- Runs: `<REPS>` samples per candidate, `<INNER>` back-to-back launches per
  sample, median reported.
- Interleaving: `<YES/NO>` (A/B/A/B against llama.cpp where possible).

### q4_matvec buckets

| bucket | baseline us | selected (R,U,NW) | selected us | gain | gate |
| :-- | :-- | :-- | :-- | :-- | :-- |
| attn_output 1536x1536 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |
| ffn_down 1536x8960 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

### q4_gate_up_swiglu bucket

| bucket | baseline us | selected (R,U,NW) | selected us | gain | gate |
| :-- | :-- | :-- | :-- | :-- | :-- |
| ffn_gate_up 8960x1536 | `<...>` | `<...>` | `<...>` | `<...>` | `<...>` |

### End-to-end

| schedule | K | median s | tok/s | token match | logits max abs |
| :-- | :-- | :-- | :-- | :-- | :-- |
| current kernels | `<K>` | `<...>` | `<...>` | yes | 0.0 |
| selected kernels | `<K>` | `<...>` | `<...>` | `<...>` | `<...>` |

Selected: `<SELECTED_TOKS>` tok/s at K=`<SELECTED_K>` with the kernel schedule
above.

## Correctness

- Per-bucket oracle result: `<PASS/FAIL>` per candidate; all timed candidates
  bitwise-identical or within the stated recorded tolerance.
- End-to-end oracle result: token stream `<MATCH/DIVERGED at token N>`; final
  logits max abs `<...>` (bound 1e-5).
- Output text: `<OUTPUT_HEAD>`.
- Caveats: single prompt, single 64-token bucket; layer-0 weights stand in for
  all layers (performance is shape-dependent, not value-dependent); the qkv,
  lm_head and attention kernels are not part of this cycle.

## Reproduction

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
```

## Evidence

- Manifest: `docs/evidence/cycle2-kernel-candidates/qualification.json`
- Log: `docs/evidence/cycle2-kernel-candidates/colab-run.log`
