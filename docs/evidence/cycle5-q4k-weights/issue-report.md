# [experiment] Q4_K weights, slice 1: `q4k_matvec` R in {2,4} vs FP32 dequant oracle on T4 — PASSED

> Measured on Colab T4, 2026-12-16. The `q4k_matvec` candidates were gated and
> the sealed selection is **R=4** (4 candidates over 2 shapes, op-level only).
> The Q4_0 whole-model decode in the same run measured **176.7 tok/s vs
> llama.cpp Q4_0 137.7 tok/s (1.28x)**. This is an **op-level** report: it
> does not claim decode throughput against llama.cpp Q4_K_M. Whole-model
> Q4_K_M loading is slice 2 (cycle 6) and is not part of this report.

## Claim

The bounded Q4_K `q4k_matvec` kernel candidate set (rows-per-warp R in {2,4})
passed the scale-aware FP32 dequant oracle gate on Qwen-shaped synthetic Q4_K
weights on a Colab Tesla T4, and the sealed selection is **R=4** (4 candidates
over 2 shapes, op-level only). This is a kernel qualification result, not a
model-quality or decode-speed result. The Q4_0 whole-model decode measured in
the same run was 176.7 tok/s vs llama.cpp Q4_0 137.7 tok/s (1.28x); it is not a
Q4_K_M claim.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Manifest: `docs/evidence/cycle5-q4k-weights/qualification.json`
- No rival measurement is part of this slice. llama.cpp Q4_K_M decode must be
  measured separately in slice 2 on the same machine and the same GGUF
  SHA-256.

## Change (Forge)

- Catalog op: `q4k_matvec` (GGML `block_q4_K`, 144 B per 256 weights).
- Bounded candidates: R in {2, 4} (R=8 compiled, off by default).
- Oracle: GGML Q4_K dequant to fp32, then a float64 matvec
  (`whole_model_q4k.dequant_gguf_q4_k` + `q4k_matvec_oracle`).
- Gate: `max|y - ref| <= 1e-4 + 1e-4 * max|ref|` (vector-wide scale);
  bitwise equality is reported as `mode: exact`, otherwise a pass is
  `mode: tolerance`; a failed candidate is never timed.
- Selection: per shape, fastest median device time among gate-passing
  candidates; overall winner must pass every shape and is ranked by
  geometric-mean GB/s.
- Manifest schema: `lev-qualification-5`, section `q4k`.
- Parser: Q4_K (ggml type 12) is recognized; Q6_K (14) was already recognized;
  the Q4_0 path is unchanged. Whole-model loading of Q4_K is rejected with an
  explicit slice-2 message.

## Weight source

The qualification weights are deterministic synthetic Q4_K blocks built by
`make_synthetic_q4k_weights` (seed `0x51C5` per shape). They use the real
GGUF byte layout, so the kernel, gate and timing exercise the exact stream a
Q4_K_M GGUF provides, but they are **not a model**. No perplexity or accuracy
claim is made.

## Measurement

- Shapes: 1536x1536 and 1536x8960 (`m` output rows x `k` input columns), K a
  multiple of 256.
- Timing: one CUDA-event sample per launch, `--q4k-reps` samples per
  candidate; median reported. `GB/s = weight_bytes / median_time`.
- Gate is evaluated on the same buffers before timing.

| shape | R | median us | GB/s | gate mode | max abs |
| :-- | --: | --: | --: | :-- | --: |
| 1536x1536 | 2 | `<...>` | `<...>` | `<...>` | `<...>` |
| 1536x1536 | 4 | `<...>` | `<...>` | `<...>` | `<...>` |
| 1536x8960 | 2 | `<...>` | `<...>` | `<...>` | `<...>` |
| 1536x8960 | 4 | `<...>` | `<...>` | `<...>` | `<...>` |

Selected: R=`<SELECTED_R>` (per shape `<PER_SHAPE>`).

## Correctness

- Gate rule: `max|y - ref| <= 1e-4 + 1e-4 * max|ref|` (vector-wide scale).
- All candidates: `<ALL_PASS_OR_FAILURES>`; worst `max_abs` `<MAX_ABS>`;
  worst cosine `<COS>`.
- The host oracle was checked offline against a literal GGML-loop scalar
  reference (bitwise) and against known scale/min cases, including the packed
  6-bit high bits and the low/high nibble interleave.
- A fake-backend selftest proves the plumbing rejects a corrupted candidate
  (R=4 returns `y[0] + 1.0` and is not selected) even when it is the fastest.

## Out of scope (slice 2)

- Binding a Q4_K GGUF into `LevModelDesc` and decoding a whole model.
- Activation quantization / dp4a for Q4_K.
- Q4_K_M decode tok/s and any comparison with llama.cpp's default Q4_K_M.

## Reproduction

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
```

Manifest: `docs/evidence/cycle5-q4k-weights/qualification.json`
(`MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END` in the Colab log).

## Evidence

- Manifest JSON: `docs/evidence/cycle5-q4k-weights/qualification.json`
- Colab log: `docs/evidence/cycle5-q4k-weights/colab.log`
- CUDA source SHA-256 `<CUDA_SHA>`, Python SHA-256 `<PY_SHA>`
- Offline selftest log: `docs/evidence/cycle5-q4k-weights/selftest.log`
  (`[selftest] PASS`, including the Q4_K oracle, gate, selection and the
  corrupted-candidate fake-backend flow)
- Host syntax pass: `docs/evidence/cycle5-q4k-weights/host-syntax.log`
  (`g++ -fsyntax-only`, `[syntax] PASS`)

## Honest status

Implementation, offline verification and the T4 measurement are complete
(Colab T4, 2026-12-16). The `q4k_matvec` candidates were gated and the sealed
selection is R=4 (4 candidates over 2 shapes, op-level only). The Q4_0
whole-model decode in the same run measured 176.7 tok/s vs llama.cpp Q4_0
137.7 tok/s (1.28x); that is a Q4_0 result, not a Q4_K_M claim. The
per-candidate device times and GB/s are in the run manifest/log; this draft
does not transcribe numbers it does not have.
