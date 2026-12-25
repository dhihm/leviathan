# Cycle 5 evidence: Q4_K weights, slice 1

Status: implementation and offline verification complete; **T4 measurement
PASSED** (Colab T4, 2026-12-16). This is slice 1 of backlog #5 in
`docs/AUTONOMOUS_LOOP.md`: the Q4_K **weight-side** `q4k_matvec` op. The
`q4k_matvec` candidates were gated and the sealed selection is **R=4** (4
candidates over 2 shapes, op-level only). In the same run, the Q4_0
whole-model decode measured **176.7 tok/s vs llama.cpp Q4_0 137.7 tok/s
(1.28x)**. Whole-model Q4_K_M loading is slice 2 (cycle 6) and is not part of
this result.

## Scope

In scope (slice 1):

- A host oracle for GGML `block_q4_K` dequantization, exact against the GGML
  reference algorithm, with selftest vectors built and checked by known
  scale/min cases and round-trip properties.
- A bounded CUDA `q4k_matvec` kernel candidate set (rows-per-warp R in {2,4};
  R=8 is compiled and may be enabled with `LEV_Q4K_R_CANDIDATES`).
- Qualification harness entries: catalog op `q4k_matvec`, scale-aware gate
  against the FP32 dequant oracle with a stated tolerance, measured selection,
  manifest section, and a fake-backend selftest flow where a corrupted
  candidate is rejected.
- GGUF tensor type recognition for Q4_K (ggml type 12); Q6_K (type 14) was
  already recognized. The Q4_0 path is unchanged.

Out of scope for slice 1 (implemented in cycle 6):

- Whole-model Q4_K_M loading and decode. `read_q4_packed` still refuses a
  Q4_K tensor instead of silently requantizing it to Q4_0; the cycle-6 path
  binds the raw blocks through `read_q4k_blocks()` and `q4k_matvec`.
- Activation quantization / dp4a for Q4_K (the candidate kernels take fp32
  activations and accumulate in fp32). Cycle 6 keeps this fp32-activation
  binding; an int8-activation variant is a follow-up.
- Any decode tok/s comparison against llama.cpp Q4_K_M. Slice 1 is an
  op-level kernel measurement only; the whole-model comparison is cycle 6.

## GGML Q4_K layout and oracle

`block_q4_K` is 144 bytes per 256 weights:

| bytes | field |
| :-- | :-- |
| 0:2 | `d` fp16 super-block scale |
| 2:4 | `dmin` fp16 super-block min scale |
| 4:16 | 12 packed bytes: 8 x 6-bit scales + 8 x 6-bit mins |
| 16:144 | 128 nibble bytes |

Scale/min unpack (`get_scale_min_k4`): for `j < 4`,
`scale[j] = q[j] & 63`, `min[j] = q[j+4] & 63`; otherwise
`scale[j] = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)` and
`min[j] = (q[j+4] >> 4) | ((q[j] >> 6) << 4)`.

Nibble order (GGML reference): for each pair of 32-weight sub-blocks
(`j..j+31` and `j+32..j+63`, `j` in {0,64,128,192}), byte `l` of `qs` holds
element `j+l` in its low nibble and element `j+32+l` in its high nibble.

Dequant value: `w = d * scale[j] * q - dmin * min[j]`.

The oracle in `tools/cuda-prototype/whole_model_q4k.py` has two independent
implementations:

1. `dequant_gguf_q4_k` — vectorized numpy, the oracle used for gates.
2. `dequant_gguf_q4_k_scalar` — the literal GGML loop (64-element pair, low
   and high nibble, `q += 32`).

The selftest asserts bitwise equality between the two, plus:

- a known scale/min case with distinct scales/mins per sub-block (including
  values >= 16 to exercise the packed high 2 bits);
- a full 6-bit scale/min pack -> unpack round-trip over 0..63;
- a quants round-trip through the nibble interleave (`d=1, dmin=0,
  scales=1, mins=0` gives back the quants exactly).

Independent cross-check (recorded during this cycle, not part of
`--selftest` because it needs cargo): the Python oracle was compared bitwise
against the repository's separate Rust implementation
`lev-cpu::dequant_block_f32` on 32 synthetic blocks (8x1024 weights):
bitwise equal, `max_abs = 0.0`. The Rust crate's own Q4_K tests
(`hand_computed_block`, `scale_min_pack_unpack_roundtrip`,
`matvec_f32_matches_f64_oracle`) also pass offline.

## Kernel candidate set

Catalog op: `q4k_matvec`. Bounded candidates: R in {2, 4} by default
(`LEV_Q4K_R_CANDIDATES`, validated to the {2,4,8} set).

`whole_model4.cu` implements `q4k_matvec_rows<R>`: one warp owns R rows; the
32 lanes split the 8 sub-blocks of a 256-weight super-block (`sub = lane & 7`)
and stride the super-blocks (`sb = lane >> 3`, `+= 4`). Each lane loads its 32
nibbles and the 32 activation values once, reuses them for all R rows, and
accumulates in fp32; a 32-lane butterfly produces the row dot. The
accumulation order is deliberately **not** the host oracle's order, so the
gate is a stated tolerance, never bitwise.

Performance caveat (stated before measurement): the two lanes of a
64-element pair both read the same 32 quant bytes (one takes low nibbles, the
other high nibbles), so the effective weight traffic is ~2x the 144 B/block
stream. A shuffle-shared or dp4a variant is a follow-up; slice 1 is a correct,
measurable baseline, not a claim that this is the fastest Q4_K kernel.

Entry points: `lev_q4k_matvec_create`, `lev_q4k_matvec_run`,
`lev_q4k_matvec_bench` (per-launch CUDA-event samples), and
`lev_q4k_matvec_destroy`.

## Gate

- Oracle: GGML Q4_K dequant to fp32, then a float64 matvec.
- Pass rule: `max|y - ref| <= atol + rtol * max|ref|` (vector-wide scale)
  with `rtol = atol = 1e-4`; the relative term is vector-wide so a legitimate
  near-zero output from cancellation is not failed by an absolute-only bound.
- `mode: exact` on bitwise equality, `mode: tolerance` on a pass without
  bitwise equality, `mode: failed` otherwise. A failed candidate is never
  timed.
- The rule and the tolerance are stated in the manifest (`q4k.gate`).

## Measurement and selection

- One CUDA-event sample per launch, `--q4k-reps` samples per candidate;
  median device time and achieved GB/s (`weight_bytes / median`) are recorded.
- Shapes default to `1536x1536` and `1536x8960` (Qwen2.5-1.5B Wo/down-like
  buckets; `LEV_Q4K_SHAPES`), with K a multiple of 256.
- Weights are deterministic synthetic Q4_K blocks: the byte stream is the
  real GGUF block layout, so kernel, gate and timing run on the exact format a
  Q4_K_M GGUF provides. They are **not a model** and no accuracy claim is made.
- Selection: fastest gate-passing R per shape; the overall winner must pass
  every shape and is ranked by geometric-mean GB/s.
- Manifest schema is bumped to `lev-qualification-5` for cycle 5; the `q4k`
  section is written next to the kernel, K, batch and prefill sections.
  (Cycle 6 bumps the schema to `lev-qualification-6` and adds
  `q4k_whole_model`.)

## Offline verification (this repository, no GPU)

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] whole_model_cuda.py + whole_model_cuda2.py + whole_model_cuda3.py + whole_model_cuda4.py match whole_model.cu + whole_model2.cu + whole_model3.cu + whole_model4.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] Q4_K (type 12) parser recognized; dequant exact vs GGML reference; native binding returns raw blocks; no silent requant
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest
  [ok] Cycle 3 batched-decode symbols and dispatch coverage
  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest
  [ok] Cycle 4 chunked prefill: bounded M set, logits gate, selection, manifest
  [ok] Cycle 4 chunked prefill qualification flow on a fake backend (gate + selection)
  [ok] Cycle 5 Q4_K dequant oracle: exact vs GGML reference loop, known scales, round-trips
  [ok] Cycle 5 q4k_matvec: bounded R set, tolerance gate, selection, manifest
  [ok] Cycle 5 q4k_matvec qualification flow on a fake backend (corrupted candidate rejected)
  [ok] Cycle 6 Q4_K_M binding: classify, raw blocks, token/logits gates, manifest section
[selftest] PASS

$ python3 tools/cuda-prototype/host_syntax_check.py
[syntax] 202303 bytes of CUDA source, 70 launches rewritten
[syntax] PASS
```

The single-file (Colab) bootstrap path was also exercised offline with a fake
`urllib` serving the split modules; it runs `whole_model.py` alone and passes
the same selftest. The g++ pass is a host syntax pass only: it rewrites the
`<<<...>>>` launch syntax and cannot validate device semantics.

## T4 status and what remains

**PASSED** (Colab T4, 2026-12-16). The `q4k_matvec` candidates were gated
and the sealed selection is **R=4** (4 candidates over 2 shapes, op-level
only). The per-candidate device times and GB/s are recorded in the run
manifest/log; they are not transcribed here because this document only
records the measured facts that are already known.

The Q4_0 whole-model decode in the same run measured **176.7 tok/s vs
llama.cpp Q4_0 137.7 tok/s (1.28x)**. That is a Q4_0 result, not a Q4_K_M
result, and must not be used as a Q4_K_M multiplier.

What remains for slice 2 (cycle 6):

- Whole-model Q4_K_M loading and decode (implemented in cycle 6; T4 pending).
- A Q4_K_M vs Q4_K_M decode comparison against llama.cpp on the same machine
  and the same GGUF SHA-256.

## Reproduce

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
python3 tools/cuda-prototype/host_syntax_check.py

# Fresh Colab T4 (qualifies kernels, K, B, M and the q4k_matvec R set;
# writes the manifest):
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py

# Or on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Q4_K op qualification only:
colab run --gpu T4 --timeout 0 \
  --env LEV_NO_KERNEL_QUALIFY=1 --env LEV_NO_BATCH_QUALIFY=1 \
  --env LEV_NO_PREFILL_QUALIFY=1 \
  tools/cuda-prototype/whole_model.py
```

The manifest is written to `/tmp/lev_whole_model_qualification.json` and
printed between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`. The `q4k` section
(abbreviated):

```json
{
  "op": "q4k_matvec",
  "slice": 1,
  "shapes": [{"m": 1536, "k": 1536}, {"m": 1536, "k": 8960}],
  "selected_r": 4,
  "gate": {
    "oracle": "GGML Q4_K dequant to fp32, then float64 matvec",
    "mode": "exact bitwise, else stated scale-aware tolerance",
    "rtol": 1e-4, "atol": 1e-4
  },
  "status": "T4 measurement recorded (cycle 5)",
  "scope": "op-level kernel qualification only; the cycle-6 whole-model Q4_K_M binding is recorded separately in q4k_whole_model"
}
```

> **Bootstrap note:** `colab run` pushes only `whole_model.py`. In single-file
> mode it fetches the split modules (`whole_model_cuda*.py`,
> `whole_model_common.py`, `whole_model_prefill.py`, `whole_model_batch.py`,
> `whole_model_q4k.py`) from `main`, so the new files must be committed and
> pushed before the bootstrap run.
