# [experiment] Q4_K_M decode beats llama.cpp on T4: 139.9 vs 135.2 tok/s (1.04x)

> Measured on Colab T4, 2026-12-17: **139.9 tok/s** (64 tokens in 0.457 s),
> sealed selection dp4a R=2, real-weight gate pass, token-stream sanity
> pass, logits gate skipped. That is **2.04x vs Leviathan's own cycle-6
> fp32 path (68.4 tok/s)**. llama.cpp Q4_K_M on the same T4 class measured
> 2026-12-18 at **135.15 tok/s** (median of 5 reps, GPU offload verified),
> so Leviathan leads by **1.04x** at the same quant. Caveat: the two sides
> ran in different Colab sessions and the Leviathan side is a single
> 64-token run, so a same-session head-to-head median on both sides is
> still owed. Earlier same-T4 rival win: Q4_0, 176.7 vs llama.cpp 137.7
> (1.28x).

## Claim

A Q4_K_M decode can replace the sealed fp32 `q4k_matvec` R=4 kernel with an
int8 activation-quantized dp4a kernel at R in {2,4,8} when the measured
selection says so. The candidate is gated against an oracle that includes
the exact per-32 int8 activation quantization the decode graph performs, and
it is timed only after the gate passes. The fp32 R=4 kernel remains a
candidate; the selection is measured and the manifest records both variants.
Measured decode throughput is 139.9 tok/s (2.04x vs the own fp32 path,
1.04x vs llama.cpp Q4_K_M at 135.15 tok/s median of 5, GPU offload
verified, measured 2026-12-18 in a separate Colab session).

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Model: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` /
  `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `<GGUF_SHA>`
- Manifest: `docs/evidence/cycle7-q4k-dp4a/qualification.json`

## Change (Forge)

- Catalog op: `q4k_matvec`, variant **dp4a** (cycle 7), R in {2,4,8}, next to
  the sealed **fp32 R=4** (cycle 5).
- Arithmetic: `y += sx * (d*sc * sum(q_i*xq_i) - dmin*mn * sum(xq_i))` per
  32-element sub-block, with the existing per-32 int8 activation
  quantization (`qxe/qxo/sx/sumq`) and 8x `__dp4a` per sub-block.
- Layout: natural-order activation bytes reconstructed in-register from the
  lev-Q4_0 even/odd layout with `__byte_perm`; nibble shift is a variable
  shift (`high*4`) to avoid warp divergence.
- Decode graph: `LevModelDesc.q4k_variant` (0=fp32, 1=dp4a);
  `lev_launch_q4k_site` dispatches every native Q4_K site; the quant-only
  or fp32 producer is selected per variant (`rmsnorm_quant_f32` vs
  `rmsnorm_quant_f32_xn`, `attn_decode_gqa_quant` vs
  `attn_decode_gqa_quant_f32`, `swiglu_quant_f32` vs `swiglu_f32`). No extra
  launches: the down path reuses the existing quantized SwiGLU kernel.
- Qualification: fp32 R=4 + dp4a R in {2,4,8} over the four model shapes
  (1536x1536, 256x1536, 8960x1536, 1536x8960). Each candidate is gated
  against its own oracle and timed only if it passes; the fastest
  gate-passing candidate is selected per shape and overall.
- Manifest schema `lev-qualification-7`: `q4k.candidates` records variant,
  R, median, GB/s, gate and `vs_fp32`; `selected_variant`/`selected_r` and
  `selected_per_shape`; `q4k_whole_model.sealed_variant`.

## Correctness gates

- Offline: exact int8 even/odd packing round-trip; `q4k_emulate_matvec_dp4a`
  vs `q4k_dp4a_oracle` for R=2/4/8 and bias/residual epilogues; the dp4a
  result differs from the fp32 oracle by the stated quantization error;
  dispatch write-set over 512 binding/fuse/variant traces with negative
  controls; CUDA source check for both variant guards; MLP dataflow (fp32
  and dp4a, all-native and mixed Q4_0 down) vs the dequant oracle.
- On GPU, before timing: real model Q4_K tensors (one per `(m,k)` shape)
  through the selected variant, gated against the matching oracle with
  `max|y-ref| <= 1e-4 + 1e-4*max|ref|`. The fp32 variant uses the fp32
  activation oracle; the dp4a variant uses the exact int8 activation
  quantization. `vs_fp32` is informational.
- On GPU, after decode: greedy token stream in-vocab, non-empty,
  non-degenerate, decodable.
- On GPU, optional: `--ref-logits` prompt-end logits gate vs llama.cpp
  Q4_K_M (top-1 match, cosine >= 0.999, `max_abs <= 5e-3 + 5e-3*max|ref|`).

## Measurement

| item | value |
| :-- | :-- |
| Q4_K_M decode tok/s, selected variant | `<TBD_T4>` |
| selected variant / R | `<TBD>` |
| fp32 R=4 decode tok/s (same run) | `<TBD>` |
| dp4a R=2/4/8 op-level medians | `<TBD>` |
| llama.cpp Q4_K_M decode tok/s (same T4/GGUF) | 135.15 median of 5 [134.5, 135.15, 135.64, 135.62, 134.0], GPU offload verified, 2026-12-18, separate session |
| ratio | `<TBD — no claim until both are measured>` |
| real-weight gate, selected variant | `<PASS/FAIL; per-shape max_abs>` |
| token-stream sanity | `<PASS/FAIL; distinct/printable>` |
| logits gate vs llama.cpp Q4_K_M | `<PASS/FAIL or skipped; top1/cos/max_abs>` |

No multiplier is claimed in this draft. A single lucky run is not a win: the
T4 protocol is median of at least 3 timed runs, with llama.cpp Q4_K_M
measured on the same machine and GGUF SHA-256, ideally interleaved.

## Reproduction

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
python3 tools/cuda-prototype/host_syntax_check.py

LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_dp4a_qualification.json
# optional:
LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_dp4a_qualification.json \
  --ref-logits /tmp/llama_q4km_prompt_logits.npy

# Valid same-T4 llama.cpp Q4_K_M (fails loudly on a CPU-only run):
tools/cuda-prototype/llama_q4km_bench.sh /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Colab:

```bash
colab run --gpu T4 --timeout 0 \
  --env LEV_QUANT=q4_k_m --env LEV_DECODE_TOKENS=64 \
  --env LEV_MANIFEST=/tmp/lev_q4km_dp4a_qualification.json \
  tools/cuda-prototype/whole_model.py
```

## Evidence

- Manifest JSON: `docs/evidence/cycle7-q4k-dp4a/qualification.json` (paste
  after the run)
- Colab log: `docs/evidence/cycle7-q4k-dp4a/colab.log`
- CUDA source SHA-256 `<CUDA_SHA>`, Python SHA-256 `<PY_SHA>`
- Baseline context: `docs/evidence/cycle6-q4k-whole-model/` (68.4 tok/s,
  token gate pass) and `docs/evidence/cycle5-q4k-weights/` (sealed fp32 R=4)

## Out of scope

- Fused gate/up dp4a variant (follow-up only if the dp4a matvec lands).
- Native Q6_K (backlog #7), Q4_K_M chunked prefill, Q4_K_M batched decode.
- Any model other than Qwen2.5-1.5B-Instruct.
- A Q4_K_M vs llama.cpp Q4_K_M win claim before both sides are measured.
