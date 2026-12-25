# [experiment] Whole-model Q4_K_M decode: native `q4k_matvec` binding, sealed R=4 — T4 68.4 tok/s (correct, slow)

> Prepared report. **T4 run 4 (2026-12-16): 68.4 tok/s, token gate pass.**
> This is a **whole-model Q4_K_M decode** result, not a llama.cpp win claim.
> The Q4_K_M decode throughput is measured; the llama.cpp Q4_K_M comparison is
> **not** claimed because no valid same-T4 llama.cpp Q4_K_M number exists
> (the 6.6 tok/s reading was a CPU run with no GPU offload and is invalid).
> The cycle-5 facts (sealed `q4k_matvec` R=4; Q4_0 decode 176.7 tok/s vs
> llama.cpp Q4_0 137.7, 1.28x) are context only; 176.7/137.7 is a Q4_0
> result, not Q4_K_M.
>
> **Run 3 (2026-12-16): invalid.** The decode ran to completion but emitted
> garbage (`çĲ¦ ...`); the 67.3 tok/s reading is not a result. Root cause:
> `attn_decode_gqa_quant` writes only the int8 quantized activation when
> `head_dim % 32 == 0` (Qwen), so the fp32 `attn_out` consumed by the native
> Q4_K `attn_output` matvec was never written. The op-level gate fed the
> kernel an fp32 `x` from the host with `bias=null`/`add_to_y=0` and could
> not see the wiring gap. Fixed with `attn_decode_gqa_quant_f32` (always
> materializes the fp32 attention output, still quantizes when fused),
> dispatched when `lw.wo_q4k != nullptr`; new offline checks compare the
> native-path math to the dequant oracle for the fused epilogue variants and
> validate the fp32 activation flow. **Run 4 fixed it: 68.4 tok/s, token gate
> pass, coherent output.** The fp32 kernel is instruction-bound; the cycle-7
> int8 dp4a candidate is the speed fix (`docs/evidence/cycle7-q4k-dp4a/`).

## Claim

A Qwen2.5-1.5B-Instruct Q4_K_M GGUF can be decoded by Leviathan with its Q4_K
tensors (ggml type 12) bound natively to the cycle-5 `q4k_matvec` kernel at the
sealed R=4, while Q6_K/F16/F32 tensors keep the existing dequant->requant /
lev-Q4_0 path. The native binding passes a real-weight `q4k_matvec` gate, a
greedy token-stream sanity gate, and (if a llama.cpp Q4_K_M reference is
supplied) a stated-tolerance prompt-end logits gate. Decode throughput is
measured at **68.4 tok/s** (T4 run 4); the llama.cpp Q4_K_M comparison is
**not** claimed because the only circulated llama.cpp Q4_K_M number was a CPU
run.

## Environment

- GPU: `<GPU_NAME>` (sm_75), driver `<DRIVER>`, CUDA `<CUDA>`, nvcc `<NVCC>`
- Leviathan: commit `<COMMIT>`, CUDA source SHA-256 `<CUDA_SHA>`, Python
  SHA-256 `<PY_SHA>`
- Model: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` /
  `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `<GGUF_SHA>`
- Manifest: `docs/evidence/cycle6-q4k-whole-model/qualification.json`

## Change (Forge)

- Catalog op: `q4k_matvec` (cycle 5), bound into the decode graph as
  `lev_launch_q4k_matvec` with the sealed **R=4**.
- Native Q4_K: `GGUFReader.read_q4k_blocks` returns the raw 144-byte
  `block_q4_K` stream; `LevLayerWeights` carries `wq_q4k`..`wdown_q4k`;
  `read_q4_packed` still refuses Q4_K (never requantized). Unsupported types
  fail loudly. A Q4_K embedding/lm_head is not native: its kernels are
  lev-Q4_0-only, so it takes the labeled `q4k_dequant_requant` fallback
  (GGML Q4_K dequant -> lev-Q4_0), recorded in `fallback_bindings`,
  `q4k_requant_bindings` and the manifest. The first T4 run failed here with
  `NotImplementedError: token_embd.weight is Q4_K` because the Q4_K_M GGUF
  stores token_embd as Q4_K; the fallback is the fix.
- T4 follow-up: the second attempt reached per-shape kernel qualification and
  crashed with `TypeError` on `int(wo_pw)` because native Q4_K weights have
  no lev-Q4_0 packed pointers (ctypes reads the null `c_void_p` as `None`).
  `qualify_kernels` now skips native Q4_K sites and records them under
  `kernels.skipped`; Q6_K/F16/F32 fallback sites still qualify. The Q4_K
  path itself is gated by the separate `q4k_matvec` qualification.
- Mixed Q4_K_M: Q6_K (attn_v, ffn_down, and output/token_embd when stored as
  Q6_K) and F16/F32 keep the dequant->requant Q4_0 path. Explicitly **not
  native Q6_K**; native Q6_K is backlog #7. A Q4_K token_embd/output uses the
  labeled requant fallback (also an approximation, labeled as such).
- Decode path: `rmsnorm_quant_f32_xn` supplies fp32 activations; `swiglu_f32`
  supplies a native Q4_K down projection; per-projection dispatch chooses the
  q4k or existing dp4a/ru launcher.
- Run-3 fix: `attn_decode_gqa_quant_f32` materializes the fp32 attention
  output for a native Q4_K `attn_output` (the plain fused kernel writes only
  the int8 copy when `head_dim % 32 == 0`); both single-stream dispatch sites
  select it when `lw.wo_q4k != nullptr`. Offline checks compare the
  transcribed kernel math (bias/add_to_y epilogue) and the per-layer fp32
  activation flow against the dequant oracle; negative controls replay the
  pre-fix write set and attention launch to prove the checks reject them.
- Prefill/batch honesty: Q4_K_M chunked prefill and batched decode are
  Q4_0-only and are skipped/fail loudly; Q4_K_M uses token-by-token prefill.
- Manifest schema `lev-qualification-6` (cycle 7 bumps it to
  `lev-qualification-7` and adds `sealed_variant`): `q4k_whole_model`
  section (op,
  slice 2, quant `Q4_K_M`, ggml type 12, sealed R, native/fallback counts,
  gates, status).

## Correctness gates

- Offline: synthetic mixed-quant GGUF fixture through the loader binding
  logic; Q4_K raw bytes exact; Q4_0/Q6_K fallback; unsupported fails; cycle-5
  dequant oracle bitwise vs literal reference loop. This proves the binding
  logic and host oracle, not device execution or model quality.
- On GPU, before timing: real model Q4_K tensors (one per `(m,k)` shape) run
  through the sealed kernel and are gated against GGML Q4_K dequant + float64
  matvec with `max|y-ref| <= 1e-4 + 1e-4*max|ref|`.
- On GPU, after decode: greedy token stream must be in-vocab, non-empty,
  non-degenerate (at least 4 distinct ids unless shorter) and decodable.
- On GPU, optional: `--ref-logits` prompt-end logits gate with top-1 match,
  cosine >= 0.999 and `max_abs <= 5e-3 + 5e-3*max|ref|`. Gate parameters, not
  measured results.

## Measurement

| item | value |
| :-- | :-- |
| Q4_K_M decode tok/s | **68.4** (64 tokens in 0.936 s, Colab T4, run 4) |
| llama.cpp Q4_K_M decode tok/s (same machine/GGUF) | **not measured** (the 6.6 tok/s reading was CPU-only; invalid) |
| ratio | **no claim** until a valid same-T4 llama.cpp Q4_K_M run exists |
| real-weight q4k_matvec gate | **PASS** (4 shapes; max_abs 5.81e-7, 1.38e-6, 9.54e-7, 5.96e-7) |
| token-stream sanity | **PASS** (65 tokens, 23 distinct, 252 printable, all in vocab) |
| logits gate vs llama.cpp Q4_K_M | skipped (no reference supplied) |

No multiplier is claimed. A single lucky run is not a win: the T4 protocol is
median of at least 3 timed runs, with llama.cpp Q4_K_M measured on the same
machine and GGUF SHA-256, ideally interleaved. Run 4 is a single valid run;
the llama.cpp side is missing, so the comparison is open.

## Reproduction

```bash
python3 tools/cuda-prototype/whole_model.py --selftest
python3 tools/cuda-prototype/host_syntax_check.py

LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_qualification.json
# optional:
LEV_QUANT=q4_k_m python3 tools/cuda-prototype/whole_model.py \
  --decode-tokens 64 --manifest /tmp/lev_q4km_qualification.json \
  --ref-logits /tmp/llama_q4km_prompt_logits.npy
```

Colab:

```bash
colab run --gpu T4 --timeout 0 \
  --env LEV_QUANT=q4_k_m --env LEV_DECODE_TOKENS=64 \
  --env LEV_MANIFEST=/tmp/lev_q4km_qualification.json \
  tools/cuda-prototype/whole_model.py
```

## Evidence

- Manifest JSON: `docs/evidence/cycle6-q4k-whole-model/qualification.json`
- Colab log: `docs/evidence/cycle6-q4k-whole-model/colab.log`
- CUDA source SHA-256 `<CUDA_SHA>`, Python SHA-256 `<PY_SHA>`
- Cycle-5 context: `docs/evidence/cycle5-q4k-weights/` (sealed `q4k_matvec`
  R=4, op-level only; Q4_0 decode 176.7 tok/s vs llama.cpp Q4_0 137.7, 1.28x)

## Out of scope

- Native Q6_K (backlog #7): Q6_K keeps the dequant->requant fallback.
- Q4_K_M chunked prefill and batched decode (Q4_0-only paths).
- Any model other than Qwen2.5-1.5B-Instruct.
- A Q4_K_M vs llama.cpp Q4_K_M win claim before both sides are measured.
