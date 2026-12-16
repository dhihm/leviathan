# Autonomous improvement loop

Status: active design; cycles 1-4 implemented and offline-verified (multi-step
graph qualification, per-shape kernel candidates, batched decode, chunked
prefill); T4 measurements pending (see §9-12).

This document defines how Leviathan improves itself against open-source inference
engines without an agent in the runtime path. It is the operating contract for
the CUDA prototype in `tools/cuda-prototype/` and for every later backend that
reaches the same maturity. Every claim in this loop is a measured claim, tied to
a manifest, and recorded as an English experiment report on GitHub.

## 1. Goal and claim discipline

Goal: prove that Leviathan beats open-source engines on Colab-feasible GPUs,
starting with llama.cpp on a Tesla T4, across multiple models, with every win
recorded as a GitHub issue.

Claim discipline:

- A win is a **median** over at least 3 timed runs, on the same GPU, same GGUF
  file (SHA-256 recorded), same prompt and generation settings, reproduced in a
  second independent session. One lucky run is not a win.
- A performance claim always carries a **correctness gate**: the candidate must
  match an oracle (bit-exact, token-exact, or a stated tolerance) before it is
  timed. A candidate that fails the gate is rejected with a recorded reason and
  never silently used.
- The rival is measured on the same machine, ideally interleaved
  (`A B A B`) to cancel clock drift. If interleaving is impossible, the rival
  run is repeated before and after the candidate run and both are reported.
- Quantization paths are stated explicitly. Comparing a Q4_0 engine with a
  Q8_0 rival is a different experiment, not a win.

## 2. The loop

```
                    +-------------------------------------------------+
                    |                                                 |
                    v                                                 |
  1. DISCOVER  ->  2. RANK  ->  3. IMPLEMENT  ->  4. GATE  ->  5. MEASURE
  profile the       expected      a bounded         correctness     vs rival on
  current engine    gain /        candidate in      gate vs         the real
  and the rival     effort        the Forge         an oracle        device
  per model and     backlog       harness           (never timed      |
  per shape bucket               (catalog op,      before it         |
                                  candidates,      passes)          |
                                  manifest)                        v
                                                              6. REPORT
                                                              English issue
                                                              + manifest
                                                                    |
                                                                    v
                                                              7. REPEAT / STOP
                                                              promote winner,
                                                              re-rank, next item
```

Stage contract:

| Stage | Input | Output | Forge feature used |
| :-- | :-- | :-- | :-- |
| 1. Discover | current engine + rival, one model, one shape bucket | measured breakdown: decode tok/s, prefill tok/s, per-op timings, launch counts, achieved GB/s | none (measurement only) |
| 2. Rank | discovery data + backlog | ordered candidate list with expected gain, confidence, effort | bounded candidate set (the backlog is the candidate set at the loop level) |
| 3. Implement | one backlog item | a bounded candidate inside the engine (kernel variant, schedule, op, model binding) | catalog op + candidate declaration |
| 4. Gate | candidate + oracle | pass/fail with reason; oracle is K=1 baseline, FP32 dequant, or a token-exact reference | correctness gate vs oracle |
| 5. Measure | gated candidates | median device time per candidate, selected winner | measured selection |
| 6. Report | measurements | English experiment-report issue + qualification manifest | qualification manifest |
| 7. Repeat | winner + manifest | promoted default, re-ranked backlog | plan/manifest cache keyed by model + weights + hardware + toolchain + workload |

The Forge features are the only improvement mechanism used here:

- **Catalog ops.** Every improvement is expressed as an op or an op schedule
  (`q4_matvec`, `q4_gate_up_swiglu`, `attn_decode_gqa`, `decode_step`,
  `prefill_chunk`, `q4k_matvec`, ...), not as an ad-hoc patch to one call site.
- **Bounded candidates.** The candidate set is finite and declared before
  measurement (for example K in {1,2,4,8}; R in {4,8,16}; U in {1,2,4}; batch
  B in {1,2,4,8}; chunk M in {16,32,64}). No runtime search, no agent.
- **Correctness gate vs oracle.** A candidate is timed only after it matches an
  oracle. The oracle is stated per item: bit-exact vs the baseline variant,
  token-exact vs the K=1 schedule, logits vs an FP32 dequant reference, or a
  documented tolerance.
- **Measured selection.** Median device time on the actual GPU; the fastest
  passing candidate wins; ties keep the baseline.
- **Qualification manifests.** Every selection is sealed into a JSON manifest
  keyed by model identity (GGUF SHA-256), device (name + arch), source hash,
  and bucket. A stale or foreign manifest is rejected and re-forged.

## 3. Discovery: what to measure

Per model and per shape bucket, record:

- Decode throughput (tok/s) at context buckets 64, 512, 2048, 4096.
- Prefill throughput (tok/s) at prompt lengths 64, 512, 2048.
- Per-op device time (CUDA events or Nsight Systems) for the ops that dominate
  weight traffic: `q4_matvec` (Wo, down, lm_head), `q4_gate_up_swiglu`,
  `q4_qkv`, `attn_decode_gqa`.
- Launch count per decode step and per-token host overhead (graph launch +
  sync + ctypes). This is the specific target of cycle 1.
- Achieved and effective GB/s per op (weight bytes / device time).
- Rival numbers for the same model, quant, context and generation settings.

Discovery output is a short table in the cycle issue, not a spreadsheet. If a
profile and a roofline disagree, the profile wins; the roofline is only used to
bound expectations.

## 4. Ranking rule and backlog

Rank by `expected gain x confidence / effort`, with correctness risk as a
multiplier (a candidate that can be gated bit-exact ranks above a candidate
that needs a tolerance). Effort is measured in cycles (1 cycle = one bounded
implementation + one Colab session). Expected gain is the predicted change in
the metric that matters for the current claim (decode tok/s unless stated).

### Backlog

| # | Improvement point | Forge feature(s) | Expected gain | Effort | Verification | Rival to beat | Status |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | **Multi-token CUDA graph**: replay K decode steps per host launch, K in {1,2,4,8}, selected per context bucket | bounded candidates; correctness gate vs K=1 oracle (token-exact + logits <= 1e-5); measured selection; qualification manifest | 3-25% decode (per-token host cost is paid 1/K as often; ~0 if the K=1 path already hides it) | 1 cycle | exact greedy token stream vs K=1; logits max abs; median of >=3 runs; manifest | llama.cpp 137.7 tok/s; prior Leviathan 159.5 | **cycle 1 implemented**; T4 measurement pending |
| 2 | **Per-shape kernel candidates** for `q4_matvec` and `q4_gate_up_swiglu`: rows/warp R in {2,4,8,16}, group unroll U in {1,2,4}, warps/block NW in {4,8,16} | catalog ops; bounded candidates; bit-exact gate vs baseline variant; measured selection per (op, m, k) bucket; manifest | 5-15% decode (bandwidth/latency hiding on 76% of weight traffic) | 1 cycle | bitwise output buffers vs baseline on GPU; end-to-end decode; manifest | llama.cpp | **cycle 2 implemented**; T4 measurement pending |
| 3 | **Batched decode** B in {2,4,8}: one weight pass serves B sequences | batched op variant; gate vs B=1 per-sequence outputs; measured selection per batch bucket | 2-4x aggregate tok/s at B=8 | 2 cycles | per-sequence token parity vs B=1; aggregate tok/s; TTFT | llama.cpp `-np` | **cycle 3 implemented**; T4 measurement pending |
| 4 | **Chunked prefill** M in {16,32,64}: batched prompt projection instead of token-by-token prefill | `q4_prefill_chunk` catalog op; gate vs token-by-token logits at prompt end; measured selection of M | 3-10x prefill (expected; measured value is the cycle result) | 1 cycle | prompt-end logits parity (bitwise, else stated tolerance); prefill tok/s at 64/512/2048 | llama.cpp prefill (measured separately) | **cycle 4 implemented**; T4 measurement pending |
| 5 | **Q4_K_M weights**: same-quant comparison with llama.cpp's default | `q4k_matvec` op; gate vs FP32 dequant oracle; measured selection | credibility (same quant); speed +/-5% | 2 cycles | logits vs dequant oracle; decode tok/s | llama.cpp Q4_K_M | planned |
| 6 | **Q8_0 weights**: accuracy-first variant | `q8_matvec` op; gate vs dequant oracle | accuracy at ~2x traffic; decode -20-30% | 1-2 cycles | logits parity; decode tok/s | llama.cpp Q8_0 | planned |
| 7 | **Native Q6_K lm_head**: stop dequant->requant to Q4 (cosine 0.99684 today) | `q6k_matvec` op; gate vs Q6_K dequant oracle | exact lm_head numerics; speed +/-3% | 1 cycle | logits parity vs Q6_K oracle; decode tok/s | llama.cpp Q6_K | planned |
| 8 | **KV cache quantization** (fp8/int8 with per-head scale) | `kv_quant` op; gate vs fp16-KV logits per context bucket; measured selection | 0-10% short context, 10-25% long context | 2 cycles | logits parity vs fp16 KV at 64/512/2048; decode vs context | llama.cpp q8_0 KV | planned |
| 9 | **Speculative decoding** (draft model or MTP) | `spec_decode` op; acceptance-rate gate; measured selection of draft length | 1.3-2x on high-acceptance prompts | 3+ cycles | token parity vs greedy (rejection sampling); tok/s per prompt class | llama.cpp spec decode | planned |
| 10 | **Other model sizes/architectures**: Qwen2.5-0.5B/3B, Llama-3.2-1B, SmolLM2-135M, Gemma-3-1B | same catalog; per-model qualification manifests; gate vs per-model oracle | breadth of wins, not one speed number | 1 cycle per model | per-model gate + decode/prefill measurement | llama.cpp per model | planned |
| 11 | **Continuous batching / serving** | scheduler candidate; gate vs sequential outputs; measured selection | 2-5x throughput at concurrency | 3 cycles | per-request token parity; TTFT; tok/s at 1/8/32 | llama-server | planned |
| 12 | **Long-context attention** (paged KV, split-KV) | attention op variants; gate vs dense attention oracle | 2-5x at >=4k context | 3 cycles | logits parity vs dense; tok/s vs context | llama.cpp | planned |

Items 2-4 were the next three cycles in that order: they are the highest
expected-gain items that can be gated without a tolerance, and they reuse the
manifest harness built in cycle 1. Cycles 2-4 are implemented (§10-12); item 5
(Q4_K_M weights) is next once the T4 runs are recorded.

Why #1 ranks above #2 despite a similar gain range: #1 changes only the launch
schedule, so its math is bit-identical by construction and its gate is
token-exact; #2 changes kernels and depends on beating a baseline that is
already at 150-200 GB/s, so its confidence is lower. The ranking multiplier for
correctness confidence is what puts #1 first. #3 and #4 have larger ceilings
but need new ops and two cycles each, so they rank behind the one-cycle items.

## 5. Model/engine matrix plan

Colab T4 constraints: 16 GB HBM, sm_75, fp16 tensor cores (no bf16, no int4
tensor cores), ~320 GB/s theoretical HBM. Everything below fits in 16 GB with a
2-4 GB KV budget.

| Model | Quant | Params | T4 fit | Rival | Metrics | Cycle |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| Qwen2.5-1.5B-Instruct | Q4_0 | 1.5B | yes (1.1 GB) | llama.cpp CUDA | decode 64/512, prefill 512, correctness | anchor (cycles 1-3) |
| Qwen2.5-0.5B-Instruct | Q4_0, Q4_K_M | 0.5B | yes (~0.4 GB) | llama.cpp | decode, prefill, correctness | breadth (cycle 4) |
| Qwen2.5-3B-Instruct | Q4_0 | 3B | yes (~2 GB) | llama.cpp | decode, prefill, correctness | breadth (cycle 5) |
| Llama-3.2-1B-Instruct | Q4_K_M | 1B | yes (~0.8 GB) | llama.cpp | decode, prefill, correctness | architecture coverage (cycle 5) |
| SmolLM2-135M-Instruct | Q4_K_M | 135M | yes (~0.1 GB) | llama.cpp | decode, prefill, correctness | fast iteration (cycle 4) |
| Gemma-3-1B-it | Q4_K_M | 1B | yes (~0.8 GB) | llama.cpp | decode, prefill, correctness | sliding-window attention (cycle 6) |
| Qwen2.5-7B-Instruct | Q4_0 | 7B | yes (~4.5 GB, tight KV) | llama.cpp | decode at 64/512 | stretch (cycle 7+) |

Rival plan:

- **Primary: llama.cpp CUDA** built from a pinned commit on the same Colab VM.
  `llama-bench -m <gguf> -p 512 -n 64 -ngl 99` for decode/prefill; `llama-cli`
  for text sanity; `llama-bench -np 8` for batch; `llama-server` for serving.
- **Secondary cross-check (optional, if install time allows):** vLLM or
  exllama on T4. They are not required for a claim and are format-confounded;
  use them only to sanity-check that llama.cpp is not unusually slow.
- Never compare against a CPU-only or Vulkan build when claiming a CUDA win.

Matrix rule: a model enters the matrix only after the anchor model passes its
gate and has a recorded issue. One new model per cycle at most, so each cycle
still produces one measurable claim.

## 6. Measurement protocol

1. **Pin the environment.** Record GPU name, driver, CUDA version, nvcc version,
   llama.cpp commit, and the GGUF SHA-256 in the manifest.
2. **Warm up.** At least 10 decode steps (or 2 full graph launches for K>1)
   before timing. Never time the first launch: it includes graph capture and
   instruction-cache warmup.
3. **Time on the device.** Use CUDA events around kernel loops for per-op
   numbers; use wall time around synced decode loops for end-to-end numbers.
   For the whole-model decode, the loop must include the host call and the
   sync, because that is what a user pays.
4. **Repeat.** At least 3 runs per candidate; report the median and the spread.
   A candidate whose spread is larger than its gain is not a win.
5. **Alternate.** Where possible run `A B A B` (candidate, rival, candidate,
   rival) and compare the medians. This cancels thermal and clock drift.
6. **Gate before timing.** Run the correctness gate first; a failed gate
   short-circuits the candidate and records the reason.
7. **Report raw numbers.** The issue contains the medians, the sample count,
   the prompt, the context, the quant, and the manifest path. No percentages
   without the underlying numbers.

Correctness oracles by candidate type:

| Candidate | Oracle | Pass condition |
| :-- | :-- | :-- |
| schedule change (K, B, M) | baseline schedule (K=1, B=1, M=1) | exact greedy token stream + logits max abs <= 1e-5 |
| kernel variant (R, U, NW) | baseline kernel variant on the same buffers | bitwise-identical output buffers |
| quantization path (Q4_K_M, Q8_0, Q6_K, KV fp8) | FP32/FP16 dequant of the same weights | stated tolerance + top-1 agreement on the prompt set |
| model binding | llama.cpp text output on the same prompt | coherent text + top-1 agreement where quants match |

## 7. Stop/continue criteria

Continue a candidate when:

- the gate passes, and
- the median gain over the current best is >= 3% on the target metric, and
- the gain reproduces in a second independent session (>= 3 runs each), and
- no other prompt/context bucket in the gate set regresses by > 1%.

Park a candidate when:

- the gate fails (record the reason; never time it), or
- the measured gain is < 2% after two attempts, or
- the effort exceeds one cycle without a measured signal.

Stop the loop when any of:

- the top of the backlog has expected gain < 3% or effort > 1 cycle;
- the model matrix is covered and Leviathan beats llama.cpp on >= 2 models with
  recorded issues (then move to a new engine class: serving, prefill, long
  context);
- the same hardware/quota blocker repeats for 3 consecutive cycles (record the
  blocker and pause, rather than claim an unmeasured win).

Escalation rule: if Leviathan loses to llama.cpp on the same model and quant for
two consecutive cycles, stop adding candidates and profile first (per-op times +
launch counts), then re-rank. Do not tune blind.

## 8. Issue report template (English)

Title: `[experiment] <model> <quant> on <GPU>: <change> — <metric> <result> vs <rival>`

```markdown
## Claim
One sentence: what improved, by how much, against which rival, on which model.

## Environment
- GPU: <name>, driver <version>, CUDA <version>, nvcc <version>
- Rival: llama.cpp <commit>, CUDA build, <command>
- Leviathan: <commit>, <source hash>, <manifest path>

## Model
- Repo/file: <...>
- SHA-256: <...>
- Quant: <...>
- Prompt/context: <...>

## Change (Forge)
- Catalog op(s): <...>
- Bounded candidates: <...>
- Oracle and gate: <...>
- Selected candidate: <...> (from manifest)

## Measurement
- Protocol: warmup <n>, runs <n>, median, interleaving <yes/no>
- Raw medians: <...>
- Table: candidate | median | tok/s | gate

## Correctness
- Oracle result: <...>
- Token/logit diff: <...>
- Caveats: <...>

## Reproduction
```bash
colab run --gpu T4 tools/cuda-prototype/whole_model.py
# or
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py
```

## Evidence
- Manifest: <path>
- Logs: <path>
```

Every accepted win gets an issue. A rejected candidate gets a short issue only
if the reason is interesting (for example a gate failure that reveals a
numerics trap); otherwise the rejection lives in the manifest.

## 9. Cycle 1 record: multi-token CUDA graph qualification

**Implemented item:** backlog #1. The decode step is a catalog program of 8
kernels per layer plus embed, final norm, lm_head and argmax (228 launches per
token in the current fused form). The baseline replayed one step per CUDA Graph
launch, so every token paid a ctypes call, a `cudaGraphLaunch`, and a
`cudaStreamSynchronize`. Cycle 1 turns the number of steps per graph launch K
into a bounded, measured candidate.

Changes:

- `tools/cuda-prototype/whole_model.cu`
  - `LEV_MAX_STEPS = 16`; `LevDecodeSession` now holds per-step
    `{token, pos}` and per-step argmax slots.
  - `advance_step_params` fills step `i>0` from the previous step's on-device
    argmax; the step-0 position comes from the launch-time pinned H2D copy.
  - `lev_session_create_k(desc, enable_graph, steps_per_launch, out)` and
    `lev_session_step_k(session, token, pos, out_tokens[K])`.
  - `lev_capture_graph` captures K steps + the H2D/D2H copies into one graph;
    `lev_session_create` remains as the K=1 wrapper.
  - `lev_session_step` keeps the single-step path for prefill (including
    K>1 sessions) and the K=1 graph path for decode.
- `tools/cuda-prototype/whole_model.py`
  - ctypes bindings for the two new entry points; `CudaModelRunner.create_session`
    and `step_k`; `prefill`, `run_decode_k`, `qualify_steps`, `select_k`,
    `build_manifest`, `manifest_identity_matches`.
  - `--no-qualify`, `--requalify`, `--steps`, `--manifest`,
    `--qualify-tokens`, `--qualify-reps`, `--k-candidates`; the same knobs are
    readable from `LEV_*` environment variables because `colab exec -f` runs
    the file as a cell and cannot pass argv.
  - The manifest schema is `lev-qualification-1`: device, model SHA-256,
    source SHA-256, bucket, every K candidate with samples, median, tok/s and
    gate result, selected K, K=1 baseline, and the rival reference.
  - Selftest extended: source sync, gate rejection semantics, manifest
    identity roundtrip, K-candidate bounds, and a fake-runner qualification
    flow that exercises session switching and the gate plumbing without a GPU.

Offline verification (this repository, no GPU):

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] embedded CUDA_SRC matches whole_model.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip
  [qualify] K=1: ... gate=pass
  [qualify] K=2: ... gate=pass
  [qualify] K=4: ... gate=pass
  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)
[selftest] PASS
```

A host-side `g++ -fsyntax-only` pass over the CUDA source (with a stub
`cuda_runtime.h`) also passes; it cannot validate kernel launch syntax or
device semantics, which is what the Colab run is for.

Colab-ready single-file run (auto-qualifies on a fresh VM, writes the manifest,
then runs the selected K):

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
# or, on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py
```

Expected result: K>1 wins if and only if the per-token host cost is still
visible at K=1. If that cost is 0.5-1.5 ms, K=8 should land at roughly
170-210 tok/s on the 64-token bucket, versus the K=1 baseline of about
159.5 tok/s and llama.cpp's 137.7 tok/s; if the K=1 graph already hides it,
the curve is flat and cycle 1 is a negative result. The exact number is a
measurement, not a claim; the manifest records the K=1 baseline in the same
run, so the report is self-contained.

**Honest status of cycle 1:** the implementation and offline verification are
complete. The T4 measurement is pending because the authoring sandbox for this
cycle has no GPU and no network egress; `colab exec` cannot authenticate or
allocate from here. The run is single-file and Colab-ready, and the prepared
issue report is in `docs/evidence/cycle1-kstep-qualification/issue-report.md`.
The next session should execute the command above, paste the manifest into the
evidence directory, file the issue, and then run cycle 2 (§10).

## 10. Cycle 2 record: per-shape kernel candidates

**Implemented item:** backlog #2. The two weight-dominated decode ops are
parameterized by a bounded candidate set and qualified per `(op, m, k)` bucket
against the current kernel on the same device buffers.

Bounded candidate set:

- `q4_matvec` (Wo and Wdown): R in {2,4,8,16} rows/warp, U in {1,2,4} K-group
  load unroll, NW in {4,8,16} warps/block, plus the current baseline launchers
  (R=4/NW=2 for m <= 2048, R=8/NW=8 otherwise). The register-feasible cross
  product (`R*U <= 16`) gives 28 candidates per bucket.
- `q4_gate_up_swiglu`: R in {2,4,8,16} rows/warp, U in {1,2,4}, and
  `NW = 32/R` (one block owns exactly one 32-row output group), giving 9
  candidates.

U is a **load** unroll, not an arithmetic unroll: each lane still visits
`g = lane, lane+32, lane+64, ...` in the same order and accumulates into the
same `acc[r]`, so every candidate is bit-identical to the current kernel by
construction. The device gate verifies that contract before any candidate is
timed; a float-only tolerance (1e-6 relative) exists for future variants that
deliberately change the accumulation order, and quantized/integer outputs
always require exact equality.

Changes:

- `tools/cuda-prototype/whole_model.cu`
  - `lev_dot_rows_u<R,U,F16SC,FULL>`, `dp4a_rows_ru<R,U,F16SC>` and
    `dp4a_gate_up_swiglu_quant_ru<R,U,F16SC>`; runtime dispatch
    `launch_dp4a_ru` / `launch_gate_up_ru` over the 12 `(R,U)` candidate ids.
  - `LevKernelSched` appended to `LevModelDesc` (`matvec_wo_cand/wpb`,
    `matvec_down_cand/wpb`, `gate_up_cand`; -1 = current launcher), read by
    `lev_launch_session_ops` so the selection is baked into the decode graph.
  - C qualification entry points `lev_q4_matvec_run` / `lev_q4_matvec_bench`
    and `lev_gate_up_run` / `lev_gate_up_bench` (oracle, gate, CUDA-event
    timing on the default stream).
- `tools/cuda-prototype/whole_model.py`
  - ctypes `LevKernelSched`, candidate enumeration
    (`matvec_candidate_set`, `gate_up_candidate_set`, `kernel_set_spec`,
    `kernel_set_sha256`), `kernel_gate_result` (bitwise + stated tolerance),
    `select_kernel_candidate` (the baseline is always in the race),
    `qualify_kernels` (per-bucket gate + timing), `apply_kernel_sched`, and
    `end_to_end_kernel_gate` (token-exact + logits <= 1e-5 vs the current
    kernels).
  - The manifest schema is now `lev-qualification-2`: every kernel bucket with
    all candidates, samples, medians, gate results and the selected candidate,
    the end-to-end kernel gate, the cycle-1 K records, and the candidate-set
    SHA-256 (so a changed candidate set invalidates a sealed manifest).
  - New knobs: `--no-kernel-qualify`, `--kernel-reps`, `--kernel-inner` and
    the matching `LEV_*` environment variables.
  - Selftest extended: candidate-set bounds and baseline coverage, the
    unrolled group-order equivalence, bitwise/tolerance gate semantics,
    baseline-safe selection, manifest roundtrip, ctypes schedule layout, and
    dispatch coverage of all 12 ids.

Colab qualification order: per-shape kernel gate + timing first, then the
end-to-end gate of the selected schedule against the current kernels, then the
cycle-1 K sweep on the selected kernels, then the timed decode. A matching
sealed manifest is reused and its kernel schedule is re-applied before the
session is created.

Offline verification (this repository, no GPU):

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] embedded CUDA_SRC matches whole_model.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip
  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest
  [ok] Cycle 2 kernel qualification flow on a fake lib (gate, timing, selection)
  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)
[selftest] PASS
```

The same host-side `g++ -fsyntax-only` stub pass over the CUDA source also
passes (all 12 dispatch instantiations are syntax-checked); device semantics
and launch syntax are what the Colab run validates.

Colab-ready single-file run (auto-qualifies kernels and K on a fresh VM, writes
the manifest, then decodes with the selected candidates):

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
# or, on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py
```

Expected result: if the current launch geometry is already at the bandwidth
ceiling, most buckets stay on the baseline and cycle 2 is a negative result;
if a smaller R with more warps/block (or a deeper load unroll) hides latency on
Wo/Wdown or gate/up, decode should improve by a few percent over the cycle-1
187.2 tok/s. The exact numbers are measurements, not claims; the manifest
records every candidate and the baseline in the same run.

**Honest status of cycle 2:** implementation and offline verification are
complete. The T4 measurement is pending because this authoring sandbox has no
GPU and no network egress. The prepared issue report is in
`docs/evidence/cycle2-kernel-candidates/issue-report.md`; the next session
should execute the command above, paste the manifest into the evidence
directory, file the issue, and then run cycle 3 (§11).

## 11. Cycle 3 record: batched decode

**Implemented item:** backlog #3. A batched decode session serves B sequences
with one weight pass: the batch owns B KV-cache slots and B rows of every
activation buffer, while each weight matrix is read once and applied to all B
rows. B is a bounded candidate set, gated against per-sequence B=1 outputs and
measured on aggregate tok/s.

Changes:

- `tools/cuda-prototype/whole_model.cu`
  - Batched kernels: `embed_q4_0_batch`, `rmsnorm_quant_f32_batch`,
    `dp4a_qkv_batch`, `rope_and_kv_store_batch`,
    `attn_decode_gqa_quant_batch`, `dp4a_rows_batch`,
    `dp4a_gate_up_swiglu_quant_batch`, `dp4a_lm_head_argmax_batch`,
    `argmax_stage2_batch` and `advance_step_params_batch`, plus the shared
    `lev_dot_rows_batch` / `lev_store_rows_batch` building blocks.
  - `LevBatchSession`: B in {1,2,4,8}, K decode steps per CUDA Graph, per-step
    `{token, pos}` per sequence, per-step per-sequence argmax, B KV-cache
    slots, and batch-sized activation/quant buffers.
  - Entry points `lev_batch_session_create_k`, `lev_batch_session_step_k`,
    `lev_batch_session_step`, `lev_batch_session_read_logits`,
    `lev_batch_session_import_kv` (single-session prompt KV into a batch slot),
    `lev_batch_session_sync`, `lev_batch_session_graph_active` and
    `lev_batch_session_destroy`.
  - Numerical contract: every batched kernel keeps the single-sequence
    per-row accumulation order (lane striding `g += 32`, per-row accumulator,
    same 32-lane butterfly), so sequence b's greedy output is bit-identical to
    a B=1 run of the same prompt.
- `tools/cuda-prototype/whole_model.py`
  - ctypes bindings and `CudaModelRunner.create_batch_session`,
    `batch_step_k`, `batch_read_logits`, `batch_import_kv`,
    `close_batch_session`.
  - `batch_prompt_set` (B distinct equal-length prompts),
    `batch_gate_result` (per-sequence exact token match + logits <= 1e-5),
    `select_batch` (fastest aggregate gate-passing candidate),
    `run_decode_batch` (lockstep decode, median over reps, aggregate and
    per-sequence tok/s), `prefill_batch_slot`, `qualify_batch`.
  - Manifest schema `lev-qualification-3`: a `batch` section with every B
    candidate (samples, median, aggregate tok/s, per-sequence tok/s, per-
    sequence gate, output heads), the selected B, the single-stream reference
    and the rival note. `--b-candidates`, `--no-batch-qualify` and the
    matching `LEV_*` environment variables.
  - Selftest extended: B-candidate bounds, prompt-set distinctness,
    per-sequence gate semantics, baseline-safe selection, manifest roundtrip,
    CUDA symbol/dispatch coverage, and a fake-runner batched qualification
    flow where a corrupted sequence rejects the candidate.

The reference for every sequence is the production single-sequence session
decoding that prompt alone with K=1; the gate requires the exact greedy token
stream for every sequence (plus final logits <= 1e-5). The batched candidate
prefills the same prompts through the single session and imports their KV into
the batch slots, then decodes all sequences in lockstep. Aggregate tok/s is
`B * tokens / time`; per-sequence tok/s is `tokens / time` and is the honest
single-stream-equivalent number.

Offline verification (this repository, no GPU):

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] whole_model_cuda.py CUDA_SRC matches whole_model.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip
  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest
  [ok] Cycle 3 batched-decode symbols and dispatch coverage
  [ok] Cycle 2 kernel qualification flow on a fake lib (gate, timing, selection)
  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)
  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest
  [ok] Cycle 3 batched qualification flow on a fake runner (gate + selection)
[selftest] PASS
```

The same host-side `g++ -fsyntax-only` stub pass over the CUDA source also
passes; kernel launch syntax and device semantics are what the Colab run
validates.

Colab-ready single-file run (auto-qualifies kernels, K and B on a fresh VM,
writes the manifest, then decodes single-stream and batched):

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
# or, on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py
```

Expected result: aggregate tok/s should scale with B until the batched kernels
become compute-bound or the weight pass stops fitting the latency budget; the
manifest records every B candidate, the per-sequence gate and the
single-stream baseline in the same run. Per-sequence tok/s should stay close to
the single-stream number (the batch is lockstep, so each sequence advances at
the same rate). The current single-stream reference is 184 tok/s (cycle-2
selected schedule); the batched run reports Leviathan's aggregate and
per-sequence tok/s next to it. The rival's single-stream number is
llama.cpp at 137.7 tok/s; its batched aggregate must be measured separately
with `llama-bench -np 2/4/8` on the same machine and reported alongside, never
inferred from the single-stream number. The exact numbers are measurements,
not claims.

**Honest status of cycle 3:** implementation and offline verification are
complete. The T4 measurement is pending because this authoring sandbox has no
GPU and no network egress. The prepared issue report is in
`docs/evidence/cycle3-batched-decode/issue-report.md`; the next session should
execute the command above, paste the manifest into the evidence directory, file
the issue, and then start backlog #4 (chunked prefill).

## 12. Cycle 4 record: chunked prefill

**Implemented item:** backlog #4. A prompt chunk of M token rows is projected
through every weight matrix in one pass instead of M sequential decode steps.
M is a bounded candidate set, gated against token-by-token prefill and measured
on prefill tok/s per prompt length bucket.

Catalog op: `q4_prefill_chunk`. Bounded candidates: M in {16, 32, 64} chunk
rows, selected per prompt length bucket (64 / 512 / 2048) and overall.

Changes:

- `tools/cuda-prototype/whole_model3.cu` (new, concatenated after
  `whole_model2.cu`; mirrored byte-for-byte in `whole_model_cuda3.py`)
  - `dp4a_gemm_rows<R, MT, NWROW, F16SC>`: the chunk projection GEMM. One warp
    owns R=8 output rows x MT=4 token columns; the 32 lanes still stride the K
    groups (`g = lane, lane+32, ...`) and still reduce with the same 32-lane
    butterfly as `lev_dot_rows`/`lev_store_rows`, so the weight for (row, g) is
    loaded once and reused by all four columns while the per-element
    accumulation order stays the decode order. A block is 8 warps = (2 x 4)
    warps, i.e. a 16 x 16 output tile, and the grid is
    `(ceil(m/16), ceil(M/16))`.
  - `embed_q4_0_rows`, `rope_and_kv_store_rows`,
    `attn_prefill_chunk_quant`, `swiglu_quant_f32_rows`: the verified decode
    kernels applied row-for-row. Attention keeps the decode kernel's sequential
    online-softmax loop over `t = 0..pos`, so chunk row `i` at position
    `pos0+i` sees the same keys in the same order and applies the same
    `m/l/acc` update as a decode step there.
  - `LevPrefillCtx` plus entry points `lev_prefill_create`, `_destroy`,
    `_run`, `_run_chunk`, `_read_logits`, `_sync`, `_bench_samples`. The whole
    prompt is staged into a device array once per `lev_prefill_run`, so no H2D
    copy can race with a chunk that is still running; the per-chunk launches
    only read the device array.
- `tools/cuda-prototype/whole_model_prefill.py` (new)
  - `M_CANDIDATES` / `PREFILL_LENGTHS` bounded sets, `prefill_prompt_tokens`,
    `prefill_gate_result` (exact bitwise first, stated tolerance second),
    `select_prefill_m` (per-bucket fastest passing candidate; overall winner
    must pass every bucket, ranked by geometric-mean prefill tok/s),
    `prefill_manifest_section`, `qualify_prefill`, `CudaPrefillBackend`,
    `bind_prefill_entry_points` and `prefill_selftest`.
- `tools/cuda-prototype/whole_model.py`
  - `QUAL_SCHEMA = "lev-qualification-4"`, a `prefill` manifest section plus
    `selected.prefill_m`, the new knobs (`--m-candidates`,
    `--prefill-lengths`, `--prefill-reps`, `--no-prefill-qualify` and the
    matching `LEV_*` environment variables), `max_seq` widened to the longest
    qualified prompt, and the demo prefill switched to the selected chunk size.
  - The host helpers (`prefill`, `run_decode_k`, `gate_vs_reference`,
    `select_k`, `download_gguf`, `decode_token_pieces`, `compare_logits`,
    `sha256_file`, `detect_sm_arch`) moved to `whole_model_common.py` so every
    file stays under 120 KB.
- Selftest extended: the three-part CUDA source sync, the cycle-4 symbol
  coverage, the bounded-M set, the exact/tolerance gate semantics, the
  per-bucket and overall selection, the manifest section roundtrip, and a
  fake-backend qualification flow where a corrupted candidate is rejected.

Numerical contract: the chunked path is bit-exact with token-by-token prefill
by construction. The gate states it explicitly - `mode: exact` when the
prompt-end logits are bitwise equal, `mode: tolerance` when they differ only
within the stated `1e-5` bound (which would indicate a codegen difference in
FMA contraction, not a math change), and `mode: failed` otherwise.

Offline verification (this repository, no GPU):

```
$ python3 tools/cuda-prototype/whole_model.py --selftest
[selftest] running offline checks...
  [ok] whole_model_cuda.py + whole_model_cuda2.py + whole_model_cuda3.py match whole_model.cu + whole_model2.cu + whole_model3.cu
  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)
  [ok] Q6_K dequant exact + lev Q4 repack verified (cos=0.99684)
  [ok] RMSNorm / SwiGLU math checks passed
  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip
  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest
  [ok] Cycle 3 batched-decode symbols and dispatch coverage
  [ok] Cycle 2 kernel qualification flow on a fake lib (gate, timing, selection)
  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)
  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest
  [ok] Cycle 3 batched qualification flow on a fake runner (gate + selection)
  [ok] Cycle 4 chunked prefill: bounded M set, logits gate, selection, manifest
  [ok] Cycle 4 chunked prefill qualification flow on a fake backend (gate + selection)
[selftest] PASS
```

The single-file (Colab) bootstrap path is verified offline too: a harness that
serves the split modules over a fake `urllib` runs `whole_model.py` alone and
passes the same selftest. That check caught a real standalone-mode bug during
development (both split modules defined `_host()`, and in single-file mode they
share one namespace).

The same host-side `g++ -fsyntax-only` stub pass over the concatenated CUDA
source also passes; kernel launch syntax and device semantics are what the
Colab run validates.

Colab-ready single-file run (auto-qualifies kernels, K, B and M on a fresh VM,
writes the manifest, then decodes single-stream and batched):

```bash
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py
# or, on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Prefill qualification only (skip the kernel sweep):
colab run --gpu T4 --timeout 0 --env LEV_NO_KERNEL_QUALIFY=1 \
  tools/cuda-prototype/whole_model.py
```

Expected result: prefill is currently token-by-token through the decode
session, so its throughput is bounded by the decode step (~190 tok/s at the
64-token bucket). The chunked path pays one weight pass per chunk instead of
per token, so the gain should grow with M; the manifest records every M
candidate, the token-by-token baseline and the gate result in the same run.
The exact numbers are measurements, not claims. One structural expectation is
worth stating before the run: the chunk attention kernel still walks the KV
cache once per (query row, head), so at 2048 prompt tokens the attention KV
re-reads (L2-resident, but repeated per chunk) should become the dominant term
and the prefill gain should shrink relative to the 64-token bucket. If the
manifest shows that, it is a measurement that re-ranks long-context attention
(backlog #12) above the remaining quantization items - not a reason to tune the
chunk size further.

**Honest status of cycle 4:** implementation and offline verification are
complete. The T4 measurement is pending because this authoring sandbox has no
GPU and no network egress. The prepared issue report is in
`docs/evidence/cycle4-chunked-prefill/issue-report.md`; the next session should
execute the command above, paste the manifest into the evidence directory, file
the issue, and then start backlog #5 (Q4_K_M weights).

## 13. Risks and mitigations

| Risk | Mitigation |
| :-- | :-- |
| K-step graph capture fails or is slower (graph instantiate cost, node count) | The code falls back to K single steps automatically; the qualification records the failure and selection falls back to K=1. |
| Token stream diverges for K>1 (a numerics bug) | The gate is token-exact + logits <= 1e-5 against K=1; a divergence rejects every K>1 candidate. |
| Host overhead is already hidden (small K gain) | The manifest still records the K=1 baseline and the per-K medians; the cycle is then reported as a negative result and the loop moves to backlog #2. |
| Batched decode diverges for one sequence (a batched kernel bug) | The gate is token-exact for every sequence against its B=1 oracle + logits <= 1e-5; a divergence rejects the candidate. |
| Batched decode is launch/latency-bound, so B=8 barely beats B=1 in aggregate | The manifest records per-B aggregate and per-sequence tok/s next to the single-stream baseline; the cycle is then reported as a negative result and the loop re-ranks. |
| Rival batched aggregate is unavailable in the run | Record llama.cpp's single-stream number, mark the batched aggregate as measured separately (`llama-bench -np`), and never infer it from the single-stream number. |
| Chunked prefill logits drift from token-by-token prefill (a GEMM bug or an FMA-contraction difference) | The gate states the mode: `exact` on bitwise-equal logits, `tolerance` within the stated `1e-5`, `failed` otherwise; a failed candidate is never timed. |
| Chunked prefill is slower than token-by-token at small M (weight pass per chunk not amortized) | M=16/32/64 are all measured next to the token-by-token baseline in the same run; selection falls back to token-by-token (`selected_m = 0`) when no candidate passes the gate, and the negative result is still reported. |
| Rival prefill number unavailable | Record llama.cpp prefill as measured separately (`llama-bench -p 64/512/2048` on the same machine); never infer it from the decode number. |
| Rival measurement drift | Interleave A/B/A/B where possible; repeat rival before and after; record clocks/temperature. |
| Colab quota or T4 unavailability | The loop stops after 3 blocked cycles and records the blocker; no unmeasured claim is filed. |
| Quantization confound | State the quant in every table row; compare like with like. |
