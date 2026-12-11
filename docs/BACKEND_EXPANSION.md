# Backend expansion: NVIDIA GPU and TPU

Status: design draft; M0 first slice implemented in `lev-catalog` (types only, no provider consumes it yet).

## Goal

Leviathan targets Mac GPUs (Metal, Swift/Python) and Windows AMD GPUs
(Vulkan, Rust). This document designs two more targets, NVIDIA GPUs and
Google TPUs, without forking the model pipeline per backend. The design
borrows the Forge concept proven in a larger serving system: declare model
operations in a catalog, let per-device providers implement them, select
implementations per shape bucket under a correctness gate, and seal the
measured result into a reusable artifact.

## Non-goals

- No general-purpose tensor framework. The catalog covers only the ops the
  supported model families actually lower to.
- No dynamic-shape serving on TPU in the first slice. TPU programs are
  static-shape by construction; buckets make that explicit.
- No silent fallback. A provider that fails its gate is rejected with a
  recorded reason, never quietly replaced at runtime.

## Where Leviathan already is

- `lev-ir` parses `lev-model-ir-1` graphs (single-v1, ragged-v1 and
  paged-v1 layouts); validation checks argument references, with op
  counts and layer segmentation as helpers.
- `lev-forge` already derives bounded, deterministic schedule candidates
  from measured `DeviceCaps`, with a stable baseline as candidate 0 and a
  legality predicate per candidate (`schedule.rs`). Kernel emitters in
  `ops.rs` produce GLSL for the Vulkan path.
- The Mac path already runs the full loop: profile, bounded candidate
  generation, correctness gate against a CPU oracle, measured selection,
  model/hardware/toolchain-keyed artifacts.

So the missing piece is not the Forge loop. It is a backend-neutral
catalog layer between the IR and the emitters, so Metal, Vulkan, CUDA and
TPU providers compete under the same gate instead of each owning a
private lowering.

## Design

### Catalog ops

A catalog op is a named, versioned operation with a typed signature:
input/output dtypes, shape variables, state effects (KV cache, recurrent
state), and the numerical contract (accumulation dtype, tolerance class).
Examples from the current emitters: `rmsnorm`, `swiglu`, `attn_decode_paged`,
`ssm_delta_batch`, `embed_q4k`, quantized matvec (`q4k`, `q6k`, `q8`).

Lowering rewrites an IR graph into catalog ops. Fusion is a lowering rule
(pattern rewrite), not a provider trick, so a fused op is visible to every
backend and to the gate.

### Providers

A provider implements a subset of the catalog for one device family:

| Provider | Language | First slice |
| :--- | :--- | :--- |
| Metal | MSL via Swift | existing, re-expressed as catalog provider |
| Vulkan | GLSL via Rust | existing `lev-forge` emitters |
| CUDA | PTX emission + driver API FFI, or Triton prototype first | quantized matvec, rmsnorm, attention decode |
| TPU | Pallas/JAX (Python) | bf16 dense, rmsnorm, attention; no GGUF quant kernels initially |

Each provider declares: supported ops, legal buckets, candidate schedules
(bounded and deterministic, baseline first, as `lev-forge` already does),
and its emitter. Legality is a pure function of shape and measured device
caps.

The no-third-party-dependencies rule in `ARCHITECTURE.md` is a real
constraint for CUDA: hand-written PTX plus direct `libcuda` FFI keeps the
rule, at the cost of more emitter work. A Triton prototype in Colab is the
cheap way to validate the catalog boundary before paying that cost. This
is an open decision, listed below.

TPU has no Rust path worth taking; the provider is Python (JAX/Pallas) and
consumes the same serialized catalog program the other providers consume.
That makes the catalog program format a cross-language contract, versioned
like `lev-model-ir-1`.

### Buckets

A bucket is a finite shape domain: batch/column count, context length
class, past-length class. Providers are qualified per bucket, exactly as
decode captures are selected per past length in the reference design.
Serving picks the sealed program for the request's bucket; a request
outside every sealed bucket is rejected or routed to a declared eager
path, never silently run on a mismatched program.

### Gate and sealing

For each (catalog program, provider, bucket):

1. Generate bounded candidates (baseline first).
2. Run each candidate against the CPU oracle (`lev-cpu` / scalar backend)
   on recorded fixtures; reject on tolerance, NaN, or state mismatch.
3. Measure survivors on the actual device; select by measured time.
4. Seal: artifact identity is a hash over model identity, catalog program,
   provider version, device caps, bucket and toolchain. A sealed artifact
   is reused only when every input matches; any change forces a rebuild.

Rejection reasons are recorded in the artifact manifest, so "why is this
op slow on this device" is answerable from data, not folklore.

### Validation harness (Colab)

Colab (Google AI Ultra) provides both NVIDIA GPUs and TPUs, which makes it
the validation lab for the two new providers before any local hardware
exists:

- Golden fixtures: PyTorch CUDA reference outputs for catalog ops and for
  whole-model logits on a small checkpoint.
- CUDA provider: run candidate kernels on T4/L4/A100/H100 class devices,
  gate against fixtures, record timings per bucket.
- TPU provider: run Pallas/JAX programs on TPU v5e/v6e, same fixtures,
  same gate.
- Background execution for long qualification sweeps; results return as
  manifests, not notebook state.

Colab numbers qualify correctness and relative candidate ranking. They do
not substitute for on-device performance claims, the same caveat the
README already applies to single-device measurements.

## Phased plan

- **M0 — Catalog extraction.** Name the catalog ops the Vulkan emitters
  already implement, write their signatures and tolerance classes, and
  express the Vulkan provider against the catalog with zero behavior
  change. Gate: existing checks and benchmarks unchanged.
- **M1 — CUDA prototype in Colab.** Triton implementations of quantized
  matvec, rmsnorm and attention decode, gated against PyTorch fixtures on
  a Colab NVIDIA GPU. Decides the PTX-vs-Triton question with data.
- **M2 — TPU prototype in Colab.** Pallas/JAX bf16 dense + rmsnorm +
  attention for one small model, static buckets, same fixture gate.
- **M3 — Sealed artifacts for new providers.** Manifest, identity hash,
  rejection records; serving selects by bucket.
- **M4 — Whole-model parity.** One lightweight model end to end on CUDA
  and on TPU, logits gated against the reference, then measured against
  llama.cpp (CUDA) and a JAX baseline (TPU).

## Open decisions

1. CUDA: hand-written PTX + driver FFI (keeps no-dependency rule) vs
   Triton (faster to build, Python runtime dependency).
2. Quantization on TPU: bf16-only first slice, or int8 weight-only via
   Pallas from the start?
3. Catalog program format: extend `lev-model-ir-1` JSON, or a separate
   versioned format shared with the Python TPU provider?
4. Does the Mac/Swift path adopt the catalog in M0, or only Rust first?

## Risks

- Catalog too coarse: fusion opportunities differ per backend; if fusion
  lives only in lowering, a backend may lose its best kernel. Mitigation:
  providers may declare fused catalog ops as candidates, gated like any
  other.
- TPU shape rigidity: ragged batching does not map; TPU serving is
  bucket-padded batching, with padding waste measured per bucket.
- Quantized formats (Q4_K etc.) are GGUF-specific; CUDA can reuse them,
  TPU likely wants a different weight layout, so weight materialization
  becomes per-provider work with its own gate.

## Revision after GLM-5.4 review (2026-12-11)

An independent review (GLM-5.4 via Codex, read-only over this checkout)
found the draft's premise partly wrong. Verified corrections:

- A catalog already exists and is Vulkan-shaped: `KOp` in
  `rust/crates/lev-model/src/lower.rs` (`NormQuant`, `Quant`, `Matvec`
  define int8-activation x GGUF-weight matvec; `Slot` names Vulkan
  buffers). M0's source is `lower.rs`, not `ops.rs`. The catalog must
  separate three axes: op semantics x numerics profile x weight layout.
- TPU's unit of work is the whole decode step (one `jax.jit` with donated
  state), not per-op dispatch. The TPU provider consumes a step program;
  the catalog contract must allow both granularities.
- The Rust serving path has no selection loop: `derive` runs only in CLI
  sweeps and `GpuModel::open_with` uses hand-picked schedule constants.
  Add M0.5: wire measured selection into `GpuModel`, or declare the
  constants sealed. Also remove the automatic IR-to-hand-written fallback (currently logged
  via eprintln), which contradicts the no-silent-fallback non-goal.
- Sealing identity must include the selected candidate, gate/tolerance
  version, weight layout and numerics profile, with a load-time content
  digest as truth and identity only as lookup key. Per-provider weight
  materialization must be hashed; the path-keyed model digest is not
  sufficient once weights are transformed.
- Buckets are provider-declared (CUDA loops over past length, TPU pads).
  Make the bucket table explicit; today `BATCH_SIZES = [1,2,4,8,64]` and
  the kernel index set disagree.

Decisions adopted from the review:

1. CUDA: Triton as an offline compiler to PTX/CUBIN, loaded via `libcuda`
   FFI from Rust; hand-written PTX only for outliers (SSM recurrences).
   Rule restated as "no runtime third-party dependencies". M1 compares
   Triton-PTX against llama.cpp kernels per op with a numeric go/no-go,
   and pins TF32 off in golden fixtures.
2. TPU: bf16 for the portability prototype on a model that fits one chip;
   int8 weight-only is the first real config (decode is bandwidth-bound,
   and the 9B probe at ~18 GB bf16 exceeds one v5e/v6e chip).
3. Separate canonical `lev-catalog-1` format, derived from the IR, with
   bucket-resolved shapes/dtypes and bf16/int8 fixture support.
4. M0 is Rust-only, op list derived from both lowerings; Swift adopts
   after M1 proves the boundary. Parity mechanism: extend `steps_equal`
   to catalog-lowered streams for every column count.

Plan changes: whole-model parity precedes sealing per provider (per-op
gates miss error accumulation and state drift); M3 splits qualification
manifests (producible in Colab) from sealed servable artifacts (need the
target device); selection keeps the baseline unless the measured gain
exceeds a margin. TPU is reframed as a portability proof until a Cloud
TPU serving bridge is a line item, since it conflicts with the
everything-local product rule; CUDA is the primary new backend.

## Revision after Kimi review (2026-12-11)

Second independent review (Kimi kimi-for-coding; k3.1-pro disconnected
twice on this prompt). Agreements with the GLM review, now treated as
settled: separate canonical catalog format; qualification manifest
distinct from sealed artifact; whole-model parity before sealing;
artifact identity covers selected candidate, exact/materialized weights,
gate and fixture versions, compiler/driver identity; TPU is an
execution-model translation (paged KV, ragged batching, recurrent state),
not another emitter.

Additions adopted:

- Keep the canonical program unfused; candidates may fuse internally
  under the same input/output/state contract. Provider-only fused
  catalog ops fragment the common program.
- Catalog signatures must specify layouts/strides, padding and mask
  semantics, aliasing and state mutation, not only dtypes and tolerance.
- M0 also delivers the program format, op contracts, generic
  provider/candidate interface, negative conformance tests and manifest
  schema, with numerical/performance noise bounds for "unchanged".
- M1/M2 need a complete target-model op inventory (embedding, RoPE, KV
  append, prefill and decode attention, final norm, LM head, SSM ops)
  and incremental whole-model smoke tests, not decode kernels only.
- Measured selection needs warm-up, repeats, deterministic tie-breaking;
  compile time recorded separately. An out-of-bucket eager path must
  itself be declared and qualified.

Remaining disagreement: Kimi wants Metal included in M0 via a thin
adapter as a check against a Vulkan-centric abstraction; GLM wants
Rust-only M0 with the op list derived from both lowerings. Compromise:
derive the op list from both lowerings and run Metal conformance
fixtures against the catalog spec in M0, without rewriting Swift.

## Free-tier Colab probe (2026-12-11)

Korean Google AI Ultra accounts currently show 0 compute units (KR is
missing from Colab's eligible-countries config), so premium GPUs are
rejected. The free pool still provisions T4 and TPU v5e, which is enough
for M1/M2 prototypes. Measured with the official Colab CLI, TF32 off:

- T4 (torch 2.14.1+cu130, Triton 3.8.0 available): eager rmsnorm
  62-67 us across (1,2048)/(8,2048)/(32,4096), max abs error vs float64
  oracle ~1e-6. fp32 matvec 4096x2048: B=1 138 us (243 GB/s), B=8
  313 us, B=32 287 us.
- TPU v5e (jax 0.11.2): jit rmsnorm bf16 43-58 us; bf16 matvec
  4096x2048: B=1 57 us (296 GB/s), B=8 56 us, B=32 74 us.

Both backends show a ~55-65 us dispatch floor on small ops, confirming
the review point that per-op dispatch cannot be the TPU execution model
and that fused/step-level programs are where the time is.

## M0 first slice + Triton probe (2026-12-11)

- New `lev-catalog` crate: `Op` (10 ops), `Numerics`, `WeightLayout`,
  `Bucket`/`BatchLayout`, `Program` validation and op inventory; 5 unit
  tests pass. Inventory and KOp/Swift mapping in `docs/CATALOG.md`. No
  provider consumes it yet; zero behavior change.
- Triton rmsnorm on free T4 vs eager PyTorch (TF32 off): 2.3-2.7x at
  decode shapes (24.7-26.2 us vs 59.9-67.6 us), 3.54x at (512,4096),
  max abs error <= 1.9e-6. The fused single-launch form is the right
  catalog candidate shape; dispatch floor still dominates at B=1.

## M0 finish + M1 first probe (2026-12-11)

M0: catalog parity across every column count the Vulkan path builds
(1/2/3 single, 1/2/4/8/64 ragged; digest distinct per bucket,
numerics follow bucket width); op conformance fixtures in
`docs/fixtures/catalog-conformance.json`; the bundled-IR fallback is
model selection, not provider substitution, and `LEV_STRICT_IR=1`
makes a mismatch an error.

M1: `tools/cuda-prototype/m1_probe.py` on a free Colab T4, Triton
kernels gated against eager PyTorch fixtures (TF32 off), evidence in
`docs/fixtures/m1-t4-manifest.json`:

| Op | Shape | Eager | Triton | Speedup | Max err |
| :--- | :--- | ---: | ---: | ---: | ---: |
| rmsnorm | 8x4096 | 63.6 us | 24.9 us | 2.56x | 4.8e-7 |
| swiglu | 8x8192 | 18.8 us | 31.8 us | 0.59x | 9.5e-7 |
| matvec q4 | 4096x4096 | 4581.7 us | 208.6 us | 21.97x | 2.9e-6 |
| attn_decode | past 4096, d 128 | 68.0 us | 172.0 us | 0.40x | 1.7e-8 |

All four pass their tolerance gate. The q4 baseline dequantizes in
PyTorch, so 21.97x overstates the kernel win; the honest comparison
is llama.cpp CUDA, still to run. swiglu and single-head attn_decode
lose to eager at these shapes: dispatch and occupancy, not math.
Next M1 step: fused step-level candidates (norm+matvec, multi-head
attention) and the llama.cpp comparison for the go/no-go.

## M1 fused probe: why fusion lost, and the q4 bandwidth ceiling (2026-12-11)

`tools/cuda-prototype/m1_fused_probe.py` was rewritten to test two
hypotheses instead of reporting one fused number. Setup for everything
below: free Colab T4, TF32 off, Triton 3.8, K=4096, GROUP=32, weights
10.49 MB (8.39 MB packed + 2.10 MB scales); at ~320 GB/s peak the
weight-only floor for one matvec is 32.8 us. Baselines the new candidates
are measured against:

| Schedule | Time | Effective weight BW |
| :--- | ---: | ---: |
| q4 matvec, byte loads, BLOCK_K=1024 | 110.2 us | 95.2 GB/s |
| rmsnorm + q4 matvec, unfused (matvec at BLOCK_K=256) | 210.4 us | 49.9 GB/s |
| rmsnorm + q4 matvec, fused, norm recomputed per row | 364.9 us | 28.7 GB/s |
| multi-head attn decode, 32 heads, past 4096 | 484.5 us | 277 GB/s on KV |

Why fusion lost. The fused kernel is not a slower matvec, it is a matvec
plus 4096 copies of the norm. Each row program recomputes sum(x^2) over the
full 4096-wide activation: 4096 programs x 16 KB = 67.1 MB of activation
reads per pass, 6.4x the 10.5 MB of weights it exists to stream, and it
makes that pass twice (statistic, then normalized activation). Total
traffic is ~145 MB in 364.9 us, i.e. 396 GB/s aggregate - above the
320 GB/s DRAM peak, so the x reads are being served from L2 and the kernel
is bound by L2 bandwidth and issue rate, not by the weights. Fusion was
the right idea applied to the wrong body: it multiplied activation traffic
by 4096 instead of removing a 32 KB round-trip. Two secondary effects: the
norm reduction is a serial dependency (reduce, rsqrt, then the second
loop), so the passes do not overlap, and the second pass's activation
reads thrash L1 because the per-SM working set is concurrent programs
x 16 KB against a 64 KB L1. The comparison was also unfair to the unfused
form, which ran its matvec at BLOCK_K=256: against the 110.2 us matvec the
fused form is 3.3x slower, not 1.7x.

Why q4 sits at 95 GB/s. The byte-loaded kernel issues one uint8 load per
two columns at a `cols // 2` address, so every byte is fetched twice and
Triton cannot widen the access to a 32- or 128-bit load; the per-program
weight stream is also short (2 KB over 4 iterations), and 4096 one-row
programs each touch a separate 2 KB slice of W with no reuse across
programs. That is a load-issue and latency limit, not a DRAM limit:
95.2 GB/s is 30% of peak, 3.4x off the 32.8 us floor.

What the new candidates should achieve (hypotheses the probe now measures;
the manifest records the sweep and the gate outcome instead of assuming
either):

1. Word-loaded matvec. `packed.view(torch.int32)` makes each load carry 8
   nibbles in contiguous column order, so the access vectorizes and nibble
   extraction becomes register work; BLOCK_WORDS x num_warps is swept.
   Expected 1.8-2.5x over the byte form, i.e. 45-60 us = 175-235 GB/s. If
   it lands below ~150 GB/s the limiter is the one-row-per-program shape,
   not load width, and the next step is a row-blocked kernel (several rows
   per program) to lengthen the weight stream.
2. Two-launch fused candidate. A one-program kernel writes inv_rms into a
   scalar buffer; the matvec programs read it and form x * inv_rms * nw
   inline, so xn is never materialized. This removes the duplicated norm
   pass (activation traffic 2 x 67 MB -> 1 x 67 MB, now L2-resident) for
   one extra ~10 us launch, so it should land at the tuned matvec plus
   that launch: ~55-75 us if the word matvec hits 45-60 us. Against the
   210.4 us untuned unfused pair that is ~3x, but against a tuned unfused
   pair (matvec + ~25 us rmsnorm) only ~1.1-1.3x at the midpoint, because
   the structural saving is just the 32 KB xn round-trip and a cheaper
   norm launch. The real value is compositional: in a step-level program
   the producer op (residual add) can emit inv_rms, at which point both
   the extra launch and the xn materialization disappear.
3. The recompute variant stays as the control, now on the same word-loaded
   body so the comparison isolates the norm strategy. It should improve
   only by the word-load factor on its weight stream (~300-340 us), since
   its cost is dominated by the two activation passes, which word loads do
   not touch. If it improves much more than that, the traffic model above
   is wrong and the norm recompute is not the bottleneck.

One bound worth stating: even the two-launch form still reads 67 MB of
activations per matvec, 6.4x the weight bytes, and that traffic can only
come from L2. At an optimistic 1-2 TB/s of L2 bandwidth that alone is
34-67 us, comparable to or larger than the 33 us weight floor, so the
32.8 us floor is unreachable for a one-row-per-program matvec: the
practical ceiling is ~50-70 us, and only a kernel that shares the
activation across several rows (the N>1 GEMV shape) goes below it.

Attention: 484.5 us is 277 GB/s over 134 MB of KV, 87% of peak, so the
multi-head kernel is already bandwidth-saturated even though 32
head-programs do not fill 40 SMs - occupancy is not the limiter there. The
remaining attention win is fewer KV bytes (q4/int8 KV, paged layout), not
kernel tuning.

Gating: every schedule is checked against a float64 oracle (rel err
<= 1e-4) and a failed gate marks it `failed` in the manifest instead of
silently qualifying; the two-launch form is additionally gated against the
unfused pipeline (<= 1e-5).

Measured (T4, all gates pass against the float64 oracle): word-loaded
q4 matvec best 87.6 us = 119.7 GB/s (BLOCK_WORDS=128, num_warps=1),
1.24x over byte loads at BLOCK_K=1024 — below the 175-235 GB/s
expectation, so program shape (one row per program) is the next
limiter, as predicted. Unfused tuned pair (rmsnorm + word matvec)
87.3 us beats fused two-launch 120.7 us and fused recompute
159.0 us: at this shape fusion does not pay, because the matvec
programs re-read the activation row from L2 either way and the
norm round-trip is only 32 KB. Attention decode 486 us, 276 GB/s,
1.15x over eager. Evidence: `docs/fixtures/m1-fused-t4-manifest.json`.

## M1 row-blocked q4 matvec: design and expectation (2026-12-11)

Status: design expectation, not a measurement. The candidates are in
`tools/cuda-prototype/m1_fused_probe.py`; this subsection is replaced with
T4 numbers once the run lands. Everything below the design description is
prediction, to be checked against the manifest.

Why one row per program is the limiter. The word-loaded matvec measured
87.6 us = 119.7 GB/s, 1.24x over byte loads but far below the 175-235 GB/s
the load-width hypothesis predicted. Each of the 4096 programs streams only
2 KB of packed weights (512 int32 words) over 4-32 k-iterations and re-reads
the same 16 KB activation row from L2. Activation traffic is therefore
4096 x 16 KB = 67.1 MB per matvec, 6.4x the 10.5 MB of weights it exists to
stream; at an optimistic 1-2 TB/s of L2 bandwidth that alone is 34-67 us,
comparable to or larger than the 32.8 us weight floor. So the practical
ceiling for a one-row-per-program matvec is ~50-70 us, and the measured
87.6 us is consistent with sitting near that L2 roofline plus the latency of
many short weight streams. The limiter is program shape, not load width.

Design. A row-blocked program computes ROWS_PER_PROGRAM output rows
(2, 4, 8 or 16) in one launch. Per k-step the kernel loads the activation
tile once - [BLOCK_WORDS, 8] floats covering 8 x BLOCK_WORDS contiguous
columns - and broadcasts it across every row in the block; each row loads
its own packed-word tile [ROWS_PER_PROGRAM, BLOCK_WORDS] and its own
scales, and keeps its own accumulator, so the store is one vector of
ROWS_PER_PROGRAM outputs. Weight traffic is unchanged (every row has
distinct weights); activation traffic drops to 67.1/ROWS_PER_PROGRAM MB
(4.2 MB at 16), and the per-program weight stream grows by the same factor,
which is what fills the memory pipeline: 4096/R programs each streaming
R x 2 KB instead of 4096 programs streaming 2 KB. The sweep is
ROWS_PER_PROGRAM x BLOCK_WORDS x num_warps, pruned to tiles with at least
one word per lane (R x BLOCK_WORDS >= 32 x num_warps) and at most 32 fp32
elements per lane in the [R, BLOCK_WORDS, 8] tile, since that tile is the
register-pressure term that would otherwise spill. The best schedule is
gated against the same float64 oracle at rel err <= 1e-4; its per-row
reduction follows the same order as the one-row word kernel (nibbles, then
words), so the gate error should be comparable to that kernel's.

Expected bandwidth (weight bytes / time, the same effective-GB/s convention
as the rest of the probe; to be replaced by measurement):

| R | Activation L2 traffic | Expected time | Expected effective BW |
| ---: | ---: | ---: | ---: |
| 2 | 33.5 MB (~17-34 us of L2 time) | 75-85 us | 125-140 GB/s |
| 4 | 16.8 MB (~8-17 us) | 60-75 us | 140-175 GB/s |
| 8 | 8.4 MB (~4-8 us) | 45-60 us | 175-235 GB/s |
| 16 | 4.2 MB (~2-4 us) | 38-50 us | 210-275 GB/s |

The midpoint expectation is R=8-16 at 190-235 GB/s, i.e. 1.6-2.3x the
one-row kernel and 60-75% of the 320 GB/s peak. At R=16 the activation is
amortized enough that the kernel should approach the weight-only floor
(32.8 us = 320 GB/s); landing well above ~50 us would mean something other
than activation traffic is limiting. If the best row-blocked schedule lands
below ~140 GB/s, the limiter is not activation reuse but one of: the 32x
redundant scale fetches inside each [R, BLOCK_WORDS, 8] tile, register
pressure from that tile, or occupancy loss at R=16 (256 programs over 40
SMs). The next candidate in that case is a repacked scale layout (one scale
per column group instead of one per nibble) or a persistent program, not a
larger ROWS_PER_PROGRAM.

Manifest: the row-blocked result is reported as op `matvec_q4`, schedule
`triton-words-row-blocked`, with the full `row_sweep` beside it; every
sweep entry carries its own `rel_err` and `gate_pass`, so selection is
against measured effective bandwidth and a failed gate marks the candidate
`failed` exactly like the existing schedules. It is a
standalone matvec candidate: the existing rmsnorm+matvec results are left
untouched, and wiring the winning schedule into the two-launch pipeline is
the follow-up once the sweep has run.

Measured (T4, all gates pass): row blocking loses. Best row-blocked
candidate (ROWS_PER_PROGRAM=4, BLOCK_WORDS=128, num_warps=4) is
190.8 us = 55.0 GB/s, 0.51x vs the one-row word kernel in the same
run (97.1 us, 108.0 GB/s; run-to-run variance vs the earlier
87.6 us). Sharing the activation tile does not help because the
activation row already comes from L2; the cost is the larger
register tile and reduced program count. The expectation table
above is therefore falsified: program shape in the row direction is
not the limiter. Remaining candidates for the q4 gap: split-K,
persistent programs, or accepting ~110-120 GB/s in Triton and
measuring llama.cpp CUDA kernels for the go/no-go (llama-cpp-python
wheel install timed out in Colab twice; still open). Evidence:
`docs/fixtures/m1-row-t4-manifest.json`.
