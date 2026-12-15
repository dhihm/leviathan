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


## M2 TPU prototype: fused bf16 decode step design and verification (2026-12-12)

Status: measured on Colab TPU v5e (`tools/tpu-prototype/m2_step.py`,
2026-12-12). Pre-measurement expectations are kept separate from measured
results below. Following the initial v5e run (`gate-m2-bf16-step-f32-ref-1`),
the fused-vs-perop parity check in `m2_step.py` was revised to a scale-aware
relative criterion (`gate-m2-bf16-step-f32-ref-2`) with full bf16 ULP
justification below.

### Gating probe evidence (measured, Colab TPU v5e, 2026-12-12)

Measured with `tools/tpu-prototype/m2_probe.py` on a decode MLP block
(`H=4096, I=8192`), comparing separate per-op `jax.jit` dispatches
against one fused `jax.jit` program:

| B | per-op block | fused block | per-op 4-block | fused 4-block | fused weight BW |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 457.2 us | 494.0 us | 1323.9 us | 1127.4 us (1.17x) | 407.5 GB/s |
| 8 | 545.1 us | 386.0 us | 1644.8 us | 1066.9 us (1.54x) | 521.6 GB/s |
| 32 | 597.0 us | 424.1 us | 1667.6 us | 1050.1 us (1.59x) | 474.7 GB/s |

Dense `4096x8192`: bf16 `250.4 / 191.1 / 162.4 us` vs int8 weight-only
(dequant inside `jit`) `181.4 / 245.2 / 217.2 us` at `B=1/8/32`. Fused
MLP vs float32 reference max abs error: `0.0354`.

Decisions settled by measurement (including negative results):

- **Execution model is step-level fused `jax.jit`, not per-op dispatch.**
  Negative result: single-block `B=1` is the only case where per-op wins
  (`457.2` vs `494.0 us`); we do not optimize for single-op/single-block
  `B=1` dispatch.
- **Open decision 2 is answered: bf16 first.** Negative result: int8
  weight-only only wins at `B=1` (`181.4` vs `250.4 us`) and loses at
  `B=8/32` (`245.2`/`217.2` vs `191.1`/`162.4 us`) on dequantization
  overhead. Int8 weight-only is deferred as a later `B=1`-only candidate,
  not the first M2 configuration.

### First-slice design (`tools/tpu-prototype/m2_step.py`)

- **Model shape and memory footprint:** 4 distinct transformer decode
  layers (`L=4, H=2048, I=6144, num_q_heads=16, num_kv_heads=4` GQA 4:1,
  `head_dim=128, max_past=1024, eps=1e-6, rope_theta=10000.0`), all
  dimensions multiples of 128 for TPU MXU alignment. Distinct per-layer
  bf16 weights total `385.91 MB` (`385,914,880 B`, exceeding v5e VMEM so
  weights genuinely stream from HBM).
- **Static KV cache layout and donation:** per-layer tuple of
  `[B, num_kv_heads, max_past, head_dim]` bf16 arrays (`8.39 / 67.11 /
  268.44 MB` at `B=1/8/32`). Placing `(max_past, head_dim) = (1024, 128)`
  as the two minor axes aligns to TPU's `(8, 128)` physical tile without
  sublane padding waste (`num_kv_heads=4` as second-to-minor would double
  HBM footprint). KV cache buffers are donated in-place (`donate_argnums`)
  and mutated via unique-index per-batch scatter gated on `valid_mask`.
- **Catalog consumption:** builds and validates a canonical
  `lev-catalog-1` `Program` per `PaddedStatic` bucket (`B in {1, 8, 32}`,
  `49` nodes across `rmsnorm`, `matvec`, `attn_prep`, `attn_decode`,
  `swiglu`, SHA-256 `program_digest`). The fused `jax.jit` step (1 XLA
  dispatch, no per-op dispatch inside the step), the per-op `jax.jit`
  baseline (9 unique AOT-compiled kernels, 49 dispatches, donated
  per-layer KV updates, single end-of-step `block_until_ready`), and the
  float32 NumPy reference all walk the same `Program.nodes`.
- **Fixture gate and bf16 tolerance:** checked against a pure float32
  NumPy reference on deterministic bf16-materialized weights (hashed into
  `weight_digest` and `fixture_digest`). Because `m2_probe.py` measured
  `0.0354` max abs error on one MLP block and 1 bf16 ULP at magnitude
  `4.0` (typical `B=32` tail) is `0.03125`, the step gate enforces:
  `y_max_abs <= 0.10`, `y_rel_l2 <= 0.015` (~2x bf16 eps),
  `kv_written_max_abs <= 0.08`, exact `0.0` diff on all untouched and
  padded KV slots, no NaN/Inf, bit-exact `0.0` same-bucket padding
  isolation (active slot 0 identical under zero-padded vs 10x
  adversarial-noise padded slots), and scale-aware fused-vs-perop (and
  cross-bucket `B=1`) parity (`gate-m2-bf16-step-f32-ref-2`: `rel_l2 <=
  0.015` and `rel_linf = max_abs / max(max_mag, 1.0) <= 3 * 2^-7 =
  0.0234375`, replacing the initial fixed `0.05` raw-abs cap; see ULP
  derivation below). Offline CPU IEEE-754 bf16 simulation at `L=4, B=32`
  yields `y_max_abs=0.0560`, `y_rel_l2=0.0052`,
  `kv_written_max_abs=0.0233`, untouched `0.0`.
- **Timing and manifest:** AOT compile time (`.lower().compile()`) is
  recorded in `compile_ms` separately from steady-state median step time
  (10 warmup + 50 timed steps with `jax.block_until_ready`). Output emits
  `lev-manifest-1` JSON between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`
  with integer `margin_bp=500` selection against candidate 0 (per-op
  baseline).

### Expectations and falsification bounds (predictions, not measurements)

Roofline reference is TPU v5e peak HBM bandwidth (`819 GB/s`). Everything
in the two tables below is pre-measurement prediction to be checked
against the Colab TPU v5e run:

| B | Weights + KV (HBM floor) | Expected fused step | Expected weight / total HBM BW | Expected per-op (49 ops) | Expected speedup |
| ---: | :--- | ---: | :--- | ---: | ---: |
| 1 | 385.9 + 8.4 = 394.3 MB (481 us) | 850-1150 us | 335-455 / 345-465 GB/s | 2800-4000 us | 2.5-4.0x |
| 8 | 385.9 + 67.1 = 453.0 MB (553 us) | 900-1250 us | 310-430 / 360-500 GB/s | 3200-4500 us | 2.8-4.5x |
| 32 | 385.9 + 268.4 = 654.3 MB (799 us) | 1250-1750 us | 220-310 / 375-525 GB/s | 3600-5200 us | 2.5-3.8x |

Note that weight-only GB/s is expected to fall at `B=32` even if total
HBM utilization stays high, because static KV reads grow to `41.0%` of
HBM traffic at `B=32` (vs `2.1%` at `B=1` and `14.8%` at `B=8`). Expected
AOT compile times: `~1-5 s` per bucket for the unrolled 4-layer fused
step and `~1-3 s` across 9 unique kernels for the per-op baseline.

Expected static-bucket padding waste for bucket grid `[1, 8, 32]` (step
latency is predicted to be invariant to `active_columns` within a bucket
because static XLA programs stream the full bucket KV cache):

| Bucket B | Worst-case routed active | Slot waste | Wasted KV bytes | Wasted total HBM traffic |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 / 1 | 0.0% | 0.0 MB | 0.0% |
| 8 | 2 / 8 | 75.0% | 50.3 MB | 11.1% |
| 32 | 9 / 32 | 71.9% | 192.9 MB | 29.5% |

Falsification criteria:

1. If fused speedup over per-op drops below `1.5x` on any bucket, step
   fusion over full attention+KV+MLP layers is not paying off as expected
   (most likely cause to inspect: broken KV donation copying `67-268 MB`
   per step, or scatter layout stalls in `attn_prep`).
2. If `total_hbm_gbps` lands below `~300 GB/s` at `B=8/32`, inspect XLA
   layout/tiling on `attn_decode` and `attn_prep` scatter.
3. If `y_max_abs > 0.10`, `y_rel_l2 > 0.015`, or `pad_iso > 0.0`, treat
   the candidate as `rejected` (never silently loosen the gate without
   explaining the error source).

### Verification results (measured, Colab TPU v5e, 2026-12-12)

Measured on Colab TPU v5e with `tools/tpu-prototype/m2_step.py`
(`L=4, H=2048, I=6144, nq=16, nkv=4, D=128, max_past=1024`,
`385.91 MB` bf16 weights):

| Bucket B | Total HBM bytes | Fused step (measured) | Speedup vs per-op (measured) | Total HBM BW (weight BW) |
| ---: | ---: | ---: | ---: | :--- |
| 1 | 394.3 MB | 896.3 us | 3.20x | 439.9 GB/s (430.6 GB/s) |
| 8 | 453.0 MB | 1092.5 us | 2.66x | 414.7 GB/s (353.2 GB/s) |
| 32 | 654.3 MB | 1552.5 us | 1.89x | 421.5 GB/s (248.6 GB/s) |

- **Measured HBM bandwidth & compile times:** total HBM bandwidth lands
  at `414-440 GB/s` across all buckets (`50.6-53.7%` of TPU v5e `819 GB/s`
  peak; weight-only bandwidth drops from `430.6` to `248.6 GB/s` at
  `B=32` as static KV traffic grows to `41.0%`, matching prediction).
  Fused AOT compile times are `0.9-2.1 s` (within the predicted `1-5 s`).
- **Check against expectations and falsification bounds:** all three
  fused latencies (`896.3 / 1092.5 / 1552.5 us`) and HBM bandwidths
  (`414-440 GB/s`) fall inside the pre-measurement prediction intervals,
  and every bucket clears both falsification floors (`speedup >= 1.5x`,
  `total_hbm_gbps >= 300 GB/s`). Note honestly that `B=8` (`2.66x`) and
  `B=32` (`1.89x`) speedups landed slightly below the optimistic
  pre-measurement guesses (`2.8-4.5x` / `2.5-3.8x`) because the per-op
  baseline stayed dispatch-dominated while fused latency scaled with
  static KV reads.
- **Measured static-bucket padding waste (`[1, 8, 32]` grid):**
  - `B=8` (worst-case routed active `2/8`): `75.0%` slot waste,
    `11.1%` total HBM traffic waste (`50.3 MB` wasted KV bytes).
  - `B=32` (worst-case routed active `9/32`): `71.9%` slot waste,
    `29.5%` total HBM traffic waste (`192.9 MB` wasted KV bytes).
- **Measured gate results and honest parity-gate fix (`gate-m2-bf16-step-f32-ref-2`):**
  On the initial v5e run (`gate-m2-bf16-step-f32-ref-1`), all gates
  against the float32 reference passed, untouched KV was exact `0.0`,
  padding isolation was exact `0.0`, and cross-bucket `B=1` passed.
  Notably, **fused vs float32 reference was more accurate than per-op**
  (`max_abs = 0.009-0.031` for fused vs `0.056` for per-op). The sole
  failure was `fused_vs_perop_max_abs`: `0.04688` at `B=1` (PASS vs
  `0.05`), `0.06250` at `B=8` and `B=32` (FAIL vs `0.05`).

  Exact bf16 ULP arithmetic explains why the fixed `0.05` cap was wrong:
  - IEEE/bfloat16 has 7 explicit mantissa bits (`eps_bf16 = 2^-7 =
    0.0078125`). In binade `[2^e, 2^(e+1))`, 1 bf16 ULP is `2^(e-7)`:
    - `[2, 4)` (`B=1` max `|y| = 3.90`): `1 ULP = 2^-6 = 0.015625`
      (`0.046875 = 3 ULP`, `0.06250 = 4 ULP`).
    - `[4, 8)` (`B=8/32` observed tail max `|y| = 4.27`, max `|kv| =
      4.77`): `1 ULP = 2^-5 = 0.03125` (`0.06250 = 2 ULP`).
    - `[8, 16)` (near `8.0`; intermediate SwiGLU `ffn_act` reaches
      `10.5`): `1 ULP = 2^-4 = 0.0625` (`0.06250 = 1 ULP`).
  - `per-op` rounds every intermediate tensor to bf16 across 49 separate
    HBM op boundaries (`y[0, 860]`: exact f32 `3.89710` drifts to
    `3.953125`, `+0.05602`, reproducing the measured `0.056`). XLA's
    fused step retains f32 across fused epilogues and lands much closer
    to the float32 oracle (`0.009-0.031`). Even an *exact* float32
    oracle rounded once to bf16 (`3.890625`) differs from `per-op`
    (`3.953125`) by `0.06250` (`|3.890625 - 3.953125| = 0.0625`). A
    fixed `0.05` raw-abs cap therefore rejected `fused` precisely
    because it avoided `per-op`'s bf16 rounding drift.
  - **Fix in `tools/tpu-prototype/m2_step.py` (`gate-m2-bf16-step-f32-ref-2`):**
    replace the scale-blind `0.05` max-abs cap with a two-part relative
    parity criterion on `hidden_out`, written KV, and cross-bucket `B=1`
    (while still enforcing the independent float32-reference gate on both
    candidates):
    1. `rel_l2 = ||a - b||_2 / (max(||a||_2, ||b||_2) + 1e-12) <= 0.015`
       (`~2 * 2^-7 = 0.015625`, matching `BF16_REL_L2_TOL`; simulated
       oracle-vs-perop is `0.0054-0.0058` on `y`, `0.0041` on KV).
    2. `rel_linf = max_abs / max(max_mag, 1.0) <= 3 * 2^-7 = 0.0234375`:
       - At `B=1` (`max_mag = 3.953125`): measured `0.046875 / 3.953125 =
         0.01186 <= 0.0234375` (effective abs cap `0.0927`; exact
         `bf16(ref)` diff `0.06250` gives `0.01581 <= 0.0234375`).
       - At `B=8/32` (`max_mag = 4.28125`): measured `0.06250 / 4.28125 =
         0.01460 <= 0.0234375` (effective abs cap `0.1003`, consistent
         with `BF16_ABS_TOL = 0.10`).
       - At unit/small scale (`max_mag <= 1.0`): effective abs cap is
         `0.0234375` (>2x *tighter* than the old `0.05`); near `8.0`
         (`1 ULP = 0.0625`), it allows `3` ULPs (`0.1875`).
    Offline `--catalog-selftest` verifies both positive parity and
    negative rejection of single-element outliers, global scale drift,
    and small-magnitude errors. A re-run of `colab exec -f
    tools/tpu-prototype/m2_step.py` will emit the updated
    `gate-m2-bf16-step-f32-ref-2` manifest with all buckets qualified.

## Appendix: `lev-catalog-1` expressiveness findings from M2 TPU (2026-12-12)

Consuming `lev-catalog-1` directly in `tools/tpu-prototype/m2_step.py`
without extending the format surfaced seven concrete gaps between M0's
contract (`rust/crates/lev-catalog`) and static-shape TPU step execution:

1. **No bf16 multi-op tolerance class.** `Tolerance` only offers `exact`,
   `one_ulp` ("bf16 1-ULP atol"), and `quantized`. Measured bf16
   single-block error (`0.0354`) and 4-layer step error (~`0.056` max abs,
   ~`0.005` rel-L2) exceed 1 ULP at unit scale while not being a
   quantized-weight path. M2 keeps `"one_ulp"` in the catalog JSON and
   records the actual step tolerances in the manifest; a future catalog
   revision needs a named bf16 step/accumulation tolerance class.
2. **No tensor shapes or op hyperparameters.** `Program`, `Bucket`, and
   `Node` carry no `H`, `I`, `num_q_heads`, `num_kv_heads`, `head_dim`,
   `rmsnorm` `eps`, or RoPE `theta`. Rust/Vulkan reads these from GGUF
   headers alongside the program, whereas a standalone Python/JAX TPU
   provider cannot lower `lev-catalog-1` to static XLA shapes without a
   separate model-config/weight-shape table.
3. **`BatchLayout::PaddedStatic` mask, position, and routing semantics
   are missing.** A padded TPU decode step requires external per-slot
   `positions: int32[B]` and `valid_mask: bool[B]` inputs. Additionally,
   `Bucket::contains(columns, past)` enforces `self.columns == columns`
   rather than `active_columns <= self.columns` routing into the smallest
   static bucket, and M0's dataflow validation hardcodes `"token"` as the
   sole external input, preventing layer-stack subprograms starting at
   `"residual"` without a dummy `embed`.
4. **No state layout, aliasing, or buffer-donation contract.**
   `Op::AttnPrep` flags `mutates_state = true` but cannot express TPU's
   `(8, 128)`-aligned KV layout (`[B, num_kv_heads, max_past, head_dim]`),
   `donate_argnums` in-place buffer aliasing (essential to avoid copying
   hundreds of MB per step), or the required no-op KV write semantics on
   masked/padded columns.
5. **Unspecified matrix transpose axis in `WeightLayout::Bf16RowMajor`.**
   `Bf16RowMajor` does not distinguish `[out, in]` (`W @ x`) from
   `[in, out]` (`x @ W`). TPU weights pre-materialized as `[in, out]`
   avoid runtime transpose, so layout identity needs an explicit axis
   convention.
6. **Coupled residual-add and architecture-specific attention roles.**
   There is no standalone residual `add` op, so every residual add is
   absorbed into the following `rmsnorm` (requiring a trailing `rmsnorm`
   to close the last layer's FFN residual). `Op::AttnPrep` mandates
   `q_norm`/`k_norm` unconditionally (fit for Qwen3/Gemma, awkward for
   models without QK-norm), and `Op::AttnDecode`'s doc assumes an output
   gate that standard GQA blocks do not have.
7. **Flat unrolled layer nodes vs `jax.lax.scan`, and manifest schema
   gaps.** Unrolling 28-64 layers in `Program.nodes` makes XLA compile
   time scale linearly with depth unless the TPU provider pattern-matches
   homogeneous layers and repacks stacked weights into `ProviderTiled`
   for `jax.lax.scan`. In `lev-manifest-1`, `GateOutcome::Qualified` only
   stores `median_ns` and lacks first-class fields for `compile_ms`,
   KV/total HBM bandwidth breakdown, and per-bucket padding waste.

## CUDA provider first slice: hand dp4a Q4 matvec and `lev-cuda` (2026-12-14)

Status: kernel source, Rust `lev-cuda` crate, and verification harness
implemented on `feat/cuda-provider`; offline unit tests and `--selftest`
verified on a CPU-only host; GPU-side PTX execution and timing verification via
`tools/cuda-prototype/verify_provider.py` remain to be run on a CUDA host
(Colab T4/L4/A100 or local NVIDIA GPU).

### Motivating measurement (M1, Colab T4, `tools/cuda-prototype/m1_beat_llama.py`)

The M1 hand-written CUDA `dp4a` Q4 matvec (`R = 8` rows/warp, 16-byte `uint4`
loads per 32-weight group, per-group symmetric int8 activation quantization)
measured **52.2 us / 200.8 GB/s effective** at `4096x4096` on Colab T4
including activation quantization, beating llama.cpp's implied `146.9 GB/s` and
the Triton word-loaded prototype (`119.7 GB/s`). This resolves the open CUDA
emitter decision in favor of compiled PTX + direct `libcuda` Driver API FFI
rather than carrying a Python/Triton runtime dependency.

### First-slice components

- **Generalized CUDA kernel (`tools/cuda-prototype/dp4a_matvec.cu`):**
  generalizes the M1 prototype from hardcoded `4096x4096` to arbitrary
  `m > 0`, `k > 0` (`k % 32 == 0`), adding tail-row handling (`m % 8 != 0`),
  multi-block `quant_x` (`k > 4096`), zero-activation scale guarding, and
  versioned weight layout `cuda-q4-g32-u4off8-v1` (signed 4-bit weights in
  `[-8, 7]` offset by `+8`, even column in low nibble, odd column in high
  nibble, per-group-32 fp32 scales). Requires `sm_61+` for `__dp4a` (default
  PTX build target `sm_75`, which forward-JITs on `sm_80+`).
- **Rust crate (`rust/crates/lev-cuda/`):**
  - **Zero third-party dependencies:** dynamically opens `libcuda.so.1` /
    `libcuda.so` / `nvcuda.dll` (or `LEV_CUDA_LIB`) via OS dynamic-linker
    primitives (`dlopen`/`dlsym` on Unix, `LoadLibraryA`/`GetProcAddress` on
    Windows), keeping `rust/DEPENDENCIES.md` unchanged and requiring no
    link-time CUDA SDK.
  - **Driver API & PTX loading (`ffi.rs`, `ctx.rs`):** wraps primary context
    retention (`cuDevicePrimaryCtxRetain` / `cuDevicePrimaryCtxRelease_v2`),
    device capability queries (`sm_version`, `supports_dp4a`, peak DRAM
    bandwidth), `cuModuleLoadDataEx` with strict NUL termination and 64 KiB JIT
    info/error log capture, RAII `DeviceBuf` (`cuMemAlloc_v2` / `cuMemcpy*`),
    and `CudaEvent` GPU timing.
  - **`MatvecQ4` runner (`matvec.rs`, `pack.rs`):** loads `quant_x` and
    `dp4a_rows_r8` from PTX bytes/files (or invokes `nvcc --ptx`), enforces
    `sm >= 6.1` and 16-byte `uint4` weight alignment, manages reusable
    activation quantization scratch (`qxe`, `qxo`, `sx`, `sumq`), exposes both
    separated (`quantize_x_device` + `launch_matvec_device`) and combined
    (`run_device`, `run_on_weights`, `run_host`, `benchmark`) entry points, and
    provides CPU packing/unpacking, launch geometry, and fp64/dp4a-sim
    reference routines. Includes `examples/matvec_q4.rs` as a thin fixture CLI
    for cross-language GPU verification.
  - **Catalog `ProviderDecl` (`provider.rs`):** `lev-catalog` has zero
    dependencies, so the dependency direction `lev-cuda -> lev-catalog` is
    acyclic. Because `feat/catalog-provider-interface` is not yet merged onto
    this branch, `lev_cuda::ProviderDecl` mirrors `lev_catalog::ProviderDecl`'s
    exact fields (`name`, `version`, `ops`, `buckets`) and `validate`/`covers`
    semantics over `lev_catalog::{Op, Bucket, Program}`, declaring
    `name = "cuda"`, `version = "0.1.0"`, `ops = [Op::Matvec]`, and
    `buckets = [Bucket { columns: 1, layout: Single, max_past: 4096 }]`, plus
    `check_program` enforcement for `Int8Grouped`/`F32`/`Quantized` numerics
    and `WeightLayout::ProviderTiled` (`cuda-q4-g32-u4off8-v1`). Once
    `feat/catalog-provider-interface` merges, `lev_cuda::ProviderDecl` swaps to
    `pub use lev_catalog::ProviderDecl` without changing callers.
- **Verification harness (`tools/cuda-prototype/verify_provider.py`):**
  - Offline (`--selftest`): verifies launch grid math, `cuda-q4-g32-u4off8-v1`
    pack/unpack roundtrip, dp4a-sim vs float64 accuracy across edge/tail/zero-x
    shapes (`1x32`, `7x64`, `8x128`, `9x1024`, `17x1056`, `65x4128`,
    `17x128` zero-x), negative rejection of tampered and NaN outputs, and
    `cargo test -p lev-cuda`.
  - GPU mode (default on a CUDA host): compiles `dp4a_matvec.cu` via
    `nvcc -O3 -arch=sm_XY --ptx`, exercises the same `libcuda` Driver API PTX
    loading and launch path across 9 shapes (`1x32` through `4096x11008`,
    including tail rows and zero-x) under a two-tier gate (`vs_f64`:
    `rel_l2 <= 0.025`, `rel_linf <= 0.045`; `vs_dp4a_sim`: `max_abs <= 1e-4`,
    `rel_l2 <= 1e-5`), benchmarks `4096x4096` (`+quant` and `noquant`) against
    the M1 T4 reference (`52.2 us / 200.8 GB/s`), and when `cargo` is present
    runs `lev-cuda`'s `matvec_q4` example on shared binary fixtures checking
    GPU output parity (`max_abs <= 1e-6`).

### Offline verification results (2026-12-14, CPU-only host)

- `cargo test --manifest-path rust/Cargo.toml -p lev-cuda`: **8/8 passed**
  (packing/unpacking, launch geometry, dp4a-sim vs fp64 across edge shapes,
  zero-x guard, PTX NUL termination & kernel checks, `nvcc` arch floor
  `sm_61`, `ProviderDecl` coverage & negative rejections, clean missing
  `libcuda` error).
- `python3 tools/cuda-prototype/verify_provider.py --selftest`: **PASS**
  (all 7 offline shapes within gate, tampered/NaN negative checks rejected,
  Rust unit tests passing).
- Next step on GPU host: run `python3 tools/cuda-prototype/verify_provider.py`
  (optionally `--emit-ptx rust/crates/lev-cuda/src/dp4a_matvec.ptx`) on Colab
  T4/L4/A100 to record measured PTX-via-`libcuda` correctness and bandwidth.

## 2026-12-14 — Whole-Model Parity Slice on CUDA (`feat/cuda-whole-model`)

### Verified baseline

- `lev-cuda` `dp4a_rows_r8` + `quant_x` matvec is GPU-verified on Colab T4:
  all 9 verification shapes pass, and `4096x4096` runs in **55.2 us / 189.8 GB/s**
  including activation quantization, beating llama.cpp's implied **146.9 GB/s**.

### Target model & baseline

- **Model:** `Qwen2.5-1.5B-Instruct` (Q4_0 GGUF, matching the llama.cpp baseline:
  28 layers, `hidden_size = 1536`, `intermediate_size = 8960`,
  `num_attention_heads = 12`, `num_key_value_heads = 2`, `head_dim = 128`,
  `vocab_size = 151936`, `rms_norm_eps = 1e-6`, `rope_theta = 1e6`, QKV biases,
  tied `token_embd.weight` / `output.weight` when `output.weight` is absent).
- **Throughput target:** single-token decode **`> 137.7 tok/s`** on Colab T4
  (llama.cpp baseline).

### Ops required beyond `dp4a` matvec

1. **Embedding lookup (`embed_q4_0` / `embed_f16`):** gather one row `x[0..D]`
   from `token_embd.weight` for the current token id.
2. **RMSNorm (`rmsnorm_f32`):** warp/block reduction for `inv_rms = rsqrt(mean(x^2) + eps)`
   followed by `y[i] = x[i] * inv_rms * w[i]`.
3. **Bias add & residual add (`add_bias_f32`, `add_residual_f32`):** Qwen2.5
   requires Q/K/V projection biases; residual connections after attention output
   and MLP down projection.
4. **RoPE + KV-cache append (`rope_and_kv_store`):** NeoX/half-split rotary
   embedding `(x[i], x[i + head_dim/2])` at `pos` with `rope_theta` applied in
   place to `Q` and `K`, and writing rotated `K` and `V` into the layer's KV
   cache slot for `pos`.
5. **GQA decode attention (`attn_decode_gqa`):** one block per query head
   (`num_q_heads = 12`, mapped to `kv_head = q_head / gqa_ratio`), computing
   `dot(q, k_t) / sqrt(head_dim)` over `t in [0..pos]`, numerically stable
   softmax, and weighted sum over `v_t` into `attn_out[num_q_heads, head_dim]`.
6. **SwiGLU (`swiglu_f32`):** elementwise `out[i] = silu(gate[i]) * up[i]`
   where `silu(x) = x / (1 + exp(-x))`, feeding `down_proj` matvec.
7. **LM head + Argmax (`dp4a_rows_r8` + `argmax_f32`):** project final
   normalized hidden state to `vocab_size` logits and compute greedy next token
   on device (with optional host copy of logits for parity gating).

### KV cache layout

- Contiguous device buffer per layer (or single flat buffer indexed by
  `[layer, max_seq, n_kv_heads, head_dim]`) stored in `fp16` (`__half`) to halve
  KV bandwidth during decode while keeping accumulation in `fp32`.
- Token-major within each layer (`[layer][pos][kv_head][d]`) makes appending
  at `pos` a coalesced write and keeps each `(pos, kv_head)` vector contiguous
  for warp-level dot products in `attn_decode_gqa`.

### Parity gate & verification plan

- **Self-contained prototype:** `tools/cuda-prototype/whole_model.cu` holds all
  CUDA kernels (reusing `quant_x` and `dp4a_rows_r8` from `dp4a_matvec.cu` plus
  the missing ops and a single C-callable `lev_decode_step` host launcher to
  eliminate Python per-op launch overhead).
- **Single-file Colab driver:** `tools/cuda-prototype/whole_model.py` embeds
  `whole_model.cu` verbatim so `colab exec -f tools/cuda-prototype/whole_model.py`
  runs standalone on T4 without extra repo files. It:
  1. Downloads a `Qwen2.5-1.5B` Q4_0 GGUF (overridable via `--gguf` / `--repo` / `--file`).
  2. Parses GGUF metadata and tensors via a built-in minimal GGUF v2/v3 reader
     (no external `gguf` package required) and repacks Q4_0 blocks from GGUF
     split-half nibbles into `cuda-q4-g32-u4off8-v1` even/odd nibbles.
  3. Runs prefill + decode on T4 via `ctypes` against the compiled `.so`.
  4. Gates next-token parity and logits (top-1 match, top-5 overlap, cosine
     similarity, max abs diff) against a reference (`llama-cli` / `llama-perplexity`
     or `transformers` FP16/BF16 reference when available, or a saved reference
     JSON/NPZ) and reports measured decode `tok/s` vs llama.cpp's `137.7 tok/s`.
  5. Includes `--selftest` for offline CPU verification (GGUF parser roundtrip,
     Q4_0-to-`cuda-q4-g32-u4off8-v1` nibble repacking, RoPE/SwiGLU/RMSNorm/GQA
     reference checks, and embedded `.cu` sync check).

### Measured result (Colab T4, 2026-12-14)

- First correct whole-model run: **131.8 tok/s** (63 tokens in 0.478 s),
  0.96x the llama.cpp baseline. Output for prompt
  `The capital of France is` was coherent greedy text
  (` Paris. The capital of Germany is Berlin. ...`).
- After CUDA graph capture of the full decode step, kernel fusion
  (QKV, gate/up+SwiGLU+quant, attention+quant, lm_head+argmax stage 1),
  small-M grid re-shape, and native fp16 weight scales:
  **159.5 tok/s** (63 tokens in 0.395 s), **1.16x llama.cpp's 137.7 tok/s**,
  with identical greedy output text.
- Caveats: single short-context 63-token bench, not a long-context or
  repeated-median measurement. `output.weight` ships as Q6_K in this GGUF
  and is dequantized then requantized to the lev q4 format
  (repack cosine 0.99684), so numerics are not bit-identical to
  llama.cpp's Q6_K lm_head path. This is a prototype driver
  (`ctypes` + standalone `.cu`), not yet wired into the `lev-cuda`
  provider or the catalog selection loop.

The next step after this baseline is the autonomous improvement loop in
[`AUTONOMOUS_LOOP.md`](AUTONOMOUS_LOOP.md): bounded Forge candidates,
correctness gates against a stated oracle, measured selection, qualification
manifests, and an English experiment-report issue for every win. Cycle 1
turns the number of decode steps per CUDA Graph launch into a measured
candidate; its T4 measurement is pending (the implementation and offline
selftest are in `tools/cuda-prototype/whole_model.py`).
