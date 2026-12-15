# Cycle 2 evidence: per-shape kernel candidates

Status: implementation complete and offline-verified; T4 measurement pending.

This directory is the evidence slot for backlog #2 in
`docs/AUTONOMOUS_LOOP.md`: turning the kernel geometry of the two
weight-dominated decode ops into a bounded, gated, measured candidate set per
`(op, m, k)` bucket.

## What changed

- `tools/cuda-prototype/whole_model.cu`
  - `lev_dot_rows_u<R,U,F16SC,FULL>`, `dp4a_rows_ru<R,U,F16SC>`,
    `dp4a_gate_up_swiglu_quant_ru<R,U,F16SC>`; runtime dispatch over the 12
    `(R,U)` candidate ids.
  - `LevKernelSched` in `LevModelDesc`; the selected candidates are read by
    `lev_launch_session_ops` and baked into the captured decode graph.
  - `lev_q4_matvec_run` / `lev_q4_matvec_bench` and `lev_gate_up_run` /
    `lev_gate_up_bench` for the oracle, gate and CUDA-event timing.
- `tools/cuda-prototype/whole_model.py`
  - Candidate enumeration and hashing, bitwise/tolerance gate,
    baseline-safe selection, per-bucket qualification, schedule application,
    end-to-end kernel gate, manifest `lev-qualification-2`, CLI/env knobs,
    selftest.

## Candidate set

| op | R | U | NW | notes |
| :-- | :-- | :-- | :-- | :-- |
| `q4_matvec` | {2,4,8,16} | {1,2,4} | {4,8,16} | `R*U <= 16`; current baselines (4,1,2) and (8,1,8) included; 28 candidates/bucket |
| `q4_gate_up_swiglu` | {2,4,8,16} | {1,2,4} | `32/R` | one block owns one 32-row output group; 9 candidates |

U is a **load** unroll: the per-lane group order and accumulation order are
unchanged, so candidates are bit-identical to the current kernel by
construction. The device gate verifies it before timing.

## Reproduce

```bash
python3 tools/cuda-prototype/whole_model.py --selftest

# Fresh Colab T4 (qualifies kernels per (op,m,k), gates the selected schedule
# end-to-end, qualifies K, writes the manifest, then decodes):
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py

# Or on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Skip the kernel sweep (baseline kernels, cycle-1 K sweep only):
colab run --gpu T4 --timeout 0 \
  --env LEV_NO_KERNEL_QUALIFY=1 \
  tools/cuda-prototype/whole_model.py
```

The manifest is written to `/tmp/lev_whole_model_qualification.json` and
printed between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`. Copy it here as
`qualification.json`, fill in the measured fields in `issue-report.md`, and
file the issue.

Manifest shape (`lev-qualification-2`, abbreviated):

```json
{
  "schema": "lev-qualification-2",
  "device": {"name": "Tesla T4", "arch": "sm_75"},
  "model": {"sha256": "..."},
  "source": {"cuda_sha256": "..."},
  "kernel_set": {"sha256": "...", "spec": {"r": [2,4,8,16], "u": [1,2,4], "nw": [4,8,16]}},
  "kernels": {
    "buckets": [
      {
        "op": "q4_matvec", "site": "attn_output", "m": 1536, "k": 1536,
        "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 0.004},
        "candidates": [
          {"id": 3, "r": 4, "u": 1, "wpb": 2,
           "gate": {"pass": true, "bitwise": true, "max_abs": 0.0},
           "samples_ms": [0.004, 0.004, 0.004], "median_ms": 0.004}
        ],
        "selected": {"id": 3, "r": 4, "u": 1, "wpb": 2, "median_ms": 0.004}
      }
    ]
  },
  "kernel_end_to_end": {"pass": true, "tokens_match": true, "logits_max_abs": 0.0},
  "kernel_schedule_applied": true,
  "candidates": [{"k": 1, "tok_s": 187.2, "gate": {"pass": true}}],
  "selected": {"k": 8, "tok_s": 190.0, "kernels": {"attn_output": {"r": 4, "u": 1, "wpb": 2}}},
  "baseline": {"k": 1, "tok_s": 187.2},
  "rival": {"engine": "llama.cpp", "decode_tok_s": 137.7}
}
```

## Gate

- Per-bucket oracle: the current kernel on the same device buffers (same
  layer-0 weights, same deterministic synthetic quantized activations).
- Pass: bitwise-identical output buffers. Float outputs may instead pass a
  stated `1e-6` relative tolerance (recorded as `bitwise: false`); quantized
  and integer outputs require exact equality.
- End-to-end: the selected schedule must reproduce the current kernels'
  greedy token stream exactly and final logits within `1e-5`, or the run
  reverts to the baseline kernels and records the failure.
- A candidate that fails the gate is never timed as a win.

## Expected shape of the result

The manifest should show one table per `(op, m, k)` bucket: the current
baseline and every gate-passing candidate with its median us/launch. If the
current launch geometry is already at the bandwidth ceiling, most buckets stay
on the baseline and cycle 2 is a negative result; record it and move to
backlog #3. If a smaller R with more warps/block or a deeper load unroll wins
on Wo/Wdown or gate/up, the selected schedule should show a few percent
end-to-end decode gain over the cycle-1 187.2 tok/s baseline.
