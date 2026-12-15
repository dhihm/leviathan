# Cycle 1 evidence: multi-token CUDA graph qualification

Status: implementation complete and offline-verified; T4 measurement pending.

This directory is the evidence slot for backlog #1 in
`docs/AUTONOMOUS_LOOP.md`: turning the number of decode steps per CUDA Graph
launch (K) into a bounded, gated, measured candidate.

## What changed

- `tools/cuda-prototype/whole_model.cu`: `LEV_MAX_STEPS`, per-step
  `{token, pos}` and argmax slots, `advance_step_params`,
  `lev_session_create_k`, `lev_session_step_k`, K-step graph capture.
- `tools/cuda-prototype/whole_model.py`: ctypes bindings, `create_session`,
  `step_k`, `prefill`, `run_decode_k`, `qualify_steps`, `select_k`,
  `build_manifest`, `manifest_identity_matches`, CLI/env knobs, selftest.

## Reproduce

```bash
python3 tools/cuda-prototype/whole_model.py --selftest

# Fresh Colab T4 (auto-qualifies K in {1,2,4,8}, writes the manifest, then
# runs the selected K):
colab run --gpu T4 --timeout 0 tools/cuda-prototype/whole_model.py

# Or on an existing session:
colab exec --timeout 0 -f tools/cuda-prototype/whole_model.py

# Force a candidate without qualification:
colab run --gpu T4 --timeout 0 \
  --env LEV_NO_QUALIFY=1 --env LEV_STEPS=8 \
  tools/cuda-prototype/whole_model.py
```

The manifest is written to `/tmp/lev_whole_model_qualification.json` and
printed between `MANIFEST_JSON_BEGIN` / `MANIFEST_JSON_END`. Copy it here as
`qualification.json`, fill in the measured fields in `issue-report.md`, and
file the issue.

Manifest shape (`lev-qualification-1`, abbreviated):

```json
{
  "schema": "lev-qualification-1",
  "device": {"name": "Tesla T4", "arch": "sm_75"},
  "model": {"file": "...", "bytes": 1066000000, "sha256": "..."},
  "source": {"cuda_sha256": "..."},
  "bucket": {"name": "short-context", "context_tokens_max": 128},
  "candidates": [
    {"k": 1, "calls": 64, "tokens": 64, "samples_s": [0.40, 0.40, 0.40],
     "median_s": 0.40, "tok_s": 160.0,
     "gate": {"pass": true, "tokens_match": true, "logits_max_abs": 0.0}}
  ],
  "selected": {"k": 8, "tok_s": 190.0, "median_s": 0.33},
  "baseline": {"k": 1, "tok_s": 160.0},
  "rival": {"engine": "llama.cpp", "decode_tok_s": 137.7}
}
```

## Gate

- Oracle: the K=1 schedule on the same prompt and the same GGUF.
- Pass: exact greedy token stream for all timed tokens and final logits
  `max abs <= 1e-5`.
- Any K>1 candidate that fails the gate is rejected and never timed as a win.

## Expected shape of the result

The manifest should show a monotone or saturating tok/s curve over
K = 1, 2, 4, 8. If K=1 is already host-overhead-free, the curve is flat and
cycle 1 is a negative result; record it and move to backlog #2.
