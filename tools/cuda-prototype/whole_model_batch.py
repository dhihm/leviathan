"""Batched-decode qualification helpers (cycle 3) for whole_model.py.

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. whole_model.py imports this module in repository mode; in
standalone single-file mode it fetches this file and executes it in its own
namespace, so the host names (``prefill``, ``run_decode_k``,
``decode_token_pieces``, ``LEV_MAX_STEPS``) resolve directly from globals().
"""

from __future__ import annotations

import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _env_ints(name: str, default: str) -> Tuple[int, ...]:
    raw = os.environ.get(name, default)
    return tuple(int(x) for x in raw.split(",") if x.strip())


# Cycle 3 bounded batch candidates (AUTONOMOUS_LOOP backlog #3). One batched
# weight pass serves B sequences; B=1 is the batch-path baseline and the
# reference for the per-sequence token gate is the single-sequence session.
B_CANDIDATES = _env_ints("LEV_B_CANDIDATES", "1,2,4,8")
LEV_MAX_BATCH = 8

# Host names defined in whole_model.py. In repository mode this module is
# imported by whole_model.py, so they are resolved lazily to avoid a circular
# import; in standalone mode this file is exec'd into whole_model's globals and
# the names are already present.
_HOST_NAMES = ("prefill", "run_decode_k", "decode_token_pieces", "LEV_MAX_STEPS")


def _host() -> Dict[str, Any]:
    """Return the host-module callables/constants used by the helpers below."""
    g = globals()
    host = {name: g[name] for name in _HOST_NAMES if name in g}
    missing = [name for name in _HOST_NAMES if name not in host]
    if missing:
        import sys

        main = sys.modules.get("__main__")
        if main is not None and all(hasattr(main, name) for name in missing):
            # whole_model.py is running as __main__: reuse its objects instead
            # of importing a second copy of the module.
            for name in missing:
                host[name] = getattr(main, name)
        else:
            import whole_model  # deferred: fully loaded by call time

            for name in missing:
                host[name] = getattr(whole_model, name)
    return host


# ---------------------------------------------------------------------------
# Forge qualification, cycle 3: batched decode.
#
# Catalog op: q4_decode_batch (one weight pass serves B sequences). The batched
# session owns B KV-cache slots and B activation rows; every kernel keeps the
# single-sequence per-row accumulation order, so sequence b's output is
# bit-identical to a B=1 run of the same prompt.
#
# Bounded candidates: B in {1,2,4,8}. The oracle is the production
# single-sequence session decoding each prompt alone; the gate requires the
# exact greedy token stream for every sequence (plus final logits <= 1e-5).
#
# Selection: fastest median aggregate tok/s (B * tokens / time) among
# gate-passing candidates. Per-sequence tok/s is reported alongside it.
# ---------------------------------------------------------------------------

def batch_prompt_set(base: List[int], n: int, vocab_size: int) -> List[List[int]]:
    """B distinct, equal-length prompts derived from the base prompt.

    The final token is varied per sequence so the gate compares genuinely
    different continuations; equal length keeps the batched prefill simple and
    the per-sequence token streams comparable.
    """
    if n <= 0:
        raise ValueError(f"batch prompt count must be positive, got {n}")
    if not base:
        raise ValueError("base prompt is empty")
    if n == 1:
        return [list(base)]
    out: List[List[int]] = []
    for b in range(n):
        t = int(base[-1]) + b
        if t < 0 or t >= vocab_size:
            t = b % max(1, vocab_size)
        out.append(list(base[:-1]) + [t])
    return out


def batch_gate_result(
    tokens_per_seq: List[List[int]],
    ref_tokens_per_seq: List[List[int]],
    logits_per_seq: Optional[List[np.ndarray]] = None,
    ref_logits_per_seq: Optional[List[np.ndarray]] = None,
    logits_tol: float = 1e-5,
) -> Dict[str, Any]:
    """Per-sequence token gate: every sequence must match its B=1 oracle."""
    if len(tokens_per_seq) != len(ref_tokens_per_seq):
        raise ValueError("token/reference sequence counts differ")
    per_seq: List[Dict[str, Any]] = []
    all_match = True
    max_abs = 0.0
    have_logits = logits_per_seq is not None and ref_logits_per_seq is not None
    for i, (toks, ref) in enumerate(zip(tokens_per_seq, ref_tokens_per_seq)):
        match = list(toks) == list(ref)
        all_match = all_match and match
        entry: Dict[str, Any] = {"seq": i, "tokens_match": bool(match)}
        if have_logits:
            m = float(
                np.max(
                    np.abs(
                        np.asarray(logits_per_seq[i], dtype=np.float64)
                        - np.asarray(ref_logits_per_seq[i], dtype=np.float64)
                    )
                )
            )
            entry["logits_max_abs"] = m
            max_abs = max(max_abs, m)
        per_seq.append(entry)
    passed = all_match and (not have_logits or max_abs <= logits_tol)
    return {
        "pass": bool(passed),
        "all_tokens_match": bool(all_match),
        "logits_max_abs": max_abs if have_logits else None,
        "per_sequence": per_seq,
    }


def select_batch(records: List[Dict[str, Any]]) -> int:
    """Fastest aggregate candidate whose per-sequence gate passed."""
    passing = [r for r in records if r.get("gate", {}).get("pass")]
    if not passing:
        return 1
    return int(max(passing, key=lambda r: r["aggregate_tok_s"])["b"])


def run_decode_batch(
    runner: CudaModelRunner,
    next_toks: List[int],
    pos: List[int],
    n_tokens: int,
    reps: int = 1,
    reset_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Greedy-decode n_tokens for every sequence in lockstep; median over reps.

    Returns per-sequence token streams, the median wall time and both aggregate
    (B*n_tokens / time) and per-sequence (n_tokens / time) throughput.
    `reset_fn` runs before every timed rep, outside the timed region, so each
    rep starts from the same prompt KV state.
    """
    b = runner.batch_B
    k = runner.batch_K
    if k < 1 or n_tokens < k or n_tokens % k != 0:
        raise ValueError(f"n_tokens={n_tokens} must be a multiple of K={k}")
    calls = n_tokens // k
    samples: List[float] = []
    tokens: Optional[List[List[int]]] = None
    for _ in range(max(1, reps)):
        if reset_fn is not None:
            reset_fn()
        cur = list(next_toks)
        p = list(pos)
        seq_toks: List[List[int]] = [[] for _ in range(b)]
        t0 = time.perf_counter()
        for _ in range(calls):
            out = runner.batch_step_k(cur, p)
            for i in range(k):
                for j in range(b):
                    seq_toks[j].append(out[i * b + j])
            cur = [out[(k - 1) * b + j] for j in range(b)]
            p = [p[j] + k for j in range(b)]
        samples.append(time.perf_counter() - t0)
        if tokens is None:
            tokens = seq_toks
    median_s = statistics.median(samples)
    total = b * n_tokens
    return {
        "b": b,
        "k": k,
        "tokens_per_seq": tokens,
        "samples_s": samples,
        "median_s": median_s,
        "aggregate_tok_s": total / median_s,
        "per_seq_tok_s": n_tokens / median_s,
    }


def prefill_batch_slot(
    runner: CudaModelRunner,
    prompt_tokens: List[int],
    seq_idx: int,
) -> Tuple[int, int]:
    """Prefill one sequence with the single session, then import its KV."""
    prefill = _host()["prefill"]
    runner.create_session(1)
    next_tok, pos = prefill(runner, prompt_tokens)
    runner.batch_import_kv(seq_idx, len(prompt_tokens))
    return next_tok, pos


def qualify_batch(
    runner: CudaModelRunner,
    prompt_tokens: List[int],
    n_tokens: int,
    b_candidates: Tuple[int, ...] = B_CANDIDATES,
    k: int = 1,
    reps: int = 3,
    vocab_size: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Gate every bounded B candidate against per-sequence B=1 decode.

    The reference for each sequence is a fresh single-sequence session decoding
    that prompt alone (the production single-stream path). Each candidate then
    prefills the same prompts into its own batch slots and decodes in lockstep.
    Returns the per-candidate records and the single-stream baseline summary.
    """
    host = _host()
    prefill = host["prefill"]
    run_decode_k = host["run_decode_k"]
    decode_token_pieces = host["decode_token_pieces"]
    lev_max_steps = host["LEV_MAX_STEPS"]
    if any(bb not in (1, 2, 4, 8) for bb in b_candidates):
        raise ValueError(f"B candidates must be in {{1,2,4,8}}: {b_candidates}")
    if len(set(b_candidates)) != len(b_candidates):
        raise ValueError(f"duplicate B candidates: {b_candidates}")
    if 1 not in b_candidates:
        b_candidates = (1,) + tuple(b_candidates)
    if k < 1 or k > lev_max_steps:
        raise ValueError(f"K={k} outside [1, {lev_max_steps}]")
    max_b = max(b_candidates)
    if vocab_size is None:
        vocab_size = runner.vocab_size
    prompts = batch_prompt_set(prompt_tokens, max_b, vocab_size)

    # Reference: each prompt decoded alone with a fresh K=1 single session.
    ref_tokens: List[List[int]] = []
    ref_logits: List[np.ndarray] = []
    single_records: List[Dict[str, Any]] = []
    for b, prompt in enumerate(prompts):
        runner.create_session(1)
        next_tok, pos = prefill(runner, prompt)
        res = run_decode_k(runner, next_tok, pos, n_tokens, reps=reps)
        ref_tokens.append([next_tok] + res["tokens"])
        ref_logits.append(res["logits"])
        single_records.append(
            {
                "seq": b,
                "tok_s": round(res["tok_s"], 2),
                "median_s": round(res["median_s"], 6),
                "output_head": decode_token_pieces(runner.reader, ref_tokens[-1][:8]),
            }
        )
    sequential_s = sum(r["median_s"] for r in single_records)
    single = {
        "per_seq_tok_s": [r["tok_s"] for r in single_records],
        "sequential_aggregate_tok_s": round((max_b * n_tokens) / sequential_s, 2),
        "records": single_records,
    }
    print(
        f"[batch] single-stream reference: "
        f"{single['sequential_aggregate_tok_s']:.1f} tok/s sequential aggregate "
        f"over {max_b} sequences, "
        f"per-seq {single['per_seq_tok_s']}",
        flush=True,
    )

    records: List[Dict[str, Any]] = []
    for bb in b_candidates:
        runner.create_batch_session(bb, k)
        starts: List[Tuple[int, int]] = []
        for b in range(bb):
            starts.append(prefill_batch_slot(runner, prompts[b], b))
        next_toks = [s[0] for s in starts]
        poss = [s[1] for s in starts]
        # Reset must re-prefill each slot: batch_import_kv copies the single
        # session's KV, which holds only the most recently prefilled prompt.
        # Importing it into every slot would give all sequences the last
        # prompt's KV (the 2026-12-15 T4 gate failure: only seq B-1 matched).
        def reset(bb: int = bb, prompts: List[List[int]] = prompts) -> None:
            for b in range(bb):
                prefill_batch_slot(runner, prompts[b], b)
        # Warm the K-step batched graph (capture), then restore the prompt KV.
        run_decode_batch(runner, next_toks, poss, min(2 * k, n_tokens), reps=1)
        reset()
        res = run_decode_batch(
            runner, next_toks, poss, n_tokens, reps=reps, reset_fn=reset
        )
        logits = [runner.batch_read_logits(b) for b in range(bb)]
        gate = batch_gate_result(
            [[next_toks[b]] + res["tokens_per_seq"][b] for b in range(bb)],
            ref_tokens[:bb],
            logits,
            ref_logits[:bb],
        )
        rec = {
            "b": bb,
            "k": k,
            "tokens_per_seq": n_tokens,
            "samples_s": [round(s, 6) for s in res["samples_s"]],
            "median_s": round(res["median_s"], 6),
            "aggregate_tok_s": round(res["aggregate_tok_s"], 2),
            "per_seq_tok_s": round(res["per_seq_tok_s"], 2),
            "gate": gate,
            "output_head": [
                decode_token_pieces(runner.reader, toks[:8])
                for toks in res["tokens_per_seq"]
            ],
        }
        records.append(rec)
        print(
            f"[batch] B={bb} K={k}: aggregate {rec['aggregate_tok_s']:.1f} tok/s "
            f"({rec['per_seq_tok_s']:.1f} tok/s per sequence) "
            f"median {rec['median_s'] * 1e3:.1f} ms for {bb * n_tokens} tokens "
            f"gate={'pass' if gate['pass'] else 'FAIL'} "
            f"(all_tokens_match={gate['all_tokens_match']}, "
            f"logits_max_abs={gate['logits_max_abs']})",
            flush=True,
        )
        runner.close_batch_session()
    return records, single
