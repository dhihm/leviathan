"""Host-side helpers shared by whole_model.py and its split-out modules.

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. These helpers are pure host code (no ctypes state): they take the
runner or the GGUF reader explicitly. whole_model.py imports this module in
repository mode; in standalone single-file mode it fetches this file and
executes it in its own namespace, so the names resolve from globals().
"""

from __future__ import annotations

import hashlib
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def detect_sm_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        major, minor = out.split(".")
        return f"sm_{major}{minor}"
    except Exception:
        return "sm_75"


def download_gguf(repo: str, filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / filename
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[gguf] using cached {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dst
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"[gguf] downloading {url} -> {dst}", flush=True)
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)
    print(f"[gguf] downloaded {dst.stat().st_size / 1e6:.1f} MB", flush=True)
    return dst


def decode_token_pieces(reader: Any, token_ids: List[int]) -> str:
    vocab = reader.meta.get("tokenizer.ggml.tokens")
    if not vocab:
        return " ".join(str(t) for t in token_ids)
    pieces = []
    for tid in token_ids:
        if 0 <= tid < len(vocab):
            pieces.append(vocab[tid].replace("Ġ", " ").replace("Ċ", "\n"))
        else:
            pieces.append(f"<{tid}>")
    return "".join(pieces)


def compare_logits(logits: np.ndarray, ref_logits: np.ndarray) -> Dict[str, Any]:
    a = logits.astype(np.float64)
    b = ref_logits.astype(np.float64)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    max_abs = float(np.max(np.abs(a - b)))
    top1_a = int(np.argmax(a))
    top1_b = int(np.argmax(b))
    top5_a = set(np.argsort(a)[-5:].tolist())
    top5_b = set(np.argsort(b)[-5:].tolist())
    return {
        "top1_match": top1_a == top1_b,
        "top1_cuda": top1_a,
        "top1_ref": top1_b,
        "top5_overlap": len(top5_a & top5_b),
        "cosine_sim": cos,
        "max_abs_diff": max_abs,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prefill(runner: Any, prompt_tokens: List[int]):
    """Run the prompt through the current session; return (next_tok, pos).

    Works for any K: non-final prompt tokens are enqueued without a host sync
    and the final token runs one single-step launch (never the K-step graph).
    """
    pos = 0
    next_tok = prompt_tokens[0]
    for i, tid in enumerate(prompt_tokens):
        is_last = i == len(prompt_tokens) - 1
        out_tok = runner.step(tid, pos, compute_logits=is_last)
        if is_last:
            next_tok = int(out_tok)
        pos += 1
    return next_tok, pos


def run_decode_k(
    runner: Any,
    next_tok: int,
    pos: int,
    n_tokens: int,
    reps: int = 1,
) -> Dict[str, Any]:
    """Greedy-decode n_tokens with the session's K-step graph; median over reps."""
    import statistics

    k = runner.steps_per_launch
    if k < 1 or n_tokens < k or n_tokens % k != 0:
        raise ValueError(f"n_tokens={n_tokens} must be a multiple of K={k}")
    calls = n_tokens // k
    samples: List[float] = []
    tokens: List[int] = []
    logits: Optional[np.ndarray] = None
    for _ in range(max(1, reps)):
        p = pos
        t = next_tok
        toks: List[int] = []
        t0 = time.perf_counter()
        for _ in range(calls):
            out = runner.step_k(t, p)
            toks.extend(out)
            t = out[-1]
            p += k
        samples.append(time.perf_counter() - t0)
        if not tokens:
            tokens = toks
            logits = runner.read_logits()
    return {
        "k": k,
        "tokens": tokens,
        "logits": logits,
        "samples_s": samples,
        "median_s": statistics.median(samples),
        "tok_s": n_tokens / statistics.median(samples),
    }


def gate_vs_reference(
    tokens: List[int],
    logits: Optional[np.ndarray],
    ref_tokens: List[int],
    ref_logits: Optional[np.ndarray],
) -> Dict[str, Any]:
    tokens_match = list(tokens) == list(ref_tokens)
    max_abs: Optional[float] = None
    exact: Optional[bool] = None
    if logits is not None and ref_logits is not None:
        max_abs = float(
            np.max(
                np.abs(
                    np.asarray(logits, dtype=np.float64)
                    - np.asarray(ref_logits, dtype=np.float64)
                )
            )
        )
        exact = max_abs == 0.0
    # Token-stream equality is the primary oracle; logits are allowed a tiny
    # bound for scheduling-induced last-bit differences.
    passed = tokens_match and (max_abs is None or max_abs <= 1e-5)
    return {
        "pass": bool(passed),
        "tokens_match": bool(tokens_match),
        "logits_max_abs": max_abs,
        "logits_exact": exact,
    }


def select_k(records: List[Dict[str, Any]]) -> int:
    """Fastest candidate whose gate passed; K=1 is the recorded baseline."""
    passing = [r for r in records if r.get("gate", {}).get("pass")]
    if not passing:
        return 1
    return int(max(passing, key=lambda r: r["tok_s"])["k"])


def qualify_steps(
    runner: CudaModelRunner,
    prompt_tokens: List[int],
    n_tokens: int,
    k_candidates: Tuple[int, ...] = (1, 2, 4, 8),
    reps: int = 3,
    max_steps: int = 16,
) -> List[Dict[str, Any]]:
    """Measure every bounded K candidate on the real device, gated vs K=1."""
    if any(k < 1 or k > max_steps for k in k_candidates):
        raise ValueError(f"K candidates must be in [1, {max_steps}]: {k_candidates}")
    if 1 not in k_candidates:
        k_candidates = (1,) + tuple(k_candidates)
    n_tokens = max(n_tokens, max(k_candidates))
    for k in k_candidates:
        if n_tokens % k != 0:
            raise ValueError(f"qualification token count {n_tokens} is not a multiple of K={k}")

    records: List[Dict[str, Any]] = []
    ref_tokens: List[int] = []
    ref_logits: Optional[np.ndarray] = None
    for k in k_candidates:
        if runner.steps_per_launch != k:
            runner.create_session(k)
        next_tok, pos = prefill(runner, prompt_tokens)
        if k != 1:
            # Capture and warm the K-step graph, then restore the prompt state
            # with the same session. The warmup tokens are deterministic, so the
            # restored prompt KV slots match what the timed run rewrites.
            run_decode_k(runner, next_tok, pos, min(2 * k, n_tokens), reps=1)
            next_tok, pos = prefill(runner, prompt_tokens)
        res = run_decode_k(runner, next_tok, pos, n_tokens, reps=reps)
        if k == 1:
            ref_tokens = res["tokens"]
            ref_logits = res["logits"]
        rec = {
            "k": k,
            "calls": n_tokens // k,
            "tokens": n_tokens,
            "samples_s": [round(s, 6) for s in res["samples_s"]],
            "median_s": round(res["median_s"], 6),
            "tok_s": round(res["tok_s"], 2),
            "gate": gate_vs_reference(res["tokens"], res["logits"], ref_tokens, ref_logits),
            "output_head": decode_token_pieces(runner.reader, res["tokens"][:8]),
        }
        records.append(rec)
        print(
            f"[qualify] K={k}: {rec['tok_s']:.1f} tok/s "
            f"median {rec['median_s'] * 1e3:.1f} ms for {n_tokens} tokens "
            f"gate={'pass' if rec['gate']['pass'] else 'FAIL'} "
            f"(tokens_match={rec['gate']['tokens_match']}, "
            f"logits_max_abs={rec['gate']['logits_max_abs']})",
            flush=True,
        )
    return records


def _manifest_host() -> Dict[str, Any]:
    """Resolve manifest constants from the host module (repo or standalone)."""
    g = globals()
    names = (
        "QUAL_SCHEMA", "kernel_set_sha256", "kernel_set_spec",
        "BATCH_OP", "LLAMA_CPP_BASELINE_TOKS",
    )
    host = {n: g[n] for n in names if n in g}
    missing = [n for n in names if n not in host]
    if missing:
        import sys

        main = sys.modules.get("__main__")
        if main is not None and all(hasattr(main, n) for n in missing):
            for n in missing:
                host[n] = getattr(main, n)
        else:
            import whole_model  # deferred: fully loaded by call time

            for n in missing:
                host[n] = getattr(whole_model, n)
    return host


def build_manifest(
    records: List[Dict[str, Any]],
    selected_k: int,
    identity: Dict[str, Any],
    gpu_name: str,
    arch: str,
    prompt_tokens: List[int],
    n_tokens: int,
    kernels: Optional[Dict[str, Any]] = None,
    kernel_e2e: Optional[Dict[str, Any]] = None,
    batch_records: Optional[List[Dict[str, Any]]] = None,
    selected_b: int = 1,
    batch_single: Optional[Dict[str, Any]] = None,
    q4k: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    host = _manifest_host()
    baseline = next((r for r in records if r["k"] == 1), None)
    selected = next((r for r in records if r["k"] == selected_k), None)
    batch_records = batch_records or []
    batch_selected = next((r for r in batch_records if r["b"] == selected_b), None)
    return {
        "schema": host["QUAL_SCHEMA"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": {"name": gpu_name, "arch": arch},
        "model": identity["model"],
        "source": identity["source"],
        "kernel_set": {
            "sha256": (kernels or {}).get("candidate_set_sha256", host["kernel_set_sha256"]()),
            "spec": (kernels or {}).get("candidate_set", host["kernel_set_spec"]()),
        },
        "bucket": {
            "name": "short-context",
            "context_tokens_max": 128,
            "prompt_tokens": len(prompt_tokens),
        },
        "measurement": {"tokens": n_tokens, "reps": len(records[0]["samples_s"]) if records else 0},
        "kernels": kernels or {},
        "kernel_end_to_end": kernel_e2e or {},
        "kernel_schedule_applied": bool((kernel_e2e or {}).get("schedule_applied", False)),
        "candidates": records,
        "selected": {
            "k": selected_k,
            "tok_s": selected["tok_s"] if selected else None,
            "median_s": selected["median_s"] if selected else None,
            "b": selected_b,
            "aggregate_tok_s": (batch_selected or {}).get("aggregate_tok_s"),
            "per_seq_tok_s": (batch_selected or {}).get("per_seq_tok_s"),
            "kernels": {
                b["site"]: {
                    "id": b["selected"]["id"],
                    "r": b["selected"]["r"],
                    "u": b["selected"]["u"],
                    "wpb": b["selected"]["wpb"],
                }
                for b in (kernels or {}).get("buckets", [])
            },
            "q4k_r": (q4k or {}).get("selected_r"),
            "q4k_variant": (q4k or {}).get("selected_variant"),
        },
        "baseline": {
            "k": 1,
            "tok_s": baseline["tok_s"] if baseline else None,
        },
        "batch": {
            "op": host["BATCH_OP"],
            "candidates": batch_records,
            "selected_b": selected_b,
            "selected_aggregate_tok_s": (batch_selected or {}).get("aggregate_tok_s"),
            "selected_per_seq_tok_s": (batch_selected or {}).get("per_seq_tok_s"),
            "single_stream": batch_single or {},
            "rival": {
                "engine": "llama.cpp",
                "single_decode_tok_s": host["LLAMA_CPP_BASELINE_TOKS"],
                "batched_aggregate": "measured separately (llama-bench -np); not part of this run",
            },
        },
        "q4k": q4k or {},
        "rival": {
            "engine": "llama.cpp",
            "decode_tok_s": host["LLAMA_CPP_BASELINE_TOKS"],
            "source": "issue #14, same GGUF, same Colab T4, 63-token decode",
        },
    }
