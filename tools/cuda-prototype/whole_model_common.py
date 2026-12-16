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
from typing import Any, Dict, List, Optional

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
