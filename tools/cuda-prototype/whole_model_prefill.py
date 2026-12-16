"""Chunked-prefill qualification helpers (cycle 4) for whole_model.py.

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. whole_model.py imports this module in repository mode; in
standalone single-file mode it fetches this file and executes it in its own
namespace, so the host names (``prefill``, ``read_logits`` via the runner)
resolve directly from globals().
"""

from __future__ import annotations

import ctypes
import math
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _env_ints(name: str, default: str) -> Tuple[int, ...]:
    raw = os.environ.get(name, default)
    return tuple(int(x) for x in raw.split(",") if x.strip())


# Cycle 4 bounded chunk candidates (AUTONOMOUS_LOOP backlog #4). A chunk of M
# prompt rows is projected through every weight matrix in one pass instead of
# M sequential decode steps. The oracle is the production token-by-token
# prefill: the prompt-end logits must match exactly, or within the stated
# tolerance if a future variant changes the accumulation order on purpose.
M_CANDIDATES = _env_ints("LEV_M_CANDIDATES", "16,32,64")
PREFILL_LENGTHS = _env_ints("LEV_PREFILL_LENGTHS", "64,512,2048")
PREFILL_OP = "q4_prefill_chunk"
LEV_MAX_CHUNK = 64
PREFILL_GATE_TOL = 1e-5

# Not named _host: whole_model_batch.py defines _host too, and in Colab
# single-file mode both modules are exec'd into ONE namespace.
_PREFILL_HOST_NAMES = ("prefill", "DEFAULT_PROMPT_TOKENS")


def _prefill_host() -> Dict[str, Any]:
    """Return the host-module callables used by the prefill helpers."""
    g = globals()
    host = {name: g[name] for name in _PREFILL_HOST_NAMES if name in g}
    missing = [name for name in _PREFILL_HOST_NAMES if name not in host]
    if missing:
        import sys

        main = sys.modules.get("__main__")
        if main is not None and all(hasattr(main, name) for name in missing):
            for name in missing:
                host[name] = getattr(main, name)
        else:
            import whole_model  # deferred: fully loaded by call time

            for name in missing:
                host[name] = getattr(whole_model, name)
    return host


def _check(err: int, op: str) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA error {err} in {op}")


# ---------------------------------------------------------------------------
# ctypes bindings for the cycle-4 prefill entry points.
# ---------------------------------------------------------------------------
def bind_prefill_entry_points(lib: ctypes.CDLL) -> None:
    lib.lev_prefill_create.argtypes = [
        ctypes.c_void_p,                  # const LevModelDesc*
        ctypes.c_int32,                   # max_m (<= LEV_MAX_CHUNK)
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.lev_prefill_create.restype = ctypes.c_int
    lib.lev_prefill_destroy.argtypes = [ctypes.c_void_p]
    lib.lev_prefill_destroy.restype = ctypes.c_int
    lib.lev_prefill_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),   # tokens
        ctypes.c_int32,                   # n_tokens
        ctypes.c_int32,                   # chunk_m
        ctypes.c_int32,                   # compute_logits
        ctypes.POINTER(ctypes.c_int32),   # next_tok
    ]
    lib.lev_prefill_run.restype = ctypes.c_int
    lib.lev_prefill_read_logits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.lev_prefill_read_logits.restype = ctypes.c_int
    lib.lev_prefill_sync.argtypes = [ctypes.c_void_p]
    lib.lev_prefill_sync.restype = ctypes.c_int
    lib.lev_prefill_bench_samples.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,                   # reps
        ctypes.POINTER(ctypes.c_float),   # samples + median + count
    ]
    lib.lev_prefill_bench_samples.restype = ctypes.c_int


# ---------------------------------------------------------------------------
# Chunked-prefill backend over the cycle-4 CUDA entry points.
# ---------------------------------------------------------------------------
class CudaPrefillBackend:
    """Chunked prefill on the real CUDA context owned by the runner."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.ctx: Optional[ctypes.c_void_p] = None

    def create(self, max_m: int = LEV_MAX_CHUNK) -> None:
        self.close()
        ctx = ctypes.c_void_p(0)
        err = self.runner.lib.lev_prefill_create(
            ctypes.cast(ctypes.byref(self.runner.desc), ctypes.c_void_p),
            int(max_m),
            ctypes.byref(ctx),
        )
        _check(err, "lev_prefill_create")
        self.ctx = ctx
        self.max_m = int(max_m)

    def run(self, tokens: Sequence[int], m: int) -> Tuple[int, int]:
        if self.ctx is None or not self.ctx.value:
            raise RuntimeError("prefill context not created")
        n = len(tokens)
        arr = (ctypes.c_int32 * n)(*tokens)
        out = ctypes.c_int32(0)
        err = self.runner.lib.lev_prefill_run(
            self.ctx, arr, n, int(m), 1, ctypes.byref(out)
        )
        _check(err, "lev_prefill_run")
        return int(out.value), n

    def read_logits(self) -> np.ndarray:
        out = np.empty(self.runner.vocab_size, dtype=np.float32)
        err = self.runner.lib.lev_prefill_read_logits(
            self.ctx, out.ctypes.data_as(ctypes.c_void_p)
        )
        _check(err, "lev_prefill_read_logits")
        return out

    def bench(self, tokens: Sequence[int], m: int, reps: int = 3) -> Dict[str, Any]:
        """CUDA-event median seconds for the whole prompt at chunk size m."""
        n = len(tokens)
        arr = (ctypes.c_int32 * n)(*tokens)
        nr = max(1, min(int(reps), 15))
        out = (ctypes.c_float * (nr + 2))()
        err = self.runner.lib.lev_prefill_bench_samples(
            self.ctx, arr, n, int(m), int(reps), out
        )
        _check(err, "lev_prefill_bench_samples")
        samples = [float(out[i]) * 1e-3 for i in range(nr)]
        return {
            "samples_s": samples,
            "median_s": float(out[nr]) * 1e-3,
            "device": True,
        }

    def close(self) -> None:
        if self.ctx is not None and self.ctx.value:
            self.runner.lib.lev_prefill_destroy(self.ctx)
        self.ctx = ctypes.c_void_p(0)


# ---------------------------------------------------------------------------
# Prompt construction, gate and selection.
# ---------------------------------------------------------------------------
def prefill_prompt_tokens(
    base: Sequence[int], n: int, vocab_size: int
) -> List[int]:
    """Deterministic n-token prompt derived from the base prompt.

    Short prompts are the base prompt itself; long prompts cycle the base
    tokens with a slowly rotating offset so every prompt length in the bucket
    set exercises a different token stream (and stays inside the vocabulary).
    """
    if n <= 0:
        raise ValueError(f"prompt length must be positive, got {n}")
    if not base:
        raise ValueError("base prompt is empty")
    if n <= len(base):
        return [int(t) for t in base[:n]]
    out = [int(t) for t in base]
    i = 0
    while len(out) < n:
        t = int(base[i % len(base)]) + (i // len(base)) % 97
        if t < 0 or t >= vocab_size:
            t = int(base[i % len(base)])
        out.append(t)
        i += 1
    return out


def prefill_gate_result(
    logits: np.ndarray,
    ref_logits: np.ndarray,
    tol: float = PREFILL_GATE_TOL,
) -> Dict[str, Any]:
    """Prompt-end logits gate: exact bitwise first, stated tolerance second."""
    a32 = np.ascontiguousarray(logits, dtype=np.float32)
    b32 = np.ascontiguousarray(ref_logits, dtype=np.float32)
    if a32.shape != b32.shape or a32.size == 0:
        return {
            "pass": False,
            "mode": "failed",
            "exact": False,
            "logits_max_abs": float("inf"),
            "logits_tol": float(tol),
            "cosine_sim": 0.0,
            "top1_match": False,
            "shape_mismatch": [list(a32.shape), list(b32.shape)],
        }
    exact = bool(np.array_equal(a32.view(np.uint32), b32.view(np.uint32)))
    a = a32.astype(np.float64)
    b = b32.astype(np.float64)
    max_abs = float(np.max(np.abs(a - b)))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    cos = float(np.dot(a, b) / denom)
    top1 = bool(int(np.argmax(a)) == int(np.argmax(b)))
    within = bool(max_abs <= tol)
    passed = exact or within
    mode = "exact" if exact else ("tolerance" if within else "failed")
    return {
        "pass": bool(passed),
        "mode": mode,
        "exact": exact,
        "logits_max_abs": max_abs,
        "logits_tol": float(tol),
        "cosine_sim": cos,
        "top1_match": top1,
    }


def select_prefill_m(
    records: List[Dict[str, Any]], lengths: Sequence[int]
) -> Tuple[int, Dict[int, int]]:
    """Fastest gate-passing M per prompt length and overall.

    A candidate is eligible overall only if it passes the gate in every prompt
    length bucket; the winner is the highest geometric-mean prefill tok/s
    across buckets. 0 means "keep token-by-token prefill".
    """
    per_length: Dict[int, int] = {}
    for length in lengths:
        passing = [
            r for r in records
            if r.get("length") == length and (r.get("gate") or {}).get("pass")
        ]
        per_length[int(length)] = (
            int(max(passing, key=lambda r: r["tok_s"])["m"]) if passing else 0
        )
    overall = 0
    best = -1.0
    for m in sorted({int(r["m"]) for r in records}):
        rs = [r for r in records if int(r["m"]) == m]
        if len(rs) != len(lengths) or not all(
            (r.get("gate") or {}).get("pass") for r in rs
        ):
            continue
        toks = [max(1e-9, float(r.get("tok_s", 0.0))) for r in rs]
        score = math.exp(sum(math.log(t) for t in toks) / len(toks))
        if score > best:
            best = score
            overall = m
    return overall, per_length


def prefill_manifest_section(
    records: List[Dict[str, Any]],
    baselines: Dict[int, Dict[str, Any]],
    selected_m: int,
    per_length: Dict[int, int],
    lengths: Sequence[int],
) -> Dict[str, Any]:
    return {
        "op": PREFILL_OP,
        "candidates": records,
        "lengths": [int(x) for x in lengths],
        "token_by_token": {str(k): v for k, v in baselines.items()},
        "selected_m": int(selected_m),
        "selected_per_length": {str(k): int(v) for k, v in per_length.items()},
        "gate": {
            "oracle": "token-by-token prefill prompt-end logits",
            "mode": "exact bitwise, else stated tolerance",
            "tolerance": PREFILL_GATE_TOL,
        },
        "rival": {
            "engine": "llama.cpp",
            "prefill_tok_s": (
                "measured separately (llama-bench -p 64/512/2048); not part of this run"
            ),
        },
    }


# ---------------------------------------------------------------------------
# Qualification: gate every M against token-by-token prefill, then time it.
# ---------------------------------------------------------------------------
def qualify_prefill(
    runner: Any,
    base_prompt: Sequence[int],
    lengths: Sequence[int] = PREFILL_LENGTHS,
    m_candidates: Sequence[int] = M_CANDIDATES,
    reps: int = 2,
    backend: Optional[Any] = None,
) -> Dict[str, Any]:
    """Gate and time the bounded chunk set M against token-by-token prefill.

    For every prompt length bucket the oracle is the production token-by-token
    prefill of the same prompt (K=1 session, final logits + argmax). Every M
    candidate then prefills the same prompt in chunks and is gated on the
    prompt-end logits; only gate-passing candidates are timed for selection.
    """
    host = _prefill_host()
    prefill_tbt = host["prefill"]
    if backend is None:
        backend = CudaPrefillBackend(runner)
    if any(m < 1 or m > LEV_MAX_CHUNK for m in m_candidates):
        raise ValueError(f"M candidates must be in [1,{LEV_MAX_CHUNK}]: {m_candidates}")
    if len(set(m_candidates)) != len(m_candidates):
        raise ValueError(f"duplicate M candidates: {m_candidates}")
    if not lengths:
        raise ValueError("prefill lengths must not be empty")

    backend.create(LEV_MAX_CHUNK)
    records: List[Dict[str, Any]] = []
    baselines: Dict[int, Dict[str, Any]] = {}
    try:
        for length in lengths:
            length = int(length)
            if length + 8 > runner.max_seq:
                raise ValueError(
                    f"prefill length {length} does not fit max_seq={runner.max_seq}"
                )
            tokens = prefill_prompt_tokens(base_prompt, length, runner.vocab_size)

            # Oracle: the production token-by-token prefill path.
            runner.create_session(1)
            samples: List[float] = []
            next_tok = 0
            pos = 0
            for _ in range(max(1, reps)):
                t0 = time.perf_counter()
                next_tok, pos = prefill_tbt(runner, tokens)
                samples.append(time.perf_counter() - t0)
            ref_logits = runner.read_logits()
            median_s = statistics.median(samples)
            baseline = {
                "length": length,
                "median_s": round(median_s, 6),
                "tok_s": round(length / median_s, 2),
                "samples_s": [round(s, 6) for s in samples],
                "next_token": int(next_tok),
                "pos": int(pos),
            }
            baselines[length] = baseline
            print(
                f"[prefill] token-by-token {length} tokens: "
                f"{baseline['tok_s']:.1f} tok/s (median {median_s * 1e3:.1f} ms)",
                flush=True,
            )

            for m in m_candidates:
                m = int(m)
                got_tok, got_pos = backend.run(tokens, m)
                logits = backend.read_logits()
                gate = prefill_gate_result(logits, ref_logits)
                bench = backend.bench(tokens, m, reps)
                rec = {
                    "op": PREFILL_OP,
                    "m": m,
                    "length": length,
                    "tokens": length,
                    "median_s": round(bench["median_s"], 6),
                    "device_median_s": round(bench["median_s"], 6),
                    "samples_s": [round(s, 6) for s in bench["samples_s"]],
                    "tok_s": round(length / bench["median_s"], 2) if bench["median_s"] > 0 else 0.0,
                    "speedup": round(
                        (length / bench["median_s"]) / max(1e-9, baseline["tok_s"]), 3
                    ),
                    "next_token": int(got_tok),
                    "ref_next_token": int(next_tok),
                    "gate": gate,
                }
                records.append(rec)
                print(
                    f"[prefill] M={m} {length} tokens: {rec['tok_s']:.1f} tok/s "
                    f"({rec['speedup']:.2f}x token-by-token) "
                    f"gate={'pass' if gate['pass'] else 'FAIL'} "
                    f"mode={gate['mode']} logits_max_abs={gate['logits_max_abs']:.3e}",
                    flush=True,
                )
    finally:
        backend.close()

    selected_m, per_length = select_prefill_m(records, lengths)
    print(
        f"[prefill] selected M={selected_m if selected_m else 'token-by-token'} "
        f"(per length: {per_length})",
        flush=True,
    )
    return prefill_manifest_section(records, baselines, selected_m, per_length, lengths)


# ---------------------------------------------------------------------------
# Offline selftest for the cycle-4 helpers (no GPU).
# ---------------------------------------------------------------------------
def prefill_selftest() -> int:
    assert all(1 <= m <= LEV_MAX_CHUNK for m in M_CANDIDATES), M_CANDIDATES
    assert tuple(sorted(set(M_CANDIDATES))) == tuple(M_CANDIDATES), M_CANDIDATES
    assert set(M_CANDIDATES) <= {16, 32, 64}, M_CANDIDATES
    assert all(x > 0 for x in PREFILL_LENGTHS) and tuple(sorted(set(PREFILL_LENGTHS))) == tuple(PREFILL_LENGTHS)

    vocab = 151936
    base = [785, 6722, 315, 9625, 374]
    p64 = prefill_prompt_tokens(base, 64, vocab)
    p512 = prefill_prompt_tokens(base, 512, vocab)
    p2048 = prefill_prompt_tokens(base, 2048, vocab)
    assert p64 == prefill_prompt_tokens(base, 64, vocab), "prompt must be deterministic"
    assert len(p64) == 64 and len(p512) == 512 and len(p2048) == 2048
    assert p64[: len(base)] == base and p512[:64] == p64 and p2048[:512] == p512
    assert all(0 <= t < vocab for t in p2048)
    assert prefill_prompt_tokens([7], 1, 100) == [7]

    rng = np.random.default_rng(7)
    ref = rng.standard_normal(256).astype(np.float32)
    g_exact = prefill_gate_result(ref.copy(), ref)
    assert g_exact["pass"] and g_exact["mode"] == "exact" and g_exact["exact"]
    assert g_exact["logits_max_abs"] == 0.0
    g_tol = prefill_gate_result(ref + np.float32(1e-6), ref)
    assert g_tol["pass"] and g_tol["mode"] == "tolerance" and not g_tol["exact"]
    g_bad = prefill_gate_result(ref + np.float32(1e-2), ref)
    assert not g_bad["pass"] and g_bad["mode"] == "failed"

    recs = [
        {"m": 16, "length": 64, "tok_s": 500.0, "speedup": 5.0, "gate": {"pass": True}},
        {"m": 32, "length": 64, "tok_s": 900.0, "speedup": 9.0, "gate": {"pass": True}},
        {"m": 64, "length": 64, "tok_s": 1500.0, "speedup": 15.0, "gate": {"pass": False}},
        {"m": 16, "length": 512, "tok_s": 400.0, "speedup": 4.0, "gate": {"pass": True}},
        {"m": 32, "length": 512, "tok_s": 700.0, "speedup": 7.0, "gate": {"pass": True}},
        {"m": 64, "length": 512, "tok_s": 1200.0, "speedup": 12.0, "gate": {"pass": False}},
    ]
    sel, per_len = select_prefill_m(recs, (64, 512))
    assert sel == 32, f"selection must skip a failed gate, got {sel}"
    assert per_len == {64: 32, 512: 32}, per_len
    assert select_prefill_m([r for r in recs if r["m"] == 64], (64, 512))[0] == 0, (
        "a candidate that fails one bucket must not be selected overall"
    )
    assert select_prefill_m([], (64,))[0] == 0

    section = prefill_manifest_section(
        recs, {64: {"tok_s": 100.0}}, 32, per_len, (64, 512)
    )
    import json as _json

    assert _json.loads(_json.dumps(section)) == section
    assert section["selected_m"] == 32 and section["op"] == PREFILL_OP
    assert section["gate"]["oracle"].startswith("token-by-token")

    # Fake qualification flow: the oracle is the runner's token-by-token path,
    # M=16/32 reproduce it exactly and M=64 returns corrupted logits.
    class _FakeBackend:
        def __init__(self, bad_m: Optional[int] = None) -> None:
            self.bad_m = bad_m
            self.created = 0

        def create(self, max_m: int = LEV_MAX_CHUNK) -> None:
            self.created += 1

        def run(self, tokens: Sequence[int], m: int) -> Tuple[int, int]:
            return (int(tokens[-1]) * 3 + 1) % 1000, len(tokens)

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        def bench(self, tokens: Sequence[int], m: int, reps: int = 3) -> Dict[str, Any]:
            # Bigger chunks amortize the weight pass: time ~ 1/m.
            t = 0.02 / max(1, int(m) / 16)
            return {"samples_s": [t] * reps, "median_s": t, "device": True}

        def close(self) -> None:
            pass

    class _FakeRunner:
        def __init__(self) -> None:
            self.vocab_size = 1000
            self.max_seq = 512
            self.sessions: List[int] = []

        def create_session(self, steps_per_launch: int = 1) -> None:
            self.sessions.append(int(steps_per_launch))

        def step(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
            return (int(token_id) * 3 + 1) % 1000

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    fake = _FakeRunner()
    got = qualify_prefill(
        fake, [10, 11, 12], lengths=(4,), m_candidates=(16, 32), reps=1,
        backend=_FakeBackend(),
    )
    assert fake.sessions and all(s == 1 for s in fake.sessions), fake.sessions
    assert len(got["candidates"]) == 2
    assert all(r["gate"]["pass"] for r in got["candidates"]), got["candidates"]
    assert got["selected_m"] == 32
    assert got["selected_per_length"] == {"4": 32}

    class _FakeBadBackend(_FakeBackend):
        def read_logits(self) -> np.ndarray:
            if getattr(self, "cur_m", None) == 64:
                return np.array([1.0, 2.0, 3.5], dtype=np.float32)
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        def run(self, tokens: Sequence[int], m: int) -> Tuple[int, int]:
            self.cur_m = int(m)
            return super().run(tokens, m)

    bad = _FakeBadBackend()
    got_bad = qualify_prefill(
        _FakeRunner(), [10, 11, 12], lengths=(4,), m_candidates=(16, 32, 64), reps=1,
        backend=bad,
    )
    assert [r["gate"]["pass"] for r in got_bad["candidates"]] == [True, True, False]
    assert got_bad["selected_m"] == 32

    print("  [ok] Cycle 4 chunked prefill: bounded M set, logits gate, selection, manifest")
    print("  [ok] Cycle 4 chunked prefill qualification flow on a fake backend (gate + selection)")
    return 0
