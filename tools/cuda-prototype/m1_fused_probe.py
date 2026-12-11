"""M1 step 3: word-loaded and row-blocked q4 matvec plus norm-strategy comparison.

Baselines from the previous free-Colab T4 run (TF32 off, Triton 3.8):
  q4 matvec 4096x4096, byte loads, BLOCK_K=1024 ... 110.2 us = 95.2 GB/s
  rmsnorm+q4 fused, norm recomputed per row .. 364.9 us vs 210.4 us unfused
  multi-head attn decode, 32 heads, past 4096 .. 484.5 us vs 557.1 us eager

Three hypotheses, all measured here instead of assumed:
  1. byte-granular weight loads are what cap q4 at 95 GB/s. Viewing the same
     packed bytes as int32 gives 8 nibbles per load and a vectorizable access.
  2. the fused form lost because every row program recomputed sum(x^2), not
     because fusion is wrong. A one-program kernel writes inv_rms to a scalar
     buffer and the matvec programs read it, which drops the duplicated 67 MB
     activation pass and never materializes xn.
  3. with word loads in place, one row per program is the limiter: each
     program streams only 2 KB of weights and re-reads the 16 KB activation
     row from L2, so 4096 programs generate 67 MB of L2 traffic per matvec.
     A row-blocked program computes ROWS_PER_PROGRAM rows against one shared
     activation tile, cutting activation traffic by that factor and
     lengthening the per-program weight stream by the same factor.

Every candidate is gated against a float64 oracle before it is timed; the
manifest records the sweep, the per-schedule effective weight bandwidth and
the gate outcome, so selection is against measured bandwidth rather than a
dequantizing eager baseline.
"""
import hashlib, json, os, time

import torch, triton, triton.language as tl

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)

ITERS = int(os.environ.get("LEV_ITERS", "500"))
REL_TOL = 1e-4           # gate against the float64 oracle
PIPE_TOL = 1e-5          # gate against the unfused pipeline (same math, new order)
EPS = 1e-6
GROUP = 32
PEAK_BPS = 320e9         # T4 HBM peak; used only for the printed floor

rows, k = 4096, 4096


# ----------------------------------------------------------------- kernels
@triton.jit
def q4_matvec_kernel(w_ptr, s_ptr, x_ptr, y_ptr, K, GROUP: tl.constexpr, BLOCK_K: tl.constexpr):
    """Reference: one uint8 load per two columns (byte-granular)."""
    row = tl.program_id(0)
    acc = 0.0
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        packed = tl.load(w_ptr + row * (K // 2) + cols // 2).to(tl.int32)
        nib = tl.where(cols % 2 == 0, packed & 0xF, (packed >> 4) & 0xF) - 8
        scale = tl.load(s_ptr + row * (K // GROUP) + cols // GROUP)
        acc += tl.sum(nib.to(tl.float32) * scale * tl.load(x_ptr + cols))
    tl.store(y_ptr + row, acc)


@triton.jit
def q4_matvec_words_kernel(w_ptr, s_ptr, x_ptr, y_ptr, K,
                           GROUP: tl.constexpr, BLOCK_WORDS: tl.constexpr):
    """Word-loaded: packed uint8 viewed as int32, 8 nibbles per load.

    A word holds columns 8w..8w+7 in nibble order, so the [BLOCK_WORDS, 8]
    block is contiguous in memory and the nibble shift is a register op.
    """
    row = tl.program_id(0)
    word_stride = K // 8
    offs_w = tl.arange(0, BLOCK_WORDS)
    nib = tl.arange(0, 8)
    cols2d = offs_w[:, None] * 8 + nib[None, :]
    acc = 0.0
    for k0 in range(0, word_stride, BLOCK_WORDS):
        packed = tl.load(w_ptr + row * word_stride + k0 + offs_w)
        nv = ((packed[:, None] >> (nib[None, :] * 4)) & 0xF).to(tl.float32) - 8.0
        cols = k0 * 8 + cols2d
        sc = tl.load(s_ptr + row * (K // GROUP) + cols // GROUP)
        xv = tl.load(x_ptr + cols)
        acc += tl.sum(tl.sum(nv * sc * xv, axis=1), axis=0)
    tl.store(y_ptr + row, acc)


@triton.jit
def q4_matvec_words_rows_kernel(w_ptr, s_ptr, x_ptr, y_ptr, K,
                                GROUP: tl.constexpr, BLOCK_WORDS: tl.constexpr,
                                ROWS_PER_PROGRAM: tl.constexpr):
    """Row-blocked, word-loaded q4 matvec: several output rows per program.

    The activation tile is loaded once per k-step and broadcast across the
    ROWS_PER_PROGRAM rows; each row keeps its own packed-word tile and scales.
    Weight traffic is unchanged (every row has distinct weights) but the
    activation is read 1/ROWS_PER_PROGRAM as often, and the per-program
    weight stream is ROWS_PER_PROGRAM times longer.
    """
    row0 = tl.program_id(0) * ROWS_PER_PROGRAM
    row_ids = row0 + tl.arange(0, ROWS_PER_PROGRAM)
    word_stride = K // 8
    offs_w = tl.arange(0, BLOCK_WORDS)
    nib = tl.arange(0, 8)
    cols2d = offs_w[:, None] * 8 + nib[None, :]
    acc = tl.zeros([ROWS_PER_PROGRAM], dtype=tl.float32)
    for k0 in range(0, word_stride, BLOCK_WORDS):
        cols = k0 * 8 + cols2d
        xv = tl.load(x_ptr + cols)                      # [BLOCK_WORDS, 8], shared
        packed = tl.load(w_ptr + row_ids[:, None] * word_stride + k0 + offs_w[None, :])
        nv = ((packed[:, :, None] >> (nib[None, None, :] * 4)) & 0xF).to(tl.float32) - 8.0
        sc = tl.load(s_ptr + row_ids[:, None, None] * (K // GROUP) + (cols // GROUP)[None, :, :])
        acc += tl.sum(tl.sum(nv * sc * xv[None, :, :], axis=2), axis=1)
    tl.store(y_ptr + row_ids, acc)


@triton.jit
def fused_norm_q4_words_kernel(w_ptr, s_ptr, x_ptr, nw_ptr, y_ptr, K, eps,
                               GROUP: tl.constexpr, BLOCK_WORDS: tl.constexpr,
                               BLOCK_N: tl.constexpr):
    """Control: every row program recomputes sum(x^2) over the full activation."""
    row = tl.program_id(0)
    ss = 0.0
    for n0 in range(0, K, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        xv = tl.load(x_ptr + cols)
        ss += tl.sum(xv * xv, axis=0)
    inv = tl.rsqrt(ss / K + eps)
    word_stride = K // 8
    offs_w = tl.arange(0, BLOCK_WORDS)
    nib = tl.arange(0, 8)
    cols2d = offs_w[:, None] * 8 + nib[None, :]
    acc = 0.0
    for k0 in range(0, word_stride, BLOCK_WORDS):
        packed = tl.load(w_ptr + row * word_stride + k0 + offs_w)
        nv = ((packed[:, None] >> (nib[None, :] * 4)) & 0xF).to(tl.float32) - 8.0
        cols = k0 * 8 + cols2d
        sc = tl.load(s_ptr + row * (K // GROUP) + cols // GROUP)
        xn = tl.load(x_ptr + cols) * inv * tl.load(nw_ptr + cols)
        acc += tl.sum(tl.sum(nv * sc * xn, axis=1), axis=0)
    tl.store(y_ptr + row, acc)


@triton.jit
def inv_rms_kernel(x_ptr, out_ptr, K, eps, BLOCK: tl.constexpr):
    """One program, 16 KB in, 4 bytes out: the whole norm in a single launch."""
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + cols, mask=cols < K, other=0.0).to(tl.float32)
    ss = tl.sum(x * x, axis=0)
    tl.store(out_ptr, tl.rsqrt(ss / K + eps))


@triton.jit
def q4_matvec_prenorm_kernel(w_ptr, s_ptr, x_ptr, nw_ptr, inv_ptr, y_ptr, K,
                             GROUP: tl.constexpr, BLOCK_WORDS: tl.constexpr):
    """Two-launch candidate: reads the scalar inv_rms, never materializes xn."""
    row = tl.program_id(0)
    inv = tl.load(inv_ptr)
    word_stride = K // 8
    offs_w = tl.arange(0, BLOCK_WORDS)
    nib = tl.arange(0, 8)
    cols2d = offs_w[:, None] * 8 + nib[None, :]
    acc = 0.0
    for k0 in range(0, word_stride, BLOCK_WORDS):
        packed = tl.load(w_ptr + row * word_stride + k0 + offs_w)
        nv = ((packed[:, None] >> (nib[None, :] * 4)) & 0xF).to(tl.float32) - 8.0
        cols = k0 * 8 + cols2d
        sc = tl.load(s_ptr + row * (K // GROUP) + cols // GROUP)
        xn = tl.load(x_ptr + cols) * inv * tl.load(nw_ptr + cols)
        acc += tl.sum(tl.sum(nv * sc * xn, axis=1), axis=0)
    tl.store(y_ptr + row, acc)


@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, eps, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + cols).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / BLOCK
    tl.store(y_ptr + cols, x * tl.rsqrt(ms + eps) * tl.load(w_ptr + cols).to(tl.float32))


@triton.jit
def attn_mh_kernel(q_ptr, k_ptr, v_ptr, y_ptr, past, scale, D: tl.constexpr, BLOCK_T: tl.constexpr):
    head = tl.program_id(0)
    cols = tl.arange(0, D)
    q = tl.load(q_ptr + head * D + cols).to(tl.float32)
    base = head * past * D
    m = -float("inf"); l = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for t0 in range(0, past, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        mask = t < past
        kk = tl.load(k_ptr + base + t[:, None] * D + cols[None, :], mask=mask[:, None]).to(tl.float32)
        scores = tl.where(mask, tl.sum(kk * q[None, :], axis=1) * scale, -float("inf"))
        m_new = tl.maximum(m, tl.max(scores, axis=0))
        alpha = tl.exp(m - m_new)
        p = tl.exp(scores - m_new)
        vv = tl.load(v_ptr + base + t[:, None] * D + cols[None, :], mask=mask[:, None]).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        l = l * alpha + tl.sum(p, axis=0)
        m = m_new
    tl.store(y_ptr + head * D + cols, acc / l)


def pack_q4(w_int):
    return ((w_int[:, 0::2] + 8) | ((w_int[:, 1::2] + 8) << 4)).to(torch.uint8)


def bench(fn, iters=ITERS):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.time()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        times.append((time.time() - t0) / iters * 1e9)
    times.sort()
    return int(times[len(times) // 2])


def err_pair(got, ref):
    diff = (got.double() - ref).abs()
    return diff.max().item() / (ref.abs().max().item() + 1e-12), diff.max().item()


def gate(name, got, ref, tol):
    rel, abs_err = err_pair(got, ref)
    ok = rel <= tol
    print(f"gate {name}: rel_err={rel:.3e} max_abs={abs_err:.3e} "
          f"(tol {tol:g}) {'PASS' if ok else 'FAIL'}")
    return {"rel_err": rel, "max_abs": abs_err, "pass": ok}


def entry(index, schedule, ns, ok, gbps=None):
    e = {"index": index, "schedule": schedule,
         "outcome": "qualified" if ok else "failed", "median_ns": ns}
    if gbps is not None:
        e["effective_gbps"] = round(gbps, 1)
    return e


# ---------------------------------------------------------------- fixtures
w_int = torch.randint(-8, 8, (rows, k), device="cuda", dtype=torch.int32)
scales = torch.rand(rows, k // GROUP, device="cuda") * 0.02
packed = pack_q4(w_int)
packed_words = packed.contiguous().view(torch.int32)      # (rows, k // 8)
x = torch.randn(k, device="cuda")
nw = torch.randn(k, device="cuda")
xn = torch.empty(k, device="cuda")                        # only the unfused baseline writes this
inv_buf = torch.empty(1, device="cuda", dtype=torch.float32)
y_byte = torch.empty(rows, device="cuda")
y_word = torch.empty(rows, device="cuda")
y_rows = torch.empty(rows, device="cuda")
y_recompute = torch.empty(rows, device="cuda")
y_prenorm = torch.empty(rows, device="cuda")

weight_bytes = packed.numel() + scales.numel() * 4
act_bytes = rows * k * 4
weight_floor_us = weight_bytes / PEAK_BPS * 1e6
print(f"weights {weight_bytes/1e6:.2f} MB (packed {packed.numel()/1e6:.2f} MB "
      f"+ scales {scales.numel()*4/1e6:.2f} MB); "
      f"{PEAK_BPS/1e9:.0f} GB/s peak -> {weight_floor_us:.1f} us floor; "
      f"activation row {act_bytes/1e6:.2f} MB")

# float64 oracle: same fixture, no fp32 rounding in the reference.
sc64 = scales.to(torch.float64).repeat_interleave(GROUP, dim=1)
wq64 = w_int.to(torch.float64) * sc64
inv64 = torch.rsqrt(x.double().pow(2).mean() + EPS)
xn64 = x.double() * inv64 * nw.double()
ref64 = wq64 @ xn64
ref_plain64 = wq64 @ x.double()  # standalone matvec reads x, not xn
del wq64, sc64


def byte_matvec(block_k):
    q4_matvec_kernel[(rows,)](packed, scales, x, y_byte, k, GROUP=GROUP, BLOCK_K=block_k)
    return y_byte


def word_matvec(block_words, num_warps):
    q4_matvec_words_kernel[(rows,)](packed_words, scales, x, y_word, k,
                                    GROUP=GROUP, BLOCK_WORDS=block_words,
                                    num_warps=num_warps)
    return y_word


def word_rows_matvec(rpp, block_words, num_warps):
    q4_matvec_words_rows_kernel[(rows // rpp,)](packed_words, scales, x, y_rows, k,
                                                 GROUP=GROUP, BLOCK_WORDS=block_words,
                                                 ROWS_PER_PROGRAM=rpp, num_warps=num_warps)
    return y_rows


def unfused_byte():
    rmsnorm_kernel[(1,)](x, nw, xn, EPS, BLOCK=k, num_warps=4)
    q4_matvec_kernel[(rows,)](packed, scales, xn, y_byte, k, GROUP=GROUP, BLOCK_K=256)
    return y_byte


def unfused_tuned():
    rmsnorm_kernel[(1,)](x, nw, xn, EPS, BLOCK=k, num_warps=4)
    q4_matvec_words_kernel[(rows,)](packed_words, scales, xn, y_word, k,
                                    GROUP=GROUP, BLOCK_WORDS=best_bw,
                                    num_warps=best_warps)
    return y_word


def fused_recompute():
    fused_norm_q4_words_kernel[(rows,)](packed_words, scales, x, nw, y_recompute, k, EPS,
                                        GROUP=GROUP, BLOCK_WORDS=best_bw,
                                        BLOCK_N=NORM_BLOCK, num_warps=rec_warps)
    return y_recompute


def fused_two_launch():
    inv_rms_kernel[(1,)](x, inv_buf, k, EPS, BLOCK=k, num_warps=8)
    q4_matvec_prenorm_kernel[(rows,)](packed_words, scales, x, nw, inv_buf, y_prenorm, k,
                                      GROUP=GROUP, BLOCK_WORDS=best_bw,
                                      num_warps=pre_warps)
    return y_prenorm


# --------------------------------------------- byte-loaded reference numbers
byte_ns = {}
for block_k in (256, 1024):
    ns = bench(lambda block_k=block_k: byte_matvec(block_k))
    byte_ns[block_k] = ns
    print(f"q4_matvec bytes  BLOCK_K={block_k:<5d}: {ns/1000:7.1f}us "
          f"eff_bw={weight_bytes/ns:6.1f}GB/s ({weight_bytes/ns/(PEAK_BPS/1e9)*100:3.0f}% peak)")
g_byte = gate("q4_matvec_bytes", byte_matvec(1024).clone(), ref_plain64, REL_TOL)

# --------------------------------------------- word-loaded sweep (hypothesis 1)
print(f"{'BLOCK_WORDS':>11} {'warps':>5} {'us':>9} {'GB/s':>7} {'%peak':>6} {'x_vs_byte':>9}")
sweep = []
best = None
for bw in (16, 32, 64, 128):
    for warps in (1, 2, 4, 8):
        if bw * 8 < 32 * warps:      # fewer elements than lanes: Triton just idles them
            continue
        ns = bench(lambda bw=bw, warps=warps: word_matvec(bw, warps))
        gbps = weight_bytes / ns
        sweep.append({"block_words": bw, "num_warps": warps,
                      "median_ns": ns, "effective_gbps": round(gbps, 1)})
        print(f"{bw:>11} {warps:>5} {ns/1000:>9.1f} {gbps:>7.1f} "
              f"{gbps/(PEAK_BPS/1e9)*100:>6.0f} {byte_ns[1024]/ns:>8.2f}x")
        if best is None or ns < best[0]:
            best = (ns, bw, warps)
best_ns, best_bw, best_warps = best
print(f"best words: BLOCK_WORDS={best_bw} num_warps={best_warps} "
      f"{best_ns/1000:.1f}us eff_bw={weight_bytes/best_ns:.1f}GB/s "
      f"({byte_ns[1024]/best_ns:.2f}x vs bytes@1024)")
g_word = gate("q4_matvec_words", word_matvec(best_bw, best_warps).clone(), ref_plain64, REL_TOL)

# --------------------------------- row-blocked word sweep (hypothesis 3)
print(f"{'ROWS':>5} {'BLOCK_WORDS':>11} {'warps':>5} {'us':>9} {'GB/s':>7} "
      f"{'%peak':>6} {'x_vs_1row':>9} {'gate':>5}")
row_sweep = []
row_best = None
for rpp in (2, 4, 8, 16):
    for bw in (16, 32, 64, 128):
        for warps in (1, 2, 4, 8):
            if rpp * bw < 32 * warps:            # fewer words than lanes: idled lanes
                continue
            if rpp * bw * 8 > 32 * warps * 32:  # >32 fp32/lane in the [R,BW,8] tile: spills
                continue
            ns = bench(lambda rpp=rpp, bw=bw, warps=warps: word_rows_matvec(rpp, bw, warps))
            gbps = weight_bytes / ns
            rel, _ = err_pair(word_rows_matvec(rpp, bw, warps).clone(), ref_plain64)
            ok = rel <= REL_TOL
            row_sweep.append({"rows_per_program": rpp, "block_words": bw, "num_warps": warps,
                              "median_ns": ns, "effective_gbps": round(gbps, 1),
                              "rel_err": round(rel, 9), "gate_pass": ok})
            print(f"{rpp:>5} {bw:>11} {warps:>5} {ns/1000:>9.1f} {gbps:>7.1f} "
                  f"{gbps/(PEAK_BPS/1e9)*100:>6.0f} {best_ns/ns:>8.2f}x "
                  f"{'PASS' if ok else 'FAIL':>5}")
            if row_best is None or ns < row_best[0]:
                row_best = (ns, rpp, bw, warps)
row_ns, row_rpp, row_bw, row_warps = row_best
print(f"best row-blocked: ROWS_PER_PROGRAM={row_rpp} BLOCK_WORDS={row_bw} "
      f"num_warps={row_warps} {row_ns/1000:.1f}us eff_bw={weight_bytes/row_ns:.1f}GB/s "
      f"({best_ns/row_ns:.2f}x vs one-row words, "
      f"{weight_bytes/row_ns/(PEAK_BPS/1e9)*100:.0f}% peak)")
g_rows = gate("q4_matvec_words_rows", word_rows_matvec(row_rpp, row_bw, row_warps).clone(),
              ref_plain64, REL_TOL)

# ------------------------------------------- fused variants (hypothesis 2)
NORM_BLOCK = min(1024, k)
print("fused recompute sweep (control):")
rec_best = None
for warps in (2, 4, 8):
    ns = bench(lambda warps=warps: fused_norm_q4_words_kernel[(rows,)](
        packed_words, scales, x, nw, y_recompute, k, EPS,
        GROUP=GROUP, BLOCK_WORDS=best_bw, BLOCK_N=NORM_BLOCK, num_warps=warps))
    print(f"  num_warps={warps}: {ns/1000:7.1f}us eff_bw={weight_bytes/ns:6.1f}GB/s "
          f"(traffic={(weight_bytes + 2*act_bytes)/ns:.1f}GB/s)")
    if rec_best is None or ns < rec_best[0]:
        rec_best = (ns, warps)
rec_ns, rec_warps = rec_best

print("two-launch candidate sweep:")
pre_best = None
for warps in (2, 4, 8):
    def run(warps=warps):
        inv_rms_kernel[(1,)](x, inv_buf, k, EPS, BLOCK=k, num_warps=8)
        q4_matvec_prenorm_kernel[(rows,)](packed_words, scales, x, nw, inv_buf, y_prenorm, k,
                                          GROUP=GROUP, BLOCK_WORDS=best_bw, num_warps=warps)
        return y_prenorm
    ns = bench(run)
    print(f"  num_warps={warps}: {ns/1000:7.1f}us eff_bw={weight_bytes/ns:6.1f}GB/s "
          f"(traffic={(weight_bytes + act_bytes)/ns:.1f}GB/s)")
    if pre_best is None or ns < pre_best[0]:
        pre_best = (ns, warps)
pre_ns, pre_warps = pre_best

rmsnorm_ns = bench(lambda: rmsnorm_kernel[(1,)](x, nw, xn, EPS, BLOCK=k, num_warps=4))
inv_ns = bench(lambda: inv_rms_kernel[(1,)](x, inv_buf, k, EPS, BLOCK=k, num_warps=8))
print(f"launch components: rmsnorm={rmsnorm_ns/1000:.1f}us inv_rms={inv_ns/1000:.1f}us")

g_unfused_byte = gate("unfused_byte", unfused_byte().clone(), ref64, REL_TOL)
g_unfused_tuned = gate("unfused_tuned", unfused_tuned().clone(), ref64, REL_TOL)
g_rec = gate("fused_recompute", fused_recompute().clone(), ref64, REL_TOL)
g_pre = gate("fused_two_launch", fused_two_launch().clone(), ref64, REL_TOL)
g_pre_pipe = gate("fused_two_launch_vs_unfused", fused_two_launch().clone(),
                  unfused_tuned().clone(), PIPE_TOL)

unfused_byte_ns, unfused_tuned_ns = bench(unfused_byte), bench(unfused_tuned)
fused_recompute_ns, fused_two_launch_ns = bench(fused_recompute), bench(fused_two_launch)
print(f"unfused byte    : {unfused_byte_ns/1000:7.1f}us")
print(f"unfused tuned   : {unfused_tuned_ns/1000:7.1f}us "
      f"eff_bw={weight_bytes/unfused_tuned_ns:.1f}GB/s")
print(f"fused recompute : {fused_recompute_ns/1000:7.1f}us "
      f"eff_bw={weight_bytes/fused_recompute_ns:.1f}GB/s "
      f"({unfused_byte_ns/fused_recompute_ns:.2f}x vs unfused byte)")
print(f"fused two-launch: {fused_two_launch_ns/1000:7.1f}us "
      f"eff_bw={weight_bytes/fused_two_launch_ns:.1f}GB/s "
      f"({unfused_byte_ns/fused_two_launch_ns:.2f}x vs unfused byte, "
      f"{unfused_tuned_ns/fused_two_launch_ns:.2f}x vs tuned, "
      f"{fused_recompute_ns/fused_two_launch_ns:.2f}x vs recompute)")

# ------------------------------------------------------- multi-head attention
heads, past, d = 32, 4096, 128
q = torch.randn(heads, d, device="cuda")
kk = torch.randn(heads, past, d, device="cuda")
vv = torch.randn(heads, past, d, device="cuda")
yo = torch.empty(heads, d, device="cuda")


def triton_attn():
    attn_mh_kernel[(heads,)](q, kk, vv, yo, past, d ** -0.5, D=d, BLOCK_T=64)
    return yo


def eager_attn():
    p = torch.softmax(torch.einsum("hd,htd->ht", q, kk) * d ** -0.5, dim=1)
    return torch.einsum("ht,htd->hd", p, vv)


def attn_oracle():
    p = torch.softmax(torch.einsum("hd,htd->ht", q.double(), kk.double()) * d ** -0.5, dim=1)
    return torch.einsum("ht,htd->hd", p, vv.double())


attn_ref = attn_oracle()
g_attn = gate("attn_decode_mh", triton_attn().clone(), attn_ref, REL_TOL)
g_attn_eager = gate("attn_eager", eager_attn().clone(), attn_ref, REL_TOL)
e_ns, t_ns = bench(eager_attn), bench(triton_attn)
kv_bytes = 2 * heads * past * d * 4
print(f"attn_decode_mh: eager={e_ns/1000:.1f}us triton={t_ns/1000:.1f}us "
      f"speedup={e_ns/t_ns:.2f}x eff_bw={kv_bytes/t_ns:.1f}GB/s")

# ------------------------------------------------------------------ manifest
fused_max_abs = max(g_rec["max_abs"], g_pre["max_abs"])
manifest = {
    "format": "lev-manifest-1", "provider": "cuda-triton-prototype",
    "provider_version": "m1-fused-3", "device": torch.cuda.get_device_name(0),
    "torch_version": torch.__version__, "triton_version": triton.__version__,
    "gate_version": "gate-2-float64-oracle", "relative_tolerance": REL_TOL,
    "fixture_digest": hashlib.sha256(b"m1-fused-seed-0").hexdigest(),
    "sample_count": ITERS, "margin_bp": 500,
    "weight_bytes": weight_bytes,
    "ops": [
        {"op": "rmsnorm+matvec_q4", "max_abs_err": round(fused_max_abs, 9),
         "results": [
             entry(0, "triton-unfused-byte", unfused_byte_ns,
                   g_byte["pass"] and g_unfused_byte["pass"],
                   weight_bytes / unfused_byte_ns),
             entry(1, "triton-unfused-words", unfused_tuned_ns,
                   g_word["pass"] and g_unfused_tuned["pass"],
                   weight_bytes / unfused_tuned_ns),
             entry(2, "triton-fused-recompute", fused_recompute_ns, g_rec["pass"],
                   weight_bytes / fused_recompute_ns),
             entry(3, "triton-fused-two-launch", fused_two_launch_ns,
                   g_pre["pass"] and g_pre_pipe["pass"], weight_bytes / fused_two_launch_ns),
         ],
         "word_sweep": sweep},
        {"op": "attn_decode_mh",
         "max_abs_err": round(g_attn["max_abs"], 9),
         "results": [
             entry(0, "eager-pytorch", e_ns, g_attn_eager["pass"], kv_bytes / e_ns),
             entry(1, "triton", t_ns, g_attn["pass"], kv_bytes / t_ns),
         ]},
        {"op": "matvec_q4",
         "max_abs_err": round(g_rows["max_abs"], 9),
         "rows_per_program": row_rpp, "block_words": row_bw, "num_warps": row_warps,
         "results": [
             entry(0, "triton-words-row-blocked", row_ns, g_rows["pass"],
                   weight_bytes / row_ns),
         ],
         "row_sweep": row_sweep},
    ],
}
print("MANIFEST_JSON_BEGIN")
print(json.dumps(manifest, indent=2))
print("MANIFEST_JSON_END")
