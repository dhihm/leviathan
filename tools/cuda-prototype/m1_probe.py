"""M1 CUDA prototype probe: Triton kernels for catalog ops, gated against
PyTorch fixtures on a Colab NVIDIA GPU, emitting lev-manifest-1 evidence.

Ops: rmsnorm, swiglu, q4 matvec (packed int4 weights, per-group scales),
attention decode. Candidate 0 is eager PyTorch (baseline), candidate 1 is
the Triton kernel. TF32 is off in all fixtures.
"""
import hashlib, json, time
import torch, triton, triton.language as tl

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(0)

@triton.jit
def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, stride, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * stride + cols).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / BLOCK
    y = x * tl.rsqrt(ms + eps) * tl.load(w_ptr + cols).to(tl.float32)
    tl.store(y_ptr + row * stride + cols, y)

def triton_rmsnorm(x, w, eps=1e-6):
    y = torch.empty_like(x)
    rmsnorm_kernel[(x.shape[0],)](x, w, y, x.stride(0), eps, BLOCK=x.shape[1])
    return y

def eager_rmsnorm(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

@triton.jit
def swiglu_kernel(g_ptr, u_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=mask).to(tl.float32)
    tl.store(y_ptr + offs, g * tl.sigmoid(g) * u, mask=mask)

def triton_swiglu(g, u):
    y = torch.empty_like(g)
    n = g.numel()
    swiglu_kernel[(triton.cdiv(n, 1024),)](g, u, y, n, BLOCK=1024)
    return y

def eager_swiglu(g, u):
    return torch.nn.functional.silu(g) * u

# Q4 matvec: weights packed two int4 per byte, per-group (32) fp32 scales,
# values in [-8, 7]. y = W_deq @ x for a single decode column.
@triton.jit
def q4_matvec_kernel(w_ptr, s_ptr, x_ptr, y_ptr, K, GROUP: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        packed = tl.load(w_ptr + row * (K // 2) + cols // 2).to(tl.int32)
        nib = tl.where(cols % 2 == 0, packed & 0xF, (packed >> 4) & 0xF) - 8
        scale = tl.load(s_ptr + row * (K // GROUP) + cols // GROUP)
        acc += tl.sum(nib.to(tl.float32) * scale * tl.load(x_ptr + cols))
    tl.store(y_ptr + row, acc)

def pack_q4(w_int, group=32):
    rows, k = w_int.shape
    packed = ((w_int[:, 0::2] + 8) | ((w_int[:, 1::2] + 8) << 4)).to(torch.uint8)
    return packed

def triton_q4_matvec(packed, scales, x):
    rows, half_k = packed.shape
    y = torch.empty(rows, device="cuda", dtype=torch.float32)
    q4_matvec_kernel[(rows,)](packed, scales, x, y, half_k * 2, GROUP=32, BLOCK_K=256)
    return y

def eager_q4_matvec(packed, scales, x, group=32):
    rows, half_k = packed.shape
    k = half_k * 2
    lo = (packed & 0xF).to(torch.int32) - 8
    hi = ((packed >> 4) & 0xF).to(torch.int32) - 8
    w = torch.stack([lo, hi], dim=2).reshape(rows, k).float()
    w = w * scales.repeat_interleave(group, dim=1)
    return w @ x

# Attention decode: one query head, past-length loop in-kernel.
@triton.jit
def attn_decode_kernel(q_ptr, k_ptr, v_ptr, y_ptr, past, scale, D: tl.constexpr, BLOCK_T: tl.constexpr):
    cols = tl.arange(0, D)
    q = tl.load(q_ptr + cols).to(tl.float32)
    m = -float("inf")
    l = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for t0 in range(0, past, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        mask = t < past
        k = tl.load(k_ptr + t[:, None] * D + cols[None, :], mask=mask[:, None]).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(mask, scores, -float("inf"))
        m_new = tl.maximum(m, tl.max(scores, axis=0))
        alpha = tl.exp(m - m_new)
        p = tl.exp(scores - m_new)
        v = tl.load(v_ptr + t[:, None] * D + cols[None, :], mask=mask[:, None]).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l = l * alpha + tl.sum(p, axis=0)
        m = m_new
    tl.store(y_ptr + cols, acc / l)

def triton_attn(q, k, v):
    d = q.shape[0]
    y = torch.empty_like(q)
    attn_decode_kernel[(1,)](q, k, v, y, k.shape[0], d ** -0.5, D=d, BLOCK_T=64)
    return y

def eager_attn(q, k, v):
    d = q.shape[0]
    p = torch.softmax(k @ q * d ** -0.5, dim=0)
    return p @ v

def bench(fn, *args, iters=500):
    for _ in range(20):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.time()
        for _ in range(iters):
            fn(*args)
        torch.cuda.synchronize()
        times.append((time.time() - t0) / iters * 1e9)
    times.sort()
    return int(times[len(times) // 2])

def run_op(name, eager, triton_fn, args, tol):
    ref = eager(*args)
    got = triton_fn(*args)
    err = (ref - got).abs().max().item()
    base_ns = bench(eager, *args)
    cand_ns = bench(triton_fn, *args)
    qualified = err <= tol
    print(f"{name}: err={err:.2e} tol={tol:.0e} eager={base_ns/1000:.1f}us triton={cand_ns/1000:.1f}us "
          f"speedup={base_ns/cand_ns:.2f}x qualified={qualified}")
    return {
        "op": name, "max_abs_err": err, "tolerance": tol,
        "results": [
            {"index": 0, "schedule": "eager-pytorch", "outcome": "qualified", "median_ns": base_ns},
            {"index": 1, "schedule": "triton",
             **({"outcome": "qualified", "median_ns": cand_ns} if qualified
                else {"outcome": "rejected", "reason": f"max_abs_err {err:.2e} > tol {tol:.0e}"})},
        ],
    }

results = []
x = torch.randn(8, 4096, device="cuda"); w = torch.randn(4096, device="cuda")
results.append(run_op("rmsnorm", eager_rmsnorm, triton_rmsnorm, (x, w), 1e-5))
g = torch.randn(8, 8192, device="cuda"); u = torch.randn(8, 8192, device="cuda")
results.append(run_op("swiglu", eager_swiglu, triton_swiglu, (g, u), 1e-5))
rows, k = 4096, 4096
w_int = torch.randint(-8, 8, (rows, k), device="cuda", dtype=torch.int32)
scales = torch.rand(rows, k // 32, device="cuda") * 0.02
packed = pack_q4(w_int)
xv = torch.randn(k, device="cuda")
results.append(run_op("matvec_q4", eager_q4_matvec, triton_q4_matvec, (packed, scales, xv), 1e-3))
q = torch.randn(128, device="cuda")
kk = torch.randn(4096, 128, device="cuda"); vv = torch.randn(4096, 128, device="cuda")
results.append(run_op("attn_decode", eager_attn, triton_attn, (q, kk, vv), 1e-5))

manifest = {
    "format": "lev-manifest-1",
    "provider": "cuda-triton-prototype",
    "provider_version": "m1",
    "device": torch.cuda.get_device_name(0),
    "gate_version": "gate-1",
    "fixture_digest": hashlib.sha256(b"m1-probe-seed-0").hexdigest(),
    "sample_count": 500,
    "margin_bp": 500,
    "ops": results,
}
print("MANIFEST_JSON_BEGIN")
print(json.dumps(manifest, indent=2))
print("MANIFEST_JSON_END")
