"""M2 TPU first probe: per-op dispatch vs fused step-level jit on TPU.

Question: design doc claims per-op dispatch (~55-65us floor) cannot be the
TPU execution model and fused/step-level programs are where the time is.
Measure a decode MLP block (rmsnorm -> gate/up -> silu*mul -> down) as
separate jit dispatches vs one fused jit, and a 4-block step both ways.
Also probe int8 weight-only dense (dequant inside jit) vs bf16 dense.
"""
import json, time
import jax, jax.numpy as jnp
import numpy as np

print("devices", jax.devices(), "backend", jax.default_backend(), flush=True)
H, I = 4096, 8192
rng = np.random.default_rng(0)

def bf16(*shape, scale=0.02):
    return jnp.asarray((rng.standard_normal(shape) * scale).astype(np.float32), jnp.bfloat16)

Wg, Wu = bf16(H, I), bf16(H, I)
Wd = bf16(I, H)
g = jnp.ones((H,), jnp.bfloat16)
# int8 weight-only version of gate weight: per-output-column scale
Wg_f32 = np.asarray(Wg, np.float32)
col_scale = np.abs(Wg_f32).max(axis=0) / 127.0
Wg_i8 = jnp.asarray(np.round(Wg_f32 / col_scale).astype(np.int8))
col_scale_j = jnp.asarray(col_scale.astype(np.float32))

def rmsnorm(x, g):
    xf = x.astype(jnp.float32)
    ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(ms + 1e-6) * g.astype(jnp.float32)).astype(jnp.bfloat16)

def mlp_block(x, Wg, Wu, Wd, g):
    h = rmsnorm(x, g)
    a = h @ Wg
    b = h @ Wu
    act = (jax.nn.silu(a.astype(jnp.float32)) * b.astype(jnp.float32)).astype(jnp.bfloat16)
    return x + act @ Wd

fused1 = jax.jit(mlp_block)
fused4 = jax.jit(lambda x, Wg, Wu, Wd, g: mlp_block(mlp_block(mlp_block(mlp_block(x, Wg, Wu, Wd, g), Wg, Wu, Wd, g), Wg, Wu, Wd, g), Wg, Wu, Wd, g))
# per-op pieces
j_norm = jax.jit(rmsnorm)
j_dense = jax.jit(lambda x, W: x @ W)
j_act = jax.jit(lambda a, b: (jax.nn.silu(a.astype(jnp.float32)) * b.astype(jnp.float32)).astype(jnp.bfloat16))
j_add = jax.jit(lambda x, y: x + y)
j_dense_i8 = jax.jit(lambda x, Wq, s: (x.astype(jnp.float32) @ (Wq.astype(jnp.float32) * s)).astype(jnp.bfloat16))

def per_op_block(x):
    h = j_norm(x, g)
    a = j_dense(h, Wg); b = j_dense(h, Wu)
    act = j_act(a, b)
    return j_add(x, j_dense(act, Wd))

def bench(fn, reps=50):
    for _ in range(5):
        jax.block_until_ready(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]

# correctness: fused vs float32 numpy reference for B=8
x8 = bf16(8, H, scale=1.0)
out = np.asarray(fused1(x8, Wg, Wu, Wd, g), np.float32)
def ref(x):
    xf = np.asarray(x, np.float32)
    h = xf / np.sqrt((xf**2).mean(-1, keepdims=True) + 1e-6)
    a = h @ np.asarray(Wg, np.float32); b = h @ np.asarray(Wu, np.float32)
    act = (a / (1 + np.exp(-a))) * b
    return xf + act @ np.asarray(Wd, np.float32)
err = float(np.abs(out - ref(x8)).max())
print(json.dumps({"check": "fused_vs_f32_ref_max_abs_err", "err": err}), flush=True)

weight_bytes_block = (H * I * 2) * 3  # gate+up+down bf16
for B in (1, 8, 32):
    x = bf16(B, H, scale=1.0)
    t_per = bench(lambda: per_op_block(x))
    t_fused = bench(lambda: fused1(x, Wg, Wu, Wd, g))
    t_per4 = bench(lambda: per_op_block(per_op_block(per_op_block(per_op_block(x)))))
    t_fused4 = bench(lambda: fused4(x, Wg, Wu, Wd, g))
    t_dense_bf16 = bench(lambda: j_dense(x, Wg))
    t_dense_i8 = bench(lambda: j_dense_i8(x, Wg_i8, col_scale_j))
    print(json.dumps({
        "B": B,
        "per_op_block_us": round(t_per, 1),
        "fused_block_us": round(t_fused, 1),
        "per_op_4block_us": round(t_per4, 1),
        "fused_4block_us": round(t_fused4, 1),
        "fused_block_weight_GBps": round(weight_bytes_block / (t_fused * 1e-6) / 1e9, 1),
        "dense_bf16_us": round(t_dense_bf16, 1),
        "dense_int8wo_us": round(t_dense_i8, 1),
    }), flush=True)
print("DONE", flush=True)
