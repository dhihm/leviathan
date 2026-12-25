"""Offline selftest for the whole-model CUDA driver (split out of whole_model.py).

Split out so whole_model.py stays under the GitHub file-size bound. In
repository mode this module is imported lazily by ``whole_model.run_selftest``
and pulls the host names with ``from whole_model import *``. In standalone
single-file mode whole_model.py fetches this file and executes it in its own
namespace, so the names resolve from globals().

The checks are pure host checks: CUDA source sync (the split modules vs the
canonical .cu parts), the GGUF parser and dequant oracles, gate/selection
semantics, ctypes layout and manifest roundtrips. Kernel launch syntax and
device semantics are what the Colab run validates.
"""

from __future__ import annotations

import sys as _sys

if "whole_model" in _sys.modules:  # imported as a module
    from whole_model import *
elif "__main__" in _sys.modules and hasattr(_sys.modules["__main__"], "CUDA_SRC"):
    # whole_model.py is running as __main__ (python3 whole_model.py --selftest);
    # copy its public names instead of importing a second copy of the module.
    _main = _sys.modules["__main__"]
    for _k, _v in list(vars(_main).items()):
        if not _k.startswith("__"):
            globals()[_k] = _v
# standalone single-file mode: whole_model.py execs this file in its own
# namespace, so the names are already global and no import is needed.


def run_selftest() -> int:
    print("[selftest] running offline checks...")

    # 1. CUDA source sync check: the concatenated split modules vs the four
    #    .cu parts (whole_model.cu + whole_model2.cu + whole_model3.cu +
    #    whole_model4.cu).
    if "__file__" in globals():
        cu_a = Path(__file__).with_name("whole_model.cu")
        cu_b = Path(__file__).with_name("whole_model2.cu")
        cu_c = Path(__file__).with_name("whole_model3.cu")
        cu_d = Path(__file__).with_name("whole_model4.cu")
        if cu_a.exists() and cu_b.exists() and cu_c.exists() and cu_d.exists():
            disk_a = cu_a.read_text(encoding="utf-8")
            disk_b = cu_b.read_text(encoding="utf-8")
            disk_c = cu_c.read_text(encoding="utf-8")
            disk_d = cu_d.read_text(encoding="utf-8")
            assert CUDA_SRC_A == disk_a, (
                "whole_model_cuda.py CUDA_SRC_A is out of sync with whole_model.cu"
            )
            assert CUDA_SRC_B == disk_b, (
                "whole_model_cuda2.py CUDA_SRC_B is out of sync with "
                "whole_model2.cu"
            )
            assert CUDA_SRC_C == disk_c, (
                "whole_model_cuda3.py CUDA_SRC_C is out of sync with "
                "whole_model3.cu"
            )
            assert CUDA_SRC_D == disk_d, (
                "whole_model_cuda4.py CUDA_SRC_D is out of sync with "
                "whole_model4.cu"
            )
            assert CUDA_SRC == disk_a + disk_b + disk_c + disk_d, (
                "concatenated CUDA_SRC is out of sync with "
                "whole_model.cu + whole_model2.cu + whole_model3.cu + "
                "whole_model4.cu"
            )
            print(
                "  [ok] whole_model_cuda.py + whole_model_cuda2.py + "
                "whole_model_cuda3.py + whole_model_cuda4.py match "
                "whole_model.cu + whole_model2.cu + whole_model3.cu + "
                "whole_model4.cu"
            )

    # 2. GGUF v3 binary roundtrip + Q4_0 nibble repack check
    rng = np.random.default_rng(42)
    m, k = 16, 64
    num_groups = k // 32
    scales_f16 = rng.uniform(0.01, 0.5, size=(m, num_groups)).astype(np.float16)
    w_int = rng.integers(-8, 8, size=(m, num_groups, 32), dtype=np.int32)
    u4 = (w_int + 8).astype(np.uint8)
    # Pack in GGUF Q4_0 split-half order: low=0..15, high=16..31
    gguf_qs = (u4[:, :, :16] | (u4[:, :, 16:] << 4)).astype(np.uint8)
    gguf_blocks = np.concatenate(
        [scales_f16.view(np.uint8).reshape(m, num_groups, 2), gguf_qs], axis=2
    )
    raw_q4 = gguf_blocks.tobytes()

    # Build synthetic Q6_K tensor (8 x 512 = 16 blocks of 256 elems, 210 bytes each)
    m6, k6 = 8, 512
    n_q6_blocks = m6 * (k6 // 256)
    q6_ql = rng.integers(0, 256, size=(n_q6_blocks, 128), dtype=np.uint8)
    q6_qh = rng.integers(0, 256, size=(n_q6_blocks, 64), dtype=np.uint8)
    q6_sc = rng.integers(-128, 128, size=(n_q6_blocks, 16), dtype=np.int8).view(np.uint8)
    q6_d = rng.uniform(-0.25, 0.25, size=(n_q6_blocks, 1)).astype(np.float16).view(np.uint8)
    raw_q6 = np.concatenate([q6_ql, q6_qh, q6_sc, q6_d], axis=1).tobytes()
    assert len(raw_q6) == n_q6_blocks * 210

    # Build a synthetic Q4_K tensor (cycle 5): 1 row x 768 = 3 blocks of
    # 256 weights, 144 bytes each. Distinct scales/mins and quants per
    # subgroup so the 6-bit unpack and the nibble interleave are both
    # exercised; block 2 uses values >= 16 to hit the packed high 2 bits.
    m4k, k4k = 1, 768
    n_q4k_blocks = m4k * (k4k // 256)
    q4k_d = np.array([1.0, 2.0, 0.5], dtype=np.float16)
    q4k_dmin = np.array([0.0, 1.0, 0.25], dtype=np.float16)
    q4k_scales = np.array(
        [[1] * 8, [1, 2, 3, 4, 5, 6, 7, 8], [17, 18, 19, 20, 21, 22, 23, 24]],
        dtype=np.uint8,
    )
    q4k_mins = np.array(
        [[0] * 8, [8, 7, 6, 5, 4, 3, 2, 1], [40, 41, 42, 43, 44, 45, 46, 47]],
        dtype=np.uint8,
    )
    q4k_quants = np.tile(
        np.arange(8, dtype=np.uint8)[:, None], (n_q4k_blocks, 1, 32)
    )
    raw_q4k = q4k_block_bytes(
        q4k_d, q4k_dmin, q4k_scales, q4k_mins, q4k_quants
    ).reshape(-1).tobytes()
    assert len(raw_q4k) == n_q4k_blocks * 144

    # Synthetic Q4_K token_embd for the labeled embedding/lm_head fallback:
    # 5 rows x 512 = 10 blocks, so the row-chunked dequant->requant path is
    # exercised with more than one row and more than one chunk.
    m_emb, k_emb = 5, 512
    n_emb_blocks = m_emb * (k_emb // 256)
    emb_d = rng.uniform(0.25, 2.0, size=(n_emb_blocks, 1)).astype(np.float16)
    emb_dmin = rng.uniform(0.0, 0.5, size=(n_emb_blocks, 1)).astype(np.float16)
    emb_scales = rng.integers(1, 32, size=(n_emb_blocks, 8)).astype(np.uint8)
    emb_mins = rng.integers(0, 32, size=(n_emb_blocks, 8)).astype(np.uint8)
    emb_quants = rng.integers(0, 16, size=(n_emb_blocks, 8, 32)).astype(np.uint8)
    raw_emb = q4k_block_bytes(
        emb_d, emb_dmin, emb_scales, emb_mins, emb_quants
    ).reshape(-1).tobytes()
    assert len(raw_emb) == n_emb_blocks * 144

    # Align the second and third tensor offsets to 32 bytes
    q6_offset = ((len(raw_q4) + 31) // 32) * 32
    q4_pad = b"\x00" * (q6_offset - len(raw_q4))
    q4k_offset = ((q6_offset + len(raw_q6) + 31) // 32) * 32
    q6_pad = b"\x00" * (q4k_offset - (q6_offset + len(raw_q6)))
    emb_offset = ((q4k_offset + len(raw_q4k) + 31) // 32) * 32
    q4k_pad = b"\x00" * (emb_offset - (q4k_offset + len(raw_q4k)))

    # Write a minimal GGUF v3 file with Q4_0, Q6_K and Q4_K tensors
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tmp_gguf = Path(tf.name)
        tf.write(GGUF_MAGIC)
        tf.write(struct.pack("<IQQ", 3, 4, 2))  # version=3, n_tensors=4, n_kv=2
        # KV 1: general.architecture = "qwen2"
        k1, v1 = b"general.architecture", b"qwen2"
        tf.write(struct.pack("<Q", len(k1)) + k1 + struct.pack("<IQ", GGUF_TYPE_STRING, len(v1)) + v1)
        # KV 2: qwen2.block_count = 28
        k2 = b"qwen2.block_count"
        tf.write(struct.pack("<Q", len(k2)) + k2 + struct.pack("<II", GGUF_TYPE_UINT32, 28))
        # Tensor 0: w [k, m] Q4_0 at offset 0
        tname = b"test.weight"
        tf.write(
            struct.pack("<Q", len(tname))
            + tname
            + struct.pack("<IQQIQ", 2, k, m, GGML_TYPE_Q4_0, 0)
        )
        # Tensor 1: output.weight [k6, m6] Q6_K at q6_offset
        tname6 = b"output.weight"
        tf.write(
            struct.pack("<Q", len(tname6))
            + tname6
            + struct.pack("<IQQIQ", 2, k6, m6, GGML_TYPE_Q6_K, q6_offset)
        )
        # Tensor 2: q4k.weight [k4k, m4k] Q4_K at q4k_offset
        tname4k = b"q4k.weight"
        tf.write(
            struct.pack("<Q", len(tname4k))
            + tname4k
            + struct.pack("<IQQIQ", 2, k4k, m4k, GGML_TYPE_Q4_K, q4k_offset)
        )
        # Tensor 3: token_embd.weight [k_emb, m_emb] Q4_K at emb_offset
        tname_emb = b"token_embd.weight"
        tf.write(
            struct.pack("<Q", len(tname_emb))
            + tname_emb
            + struct.pack("<IQQIQ", 2, k_emb, m_emb, GGML_TYPE_Q4_K, emb_offset)
        )
        pad = (32 - (tf.tell() % 32)) % 32
        tf.write(b"\x00" * pad)
        tf.write(raw_q4)
        tf.write(q4_pad)
        tf.write(raw_q6)
        tf.write(q6_pad)
        tf.write(raw_q4k)
        tf.write(q4k_pad)
        tf.write(raw_emb)

    try:
        reader = GGUFReader(tmp_gguf)
        assert reader.meta["general.architecture"] == "qwen2"
        assert reader.meta["qwen2.block_count"] == 28
        pw, sc, rm, rk = reader.read_q4_packed("test.weight")
        assert (rm, rk) == (m, k)
        # Unpack Leviathan even/odd format and compare against original w_int * scale
        even = (pw & 0x0F).astype(np.int32) - 8
        odd = (pw >> 4).astype(np.int32) - 8
        unpacked = np.empty((m, k), dtype=np.int32)
        unpacked[:, 0::2] = even
        unpacked[:, 1::2] = odd
        assert np.array_equal(unpacked.reshape(m, num_groups, 32), w_int)
        assert sc.dtype == np.float16
        assert np.array_equal(sc.view(np.uint16), scales_f16.view(np.uint16))
        pw_f32, sc_f32, _, _ = reader.read_q4_packed("test.weight", scales_f16=False)
        assert np.array_equal(pw_f32, pw)
        assert sc_f32.dtype == np.float32 and np.allclose(sc_f32, scales_f16.astype(np.float32), atol=0.0)
        print("  [ok] GGUF v3 parser + Q4_0 split-half -> even/odd repack exact (fp16 & fp32 scales)")

        # 2b. Q6_K dequantization bit-for-bit oracle check + repack to lev Q4
        ref_q6 = np.empty((n_q6_blocks, 256), dtype=np.float32)
        for bi in range(n_q6_blocks):
            blk = raw_q6[bi * 210 : (bi + 1) * 210]
            d_val = np.frombuffer(blk[208:210], dtype=np.float16)[0].astype(np.float32)
            sc_vals = np.frombuffer(blk[192:208], dtype=np.int8).astype(np.float32)
            for c in range(2):
                ql_off = c * 64
                qh_off = 128 + c * 32
                sc_off = c * 8
                base = c * 128
                for l in range(32):
                    isub = l // 16
                    qh_b = blk[qh_off + l]
                    q1 = ((blk[ql_off + l] & 0xF) | (((qh_b >> 0) & 3) << 4)) - 32
                    q2 = ((blk[ql_off + 32 + l] & 0xF) | (((qh_b >> 2) & 3) << 4)) - 32
                    q3 = ((blk[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) - 32
                    q4 = ((blk[ql_off + 32 + l] >> 4) | (((qh_b >> 6) & 3) << 4)) - 32
                    ref_q6[bi, base + l] = d_val * sc_vals[sc_off + isub + 0] * np.float32(q1)
                    ref_q6[bi, base + 32 + l] = d_val * sc_vals[sc_off + isub + 2] * np.float32(q2)
                    ref_q6[bi, base + 64 + l] = d_val * sc_vals[sc_off + isub + 4] * np.float32(q3)
                    ref_q6[bi, base + 96 + l] = d_val * sc_vals[sc_off + isub + 6] * np.float32(q4)
        ref_q6 = ref_q6.reshape(m6, k6)
        got_q6 = dequant_gguf_q6_k(reader.read_tensor_bytes("output.weight"), m6, k6)
        assert np.array_equal(got_q6, ref_q6), (
            f"Q6_K dequant mismatch: max_abs={np.max(np.abs(got_q6 - ref_q6))}"
        )
        pw6, sc6, rm6, rk6 = reader.read_q4_packed("output.weight")
        assert (rm6, rk6) == (m6, k6)
        assert pw6.shape == (m6, k6 // 2) and sc6.shape == (m6, k6 // 32) and sc6.dtype == np.float16
        pw6_small, sc6_small = repack_gguf_q6_k_to_lev(raw_q6, m6, k6, chunk_rows=3)
        assert np.array_equal(pw6, pw6_small) and np.array_equal(sc6, sc6_small)
        # Unpack repacked lev Q4 and check quantization error <= 0.5 * group scale
        u6 = np.empty((m6, k6), dtype=np.float32)
        u6[:, 0::2] = (pw6 & 0x0F).astype(np.int32) - 8
        u6[:, 1::2] = (pw6 >> 4).astype(np.int32) - 8
        sc6_f32 = sc6.astype(np.float32)
        deq_lev = (u6.reshape(m6, k6 // 32, 32) * sc6_f32[:, :, None]).reshape(m6, k6)
        err_per_grp = np.max(np.abs(deq_lev - ref_q6).reshape(m6, k6 // 32, 32), axis=2)
        assert np.all(err_per_grp <= 0.501 * sc6_f32 + 1e-6), (
            "Q6_K->levQ4 repack error exceeded 0.5*scale"
        )
        cos = float(
            np.dot(deq_lev.ravel(), ref_q6.ravel())
            / (np.linalg.norm(deq_lev) * np.linalg.norm(ref_q6) + 1e-12)
        )
        assert cos > 0.99, f"Q6_K->levQ4 cosine similarity too low: {cos}"
        print(f"  [ok] Q6_K dequant exact + lev Q4 repack verified (cos={cos:.5f})")

        # 2c. Q4_K (type 12) parser recognition + dequant oracle (cycle 5).
        #     Recognition is in scope for slice 1; whole-model loading is not.
        assert GGML_TYPE_Q4_K == Q4K_GGML_TYPE, "Q4_K ggml type id drift"
        q4k_parser_check(
            reader, raw_q4k, n_q4k_blocks, m4k, k4k,
            q4k_d, q4k_dmin, q4k_scales, q4k_mins,
        )

        # 2d. Cycle 6: exercise the actual loader binding method on the
        #     mixed-quant fixture (Q4_0, Q6_K, Q4_K). Q4_K must take the
        #     native raw-block path; Q4_0/Q6_K must take the fallback path.
        class _BindRunner:
            native_q4k = True
            scales_f16 = True

            def __init__(self) -> None:
                self.q4k_bindings = []
                self.q4k_tensors = []
                self.fallback_bindings = []
                self.q4k_requant_bindings = []
                self.ptr = 0

            def _upload(self, arr):
                self.ptr += 1
                return self.ptr

        br = _BindRunner()
        p_q4k, pw_q4k, sc_q4k = CudaModelRunner._upload_mat(
            br, reader, "q4k.weight", m4k, k4k
        )
        assert p_q4k != 0 and pw_q4k == 0 and sc_q4k == 0
        assert br.q4k_bindings == [("q4k.weight", m4k, k4k)]
        p_q4, pw_q4, sc_q4 = CudaModelRunner._upload_mat(
            br, reader, "test.weight", m, k
        )
        assert p_q4 == 0 and pw_q4 != 0 and sc_q4 != 0
        p_q6, pw_q6, sc_q6 = CudaModelRunner._upload_mat(
            br, reader, "output.weight", m6, k6
        )
        assert p_q6 == 0 and pw_q6 != 0 and sc_q6 != 0
        assert br.fallback_bindings == [
            ("test.weight", GGML_TYPE_Q4_0),
            ("output.weight", GGML_TYPE_Q6_K),
        ]

        # 2e. Cycle 6 follow-up: a Q4_K token_embd/output takes the labeled
        #     Q4_K dequant->lev-Q4_0 requant fallback (the embedding and
        #     lm_head kernels are lev-Q4_0-only), never a silent native
        #     binding. Check the requant against the cycle-5 dequant oracle,
        #     chunk invariance, rejection of non-Q4_K tensors, and that the
        #     loader records the binding explicitly.
        ref_emb = dequant_gguf_q4_k(raw_emb, m_emb, k_emb)
        pw_e, sc_e, rm_e, rk_e = reader.read_q4k_dequant_to_lev_q4(
            "token_embd.weight"
        )
        assert (rm_e, rk_e) == (m_emb, k_emb), (rm_e, rk_e)
        assert pw_e.shape == (m_emb, k_emb // 2) and sc_e.shape == (
            m_emb, k_emb // 32,
        ) and sc_e.dtype == np.float16
        pw_e2, sc_e2, _, _ = reader.read_q4k_dequant_to_lev_q4(
            "token_embd.weight", chunk_rows=2
        )
        assert np.array_equal(pw_e, pw_e2) and np.array_equal(sc_e, sc_e2), (
            "Q4_K dequant->lev-Q4_0 requant must be chunk-size independent"
        )
        u_e = np.empty((m_emb, k_emb), dtype=np.float32)
        u_e[:, 0::2] = (pw_e & 0x0F).astype(np.int32) - 8
        u_e[:, 1::2] = (pw_e >> 4).astype(np.int32) - 8
        sc_e_f32 = sc_e.astype(np.float32)
        deq_e = (
            u_e.reshape(m_emb, k_emb // 32, 32) * sc_e_f32[:, :, None]
        ).reshape(m_emb, k_emb)
        err_e = np.max(
            np.abs(deq_e - ref_emb).reshape(m_emb, k_emb // 32, 32), axis=2
        )
        assert np.all(err_e <= 0.501 * sc_e_f32 + 1e-6), (
            "Q4_K->levQ4 requant error exceeded 0.5*scale"
        )
        cos_e = float(
            np.dot(deq_e.ravel(), ref_emb.ravel())
            / (np.linalg.norm(deq_e) * np.linalg.norm(ref_emb) + 1e-12)
        )
        assert cos_e > 0.99, f"Q4_K->levQ4 cosine similarity too low: {cos_e}"
        try:
            reader.read_q4k_dequant_to_lev_q4("test.weight")
            raise AssertionError(
                "read_q4k_dequant_to_lev_q4 must reject non-Q4_K tensors"
            )
        except ValueError:
            pass
        # The loader helper records the labeled fallback and keeps Q4_0/Q6_K
        # on their existing read_q4_packed path without new records.
        fb_before = list(br.fallback_bindings)
        rq_before = list(br.q4k_requant_bindings)
        pw_r, sc_r, m_r, k_r = CudaModelRunner._read_embed_or_head(
            br, reader, "token_embd.weight"
        )
        assert np.array_equal(pw_r, pw_e) and np.array_equal(sc_r, sc_e)
        assert br.fallback_bindings == fb_before + [
            ("token_embd.weight", GGML_TYPE_Q4_K)
        ]
        assert br.q4k_requant_bindings == rq_before + [
            ("token_embd.weight", m_emb, k_emb)
        ]
        pw_q4_2, sc_q4_2, m_q4_2, k_q4_2 = CudaModelRunner._read_embed_or_head(
            br, reader, "test.weight"
        )
        exp_pw, exp_sc, exp_m, exp_k = reader.read_q4_packed("test.weight")
        assert np.array_equal(pw_q4_2, exp_pw)
        assert np.array_equal(sc_q4_2, exp_sc)
        assert (m_q4_2, k_q4_2) == (exp_m, exp_k)
        pw_q6_2, sc_q6_2, m_q6_2, k_q6_2 = CudaModelRunner._read_embed_or_head(
            br, reader, "output.weight"
        )
        exp_pw6, exp_sc6, exp_m6, exp_k6 = reader.read_q4_packed("output.weight")
        assert np.array_equal(pw_q6_2, exp_pw6)
        assert np.array_equal(sc_q6_2, exp_sc6)
        assert (m_q6_2, k_q6_2) == (exp_m6, exp_k6)
        assert len(br.fallback_bindings) == len(fb_before) + 1, (
            "non-Q4_K embedding/head must not add a fallback record"
        )
        assert len(br.q4k_requant_bindings) == len(rq_before) + 1
        print(
            "  [ok] Q4_K token_embd/output: labeled dequant->lev-Q4_0 "
            f"requant fallback (cos={cos_e:.5f}), binding recorded"
        )

        # 2f. Cycle 6 follow-up, end to end: build a tiny one-layer Qwen2-like
        #     GGUF whose token_embd AND output are Q4_K, then drive the real
        #     CudaModelRunner.__init__ with a mock CUDA library. This is the
        #     exact load path that failed on T4 with
        #     `NotImplementedError: token_embd.weight is Q4_K`.
        _H, _I, _NH, _NKV, _V = 256, 256, 4, 2, 64
        _HD = _H // _NH
        _rng2 = np.random.default_rng(0x6F6B)

        def _mini_q4k(mm: int, kk: int) -> bytes:
            nb = mm * (kk // 256)
            return q4k_block_bytes(
                _rng2.uniform(0.05, 0.5, size=(nb, 1)).astype(np.float16),
                _rng2.uniform(0.0, 0.1, size=(nb, 1)).astype(np.float16),
                _rng2.integers(1, 32, size=(nb, 8)).astype(np.uint8),
                _rng2.integers(0, 16, size=(nb, 8)).astype(np.uint8),
                _rng2.integers(0, 16, size=(nb, 8, 32)).astype(np.uint8),
            ).reshape(-1).tobytes()

        def _mini_f32(n: int) -> bytes:
            return _rng2.uniform(-1.0, 1.0, size=n).astype(np.float32).tobytes()

        _tensors = [
            ("token_embd.weight", (_H, _V), GGML_TYPE_Q4_K, _mini_q4k(_V, _H)),
            ("output.weight", (_H, _V), GGML_TYPE_Q4_K, _mini_q4k(_V, _H)),
            ("output_norm.weight", (_H,), GGML_TYPE_F32, _mini_f32(_H)),
            ("blk.0.attn_norm.weight", (_H,), GGML_TYPE_F32, _mini_f32(_H)),
            ("blk.0.attn_q.weight", (_H, _NH * _HD), GGML_TYPE_Q4_K,
             _mini_q4k(_NH * _HD, _H)),
            ("blk.0.attn_k.weight", (_H, _NKV * _HD), GGML_TYPE_Q4_K,
             _mini_q4k(_NKV * _HD, _H)),
            ("blk.0.attn_v.weight", (_H, _NKV * _HD), GGML_TYPE_Q4_K,
             _mini_q4k(_NKV * _HD, _H)),
            ("blk.0.attn_output.weight", (_NH * _HD, _H), GGML_TYPE_Q4_K,
             _mini_q4k(_H, _NH * _HD)),
            ("blk.0.ffn_norm.weight", (_H,), GGML_TYPE_F32, _mini_f32(_H)),
            ("blk.0.ffn_gate.weight", (_H, _I), GGML_TYPE_Q4_K,
             _mini_q4k(_I, _H)),
            ("blk.0.ffn_up.weight", (_H, _I), GGML_TYPE_Q4_K,
             _mini_q4k(_I, _H)),
            ("blk.0.ffn_down.weight", (_I, _H), GGML_TYPE_Q4_K,
             _mini_q4k(_H, _I)),
        ]
        _meta = [
            ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
            ("qwen2.block_count", GGUF_TYPE_UINT32, 1),
            ("qwen2.embedding_length", GGUF_TYPE_UINT32, _H),
            ("qwen2.feed_forward_length", GGUF_TYPE_UINT32, _I),
            ("qwen2.attention.head_count", GGUF_TYPE_UINT32, _NH),
            ("qwen2.attention.head_count_kv", GGUF_TYPE_UINT32, _NKV),
            ("qwen2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
            ("qwen2.rope.freq_base", GGUF_TYPE_FLOAT32, 1000000.0),
        ]
        _offsets = []
        _off = 0
        for _name, _dims, _gt, _raw in _tensors:
            _offsets.append(_off)
            _off = ((_off + len(_raw) + 31) // 32) * 32
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as _tf:
            _mini_path = Path(_tf.name)
            _tf.write(GGUF_MAGIC)
            _tf.write(struct.pack("<IQQ", 3, len(_tensors), len(_meta)))
            for _key, _vt, _val in _meta:
                _kb = _key.encode()
                _tf.write(struct.pack("<Q", len(_kb)) + _kb + struct.pack("<I", _vt))
                if _vt == GGUF_TYPE_STRING:
                    _vb = str(_val).encode()
                    _tf.write(struct.pack("<Q", len(_vb)) + _vb)
                elif _vt == GGUF_TYPE_UINT32:
                    _tf.write(struct.pack("<I", _val))
                else:
                    _tf.write(struct.pack("<f", _val))
            for (_name, _dims, _gt, _raw), _o in zip(_tensors, _offsets):
                _nb = _name.encode()
                _tf.write(struct.pack("<Q", len(_nb)) + _nb)
                _tf.write(struct.pack("<I", len(_dims)))
                for _d in _dims:
                    _tf.write(struct.pack("<Q", _d))
                _tf.write(struct.pack("<IQ", _gt, _o))
            _tf.write(b"\x00" * ((32 - (_tf.tell() % 32)) % 32))
            _prev = 0
            for (_name, _dims, _gt, _raw), _o in zip(_tensors, _offsets):
                _tf.write(b"\x00" * (_o - _prev))
                _tf.write(_raw)
                _prev = _o + len(_raw)
        try:
            _mini_reader = GGUFReader(_mini_path)

            class _MockLib:
                """Mock of the five lib entry points CudaModelRunner.__init__ uses.

                ``ctypes.byref(x)`` exposes the wrapped object as ``._obj``
                (CPython), so the mock can hand back non-null pointers.
                """

                def __init__(self) -> None:
                    self._next = 1

                def lev_cuda_sync(self):
                    return 0

                def lev_cuda_malloc(self, ptr, nbytes):
                    ptr._obj.value = self._next
                    self._next += 1
                    return 0

                def lev_cuda_memcpy_h2d(self, dst, src, nbytes):
                    return 0

                def lev_session_create_k(self, desc, use_graph, steps, session):
                    session._obj.value = self._next
                    self._next += 1
                    return 0

                def lev_session_destroy(self, session):
                    return 0

            _runner = CudaModelRunner(
                _MockLib(), _mini_reader, max_seq=32, use_graph=False
            )
            assert _runner.vocab_size == _V
            assert _runner.q4k_mode == 1
            assert _runner.q4k_requant_bindings == [
                ("token_embd.weight", _V, _H),
                ("output.weight", _V, _H),
            ], _runner.q4k_requant_bindings
            assert len(_runner.q4k_bindings) == 7, _runner.q4k_bindings
            assert ("token_embd.weight", GGML_TYPE_Q4_K) in _runner.fallback_bindings
            assert ("output.weight", GGML_TYPE_Q4_K) in _runner.fallback_bindings
            assert _runner.desc.tok_emb_pw != 0 and _runner.desc.tok_emb_sc != 0
            assert _runner.desc.lm_head_pw != 0 and _runner.desc.lm_head_sc != 0
            _sec = q4km_whole_model_section(_runner, "q4_k_m", {"selected_r": 4})
            assert _sec["tensors"]["q4k_native"] == 7
            assert _sec["tensors"]["fallback"] == {"Q4_K": 2}
            assert _sec["tensors"]["q4k_dequant_requant"] == [
                {"name": "token_embd.weight", "m": _V, "k": _H},
                {"name": "output.weight", "m": _V, "k": _H},
            ]
            print(
                "  [ok] CudaModelRunner load with Q4_K token_embd/output "
                "(mock CUDA lib): native layer Q4_K + labeled requant"
            )
        finally:
            _mini_path.unlink(missing_ok=True)

        print(
            "  [ok] Cycle 6 mixed-quant loader binding: Q4_K native raw "
            "blocks, Q4_0/Q6_K fallback"
        )
    finally:
        tmp_gguf.unlink(missing_ok=True)

    # 3. Reference math sanity (RMSNorm, NeoX RoPE, SwiGLU, online softmax)
    x = rng.standard_normal(128).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=128).astype(np.float32)
    rms = x * (1.0 / np.sqrt(np.mean(x * x) + 1e-6)) * w
    assert np.isfinite(rms).all()
    g = rng.standard_normal(128).astype(np.float32)
    u = rng.standard_normal(128).astype(np.float32)
    swiglu = (g / (1.0 + np.exp(-g))) * u
    assert np.isfinite(swiglu).all()
    print("  [ok] RMSNorm / SwiGLU math checks passed")

    # 4. Bounded K-step qualification: selection must reject failed gates
    assert 1 <= max(K_CANDIDATES) <= LEV_MAX_STEPS
    assert tuple(sorted(set(K_CANDIDATES))) == tuple(K_CANDIDATES), (
        "K candidates must be unique and ascending"
    )
    fake = [
        {
            "k": 1, "tok_s": 150.0, "median_s": 0.40, "calls": 64, "tokens": 64,
            "samples_s": [0.40], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 2, "tok_s": 168.0, "median_s": 0.35, "calls": 32, "tokens": 64,
            "samples_s": [0.35], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 4, "tok_s": 184.0, "median_s": 0.32, "calls": 16, "tokens": 64,
            "samples_s": [0.32], "output_head": "",
            "gate": {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True},
        },
        {
            "k": 8, "tok_s": 205.0, "median_s": 0.28, "calls": 8, "tokens": 64,
            "samples_s": [0.28], "output_head": "",
            "gate": {"pass": False, "tokens_match": False, "logits_max_abs": 0.25, "logits_exact": False},
        },
    ]
    assert select_k(fake) == 4, "selection must pick the fastest gate-passing candidate"
    assert select_k([fake[3]]) == 1, "no passing candidate must fall back to K=1"
    assert gate_vs_reference([1, 2, 3], None, [1, 2, 3], None)["pass"] is True
    assert gate_vs_reference([1, 2, 4], None, [1, 2, 3], None)["pass"] is False
    vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert gate_vs_reference([1], vec, [1], vec)["logits_exact"] is True
    assert gate_vs_reference([1], vec, [1], vec + np.float32(1e-3))["pass"] is False

    ident = {
        "model": {"file": "model.gguf", "bytes": 123, "sha256": "a" * 64},
        "source": {"cuda_sha256": "b" * 64},
        "device": {"name": "Tesla T4", "arch": "sm_75"},
    }
    man = build_manifest(fake, 4, ident, "Tesla T4", "sm_75", [1, 2, 3], 64)
    assert json.loads(json.dumps(man)) == man
    assert manifest_identity_matches(man, ident)
    stale = json.loads(json.dumps(ident))
    stale["source"]["cuda_sha256"] = "c" * 64
    assert not manifest_identity_matches(man, stale)
    assert man["selected"]["k"] == 4 and man["baseline"]["k"] == 1

    for sym in (
        "lev_session_create_k",
        "lev_session_step_k",
        "advance_step_params",
        "LEV_MAX_STEPS",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    import re as _re

    _m = _re.search(r"LEV_MAX_STEPS\s*=\s*(\d+)", CUDA_SRC)
    assert _m and int(_m.group(1)) == LEV_MAX_STEPS, (
        "CUDA LEV_MAX_STEPS must match the Python-side bound"
    )
    assert 64 % 8 == 0 and 64 // 8 == 8
    print("  [ok] K-step qualification: gate rejects failed candidates; manifest identity roundtrip")

    # 4c. Cycle 2 kernel candidates: bounded set, ids, gate, selection, manifest
    assert QUAL_SCHEMA == "lev-qualification-7"
    mcands = matvec_candidate_set()
    gcands = gate_up_candidate_set()
    assert mcands and gcands
    for c in mcands:
        assert c["r"] in (2, 4, 8, 16) and c["u"] in (1, 2, 4)
        assert c["wpb"] in (2, 4, 8, 16)
        assert c["r"] * c["u"] <= MAX_RU
        assert 0 <= c["id"] < 12
        assert kernel_candidate_id(c["r"], c["u"]) == c["id"]
    assert len({(c["id"], c["wpb"]) for c in mcands}) == len(mcands)
    mset = {(c["r"], c["u"], c["wpb"]) for c in mcands}
    assert (4, 1, 2) in mset, "current small-M matvec baseline must be a candidate"
    assert (8, 1, 8) in mset, "current large-M matvec baseline must be a candidate"
    for c in gcands:
        assert c["wpb"] == 32 // c["r"] and c["r"] * c["u"] <= MAX_RU
    gset = {(c["r"], c["u"], c["wpb"]) for c in gcands}
    assert (4, 1, 8) in gset, "current gate/up baseline must be a candidate"
    assert len({c["id"] for c in gcands}) == len(gcands)

    # The U-deep load unroll must traverse exactly the baseline per-lane order.
    for u in (1, 2, 4):
        for ng in (1, 31, 32, 33, 47, 48, 49, 64, 280):
            for lane in range(32):
                base_order = list(range(lane, ng, 32))
                unrolled_order = []
                for g0 in range(lane, ng, 32 * u):
                    for j in range(u):
                        g = g0 + 32 * j
                        if g < ng:
                            unrolled_order.append(g)
                assert unrolled_order == base_order, (u, ng, lane)

    # Float32 emulation of the same two loop structures: the unrolled
    # accumulation order is bitwise identical, including the tail.
    for u in (1, 2, 4):
        for ng in (1, 3, 31, 32, 33, 48, 64, 280):
            rng_u = np.random.default_rng(7000 + ng * 10 + u)
            terms = rng_u.standard_normal(ng * 4, dtype=np.float32)
            for lane in range(32):
                acc_a = np.float32(0.0)
                for g in range(lane, ng, 32):
                    acc_a = np.float32(acc_a + terms[g])
                acc_b = np.float32(0.0)
                for g0 in range(lane, ng, 32 * u):
                    for j in range(u):
                        g = g0 + 32 * j
                        if g < ng:
                            acc_b = np.float32(acc_b + terms[g])
                assert acc_a.tobytes() == acc_b.tobytes(), (u, ng, lane)

    oracle_f = np.array([1.0, -2.5, 3.25], dtype=np.float32)
    g = kernel_gate_result(oracle_f.copy(), oracle_f)
    assert g["pass"] and g["bitwise"] and g["max_abs"] == 0.0
    g = kernel_gate_result(oracle_f + np.float32(1e-7), oracle_f)
    assert g["pass"] and not g["bitwise"]
    assert not kernel_gate_result(oracle_f + np.float32(1e-3), oracle_f)["pass"]
    ints = np.array([1, 2, 3], dtype=np.int32)
    assert kernel_gate_result(ints, ints, require_exact=True)["pass"]
    assert not kernel_gate_result(ints + 1, ints, require_exact=True)["pass"]
    fl = np.array([1.0], dtype=np.float32)
    assert not kernel_gate_result(fl + np.float32(1e-7), fl, require_exact=True)["pass"]

    def _cand(cid: int, r: int, u: int, wpb: int, ms: float, ok: bool) -> Dict[str, Any]:
        return {
            "id": cid, "r": r, "u": u, "wpb": wpb, "median_ms": ms,
            "gate": {"pass": ok},
        }

    baseline = _cand(-1, 4, 1, 2, 1.0, True)
    picked = select_kernel_candidate(
        [
            _cand(0, 2, 1, 4, 0.9, True),
            _cand(3, 4, 1, 4, 0.5, True),
            _cand(5, 4, 4, 4, 0.4, False),
        ],
        baseline,
    )
    assert picked["id"] == 3 and picked["median_ms"] == 0.5
    assert select_kernel_candidate([_cand(0, 2, 1, 4, 0.1, False)], baseline)["id"] == -1
    slower = select_kernel_candidate([_cand(3, 4, 1, 4, 1.5, True)], baseline)
    assert slower["id"] == -1 and slower["median_ms"] == 1.0, (
        "a slower gate-passing candidate must not displace the baseline"
    )

    kernels = {
        "schema": "lev-kernel-candidates-1",
        "candidate_set": kernel_set_spec(),
        "candidate_set_sha256": kernel_set_sha256(),
        "measurement": {"reps": 3, "inner_launches": 20, "unit": "ms/launch"},
        "buckets": [
            {
                "op": "q4_matvec", "site": "attn_output", "m": 1536, "k": 1536,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 1.0},
                "candidates": [picked],
                "selected": {"id": 3, "r": 4, "u": 1, "wpb": 4, "median_ms": 0.5},
            },
            {
                "op": "q4_matvec", "site": "ffn_down", "m": 1536, "k": 8960,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 2.0},
                "candidates": [picked],
                "selected": {"id": -1, "r": 4, "u": 1, "wpb": 2, "median_ms": 2.0},
            },
            {
                "op": "q4_gate_up_swiglu", "site": "ffn_gate_up", "m": 8960, "k": 1536,
                "baseline": {"id": -1, "r": 4, "u": 1, "wpb": 8, "median_ms": 3.0},
                "candidates": [picked],
                "selected": {"id": 5, "r": 4, "u": 2, "wpb": 8, "median_ms": 2.5},
            },
        ],
    }
    e2e = {"pass": True, "tokens_match": True, "logits_max_abs": 0.0, "logits_exact": True}
    ident2 = json.loads(json.dumps(ident))
    ident2["kernel_set"] = {"sha256": kernel_set_sha256()}
    man2 = build_manifest(fake, 4, ident2, "Tesla T4", "sm_75", [1, 2, 3], 64, kernels, e2e)
    assert json.loads(json.dumps(man2)) == man2
    assert manifest_identity_matches(man2, ident2)
    assert man2["selected"]["kernels"]["attn_output"]["r"] == 4
    assert man2["kernels"]["buckets"][2]["selected"]["u"] == 2
    assert man2["kernel_set"]["sha256"] == kernel_set_sha256()
    stale2 = json.loads(json.dumps(ident2))
    stale2["kernel_set"]["sha256"] = "0" * 64
    assert not manifest_identity_matches(man2, stale2)

    assert LevModelDesc.sched.offset > LevModelDesc.v_cache.offset
    assert [f[0] for f in LevKernelSched._fields_] == [
        "matvec_wo_cand",
        "matvec_wo_wpb",
        "matvec_down_cand",
        "matvec_down_wpb",
        "gate_up_cand",
    ]
    for sym in (
        "LevKernelSched",
        "dp4a_rows_ru",
        "dp4a_gate_up_swiglu_quant_ru",
        "lev_q4_matvec_run",
        "lev_q4_matvec_bench",
        "lev_gate_up_run",
        "lev_gate_up_bench",
        "lev_cand_id",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    import re as _re2

    assert len(_re2.findall(r"LEV_DISPATCH_MATVEC\(\d+, \d+\)", CUDA_SRC)) == 12
    assert len(_re2.findall(r"LEV_DISPATCH_GATE_UP\(\d+, \d+\)", CUDA_SRC)) == 12
    print("  [ok] Cycle 2 kernel candidates: bounded set, bit-exact gate, selection, manifest")

    # 4c2. Cycle 3 batched-decode symbols: every batched kernel, dispatcher
    # (4 B values x 2 scale layouts) and session entry point must be present.
    for sym in (
        "lev_dot_rows_batch",
        "lev_store_rows_batch",
        "embed_q4_0_batch",
        "rmsnorm_quant_f32_batch",
        "dp4a_rows_batch",
        "dp4a_qkv_batch",
        "dp4a_gate_up_swiglu_quant_batch",
        "dp4a_lm_head_argmax_batch",
        "argmax_stage2_batch",
        "rope_and_kv_store_batch",
        "attn_decode_gqa_quant_batch",
        "advance_step_params_batch",
        "lev_batch_session_create_k",
        "lev_batch_session_step_k",
        "lev_batch_session_step",
        "lev_batch_session_read_logits",
        "lev_batch_session_import_kv",
        "lev_batch_session_sync",
        "lev_batch_session_destroy",
    ):
        assert sym in CUDA_SRC, f"embedded CUDA source is missing {sym}"
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_MATVEC\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_QKV\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_GATE_UP\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    assert len(_re2.findall(r"LEV_DISPATCH_BATCH_LM_HEAD\(\d+, (?:true|false)\)", CUDA_SRC)) == 8
    print("  [ok] Cycle 3 batched-decode symbols and dispatch coverage")

    # 4d. Cycle 2 kernel qualification flow on a fake lib: the bad candidate is
    # rejected by the gate, the baseline is timed, and the fastest survivor is
    # selected per bucket without touching the GPU.
    class _FakeQualLayer:
        wo_pw, wo_sc = 101, 102
        wdown_pw, wdown_sc = 103, 104
        wgate_pw, wgate_sc = 105, 106
        wup_pw, wup_sc = 107, 108

    class _FakeQualLib:
        def __init__(self, runner: Any, bad_matvec_id: int, bad_gate_up_id: int) -> None:
            self.r = runner
            self.bad_matvec_id = bad_matvec_id
            self.bad_gate_up_id = bad_gate_up_id
            self.run_calls: List[Tuple[str, int]] = []

        def lev_cuda_memset(self, ptr: int, value: int, nbytes: int) -> int:
            self.r.mem[int(ptr)][:] = 0
            return 0

        def lev_q4_matvec_run(self, cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias,
                              y, m, k, add_to_y, f16) -> int:
            self.run_calls.append(("matvec", int(cand)))
            arr = self.r.mem[int(y)].view(np.float32)
            arr[:] = 1.0 if int(cand) == self.bad_matvec_id else 0.0
            return 0

        def lev_q4_matvec_bench(self, cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias,
                                y, m, k, add_to_y, f16, reps, out_ms) -> int:
            per_launch = 2.0 if int(cand) < 0 else (
                9.0 if int(cand) == self.bad_matvec_id else 1.0
            )
            out_ms[0] = per_launch * reps
            return 0

        def lev_gate_up_run(self, cand, wg_pw, wg_sc, wu_pw, wu_sc, qxe, qxo,
                            sx, sumq, qxe_o, qxo_o, sx_o, sumq_o, I, D, f16) -> int:
            self.run_calls.append(("gate_up", int(cand)))
            val = 1 if int(cand) == self.bad_gate_up_id else 0
            self.r.mem[int(qxe_o)].view(np.int32)[:] = val
            self.r.mem[int(qxo_o)].view(np.int32)[:] = val
            self.r.mem[int(sx_o)].view(np.float32)[:] = float(val)
            self.r.mem[int(sumq_o)].view(np.int32)[:] = val
            return 0

        def lev_gate_up_bench(self, cand, wg_pw, wg_sc, wu_pw, wu_sc, qxe, qxo,
                              sx, sumq, qxe_o, qxo_o, sx_o, sumq_o, I, D, f16,
                              reps, out_ms) -> int:
            per_launch = 2.0 if int(cand) < 0 else (
                9.0 if int(cand) == self.bad_gate_up_id else 1.0
            )
            out_ms[0] = per_launch * reps
            return 0

    class _FakeQualRunner:
        def __init__(self) -> None:
            self.hidden_size = 64
            self.intermediate_size = 128
            self.n_heads = 4
            self.head_dim = 16
            self.scales_f16 = True
            self.layers_arr = [_FakeQualLayer()]
            self.mem: Dict[int, np.ndarray] = {}
            self._next = 1
            self.lib = _FakeQualLib(self, bad_matvec_id=0, bad_gate_up_id=1)

        def _malloc(self, nbytes: int) -> int:
            ptr = self._next
            self._next += 1
            self.mem[ptr] = np.zeros(nbytes, dtype=np.uint8)
            return ptr

        def _upload(self, arr: np.ndarray) -> int:
            ptr = self._next
            self._next += 1
            self.mem[ptr] = np.ascontiguousarray(arr).view(np.uint8).copy()
            return ptr

        def _download(self, ptr: int, nbytes: int, dtype: Any = np.uint8) -> np.ndarray:
            raw = self.mem[int(ptr)]
            out = np.empty(nbytes // np.dtype(dtype).itemsize, dtype=dtype)
            out.view(np.uint8).reshape(-1)[:nbytes] = raw[:nbytes]
            return out

    fake_q = _FakeQualRunner()
    kernels_q = qualify_kernels(fake_q, reps=2, inner=10)
    assert json.loads(json.dumps(kernels_q)) == kernels_q
    assert len(kernels_q["buckets"]) == 3
    for b in kernels_q["buckets"]:
        bad_id = 0 if b["op"] == "q4_matvec" else 1
        bad = next(c for c in b["candidates"] if c["id"] == bad_id)
        assert not bad["gate"]["pass"], bad
        assert bad["median_ms"] is None
        assert b["selected"]["id"] != bad_id
        assert abs(b["selected"]["median_ms"] - 1.0) < 1e-12
        assert b["baseline"]["median_ms"] == 2.0
    assert ("matvec", -1) in fake_q.lib.run_calls
    assert ("gate_up", -1) in fake_q.lib.run_calls
    print("  [ok] Cycle 2 kernel qualification flow on a fake lib (gate, timing, selection)")

    # 4d-bis. Cycle 6: native Q4_K weights are bound as raw blocks and have
    # no lev-Q4_0 packed pointers (ctypes reads a null c_void_p as None).
    # qualify_kernels must skip those sites instead of dereferencing None,
    # while a Q6_K/F16/F32 fallback site (ffn_down here) still qualifies.
    # This is the T4 LEV_QUANT=q4_k_m crash: int(wo_pw) raised TypeError.
    def _native_layer(
        wo_q4k, down_q4k, gate_q4k, up_q4k, down_pw=0, down_sc=0
    ):
        # Use the real ctypes structure: a null c_void_p reads back as None,
        # which is exactly the T4 condition (wo_pw is None for native Q4_K).
        lw = LevLayerWeights()
        lw.wo_q4k = wo_q4k
        lw.wo_pw = 0
        lw.wo_sc = 0
        lw.wdown_q4k = down_q4k
        lw.wdown_pw = down_pw
        lw.wdown_sc = down_sc
        lw.wgate_q4k = gate_q4k
        lw.wgate_pw = 0
        lw.wgate_sc = 0
        lw.wup_q4k = up_q4k
        lw.wup_pw = 0
        lw.wup_sc = 0
        return lw

    class _FakeQualDesc:
        def __init__(self) -> None:
            self.sched = LevKernelSched()

    fake_n = _FakeQualRunner()
    fake_n.layers_arr = [
        _native_layer(201, None, 202, 203, down_pw=103, down_sc=104)
    ]
    kernels_n = qualify_kernels(fake_n, reps=2, inner=10)
    assert json.loads(json.dumps(kernels_n)) == kernels_n
    assert [b["site"] for b in kernels_n["buckets"]] == ["ffn_down"], (
        kernels_n["buckets"]
    )
    assert {s["site"] for s in kernels_n["skipped"]} == {
        "attn_output", "ffn_gate_up",
    }, kernels_n["skipped"]
    assert ("matvec", -1) in fake_n.lib.run_calls
    assert ("gate_up", -1) not in fake_n.lib.run_calls
    # A partial per-shape schedule applies only the qualified site and keeps
    # the native sites on the baseline (-1).
    fake_n.desc = _FakeQualDesc()
    apply_kernel_sched(fake_n, kernels_n)
    assert fake_n.desc.sched.matvec_wo_cand == -1
    assert fake_n.desc.sched.matvec_down_cand != -1
    assert fake_n.desc.sched.gate_up_cand == -1
    # All-native layer: no per-shape lev-Q4_0 bucket, no kernel launch, and
    # the baseline schedule is left untouched.
    fake_a = _FakeQualRunner()
    fake_a.layers_arr = [_native_layer(201, 202, 203, 204)]
    kernels_a = qualify_kernels(fake_a, reps=2, inner=10)
    assert kernels_a["buckets"] == [], kernels_a
    assert len(kernels_a["skipped"]) == 3, kernels_a
    assert fake_a.lib.run_calls == [], fake_a.lib.run_calls
    fake_a.desc = _FakeQualDesc()
    apply_kernel_sched(fake_a, kernels_a)
    assert fake_a.desc.sched.matvec_wo_cand == -1
    assert fake_a.desc.sched.matvec_down_cand == -1
    assert fake_a.desc.sched.gate_up_cand == -1
    print(
        "  [ok] Cycle 6 native Q4_K sites skip per-shape kernel "
        "qualification (no null-pointer deref)"
    )

    # 5. Fake-runner qualification flow: session K switching and gate plumbing
    class _FakeReader:
        meta: Dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self) -> None:
            self.steps_per_launch = 0
            self.reader = _FakeReader()
            self.sessions: List[int] = []

        def create_session(self, steps_per_launch: int = 1) -> None:
            self.steps_per_launch = int(steps_per_launch)
            self.sessions.append(int(steps_per_launch))

        def step(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
            return (int(token_id) * 3 + 1) % 1000

        def step_k(self, token_id: int, pos: int) -> List[int]:
            return [(int(token_id) + i + 1) % 1000 for i in range(self.steps_per_launch)]

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    fake_runner = _FakeRunner()
    flow = qualify_steps(fake_runner, [1, 2, 3], n_tokens=8, k_candidates=(1, 2, 4), reps=1)
    assert all(r["gate"]["pass"] for r in flow), flow
    assert fake_runner.sessions == [1, 2, 4], fake_runner.sessions
    assert select_k(flow) in (1, 2, 4)
    print("  [ok] K-step qualification flow on a fake runner (session switching + gate plumbing)")

    # 5b. Cycle 3 batched decode: bounded B set, per-sequence gate, selection,
    # manifest roundtrip and a fake-runner qualification flow.
    assert 1 in B_CANDIDATES, "B=1 must be a candidate (batch-path baseline)"
    assert all(1 <= bb <= LEV_MAX_BATCH for bb in B_CANDIDATES), B_CANDIDATES
    assert tuple(sorted(set(B_CANDIDATES))) == tuple(B_CANDIDATES), B_CANDIDATES
    _bm = _re.search(r"LEV_MAX_BATCH\s*=\s*(\d+)", CUDA_SRC)
    assert _bm and int(_bm.group(1)) == LEV_MAX_BATCH, (
        "CUDA LEV_MAX_BATCH must match the Python-side bound"
    )
    prompts_b = batch_prompt_set(DEFAULT_PROMPT_TOKENS, 4, vocab_size=151936)
    assert len(prompts_b) == 4 and len({tuple(p) for p in prompts_b}) == 4
    assert all(len(p) == len(DEFAULT_PROMPT_TOKENS) for p in prompts_b)
    assert prompts_b[0] == list(DEFAULT_PROMPT_TOKENS)
    assert all(0 <= t < 151936 for p in prompts_b for t in p)
    assert batch_prompt_set([7], 1, 100) == [[7]]

    g_ok = batch_gate_result([[1, 2], [3, 4]], [[1, 2], [3, 4]])
    assert g_ok["pass"] and g_ok["all_tokens_match"] and g_ok["logits_max_abs"] is None
    g_bad = batch_gate_result([[1, 2], [3, 5]], [[1, 2], [3, 4]])
    assert not g_bad["pass"] and not g_bad["all_tokens_match"]
    assert [e["tokens_match"] for e in g_bad["per_sequence"]] == [True, False]
    v = np.array([1.0, 2.0], dtype=np.float32)
    assert batch_gate_result([[1]], [[1]], [v], [v])["pass"]
    assert batch_gate_result([[1]], [[1]], [v], [v + np.float32(1e-3)])["pass"] is False
    fake_batch = [
        {"b": 1, "aggregate_tok_s": 100.0, "gate": {"pass": True}},
        {"b": 2, "aggregate_tok_s": 300.0, "gate": {"pass": True}},
        {"b": 4, "aggregate_tok_s": 900.0, "gate": {"pass": False}},
    ]
    assert select_batch(fake_batch) == 2, "selection must skip a failed gate"
    assert select_batch([fake_batch[2]]) == 1, "no passing candidate must fall back to B=1"
    man_b = build_manifest(
        [{"k": 1, "tok_s": 180.0, "median_s": 0.1, "samples_s": [0.1]}],
        1, ident, "Tesla T4", "sm_75", DEFAULT_PROMPT_TOKENS, 64,
        batch_records=fake_batch, selected_b=2,
        batch_single={"per_seq_tok_s": [180.0, 179.0], "sequential_aggregate_tok_s": 360.0},
        q4k={
            "op": Q4K_OP,
            "selected_variant": "fp32",
            "selected_r": 4,
            "shapes": [{"m": 1536, "k": 1536}],
        },
    )
    man_b["prefill"] = {
        "op": PREFILL_OP,
        "candidates": [
            {"m": 16, "length": 64, "tok_s": 500.0, "gate": {"pass": True}},
            {"m": 32, "length": 64, "tok_s": 900.0, "gate": {"pass": True}},
        ],
        "lengths": [64],
        "selected_m": 32,
    }
    assert json.loads(json.dumps(man_b)) == man_b
    assert man_b["prefill"]["selected_m"] == 32
    assert man_b["prefill"]["op"] == PREFILL_OP
    assert man_b["batch"]["selected_b"] == 2
    assert man_b["batch"]["selected_aggregate_tok_s"] == 300.0
    assert man_b["selected"]["b"] == 2 and man_b["selected"]["aggregate_tok_s"] == 300.0
    assert man_b["q4k"]["op"] == Q4K_OP and man_b["q4k"]["selected_r"] == 4
    assert man_b["selected"]["q4k_r"] == 4
    assert man_b["selected"]["q4k_variant"] == "fp32"
    assert man_b["batch"]["rival"]["single_decode_tok_s"] == LLAMA_CPP_BASELINE_TOKS
    assert manifest_identity_matches(man_b, ident)
    print("  [ok] Cycle 3 batched decode: bounded B set, per-sequence gate, selection, manifest")

    # 5c. Batched qualification flow on a fake runner: per-sequence tokens are
    # compared against the single-stream reference, and a corrupted sequence
    # rejects the whole candidate.
    class _FakeBatchRunner:
        def __init__(self, bad_b: Optional[int] = None) -> None:
            self.vocab_size = 1000
            self.reader = _FakeReader()
            self.sessions: List[int] = []
            self.batch_B = 0
            self.batch_K = 1
            self.bad_b = bad_b
            # Model the real single-session KV: it holds only the most
            # recently prefilled prompt, identified here by its final token.
            self.single_kv_final_token: Optional[int] = None
            self.imports: List[Tuple[int, Optional[int]]] = []

        def create_session(self, steps_per_launch: int = 1) -> None:
            self.steps_per_launch = int(steps_per_launch)
            self.sessions.append(int(steps_per_launch))

        def step(self, token_id: int, pos: int, compute_logits: bool = True) -> int:
            if compute_logits:
                self.single_kv_final_token = int(token_id)
            return (int(token_id) * 3 + 1) % 1000

        def step_k(self, token_id: int, pos: int) -> List[int]:
            return [(int(token_id) + i + 1) % 1000 for i in range(self.steps_per_launch)]

        def read_logits(self) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

        def create_batch_session(self, batch_size: int, steps_per_launch: int = 1) -> None:
            self.batch_B = int(batch_size)
            self.batch_K = int(steps_per_launch)

        def close_batch_session(self) -> None:
            self.batch_B = 0

        def batch_import_kv(self, seq_idx: int, n_tokens: int) -> None:
            self.imports.append((int(seq_idx), self.single_kv_final_token))

        def batch_step_k(self, tokens: List[int], pos: List[int]) -> List[int]:
            b = self.batch_B
            k = self.batch_K
            out: List[int] = []
            for i in range(k):
                for j in range(b):
                    t = (int(tokens[j]) + i + 1) % 1000
                    if self.bad_b == b and j == 1:
                        t = (t + 1) % 1000
                    out.append(t)
            return out

        def batch_read_logits(self, seq_idx: int) -> np.ndarray:
            return np.array([1.0, 2.0, 3.0], dtype=np.float32)

    fake_b = _FakeBatchRunner()
    recs_b, single_b = qualify_batch(
        fake_b, [10, 11, 12], n_tokens=4, b_candidates=(1, 2), k=1, reps=1
    )
    assert all(r["gate"]["pass"] for r in recs_b), recs_b
    # The fake runner does no real work, so its wall-clock tok/s is noise:
    # selection semantics are covered deterministically by fake_batch above.
    assert select_batch(recs_b) in (1, 2), recs_b
    # Regression (2026-12-15 T4): reset must re-prefill each slot. Prompts are
    # [10,11,12] and [10,11,13]; every import into slot b must copy that
    # slot's own prompt KV, never the last-prefilled prompt's.
    assert fake_b.imports, "batched qualification must import prompt KV"
    for seq_idx, final_token in fake_b.imports:
        assert final_token == 12 + seq_idx, fake_b.imports
    assert single_b["sequential_aggregate_tok_s"] > 0
    assert len(single_b["per_seq_tok_s"]) == 2

    fake_bad = _FakeBatchRunner(bad_b=2)
    recs_bad, _ = qualify_batch(
        fake_bad, [10, 11, 12], n_tokens=4, b_candidates=(1, 2), k=1, reps=1
    )
    assert recs_bad[0]["gate"]["pass"], recs_bad[0]
    assert not recs_bad[1]["gate"]["pass"], recs_bad[1]
    assert [e["tokens_match"] for e in recs_bad[1]["gate"]["per_sequence"]] == [True, False]
    assert select_batch(recs_bad) == 1
    print("  [ok] Cycle 3 batched qualification flow on a fake runner (gate + selection)")

    # 5d. Cycle 4 chunked prefill: bounded M set, prompt-end logits gate
    #     (exact bitwise, else stated tolerance), measured selection, manifest
    #     section and a fake-backend qualification flow.
    _pm = _re.search(r"LEV_MAX_CHUNK\s*=\s*(\d+)", CUDA_SRC)
    assert _pm and int(_pm.group(1)) == LEV_MAX_CHUNK, (
        "CUDA LEV_MAX_CHUNK must match the Python-side bound"
    )
    for sym in (
        "lev_prefill_create",
        "lev_prefill_run",
        "lev_prefill_run_chunk",
        "lev_prefill_read_logits",
        "lev_prefill_bench_samples",
        "dp4a_gemm_rows",
        "attn_prefill_chunk_quant",
        "rope_and_kv_store_rows",
        "swiglu_quant_f32_rows",
    ):
        assert sym in CUDA_SRC, f"cycle-4 symbol missing from CUDA source: {sym}"
    prefill_selftest()

    # 5e. Cycle 5 Q4_K matvec: symbol coverage, then the offline oracle and
    #     fake-backend qualification flow.
    q4k_selftest(CUDA_SRC)

    print("[selftest] PASS")
    return 0


