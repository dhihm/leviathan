"""CUDA source for the standalone whole-model decode driver (part B of 4).

Second part of the CUDA source (launch helpers, decode sessions and the extern
"C" host API; cycle 7 adds the q4k_variant-aware native Q4_K dispatch).
Kept byte-for-byte identical to whole_model2.cu; whole_model.py
concatenates all four parts and --selftest verifies the sync against the four
canonical .cu files.
"""

CUDA_SRC_B = r"""// Cycle 6: defined in whole_model4.cu (after the q4k_matvec_rows template).
// The decode graph calls it directly on the session stream; the op-level
// entry points above keep their memset+sync semantics.
int lev_launch_q4k_matvec(
    const void* w,
    const float* x,
    float* y,
    int32_t m,
    int32_t k,
    int32_t rows_per_warp,
    const float* bias,
    int32_t add_to_y,
    cudaStream_t stream
);

// Cycle 7: int8 activation-quantized dp4a launcher, also defined in
// whole_model4.cu (after the q4k_matvec_rows template). The decode graph
// dispatches on LevModelDesc.q4k_variant.
int lev_launch_q4k_matvec_dp4a(
    const void* w,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* y,
    int32_t m,
    int32_t k,
    int32_t rows_per_warp,
    const float* bias,
    int32_t add_to_y,
    cudaStream_t stream
);

// Variant-aware native Q4_K launch. q4k_variant 0 = fp32 activations (the
// sealed cycle-5 kernel), 1 = int8 activations (the cycle-7 dp4a candidate).
// The fp32 pointer is ignored by the dp4a variant; the int8 buffers are
// ignored by the fp32 variant. This keeps every call site a single line and
// makes the variant selection explicit at the dispatch site.
static inline void lev_launch_q4k_site(
    int32_t variant,
    const void* w,
    const float* x_fp32,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* y,
    int32_t m,
    int32_t k,
    int32_t r,
    const float* bias,
    int32_t add_to_y,
    cudaStream_t stream
) {
    if (variant != 0) {
        lev_launch_q4k_matvec_dp4a(
            w, qxe, qxo, sx, sumq, y, m, k, r, bias, add_to_y, stream
        );
    } else {
        lev_launch_q4k_matvec(
            w, x_fp32, y, m, k, r, bias, add_to_y, stream
        );
    }
}

static inline void launch_quant_x(
    const float* x,
    int32_t* qxe,
    int32_t* qxo,
    float* sx,
    int32_t* sumq,
    int32_t k,
    cudaStream_t stream
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t blocks = (ng + LEV_QUANT_BLOCK_THREADS - 1) / LEV_QUANT_BLOCK_THREADS;
    quant_x<<<blocks, LEV_QUANT_BLOCK_THREADS, 0, stream>>>(x, qxe, qxo, sx, sumq, ng);
}

// For small-M projections (M <= 2048, e.g. Wo/Wdown at 1536), R=4 rows/warp
// with 2 warps/block yields 192 blocks across all 40 T4 SMs (identical per-row
// accumulation order to R=8). For large-M (M > 2048), R=8 with 8 warps/block.
template<int R, int WPB, bool F16SC>
static inline void launch_dp4a_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    cudaStream_t stream
) {
    int32_t warps = (m + R - 1) / R;
    int32_t blocks = (warps + WPB - 1) / WPB;
    dp4a_rows_r8<R, F16SC><<<blocks, WPB * 32, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y
    );
}

static inline void launch_dp4a(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    if (m <= 2048) {
        if (scales_f16) {
            launch_dp4a_t<4, 2, true>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        } else {
            launch_dp4a_t<4, 2, false>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        }
    } else {
        if (scales_f16) {
            launch_dp4a_t<LEV_DP4A_R, 8, true>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        } else {
            launch_dp4a_t<LEV_DP4A_R, 8, false>(pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, stream);
        }
    }
}

// Fused Q/K/V. R=4 with 2 warps/block -> 256 blocks for 2048 QKV rows on T4.
template<bool F16SC>
static inline void launch_dp4a_qkv_t(
    const LevLayerWeights& lw,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* q_out,
    float* k_out,
    float* v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t k,
    cudaStream_t stream
) {
    constexpr int R = 4;
    constexpr int WPB = 2;
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t q_warps = (q_dim + R - 1) / R;
    int32_t kv_warps = (kv_dim + R - 1) / R;
    int32_t blocks = (q_warps + 2 * kv_warps + WPB - 1) / WPB;
    dp4a_qkv<R, F16SC><<<blocks, WPB * 32, 0, stream>>>(
        (const uint4*)lw.wq_pw, lw.wq_sc, lw.bq,
        (const uint4*)lw.wk_pw, lw.wk_sc, lw.bk,
        (const uint4*)lw.wv_pw, lw.wv_sc, lw.bv,
        qxe, qxo, sx, sumq,
        q_out, k_out, v_out,
        q_dim, kv_dim, q_warps, kv_warps, ng
    );
}

static inline void launch_dp4a_qkv(
    const LevLayerWeights& lw,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* q_out,
    float* k_out,
    float* v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t k,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (scales_f16) {
        launch_dp4a_qkv_t<true>(lw, qxe, qxo, sx, sumq, q_out, k_out, v_out, q_dim, kv_dim, k, stream);
    } else {
        launch_dp4a_qkv_t<false>(lw, qxe, qxo, sx, sumq, q_out, k_out, v_out, q_dim, kv_dim, k, stream);
    }
}

static inline void launch_gate_up_swiglu_quant(
    const LevLayerWeights& lw,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
    int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
    if (scales_f16) {
        dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, stream>>>(
            (const uint4*)lw.wgate_pw, lw.wgate_sc,
            (const uint4*)lw.wup_pw, lw.wup_sc,
            qxe_in, qxo_in, sx_in, sumq_in,
            qxe_out, qxo_out, sx_out, sumq_out, ng_d
        );
    } else {
        dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, stream>>>(
            (const uint4*)lw.wgate_pw, lw.wgate_sc,
            (const uint4*)lw.wup_pw, lw.wup_sc,
            qxe_in, qxo_in, sx_in, sumq_in,
            qxe_out, qxo_out, sx_out, sumq_out, ng_d
        );
    }
}

// ---------------------------------------------------------------------------
// Cycle 2 launchers: runtime dispatch over the bounded (R, U) candidate ids.
// WPB is supplied by the caller (the candidate set sweeps NW = warps/block).
// ---------------------------------------------------------------------------

template<int R, int U, bool F16SC>
static inline void launch_dp4a_ru_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    int32_t wpb,
    cudaStream_t stream
) {
    int32_t warps = (m + R - 1) / R;
    int32_t blocks = (warps + wpb - 1) / wpb;
    dp4a_rows_ru<R, U, F16SC><<<blocks, wpb * 32, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y
    );
}

static inline void launch_dp4a_ru(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t ng,
    int32_t add_to_y,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (wpb < 1) {
        wpb = 1;
    }
#define LEV_DISPATCH_MATVEC(RR, UU)                                              \
    case lev_cand_id(RR, UU):                                                    \
        if (scales_f16) {                                                        \
            launch_dp4a_ru_t<RR, UU, true>(                                      \
                pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, wpb, stream \
            );                                                                   \
        } else {                                                                 \
            launch_dp4a_ru_t<RR, UU, false>(                                     \
                pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, add_to_y, wpb, stream \
            );                                                                   \
        }                                                                        \
        break;

    switch (cand) {
        LEV_DISPATCH_MATVEC(2, 1)
        LEV_DISPATCH_MATVEC(2, 2)
        LEV_DISPATCH_MATVEC(2, 4)
        LEV_DISPATCH_MATVEC(4, 1)
        LEV_DISPATCH_MATVEC(4, 2)
        LEV_DISPATCH_MATVEC(4, 4)
        LEV_DISPATCH_MATVEC(8, 1)
        LEV_DISPATCH_MATVEC(8, 2)
        LEV_DISPATCH_MATVEC(8, 4)
        LEV_DISPATCH_MATVEC(16, 1)
        LEV_DISPATCH_MATVEC(16, 2)
        LEV_DISPATCH_MATVEC(16, 4)
        default:
            launch_dp4a(pw, sc, qxe, qxo, sx, sumq, bias, y, m,
                        ng * LEV_Q4_GROUP_SIZE, add_to_y, scales_f16, stream);
            break;
    }
#undef LEV_DISPATCH_MATVEC
}

template<int R, int U, bool F16SC>
static inline void launch_gate_up_ru_t(
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t ng_i,
    int32_t ng_d,
    cudaStream_t stream
) {
    constexpr int WPB = 32 / R;
    dp4a_gate_up_swiglu_quant_ru<R, U, F16SC><<<ng_i, WPB * 32, 0, stream>>>(
        (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
        qxe_in, qxo_in, sx_in, sumq_in,
        qxe_out, qxo_out, sx_out, sumq_out, ng_d
    );
}

static inline void launch_gate_up_ru(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
    int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
#define LEV_DISPATCH_GATE_UP(RR, UU)                                             \
    case lev_cand_id(RR, UU):                                                    \
        if (scales_f16) {                                                        \
            launch_gate_up_ru_t<RR, UU, true>(                                   \
                wg_pw, wg_sc, wu_pw, wu_sc, qxe_in, qxo_in, sx_in, sumq_in,      \
                qxe_out, qxo_out, sx_out, sumq_out, ng_i, ng_d, stream           \
            );                                                                   \
        } else {                                                                 \
            launch_gate_up_ru_t<RR, UU, false>(                                  \
                wg_pw, wg_sc, wu_pw, wu_sc, qxe_in, qxo_in, sx_in, sumq_in,      \
                qxe_out, qxo_out, sx_out, sumq_out, ng_i, ng_d, stream           \
            );                                                                   \
        }                                                                        \
        break;

    switch (cand) {
        LEV_DISPATCH_GATE_UP(2, 1)
        LEV_DISPATCH_GATE_UP(2, 2)
        LEV_DISPATCH_GATE_UP(2, 4)
        LEV_DISPATCH_GATE_UP(4, 1)
        LEV_DISPATCH_GATE_UP(4, 2)
        LEV_DISPATCH_GATE_UP(4, 4)
        LEV_DISPATCH_GATE_UP(8, 1)
        LEV_DISPATCH_GATE_UP(8, 2)
        LEV_DISPATCH_GATE_UP(8, 4)
        LEV_DISPATCH_GATE_UP(16, 1)
        LEV_DISPATCH_GATE_UP(16, 2)
        LEV_DISPATCH_GATE_UP(16, 4)
        default:
            if (scales_f16) {
                dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, stream>>>(
                    (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                    qxe_in, qxo_in, sx_in, sumq_in,
                    qxe_out, qxo_out, sx_out, sumq_out, ng_d
                );
            } else {
                dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, stream>>>(
                    (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                    qxe_in, qxo_in, sx_in, sumq_in,
                    qxe_out, qxo_out, sx_out, sumq_out, ng_d
                );
            }
            break;
    }
#undef LEV_DISPATCH_GATE_UP
}

// LM head + 2-stage argmax. R=8, 8 warps/block -> 64 rows/block -> 2374 blocks.
template<bool F16SC>
static inline void launch_lm_head_argmax_t(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* logits,
    float* block_max_vals,
    int32_t* block_max_idxs,
    int32_t* next_tok,
    int32_t vocab_size,
    int32_t hidden_size,
    cudaStream_t stream
) {
    constexpr int R = LEV_DP4A_R;
    int32_t ng = hidden_size / LEV_Q4_GROUP_SIZE;
    int32_t blocks = (vocab_size + 8 * R - 1) / (8 * R);
    dp4a_lm_head_argmax<R, F16SC><<<blocks, 256, 0, stream>>>(
        (const uint4*)pw, sc, qxe, qxo, sx, sumq,
        logits, block_max_vals, block_max_idxs, vocab_size, ng
    );
    argmax_stage2<<<1, 256, 0, stream>>>(block_max_vals, block_max_idxs, next_tok, blocks);
}

static inline void launch_lm_head_argmax(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* logits,
    float* block_max_vals,
    int32_t* block_max_idxs,
    int32_t* next_tok,
    int32_t vocab_size,
    int32_t hidden_size,
    int32_t scales_f16,
    cudaStream_t stream
) {
    if (scales_f16) {
        launch_lm_head_argmax_t<true>(pw, sc, qxe, qxo, sx, sumq, logits, block_max_vals,
                                      block_max_idxs, next_tok, vocab_size, hidden_size, stream);
    } else {
        launch_lm_head_argmax_t<false>(pw, sc, qxe, qxo, sx, sumq, logits, block_max_vals,
                                       block_max_idxs, next_tok, vocab_size, hidden_size, stream);
    }
}

// Cycle 3 batched launchers. B is a runtime value in {1,2,4,8}; every op is
// instantiated for the four bounded batch sizes and both scale layouts. The
// geometry (R, WPB) is the verified single-sequence geometry, so per-row
// numerics are unchanged.
#define LEV_DISPATCH_BATCH_MATVEC(BV, F16V)                                        \
    dp4a_rows_batch<4, BV, F16V><<<blocks, WPB * 32, 0, stream>>>(                 \
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng, max_ng, add_to_y \
    )

static inline void launch_dp4a_batch(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t B,
    int32_t max_ng,
    int32_t scales_f16,
    cudaStream_t stream
) {
    constexpr int R = 4;
    constexpr int WPB = 2;
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t warps = (m + R - 1) / R;
    int32_t blocks = (warps + WPB - 1) / WPB;
    if (scales_f16) {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_MATVEC(1, true); break;
            case 2: LEV_DISPATCH_BATCH_MATVEC(2, true); break;
            case 4: LEV_DISPATCH_BATCH_MATVEC(4, true); break;
            case 8: LEV_DISPATCH_BATCH_MATVEC(8, true); break;
            default: break;
        }
    } else {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_MATVEC(1, false); break;
            case 2: LEV_DISPATCH_BATCH_MATVEC(2, false); break;
            case 4: LEV_DISPATCH_BATCH_MATVEC(4, false); break;
            case 8: LEV_DISPATCH_BATCH_MATVEC(8, false); break;
            default: break;
        }
    }
}
#undef LEV_DISPATCH_BATCH_MATVEC

#define LEV_DISPATCH_BATCH_QKV(BV, F16V)                                          \
    dp4a_qkv_batch<4, BV, F16V><<<blocks, WPB * 32, 0, stream>>>(                 \
        (const uint4*)lw.wq_pw, lw.wq_sc, lw.bq,                                  \
        (const uint4*)lw.wk_pw, lw.wk_sc, lw.bk,                                  \
        (const uint4*)lw.wv_pw, lw.wv_sc, lw.bv,                                  \
        qxe, qxo, sx, sumq, q_out, k_out, v_out,                                  \
        q_dim, kv_dim, q_warps, kv_warps, ng, max_ng                              \
    )

static inline void launch_dp4a_qkv_batch(
    const LevLayerWeights& lw,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* q_out,
    float* k_out,
    float* v_out,
    int32_t q_dim,
    int32_t kv_dim,
    int32_t k,
    int32_t B,
    int32_t max_ng,
    int32_t scales_f16,
    cudaStream_t stream
) {
    constexpr int R = 4;
    constexpr int WPB = 2;
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    int32_t q_warps = (q_dim + R - 1) / R;
    int32_t kv_warps = (kv_dim + R - 1) / R;
    int32_t blocks = (q_warps + 2 * kv_warps + WPB - 1) / WPB;
    if (scales_f16) {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_QKV(1, true); break;
            case 2: LEV_DISPATCH_BATCH_QKV(2, true); break;
            case 4: LEV_DISPATCH_BATCH_QKV(4, true); break;
            case 8: LEV_DISPATCH_BATCH_QKV(8, true); break;
            default: break;
        }
    } else {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_QKV(1, false); break;
            case 2: LEV_DISPATCH_BATCH_QKV(2, false); break;
            case 4: LEV_DISPATCH_BATCH_QKV(4, false); break;
            case 8: LEV_DISPATCH_BATCH_QKV(8, false); break;
            default: break;
        }
    }
}
#undef LEV_DISPATCH_BATCH_QKV

#define LEV_DISPATCH_BATCH_GATE_UP(BV, F16V)                                      \
    dp4a_gate_up_swiglu_quant_batch<4, BV, F16V><<<ng_i, 256, 0, stream>>>(       \
        (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,                   \
        qxe_in, qxo_in, sx_in, sumq_in, qxe_out, qxo_out, sx_out, sumq_out,       \
        ng_d, max_ng                                                              \
    )

static inline void launch_gate_up_batch(
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t B,
    int32_t max_ng,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
    int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
    if (scales_f16) {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_GATE_UP(1, true); break;
            case 2: LEV_DISPATCH_BATCH_GATE_UP(2, true); break;
            case 4: LEV_DISPATCH_BATCH_GATE_UP(4, true); break;
            case 8: LEV_DISPATCH_BATCH_GATE_UP(8, true); break;
            default: break;
        }
    } else {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_GATE_UP(1, false); break;
            case 2: LEV_DISPATCH_BATCH_GATE_UP(2, false); break;
            case 4: LEV_DISPATCH_BATCH_GATE_UP(4, false); break;
            case 8: LEV_DISPATCH_BATCH_GATE_UP(8, false); break;
            default: break;
        }
    }
}
#undef LEV_DISPATCH_BATCH_GATE_UP

#define LEV_DISPATCH_BATCH_LM_HEAD(BV, F16V)                                      \
    dp4a_lm_head_argmax_batch<LEV_DP4A_R, BV, F16V><<<blocks, 256, 0, stream>>>(  \
        (const uint4*)pw, sc, qxe, qxo, sx, sumq, logits, block_max_vals,         \
        block_max_idxs, vocab_size, ng, max_ng                                    \
    )

static inline void launch_lm_head_argmax_batch(
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    float* logits,
    float* block_max_vals,
    int32_t* block_max_idxs,
    int32_t vocab_size,
    int32_t hidden_size,
    int32_t B,
    int32_t max_ng,
    int32_t lm_blocks,
    int32_t scales_f16,
    cudaStream_t stream
) {
    int32_t ng = hidden_size / LEV_Q4_GROUP_SIZE;
    int32_t blocks = lm_blocks;
    if (scales_f16) {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_LM_HEAD(1, true); break;
            case 2: LEV_DISPATCH_BATCH_LM_HEAD(2, true); break;
            case 4: LEV_DISPATCH_BATCH_LM_HEAD(4, true); break;
            case 8: LEV_DISPATCH_BATCH_LM_HEAD(8, true); break;
            default: break;
        }
    } else {
        switch (B) {
            case 1: LEV_DISPATCH_BATCH_LM_HEAD(1, false); break;
            case 2: LEV_DISPATCH_BATCH_LM_HEAD(2, false); break;
            case 4: LEV_DISPATCH_BATCH_LM_HEAD(4, false); break;
            case 8: LEV_DISPATCH_BATCH_LM_HEAD(8, false); break;
            default: break;
        }
    }
}
#undef LEV_DISPATCH_BATCH_LM_HEAD

// ---------------------------------------------------------------------------
// 8. Stateful CUDA-Graph decode session (primary fast path)
// ---------------------------------------------------------------------------

// Fill step i>0 token/pos from the previous step on-device argmax.
// Step 0 token/pos come from the launch-time pinned H2D copy.
__global__ void advance_step_params(
    int32_t* __restrict__ step_params,
    const int32_t* __restrict__ base_pos,
    const int32_t* __restrict__ prev_tok,
    int32_t step
) {
    step_params[0] = prev_tok[0];
    step_params[1] = base_pos[0] + step;
}

extern "C" {

// A session can capture K decode steps into one CUDA Graph (K = steps_per_launch).
// The graph is launched once per K tokens, so the per-token host cost
// (ctypes call + cudaGraphLaunch + cudaStreamSynchronize) is paid K times less
// often. Step i>0 reads its token from the previous step's on-device argmax and
// its position from the step-0 position written by the launch-time H2D copy.
static constexpr int LEV_MAX_STEPS = 16;

struct LevDecodeSession {
    LevModelDesc desc;
    LevLayerWeights* layers_copy;

    cudaStream_t stream;
    int32_t steps_per_launch; // K in [1, LEV_MAX_STEPS]
    int32_t* d_step_params;   // device [LEV_MAX_STEPS * 2]: {token_id, pos} per step
    int32_t* h_step_params;   // pinned host [LEV_MAX_STEPS * 2]
    int32_t* d_next_toks;     // device [LEV_MAX_STEPS]: per-step greedy argmax
    int32_t* h_next_toks;     // pinned host [LEV_MAX_STEPS]
    float* d_inv_freq;        // device [head_dim / 2]
    float* d_argmax_vals;     // device [lm_blocks]
    int32_t* d_argmax_idxs;   // device [lm_blocks]
    int32_t lm_blocks;

    // Second activation-quant buffer: gate/up/swiglu writes it, Wdown reads it,
    // so it never aliases the buffer the current layer's input came from.
    int32_t* qxe2;
    int32_t* qxo2;
    float* sx2;
    int32_t* sumq2;

    cudaGraphExec_t graph_logits;
    int32_t graph_enabled;
    int32_t graph_captured;
};

// Enqueue one full decode step on s->stream. All pointers are baked into the
// captured graph; only d_step_params contents change between launches.
// step_idx selects which {token, pos} pair and which next_tok slot this step
// uses inside a multi-step capture (0 for single-step launches).
static void lev_launch_session_ops(LevDecodeSession* s, int32_t compute_logits, int32_t step_idx) {
    const LevModelDesc* m = &s->desc;
    cudaStream_t stream = s->stream;
    int32_t* step_params = s->d_step_params + (size_t)step_idx * 2;
    int32_t* next_tok = s->d_next_toks + step_idx;
    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const int32_t fuse_attn_quant = ((m->head_dim & 31) == 0) ? 1 : 0;
    const int32_t f16 = m->scales_f16;

    // 1. Token embedding -> x
    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        if (f16) {
            embed_q4_0<true><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, step_params, 0, D
            );
        } else {
            embed_q4_0<false><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, step_params, 0, D
            );
        }
    }

    // 2. Transformer layers: 8 kernels each
    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        __half* kc = (__half*)m->k_cache + (size_t)l * kv_layer_elems;
        __half* vc = (__half*)m->v_cache + (size_t)l * kv_layer_elems;
        const int32_t q4k_r = m->q4k_rows_per_warp;
        const int32_t q4k_variant = m->q4k_variant;
        const int q4k_attn = (lw.wq_q4k != nullptr || lw.wk_q4k != nullptr ||
                              lw.wv_q4k != nullptr);
        const int q4k_mlp_in = (lw.wgate_q4k != nullptr || lw.wup_q4k != nullptr);
        const int q4k_mlp_out = (lw.wdown_q4k != nullptr);

        // 2a. Pre-attention RMSNorm + quant -> buffer A
        if (q4k_attn && q4k_variant == 0) {
            rmsnorm_quant_f32_xn<<<1, 256, 0, stream>>>(
                m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, m->xn,
                D, m->rms_eps
            );
        } else {
            rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
                m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
            );
        }

        // 2b. Fused Q + K + V projection
        if (q4k_attn) {
            if (lw.wq_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wq_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->q, q_dim, D, q4k_r, lw.bq, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wq_pw, lw.wq_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bq, m->q, q_dim, D, 0, f16, stream
                );
            }
            if (lw.wk_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wk_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->k, kv_dim, D, q4k_r, lw.bk, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wk_pw, lw.wk_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bk, m->k, kv_dim, D, 0, f16, stream
                );
            }
            if (lw.wv_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wv_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->v, kv_dim, D, q4k_r, lw.bv, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wv_pw, lw.wv_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bv, m->v, kv_dim, D, 0, f16, stream
                );
            }
        } else {
            launch_dp4a_qkv(
                lw, m->qxe, m->qxo, m->sx, m->sumq,
                m->q, m->k, m->v, q_dim, kv_dim, D, f16, stream
            );
        }

        // 2c. RoPE + FP16 KV-cache append (pos from d_step_params[1])
        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            rope_and_kv_store<<<blocks, 256, 0, stream>>>(
                m->q, m->k, m->v, kc, vc, s->d_inv_freq,
                step_params, 0,
                m->n_heads, m->n_kv_heads, m->head_dim, m->rope_theta
            );
        }

        // 2d. Fused GQA attention + quant -> buffer A
        if (lw.wo_q4k != nullptr && q4k_variant == 0) {
            // A native Q4_K attn_output consumes fp32 activations, so the
            // attention kernel must materialize m->attn_out. The plain fused
            // kernel writes only the int8 quantized copy on this path.
            attn_decode_gqa_quant_f32<<<m->n_heads, m->head_dim, 0, stream>>>(
                m->q, kc, vc, m->attn_out,
                m->qxe, m->qxo, m->sx, m->sumq,
                step_params, 1,
                m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
            );
        } else {
            attn_decode_gqa_quant<<<m->n_heads, m->head_dim, 0, stream>>>(
                m->q, kc, vc, m->attn_out,
                m->qxe, m->qxo, m->sx, m->sumq,
                step_params, 1,
                m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
            );
        }
        if (!fuse_attn_quant) {
            launch_quant_x(m->attn_out, m->qxe, m->qxo, m->sx, m->sumq, q_dim, stream);
        }

        // 2e. Attention output projection + residual add into x
        if (lw.wo_q4k != nullptr) {
            lev_launch_q4k_site(
                q4k_variant, lw.wo_q4k, m->attn_out, m->qxe, m->qxo, m->sx,
                m->sumq, m->x, D, q_dim, q4k_r, nullptr, 1, stream
            );
        } else if (m->sched.matvec_wo_cand < 0) {
            launch_dp4a(
                lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, m->x, D, q_dim, 1, f16, stream
            );
        } else {
            launch_dp4a_ru(
                m->sched.matvec_wo_cand, m->sched.matvec_wo_wpb,
                lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, m->x, D, q_dim / LEV_Q4_GROUP_SIZE, 1, f16, stream
            );
        }

        // 2f. Pre-MLP RMSNorm + quant -> buffer A
        if (q4k_mlp_in && q4k_variant == 0) {
            rmsnorm_quant_f32_xn<<<1, 256, 0, stream>>>(
                m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, m->xn,
                D, m->rms_eps
            );
        } else {
            rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
                m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
            );
        }

        // 2g. Fused Gate + Up + SwiGLU + quant (buffer A -> buffer B)
        if (q4k_mlp_in || q4k_mlp_out) {
            // Cycle 6: at least one side is a native Q4_K weight, or the down
            // projection needs the fp32 SwiGLU output. Materialize fp32 gate
            // and up, then either quantize for the Q4_0 down or keep fp32 for
            // the native Q4_K down.
            if (lw.wgate_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wgate_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->gate, I, D, q4k_r, nullptr, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wgate_pw, lw.wgate_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    nullptr, m->gate, I, D, 0, f16, stream
                );
            }
            if (lw.wup_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wup_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->up, I, D, q4k_r, nullptr, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wup_pw, lw.wup_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    nullptr, m->up, I, D, 0, f16, stream
                );
            }
            int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
            int32_t blocks = (ng_i + 7) / 8;
            if (q4k_mlp_out) {
                if (q4k_variant != 0) {
                    // Cycle 7: the dp4a down consumes the int8 quantized
                    // SwiGLU output from buffer B, exactly like the Q4_0
                    // down path. No fp32 activation buffer is written.
                    swiglu_quant_f32<<<blocks, 256, 0, stream>>>(
                        m->gate, m->up, s->qxe2, s->qxo2, s->sx2, s->sumq2, ng_i
                    );
                } else {
                    swiglu_f32<<<blocks, 256, 0, stream>>>(
                        m->gate, m->up, m->ffn_act, ng_i
                    );
                }
                lev_launch_q4k_site(
                    q4k_variant, lw.wdown_q4k, m->ffn_act, s->qxe2, s->qxo2,
                    s->sx2, s->sumq2, m->x, D, I, q4k_r, nullptr, 1, stream
                );
            } else {
                swiglu_quant_f32<<<blocks, 256, 0, stream>>>(
                    m->gate, m->up, s->qxe2, s->qxo2, s->sx2, s->sumq2, ng_i
                );
            }
        } else if (m->sched.gate_up_cand < 0) {
            launch_gate_up_swiglu_quant(
                lw, m->qxe, m->qxo, m->sx, m->sumq,
                s->qxe2, s->qxo2, s->sx2, s->sumq2,
                I, D, f16, stream
            );
        } else {
            launch_gate_up_ru(
                m->sched.gate_up_cand,
                lw.wgate_pw, lw.wgate_sc, lw.wup_pw, lw.wup_sc,
                m->qxe, m->qxo, m->sx, m->sumq,
                s->qxe2, s->qxo2, s->sx2, s->sumq2,
                I, D, f16, stream
            );
        }

        // 2h. Down projection (buffer B) + residual add into x
        if (!q4k_mlp_out && m->sched.matvec_down_cand < 0) {
            launch_dp4a(
                lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
                nullptr, m->x, D, I, 1, f16, stream
            );
        } else if (!q4k_mlp_out) {
            launch_dp4a_ru(
                m->sched.matvec_down_cand, m->sched.matvec_down_wpb,
                lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
                nullptr, m->x, D, I / LEV_Q4_GROUP_SIZE, 1, f16, stream
            );
        }
    }

    // 3. Final RMSNorm + fused LM head + 2-stage greedy argmax
    if (compute_logits != 0) {
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, m->out_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_lm_head_argmax(
            m->lm_head_pw, m->lm_head_sc,
            m->qxe, m->qxo, m->sx, m->sumq,
            m->logits, s->d_argmax_vals, s->d_argmax_idxs, next_tok,
            m->vocab_size, D, f16, stream
        );
    }
}

int lev_session_destroy(void* session_ptr);

int lev_session_create_k(
    const LevModelDesc* m,
    int32_t enable_graph,
    int32_t steps_per_launch,
    void** out_session
) {
    if (m == nullptr || out_session == nullptr || m->layers == nullptr || m->n_layers <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (steps_per_launch < 1 || steps_per_launch > LEV_MAX_STEPS) {
        return (int)cudaErrorInvalidValue;
    }
    *out_session = nullptr;

    LevDecodeSession* s = (LevDecodeSession*)calloc(1, sizeof(LevDecodeSession));
    if (s == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    s->desc = *m;
    s->graph_enabled = enable_graph ? 1 : 0;
    s->graph_captured = 0;
    s->steps_per_launch = steps_per_launch;

    size_t layers_bytes = (size_t)m->n_layers * sizeof(LevLayerWeights);
    s->layers_copy = (LevLayerWeights*)malloc(layers_bytes);
    if (s->layers_copy == nullptr) {
        free(s);
        return (int)cudaErrorMemoryAllocation;
    }
    memcpy(s->layers_copy, m->layers, layers_bytes);
    s->desc.layers = s->layers_copy;

    cudaError_t err = cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    int32_t half_dim = m->head_dim >> 1;
    int32_t ng_i = m->intermediate_size / LEV_Q4_GROUP_SIZE;
    s->lm_blocks = (m->vocab_size + 8 * LEV_DP4A_R - 1) / (8 * LEV_DP4A_R);

    if ((err = cudaMalloc((void**)&s->d_step_params, (size_t)LEV_MAX_STEPS * 2 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_step_params, (size_t)LEV_MAX_STEPS * 2 * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_next_toks, (size_t)LEV_MAX_STEPS * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_next_toks, (size_t)LEV_MAX_STEPS * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_inv_freq, (size_t)half_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_vals, (size_t)s->lm_blocks * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_idxs, (size_t)s->lm_blocks * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxe2, (size_t)ng_i * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxo2, (size_t)ng_i * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sx2, (size_t)ng_i * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sumq2, (size_t)ng_i * sizeof(int32_t))) != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    // Precompute RoPE inv_freq once (same powf expression as the inline kernel).
    int32_t freq_blocks = (half_dim + 127) / 128;
    init_rope_inv_freq<<<freq_blocks, 128, 0, s->stream>>>(
        s->d_inv_freq, half_dim, m->head_dim, m->rope_theta
    );
    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        lev_session_destroy(s);
        return (int)err;
    }

    *out_session = (void*)s;
    return 0;
}

int lev_session_create(
    const LevModelDesc* m,
    int32_t enable_graph,
    void** out_session
) {
    return lev_session_create_k(m, enable_graph, 1, out_session);
}

// Capture K decode steps + the H2D/D2H copies into one graph. The graph is
// replayed once per K tokens; only the launch-time H2D contents change.
static cudaError_t lev_capture_graph(LevDecodeSession* s) {
    cudaStream_t stream = s->stream;
    const int32_t K = s->steps_per_launch;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        return err;
    }
    (void)cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream
    );
    for (int32_t i = 0; i < K; ++i) {
        if (i > 0) {
            advance_step_params<<<1, 1, 0, stream>>>(
                s->d_step_params + (size_t)i * 2, s->d_step_params + 1,
                s->d_next_toks + (i - 1), i
            );
        }
        lev_launch_session_ops(s, 1, i);
    }
    (void)cudaMemcpyAsync(
        s->h_next_toks, s->d_next_toks, (size_t)K * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream
    );
    cudaGraph_t graph = nullptr;
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return err;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph_logits, graph, 0);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    cudaError_t inst_err = cudaGraphInstantiateWithFlags(&s->graph_logits, graph, 0);
#else
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph_logits, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess) {
        return inst_err;
    }
    s->graph_captured = 1;
    return cudaSuccess;
}

// Launch one K-step graph (or K single steps when graphs are unavailable).
// out_tokens receives all K greedy tokens; the caller feeds the last one back.
int lev_session_step_k(
    void* session_ptr,
    int32_t token_id,
    int32_t pos,
    int32_t* out_tokens
) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    const int32_t K = s->steps_per_launch;
    if (pos < 0 || pos + K > s->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }

    if (s->graph_enabled && !s->graph_captured) {
        cudaError_t sync_err = cudaStreamSynchronize(s->stream);
        if (sync_err != cudaSuccess) {
            return (int)sync_err;
        }
        cudaError_t cap_err = lev_capture_graph(s);
        if (cap_err != cudaSuccess) {
            s->graph_enabled = 0;
            (void)cudaGetLastError();
        }
    }

    if (s->graph_captured) {
        volatile int32_t* h = s->h_step_params;
        h[0] = token_id;
        h[1] = pos;
        cudaError_t err = cudaGraphLaunch(s->graph_logits, s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        if (out_tokens != nullptr) {
            volatile int32_t* hout = s->h_next_toks;
            for (int32_t i = 0; i < K; ++i) {
                out_tokens[i] = hout[i];
            }
        }
        return 0;
    }

    // Fallback: K sequential single steps; the host feeds each token.
    int32_t tok = token_id;
    for (int32_t i = 0; i < K; ++i) {
        volatile int32_t* h = s->h_step_params;
        h[0] = tok;
        h[1] = pos + i;
        cudaError_t err = cudaMemcpyAsync(
            s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
            cudaMemcpyHostToDevice, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        lev_launch_session_ops(s, 1, 0);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaMemcpyAsync(
            s->h_next_toks, s->d_next_toks, sizeof(int32_t),
            cudaMemcpyDeviceToHost, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        tok = s->h_next_toks[0];
        if (out_tokens != nullptr) {
            out_tokens[i] = tok;
        }
    }
    return 0;
}

int lev_session_step(
    void* session_ptr,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    int32_t* out_next_tok
) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    if (pos < 0 || pos >= s->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }

    // Non-final prefill tokens: enqueue and return without any host sync.
    if (compute_logits == 0) {
        set_step_params<<<1, 1, 0, s->stream>>>(s->d_step_params, token_id, pos);
        lev_launch_session_ops(s, 0, 0);
        return (int)cudaGetLastError();
    }

    // K=1 sessions use the captured graph. K>1 sessions run a single
    // non-graph step (prefill) instead of their multi-step decode graph.
    if (s->steps_per_launch == 1) {
        return lev_session_step_k(s, token_id, pos, out_next_tok);
    }

    volatile int32_t* h = s->h_step_params;
    h[0] = token_id;
    h[1] = pos;
    cudaError_t err = cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    lev_launch_session_ops(s, 1, 0);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaMemcpyAsync(
        s->h_next_toks, s->d_next_toks, sizeof(int32_t),
        cudaMemcpyDeviceToHost, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (out_next_tok != nullptr) {
        *out_next_tok = s->h_next_toks[0];
    }
    return 0;
}

int lev_session_read_logits(void* session_ptr, float* host_dst) {
    if (session_ptr == nullptr || host_dst == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    size_t bytes = (size_t)s->desc.vocab_size * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(
        host_dst, s->desc.logits, bytes, cudaMemcpyDeviceToHost, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_session_sync(void* session_ptr) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_session_graph_active(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    return s->graph_captured ? 1 : 0;
}

int lev_session_destroy(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevDecodeSession* s = (LevDecodeSession*)session_ptr;
    if (s->stream != nullptr) {
        cudaStreamSynchronize(s->stream);
    }
    if (s->graph_captured && s->graph_logits != nullptr) {
        cudaGraphExecDestroy(s->graph_logits);
    }
    if (s->stream != nullptr) {
        cudaStreamDestroy(s->stream);
    }
    if (s->d_step_params != nullptr) cudaFree(s->d_step_params);
    if (s->h_step_params != nullptr) cudaFreeHost(s->h_step_params);
    if (s->d_next_toks != nullptr) cudaFree(s->d_next_toks);
    if (s->h_next_toks != nullptr) cudaFreeHost(s->h_next_toks);
    if (s->d_inv_freq != nullptr) cudaFree(s->d_inv_freq);
    if (s->d_argmax_vals != nullptr) cudaFree(s->d_argmax_vals);
    if (s->d_argmax_idxs != nullptr) cudaFree(s->d_argmax_idxs);
    if (s->qxe2 != nullptr) cudaFree(s->qxe2);
    if (s->qxo2 != nullptr) cudaFree(s->qxo2);
    if (s->sx2 != nullptr) cudaFree(s->sx2);
    if (s->sumq2 != nullptr) cudaFree(s->sumq2);
    if (s->layers_copy != nullptr) free(s->layers_copy);
    free(s);
    return 0;
}

// ---------------------------------------------------------------------------
// 8b. Batched decode session (cycle 3): one weight pass serves B sequences.
//
// The session owns B independent KV-cache slots and B rows of every activation
// buffer; weights are shared with LevModelDesc. K decode steps are captured
// into one CUDA Graph exactly like the single-sequence session: step i>0 reads
// each sequence's token from the previous step's on-device argmax and its
// position from the step-0 position. The per-token host cost is paid 1/K as
// often, and the weight traffic is paid 1/B as often per sequence.
// ---------------------------------------------------------------------------

static constexpr int LEV_MAX_BATCH = 8;

struct LevBatchSession {
    LevModelDesc desc;
    LevLayerWeights* layers_copy;

    int32_t B;
    int32_t steps_per_launch;
    cudaStream_t stream;

    int32_t* d_step_params;   // device [LEV_MAX_STEPS][B*2]: {token, pos}
    int32_t* h_step_params;   // pinned host [B*2]
    int32_t* d_next_toks;     // device [LEV_MAX_STEPS][B]
    int32_t* h_next_toks;     // pinned host [LEV_MAX_STEPS*B]
    float* d_inv_freq;        // device [head_dim / 2]
    float* d_argmax_vals;     // device [B*lm_blocks]
    int32_t* d_argmax_idxs;   // device [B*lm_blocks]
    int32_t lm_blocks;
    int32_t max_ng;

    // Per-sequence activation rows.
    float* x;           // [B*hidden_size]
    float* q;           // [B*q_dim]
    float* k;           // [B*kv_dim]
    float* v;           // [B*kv_dim]
    float* attn_out;    // [B*q_dim]
    float* logits;      // [B*vocab_size]
    int32_t* qxe;       // [B*max_ng*4]
    int32_t* qxo;
    float* sx;          // [B*max_ng]
    int32_t* sumq;
    int32_t* qxe2;      // [B*max_ng*4]
    int32_t* qxo2;
    float* sx2;
    int32_t* sumq2;

    // FP16 KV cache: [n_layers, B, max_seq, n_kv_heads, head_dim]
    void* k_cache;
    void* v_cache;

    cudaGraphExec_t graph;
    int32_t graph_enabled;
    int32_t graph_captured;
};

int lev_batch_session_destroy(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    if (s->stream != nullptr) {
        cudaStreamSynchronize(s->stream);
    }
    if (s->graph_captured && s->graph != nullptr) {
        cudaGraphExecDestroy(s->graph);
    }
    if (s->stream != nullptr) {
        cudaStreamDestroy(s->stream);
    }
    if (s->d_step_params != nullptr) cudaFree(s->d_step_params);
    if (s->h_step_params != nullptr) cudaFreeHost(s->h_step_params);
    if (s->d_next_toks != nullptr) cudaFree(s->d_next_toks);
    if (s->h_next_toks != nullptr) cudaFreeHost(s->h_next_toks);
    if (s->d_inv_freq != nullptr) cudaFree(s->d_inv_freq);
    if (s->d_argmax_vals != nullptr) cudaFree(s->d_argmax_vals);
    if (s->d_argmax_idxs != nullptr) cudaFree(s->d_argmax_idxs);
    if (s->x != nullptr) cudaFree(s->x);
    if (s->q != nullptr) cudaFree(s->q);
    if (s->k != nullptr) cudaFree(s->k);
    if (s->v != nullptr) cudaFree(s->v);
    if (s->attn_out != nullptr) cudaFree(s->attn_out);
    if (s->logits != nullptr) cudaFree(s->logits);
    if (s->qxe != nullptr) cudaFree(s->qxe);
    if (s->qxo != nullptr) cudaFree(s->qxo);
    if (s->sx != nullptr) cudaFree(s->sx);
    if (s->sumq != nullptr) cudaFree(s->sumq);
    if (s->qxe2 != nullptr) cudaFree(s->qxe2);
    if (s->qxo2 != nullptr) cudaFree(s->qxo2);
    if (s->sx2 != nullptr) cudaFree(s->sx2);
    if (s->sumq2 != nullptr) cudaFree(s->sumq2);
    if (s->k_cache != nullptr) cudaFree(s->k_cache);
    if (s->v_cache != nullptr) cudaFree(s->v_cache);
    if (s->layers_copy != nullptr) free(s->layers_copy);
    free(s);
    return 0;
}

int lev_batch_session_create_k(
    const LevModelDesc* m,
    int32_t B,
    int32_t enable_graph,
    int32_t steps_per_launch,
    void** out_session
) {
    if (m == nullptr || out_session == nullptr || m->layers == nullptr || m->n_layers <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    // Cycle 6: the batched decode path is Q4_0-only. A Q4_K_M model must use
    // the single-stream decode session; this fails loudly instead of silently
    // running Q4_K weights through the Q4_0 batch kernels.
    if (m->q4k_mode != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (B != 1 && B != 2 && B != 4 && B != 8) {
        return (int)cudaErrorInvalidValue;
    }
    if (steps_per_launch < 1 || steps_per_launch > LEV_MAX_STEPS) {
        return (int)cudaErrorInvalidValue;
    }
    *out_session = nullptr;

    LevBatchSession* s = (LevBatchSession*)calloc(1, sizeof(LevBatchSession));
    if (s == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    s->desc = *m;
    s->B = B;
    s->steps_per_launch = steps_per_launch;
    s->graph_enabled = enable_graph ? 1 : 0;
    s->graph_captured = 0;

    size_t layers_bytes = (size_t)m->n_layers * sizeof(LevLayerWeights);
    s->layers_copy = (LevLayerWeights*)malloc(layers_bytes);
    if (s->layers_copy == nullptr) {
        lev_batch_session_destroy(s);
        return (int)cudaErrorMemoryAllocation;
    }
    memcpy(s->layers_copy, m->layers, layers_bytes);
    s->desc.layers = s->layers_copy;

    cudaError_t err = cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        lev_batch_session_destroy(s);
        return (int)err;
    }

    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const int32_t half_dim = m->head_dim >> 1;
    const int32_t max_ng = (D > I ? D : I) / LEV_Q4_GROUP_SIZE;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const size_t kv_bytes = (size_t)B * (size_t)m->n_layers * kv_layer_elems * sizeof(__half);
    s->max_ng = max_ng;
    s->lm_blocks = (m->vocab_size + 8 * LEV_DP4A_R - 1) / (8 * LEV_DP4A_R);

    if ((err = cudaMalloc((void**)&s->d_step_params,
                          (size_t)LEV_MAX_STEPS * (size_t)B * 2 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_step_params,
                             (size_t)B * 2 * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_next_toks,
                          (size_t)LEV_MAX_STEPS * (size_t)B * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&s->h_next_toks,
                             (size_t)LEV_MAX_STEPS * (size_t)B * sizeof(int32_t),
                             cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_inv_freq, (size_t)half_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_vals,
                          (size_t)B * (size_t)s->lm_blocks * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->d_argmax_idxs,
                          (size_t)B * (size_t)s->lm_blocks * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->x, (size_t)B * (size_t)D * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->q, (size_t)B * (size_t)q_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->k, (size_t)B * (size_t)kv_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->v, (size_t)B * (size_t)kv_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->attn_out, (size_t)B * (size_t)q_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->logits, (size_t)B * (size_t)m->vocab_size * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxe, (size_t)B * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxo, (size_t)B * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sx, (size_t)B * (size_t)max_ng * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sumq, (size_t)B * (size_t)max_ng * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxe2, (size_t)B * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->qxo2, (size_t)B * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sx2, (size_t)B * (size_t)max_ng * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->sumq2, (size_t)B * (size_t)max_ng * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->k_cache, kv_bytes)) != cudaSuccess ||
        (err = cudaMalloc((void**)&s->v_cache, kv_bytes)) != cudaSuccess) {
        lev_batch_session_destroy(s);
        return (int)err;
    }

    int32_t freq_blocks = (half_dim + 127) / 128;
    init_rope_inv_freq<<<freq_blocks, 128, 0, s->stream>>>(
        s->d_inv_freq, half_dim, m->head_dim, m->rope_theta
    );
    err = cudaStreamSynchronize(s->stream);
    if (err != cudaSuccess) {
        lev_batch_session_destroy(s);
        return (int)err;
    }

    *out_session = (void*)s;
    return 0;
}

// Enqueue one full batched decode step on s->stream. All pointers are baked
// into the captured graph; only d_step_params contents change between launches.
static void lev_batch_launch_ops(LevBatchSession* s, int32_t compute_logits, int32_t step_idx) {
    const LevModelDesc* m = &s->desc;
    cudaStream_t stream = s->stream;
    const int32_t B = s->B;
    const int32_t max_ng = s->max_ng;
    int32_t* step_params = s->d_step_params + (size_t)step_idx * (size_t)B * 2;
    int32_t* next_tok = s->d_next_toks + (size_t)step_idx * (size_t)B;
    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const int32_t fuse_attn_quant = ((m->head_dim & 31) == 0) ? 1 : 0;
    const int32_t f16 = m->scales_f16;

    // 1. Token embedding for every sequence -> x[B][D]
    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        if (f16) {
            embed_q4_0_batch<true><<<dim3(blocks, B), 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, s->x, step_params, D
            );
        } else {
            embed_q4_0_batch<false><<<dim3(blocks, B), 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, s->x, step_params, D
            );
        }
    }

    // 2. Transformer layers: 8 kernels each
    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        // [n_layers, B, max_seq, kv_dim] slab for this layer.
        __half* kc = (__half*)s->k_cache + (size_t)l * (size_t)B * kv_layer_elems;
        __half* vc = (__half*)s->v_cache + (size_t)l * (size_t)B * kv_layer_elems;

        // 2a. Pre-attention RMSNorm + quant (one block per sequence)
        rmsnorm_quant_f32_batch<<<B, 256, 0, stream>>>(
            s->x, lw.attn_norm, s->qxe, s->qxo, s->sx, s->sumq, D, m->rms_eps, max_ng
        );

        // 2b. Fused Q + K + V projection for all sequences
        launch_dp4a_qkv_batch(
            lw, s->qxe, s->qxo, s->sx, s->sumq,
            s->q, s->k, s->v, q_dim, kv_dim, D, B, max_ng, f16, stream
        );

        // 2c. RoPE + FP16 KV-cache append (pos from step_params[b*2+1])
        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            rope_and_kv_store_batch<<<dim3(blocks, B), 256, 0, stream>>>(
                s->q, s->k, s->v, kc, vc, s->d_inv_freq,
                step_params,
                m->n_heads, m->n_kv_heads, m->head_dim, m->rope_theta,
                q_dim, kv_dim, m->max_seq
            );
        }

        // 2d. Fused GQA attention + quant (one block per sequence/head)
        attn_decode_gqa_quant_batch<<<dim3(m->n_heads, B), m->head_dim, 0, stream>>>(
            s->q, kc, vc, s->attn_out,
            s->qxe, s->qxo, s->sx, s->sumq,
            step_params,
            m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant,
            q_dim, kv_dim, m->max_seq, max_ng
        );
        if (!fuse_attn_quant) {
            for (int32_t b = 0; b < B; ++b) {
                launch_quant_x(
                    s->attn_out + (size_t)b * (size_t)q_dim,
                    s->qxe + (size_t)b * (size_t)max_ng * 4,
                    s->qxo + (size_t)b * (size_t)max_ng * 4,
                    s->sx + (size_t)b * (size_t)max_ng,
                    s->sumq + (size_t)b * (size_t)max_ng,
                    q_dim, stream
                );
            }
        }

        // 2e. Attention output projection + residual add into x
        launch_dp4a_batch(
            lw.wo_pw, lw.wo_sc, s->qxe, s->qxo, s->sx, s->sumq,
            nullptr, s->x, D, q_dim, 1, B, max_ng, f16, stream
        );

        // 2f. Pre-MLP RMSNorm + quant
        rmsnorm_quant_f32_batch<<<B, 256, 0, stream>>>(
            s->x, lw.ffn_norm, s->qxe, s->qxo, s->sx, s->sumq, D, m->rms_eps, max_ng
        );

        // 2g. Fused Gate + Up + SwiGLU + quant (buffer A -> buffer B)
        launch_gate_up_batch(
            lw.wgate_pw, lw.wgate_sc, lw.wup_pw, lw.wup_sc,
            s->qxe, s->qxo, s->sx, s->sumq,
            s->qxe2, s->qxo2, s->sx2, s->sumq2,
            I, D, B, max_ng, f16, stream
        );

        // 2h. Down projection (buffer B) + residual add into x
        launch_dp4a_batch(
            lw.wdown_pw, lw.wdown_sc, s->qxe2, s->qxo2, s->sx2, s->sumq2,
            nullptr, s->x, D, I, 1, B, max_ng, f16, stream
        );
    }

    // 3. Final RMSNorm + fused LM head + 2-stage greedy argmax per sequence
    if (compute_logits != 0) {
        rmsnorm_quant_f32_batch<<<B, 256, 0, stream>>>(
            s->x, m->out_norm, s->qxe, s->qxo, s->sx, s->sumq, D, m->rms_eps, max_ng
        );
        launch_lm_head_argmax_batch(
            m->lm_head_pw, m->lm_head_sc,
            s->qxe, s->qxo, s->sx, s->sumq,
            s->logits, s->d_argmax_vals, s->d_argmax_idxs,
            m->vocab_size, D, B, max_ng, s->lm_blocks, f16, stream
        );
        argmax_stage2_batch<<<B, 256, 0, stream>>>(
            s->d_argmax_vals, s->d_argmax_idxs, next_tok, s->lm_blocks
        );
    }
}

// Capture K batched decode steps + the H2D/D2H copies into one graph.
static cudaError_t lev_batch_capture_graph(LevBatchSession* s) {
    cudaStream_t stream = s->stream;
    const int32_t K = s->steps_per_launch;
    const int32_t B = s->B;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        return err;
    }
    (void)cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, (size_t)B * 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream
    );
    for (int32_t i = 0; i < K; ++i) {
        if (i > 0) {
            advance_step_params_batch<<<1, B, 0, stream>>>(
                s->d_step_params + (size_t)i * (size_t)B * 2,
                s->d_step_params,
                s->d_next_toks + (size_t)(i - 1) * (size_t)B,
                B, i
            );
        }
        lev_batch_launch_ops(s, 1, i);
    }
    (void)cudaMemcpyAsync(
        s->h_next_toks, s->d_next_toks, (size_t)K * (size_t)B * sizeof(int32_t),
        cudaMemcpyDeviceToHost, stream
    );
    cudaGraph_t graph = nullptr;
    err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        return err;
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph, graph, 0);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11040
    cudaError_t inst_err = cudaGraphInstantiateWithFlags(&s->graph, graph, 0);
#else
    cudaError_t inst_err = cudaGraphInstantiate(&s->graph, graph, nullptr, nullptr, 0);
#endif
    cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess) {
        return inst_err;
    }
    s->graph_captured = 1;
    return cudaSuccess;
}

// Launch one K-step batched decode graph. `tokens`/`pos` are the B step-0
// inputs; `out_tokens` receives K*B greedy tokens in step-major order
// (step i, sequence b -> out_tokens[i*B + b]).
int lev_batch_session_step_k(
    void* session_ptr,
    const int32_t* tokens,
    const int32_t* pos,
    int32_t* out_tokens
) {
    if (session_ptr == nullptr || tokens == nullptr || pos == nullptr || out_tokens == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    const int32_t K = s->steps_per_launch;
    const int32_t B = s->B;
    for (int32_t b = 0; b < B; ++b) {
        if (pos[b] < 0 || pos[b] + K > s->desc.max_seq) {
            return (int)cudaErrorInvalidValue;
        }
    }

    if (s->graph_enabled && !s->graph_captured) {
        cudaError_t sync_err = cudaStreamSynchronize(s->stream);
        if (sync_err != cudaSuccess) {
            return (int)sync_err;
        }
        cudaError_t cap_err = lev_batch_capture_graph(s);
        if (cap_err != cudaSuccess) {
            s->graph_enabled = 0;
            (void)cudaGetLastError();
        }
    }

    if (s->graph_captured) {
        volatile int32_t* h = s->h_step_params;
        for (int32_t b = 0; b < B; ++b) {
            h[b * 2 + 0] = tokens[b];
            h[b * 2 + 1] = pos[b];
        }
        cudaError_t err = cudaGraphLaunch(s->graph, s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        volatile int32_t* hout = s->h_next_toks;
        for (int32_t i = 0; i < K; ++i) {
            for (int32_t b = 0; b < B; ++b) {
                out_tokens[i * B + b] = hout[i * B + b];
            }
        }
        return 0;
    }

    // Fallback: K sequential batched steps; the host feeds every sequence.
    int32_t cur[LEV_MAX_BATCH];
    for (int32_t b = 0; b < B; ++b) {
        cur[b] = tokens[b];
    }
    for (int32_t i = 0; i < K; ++i) {
        volatile int32_t* h = s->h_step_params;
        for (int32_t b = 0; b < B; ++b) {
            h[b * 2 + 0] = cur[b];
            h[b * 2 + 1] = pos[b] + i;
        }
        cudaError_t err = cudaMemcpyAsync(
            s->d_step_params, s->h_step_params, (size_t)B * 2 * sizeof(int32_t),
            cudaMemcpyHostToDevice, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        lev_batch_launch_ops(s, 1, 0);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaMemcpyAsync(
            s->h_next_toks, s->d_next_toks, (size_t)B * sizeof(int32_t),
            cudaMemcpyDeviceToHost, s->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(s->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
        volatile int32_t* hout = s->h_next_toks;
        for (int32_t b = 0; b < B; ++b) {
            cur[b] = hout[b];
            out_tokens[i * B + b] = cur[b];
        }
    }
    return 0;
}

// Single batched step without the graph (prefill-style or fallback use).
int lev_batch_session_step(
    void* session_ptr,
    const int32_t* tokens,
    const int32_t* pos,
    int32_t compute_logits
) {
    if (session_ptr == nullptr || tokens == nullptr || pos == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    const int32_t B = s->B;
    for (int32_t b = 0; b < B; ++b) {
        if (pos[b] < 0 || pos[b] >= s->desc.max_seq) {
            return (int)cudaErrorInvalidValue;
        }
    }
    volatile int32_t* h = s->h_step_params;
    for (int32_t b = 0; b < B; ++b) {
        h[b * 2 + 0] = tokens[b];
        h[b * 2 + 1] = pos[b];
    }
    cudaError_t err = cudaMemcpyAsync(
        s->d_step_params, s->h_step_params, (size_t)B * 2 * sizeof(int32_t),
        cudaMemcpyHostToDevice, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    lev_batch_launch_ops(s, compute_logits, 0);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_batch_session_read_logits(void* session_ptr, int32_t seq_idx, float* host_dst) {
    if (session_ptr == nullptr || host_dst == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    if (seq_idx < 0 || seq_idx >= s->B) {
        return (int)cudaErrorInvalidValue;
    }
    size_t bytes = (size_t)s->desc.vocab_size * sizeof(float);
    cudaError_t err = cudaMemcpyAsync(
        host_dst,
        (const float*)s->logits + (size_t)seq_idx * (size_t)s->desc.vocab_size,
        bytes, cudaMemcpyDeviceToHost, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    return (int)cudaStreamSynchronize(s->stream);
}

// Copy the first n_tokens KV positions of every layer from a single-sequence
// cache ([n_layers][max_seq][kv_dim]) into batch slot seq_idx of this
// session's [n_layers][B][max_seq][kv_dim] cache. One strided 2D copy per
// cache; the caller syncs the session stream.
int lev_batch_session_import_kv(
    void* session_ptr,
    int32_t seq_idx,
    const void* src_k,
    const void* src_v,
    int32_t n_tokens
) {
    if (session_ptr == nullptr || src_k == nullptr || src_v == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    if (seq_idx < 0 || seq_idx >= s->B) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_tokens < 0 || n_tokens > s->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_tokens == 0) {
        return 0;
    }
    size_t kv_dim = (size_t)s->desc.n_kv_heads * (size_t)s->desc.head_dim;
    size_t layer_stride = (size_t)s->desc.max_seq * kv_dim * sizeof(__half);
    size_t width = (size_t)n_tokens * kv_dim * sizeof(__half);
    size_t height = (size_t)s->desc.n_layers;
    size_t dst_pitch = (size_t)s->B * layer_stride;
    size_t src_pitch = layer_stride;
    cudaError_t err = cudaMemcpy2DAsync(
        (char*)s->k_cache + (size_t)seq_idx * layer_stride, dst_pitch,
        src_k, src_pitch, width, height,
        cudaMemcpyDeviceToDevice, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaMemcpy2DAsync(
        (char*)s->v_cache + (size_t)seq_idx * layer_stride, dst_pitch,
        src_v, src_pitch, width, height,
        cudaMemcpyDeviceToDevice, s->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    return 0;
}

int lev_batch_session_sync(void* session_ptr) {
    if (session_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    return (int)cudaStreamSynchronize(s->stream);
}

int lev_batch_session_graph_active(void* session_ptr) {
    if (session_ptr == nullptr) {
        return 0;
    }
    LevBatchSession* s = (LevBatchSession*)session_ptr;
    return s->graph_captured ? 1 : 0;
}

// Backward-compatible stateless single-step launcher (same fused kernels, no
// graph). It always uses the baseline launchers; the qualified decode path is
// the CUDA-Graph session (lev_session_*), which reads LevModelDesc.sched.
int lev_decode_step(
    const LevModelDesc* m,
    int32_t token_id,
    int32_t pos,
    int32_t compute_logits,
    void* stream_ptr
) {
    if (m == nullptr || pos < 0 || pos >= m->max_seq) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int32_t D = m->hidden_size;
    const int32_t I = m->intermediate_size;
    const int32_t q_dim = m->n_heads * m->head_dim;
    const int32_t kv_dim = m->n_kv_heads * m->head_dim;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;
    const int32_t fuse_attn_quant = ((m->head_dim & 31) == 0) ? 1 : 0;
    const int32_t f16 = m->scales_f16;

    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        if (f16) {
            embed_q4_0<true><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, nullptr, token_id, D
            );
        } else {
            embed_q4_0<false><<<blocks, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, m->x, nullptr, token_id, D
            );
        }
    }

    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        __half* kc = (__half*)m->k_cache + (size_t)l * kv_layer_elems;
        __half* vc = (__half*)m->v_cache + (size_t)l * kv_layer_elems;
        const int32_t q4k_r = m->q4k_rows_per_warp;
        const int32_t q4k_variant = m->q4k_variant;
        const int q4k_attn = (lw.wq_q4k != nullptr || lw.wk_q4k != nullptr ||
                              lw.wv_q4k != nullptr);
        const int q4k_mlp_in = (lw.wgate_q4k != nullptr || lw.wup_q4k != nullptr);
        const int q4k_mlp_out = (lw.wdown_q4k != nullptr);

        if (q4k_attn && q4k_variant == 0) {
            rmsnorm_quant_f32_xn<<<1, 256, 0, stream>>>(
                m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, m->xn,
                D, m->rms_eps
            );
        } else {
            rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
                m->x, lw.attn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
            );
        }
        if (q4k_attn) {
            if (lw.wq_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wq_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->q, q_dim, D, q4k_r, lw.bq, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wq_pw, lw.wq_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bq, m->q, q_dim, D, 0, f16, stream
                );
            }
            if (lw.wk_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wk_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->k, kv_dim, D, q4k_r, lw.bk, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wk_pw, lw.wk_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bk, m->k, kv_dim, D, 0, f16, stream
                );
            }
            if (lw.wv_q4k != nullptr) {
                lev_launch_q4k_site(
                    q4k_variant, lw.wv_q4k, m->xn, m->qxe, m->qxo, m->sx,
                    m->sumq, m->v, kv_dim, D, q4k_r, lw.bv, 0, stream
                );
            } else {
                launch_dp4a(
                    lw.wv_pw, lw.wv_sc, m->qxe, m->qxo, m->sx, m->sumq,
                    lw.bv, m->v, kv_dim, D, 0, f16, stream
                );
            }
        } else {
            launch_dp4a_qkv(
                lw, m->qxe, m->qxo, m->sx, m->sumq,
                m->q, m->k, m->v, q_dim, kv_dim, D, f16, stream
            );
        }

        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            rope_and_kv_store<<<blocks, 256, 0, stream>>>(
                m->q, m->k, m->v, kc, vc, nullptr, nullptr, pos,
                m->n_heads, m->n_kv_heads, m->head_dim, m->rope_theta
            );
        }

        if (lw.wo_q4k != nullptr && q4k_variant == 0) {
            // Same cycle-6 fix as the session dispatch: a native Q4_K
            // attn_output needs the fp32 attention output.
            attn_decode_gqa_quant_f32<<<m->n_heads, m->head_dim, 0, stream>>>(
                m->q, kc, vc, m->attn_out,
                m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, pos + 1,
                m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
            );
        } else {
            attn_decode_gqa_quant<<<m->n_heads, m->head_dim, 0, stream>>>(
                m->q, kc, vc, m->attn_out,
                m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, pos + 1,
                m->n_heads, m->n_kv_heads, m->head_dim, fuse_attn_quant
            );
        }
        if (!fuse_attn_quant) {
            launch_quant_x(m->attn_out, m->qxe, m->qxo, m->sx, m->sumq, q_dim, stream);
        }

        if (lw.wo_q4k != nullptr) {
            lev_launch_q4k_site(
                q4k_variant, lw.wo_q4k, m->attn_out, m->qxe, m->qxo, m->sx,
                m->sumq, m->x, D, q_dim, q4k_r, nullptr, 1, stream
            );
        } else {
            launch_dp4a(
                lw.wo_pw, lw.wo_sc, m->qxe, m->qxo, m->sx, m->sumq,
                nullptr, m->x, D, q_dim, 1, f16, stream
            );
        }

        if (q4k_mlp_in && q4k_variant == 0) {
            rmsnorm_quant_f32_xn<<<1, 256, 0, stream>>>(
                m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, m->xn,
                D, m->rms_eps
            );
        } else {
            rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
                m->x, lw.ffn_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
            );
        }
        if (lw.wgate_q4k != nullptr) {
            lev_launch_q4k_site(
                q4k_variant, lw.wgate_q4k, m->xn, m->qxe, m->qxo, m->sx,
                m->sumq, m->gate, I, D, q4k_r, nullptr, 0, stream
            );
        } else {
            launch_dp4a(lw.wgate_pw, lw.wgate_sc, m->qxe, m->qxo, m->sx, m->sumq,
                        nullptr, m->gate, I, D, 0, f16, stream);
        }
        if (lw.wup_q4k != nullptr) {
            lev_launch_q4k_site(
                q4k_variant, lw.wup_q4k, m->xn, m->qxe, m->qxo, m->sx,
                m->sumq, m->up, I, D, q4k_r, nullptr, 0, stream
            );
        } else {
            launch_dp4a(lw.wup_pw, lw.wup_sc, m->qxe, m->qxo, m->sx, m->sumq,
                        nullptr, m->up, I, D, 0, f16, stream);
        }
        if (q4k_mlp_out) {
            int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
            int32_t blocks = (ng_i + 7) / 8;
            if (q4k_variant != 0) {
                // Cycle 7: dp4a down reads the int8 SwiGLU output.
                swiglu_quant_f32<<<blocks, 256, 0, stream>>>(
                    m->gate, m->up, m->qxe, m->qxo, m->sx, m->sumq, ng_i
                );
            } else {
                swiglu_f32<<<blocks, 256, 0, stream>>>(
                    m->gate, m->up, m->ffn_act, ng_i
                );
            }
            lev_launch_q4k_site(
                q4k_variant, lw.wdown_q4k, m->ffn_act, m->qxe, m->qxo,
                m->sx, m->sumq, m->x, D, I, q4k_r, nullptr, 1, stream
            );
        } else {
            int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
            int32_t blocks = (ng_i + 7) / 8;
            swiglu_quant_f32<<<blocks, 256, 0, stream>>>(
                m->gate, m->up, m->qxe, m->qxo, m->sx, m->sumq, ng_i
            );
            launch_dp4a(lw.wdown_pw, lw.wdown_sc, m->qxe, m->qxo, m->sx, m->sumq,
                        nullptr, m->x, D, I, 1, f16, stream);
        }
    }

    if (compute_logits != 0) {
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            m->x, m->out_norm, m->qxe, m->qxo, m->sx, m->sumq, D, m->rms_eps
        );
        launch_dp4a(
            m->lm_head_pw, m->lm_head_sc,
            m->qxe, m->qxo, m->sx, m->sumq,
            nullptr, m->logits, m->vocab_size, D, 0, f16, stream
        );
        argmax_f32<<<1, 256, 0, stream>>>(m->logits, m->next_tok, m->vocab_size);
    }

    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Cycle 2 per-shape qualification entry points.
//
// cand < 0 runs the current baseline launcher (the oracle). cand >= 0 selects
// a bounded (R, U) candidate; for the standalone matvec `wpb` is the swept
// warps/block, for gate/up it is derived from R (32/R warps cover the block's
// 32 output rows). Timed launches use CUDA events around `reps` back-to-back
// launches on the default stream, which is the same serialization the decode
// graph sees.
// ---------------------------------------------------------------------------

int lev_q4_matvec_run(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16
) {
    int32_t ng = k / LEV_Q4_GROUP_SIZE;
    if (cand < 0) {
        launch_dp4a(pw, sc, qxe, qxo, sx, sumq, bias, y, m, k, add_to_y,
                    scales_f16, 0);
    } else {
        launch_dp4a_ru(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y, m, ng,
                       add_to_y, scales_f16, 0);
    }
    return (int)cudaGetLastError();
}

int lev_q4_matvec_bench(
    int32_t cand,
    int32_t wpb,
    const void* pw,
    const void* sc,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    const float* bias,
    float* y,
    int32_t m,
    int32_t k,
    int32_t add_to_y,
    int32_t scales_f16,
    int32_t reps,
    float* out_ms
) {
    if (out_ms == nullptr || reps <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    *out_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaError_t err = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return (int)err;
    }
    // Warm the instruction cache and the launch path before timing.
    int rc = lev_q4_matvec_run(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y,
                               m, k, add_to_y, scales_f16);
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return (int)err;
    }
    for (int32_t i = 0; i < reps; ++i) {
        int rc2 = lev_q4_matvec_run(cand, wpb, pw, sc, qxe, qxo, sx, sumq, bias, y,
                                    m, k, add_to_y, scales_f16);
        if (rc2 != 0) {
            err = (cudaError_t)rc2;
            break;
        }
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(stop, 0);
    }
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(stop);
    }
    if (err == cudaSuccess) {
        err = cudaEventElapsedTime(out_ms, start, stop);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return (int)err;
}

int lev_gate_up_run(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16
) {
    if (cand < 0) {
        int32_t ng_i = intermediate_size / LEV_Q4_GROUP_SIZE;
        int32_t ng_d = hidden_size / LEV_Q4_GROUP_SIZE;
        if (scales_f16) {
            dp4a_gate_up_swiglu_quant<true><<<ng_i, 256, 0, 0>>>(
                (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                qxe_in, qxo_in, sx_in, sumq_in,
                qxe_out, qxo_out, sx_out, sumq_out, ng_d
            );
        } else {
            dp4a_gate_up_swiglu_quant<false><<<ng_i, 256, 0, 0>>>(
                (const uint4*)wg_pw, wg_sc, (const uint4*)wu_pw, wu_sc,
                qxe_in, qxo_in, sx_in, sumq_in,
                qxe_out, qxo_out, sx_out, sumq_out, ng_d
            );
        }
    } else {
        launch_gate_up_ru(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                          qxe_in, qxo_in, sx_in, sumq_in,
                          qxe_out, qxo_out, sx_out, sumq_out,
                          intermediate_size, hidden_size, scales_f16, 0);
    }
    return (int)cudaGetLastError();
}

int lev_gate_up_bench(
    int32_t cand,
    const void* wg_pw,
    const void* wg_sc,
    const void* wu_pw,
    const void* wu_sc,
    const int32_t* qxe_in,
    const int32_t* qxo_in,
    const float* sx_in,
    const int32_t* sumq_in,
    int32_t* qxe_out,
    int32_t* qxo_out,
    float* sx_out,
    int32_t* sumq_out,
    int32_t intermediate_size,
    int32_t hidden_size,
    int32_t scales_f16,
    int32_t reps,
    float* out_ms
) {
    if (out_ms == nullptr || reps <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    *out_ms = 0.0f;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaError_t err = cudaEventCreate(&start);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaEventCreate(&stop);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        return (int)err;
    }
    int rc = lev_gate_up_run(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                             qxe_in, qxo_in, sx_in, sumq_in,
                             qxe_out, qxo_out, sx_out, sumq_out,
                             intermediate_size, hidden_size, scales_f16);
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    err = cudaEventRecord(start, 0);
    if (err != cudaSuccess) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return (int)err;
    }
    for (int32_t i = 0; i < reps; ++i) {
        int rc2 = lev_gate_up_run(cand, wg_pw, wg_sc, wu_pw, wu_sc,
                                  qxe_in, qxo_in, sx_in, sumq_in,
                                  qxe_out, qxo_out, sx_out, sumq_out,
                                  intermediate_size, hidden_size, scales_f16);
        if (rc2 != 0) {
            err = (cudaError_t)rc2;
            break;
        }
    }
    if (err == cudaSuccess) {
        err = cudaEventRecord(stop, 0);
    }
    if (err == cudaSuccess) {
        err = cudaEventSynchronize(stop);
    }
    if (err == cudaSuccess) {
        err = cudaEventElapsedTime(out_ms, start, stop);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return (int)err;
}

// Thin CUDA runtime helpers so Python driver needs no cupy/torch/pycuda.
int lev_cuda_malloc(void** ptr, size_t bytes) {
    return (int)cudaMalloc(ptr, bytes);
}

int lev_cuda_free(void* ptr) {
    return (int)cudaFree(ptr);
}

int lev_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int lev_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int lev_cuda_memset(void* dst, int value, size_t bytes) {
    return (int)cudaMemset(dst, value, bytes);
}

int lev_cuda_sync(void) {
    return (int)cudaDeviceSynchronize();
}

int lev_cuda_device_name(char* buf, int32_t buf_len) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        return (int)err;
    }
    int i = 0;
    for (; i + 1 < buf_len && prop.name[i] != '\0'; ++i) {
        buf[i] = prop.name[i];
    }
    if (buf_len > 0) {
        buf[i] = '\0';
    }
    return 0;
}

}  // extern "C"
"""
