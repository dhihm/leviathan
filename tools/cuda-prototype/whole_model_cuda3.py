"""CUDA source for the standalone whole-model decode driver (part C).

Split out of whole_model.py so each file stays small enough to push through the
GitHub API. Kept byte-for-byte identical to whole_model3.cu (cycle 4 chunked
prefill: the dp4a_gemm_rows projection kernel, row-rope/KV-store, chunk
attention, SwiGLU+quant rows and the LevPrefillCtx entry points); whole_model.py
concatenates CUDA_SRC_A + CUDA_SRC_B + CUDA_SRC_C, writes the result to a
temporary .cu and compiles it with nvcc.

Byte-for-byte sync with whole_model3.cu is checked by --selftest.
"""

CUDA_SRC_C = r"""// ---------------------------------------------------------------------------
// 10. Chunked prefill (cycle 4, AUTONOMOUS_LOOP backlog #4).
//
// Catalog op: q4_prefill_chunk. A prompt chunk of M token rows is pushed
// through every weight matrix in one pass instead of M sequential decode
// steps. The prompt-end logits are bit-identical to token-by-token prefill:
//
//   * every projection output element is still produced by ONE warp whose 32
//     lanes stride the K groups (g = lane, lane+32, ...) and reduce with the
//     same 32-lane butterfly as lev_dot_rows / lev_store_rows. The warp owns
//     R output rows x MT token columns, so the weight for (row, g) is loaded
//     once and reused by all MT columns while the per-element accumulation
//     order stays exactly the decode order.
//   * attention keeps the decode kernel's sequential online-softmax loop over
//     t = 0..pos, so chunk row i at position pos0+i sees the same keys in the
//     same order and applies the same m/l/acc update as a decode step there.
//   * RoPE + KV store, RMSNorm + quant, SwiGLU + quant and the LM head are the
//     verified decode kernels applied row-for-row (batched row variants).
//
// Launch shape: 256 threads = 8 warps = (NWROW x NWCOL) = (2 x 4) warps, each
// warp computing R=8 rows x MT=4 columns, i.e. a 16 x 16 output tile per block
// and grid = (ceil(m/16), ceil(M/16)). Weight bytes are read once per row tile
// and reused across all MT*NWCOL = 16 token columns of the block; the M
// columns are the only extra traffic, and they stay L2-resident.
//
// Bounded candidates: M in {16, 32, 64} (chunk rows), qualified by the Python
// harness against token-by-token prefill logits. The tail chunk is short:
// lev_prefill_run_chunk accepts 1 <= n <= M rows, so any prompt length works.
// ---------------------------------------------------------------------------

static constexpr int LEV_MAX_CHUNK = 64;

// GEMM tile: warp computes R rows x MT columns; block = NWROW*8 warps.
template<int R, int MT, int NWROW, bool F16SC>
__global__ void dp4a_gemm_rows(
    const uint4* __restrict__ pw,
    const void* __restrict__ scales,
    const int32_t* __restrict__ qxe,
    const int32_t* __restrict__ qxo,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sumq,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t num_groups,
    int32_t max_ng,
    int32_t n_cols,
    int32_t add_to_y
) {
    constexpr int NWCOL = 8 / NWROW;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int rg = wid / NWCOL;
    int cg = wid - rg * NWCOL;

    int row0 = ((int)blockIdx.x * NWROW + rg) * R;
    int col0 = ((int)blockIdx.y * NWCOL + cg) * MT;
    if (row0 >= m) {
        return;
    }

    const int4* __restrict__ qxe4 = (const int4*)qxe;
    const int4* __restrict__ qxo4 = (const int4*)qxo;
    const uint4* __restrict__ pw_warp = pw + (size_t)row0 * (size_t)num_groups;
    const void* sc_warp =
        (const char*)scales + (size_t)row0 * (size_t)num_groups * (F16SC ? 2 : 4);

    float acc[R * MT];
    #pragma unroll
    for (int i = 0; i < R * MT; ++i) {
        acc[i] = 0.0f;
    }

    const int valid = m - row0;
    const bool full = (valid >= R);

    // Same lane-strided group order as lev_dot_rows: for a fixed output element
    // the additions happen in g = lane, lane+32, lane+64, ... order.
    for (int g = lane; g < num_groups; g += 32) {
        #pragma unroll
        for (int c = 0; c < MT; ++c) {
            int col = col0 + c;
            if (col < n_cols) {
                size_t act = (size_t)col * (size_t)max_ng + (size_t)g;
                int4 qe = qxe4[act];
                int4 qo = qxo4[act];
                float sv = sx[act];
                int32_t neg8 = -(sumq[act] << 3);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (full || r < valid) {
                        size_t idx = (size_t)r * (size_t)num_groups + (size_t)g;
                        acc[r * MT + c] +=
                            (float)dp4a_group32(pw_warp[idx], qe, qo, neg8)
                            * lev_ld_scale<F16SC>(sc_warp, idx) * sv;
                    }
                }
            }
        }
    }

    // Same 32-lane butterfly and store order as lev_store_rows_batch.
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (full || r < valid) {
            #pragma unroll
            for (int c = 0; c < MT; ++c) {
                int col = col0 + c;
                if (col < n_cols) {
                    float a = acc[r * MT + c];
                    #pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        a += __shfl_down_sync(0xffffffffu, a, o);
                    }
                    if (lane == 0) {
                        if (bias != nullptr) {
                            a += bias[row0 + r];
                        }
                        size_t yi = (size_t)col * (size_t)m + (size_t)(row0 + r);
                        if (add_to_y != 0) {
                            y[yi] += a;
                        } else {
                            y[yi] = a;
                        }
                    }
                }
            }
        }
    }
}

// Token embedding for the M rows of one chunk; the token id is read from the
// device prompt array (staged once per prompt, so no per-chunk H2D is needed).
template<bool F16SC>
__global__ void embed_q4_0_rows(
    const uint8_t* __restrict__ pw,
    const void* __restrict__ scales,
    float* __restrict__ out,
    const int32_t* __restrict__ tokens,
    int32_t hidden_size
) {
    int row = (int)blockIdx.y;
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int num_pairs = hidden_size >> 1;
    if (pair >= num_pairs) {
        return;
    }
    int32_t token_id = tokens[row];
    int num_groups = hidden_size >> 5;
    int col_even = pair << 1;
    int g = col_even >> 5;
    uint8_t byte_val = pw[(size_t)token_id * (size_t)num_pairs + (size_t)pair];
    float sc = lev_ld_scale<F16SC>(scales, (size_t)token_id * (size_t)num_groups + (size_t)g);
    int qe = (int)(byte_val & 0x0Fu) - 8;
    int qo = (int)(byte_val >> 4) - 8;
    out[(size_t)row * (size_t)hidden_size + (size_t)col_even] = (float)qe * sc;
    out[(size_t)row * (size_t)hidden_size + (size_t)col_even + 1] = (float)qo * sc;
}

// RoPE + FP16 KV append for the M rows of one chunk. Row i sits at absolute
// position pos0 + i, so the rope angles and the KV slots are exactly the ones
// a token-by-token prefill would use.
__global__ void rope_and_kv_store_rows(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_cache_layer,
    __half* __restrict__ v_cache_layer,
    const float* __restrict__ inv_freq,
    int32_t pos0,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t q_dim,
    int32_t kv_dim
) {
    int row = (int)blockIdx.y;
    int half_dim = head_dim >> 1;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total_q_pairs = n_heads * half_dim;
    int total_kv_pairs = n_kv_heads * half_dim;
    if (idx >= total_q_pairs) {
        return;
    }
    int h = idx / half_dim;
    int i = idx - h * half_dim;
    float freq = inv_freq[i];
    float angle = (float)(pos0 + row) * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim;
    float* __restrict__ qb = q + (size_t)row * (size_t)q_dim;
    const float* __restrict__ kb = k + (size_t)row * (size_t)kv_dim;
    const float* __restrict__ vb = v + (size_t)row * (size_t)kv_dim;
    float x0 = qb[base + i];
    float x1 = qb[base + i + half_dim];
    qb[base + i] = x0 * c - x1 * s;
    qb[base + i + half_dim] = x0 * s + x1 * c;

    if (idx < total_kv_pairs) {
        float k0 = kb[base + i];
        float k1 = kb[base + i + half_dim];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;

        size_t kv_token_stride = (size_t)n_kv_heads * (size_t)head_dim;
        size_t dst = (size_t)(pos0 + row) * kv_token_stride + (size_t)base;
        k_cache_layer[dst + i] = __float2half(rk0);
        k_cache_layer[dst + i + half_dim] = __float2half(rk1);
        v_cache_layer[dst + i] = __float2half(vb[base + i]);
        v_cache_layer[dst + i + half_dim] = __float2half(vb[base + i + half_dim]);
    }
}

// Causal GQA attention for the M query rows of one chunk. Block (qh, row)
// runs the decode kernel's online-softmax loop over t = 0..pos0+row, so the
// result for a row is bit-identical to a decode step at that position.
__global__ void attn_prefill_chunk_quant(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache_layer,
    const __half* __restrict__ v_cache_layer,
    float* __restrict__ out_fallback,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t pos0,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t fuse_quant,
    int32_t q_dim,
    int32_t max_ng
) {
    int qh = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    if (qh >= n_heads) {
        return;
    }
    int d = (int)threadIdx.x;
    int lane = d & 31;
    int wid = d >> 5;
    int num_warps = (int)blockDim.x >> 5;

    __shared__ float warp_sums[8];
    __shared__ float s_score;
    __shared__ int8_t s_q[8][32];

    int32_t seq_len = pos0 + row + 1;
    int gqa_ratio = n_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;
    const float* __restrict__ qb = q + (size_t)row * (size_t)q_dim;
    float q_val = qb[qh * head_dim + d];
    float inv_sqrt_hd = rsqrtf((float)head_dim);

    size_t kv_token_stride = (size_t)n_kv_heads * (size_t)head_dim;
    size_t kv_head_off = (size_t)kvh * (size_t)head_dim + (size_t)d;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t off = (size_t)t * kv_token_stride + kv_head_off;
        float prod = q_val * __half2float(k_cache_layer[off]);

        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            prod += __shfl_down_sync(0xffffffffu, prod, o);
        }
        if (lane == 0) {
            warp_sums[wid] = prod;
        }
        __syncthreads();

        if (wid == 0) {
            float v = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, o);
            }
            if (lane == 0) {
                s_score = v * inv_sqrt_hd;
            }
        }
        __syncthreads();

        float score = s_score;
        float new_m = fmaxf(m, score);
        float exp_old = expf(m - new_m);
        float exp_cur = expf(score - new_m);
        l = l * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * __half2float(v_cache_layer[off]);
        m = new_m;
    }

    float out_val = acc / l;
    if (fuse_quant != 0) {
        int g = ((qh * head_dim) >> 5) + wid;
        warp_quantize_group32(
            out_val, lane, g, s_q[wid],
            qxe + (size_t)row * (size_t)max_ng * 4,
            qxo + (size_t)row * (size_t)max_ng * 4,
            sx + (size_t)row * (size_t)max_ng,
            sumq + (size_t)row * (size_t)max_ng
        );
    } else {
        out_fallback[(size_t)row * (size_t)q_dim + (size_t)qh * (size_t)head_dim + (size_t)d] = out_val;
    }
}

// SwiGLU + warp-parallel quant for the M rows of one chunk (gate/up come from
// two GEMM passes into row-major [M][I] buffers).
__global__ void swiglu_quant_f32_rows(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int32_t* __restrict__ qxe,
    int32_t* __restrict__ qxo,
    float* __restrict__ sx,
    int32_t* __restrict__ sumq,
    int32_t num_groups,
    int32_t max_ng,
    int32_t inter_size
) {
    __shared__ int8_t s_q[8][32];
    int row = (int)blockIdx.y;
    int g = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
    if (g >= num_groups) {
        return;
    }
    int lane = (int)(threadIdx.x & 31);
    int wid = (int)(threadIdx.x >> 5);
    const float* __restrict__ gate_r = gate + (size_t)row * (size_t)inter_size;
    const float* __restrict__ up_r = up + (size_t)row * (size_t)inter_size;
    int i = g * 32 + lane;
    float gv = gate_r[i];
    float uv = up_r[i];
    float val = (gv / (1.0f + expf(-gv))) * uv;
    warp_quantize_group32(
        val, lane, g, s_q[wid],
        qxe + (size_t)row * (size_t)max_ng * 4,
        qxo + (size_t)row * (size_t)max_ng * 4,
        sx + (size_t)row * (size_t)max_ng,
        sumq + (size_t)row * (size_t)max_ng
    );
}

// One 16x16 output tile per block: R=8 rows/warp, MT=4 columns/warp, 2x4 warps.
static inline void launch_gemm_rows(
    const void* pw,
    const void* sc,
    const float* bias,
    float* y,
    const int32_t* qxe,
    const int32_t* qxo,
    const float* sx,
    const int32_t* sumq,
    int32_t m_rows,
    int32_t num_groups,
    int32_t max_ng,
    int32_t n_cols,
    int32_t add_to_y,
    int32_t scales_f16,
    cudaStream_t stream
) {
    dim3 grid((unsigned)((m_rows + 15) / 16), (unsigned)((n_cols + 15) / 16));
    if (scales_f16) {
        dp4a_gemm_rows<8, 4, 2, true><<<grid, 256, 0, stream>>>(
            (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y,
            m_rows, num_groups, max_ng, n_cols, add_to_y
        );
    } else {
        dp4a_gemm_rows<8, 4, 2, false><<<grid, 256, 0, stream>>>(
            (const uint4*)pw, sc, qxe, qxo, sx, sumq, bias, y,
            m_rows, num_groups, max_ng, n_cols, add_to_y
        );
    }
}

struct LevPrefillCtx {
    LevModelDesc desc;
    LevLayerWeights* layers_copy;

    cudaStream_t stream;
    int32_t max_m;
    int32_t max_ng;
    int32_t D;
    int32_t I;
    int32_t q_dim;
    int32_t kv_dim;

    // Row-major activation rows: [max_m][D] / [max_m][q_dim] / [max_m][I].
    float* x;
    float* q;
    float* k;
    float* v;
    float* gate;
    float* up;

    // Activation quant buffers, row stride max_ng groups (buffer A and B).
    int32_t* qxe;
    int32_t* qxo;
    float* sx;
    int32_t* sumq;
    int32_t* qxe2;
    int32_t* qxo2;
    float* sx2;
    int32_t* sumq2;

    // Single-row buffers for the final norm + LM head.
    int32_t* qxe1;
    int32_t* qxo1;
    float* sx1;
    int32_t* sumq1;

    float* logits;
    int32_t* next_tok;
    int32_t* d_prompt;     // device [max_seq]: the whole prompt, staged once
    int32_t* h_prompt;     // pinned host [max_seq] staging buffer
    float* d_inv_freq;
    float* d_argmax_vals;
    int32_t* d_argmax_idxs;
    int32_t lm_blocks;
};

// Enqueue one chunk of n rows starting at absolute position pos0.
static void lev_prefill_launch_chunk(
    LevPrefillCtx* p, int32_t n, int32_t pos0, int32_t compute_logits
) {
    const LevModelDesc* m = &p->desc;
    cudaStream_t stream = p->stream;
    const int32_t D = p->D;
    const int32_t I = p->I;
    const int32_t q_dim = p->q_dim;
    const int32_t kv_dim = p->kv_dim;
    const int32_t ng_d = D / LEV_Q4_GROUP_SIZE;
    const int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
    const int32_t f16 = m->scales_f16;
    const int32_t max_ng = p->max_ng;
    const size_t kv_layer_elems = (size_t)m->max_seq * (size_t)kv_dim;

    // 1. Token embedding -> x[n][D]
    {
        int32_t pairs = D >> 1;
        int32_t blocks = (pairs + 255) / 256;
        dim3 grid((unsigned)blocks, (unsigned)n);
        if (f16) {
            embed_q4_0_rows<true><<<grid, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, p->x,
                p->d_prompt + pos0, D
            );
        } else {
            embed_q4_0_rows<false><<<grid, 256, 0, stream>>>(
                (const uint8_t*)m->tok_emb_pw, m->tok_emb_sc, p->x,
                p->d_prompt + pos0, D
            );
        }
    }

    // 2. Transformer layers
    for (int32_t l = 0; l < m->n_layers; ++l) {
        const LevLayerWeights& lw = m->layers[l];
        __half* kc = (__half*)m->k_cache + (size_t)l * kv_layer_elems;
        __half* vc = (__half*)m->v_cache + (size_t)l * kv_layer_elems;

        // 2a. Pre-attention RMSNorm + quant -> buffer A
        rmsnorm_quant_f32_batch<<<n, 256, 0, stream>>>(
            p->x, lw.attn_norm, p->qxe, p->qxo, p->sx, p->sumq,
            D, m->rms_eps, max_ng
        );

        // 2b. Q / K / V projections (three GEMM passes over the same buffer A)
        launch_gemm_rows(
            lw.wq_pw, lw.wq_sc, lw.bq, p->q, p->qxe, p->qxo, p->sx, p->sumq,
            q_dim, ng_d, max_ng, n, 0, f16, stream
        );
        launch_gemm_rows(
            lw.wk_pw, lw.wk_sc, lw.bk, p->k, p->qxe, p->qxo, p->sx, p->sumq,
            kv_dim, ng_d, max_ng, n, 0, f16, stream
        );
        launch_gemm_rows(
            lw.wv_pw, lw.wv_sc, lw.bv, p->v, p->qxe, p->qxo, p->sx, p->sumq,
            kv_dim, ng_d, max_ng, n, 0, f16, stream
        );

        // 2c. RoPE + FP16 KV-cache append for rows pos0..pos0+n-1
        {
            int32_t total_q_pairs = m->n_heads * (m->head_dim >> 1);
            int32_t blocks = (total_q_pairs + 255) / 256;
            dim3 grid((unsigned)blocks, (unsigned)n);
            rope_and_kv_store_rows<<<grid, 256, 0, stream>>>(
                p->q, p->k, p->v, kc, vc, p->d_inv_freq, pos0,
                m->n_heads, m->n_kv_heads, m->head_dim, q_dim, kv_dim
            );
        }

        // 2d. Causal attention + quant -> buffer A (fused quant is required:
        // the row-strided buffers have no single-row fallback layout).
        {
            dim3 grid((unsigned)m->n_heads, (unsigned)n);
            attn_prefill_chunk_quant<<<grid, m->head_dim, 0, stream>>>(
                p->q, kc, vc, nullptr, p->qxe, p->qxo, p->sx, p->sumq, pos0,
                m->n_heads, m->n_kv_heads, m->head_dim, 1, q_dim, max_ng
            );
        }

        // 2e. Attention output projection + residual add into x
        launch_gemm_rows(
            lw.wo_pw, lw.wo_sc, nullptr, p->x, p->qxe, p->qxo, p->sx, p->sumq,
            D, ng_d, max_ng, n, 1, f16, stream
        );

        // 2f. Pre-MLP RMSNorm + quant -> buffer A
        rmsnorm_quant_f32_batch<<<n, 256, 0, stream>>>(
            p->x, lw.ffn_norm, p->qxe, p->qxo, p->sx, p->sumq,
            D, m->rms_eps, max_ng
        );

        // 2g. Gate and up projections, then SwiGLU + quant -> buffer B
        launch_gemm_rows(
            lw.wgate_pw, lw.wgate_sc, nullptr, p->gate,
            p->qxe, p->qxo, p->sx, p->sumq, I, ng_d, max_ng, n, 0, f16, stream
        );
        launch_gemm_rows(
            lw.wup_pw, lw.wup_sc, nullptr, p->up,
            p->qxe, p->qxo, p->sx, p->sumq, I, ng_d, max_ng, n, 0, f16, stream
        );
        {
            int32_t blocks = (ng_i + 7) / 8;
            dim3 grid((unsigned)blocks, (unsigned)n);
            swiglu_quant_f32_rows<<<grid, 256, 0, stream>>>(
                p->gate, p->up, p->qxe2, p->qxo2, p->sx2, p->sumq2,
                ng_i, max_ng, I
            );
        }

        // 2h. Down projection (buffer B) + residual add into x
        launch_gemm_rows(
            lw.wdown_pw, lw.wdown_sc, nullptr, p->x,
            p->qxe2, p->qxo2, p->sx2, p->sumq2, D, ng_i, max_ng, n, 1, f16, stream
        );
    }

    // 3. Final norm + LM head + argmax on the LAST row only.
    if (compute_logits != 0) {
        rmsnorm_quant_f32<<<1, 256, 0, stream>>>(
            p->x + (size_t)(n - 1) * (size_t)D, m->out_norm,
            p->qxe1, p->qxo1, p->sx1, p->sumq1, D, m->rms_eps
        );
        launch_lm_head_argmax(
            m->lm_head_pw, m->lm_head_sc, p->qxe1, p->qxo1, p->sx1, p->sumq1,
            p->logits, p->d_argmax_vals, p->d_argmax_idxs, p->next_tok,
            m->vocab_size, D, f16, stream
        );
    }
}

extern "C" int lev_prefill_destroy(void* ctx_ptr);

extern "C" {

int lev_prefill_create(
    const LevModelDesc* m,
    int32_t max_m,
    void** out_ctx
) {
    if (m == nullptr || out_ctx == nullptr || m->layers == nullptr || m->n_layers <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    // Cycle 6: the chunked-prefill GEMM path is Q4_0-only. A Q4_K_M model
    // must prefill token-by-token through the decode session; fail loudly
    // instead of silently running Q4_K weights through the Q4_0 GEMM.
    if (m->q4k_mode != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (max_m < 1 || max_m > LEV_MAX_CHUNK) {
        return (int)cudaErrorInvalidValue;
    }
    if ((m->hidden_size & 31) != 0 || (m->intermediate_size & 31) != 0 ||
        (m->head_dim & 31) != 0) {
        // The GEMM tile and the 32-element quant groups must align.
        return (int)cudaErrorInvalidValue;
    }
    *out_ctx = nullptr;

    LevPrefillCtx* p = (LevPrefillCtx*)calloc(1, sizeof(LevPrefillCtx));
    if (p == nullptr) {
        return (int)cudaErrorMemoryAllocation;
    }
    p->desc = *m;
    p->max_m = max_m;
    p->D = m->hidden_size;
    p->I = m->intermediate_size;
    p->q_dim = m->n_heads * m->head_dim;
    p->kv_dim = m->n_kv_heads * m->head_dim;
    p->max_ng = (p->D > p->I ? p->D : p->I) / LEV_Q4_GROUP_SIZE;

    size_t layers_bytes = (size_t)m->n_layers * sizeof(LevLayerWeights);
    p->layers_copy = (LevLayerWeights*)malloc(layers_bytes);
    if (p->layers_copy == nullptr) {
        free(p);
        return (int)cudaErrorMemoryAllocation;
    }
    memcpy(p->layers_copy, m->layers, layers_bytes);
    p->desc.layers = p->layers_copy;

    cudaError_t err = cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        lev_prefill_destroy(p);
        return (int)err;
    }

    const int32_t max_ng = p->max_ng;
    const int32_t D = p->D;
    const int32_t I = p->I;
    const int32_t q_dim = p->q_dim;
    const int32_t kv_dim = p->kv_dim;
    const size_t rows = (size_t)max_m;
    const int32_t half_dim = m->head_dim >> 1;
    const int32_t ng_d = D / LEV_Q4_GROUP_SIZE;
    const int32_t ng_i = I / LEV_Q4_GROUP_SIZE;
    p->lm_blocks = (m->vocab_size + 8 * LEV_DP4A_R - 1) / (8 * LEV_DP4A_R);

    if ((err = cudaMalloc((void**)&p->x, rows * (size_t)D * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->q, rows * (size_t)q_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->k, rows * (size_t)kv_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->v, rows * (size_t)kv_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->gate, rows * (size_t)I * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->up, rows * (size_t)I * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxe, rows * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxo, rows * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sx, rows * (size_t)max_ng * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sumq, rows * (size_t)max_ng * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxe2, rows * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxo2, rows * (size_t)max_ng * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sx2, rows * (size_t)max_ng * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sumq2, rows * (size_t)max_ng * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxe1, (size_t)ng_d * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->qxo1, (size_t)ng_d * 4 * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sx1, (size_t)ng_d * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->sumq1, (size_t)ng_d * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->logits, (size_t)m->vocab_size * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->next_tok, sizeof(int32_t))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->d_prompt, (size_t)m->max_seq * sizeof(int32_t))) != cudaSuccess ||
        (err = cudaHostAlloc((void**)&p->h_prompt, (size_t)m->max_seq * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->d_inv_freq, (size_t)half_dim * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->d_argmax_vals, (size_t)p->lm_blocks * sizeof(float))) != cudaSuccess ||
        (err = cudaMalloc((void**)&p->d_argmax_idxs, (size_t)p->lm_blocks * sizeof(int32_t))) != cudaSuccess) {
        lev_prefill_destroy(p);
        return (int)err;
    }
    int32_t freq_blocks = (half_dim + 127) / 128;
    init_rope_inv_freq<<<freq_blocks, 128, 0, p->stream>>>(
        p->d_inv_freq, half_dim, m->head_dim, m->rope_theta
    );
    err = cudaStreamSynchronize(p->stream);
    if (err != cudaSuccess) {
        lev_prefill_destroy(p);
        return (int)err;
    }

    *out_ctx = (void*)p;
    return 0;
}

int lev_prefill_destroy(void* ctx_ptr) {
    if (ctx_ptr == nullptr) {
        return 0;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    if (p->stream != nullptr) {
        cudaStreamSynchronize(p->stream);
        cudaStreamDestroy(p->stream);
    }
    if (p->x != nullptr) cudaFree(p->x);
    if (p->q != nullptr) cudaFree(p->q);
    if (p->k != nullptr) cudaFree(p->k);
    if (p->v != nullptr) cudaFree(p->v);
    if (p->gate != nullptr) cudaFree(p->gate);
    if (p->up != nullptr) cudaFree(p->up);
    if (p->qxe != nullptr) cudaFree(p->qxe);
    if (p->qxo != nullptr) cudaFree(p->qxo);
    if (p->sx != nullptr) cudaFree(p->sx);
    if (p->sumq != nullptr) cudaFree(p->sumq);
    if (p->qxe2 != nullptr) cudaFree(p->qxe2);
    if (p->qxo2 != nullptr) cudaFree(p->qxo2);
    if (p->sx2 != nullptr) cudaFree(p->sx2);
    if (p->sumq2 != nullptr) cudaFree(p->sumq2);
    if (p->qxe1 != nullptr) cudaFree(p->qxe1);
    if (p->qxo1 != nullptr) cudaFree(p->qxo1);
    if (p->sx1 != nullptr) cudaFree(p->sx1);
    if (p->sumq1 != nullptr) cudaFree(p->sumq1);
    if (p->logits != nullptr) cudaFree(p->logits);
    if (p->next_tok != nullptr) cudaFree(p->next_tok);
    if (p->d_prompt != nullptr) cudaFree(p->d_prompt);
    if (p->h_prompt != nullptr) cudaFreeHost(p->h_prompt);
    if (p->d_inv_freq != nullptr) cudaFree(p->d_inv_freq);
    if (p->d_argmax_vals != nullptr) cudaFree(p->d_argmax_vals);
    if (p->d_argmax_idxs != nullptr) cudaFree(p->d_argmax_idxs);
    if (p->layers_copy != nullptr) free(p->layers_copy);
    free(p);
    return 0;
}

// One chunk of n rows at absolute position pos0. tokens are the n token ids.
// compute_logits != 0 runs the final norm + LM head + argmax on the last row
// and copies next_tok back to the host (blocking), like lev_session_step.
int lev_prefill_run_chunk(
    void* ctx_ptr,
    const int32_t* tokens,
    int32_t n,
    int32_t pos0,
    int32_t compute_logits,
    int32_t* next_tok_out
) {
    if (ctx_ptr == nullptr || tokens == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    if (n < 1 || n > p->max_m || pos0 < 0 || pos0 + n > p->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }
    cudaError_t err = cudaStreamSynchronize(p->stream);
    if (err != cudaSuccess) {
        return (int)err;
    }
    memcpy(p->h_prompt + pos0, tokens, (size_t)n * sizeof(int32_t));
    err = cudaMemcpyAsync(
        p->d_prompt + pos0, p->h_prompt + pos0, (size_t)n * sizeof(int32_t),
        cudaMemcpyHostToDevice, p->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    lev_prefill_launch_chunk(p, n, pos0, compute_logits);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (compute_logits != 0 && next_tok_out != nullptr) {
        err = cudaMemcpyAsync(
            next_tok_out, p->next_tok, sizeof(int32_t),
            cudaMemcpyDeviceToHost, p->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(p->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
    }
    return 0;
}

// Full prompt in chunks of chunk_m rows. The last chunk computes the logits.
int lev_prefill_run(
    void* ctx_ptr,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t chunk_m,
    int32_t compute_logits,
    int32_t* next_tok_out
) {
    if (ctx_ptr == nullptr || tokens == nullptr || n_tokens < 1) {
        return (int)cudaErrorInvalidValue;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    if (chunk_m < 1 || chunk_m > p->max_m) {
        return (int)cudaErrorInvalidValue;
    }
    if (n_tokens > p->desc.max_seq) {
        return (int)cudaErrorInvalidValue;
    }
    // Stage the whole prompt once: the per-chunk launches then only read the
    // device array, so no H2D copy can race with a chunk that is still running.
    cudaError_t err = cudaStreamSynchronize(p->stream);
    if (err != cudaSuccess) {
        return (int)err;
    }
    memcpy(p->h_prompt, tokens, (size_t)n_tokens * sizeof(int32_t));
    err = cudaMemcpyAsync(
        p->d_prompt, p->h_prompt, (size_t)n_tokens * sizeof(int32_t),
        cudaMemcpyHostToDevice, p->stream
    );
    if (err != cudaSuccess) {
        return (int)err;
    }
    for (int32_t start = 0; start < n_tokens; start += chunk_m) {
        int32_t n = n_tokens - start;
        if (n > chunk_m) {
            n = chunk_m;
        }
        int32_t last = (start + n >= n_tokens) ? compute_logits : 0;
        lev_prefill_launch_chunk(p, n, start, last);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return (int)err;
    }
    if (compute_logits != 0 && next_tok_out != nullptr) {
        err = cudaMemcpyAsync(
            next_tok_out, p->next_tok, sizeof(int32_t),
            cudaMemcpyDeviceToHost, p->stream
        );
        if (err != cudaSuccess) {
            return (int)err;
        }
        err = cudaStreamSynchronize(p->stream);
        if (err != cudaSuccess) {
            return (int)err;
        }
    }
    return 0;
}

int lev_prefill_read_logits(void* ctx_ptr, float* host_dst) {
    if (ctx_ptr == nullptr || host_dst == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    cudaError_t err = cudaMemcpy(
        host_dst, p->logits, (size_t)p->desc.vocab_size * sizeof(float),
        cudaMemcpyDeviceToHost
    );
    return (int)err;
}

int lev_prefill_sync(void* ctx_ptr) {
    if (ctx_ptr == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    return (int)cudaStreamSynchronize(p->stream);
}

// CUDA-event timing of the full prompt (all chunks, no logits D2H).
// out_ms[0..nr-1] = samples, out_ms[nr] = median, out_ms[nr+1] = sample
// count; nr = min(reps, 15). A warmup run precedes the timed samples.
int lev_prefill_bench_samples(
    void* ctx_ptr,
    const int32_t* tokens,
    int32_t n_tokens,
    int32_t chunk_m,
    int32_t reps,
    float* out_ms
) {
    if (ctx_ptr == nullptr || tokens == nullptr || out_ms == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    LevPrefillCtx* p = (LevPrefillCtx*)ctx_ptr;
    int32_t nr = reps < 1 ? 1 : (reps > 15 ? 15 : reps);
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
    // Warmup: the same work as the token-by-token baseline (all chunks plus
    // the final norm + LM head + argmax + D2H).
    int32_t warm_tok = 0;
    int rc = lev_prefill_run(p, tokens, n_tokens, chunk_m, 1, &warm_tok);
    if (rc != 0) {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return rc;
    }
    float samples[15];
    for (int32_t r = 0; r < nr; ++r) {
        err = cudaStreamSynchronize(p->stream);
        if (err != cudaSuccess) {
            break;
        }
        err = cudaEventRecord(start, p->stream);
        if (err != cudaSuccess) {
            break;
        }
        int32_t rep_tok = 0;
        rc = lev_prefill_run(p, tokens, n_tokens, chunk_m, 1, &rep_tok);
        if (rc != 0) {
            err = (cudaError_t)rc;
            break;
        }
        err = cudaEventRecord(stop, p->stream);
        if (err != cudaSuccess) {
            break;
        }
        err = cudaEventSynchronize(stop);
        if (err != cudaSuccess) {
            break;
        }
        err = cudaEventElapsedTime(&samples[r], start, stop);
        if (err != cudaSuccess) {
            break;
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (err != cudaSuccess) {
        return (int)err;
    }
    for (int32_t i = 0; i < nr; ++i) {
        out_ms[i] = samples[i];
    }
    // Median by insertion sort of the sample block.
    for (int32_t i = 1; i < nr; ++i) {
        float key = samples[i];
        int32_t j = i - 1;
        while (j >= 0 && samples[j] > key) {
            samples[j + 1] = samples[j];
            --j;
        }
        samples[j + 1] = key;
    }
    out_ms[nr] = (nr & 1) ? samples[nr / 2]
                          : 0.5f * (samples[nr / 2 - 1] + samples[nr / 2]);
    out_ms[nr + 1] = (float)nr;
    return 0;
}

}  // extern "C"
"""
