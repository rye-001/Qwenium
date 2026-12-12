#include "ngram_embedding.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

void name_ng(ggml_tensor* t, const char* base, int il) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s.%d", base, il);
    ggml_set_name(t, buf);
}

// RMSNorm over each stream with a [n_embd, hc] gamma.
ggml_tensor* norm_stream(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w,
                         int64_t n_embd, int64_t hc, int64_t nt, float eps) {
    ggml_tensor* t = ggml_reshape_3d(ctx, x, n_embd, hc, nt);
    return ggml_mul(ctx, ggml_rms_norm(ctx, t, eps), w);
}

void require(const char* slot, const ggml_tensor* t, int il) {
    if (!t)
        throw std::runtime_error(std::string("build_ngram_inject: slot \"") + slot +
                                 "\" expected a tensor, actual null (layer " + std::to_string(il) + ")");
}

}  // namespace

ggml_tensor* build_ngram_gather(ggml_context* ctx, const NgramWeights& w,
                                ggml_tensor* rows, const NgramShape& sh, int64_t n_tokens)
{
    if (!w.table)
        throw std::runtime_error("build_ngram_gather: slot \"table\" expected a tensor, actual null");
    if (rows->ne[0] != sh.n_heads * n_tokens)
        throw std::runtime_error("build_ngram_gather: slot \"rows\" expected " +
                                 std::to_string(sh.n_heads * n_tokens) + " entries (n_heads × T), actual " +
                                 std::to_string(rows->ne[0]));
    // get_rows lays the heads out slowest within a token, as the reference does.
    ggml_tensor* emb = ggml_get_rows(ctx, w.table, rows);          // [head_dim, n_heads·T]
    if (w.table_scale != 0.0f) emb = ggml_scale(ctx, emb, w.table_scale);
    emb = ggml_reshape_2d(ctx, emb, w.table->ne[0] * sh.n_heads, n_tokens);
    ggml_set_name(emb, "ngram_embd");
    return emb;
}

ggml_tensor* build_ngram_inject(ggml_context* ctx, const NgramWeights& w,
                                ggml_tensor* emb, ggml_tensor* hidden,
                                ggml_tensor* conv_state, const NgramShape& sh,
                                int64_t n_seq_tokens, int64_t n_seqs,
                                float rms_eps, int il, ggml_tensor** new_state,
                                ggml_tensor** history_and_new)
{
    require("key", w.key, il);   require("value", w.value, il);
    require("norm_key", w.norm_key, il); require("norm_query", w.norm_query, il);
    require("norm_conv", w.norm_conv, il); require("conv", w.conv, il);

    const int64_t n_embd = hidden->ne[0];
    const int64_t hc     = hidden->ne[1];
    const int64_t nt     = hidden->ne[2];
    const int64_t hc_dim = n_embd * hc;
    const int64_t hist   = sh.history();

    if (nt != n_seq_tokens * n_seqs)
        throw std::runtime_error("build_ngram_inject: hidden T expected n_seq_tokens·n_seqs = " +
                                 std::to_string(n_seq_tokens * n_seqs) + ", actual " + std::to_string(nt));
    if (conv_state->ne[0] != hc_dim || conv_state->ne[1] != hist || conv_state->ne[2] != n_seqs)
        throw std::runtime_error("build_ngram_inject: slot \"conv_state\" expected [" + std::to_string(hc_dim) +
                                 ", " + std::to_string(hist) + ", " + std::to_string(n_seqs) + "], actual [" +
                                 std::to_string(conv_state->ne[0]) + ", " + std::to_string(conv_state->ne[1]) +
                                 ", " + std::to_string(conv_state->ne[2]) + "]");
    if (w.conv->ne[0] != sh.kernel || ggml_nelements(w.conv) != sh.kernel * hc_dim)
        throw std::runtime_error("build_ngram_inject: slot \"conv\" expected [" + std::to_string(sh.kernel) +
                                 ", 1, " + std::to_string(hc_dim) + "], actual ne0 " + std::to_string(w.conv->ne[0]));

    // ── Gate: per-stream key·query, signed square root, sigmoid ─────────────
    ggml_tensor* key   = norm_stream(ctx, ggml_mul_mat(ctx, w.key, emb), w.norm_key, n_embd, hc, nt, rms_eps);
    ggml_tensor* query = norm_stream(ctx, hidden, w.norm_query, n_embd, hc, nt, rms_eps);
    ggml_tensor* s = ggml_sum_rows(ctx, ggml_mul(ctx, key, query));                  // [1, hc, T]
    s = ggml_scale(ctx, s, 1.0f / std::sqrt(static_cast<float>(n_embd)));
    ggml_tensor* mag  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
    ggml_tensor* gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));
    name_ng(gate, "ngram_gate", il);

    // ── Gated value, the same [n_embd] value broadcast across the streams ───
    ggml_tensor* value = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.value, emb), n_embd, 1, nt);
    value = ggml_repeat_4d(ctx, value, n_embd, hc, nt, 1);
    ggml_tensor* gated = ggml_mul(ctx, value, gate);                                 // [n_embd, hc, T]
    name_ng(gated, "ngram_gated", il);

    // ── Depthwise causal conv, dilation sh.dilation, over the history ───────
    //   out[c, t] = Σ_k w[k, c] · x[c, t − (K−1−k)·dil]
    // With the history prepended, x[t − (K−1−k)·dil] is column t + k·dil of P.
    ggml_tensor* normed = norm_stream(ctx, gated, w.norm_conv, n_embd, hc, nt, rms_eps);
    normed = ggml_reshape_3d(ctx, normed, hc_dim, n_seq_tokens, n_seqs);
    ggml_tensor* P = ggml_concat(ctx, conv_state, normed, 1);                        // [hc_dim, hist+T, n_seqs]
    name_ng(P, "ngram_conv_in", il);
    if (history_and_new) *history_and_new = P;

    // Conv weight as one [hc_dim] F32 column per tap. Files store it F16, and
    // elementwise mul takes no F16 operand on either backend, so cast first
    // (K·hc_dim = 32 K values, once per graph).
    ggml_tensor* w_k = ggml_reshape_2d(ctx, w.conv, sh.kernel, hc_dim);
    if (w_k->type != GGML_TYPE_F32) w_k = ggml_cast(ctx, w_k, GGML_TYPE_F32);
    ggml_tensor* w_cols = ggml_cont(ctx, ggml_transpose(ctx, w_k));                 // [hc_dim, K]
    ggml_tensor* y = nullptr;
    for (int64_t k = 0; k < sh.kernel; ++k) {
        ggml_tensor* tap = ggml_view_3d(ctx, P, hc_dim, n_seq_tokens, n_seqs,
                                        P->nb[1], P->nb[2], static_cast<size_t>(k * sh.dilation) * P->nb[1]);
        ggml_tensor* wk  = ggml_view_1d(ctx, w_cols, hc_dim, static_cast<size_t>(k) * w_cols->nb[1]);
        ggml_tensor* term = ggml_mul(ctx, tap, wk);
        y = y ? ggml_add(ctx, y, term) : term;
    }
    ggml_tensor* conv_out = ggml_reshape_3d(ctx, ggml_silu(ctx, y), n_embd, hc, nt);
    name_ng(conv_out, "ngram_conv_out", il);

    // The last `hist` columns of P are the next step's history.
    *new_state = ggml_view_3d(ctx, P, hc_dim, hist, n_seqs, P->nb[1], P->nb[2],
                              static_cast<size_t>(n_seq_tokens) * P->nb[1]);

    ggml_tensor* out = ggml_add(ctx, hidden, ggml_add(ctx, gated, conv_out));
    name_ng(out, "ngram_out", il);
    return out;
}

void build_ngram_history_commit(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* staged,
                                ggml_tensor* dst, const NgramShape& sh,
                                int64_t n_staged, int64_t keep)
{
    const int64_t hist   = sh.history();
    const int64_t hc_dim = dst->ne[0];
    if (dst->ne[1] != hist)
        throw std::runtime_error("build_ngram_history_commit: slot \"dst\" ne1 expected " +
                                 std::to_string(hist) + ", actual " + std::to_string(dst->ne[1]));
    if (keep < 1 || keep > n_staged || ggml_nelements(staged) < hc_dim * (hist + n_staged))
        throw std::runtime_error("build_ngram_history_commit: slot \"keep\" expected 1.." +
                                 std::to_string(n_staged) + " within a staged buffer of at least " +
                                 std::to_string(hc_dim * (hist + n_staged)) + " floats, actual keep " +
                                 std::to_string(keep) + ", buffer " + std::to_string(ggml_nelements(staged)));
    // Time is dim 1, so the window is contiguous.
    ggml_tensor* window = ggml_view_2d(ctx, staged, hc_dim, hist, hc_dim * ggml_element_size(staged),
                                       static_cast<size_t>(keep * hc_dim) * ggml_element_size(staged));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, window, dst));
}
