// test_ngram_embedding.cpp — layers/ngram_embedding against a scalar
// reference of the formula in ngram_embedding.h, on the CPU backend.
// Tiny shapes: n_embd 4, hc 2, two 2-wide hash heads, conv kernel 2 with
// dilation 2 (history 2), 3 tokens. No model file.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "../../src/layers/ngram_embedding.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

namespace {

constexpr int kE = 4, kHc = 2, kDim = kE * kHc, kHeads = 2, kHd = 2, kRows = 10;
constexpr int kK = 2, kDil = 2, kHist = (kK - 1) * kDil, kT = 3;
constexpr float kEps = 1e-6f;

std::vector<float> fill(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + 0.71f * (float)i);
    return v;
}
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct W {
    std::vector<float>   table  = fill((size_t)kHd * kRows, 0.4f);   // [hd, rows]
    std::vector<int32_t> rows   = {3, 7, 0, 9, 5, 5};                // [heads·T]
    std::vector<float>   hidden = fill((size_t)kDim * kT, 1.3f);     // [E, hc, T]
    std::vector<float>   key    = fill((size_t)kE * kDim, 2.2f);     // [E(in), dim]
    std::vector<float>   value  = fill((size_t)kE * kE, 3.1f);       // [E, E]
    std::vector<float>   nk     = fill(kDim, 4.4f);
    std::vector<float>   nq     = fill(kDim, 5.6f);
    std::vector<float>   nc     = fill(kDim, 6.2f);
    std::vector<float>   conv   = fill((size_t)kK * kDim, 7.3f);     // [K, dim]
    std::vector<float>   state  = fill((size_t)kDim * kHist, 8.8f);  // [dim, hist]
};

std::vector<double> matvec(const std::vector<float>& w, int in, int out, const std::vector<double>& x) {
    std::vector<double> y(out, 0.0);
    for (int o = 0; o < out; ++o) for (int i = 0; i < in; ++i) y[o] += (double)w[(size_t)o * in + i] * x[i];
    return y;
}
// RMSNorm per stream with a [E, hc] gamma.
void norm_stream(std::vector<double>& v, const std::vector<float>& g) {
    for (int s = 0; s < kHc; ++s) {
        double ss = 0;
        for (int e = 0; e < kE; ++e) ss += v[s * kE + e] * v[s * kE + e];
        const double inv = 1.0 / std::sqrt(ss / kE + kEps);
        for (int e = 0; e < kE; ++e) v[s * kE + e] *= inv * g[s * kE + e];
    }
}

// out [dim, T] and the new history [dim, hist].
void reference(const W& w, std::vector<double>& out, std::vector<double>& new_state) {
    std::vector<std::vector<double>> gated(kT), normed(kT);
    out.assign((size_t)kDim * kT, 0.0);
    for (int t = 0; t < kT; ++t) {
        std::vector<double> emb(kE);
        for (int h = 0; h < kHeads; ++h)
            for (int d = 0; d < kHd; ++d) emb[h * kHd + d] = w.table[(size_t)w.rows[t * kHeads + h] * kHd + d];
        std::vector<double> key = matvec(w.key, kE, kDim, emb);
        norm_stream(key, w.nk);
        std::vector<double> q(w.hidden.begin() + (size_t)t * kDim, w.hidden.begin() + (size_t)(t + 1) * kDim);
        norm_stream(q, w.nq);
        std::vector<double> val = matvec(w.value, kE, kE, emb);
        gated[t].assign(kDim, 0.0);
        for (int s = 0; s < kHc; ++s) {
            double dot = 0;
            for (int e = 0; e < kE; ++e) dot += key[s * kE + e] * q[s * kE + e];
            dot /= std::sqrt((double)kE);
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            const double g = sigm((dot > 0 ? 1 : dot < 0 ? -1 : 0) * mag);
            for (int e = 0; e < kE; ++e) gated[t][s * kE + e] = val[e] * g;
        }
        normed[t] = gated[t];
        norm_stream(normed[t], w.nc);
    }
    // P column j: history j for j < hist, else normed[j − hist].
    auto P = [&](int c, int j) -> double {
        return j < kHist ? (double)w.state[(size_t)j * kDim + c] : normed[j - kHist][c];
    };
    for (int t = 0; t < kT; ++t)
        for (int c = 0; c < kDim; ++c) {
            double y = 0;
            for (int k = 0; k < kK; ++k) y += (double)w.conv[(size_t)c * kK + k] * P(c, t + k * kDil);
            const double conv = y * sigm(y);
            out[(size_t)t * kDim + c] = w.hidden[(size_t)t * kDim + c] + gated[t][c] + conv;
        }
    new_state.assign((size_t)kDim * kHist, 0.0);
    for (int j = 0; j < kHist; ++j)
        for (int c = 0; c < kDim; ++c) new_state[(size_t)j * kDim + c] = P(c, kT + j);
}

}  // namespace

TEST(NgramEmbedding, InjectMatchesTheFormula) {
    const W w;
    ggml_init_params p{ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    ggml_tensor* table = t2(kHd, kRows);
    ggml_tensor* rows  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kHeads * kT);
    ggml_tensor* hid   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kE, kHc, kT);
    ggml_tensor* key = t2(kE, kDim), *val = t2(kE, kE);
    ggml_tensor* nk = t2(kE, kHc), *nq = t2(kE, kHc), *nc = t2(kE, kHc);
    ggml_tensor* conv = t2(kK, kDim);
    ggml_tensor* state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDim, kHist, 1);

    NgramWeights nw{table, 0.0f, key, val, nk, nq, nc, conv};
    const NgramShape sh{kHeads, kDil, kK};
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_tensor* emb = build_ngram_gather(ctx, nw, rows, sh, kT);
    ggml_tensor* new_state = nullptr;
    ggml_tensor* out = build_ngram_inject(ctx, nw, emb, hid, state, sh, kT, 1, kEps, 1, &new_state);
    ggml_tensor* ns = ggml_cont(ctx, new_state);
    for (ggml_tensor* o : {out, ns}) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float)); };
    set(table, w.table); set(hid, w.hidden); set(key, w.key); set(val, w.value);
    set(nk, w.nk); set(nq, w.nq); set(nc, w.nc); set(conv, w.conv); set(state, w.state);
    ggml_backend_tensor_set(rows, w.rows.data(), 0, w.rows.size() * sizeof(int32_t));
    ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

    std::vector<float> got((size_t)kDim * kT), got_state((size_t)kDim * kHist);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_tensor_get(ns, got_state.data(), 0, got_state.size() * sizeof(float));
    std::vector<double> want, want_state;
    reference(w, want, want_state);
    for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], want[i], 1e-4) << "out i=" << i;
    for (size_t i = 0; i < got_state.size(); ++i) EXPECT_NEAR(got_state[i], want_state[i], 1e-5) << "state i=" << i;

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
}

TEST(NgramEmbedding, WrongStateShapeFailsLoud) {
    ggml_init_params p{ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    NgramWeights nw{t2(kHd, kRows), 0.0f, t2(kE, kDim), t2(kE, kE), t2(kE, kHc), t2(kE, kHc), t2(kE, kHc), t2(kK, kDim)};
    ggml_tensor* emb = t2(kE, kT);
    ggml_tensor* hid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kE, kHc, kT);
    ggml_tensor* bad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDim, kHist + 1, 1);
    ggml_tensor* ns = nullptr;
    EXPECT_THROW(build_ngram_inject(ctx, nw, emb, hid, bad, NgramShape{kHeads, kDil, kK}, kT, 1, kEps, 1, &ns),
                 std::runtime_error);
    ggml_free(ctx);
}
