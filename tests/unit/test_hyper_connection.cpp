// test_hyper_connection.cpp — layers/hyper_connection against a scalar
// reference of the formula in hyper_connection.h, on the CPU backend.
// Tiny shapes (n_embd 4, hc 3, low rank 2, T 2). No model file.

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "../../src/layers/hyper_connection.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

namespace {

constexpr int kE = 4, kHc = 3, kLr = 2, kT = 2, kDim = kE * kHc;
constexpr float kEps = 1e-6f;

std::vector<float> fill(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + 0.71f * (float)i);
    return v;
}

double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigm(x); }

struct W {
    std::vector<float> x      = fill((size_t)kDim * kT, 0.3f);         // [E, hc, T]
    std::vector<float> norm   = fill((size_t)kE * kHc, 1.7f);          // [E, hc]
    std::vector<float> down   = fill((size_t)kDim * kLr, 2.9f);        // [dim, lr]
    std::vector<float> inject = fill((size_t)kDim * kHc, 3.3f);        // [dim, hc]
    std::vector<float> up     = fill((size_t)kLr * kDim, 4.1f);        // [lr, dim]
    std::vector<float> blk    = fill((size_t)kE * kT, 5.5f);           // [E, T]
    // [dim, lr + hc]: rows 0..lr are `down`, then `inject` — the merged layout.
    std::vector<float> down_inject() const {
        std::vector<float> m(down);
        m.insert(m.end(), inject.begin(), inject.end());
        return m;
    }
};

// mixed [E, T] and inject [hc, T], per the header's formula.
void reference(const W& w, std::vector<double>& mixed, std::vector<double>& inj) {
    mixed.assign((size_t)kE * kT, 0.0);
    inj.assign((size_t)kHc * kT, 0.0);
    for (int t = 0; t < kT; ++t) {
        std::vector<double> xn(kDim);
        for (int s = 0; s < kHc; ++s) {
            double ss = 0;
            for (int e = 0; e < kE; ++e) { double v = w.x[(size_t)t * kDim + s * kE + e]; ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / kE + kEps);
            for (int e = 0; e < kE; ++e)
                xn[s * kE + e] = w.x[(size_t)t * kDim + s * kE + e] * inv * w.norm[s * kE + e];
        }
        std::vector<double> lo(kLr);
        for (int r = 0; r < kLr; ++r) {
            double a = 0;
            for (int i = 0; i < kDim; ++i) a += (double)w.down[(size_t)r * kDim + i] * xn[i];
            lo[r] = silu(a / kHc);
        }
        for (int s = 0; s < kHc; ++s) {
            double a = 0;
            for (int i = 0; i < kDim; ++i) a += (double)w.inject[(size_t)s * kDim + i] * xn[i];
            inj[(size_t)t * kHc + s] = a / kHc;
        }
        for (int e = 0; e < kE; ++e) {
            double m = 0;
            for (int s = 0; s < kHc; ++s) {
                const int j = s * kE + e;
                double g = 0;
                for (int r = 0; r < kLr; ++r) g += (double)w.up[(size_t)j * kLr + r] * lo[r];
                m += xn[j] * sigm(g);
            }
            mixed[(size_t)t * kE + e] = m / kHc;
        }
    }
}

struct HcOut { std::vector<float> mixed, inject, combined; };

HcOut run(const W& w, bool merged) {
    ggml_init_params p{ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t = [&](int a, int b, int c = 1) { return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c); };
    ggml_tensor* x   = t(kE, kHc, kT);
    ggml_tensor* nrm = t(kE, kHc);
    ggml_tensor* up  = t(kLr, kDim);
    ggml_tensor* blk = t(kE, kT);
    HcWeights hw;
    hw.norm = ggml_reshape_2d(ctx, nrm, kE, kHc);
    hw.up   = ggml_reshape_2d(ctx, up, kLr, kDim);
    ggml_tensor *di = nullptr, *dn = nullptr, *ij = nullptr;
    if (merged) { di = t(kDim, kLr + kHc); hw.down_inject = ggml_reshape_2d(ctx, di, kDim, kLr + kHc); }
    else { dn = t(kDim, kLr); ij = t(kDim, kHc);
           hw.down = ggml_reshape_2d(ctx, dn, kDim, kLr); hw.inject = ggml_reshape_2d(ctx, ij, kDim, kHc); }

    ggml_cgraph* gf = ggml_new_graph(ctx);
    HcMix mix = build_hc_mix(ctx, x, hw, kEps, 0);
    ggml_tensor* inj = ggml_cont(ctx, mix.inject);
    ggml_tensor* out = build_hc_combine(ctx, x, ggml_reshape_2d(ctx, blk, kE, kT), mix.inject, 0);
    for (ggml_tensor* o : {mix.mixed, inj, out}) { ggml_set_output(o); ggml_build_forward_expand(gf, o); }

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    auto set = [](ggml_tensor* tt, const std::vector<float>& v) { ggml_backend_tensor_set(tt, v.data(), 0, v.size() * sizeof(float)); };
    set(x, w.x); set(nrm, w.norm); set(up, w.up); set(blk, w.blk);
    if (merged) set(di, w.down_inject()); else { set(dn, w.down); set(ij, w.inject); }
    EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
    auto get = [](ggml_tensor* tt) { std::vector<float> v(ggml_nelements(tt)); ggml_backend_tensor_get(tt, v.data(), 0, v.size() * sizeof(float)); return v; };
    HcOut r{get(mix.mixed), get(inj), get(out)};
    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return r;
}

}  // namespace

TEST(HyperConnection, MixMatchesTheFormula) {
    const W w;
    std::vector<double> mixed, inj;
    reference(w, mixed, inj);
    const HcOut r = run(w, /*merged=*/true);
    for (size_t i = 0; i < mixed.size(); ++i) EXPECT_NEAR(r.mixed[i], mixed[i], 1e-5) << "mixed i=" << i;
    for (size_t i = 0; i < inj.size(); ++i)   EXPECT_NEAR(r.inject[i], inj[i], 1e-5) << "inject i=" << i;
}

// The merged [down | inject] matrix and the two separate ones are one computation.
TEST(HyperConnection, MergedAndSplitWeightsAgree) {
    const W w;
    const HcOut a = run(w, true), b = run(w, false);
    for (size_t i = 0; i < a.mixed.size(); ++i)    EXPECT_NEAR(a.mixed[i], b.mixed[i], 1e-6);
    for (size_t i = 0; i < a.combined.size(); ++i) EXPECT_NEAR(a.combined[i], b.combined[i], 1e-6);
}

// residual[e, s, t] + block[e, t] · 2·sigmoid(inject[s, t]).
TEST(HyperConnection, CombineScattersByTwoSigmoid) {
    const W w;
    std::vector<double> mixed, inj;
    reference(w, mixed, inj);
    const HcOut r = run(w, true);
    for (int t = 0; t < kT; ++t)
        for (int s = 0; s < kHc; ++s)
            for (int e = 0; e < kE; ++e) {
                const size_t i = (size_t)t * kDim + s * kE + e;
                const double want = w.x[i] + w.blk[(size_t)t * kE + e] * 2.0 * sigm(inj[(size_t)t * kHc + s]);
                EXPECT_NEAR(r.combined[i], want, 1e-5) << "t=" << t << " s=" << s << " e=" << e;
            }
}

TEST(HyperConnection, ExpandRepeatsTheEmbedding) {
    ggml_init_params p{ 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kE, kT);
    ggml_tensor* out = build_hc_expand(ctx, e, kHc);
    EXPECT_EQ(out->ne[0], kE); EXPECT_EQ(out->ne[1], kHc); EXPECT_EQ(out->ne[2], kT);
    ggml_free(ctx);
}

TEST(HyperConnection, WrongNormShapeFailsLoud) {
    ggml_init_params p{ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    HcWeights hw;
    hw.norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kE, kHc + 1);
    hw.up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kLr, kDim);
    hw.down_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kDim, kLr + kHc);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kE, kHc, kT);
    EXPECT_THROW(build_hc_mix(ctx, x, hw, kEps, 7), std::runtime_error);
    ggml_free(ctx);
}
