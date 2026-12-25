// test_gated_delta_net_blocks.cpp
//
// ggml's GATED_DELTA_NET on Metal takes a long pass in blocks of 32 tokens on
// the matrix units (patches/0017); the tokens behind the last whole block, short
// passes and other GPUs go one token at a time. All of it against the recurrence
// itself in double precision.
//
// Covered: pass lengths around the block edges, q and k heads repeated over the
// v heads or not, v as a view with a longer stride (as DeltaNet has it), decays
// from none to total, the state written back in place or not, the same bits in
// every run and for a pass cut at a block edge. No model file required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int64_t D = 128, HV = 4, V_ROW = D * HV + 64;   // V_ROW: v's numbers per token, with others behind them

struct Pass {
    int64_t n_tokens, hk;
    std::vector<float> q, k, v, gate, beta, state;
};

Pass make_pass(int64_t n_tokens, int64_t hk, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    Pass p{n_tokens, hk, {}, {}, {}, {}, {}, {}};
    // Neighbouring tokens have similar keys, as in a real text: that is what makes the system in a block matter.
    std::vector<float> base(static_cast<size_t>(D * hk));
    for (float& x : base) x = normal(rng);
    for (auto* out : {&p.q, &p.k})
        for (int64_t i = 0; i < n_tokens * hk; ++i) {
            std::vector<float> row(D);
            double sum = 0;
            for (int64_t j = 0; j < D; ++j) { row[j] = base[(i % hk) * D + j] + normal(rng); sum += double(row[j]) * row[j]; }
            for (float x : row) out->push_back(static_cast<float>(x / std::sqrt(sum)));
        }
    for (int64_t i = 0; i < n_tokens * V_ROW; ++i) p.v.push_back(0.5f * normal(rng));
    for (int64_t i = 0; i < n_tokens * HV; ++i) {
        const float kind = uniform(rng);   // most decays are slight, some large, a few total
        p.gate.push_back(kind < 0.8f ? -0.01f * uniform(rng) : kind < 0.97f ? -3.0f * uniform(rng) : -40.0f);
        p.beta.push_back(uniform(rng));
    }
    for (int64_t i = 0; i < D * D * HV; ++i) p.state.push_back(0.2f * normal(rng));
    return p;
}

struct Out { std::vector<float> y, state; };

Out exact(const Pass& p) {
    std::vector<double> m(p.state.begin(), p.state.end());
    Out o;
    o.y.resize(static_cast<size_t>(p.n_tokens * HV * D));
    for (int64_t h = 0; h < HV; ++h)
        for (int64_t t = 0; t < p.n_tokens; ++t) {
            const float* q = &p.q[(t * p.hk + h % p.hk) * D];
            const float* k = &p.k[(t * p.hk + h % p.hk) * D];
            const double g = std::exp(double(p.gate[t * HV + h])), b = p.beta[t * HV + h];
            for (int64_t r = 0; r < D; ++r) {
                double* row = &m[(h * D + r) * D];
                double s = 0, y = 0;
                for (int64_t i = 0; i < D; ++i) { row[i] *= g; s += row[i] * k[i]; }
                const double d = b * (p.v[t * V_ROW + h * D + r] - s);
                for (int64_t i = 0; i < D; ++i) { row[i] += d * k[i]; y += row[i] * q[i]; }
                o.y[(t * HV + h) * D + r] = static_cast<float>(y / std::sqrt(double(D)));
            }
        }
    o.state.assign(m.begin(), m.end());
    return o;
}

// The pass on `be`; in_place: the new state is copied over the old one, as the engine does it (Metal fuses the copy).
Out run(ggml_backend_t be, const Pass& p, bool in_place) {
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    const int64_t T = p.n_tokens;
    ggml_tensor* q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, p.hk, T);
    ggml_tensor* k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, p.hk, T);
    ggml_tensor* wide = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V_ROW, T);
    ggml_tensor* gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, HV, T);
    ggml_tensor* beta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, HV, T);
    ggml_tensor* st   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, D, HV);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(q, p.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, p.k.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(wide, p.v.data(), 0, ggml_nbytes(wide));
    ggml_backend_tensor_set(gate, p.gate.data(), 0, ggml_nbytes(gate));
    ggml_backend_tensor_set(beta, p.beta.data(), 0, ggml_nbytes(beta));
    ggml_backend_tensor_set(st, p.state.data(), 0, ggml_nbytes(st));

    ggml_context* cg = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* v   = ggml_view_3d(cg, wide, D, HV, T, D * sizeof(float), wide->nb[1], 0);
    ggml_tensor* out = ggml_gated_delta_net_ext(cg, q, k, v, gate, beta, ggml_reshape_4d(cg, st, D, D, HV, 1),
                                                nullptr, nullptr, nullptr, nullptr, false);
    ggml_cgraph* gf = ggml_new_graph(cg);
    ggml_build_forward_expand(gf, out);
    const size_t y_floats = static_cast<size_t>(D * HV * T), st_floats = static_cast<size_t>(D * D * HV);
    if (in_place) {
        ggml_tensor* s1 = ggml_view_4d(cg, out, D, D, HV, 1, D * sizeof(float), D * D * sizeof(float), st_floats * sizeof(float), y_floats * sizeof(float));
        ggml_build_forward_expand(gf, ggml_cpy(cg, s1, ggml_view_1d(cg, st, static_cast<int64_t>(st_floats), 0)));
    } else {
        ggml_set_output(out);
    }
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    EXPECT_TRUE(ggml_gallocr_alloc_graph(ga, gf));
    EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
    Out o;
    o.y.resize(y_floats);
    o.state.resize(st_floats);
    ggml_backend_tensor_get(out, o.y.data(), 0, y_floats * sizeof(float));
    if (in_place) ggml_backend_tensor_get(st, o.state.data(), 0, st_floats * sizeof(float));
    else          ggml_backend_tensor_get(out, o.state.data(), y_floats * sizeof(float), st_floats * sizeof(float));
    ggml_gallocr_free(ga);
    ggml_backend_buffer_free(buf);
    ggml_free(cg);
    ggml_free(ctx);
    return o;
}

double error(const std::vector<float>& want, const std::vector<float>& got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        den += double(want[i]) * want[i];
    }
    const double e = std::sqrt(num / den);
    return std::isfinite(e) ? e : INFINITY;
}

// Tokens [from, from + n) of a pass, from the given state.
Pass cut(const Pass& p, int64_t from, int64_t n, const std::vector<float>& state) {
    auto part = [&](const std::vector<float>& x, int64_t w) { return std::vector<float>(x.begin() + from * w, x.begin() + (from + n) * w); };
    return Pass{n, p.hk, part(p.q, D * p.hk), part(p.k, D * p.hk), part(p.v, V_ROW), part(p.gate, HV), part(p.beta, HV), state};
}

}  // namespace

#ifdef GGML_USE_METAL
TEST(GatedDeltaNetBlocks, EveryLengthIsTheRecurrence) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    double worst = 0, worst_state = 0;
    for (int64_t hk : {HV / 2, HV})
        for (int64_t n : {1, 31, 32, 33, 63, 64, 95, 160, 301}) {
            const Pass p = make_pass(n, hk, static_cast<uint32_t>(7 * n + hk));
            const Out want = exact(p);
            for (bool in_place : {true, false}) {
                const Out got = run(be, p, in_place);
                const double y = error(want.y, got.y), s = error(want.state, got.state);
                EXPECT_LT(y, 1e-4) << n << " tokens, " << hk << " k heads, in place " << in_place;
                EXPECT_LT(s, 1e-4) << n << " tokens, " << hk << " k heads, in place " << in_place;
                worst = std::max(worst, y);
                worst_state = std::max(worst_state, s);
                const Out again = run(be, p, in_place);
                EXPECT_EQ(got.y, again.y) << n << " tokens: a second run gave other bits";
                EXPECT_EQ(got.state, again.state) << n << " tokens: a second run gave other bits";
            }
        }
    printf("largest error of a pass: output %.1e, state %.1e\n", worst, worst_state);
    ggml_backend_free(be);
}

// A prompt read in chunks of 1,024 or 2,048 tokens must give the same bits: both are whole blocks.
TEST(GatedDeltaNetBlocks, ACutAtABlockEdgeChangesNothing) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    const Pass p = make_pass(224, HV, 3);
    const Out whole = run(be, p, true);
    const Out a = run(be, cut(p, 0, 96, p.state), true);
    const Out b = run(be, cut(p, 96, 128, a.state), true);
    std::vector<float> y = a.y;
    y.insert(y.end(), b.y.begin(), b.y.end());
    EXPECT_EQ(whole.y, y);
    EXPECT_EQ(whole.state, b.state);
    ggml_backend_free(be);
}
#endif

TEST(GatedDeltaNetBlocks, CpuIsTheRecurrence) {
    ggml_backend_t be = ggml_backend_cpu_init();
    for (int64_t n : {1, 33, 70}) {
        const Pass p = make_pass(n, HV / 2, 5);
        const Out want = exact(p), got = run(be, p, true);
        EXPECT_LT(error(want.y, got.y), 1e-5) << n << " tokens";
        EXPECT_LT(error(want.state, got.state), 1e-5) << n << " tokens";
    }
    ggml_backend_free(be);
}
