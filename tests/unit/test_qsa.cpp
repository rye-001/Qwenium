// test_qsa.cpp — layers/qsa on the CPU backend, tiny shapes. No model file.
//
// When every complete block is selected (n_pool ≤ top blocks), QSA is dense
// causal attention: token t attends rows 0..t. That is the property checked
// here against a scalar gated-attention reference. Positions are all zero so
// the (M-)RoPE is the identity and the reference needs no rotation. Which
// blocks the indexer picks when it must choose is covered end to end against
// llama.cpp (docs/plan-qwen4-qsa.md, P2 gate), not here — except that the last
// test checks the F16 indexer cache picks what the F32 one picked.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../../src/layers/qsa.h"
#include "../../src/graph_inputs/qsa_plan_input.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int kE = 8, kD = 4, kH = 2, kHkv = 1, kDi = 4, kHi = 2, kT = 6, kCtx = 8, kPool = 2;
constexpr float kEps = 1e-6f;

std::vector<float> fill(size_t n, float seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = std::sin(seed + 0.71f * (float)i);
    return v;
}
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

struct W {
    std::vector<float> x  = fill((size_t)kE * kT, 0.3f);
    std::vector<float> q  = fill((size_t)kE * 2 * kH * kD, 1.1f);   // [E, 2·H·d] q|gate per head
    std::vector<float> qn = fill(kD, 2.2f);
    std::vector<float> k  = fill((size_t)kE * kHkv * kD, 3.3f);
    std::vector<float> kn = fill(kD, 4.4f);
    std::vector<float> v  = fill((size_t)kE * kHkv * kD, 5.5f);
    std::vector<float> o  = fill((size_t)kH * kD * kE, 6.6f);
    std::vector<float> iq = fill((size_t)kE * kHi * kDi, 7.7f);
    std::vector<float> ik = fill((size_t)kE * kDi, 8.8f);
    std::vector<float> iqn = fill(kDi, 9.1f);
    std::vector<float> ikn = fill(kDi, 9.9f);
};

std::vector<double> mv(const std::vector<float>& w, int in, int out, const double* x) {
    std::vector<double> y(out, 0.0);
    for (int r = 0; r < out; ++r) for (int i = 0; i < in; ++i) y[r] += (double)w[(size_t)r * in + i] * x[i];
    return y;
}
void rms(double* v, int n, const std::vector<float>& g) {
    double ss = 0; for (int i = 0; i < n; ++i) ss += v[i] * v[i];
    const double inv = 1.0 / std::sqrt(ss / n + kEps);
    for (int i = 0; i < n; ++i) v[i] *= inv * g[i];
}

// Dense causal gated attention, the same projections and norms.
std::vector<double> reference(const W& w) {
    std::vector<std::vector<double>> Q(kT), G(kT), K(kT), V(kT);
    for (int t = 0; t < kT; ++t) {
        std::vector<double> x(w.x.begin() + (size_t)t * kE, w.x.begin() + (size_t)(t + 1) * kE);
        std::vector<double> qf = mv(w.q, kE, 2 * kH * kD, x.data());
        Q[t].resize(kH * kD); G[t].resize(kH * kD);
        for (int h = 0; h < kH; ++h)
            for (int i = 0; i < kD; ++i) { Q[t][h * kD + i] = qf[h * 2 * kD + i]; G[t][h * kD + i] = qf[h * 2 * kD + kD + i]; }
        for (int h = 0; h < kH; ++h) rms(&Q[t][h * kD], kD, w.qn);
        K[t] = mv(w.k, kE, kHkv * kD, x.data()); rms(K[t].data(), kD, w.kn);
        V[t] = mv(w.v, kE, kHkv * kD, x.data());
    }
    std::vector<double> out((size_t)kE * kT);
    for (int t = 0; t < kT; ++t) {
        std::vector<double> att(kH * kD, 0.0);
        for (int h = 0; h < kH; ++h) {
            std::vector<double> s(t + 1);
            double mx = -1e300;
            for (int j = 0; j <= t; ++j) {
                double a = 0; for (int i = 0; i < kD; ++i) a += Q[t][h * kD + i] * K[j][i];
                s[j] = a / std::sqrt((double)kD); mx = std::max(mx, s[j]);
            }
            double z = 0; for (double& a : s) { a = std::exp(a - mx); z += a; }
            for (int j = 0; j <= t; ++j) for (int i = 0; i < kD; ++i) att[h * kD + i] += s[j] / z * V[j][i];
        }
        for (int i = 0; i < kH * kD; ++i) att[i] *= sigm(G[t][i]);
        std::vector<double> y = mv(w.o, kH * kD, kE, att.data());
        for (int e = 0; e < kE; ++e) out[(size_t)t * kE + e] = y[e];
    }
    return out;
}

}  // namespace

TEST(Qsa, AllBlocksSelectedIsDenseCausalAttention) {
    const W w;
    std::vector<uint32_t> slot(kT, 0), row(kT);
    for (int t = 0; t < kT; ++t) row[t] = t;
    QsaStepPlan plan = make_qsa_plan(slot, row, kCtx, kPool, /*top_blocks=*/512, /*n_pos=*/1);
    ASSERT_EQ(plan.n_top, plan.n_pool);                           // everything selectable is selected

    ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
    ggml_tensor* x = t2(kE, kT);
    QsaAttnWeights qw{t2(kE, 2 * kH * kD), t1(kD), t2(kE, kHkv * kD), t1(kD), t2(kE, kHkv * kD), t2(kH * kD, kE),
                      t2(kE, kHi * kDi), t2(kE, kDi), t1(kDi), t1(kDi)};
    ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kT);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float)); };
    set(x, w.x); set(qw.q, w.q); set(qw.q_norm, w.qn); set(qw.k, w.k); set(qw.k_norm, w.kn); set(qw.v, w.v);
    set(qw.out, w.o); set(qw.idx_q, w.iq); set(qw.idx_k, w.ik); set(qw.idx_q_norm, w.iqn); set(qw.idx_k_norm, w.ikn);
    for (ggml_tensor* c : {kv_k, kv_v, ix}) ggml_backend_tensor_memset(c, 0, 0, ggml_nbytes(c));
    const std::vector<int32_t> zeros(kT, 0);
    ggml_backend_tensor_set(pos, zeros.data(), 0, zeros.size() * sizeof(int32_t));
    StepContext step; step.gf = gf;
    QsaPlanInput(plan).set_input(step);
    ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

    std::vector<float> got((size_t)kE * kT);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    const std::vector<double> want = reference(w);
    for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], want[i], 2e-2) << "i=" << i;   // F16 KV

    // One table holds both kinds of key: every row its token's raw key, except a complete
    // block's last row (1, 3, 5), which holds the block's pooled key. Rows 6 and 7 are untouched.
    std::vector<float> keys((size_t)kDi * kCtx);
    ggml_backend_tensor_get(ix, keys.data(), 0, keys.size() * sizeof(float));
    for (int r = 0; r < kCtx; ++r) {
        std::vector<double> want_key(kDi, 0.0);
        if (r < kT) {
            const auto raw = [&](int t) {
                std::vector<double> xt(w.x.begin() + (size_t)t * kE, w.x.begin() + (size_t)(t + 1) * kE);
                return mv(w.ik, kE, kDi, xt.data());
            };
            want_key = raw(r);
            if (r % kPool == kPool - 1) {   // mean of the block's raw keys, RMS norm, turned by its first row
                const std::vector<double> first = raw(r - 1);
                for (int i = 0; i < kDi; ++i) want_key[i] = (want_key[i] + first[i]) / 2;
                rms(want_key.data(), kDi, w.ikn);
                if (r > kPool - 1) {        // block 0 starts at row 0: no turn. The others keep their length.
                    double have = 0, want_len = 0;
                    for (int i = 0; i < kDi; ++i) { have += std::pow(keys[(size_t)r * kDi + i], 2); want_len += want_key[i] * want_key[i]; }
                    EXPECT_NEAR(std::sqrt(have), std::sqrt(want_len), 1e-4) << "row " << r;
                    continue;
                }
            }
        }
        for (int i = 0; i < kDi; ++i) EXPECT_NEAR(keys[(size_t)r * kDi + i], want_key[i], 1e-4) << "row " << r;
    }

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
}

// The mask ops of the selection stay at the minimum: the tail mask arrives as
// an F32 input (no cast in), the visibility of a picked block is one clamp
// (min(score, 0): a visible score is >= 0, an invisible one -inf, which is what
// log(clamp(score + 1, 0, 1)) gave), the row list is not copied when the concat
// already made it contiguous, and one cast to F16 feeds the attention. Each is
// one kernel dispatch per layer per decode step.
TEST(Qsa, SelectionMaskUsesTheFewestOps) {
    std::vector<uint32_t> slot(kT, 0), row(kT);
    for (int t = 0; t < kT; ++t) row[t] = t;
    QsaStepPlan plan = make_qsa_plan(slot, row, kCtx, kPool, /*top_blocks=*/512, /*n_pos=*/1);
    ASSERT_GT(plan.n_pool, 0u);

    ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
    ggml_tensor* x = t2(kE, kT);
    QsaAttnWeights qw{t2(kE, 2 * kH * kD), t1(kD), t2(kE, kHkv * kD), t1(kD), t2(kE, kHkv * kD), t2(kH * kD, kE),
                      t2(kE, kHi * kDi), t2(kE, kDi), t1(kDi), t1(kDi)};
    ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kT);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    EXPECT_EQ(pt.tail_mask->type, GGML_TYPE_F32);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
    ggml_build_forward_expand(gf, out);

    int n_log = 0, n_clamp = 0, n_cpy = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor* n = ggml_graph_node(gf, i);
        n_log   += n->op == GGML_OP_LOG;
        n_clamp += n->op == GGML_OP_CLAMP;
        n_cpy   += n->op == GGML_OP_CPY;
    }
    EXPECT_EQ(n_log, 0);
    EXPECT_EQ(n_clamp, 1);
    EXPECT_EQ(n_cpy, 1);                 // the F32 -> F16 mask for flash attention, nothing else
    ggml_tensor* rows = ggml_graph_get_tensor(gf, "qsa_rows.0");
    ASSERT_NE(rows, nullptr);
    EXPECT_NE(rows->op, GGML_OP_CONT);   // the concat result itself, not a copy of it
    ggml_free(ctx);
}

// A step with no complete block yet (a prompt shorter than one QSA block) has no
// concat: the row list is the tail_rows input itself, which must keep its name
// so QsaPlanInput still finds it.
TEST(Qsa, NoCompleteBlockKeepsTailRowsSlot) {
    QsaStepPlan plan = make_qsa_plan({0}, {0}, kCtx, kPool, /*top_blocks=*/512, /*n_pos=*/1);
    ASSERT_EQ(plan.n_pool, 0u);

    ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* ctx = ggml_init(p);
    auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
    auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
    ggml_tensor* x = t2(kE, 1);
    QsaAttnWeights qw{t2(kE, 2 * kH * kD), t1(kD), t2(kE, kHkv * kD), t1(kD), t2(kE, kHkv * kD), t2(kH * kD, kE),
                      t2(kE, kHi * kDi), t2(kE, kDi), t1(kDi), t1(kDi)};
    ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kHkv * kD, kCtx, 1);
    ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
    ggml_build_forward_expand(gf, out);

    EXPECT_NE(ggml_graph_get_tensor(gf, "qsa_tail_rows"), nullptr);
    StepContext step; step.gf = gf;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    EXPECT_NO_THROW(QsaPlanInput(plan).set_input(step));

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
}

// A plan with room to grow (spare_step) gives the bits of the exact plan, on Metal: that is what lets a
// check graph be kept and run again. Real widths where the kernels care (128 numbers per indexer key),
// enough blocks that most are not chosen, every place in a block the step can start.
TEST(Qsa, RoomToGrowDoesNotChangeABit) {
#ifndef GGML_USE_METAL
    GTEST_SKIP() << "Metal is not compiled in";
#else
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    constexpr int E = 64, D = 32, H = 4, Hkv = 2, Di = 128, Hi = 4, Ctx = 4096, Pool = 4, Top = 64;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), x0 = random(E * 16, 1.f), kv0 = random(Hkv * D * Ctx, 1.f),
               ix0 = random(Di * Ctx, 1.f), ones = std::vector<float>(Di, 1.f);
    std::vector<ggml_fp16_t> kv16(kv0.size());
    ggml_fp32_to_fp16_row(kv0.data(), kv16.data(), static_cast<int64_t>(kv0.size()));

    const auto run = [&](uint32_t row0, int T, uint32_t spare, uint32_t* n_pool) {
        std::vector<uint32_t> slot(T, 0), row(T);
        for (int t = 0; t < T; ++t) row[t] = row0 + t;
        const QsaStepPlan plan = make_qsa_plan(slot, row, Ctx, Pool, Top, 1, spare);
        *n_pool = plan.n_pool;
        ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(p);
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        set(ix, ix0);
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(E * T));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        // The index, too: every row the slot has written, and all behind its open block. The open
        // block's last row is where the plan with room puts its surplus key; nobody reads it.
        std::vector<float> keys(static_cast<size_t>(Di) * Ctx);
        ggml_backend_tensor_get(ix, keys.data(), 0, ggml_nbytes(ix));
        const int end = static_cast<int>(row0) + T, open_last = end % Pool ? end / Pool * Pool + Pool - 1 : -1;
        for (int r = 0; r < Ctx; ++r)
            if (r != open_last) got.insert(got.end(), keys.begin() + r * Di, keys.begin() + (r + 1) * Di);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return got;
    };
    for (int T : {1, 4, 5, 8, 16})
        for (uint32_t row0 : {2400u, 2401u, 2402u, 2403u, 3070u}) {
            uint32_t exact = 0, roomy = 0;
            const std::vector<float> a = run(row0, T, 0, &exact), b = run(row0, T, 256, &roomy);
            ASSERT_GE(roomy, exact);   // equal where the blocks are a multiple of 256 already
            ASSERT_EQ(a.size(), b.size());
            EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << T << " tokens from row " << row0;
            for (float v : a) ASSERT_TRUE(std::isfinite(v));
        }
    ggml_backend_free(be);
#endif
}

// One slot's pooled keys scored where they lie in the F16 table, against a copy of them widened to F32: the
// same attention to the last bit, in either slot, with and without spare blocks.
TEST(Qsa, KeysReadInPlaceDoNotChangeABit) {
#ifndef GGML_USE_METAL
    GTEST_SKIP() << "Metal is not compiled in";
#else
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    constexpr int E = 64, D = 32, H = 4, Hkv = 2, Di = 128, Hi = 4, Ctx = 4096, Pool = 4, Top = 64;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), x0 = random(E * 40, 1.f), kv0 = random(Hkv * D * Ctx * 2, 1.f),
               ix0 = random(Di * Ctx * 2, 1.f), ones = std::vector<float>(Di, 1.f);
    std::vector<ggml_fp16_t> kv16(kv0.size());
    ggml_fp32_to_fp16_row(kv0.data(), kv16.data(), static_cast<int64_t>(kv0.size()));
    std::vector<ggml_fp16_t> ix16(ix0.size());
    ggml_fp32_to_fp16_row(ix0.data(), ix16.data(), static_cast<int64_t>(ix0.size()));

    const auto run = [&](uint32_t s, uint32_t row0, int T, uint32_t spare, bool in_place) {
        std::vector<uint32_t> slot(T, s), row(T);
        for (int t = 0; t < T; ++t) row[t] = row0 + t;
        QsaStepPlan plan = make_qsa_plan(slot, row, SlotRows::equal(2, Ctx, Ctx), Pool, Top, 1, spare);
        EXPECT_EQ(plan.pool_first, static_cast<int64_t>(s) * Ctx + Pool - 1);
        if (!in_place) plan.pool_first = -1;   // by row list, through a copy
        ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(p);
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 2);
        ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 2);
        ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Di, Ctx, 2);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        EXPECT_EQ(ggml_graph_get_tensor(gf, "qsa_pool_rep") == nullptr, in_place);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        ggml_backend_tensor_set(ix, ix16.data(), 0, ggml_nbytes(ix));
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(E * T));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return got;
    };
    for (int T : {1, 4, 8, 40})
        for (uint32_t s : {0u, 1u})
            for (uint32_t row0 : {2400u, 2402u, 2403u, 3070u})
                for (uint32_t spare : {0u, 256u}) {
                    const std::vector<float> a = run(s, row0, T, spare, false), b = run(s, row0, T, spare, true);
                    ASSERT_EQ(a.size(), b.size());
                    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << T << " tokens from row " << row0 << " of slot " << s;
                    for (float v : a) ASSERT_TRUE(std::isfinite(v));
                }
    ggml_backend_free(be);
#endif
}

// Reading a chunk with shared_reading gives every token the attention of its own row list, wherever the
// chunk starts in a block. CPU backend; ggml_qsa_attn itself is tested on Metal in test_qsa_attn.cpp.
TEST(Qsa, SharedReadingIsTheSameAttention) {
    ggml_backend_t be = ggml_backend_cpu_init();
    constexpr int E = 32, D = 16, H = 4, Hkv = 2, Di = 16, Hi = 2, Ctx = 512, Pool = 4, Top = 16;
    std::mt19937 rng(21);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), x0 = random(E * 64, 1.f), kv0 = random(Hkv * D * Ctx, 1.f),
               ix0 = random(Di * Ctx, 1.f), ones = std::vector<float>(D, 1.f);
    std::vector<ggml_fp16_t> kv16(kv0.size());
    ggml_fp32_to_fp16_row(kv0.data(), kv16.data(), static_cast<int64_t>(kv0.size()));

    const auto run = [&](uint32_t row0, int T, bool shared) {
        std::vector<uint32_t> slot(T, 0), row(T);
        for (int t = 0; t < T; ++t) row[t] = row0 + t;
        const QsaStepPlan plan = make_qsa_plan(slot, row, Ctx, Pool, Top, 1);
        ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(p);
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        hp.shared_reading = shared;
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        bool used = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) used = used || ggml_graph_node(gf, i)->op == GGML_OP_QSA_ATTN;
        EXPECT_EQ(used, shared && plan.n_pool > 0);   // no complete block yet: nothing to share
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        set(ix, ix0);
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(E * T));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return got;
    };
    for (int T : {2, 5, 33, 64})
        for (uint32_t row0 : {0u, 30u, 200u, 201u, 203u}) {
            const std::vector<float> a = run(row0, T, false), b = run(row0, T, true);
            float largest = 0, diff = 0;
            for (size_t i = 0; i < a.size(); ++i) { largest = std::max(largest, std::fabs(a[i])); diff = std::max(diff, std::fabs(a[i] - b[i])); }
            EXPECT_LT(diff, 1e-3f * largest) << T << " tokens from row " << row0;
        }
    ggml_backend_free(be);
}

// write_weights: the table kq_soft.<il> is the softmax over exactly the rows each token read, 0 on
// every other row of the slot, and the layer's own result keeps its bits. Worked out here by hand from
// x (Q), the K cells after the step, and the scores: the best visible blocks, plus the token's own
// open block. Slot 1 of two with different room, at the real head sizes, above and below the
// length where a chunk is read together, from inside a block, and with no complete block at all.
void check_weight_table(ggml_backend_t be, bool shared_reading) {
    constexpr int E = 32, D = 256, H = 16, Hkv = 2, Di = 128, Hi = 4, Pool = 4, Top = 16;
    const SlotRows rows = SlotRows::equal(2, 384, 384).with_room(0, 100);
    const int R = static_cast<int>(rows.total());
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), x0 = random(E * 64, 1.f), k0 = random(Hkv * D * R, 1.f),
               v0 = random(Hkv * D * R, 1.f), ix0 = random(Di * R, 1.f), ones = std::vector<float>(D, 1.f);
    const auto f16 = [](const std::vector<float>& v) { std::vector<ggml_fp16_t> o(v.size()); ggml_fp32_to_fp16_row(v.data(), o.data(), static_cast<int64_t>(v.size())); return o; };
    const auto k16 = f16(k0), v16 = f16(v0), ix16 = f16(ix0);
    const auto get = [](ggml_tensor* t) {
        std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
        if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t)); return v; }
        std::vector<ggml_fp16_t> h(v.size());
        ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
        ggml_fp16_to_fp32_row(h.data(), v.data(), static_cast<int64_t>(v.size()));
        return v;
    };
    struct Out { std::vector<float> out, att, table, score, k, v; uint32_t n_pool; };

    const auto run = [&](uint32_t row0, int T, bool write) {
        std::vector<uint32_t> slot(T, 1), row(T);
        for (int t = 0; t < T; ++t) row[t] = row0 + t;
        QsaStepPlan plan = make_qsa_plan(slot, row, rows, Pool, Top, 1);
        if (write) name_open_rows(plan, row0);
        ggml_context* ctx = ggml_init({2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, R, 1);
        ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, R, 1);
        ggml_tensor* ix   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Di, R, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        QsaAttnParams hp{D, H, Hkv, 64, Hi, Di, 10000.0f, 384, kEps, MRopeSections{}};
        hp.shared_reading = shared_reading;
        hp.write_weights  = write;
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
            EXPECT_TRUE(ggml_backend_supports_op(be, ggml_graph_node(gf, i))) << ggml_op_desc(ggml_graph_node(gf, i));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, k16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, v16.data(), 0, ggml_nbytes(kv_v));
        ggml_backend_tensor_set(ix, ix16.data(), 0, ggml_nbytes(ix));
        const std::vector<int32_t> zeros(T, 0);   // no rotation: Q is then easy to work out by hand
        ggml_backend_tensor_set(pos, zeros.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        Out o{get(out), get(ggml_graph_get_tensor(gf, "qsa_attn.0")), {}, {}, get(kv_k), get(kv_v), plan.n_pool};
        ggml_tensor* table = ggml_graph_get_tensor(gf, "kq_soft.0");
        EXPECT_EQ(table != nullptr, write);
        if (table) {
            EXPECT_TRUE(ggml_is_contiguous(table));
            EXPECT_EQ(table->ne[0], row0 + T); EXPECT_EQ(table->ne[1], T); EXPECT_EQ(table->ne[2], H);
            o.table = get(table);
        }
        if (plan.n_pool > 0) o.score = get(ggml_graph_get_tensor(gf, "qsa_score.0"));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return o;
    };

    for (int T : {2, 20, 33, 64})
        for (uint32_t row0 : {0u, 1u, 30u, 200u, 201u}) {
            const std::string where = std::to_string(T) + " tokens from row " + std::to_string(row0);
            const Out plain = run(row0, T, false), o = run(row0, T, true);
            EXPECT_EQ(0, std::memcmp(plain.out.data(), o.out.data(), o.out.size() * sizeof(float))) << where << ": the layer's result changed";
            const int n_kv = static_cast<int>(row0) + T;
            ASSERT_EQ(o.table.size(), static_cast<size_t>(n_kv) * T * H) << where;
            double worst = 0, worst_att = 0, largest_att = 0;
            int wrong_rows = 0;
            for (int t = 0; t < T; ++t) {
                const int r = static_cast<int>(row0) + t, visible = (r + 1) / Pool;
                // The blocks the table names (a row counts when any head gives it weight), judged by their
                // scores. Not a sorted list of our own: equal scores (0 is common here) may go either way.
                std::vector<int> read;
                int picked = 0;
                float least_in = INFINITY, most_out = -INFINITY;
                for (int b = 0; b < static_cast<int>(o.n_pool); ++b) {
                    bool in = false;
                    for (int h = 0; h < H; ++h) for (int k = 0; k < Pool; ++k)
                        in = in || o.table[b * Pool + k + static_cast<size_t>(n_kv) * (t + static_cast<size_t>(T) * h)] != 0.0f;
                    const float s = o.score[b + static_cast<size_t>(t) * o.n_pool];
                    if (b >= visible) {   // not complete at this token: at most its own open block has weight
                        EXPECT_FALSE(in && b * Pool > r) << where << ", token " << t << ": block " << b << " lies behind it";
                        continue;
                    }
                    if (in) { ++picked; least_in = std::min(least_in, s); for (int k = 0; k < Pool; ++k) read.push_back(b * Pool + k); }
                    else most_out = std::max(most_out, s);
                }
                EXPECT_EQ(picked, std::min(visible, Top)) << where << ", token " << t;
                EXPECT_GE(least_in, most_out) << where << ", token " << t << ": a better block was left out";
                for (int j = visible * Pool; j <= r; ++j) read.push_back(j);
                std::vector<char> is_read(n_kv, 0);
                for (int j : read) is_read[j] = 1;
                const std::vector<double> xt(x0.begin() + static_cast<size_t>(t) * E, x0.begin() + static_cast<size_t>(t + 1) * E);
                const std::vector<double> q = mv(wq, E, 2 * H * D, xt.data());
                for (int h = 0; h < H; ++h) {
                    std::vector<double> qh(q.begin() + 2 * h * D, q.begin() + (2 * h + 1) * D);
                    rms(qh.data(), D, ones);
                    const size_t of_head = static_cast<size_t>(h / (H / Hkv)) * D;
                    const auto cell = [&](const std::vector<float>& c, int j) { return c.data() + (rows.first[1] + j) * static_cast<size_t>(Hkv * D) + of_head; };
                    std::vector<double> a(read.size());
                    double top = -1e300, sum = 0;
                    for (size_t i = 0; i < read.size(); ++i) {
                        const float* kc = cell(o.k, read[i]);
                        a[i] = 0;
                        for (int c = 0; c < D; ++c) a[i] += qh[c] * kc[c];
                        a[i] /= std::sqrt(static_cast<double>(D));
                        top = std::max(top, a[i]);
                    }
                    for (double& w : a) { w = std::exp(w - top); sum += w; }
                    const float* got = o.table.data() + static_cast<size_t>(n_kv) * (t + static_cast<size_t>(T) * h);
                    for (size_t i = 0; i < read.size(); ++i) worst = std::max(worst, std::fabs(a[i] / sum - got[read[i]]));
                    for (int j = 0; j < n_kv; ++j) if (!is_read[j] && got[j] != 0.0f) ++wrong_rows;
                    for (int c = 0; c < D; ++c) {   // and it is what the layer itself did: weights x V
                        double y = 0;
                        for (int j : read) y += static_cast<double>(got[j]) * cell(o.v, j)[c];
                        const double want = o.att[static_cast<size_t>(c) + D * (h + static_cast<size_t>(H) * t)];
                        worst_att = std::max(worst_att, std::fabs(y - want));
                        largest_att = std::max(largest_att, std::fabs(want));
                    }
                }
            }
            EXPECT_LT(worst, 2e-3) << where << ": weights against the hand calculation";
            EXPECT_EQ(wrong_rows, 0) << where << ": rows no token read must be exactly 0";
            EXPECT_LT(worst_att, 0.01 * largest_att) << where << ": weights x V against the layer's own attention";
        }
}

TEST(Qsa, WeightTableIsWhatTheTokensRead) {
    ggml_backend_t be = ggml_backend_cpu_init();
    check_weight_table(be, false);
    check_weight_table(be, true);
    ggml_backend_free(be);
}

TEST(Qsa, WeightTableIsWhatTheTokensReadMetal) {
#ifndef GGML_USE_METAL
    GTEST_SKIP() << "Metal is not compiled in";
#else
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    check_weight_table(be, false);
    const QsaAttnParams hp{256, 16, 2, 64, 4, 128, 10000.0f, 384, kEps, MRopeSections{}};
    if (qsa_shared_reading_supported(be, hp, GGML_TYPE_F16, 384, 4, 16)) check_weight_table(be, true);
    ggml_backend_free(be);
#endif
}

// The indexer cache is F16 (models/qwen4.cpp): the choice it drives must not change. Same blocks
// picked, and every number in or out of it differing from the F32 cache by no more than F16 rounding.
// CPU backend at the real indexer width (128 numbers a key), 64 complete blocks of which 8 are hot:
// their pooled keys are a power of two apart and the cold ones sit a factor of 16 below the
// lowest hot one, so the cut between the 8th and the 9th score is wide enough that F16's ~5e-4 on a
// key cannot move it.
TEST(Qsa, F16IndexerRowsPickTheSameBlocks) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ASSERT_NE(be, nullptr);
    constexpr int E = 32, D = 16, H = 4, Hkv = 2, Di = 128, Hi = 2, Ctx = 512, Pool = 4, Top = 8;
    constexpr int Hot = 56, ColdGroups = 8;       // blocks Hot..Hot+Top-1 are the hot ones
    constexpr int Row0 = 256;                     // a block boundary: (Row0+1)/Pool blocks are complete
    constexpr int First = 252, Span = 8;          // the rows read back after a step (see the second half)

    std::mt19937 rng(31);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               ik = random(E * Di, .2f), kv0 = random(Hkv * D * Ctx, 1.f);
    // Every token of a step is the first basis vector, and the input column of W_ikq is all
    // positive: every component of both indexer queries is then positive (RoPE turns the first D of
    // them around, the other 112 stay), so a block's score is one positive constant times the length
    // of its key and nothing cancels. The raw key a step writes is then W_ik's input column.
    std::vector<float> x0(static_cast<size_t>(E) * Span, 0.f);
    for (int t = 0; t < Span; ++t) x0[static_cast<size_t>(t) * E] = 1.f;
    std::vector<float> iq(static_cast<size_t>(E) * Hi * Di, .2f);
    for (int m = 0; m < Hi * Di; ++m) iq[static_cast<size_t>(m) * E] = 0.05f;   // column 0 of [E, Hi·Di]
    const std::vector<float> ones_d(D, 1.f), ones_di(Di, 1.f);
    std::vector<ggml_fp16_t> kv16(kv0.size());
    ggml_fp32_to_fp16_row(kv0.data(), kv16.data(), static_cast<int64_t>(kv0.size()));

    // What is in the caches before the step. The raw keys are rounded to F16 here, so the two runs
    // start from the same numbers and an untouched row comes back bit-identical from both.
    const auto round_f16 = [](std::vector<float> v) {
        for (float& f : v) f = ggml_fp16_to_fp32(ggml_fp32_to_fp16(f));
        return v;
    };
    std::vector<float> ik0 = round_f16(random(Di * Ctx, 1.f));
    // A block's pooled key is one fixed direction times a length: the hot blocks a power of two
    // apart from each other (2^4..2^11), the rest seven lengths from 2^-6 to 2^0. Every one is
    // representable in F16 to full precision, so a key loses nothing but its last few bits.
    const auto magnitude = [](int b) {
        return b >= Hot ? std::pow(2.0f, static_cast<float>(b - Hot + 4))
                        : std::pow(2.0f, static_cast<float>(b / ColdGroups - 6));
    };
    std::vector<float> iv0(static_cast<size_t>(Di * Ctx), 0.f);
    const float u = 1.0f / std::sqrt(static_cast<float>(Di));
    for (int b = 0; b < Ctx / Pool; ++b) {
        const size_t at = static_cast<size_t>(b * Pool + Pool - 1) * Di;   // a block's key lives in its last row
        for (int j = 0; j < Di; ++j) iv0[at + j] = magnitude(b) * u;
    }

    // One table: raw keys, with a block's pooled key in its last row.
    std::vector<float> ix0 = ik0;
    for (int r = Pool - 1; r < Ctx; r += Pool)
        std::copy_n(iv0.begin() + static_cast<size_t>(r) * Di, Di, ix0.begin() + static_cast<size_t>(r) * Di);

    struct Seen {
        std::vector<float>   score;   // the score of every complete block, F32 out of the graph
        std::vector<int32_t> top;     // the blocks picked
        std::vector<float>   rows;    // the index rows [First, First+Span), as float
    };
    const auto run = [&](ggml_type ix_type, int row0, int T) {
        Seen seen;
        std::vector<uint32_t> slot(static_cast<size_t>(T), 0), row(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) row[t] = static_cast<uint32_t>(row0 + t);
        const QsaStepPlan plan = make_qsa_plan(slot, row, Ctx, Pool, Top, 1);
        ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(p);
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* kv_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* kv_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        ggml_tensor* ix   = ggml_new_tensor_3d(ctx, ix_type, Di, Ctx, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        const auto put = [&](ggml_tensor* t, const std::vector<float>& v) {
            if (t->type == GGML_TYPE_F32) { set(t, v); return; }
            std::vector<ggml_fp16_t> h(v.size());
            ggml_fp32_to_fp16_row(v.data(), h.data(), static_cast<int64_t>(v.size()));
            ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
        };
        set(x, std::vector<float>(x0.begin(), x0.begin() + static_cast<size_t>(E) * T));
        set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones_d); set(qw.k_norm, ones_d); set(qw.idx_q_norm, ones_di); set(qw.idx_k_norm, ones_di);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        put(ix, ix0);
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

        ggml_tensor* top = nullptr;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
            if (ggml_graph_node(gf, i)->op == GGML_OP_TOP_K) top = ggml_graph_node(gf, i);
        if (top == nullptr) { ADD_FAILURE() << "the graph has no TOP_K node"; }
        else {
            seen.score.resize(static_cast<size_t>(plan.n_pool) * T);
            ggml_backend_tensor_get(top->src[0], seen.score.data(), 0, ggml_nbytes(top->src[0]));
            seen.top.resize(static_cast<size_t>(plan.n_top) * T);
            ggml_backend_tensor_get(top, seen.top.data(), 0, ggml_nbytes(top));
        }
        const auto read_rows = [&](ggml_tensor* t) {
            std::vector<float> v(static_cast<size_t>(Di * Span));
            const size_t es = ggml_element_size(t), at = static_cast<size_t>(First) * Di * es;
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, v.data(), at, v.size() * es);
            } else {
                std::vector<ggml_fp16_t> h(v.size());
                ggml_backend_tensor_get(t, h.data(), at, v.size() * es);
                ggml_fp16_to_fp32_row(h.data(), v.data(), static_cast<int64_t>(h.size()));
            }
            return v;
        };
        seen.rows = read_rows(ix);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return seen;
    };

    // ── The choice: one token at a block boundary, so every pooled key above is the one the fixture
    // put there and the step completes no block of its own.
    const Seen a = run(GGML_TYPE_F32, Row0, 1), b = run(GGML_TYPE_F16, Row0, 1);
    ASSERT_EQ(a.score.size(), static_cast<size_t>((Row0 + 1) / Pool));
    ASSERT_EQ(b.score.size(), a.score.size());
    ASSERT_EQ(b.top.size(), a.top.size());
    for (float v : a.score) ASSERT_GT(v, 0.f) << "the fixture must give every block a positive score";
    std::vector<float> sorted = a.score;
    std::sort(sorted.begin(), sorted.end());
    ASSERT_GE(sorted.size(), static_cast<size_t>(Top) + 1);
    // The gap the F16 keys have to live inside: the 8th block is a factor of 16 above the 9th, and
    // F16 moves a score by well under 1%.
    EXPECT_GT(sorted[sorted.size() - Top], 8.0f * sorted[sorted.size() - Top - 1]);
    EXPECT_EQ(b.top, a.top);
    std::vector<int32_t> want(Top), got(a.top);
    for (int i = 0; i < Top; ++i) want[i] = Hot + i;
    std::sort(want.begin(), want.end()); std::sort(got.begin(), got.end());
    EXPECT_EQ(got, want) << "the F32 run did not pick the hot blocks";
    for (size_t i = 0; i < a.score.size(); ++i)
        EXPECT_LE(std::fabs(b.score[i] - a.score[i]), 2e-3f * a.score[i]) << "block " << i
            << ": F32 " << a.score[i] << ", F16 " << b.score[i];

    // ── The writes: a step of 8 rows from 252 completes blocks 63 and 64: six raw keys and two
    // pooled keys land in the cache.
    const Seen c = run(GGML_TYPE_F32, First, Span), d = run(GGML_TYPE_F16, First, Span);
    ASSERT_EQ(c.rows.size(), d.rows.size());
    for (int t = 0; t < Span; ++t) {
        if (t % Pool == Pool - 1) continue;      // the two rows the step pools into
        // A raw key is W_ik applied to this step's token, the same number in both runs: what the F16
        // cache holds is exactly that number rounded to F16.
        for (int j = 0; j < Di; ++j) {
            const size_t at = static_cast<size_t>(t) * Di + j;
            EXPECT_NEAR(c.rows[at], ik[static_cast<size_t>(j) * E], 1e-6f) << "raw key row " << First + t;
            EXPECT_FLOAT_EQ(d.rows[at], ggml_fp16_to_fp32(ggml_fp32_to_fp16(c.rows[at])));
        }
    }
    // A pooled key is pooled out of the raw keys the cache holds, so the F16 run starts from rounded
    // inputs: its key is the F32 run's to within those inputs' rounding, and no more.
    for (int t : {Pool - 1, 2 * Pool - 1}) {          // rows 255 and 259: the blocks this step completes
        const size_t at = static_cast<size_t>(t) * Di, held = static_cast<size_t>(First + t) * Di;
        double scale = 0, before = 0, worst = 0;
        for (int j = 0; j < Di; ++j) {
            scale  = std::max(scale, (double)std::fabs(c.rows[at + j]));
            before += std::fabs(iv0[held + j]);
            worst   = std::max(worst, (double)std::fabs(d.rows[at + j] - c.rows[at + j]));
        }
        EXPECT_GT(scale, 1e-6) << "row " << First + t << " holds no key";
        EXPECT_LT(worst, 4e-3 * scale) << "row " << First + t << " moved by more than F16 rounding";
        EXPECT_LT(scale, 0.5 * before) << "row " << First + t << " still holds what was there before";
    }
    ggml_backend_free(be);
}

// A rewind into a complete block: its last row holds the pooled key by then, the rows in front of the
// cut still their raw keys. Going on with other tokens must give the bits of a run that never went
// there, for every place of the cut in a block, one token at a time and in one step. The F16 table is
// kept across the steps, as a slot's is.
TEST(Qsa, ARewindIntoACompleteBlockLeavesNoTrace) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ASSERT_NE(be, nullptr);
    constexpr int E = 32, D = 16, H = 4, Hkv = 2, Di = 16, Hi = 2, Ctx = 64, Pool = 4, Top = 3, End = 30;
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), told = random(E * Ctx, 1.f), rejected = random(E * Ctx, 1.f),
               ones = std::vector<float>(D, 1.f);

    ggml_init_params cp{ 4 * ggml_tensor_overhead(), nullptr, true };
    struct Slot {
        ggml_context* ctx; ggml_tensor *kv_k, *kv_v, *ix; ggml_backend_buffer_t buf;
    };
    const auto new_slot = [&] {
        Slot s{ggml_init(cp), nullptr, nullptr, nullptr, nullptr};
        s.kv_k = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        s.kv_v = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F16, Hkv * D, Ctx, 1);
        s.ix   = ggml_new_tensor_3d(s.ctx, GGML_TYPE_F16, Di, Ctx, 1);
        s.buf  = ggml_backend_alloc_ctx_tensors(s.ctx, be);
        ggml_backend_buffer_clear(s.buf, 0);
        return s;
    };
    const auto step = [&](Slot& s, const std::vector<float>& text, int row0, int T) {
        std::vector<uint32_t> slot(T, 0), row(T);
        for (int t = 0; t < T; ++t) row[t] = static_cast<uint32_t>(row0 + t);
        const QsaStepPlan plan = make_qsa_plan(slot, row, Ctx, Pool, Top, 1);
        ggml_init_params p{ 2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(p);
        const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
        const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
        ggml_tensor* x = t2(E, T);
        QsaAttnWeights qw{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E),
                          t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, s.kv_k, s.kv_v, s.ix, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, std::vector<float>(text.begin() + static_cast<size_t>(row0) * E, text.begin() + static_cast<size_t>(row0 + T) * E));
        set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext sc; sc.gf = gf;
        QsaPlanInput(plan).set_input(sc);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(E * T));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return got;
    };
    const auto index_rows = [&](const Slot& s, int rows) {
        std::vector<ggml_fp16_t> v(static_cast<size_t>(rows) * Di);
        ggml_backend_tensor_get(s.ix, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
        return v;
    };
    for (int cut : {16, 17, 18, 19}) {
        for (int T : {1, End - cut}) {
            Slot straight = new_slot(), rewound = new_slot();
            step(straight, told, 0, cut);
            step(rewound, told, 0, cut);
            step(rewound, rejected, cut, 9);   // completes the cut's block and one or two more, then dropped
            for (int at = cut; at < End; at += T) {
                const std::vector<float> a = step(straight, told, at, T), b = step(rewound, told, at, T);
                EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << "cut " << cut << ", row " << at << ", steps of " << T;
            }
            EXPECT_EQ(index_rows(straight, End), index_rows(rewound, End)) << "cut " << cut;
            for (Slot* s : {&straight, &rewound}) { ggml_backend_buffer_free(s->buf); ggml_free(s->ctx); }
        }
    }
    ggml_backend_free(be);
}
