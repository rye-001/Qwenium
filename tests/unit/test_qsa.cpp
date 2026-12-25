// test_qsa.cpp — layers/qsa on the CPU backend, tiny shapes. No model file.
//
// When every complete block is selected (n_pool ≤ top blocks), QSA is dense
// causal attention: token t attends rows 0..t. That is the property checked
// here against a scalar gated-attention reference. Positions are all zero so
// the (M-)RoPE is the identity and the reference needs no rotation. Which
// blocks the indexer picks when it must choose is covered end to end against
// llama.cpp (docs/plan-qwen4-qsa.md, P2 gate), not here.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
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
    ggml_tensor* ix_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* ix_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kT);

    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix_k, ix_v, pt, pos, 0);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float)); };
    set(x, w.x); set(qw.q, w.q); set(qw.q_norm, w.qn); set(qw.k, w.k); set(qw.k_norm, w.kn); set(qw.v, w.v);
    set(qw.out, w.o); set(qw.idx_q, w.iq); set(qw.idx_k, w.ik); set(qw.idx_q_norm, w.iqn); set(qw.idx_k_norm, w.ikn);
    for (ggml_tensor* c : {kv_k, kv_v, ix_k, ix_v}) ggml_backend_tensor_memset(c, 0, 0, ggml_nbytes(c));
    const std::vector<int32_t> zeros(kT, 0);
    ggml_backend_tensor_set(pos, zeros.data(), 0, zeros.size() * sizeof(int32_t));
    StepContext step; step.gf = gf;
    QsaPlanInput(plan).set_input(step);
    ASSERT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);

    std::vector<float> got((size_t)kE * kT);
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    const std::vector<double> want = reference(w);
    for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], want[i], 2e-2) << "i=" << i;   // F16 KV

    // The raw indexer key of every row was written; the pooled keys of the
    // complete blocks (rows 1, 3, 5) are non-zero, the others untouched.
    std::vector<float> pooled((size_t)kDi * kCtx);
    ggml_backend_tensor_get(ix_v, pooled.data(), 0, pooled.size() * sizeof(float));
    auto nonzero = [&](int r) { for (int i = 0; i < kDi; ++i) if (pooled[(size_t)r * kDi + i] != 0.0f) return true; return false; };
    EXPECT_TRUE(nonzero(1)); EXPECT_TRUE(nonzero(3)); EXPECT_TRUE(nonzero(5));
    EXPECT_FALSE(nonzero(0)); EXPECT_FALSE(nonzero(2)); EXPECT_FALSE(nonzero(6));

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
    ggml_tensor* ix_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* ix_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kT);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    EXPECT_EQ(pt.tail_mask->type, GGML_TYPE_F32);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix_k, ix_v, pt, pos, 0);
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
    ggml_tensor* ix_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* ix_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kDi, kCtx, 1);
    ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
    const QsaAttnParams hp{kD, kH, kHkv, kD, kHi, kDi, 10000.0f, kCtx, kEps, MRopeSections{}};
    ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix_k, ix_v, pt, pos, 0);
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
        ggml_tensor* ix_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* ix_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix_k, ix_v, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        set(ix_k, ix0); set(ix_v, ix0);
        const std::vector<int32_t> positions(row.begin(), row.end());
        ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
        StepContext step; step.gf = gf;
        QsaPlanInput(plan).set_input(step);
        EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
        std::vector<float> got(static_cast<size_t>(E * T));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        // The keys of every block the next steps can choose, too.
        std::vector<float> keys(static_cast<size_t>(Di) * Ctx);
        ggml_backend_tensor_get(ix_v, keys.data(), 0, ggml_nbytes(ix_v));
        for (int r = Pool - 1; r < Ctx; r += Pool) got.insert(got.end(), keys.begin() + r * Di, keys.begin() + (r + 1) * Di);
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
        ggml_tensor* ix_k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* ix_v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Di, Ctx, 1);
        ggml_tensor* pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
        QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, Ctx, kEps, MRopeSections{}};
        hp.shared_reading = shared;
        ggml_tensor* out = build_qsa_attention(ctx, gf, x, qw, hp, kv_k, kv_v, ix_k, ix_v, pt, pos, 0);
        ggml_build_forward_expand(gf, out);
        bool used = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) used = used || ggml_graph_node(gf, i)->op == GGML_OP_QSA_ATTN;
        EXPECT_EQ(used, shared && plan.n_pool > 0);   // no complete block yet: nothing to share
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        const auto set = [](ggml_tensor* t, const std::vector<float>& v) { ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); };
        set(x, x0); set(qw.q, wq); set(qw.k, wk); set(qw.v, wv); set(qw.out, wo); set(qw.idx_q, iq); set(qw.idx_k, ik);
        set(qw.q_norm, ones); set(qw.k_norm, ones); set(qw.idx_q_norm, ones); set(qw.idx_k_norm, ones);
        ggml_backend_tensor_set(kv_k, kv16.data(), 0, ggml_nbytes(kv_k)); ggml_backend_tensor_set(kv_v, kv16.data(), 0, ggml_nbytes(kv_v));
        set(ix_k, ix0); set(ix_v, ix0);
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
