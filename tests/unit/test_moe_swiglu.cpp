// test_moe_swiglu.cpp
//
// ggml_moe_swiglu (patches/0014): the routed experts of a prompt chunk, in which
// an expert is opened once for many of its tokens, against
//
//   - the exact sum over each token's own experts, and
//   - the three ggml_mul_mat_id, activation and sum that every other pass uses.
//
// Covered: experts with one token, with none and with more than one tile holds,
// chunks of one token, ids that are a view into a full ranking, the same bits in
// every run. The Metal half needs a GPU with matrix units and is skipped
// elsewhere. No model file required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int64_t EMB = 512, FF = 256, EXPERTS = 40, USED = 8;

struct Weights { std::vector<uint8_t> cells; std::vector<float> values; };   // as stored, and unpacked

struct Experts { ggml_type gu, d; Weights gate, up, down; };

Weights make_weights(ggml_type type, int64_t n_in, int64_t n_out, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, 1.0f / std::sqrt(static_cast<float>(n_in)));
    const int64_t rows = n_out * EXPERTS;
    std::vector<float> raw(static_cast<size_t>(n_in * rows));
    for (float& x : raw) x = normal(rng);
    Weights w;
    w.cells.resize(ggml_row_size(type, n_in) * rows);
    w.values.resize(raw.size());
    ggml_quantize_chunk(type, raw.data(), w.cells.data(), 0, rows, n_in, nullptr);
    for (int64_t r = 0; r < rows; ++r)
        ggml_get_type_traits(type)->to_float(w.cells.data() + r * ggml_row_size(type, n_in), &w.values[r * n_in], n_in);
    return w;
}

const Experts& experts() {
    static const Experts e = [] {
        std::mt19937 rng(7);
        Experts x{GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, {}, {}, {}};
        x.gate = make_weights(x.gu, EMB, FF, rng);
        x.up   = make_weights(x.gu, EMB, FF, rng);
        x.down = make_weights(x.d, FF, EMB, rng);
        return x;
    }();
    return e;
}

struct Chunk {
    int64_t n_tokens;
    std::vector<float>   x, weights;
    std::vector<int32_t> ranking;    // [EXPERTS, n_tokens]: every token's experts, the first USED are its choice
};

// The low experts are popular: some get nearly every token, the last ones hardly any.
Chunk make_chunk(int64_t n_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    Chunk c{n_tokens, {}, {}, {}};
    c.x.resize(static_cast<size_t>(EMB * n_tokens));
    for (float& v : c.x) v = 2.0f * normal(rng);
    std::vector<int32_t> order(EXPERTS);
    std::vector<float> liking(EXPERTS);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < EXPERTS; ++e) liking[e] = normal(rng) - 0.12f * static_cast<float>(e);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return liking[a] > liking[b]; });
        c.ranking.insert(c.ranking.end(), order.begin(), order.end());
        float sum = 0;
        for (int64_t u = 0; u < USED; ++u) { c.weights.push_back(std::exp(liking[order[u]])); sum += c.weights.back(); }
        for (int64_t u = 0; u < USED; ++u) c.weights[t * USED + u] /= sum;
    }
    return c;
}

std::vector<float> exact(const Chunk& c) {
    const Experts& w = experts();
    std::vector<float> out(c.x.size());
    std::vector<double> h(FF), sum(EMB);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        std::fill(sum.begin(), sum.end(), 0.0);
        for (int64_t u = 0; u < USED; ++u) {
            const int64_t e = c.ranking[t * EXPERTS + u];
            for (int64_t r = 0; r < FF; ++r) {
                double g = 0, v = 0;
                for (int64_t i = 0; i < EMB; ++i) {
                    g += double(w.gate.values[(e * FF + r) * EMB + i]) * c.x[t * EMB + i];
                    v += double(w.up.values[(e * FF + r) * EMB + i]) * c.x[t * EMB + i];
                }
                h[r] = g / (1.0 + std::exp(-g)) * v;
            }
            for (int64_t r = 0; r < EMB; ++r) {
                double o = 0;
                for (int64_t i = 0; i < FF; ++i) o += w.down.values[(e * EMB + r) * FF + i] * h[i];
                sum[r] += o * c.weights[t * USED + u];
            }
        }
        for (int64_t r = 0; r < EMB; ++r) out[t * EMB + r] = static_cast<float>(sum[r]);
    }
    return out;
}

// The chunk's experts on `be`: ggml_moe_swiglu, or the ops of every other pass.
std::vector<float> run(ggml_backend_t be, const Chunk& c, bool one_visit, bool* supported = nullptr) {
    const Experts& w = experts();
    const int64_t T = c.n_tokens;
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* gate = ggml_new_tensor_3d(ctx, w.gu, EMB, FF, EXPERTS);
    ggml_tensor* up   = ggml_new_tensor_3d(ctx, w.gu, EMB, FF, EXPERTS);
    ggml_tensor* down = ggml_new_tensor_3d(ctx, w.d, FF, EMB, EXPERTS);
    ggml_tensor* x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, EMB, T);
    ggml_tensor* rank = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, EXPERTS, T);
    ggml_tensor* p    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, USED, T);
    ggml_tensor* ids  = ggml_view_2d(ctx, rank, USED, T, rank->nb[1], 0);
    ggml_tensor* out  = nullptr;
    if (one_visit) {
        out = ggml_moe_swiglu(ctx, gate, up, down, x, ids, p);
        if (supported) *supported = ggml_backend_supports_op(be, out);
        if (supported && !*supported) { ggml_free(ctx); return {}; }
    } else {
        ggml_tensor* x3 = ggml_reshape_3d(ctx, x, EMB, 1, T);
        ggml_tensor* h  = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat_id(ctx, gate, x3, ids)), ggml_mul_mat_id(ctx, up, x3, ids));
        ggml_tensor* y  = ggml_mul(ctx, ggml_mul_mat_id(ctx, down, h, ids), ggml_reshape_3d(ctx, p, 1, USED, T));
        for (int64_t u = 0; u < USED; ++u) {
            ggml_tensor* one = ggml_view_2d(ctx, y, EMB, T, y->nb[2], u * y->nb[1]);
            out = out ? ggml_add(ctx, out, one) : one;
        }
    }
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    const std::vector<std::pair<ggml_tensor*, const void*>> fill{
        {gate, w.gate.cells.data()}, {up, w.up.cells.data()}, {down, w.down.cells.data()},
        {x, c.x.data()}, {rank, c.ranking.data()}, {p, c.weights.data()}};
    for (const auto& [t, d] : fill) ggml_backend_tensor_set(t, d, 0, ggml_nbytes(t));
    EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
    std::vector<float> got(c.x.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return got;
}

// The largest relative error of one token's result.
double worst_token(const std::vector<float>& want, const std::vector<float>& got) {
    double worst = 0;
    for (size_t t = 0; t < want.size() / EMB; ++t) {
        double num = 0, den = 0;
        for (size_t i = t * EMB; i < (t + 1) * EMB; ++i) {
            num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
            den += double(want[i]) * want[i];
        }
        const double x = std::sqrt(num / den);
        worst = std::isfinite(x) ? std::max(worst, x) : INFINITY;
    }
    return worst;
}

}  // namespace

TEST(MoeSwiglu, CpuIsTheExactSum) {
    ggml_backend_t be = ggml_backend_cpu_init();
    for (int64_t n : {1, 3, 40}) {
        const Chunk c = make_chunk(n, 11);
        EXPECT_LT(worst_token(exact(c), run(be, c, true)), 1e-5) << n << " tokens";
    }
    ggml_backend_free(be);
}

#ifdef GGML_USE_METAL
TEST(MoeSwiglu, MetalGivesEveryTokenItsOwnExperts) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    bool can = false;
    run(be, make_chunk(1, 1), true, &can);
    if (!can) { ggml_backend_free(be); GTEST_SKIP() << "this GPU has no matrix units"; }
    double worst_visit = 0, worst_ids = 0;
    for (int64_t n : {1, 2, 5, 31, 32, 33, 130, 600}) {
        const Chunk c = make_chunk(n, 13);
        std::vector<int> load(EXPERTS, 0);
        for (int64_t t = 0; t < n; ++t) for (int64_t u = 0; u < USED; ++u) ++load[c.ranking[t * EXPERTS + u]];
        if (n == 600) {   // the cases the tiles are cut for
            EXPECT_GT(*std::max_element(load.begin(), load.end()), 2 * 128);
            EXPECT_LT(*std::min_element(load.begin(), load.end()), 16);
        }
        const std::vector<float> want = exact(c), got = run(be, c, true);
        const double visit = worst_token(want, got), ids = worst_token(want, run(be, c, false));
        EXPECT_LT(visit, 5e-3) << n << " tokens";
        // From 32 tokens on ggml_mul_mat_id takes the matrix units too, with the same F16 numbers. It adds them up in F32,
        // the one visit in F16 (patches/0016): a little more error for a tenth less time.
        if (n >= 32) EXPECT_LT(visit, 1.3 * ids) << n << " tokens";
        EXPECT_EQ(got, run(be, c, true)) << n << " tokens: a second run gave other bits";
        worst_visit = std::max(worst_visit, visit);
        worst_ids   = std::max(worst_ids, ids);
    }
    printf("largest error of a token: %.2e, with ggml_mul_mat_id %.2e\n", worst_visit, worst_ids);
    ggml_backend_free(be);
}
#endif
