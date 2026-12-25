// test_qsa_attn.cpp
//
// ggml_qsa_attn (patches/0013): the sparse attention of a prompt chunk, in which
// neighbouring tokens read their K/V rows together, against
//
//   - an exact scalar attention over each token's own rows, and
//   - ggml_flash_attn_ext_rows with one row list per token, the op that every
//     other pass uses.
//
// Covered: chunk lengths that do not fill the last group of 4, chunks that start
// inside a block, picks that are not visible (score -inf), two slots in one
// chunk, a pool that nearly fills the threadgroup memory. The Metal half needs a
// GPU with matrix units and is skipped elsewhere. No model file required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int64_t D = 256, H = 16, HKV = 2, KP = 4;   // the shapes the Metal kernel is written for

struct Chunk {
    int64_t n_tokens, n_rows, n_top;
    std::vector<int32_t> row;          // each token's own row
    int64_t n_tail = KP - 1;
    int64_t n_slots = 1;               // a slot is n_rows / n_slots rows

    int64_t n_blocks() const { return n_rows / KP; }
};

struct Data {
    std::vector<float>       q, score, tail_mask;
    std::vector<ggml_fp16_t> k, v;
    std::vector<int32_t>     top, members, tail_rows;
};

// Random numbers and picks. A token sees the blocks its slot has completed; a third of
// the blocks comes first in every token's choice, so neighbours share some of their rows.
Data make_data(const Chunk& c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    Data d;
    d.q.resize(static_cast<size_t>(D * H * c.n_tokens));
    for (float& x : d.q) x = 2.0f * normal(rng);
    for (auto* cells : {&d.k, &d.v}) {
        cells->resize(static_cast<size_t>(D * HKV * c.n_rows));
        for (ggml_fp16_t& x : *cells) x = ggml_fp32_to_fp16(0.5f * normal(rng));
    }
    d.members.resize(static_cast<size_t>(KP * c.n_blocks()));
    std::iota(d.members.begin(), d.members.end(), 0);

    d.score.assign(static_cast<size_t>(c.n_blocks() * c.n_tokens), -INFINITY);
    d.tail_rows.resize(static_cast<size_t>(c.n_tail * c.n_tokens));
    d.tail_mask.assign(static_cast<size_t>(c.n_tail * c.n_tokens), -INFINITY);
    const int64_t slot_rows = c.n_rows / c.n_slots;
    std::vector<int32_t> order(static_cast<size_t>(c.n_blocks()));
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        const int64_t r = c.row[t], first = r / slot_rows * slot_rows / KP, seen = (r % slot_rows + 1) / KP;
        for (int64_t b = first; b < first + seen; ++b) d.score[t * c.n_blocks() + b] = std::fabs(normal(rng));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::stable_sort(order.begin(), order.end(), [](int32_t a, int32_t b) { return (a % 3 == 0) > (b % 3 == 0); });
        d.top.insert(d.top.end(), order.begin(), order.begin() + c.n_top);
        const int64_t own = (r + 1) % KP;
        for (int64_t i = 0; i < c.n_tail; ++i) {
            d.tail_rows[t * c.n_tail + i] = static_cast<int32_t>(i < own ? r - i : r);
            if (i < own) d.tail_mask[t * c.n_tail + i] = 0.0f;
        }
    }
    return d;
}

// A token's rows, from the definition.
std::vector<int32_t> rows_of(const Chunk& c, const Data& d, int64_t t) {
    std::vector<int32_t> rows;
    for (int64_t i = 0; i < c.n_top; ++i) {
        const int32_t b = d.top[t * c.n_top + i];
        if (d.score[t * c.n_blocks() + b] >= 0.0f) for (int64_t r = 0; r < KP; ++r) rows.push_back(static_cast<int32_t>(b * KP + r));
    }
    for (int64_t i = 0; i < (c.row[t] + 1) % KP; ++i) rows.push_back(static_cast<int32_t>(c.row[t] - i));
    return rows;
}

std::vector<float> exact(const Chunk& c, const Data& d) {
    std::vector<float> out(d.q.size(), 0.0f);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        const std::vector<int32_t> rows = rows_of(c, d, t);
        for (int64_t h = 0; h < H; ++h) {
            const float* q = &d.q[(t * H + h) * D];
            std::vector<double> s(rows.size());
            double top = -1e300, sum = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                double x = 0;
                for (int64_t j = 0; j < D; ++j) x += double(q[j]) * ggml_fp16_to_fp32(d.k[(rows[i] * HKV + h * HKV / H) * D + j]);
                top = std::max(top, s[i] = x / std::sqrt(double(D)));
            }
            for (double& x : s) sum += x = std::exp(x - top);
            std::vector<double> o(static_cast<size_t>(D), 0.0);
            for (size_t i = 0; i < rows.size(); ++i)
                for (int64_t j = 0; j < D; ++j) o[j] += s[i] / sum * ggml_fp16_to_fp32(d.v[(rows[i] * HKV + h * HKV / H) * D + j]);
            for (int64_t j = 0; j < D; ++j) out[(t * H + h) * D + j] = static_cast<float>(o[j]);
        }
    }
    return out;
}

ggml_tensor* tensor_of(ggml_context* ctx, ggml_type type, const std::vector<int64_t>& ne) {
    return ggml_new_tensor(ctx, type, static_cast<int>(ne.size()), ne.data());
}

// One attention op over the chunk. own_lists: ggml_flash_attn_ext_rows, else ggml_qsa_attn.
std::vector<float> run(ggml_backend_t be, const Chunk& c, const Data& d, bool own_lists) {
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* q = tensor_of(ctx, GGML_TYPE_F32, {D, H, c.n_tokens});
    ggml_tensor* k = tensor_of(ctx, GGML_TYPE_F16, {D, HKV, c.n_rows});
    ggml_tensor* v = tensor_of(ctx, GGML_TYPE_F16, {D, HKV, c.n_rows});
    std::vector<std::pair<ggml_tensor*, const void*>> fill{{q, d.q.data()}, {k, d.k.data()}, {v, d.v.data()}};
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    ggml_tensor* out = nullptr;
    std::vector<int32_t> lists;
    std::vector<ggml_fp16_t> masks;
    if (own_lists) {
        const int64_t n = (c.n_top * KP + KP - 1 + 255) / 256 * 256;
        lists.assign(static_cast<size_t>(n * c.n_tokens), 0);
        masks.assign(static_cast<size_t>(n * c.n_tokens), ggml_fp32_to_fp16(-INFINITY));
        for (int64_t t = 0; t < c.n_tokens; ++t) {
            const std::vector<int32_t> rows = rows_of(c, d, t);
            std::copy(rows.begin(), rows.end(), lists.begin() + t * n);
            std::fill_n(masks.begin() + t * n, rows.size(), ggml_fp32_to_fp16(0.0f));
        }
        ggml_tensor* l = tensor_of(ctx, GGML_TYPE_I32, {n, c.n_tokens});
        ggml_tensor* m = tensor_of(ctx, GGML_TYPE_F16, {n, 1, 1, c.n_tokens});
        fill.push_back({l, lists.data()});
        fill.push_back({m, masks.data()});
        out = ggml_flash_attn_ext_rows(ctx, ggml_reshape_4d(ctx, q, D, 1, H, c.n_tokens), ggml_permute(ctx, k, 0, 2, 1, 3),
                                       ggml_permute(ctx, v, 0, 2, 1, 3), m, l, scale, 0.0f, 0.0f);
    } else {
        ggml_tensor* top     = tensor_of(ctx, GGML_TYPE_I32, {c.n_top, c.n_tokens});
        ggml_tensor* score   = tensor_of(ctx, GGML_TYPE_F32, {c.n_blocks(), c.n_tokens});
        ggml_tensor* members = tensor_of(ctx, GGML_TYPE_I32, {KP, c.n_blocks()});
        ggml_tensor* tr      = tensor_of(ctx, GGML_TYPE_I32, {c.n_tail, c.n_tokens});
        ggml_tensor* tm      = tensor_of(ctx, GGML_TYPE_F32, {c.n_tail, c.n_tokens});
        fill.push_back({top, d.top.data()});
        fill.push_back({score, d.score.data()});
        fill.push_back({members, d.members.data()});
        fill.push_back({tr, d.tail_rows.data()});
        fill.push_back({tm, d.tail_mask.data()});
        out = ggml_qsa_attn(ctx, q, k, v, top, score, members, tr, tm, scale);
        EXPECT_TRUE(ggml_backend_supports_op(be, out));
    }
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    for (const auto& [t, p] : fill) ggml_backend_tensor_set(t, p, 0, ggml_nbytes(t));
    EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
    std::vector<float> got(d.q.size());
    ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return got;
}

// The largest relative error of one token's result.
double worst_token(const std::vector<float>& want, const std::vector<float>& got, int64_t n_tokens) {
    double worst = 0;
    for (int64_t t = 0; t < n_tokens; ++t) {
        double num = 0, den = 0;
        for (int64_t i = t * D * H; i < (t + 1) * D * H; ++i) {
            const double e = double(got[i]) - want[i];
            num += e * e;
            den += double(want[i]) * want[i];
        }
        const double x = std::sqrt(num / den);
        worst = std::isfinite(x) ? std::max(worst, x) : INFINITY;
    }
    return worst;
}

std::vector<int32_t> run_of_rows(int64_t first, int64_t n) {
    std::vector<int32_t> r(static_cast<size_t>(n));
    std::iota(r.begin(), r.end(), static_cast<int32_t>(first));
    return r;
}

struct Case { const char* what; Chunk c; };

std::vector<Case> cases() {
    std::vector<Case> out;
    for (int64_t n : {1, 2, 3, 4, 5, 7, 32, 33, 130}) out.push_back({"starts with a block", {n, 1024, 64, run_of_rows(512, n)}});
    for (int64_t first : {513, 514, 515}) out.push_back({"starts inside a block", {37, 1024, 64, run_of_rows(first, 37)}});
    out.push_back({"start of a conversation", {40, 256, 64, run_of_rows(0, 40)}});
    out.push_back({"padded tail input", {33, 1024, 64, run_of_rows(601, 33), 256}});
    std::vector<int32_t> two = run_of_rows(301, 17);
    const std::vector<int32_t> second = run_of_rows(512 + 402, 18);
    two.insert(two.end(), second.begin(), second.end());
    out.push_back({"two slots", {35, 1024, 64, two, KP - 1, 2}});
    return out;
}

}  // namespace

TEST(QsaAttn, CpuIsTheExactAttention) {
    ggml_backend_t be = ggml_backend_cpu_init();
    for (const Case& x : cases()) {
        const Data d = make_data(x.c, 3);
        EXPECT_LT(worst_token(exact(x.c, d), run(be, x.c, d, false), x.c.n_tokens), 1e-5) << x.what << ", " << x.c.n_tokens << " tokens";
    }
    ggml_backend_free(be);
}

#ifdef GGML_USE_METAL
namespace {

bool metal_can(ggml_backend_t be, int64_t n_blocks) {
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* kv = tensor_of(ctx, GGML_TYPE_F16, {D, HKV, KP * n_blocks});
    ggml_tensor* op = ggml_qsa_attn(ctx, tensor_of(ctx, GGML_TYPE_F32, {D, H, 4}), kv, kv, tensor_of(ctx, GGML_TYPE_I32, {4, 4}),
                                    tensor_of(ctx, GGML_TYPE_F32, {n_blocks, 4}), tensor_of(ctx, GGML_TYPE_I32, {KP, n_blocks}),
                                    tensor_of(ctx, GGML_TYPE_I32, {3, 4}), tensor_of(ctx, GGML_TYPE_F32, {3, 4}), 1.0f);
    const bool ok = ggml_backend_supports_op(be, op);
    ggml_free(ctx);
    return ok;
}

}  // namespace

TEST(QsaAttn, MetalReadsTheRowsOfEveryToken) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    if (!metal_can(be, 64)) { ggml_backend_free(be); GTEST_SKIP() << "this GPU has no matrix units"; }
    double worst_shared = 0, worst_own = 0;
    for (const Case& x : cases()) {
        const Data d = make_data(x.c, 5);
        const std::vector<float> want = exact(x.c, d);
        const double shared = worst_token(want, run(be, x.c, d, false), x.c.n_tokens);
        const double own    = worst_token(want, run(be, x.c, d, true), x.c.n_tokens);
        EXPECT_LT(shared, 1.5e-3) << x.what << ", " << x.c.n_tokens << " tokens from row " << x.c.row[0];
        EXPECT_LT(own, 1.5e-3) << x.what << " (one list per token)";
        worst_shared = std::max(worst_shared, shared);
        worst_own    = std::max(worst_own, own);
    }
    printf("largest error of a token: %.2e, with one list per token %.2e\n", worst_shared, worst_own);
    ggml_backend_free(be);
}

// A context of 128 K tokens needs 16 KB of marks, 192 K (the recipe's ceiling) 24 KB. Beyond the 32 KB a threadgroup has, the op is refused, never run wrong.
TEST(QsaAttn, MetalPoolSizes) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    if (!metal_can(be, 64)) { ggml_backend_free(be); GTEST_SKIP() << "this GPU has no matrix units"; }
    EXPECT_TRUE(metal_can(be, 32768));
    EXPECT_TRUE(metal_can(be, 49152));
    EXPECT_FALSE(metal_can(be, 65536));
    for (const int rows : {131072, 196608}) {
        const Chunk c{14, rows, 512, run_of_rows(rows - 14, 14)};
        const Data d = make_data(c, 9);
        EXPECT_LT(worst_token(exact(c, d), run(be, c, d, false), c.n_tokens), 1.5e-3) << rows << " rows";
    }
    ggml_backend_free(be);
}
#endif
