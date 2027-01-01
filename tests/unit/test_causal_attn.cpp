// test_causal_attn.cpp
//
// ggml_causal_attn (patches/0021) and build_causal_attention (layers/attention):
// attention by the rule "row s of token r when s <= r and s > r - window", without
// a mask. Against
//
//   - ggml_flash_attn_ext on the CPU with that rule written into a mask, and
//   - on the GPU, the CPU half of the op.
//
// Tokens that are alternatives to each other (patches/0024): random trees against the same mask.
// Covered: few tokens (steps of 64 rows, slices) and many (steps of 128), a history
// that fills its last step and one that does not, windows shorter and longer than the
// history, 1 to 16 query heads per K/V head, rows behind the history (never read), a
// slot in the middle of a cache, refusals. The Metal half needs a GPU with matrix
// units and is skipped elsewhere. No model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../../src/layers/attention.h"
#include "../../src/state/kv_cache_simple.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int D = 128;

using Backend = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;

Backend cpu() {
    Backend b(ggml_backend_cpu_init(), ggml_backend_free);
    ggml_backend_cpu_set_n_threads(b.get(), static_cast<int>(std::max(1u, std::thread::hardware_concurrency() / 2)));
    return b;
}

// Null without a GPU that has matrix units.
Backend metal() {
#ifdef GGML_USE_METAL
    Backend b(ggml_backend_metal_init(), ggml_backend_free);
    if (b && causal_attention_supported(b.get(), D, 32, 2, GGML_TYPE_F16)) return b;
#endif
    return Backend(nullptr, ggml_backend_free);
}

struct Shape {
    int rows, tokens, heads, kv_heads, window;
    std::string str() const {
        return std::to_string(rows) + " rows, " + std::to_string(tokens) + " tokens, " + std::to_string(heads) + "/" +
               std::to_string(kv_heads) + " heads, window " + std::to_string(window);
    }
};

struct Data { std::vector<float> q; std::vector<ggml_fp16_t> k, v; };

// Queries that find some rows far better than others: the largest score moves on the way.
Data make(const Shape& s, uint32_t seed = 5) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    Data d;
    for (int i = 0; i < s.tokens * s.heads * D; ++i) d.q.push_back(normal(rng) * 1.5f);
    for (int i = 0; i < s.rows * s.kv_heads * D; ++i) {
        const int row = i / (s.kv_heads * D);
        d.k.push_back(ggml_fp32_to_fp16(normal(rng) * (row % 37 == 5 ? 3.0f : 0.8f)));
        d.v.push_back(ggml_fp32_to_fp16(normal(rng) + 0.3f));
    }
    return d;
}

enum class How { Rule, Mask };

// The K/V rows lie in a cache with `behind` more rows, all NaN.
// `branches`: per token the tokens of the pass it sees, null = a row.
std::vector<float> run(ggml_backend_t backend, const Shape& s, const Data& d, How how, int behind = 0, const std::vector<uint16_t>* branches = nullptr) {
    ggml_context* ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, s.heads, s.tokens);
    ggml_tensor* cache[2];
    for (ggml_tensor*& c : cache) c = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, s.kv_heads, s.rows + behind);
    ggml_tensor* rows[2];
    for (int i = 0; i < 2; ++i) rows[i] = ggml_view_3d(ctx, cache[i], D, s.kv_heads, s.rows, cache[i]->nb[1], cache[i]->nb[2], 0);
    ggml_tensor* mask = nullptr;
    ggml_tensor* out = nullptr;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (how == How::Rule) {
        out = ggml_causal_attn(ctx, q, rows[0], rows[1], scale, s.window);
        if (branches) ggml_causal_attn_set_branches(out, branches->data());
    } else {
        mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.rows, s.tokens);
        out  = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, rows[0], 0, 2, 1, 3),
                                   ggml_permute(ctx, rows[1], 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);
    }
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(q, d.q.data(), 0, ggml_nbytes(q));
    const std::vector<ggml_fp16_t> nothing(static_cast<size_t>(behind) * s.kv_heads * D, ggml_fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()));
    for (int i = 0; i < 2; ++i) {
        const auto& from = i == 0 ? d.k : d.v;
        ggml_backend_tensor_set(cache[i], from.data(), 0, from.size() * sizeof(ggml_fp16_t));
        if (behind) ggml_backend_tensor_set(cache[i], nothing.data(), from.size() * sizeof(ggml_fp16_t), nothing.size() * sizeof(ggml_fp16_t));
    }
    if (mask) {
        std::vector<ggml_fp16_t> m;
        for (int t = 0; t < s.tokens; ++t)
            for (int r = 0; r < s.rows; ++r) {
                const int past = s.rows - s.tokens;
                const bool seen  = r < past || (branches ? (((*branches)[t] >> (r - past)) & 1) != 0 : r <= past + t);
                const int  place = past + (branches ? __builtin_popcount((*branches)[t]) - 1 : t);   // in the token's own branch
                m.push_back(ggml_fp32_to_fp16(seen && (s.window == 0 || r > place - s.window) ? 0.0f : -INFINITY));
            }
        ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
    }
    EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    std::vector<float> got(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return got;
}

// The worst token's error: a token that reads a wrong row must not drown among good ones.
double error(const std::vector<float>& got, const std::vector<float>& want, int tokens) {
    EXPECT_EQ(got.size(), want.size());
    const size_t n = want.size() / static_cast<size_t>(tokens);
    double worst = 0;
    for (int t = 0; t < tokens; ++t) {
        double num = 0, den = 0;
        for (size_t i = t * n; i < (t + 1) * n; ++i) {
            num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
            den += double(want[i]) * want[i];
        }
        const double e = std::sqrt(num / den);
        worst = e > worst || std::isnan(e) ? e : worst;
        if (std::isnan(worst)) break;
    }
    return worst;
}

const std::vector<Shape> kShapes = {
    {128, 1, 32, 2, 0},     {129, 8, 32, 2, 0},     {700, 8, 32, 2, 100},   {700, 8, 32, 2, 5000},
    {1000, 64, 32, 2, 0},   {1000, 65, 32, 2, 0},   {513, 200, 32, 2, 64},  {600, 300, 32, 2, 0},
    {640, 513, 32, 2, 200}, {300, 300, 32, 2, 0},   {300, 300, 32, 2, 17},  {450, 9, 16, 2, 60},
    {300, 300, 32, 2, 18},   // a step ends between the windows of a tile's tokens
    {450, 131, 8, 4, 0},    {260, 70, 4, 4, 33},
};

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

}  // namespace

TEST(CausalAttn, TheRuleIsTheMaskOnTheCpu) {
    const Backend b = cpu();
    for (const Shape& s : kShapes) {
        const Data d = make(s);
        EXPECT_LT(error(run(b.get(), s, d, How::Rule), run(b.get(), s, d, How::Mask), s.tokens), 2.0e-3) << s.str();
    }
}

TEST(CausalAttn, MetalAgreesWithTheCpu) {
    const Backend gpu = metal(), host = cpu();
    if (!gpu) GTEST_SKIP() << "no GPU with matrix units";
    for (const Shape& s : kShapes) {
        const Data d = make(s);
        EXPECT_LT(error(run(gpu.get(), s, d, How::Rule), run(host.get(), s, d, How::Rule), s.tokens), 6.0e-3) << s.str();
    }
}

namespace {

// Each token follows one before it, drawn at random; `row`: the one right before it.
std::vector<uint16_t> branches_of(int tokens, std::mt19937& rng, bool row = false) {
    std::vector<uint16_t> out;
    for (int t = 0; t < tokens; ++t) {
        const int parent = row ? t - 1 : static_cast<int>(rng() % static_cast<uint32_t>(std::max(t, 1)));
        out.push_back(static_cast<uint16_t>((t ? out[static_cast<size_t>(parent)] : 0) | (1u << t)));
    }
    return out;
}

// The rows of the pass say something 30 times as loud: whoever sees one it must not see is far off, in a long history too.
Data loud(const Shape& s, uint32_t seed = 5) {
    Data d = make(s, seed);
    for (size_t i = static_cast<size_t>(s.rows - s.tokens) * s.kv_heads * D; i < d.v.size(); ++i)
        d.v[i] = ggml_fp32_to_fp16(30.0f * ggml_fp16_to_fp32(d.v[i]));
    return d;
}

// Windows that end inside the pass, before it and never; histories that fill their last step and do not.
const std::vector<Shape> kBranchShapes = {
    {128, 2, 32, 2, 0},  {129, 7, 32, 2, 0},  {200, 16, 32, 2, 0},   {512, 12, 32, 2, 130}, {700, 8, 32, 2, 100},
    {705, 16, 32, 2, 9}, {1000, 5, 32, 2, 0}, {2047, 16, 32, 2, 512}, {450, 9, 16, 2, 60},   {450, 13, 8, 4, 5},
};

}  // namespace

TEST(CausalAttn, AlternativesDoNotSeeEachOtherOnTheCpu) {
    const Backend b = cpu();
    std::mt19937 rng(3);
    for (const Shape& s : kBranchShapes) {
        const Data d = loud(s);
        const auto tree = branches_of(s.tokens, rng);
        const auto got = run(b.get(), s, d, How::Rule, 0, &tree);
        EXPECT_LT(error(got, run(b.get(), s, d, How::Mask, 0, &tree), s.tokens), 2.0e-3) << s.str();
        if (s.tokens > 4) EXPECT_GT(error(got, run(b.get(), s, d, How::Rule), s.tokens), 5.0e-2) << "a row sees more: " << s.str();
    }
}

TEST(CausalAttn, AlternativesOnMetal) {
    const Backend gpu = metal(), host = cpu();
    if (!gpu) GTEST_SKIP() << "no GPU with matrix units";
    std::mt19937 rng(4);
    for (const Shape& s : kBranchShapes)
        for (int turn = 0; turn < 3; ++turn) {
            const Data d = loud(s, 5 + turn);
            const auto tree = branches_of(s.tokens, rng), row = branches_of(s.tokens, rng, /*row=*/true);
            EXPECT_LT(error(run(gpu.get(), s, d, How::Rule, 0, &tree), run(host.get(), s, d, How::Rule, 0, &tree), s.tokens), 6.0e-3) << s.str();
            EXPECT_EQ(run(gpu.get(), s, d, How::Rule, 0, &row), run(gpu.get(), s, d, How::Rule)) << "a row written as branches: " << s.str();
        }
}

TEST(CausalAttn, NeverReadsBehindTheHistory) {
    const Backend gpu = metal(), host = cpu();
    for (const Backend* b : {&host, &gpu}) {
        if (!*b) continue;
        for (const Shape& s : {Shape{129, 8, 32, 2, 0}, Shape{700, 300, 32, 2, 100}}) {
            const Data d = make(s);
            EXPECT_EQ(run(b->get(), s, d, How::Rule, /*behind=*/200), run(b->get(), s, d, How::Rule)) << s.str();
        }
    }
}

TEST(CausalAttn, SupportedAsksForTheShape) {
    const Backend gpu = metal();
    if (!gpu) GTEST_SKIP() << "no GPU with matrix units";
    EXPECT_TRUE(causal_attention_supported(gpu.get(), 128, 64, 8, GGML_TYPE_F16)) << "Qwen3-32B's heads";
    EXPECT_FALSE(causal_attention_supported(gpu.get(), 256, 8, 1, GGML_TYPE_F16)) << "heads of 256 (Gemma)";
    EXPECT_FALSE(causal_attention_supported(gpu.get(), 128, 36, 3, GGML_TYPE_F16)) << "12 heads do not divide a tile";
    EXPECT_FALSE(causal_attention_supported(gpu.get(), 128, 32, 2, GGML_TYPE_F32));
    EXPECT_FALSE(causal_attention_supported(nullptr, 128, 32, 2, GGML_TYPE_F16));
}

// The builder writes this pass's rows into the slot and reads the slot's own history: the numbers of build_attention.
TEST(CausalAttn, TheBuilderIsBuildAttentionWithAMask) {
    constexpr int H = 8, KV = 2, kPast = 150, T = 20, kWindow = 40, kSlot = 1;
    const Backend b = cpu();
    const Shape s{kPast + T, T, H, KV, kWindow};
    const Data past = make({kPast, 1, H, KV, 0}, 7);
    const Shape pass{T, T, H, KV, 0};
    const Data now = make(pass, 8);
    std::vector<float> got[2], cells[2];
    for (const bool rule : {false, true}) {
        simple_kv_cache cache(1, 256, 2, D * KV, D * KV, GGML_TYPE_F16, GGML_TYPE_F16, b.get());
        ggml_backend_tensor_set(cache.get_k_cache_tensor(0), past.k.data(), kSlot * cache.get_k_cache_tensor(0)->nb[2], past.k.size() * 2);
        ggml_backend_tensor_set(cache.get_v_cache_tensor(0), past.v.data(), kSlot * cache.get_v_cache_tensor(0)->nb[2], past.v.size() * 2);
        cache.set_pos(kPast, kSlot);
        ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_tensor* q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
        ggml_tensor* k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KV, T);
        ggml_tensor* v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KV, T);
        ggml_tensor* mask = rule ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.rows, T);
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        ggml_tensor* out = rule
            ? build_causal_attention(ctx, gf, &cache, q, k, v, scale, kWindow, 0, kSlot, 0)
            : build_attention(ctx, gf, &cache, q, k, v, 0, scale, T, kSlot, 0, D, D, KV, 0.0f, true, mask);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b.get());
        ggml_backend_tensor_set(q, now.q.data(), 0, ggml_nbytes(q));
        std::vector<float> kv(now.k.size());
        ggml_fp16_to_fp32_row(now.k.data(), kv.data(), static_cast<int64_t>(kv.size()));
        ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
        ggml_fp16_to_fp32_row(now.v.data(), kv.data(), static_cast<int64_t>(kv.size()));
        ggml_backend_tensor_set(v, kv.data(), 0, ggml_nbytes(v));
        if (mask) {
            std::vector<ggml_fp16_t> m;
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < s.rows; ++r)
                    m.push_back(ggml_fp32_to_fp16(r <= kPast + t && r > kPast + t - kWindow ? 0.0f : -INFINITY));
            ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }
        ASSERT_EQ(ggml_backend_graph_compute(b.get(), gf), GGML_STATUS_SUCCESS);
        EXPECT_EQ(out->ne[0], D * H);
        EXPECT_EQ(out->ne[1], T);
        got[rule].resize(static_cast<size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, got[rule].data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    EXPECT_LT(error(got[1], got[0], T), 2.0e-3);

    simple_kv_cache empty(1, 256, 1, D * KV, D * KV, GGML_TYPE_F16, GGML_TYPE_F16, b.get());
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* few = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, KV, 100);
    EXPECT_NE(refusal([&] { build_causal_attention(ctx, nullptr, &empty, few, few, few, 1.0f, 0, 0, 0, 3); })
                  .find("layer 3 rows of the slot after this pass: expected at least 128, got: 100"), std::string::npos);
    ggml_free(ctx);
}
