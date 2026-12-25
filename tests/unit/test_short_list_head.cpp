// test_short_list_head.cpp
//
// layers/short_list_head and ggml_mul_mat_rows (patches/0019): the scores of listed words are the whole
// product's, the words are those with the best rough scores and margins, and a small copy that sees everything
// picks the best words. CPU against doubles, Metal against the CPU. No model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "../../src/layers/short_list_head.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

using Backend = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;

Backend cpu() { return Backend(ggml_backend_cpu_init(), ggml_backend_free); }
Backend metal() {
#ifdef GGML_USE_METAL
    return Backend(ggml_backend_metal_init(), ggml_backend_free);
#else
    return Backend(nullptr, ggml_backend_free);
#endif
}

std::vector<float> normal_numbers(size_t n, uint32_t seed, float size = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, size);
    std::vector<float> v(n);
    for (float& x : v) x = normal(rng);
    return v;
}

// A graph on one backend: tensors with values, then run.
struct Bench {
    ggml_backend_t backend;
    ggml_context*  ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    std::vector<std::pair<ggml_tensor*, std::vector<uint8_t>>> values;
    ggml_backend_buffer_t buf = nullptr;

    explicit Bench(ggml_backend_t be) : backend(be) {}
    ~Bench() {
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_tensor* put(ggml_type type, int64_t n, int64_t m, const std::vector<float>& v) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, type, n, m);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        if (type == GGML_TYPE_F32) std::memcpy(raw.data(), v.data(), raw.size());
        else ggml_quantize_chunk(type, v.data(), raw.data(), 0, m, n, nullptr);
        values.push_back({t, std::move(raw)});
        return t;
    }
    ggml_tensor* put(const std::vector<int32_t>& v, int64_t n, int64_t m) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, m);
        std::vector<uint8_t> raw(ggml_nbytes(t));
        std::memcpy(raw.data(), v.data(), raw.size());
        values.push_back({t, std::move(raw)});
        return t;
    }
    void run(const std::vector<ggml_tensor*>& outputs) {
        ggml_cgraph* gf = ggml_new_graph(ctx);
        for (ggml_tensor* t : outputs) ggml_build_forward_expand(gf, t);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        for (const auto& [t, raw] : values) ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
        ASSERT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    }
    template <class T> std::vector<T> read(ggml_tensor* t) {
        std::vector<T> v(static_cast<size_t>(ggml_nelements(t)));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        return v;
    }
};

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

// Rows of a Q6_K matrix, any order, some of them twice, against the whole product in doubles.
void expect_the_listed_scores(ggml_backend_t backend) {
    constexpr int64_t kRows = 700;
    for (const int64_t n : {int64_t{256}, int64_t{2048}, int64_t{4096}})
        for (const int64_t L : {1, 63, 64, 200})
            for (const int64_t T : {1, 3, 8}) {
                const std::vector<float> w = normal_numbers(static_cast<size_t>(n * kRows), 3, 0.02f), x = normal_numbers(static_cast<size_t>(n * T), 4);
                std::mt19937 rng(static_cast<uint32_t>(L * 10 + T));
                std::vector<int32_t> rows;
                for (int64_t i = 0; i < L * T; ++i) rows.push_back(static_cast<int32_t>(rng() % kRows));
                Bench b(backend);
                ggml_tensor* a = b.put(GGML_TYPE_Q6_K, n, kRows, w);
                ggml_tensor* out = ggml_mul_mat_rows(b.ctx, a, b.put(GGML_TYPE_F32, n, T, x), b.put(rows, L, T));
                ASSERT_TRUE(ggml_backend_supports_op(backend, out));
                b.run({out});
                std::vector<float> stored(w.size());
                ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(b.values[0].second.data(), stored.data(), n * kRows);
                const std::vector<float> got = b.read<float>(out);
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t i = 0; i < L; ++i) {
                        double want = 0, size = 0;
                        for (int64_t k = 0; k < n; ++k) {
                            const double p = static_cast<double>(stored[rows[t * L + i] * n + k]) * x[t * n + k];
                            want += p;
                            size += std::fabs(p);
                        }
                        ASSERT_NEAR(got[t * L + i], want, 1e-6 * size) << n << " numbers, list " << L << ", token " << t << ", place " << i;
                    }
            }
}

struct Picked { std::vector<int32_t> ids; std::vector<float> rough, scores, all, margin; };

// A head whose small copy keeps `directions` numbers of each word: the first ones. The matrix is Q6_K where that has a
// kernel; on the CPU F32, because ggml's own product there rounds the tokens to 8 bits for a packed matrix.
Picked pick(ggml_backend_t backend, ggml_type type, int64_t directions, bool margins) {
    constexpr int64_t n = 256, V = 3000, T = 3;
    const std::vector<float> w = normal_numbers(static_cast<size_t>(n * V), 5), x = normal_numbers(static_cast<size_t>(n * T), 6);
    std::vector<float> down(static_cast<size_t>(n * directions)), rough(static_cast<size_t>(directions * V)), margin(static_cast<size_t>(V));
    for (int64_t k = 0; k < directions; ++k) down[k * n + k] = 1.0f;
    for (int64_t r = 0; r < V; ++r)
        for (int64_t k = 0; k < directions; ++k) rough[r * directions + k] = w[r * n + k];
    if (margins) margin[17] = 1000.0f;   // a word that must always be looked at
    Bench b(backend);
    ShortListHead h;
    h.down = b.put(GGML_TYPE_F32, n, directions, down);
    h.rough = b.put(GGML_TYPE_F32, directions, V, rough);
    h.margin = b.put(GGML_TYPE_F32, V, 1, margin);
    h.n_list = 100;
    ggml_tensor* output = b.put(type, n, V, w);
    ggml_tensor* cur = b.put(GGML_TYPE_F32, n, T, x);
    const ShortListScores s = build_short_list_head(b.ctx, h, output, cur);
    ggml_tensor* all = ggml_mul_mat(b.ctx, output, cur);
    b.run({s.ids, s.rough, s.scores, all});
    return {b.read<int32_t>(s.ids), b.read<float>(s.rough), b.read<float>(s.scores), b.read<float>(all), margin};
}

void expect_the_best_words(ggml_backend_t backend, ggml_type type) {
    const Picked p = pick(backend, type, 256, false);
    for (int t = 0; t < 3; ++t) {
        const float* all = &p.all[static_cast<size_t>(t) * 3000];
        std::vector<int32_t> order(3000);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return all[a] > all[b]; });
        const std::set<int32_t> listed(p.ids.begin() + t * 100, p.ids.begin() + (t + 1) * 100);
        EXPECT_EQ(listed.size(), 100u) << "no word twice";
        for (int i = 0; i < 60; ++i) EXPECT_TRUE(listed.count(order[i])) << "token " << t << ": the word of rank " << i + 1;
        for (int i = 0; i < 100; ++i) {
            EXPECT_NEAR(p.scores[t * 100 + i], all[p.ids[t * 100 + i]], 2e-4);
            EXPECT_NEAR(p.rough[t * 100 + i], p.scores[t * 100 + i], 1.5) << "a copy with every direction is off by the 6-bit rounding only (scores are about 16)";
        }
    }
    const Picked m = pick(backend, type, 32, true);
    for (int t = 0; t < 3; ++t)
        EXPECT_TRUE(std::count(m.ids.begin() + t * 100, m.ids.begin() + (t + 1) * 100, 17)) << "the margin brings a word in, token " << t;
}

}  // namespace

TEST(ShortListHead, ListedScoresAreTheProductOnTheCpu) { expect_the_listed_scores(cpu().get()); }
TEST(ShortListHead, ListedScoresAreTheProductOnMetal) {
    const Backend be = metal();
    if (!be) GTEST_SKIP() << "no Metal";
    expect_the_listed_scores(be.get());
}
TEST(ShortListHead, PicksTheBestWordsOnTheCpu) { expect_the_best_words(cpu().get(), GGML_TYPE_F32); }
TEST(ShortListHead, PicksTheBestWordsOnMetal) {
    const Backend be = metal();
    if (!be) GTEST_SKIP() << "no Metal";
    expect_the_best_words(be.get(), GGML_TYPE_Q6_K);
}

TEST(ShortListHead, RefusesTensorsThatDoNotFit) {
    ggml_context* ctx = ggml_init({32 * ggml_tensor_overhead(), nullptr, true});
    const auto t = [&](int64_t n, int64_t m) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, m); };
    ggml_tensor *output = t(256, 1000), *cur = t(256, 2);
    const ShortListHead good{t(256, 64), t(64, 1000), t(1000, 1), 50};
    const auto refused = [&](ShortListHead h) { return refusal([&] { build_short_list_head(ctx, h, output, cur); }); };
    EXPECT_EQ(refused(good), "");
    ShortListHead h = good;
    h.rough = nullptr;
    EXPECT_NE(refused(h).find("slot 'head'"), std::string::npos);
    h = good;
    h.down = t(128, 64);
    EXPECT_NE(refused(h).find("slot 'down' expected 256"), std::string::npos);
    h = good;
    h.rough = t(64, 999);
    EXPECT_NE(refused(h).find("slot 'rough' expected 64 x 1000, actual 64 x 999"), std::string::npos);
    h = good;
    h.margin = t(999, 1);
    EXPECT_NE(refused(h).find("slot 'margin'"), std::string::npos);
    h.margin = nullptr;
    EXPECT_EQ(refused(h), "") << "without margins the rough scores alone pick the words";
    h = good;
    h.n_list = 1001;
    EXPECT_NE(refused(h).find("slot 'n_list' expected 1 to 1000, actual 1001"), std::string::npos);
    ggml_free(ctx);
}

TEST(ShortListHead, IsSupportedWhereTheKernelIs) {
    ggml_context* ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor *q6 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2048, 1000), *q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 1000);
    EXPECT_FALSE(short_list_supported(nullptr, q6));
    if (const Backend be = metal()) {
        EXPECT_TRUE(short_list_supported(be.get(), q6));
        EXPECT_FALSE(short_list_supported(be.get(), q4)) << "only Q6_K has a kernel; the scheduler would move it to the CPU";
    }
    ggml_free(ctx);
}
