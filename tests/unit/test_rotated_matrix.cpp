// test_rotated_matrix.cpp
//
// layers/rotated_matrix and ggml_mul_mat_rot (patches/0018): a matrix product in
// 8-bit whole numbers with both sides rotated by the Hadamard matrix, against
//
//   - the product in double precision, and
//   - the same rounding written out in this file (no rotation), which must lose
//     when a few numbers stick out.
//
// Covered: tokens of 512 and 2,048 numbers, results handed out in parts, stacked
// matrices of different types, chunks that do not fill a tile of 128 tokens, the
// same bits for a token in every chunk length and in every run, a zero token, the
// shared expert of layers/moe. The Metal half needs a GPU with matrix units and is
// skipped elsewhere. No model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../src/layers/moe.h"
#include "../../src/layers/rotated_matrix.h"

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

// Matrices with their values as the type stores them, on a backend.
struct Matrices {
    ggml_context*                   ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_backend_buffer_t           buf = nullptr;
    std::vector<ggml_tensor*>       t;
    std::vector<std::vector<float>> values;

    Matrices(ggml_backend_t backend, int64_t n, const std::vector<std::pair<ggml_type, int64_t>>& what, uint32_t seed) {
        for (const auto& [type, rows] : what) t.push_back(ggml_new_tensor_2d(ctx, type, n, rows));
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (ggml_tensor* m : t) {
            const int64_t rows = m->ne[1];
            std::vector<float> raw(static_cast<size_t>(n * rows));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t k = 0; k < n; ++k)   // rows of different sizes, one column that sticks out
                    raw[r * n + k] = normal(rng) * (0.01f + 0.05f * static_cast<float>(r % 7)) * (k == 77 ? 12.0f : 1.0f);
            if (m->type == GGML_TYPE_F32) {
                ggml_backend_tensor_set(m, raw.data(), 0, ggml_nbytes(m));
                values.push_back(raw);
                continue;
            }
            std::vector<uint8_t> cells(ggml_nbytes(m));
            ggml_quantize_chunk(m->type, raw.data(), cells.data(), 0, rows, n, nullptr);
            ggml_backend_tensor_set(m, cells.data(), 0, cells.size());
            std::vector<float> back(raw.size());
            ggml_get_type_traits(m->type)->to_float(cells.data(), back.data(), n * rows);
            values.push_back(back);
        }
    }
    ~Matrices() { ggml_backend_buffer_free(buf); ggml_free(ctx); }

    RotatedSource source(std::vector<int32_t> parts) const { return {{t.begin(), t.end()}, std::move(parts)}; }
};

// Tokens like the model's: most numbers small, a few that stick out.
std::vector<float> make_tokens(int64_t n, int64_t T, uint32_t seed = 3) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> x;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < n; ++k)
            x.push_back(normal(rng) * (0.1f + static_cast<float>(t % 5)) * (k % 211 == 5 ? 25.0f : 1.0f));
    return x;
}

// The parts one after another, each [rows, T], as the op stores them.
std::vector<float> run(ggml_backend_t backend, const RotatedMatrix& m, const std::vector<float>& x) {
    const int64_t n = m.w->ne[0], T = static_cast<int64_t>(x.size()) / n;
    ggml_context* ctx = ggml_init({32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, T);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    const std::vector<ggml_tensor*> parts = build_rotated_mul_mat(ctx, m, in);
    for (ggml_tensor* p : parts) ggml_build_forward_expand(gf, p);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
    EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    std::vector<float> out;
    for (ggml_tensor* p : parts) {
        EXPECT_TRUE(ggml_is_contiguous(p));
        std::vector<float> v(static_cast<size_t>(ggml_nelements(p)));
        ggml_backend_tensor_get(p, v.data(), 0, ggml_nbytes(p));
        out.insert(out.end(), v.begin(), v.end());
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

// The same product in doubles, laid out in the same parts. With `rounded`: both sides rounded to 8 bits as
// they are, one scale per row and per token.
std::vector<float> product(const Matrices& m, const std::vector<int32_t>& parts, const std::vector<float>& x, bool rounded = false) {
    const int64_t n = m.t[0]->ne[0], T = static_cast<int64_t>(x.size()) / n;
    std::vector<float> w;
    for (const auto& v : m.values) w.insert(w.end(), v.begin(), v.end());
    std::vector<float> y = x;
    if (rounded)
        for (std::vector<float>* a : {&w, &y})
            for (size_t r = 0; r < a->size(); r += n) {
                float largest = 0;
                for (int64_t k = 0; k < n; ++k) largest = std::max(largest, std::fabs((*a)[r + k]));
                for (int64_t k = 0; k < n; ++k) (*a)[r + k] = std::rint((*a)[r + k] / largest * 127.0f) * largest / 127.0f;
            }
    std::vector<float> out;
    int64_t row0 = 0;
    for (const int32_t rows : parts) {
        for (int64_t t = 0; t < T; ++t)
            for (int64_t r = row0; r < row0 + rows; ++r) {
                double s = 0;
                for (int64_t k = 0; k < n; ++k) s += double(w[r * n + k]) * y[t * n + k];
                out.push_back(static_cast<float>(s));
            }
        row0 += rows;
    }
    return out;
}

double error(const std::vector<float>& got, const std::vector<float>& want) {
    EXPECT_EQ(got.size(), want.size());
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        den += double(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

void expect_the_product(ggml_backend_t backend) {
    for (const int64_t n : {int64_t{512}, int64_t{2048}}) {
        // Three matrices of three types; the parts cut the first and join the others.
        const Matrices m(backend, n, {{GGML_TYPE_Q5_K, 192}, {GGML_TYPE_Q8_0, 64}, {GGML_TYPE_F32, 64}}, 9);
        const std::vector<int32_t> parts = {64, 128, 128};
        const RotatedMatrices rotated(backend, {m.source(parts)});
        EXPECT_GE(rotated.bytes(), static_cast<size_t>(n * 320));
        for (const int64_t T : {1, 5, 128, 131}) {
            const std::vector<float> x = make_tokens(n, T);
            const std::vector<float> want = product(m, parts, x);
            const double e = error(run(backend, rotated.at(0), x), want);
            EXPECT_LT(e, 2.0e-2) << n << " numbers, " << T << " tokens";
            EXPECT_LT(2.0 * e, error(product(m, parts, x, true), want)) << "the rotation must pay: " << n << " numbers, " << T << " tokens";
        }
    }
}

}  // namespace

TEST(RotatedMatrix, IsTheProductOnTheCpu) { expect_the_product(cpu().get()); }

TEST(RotatedMatrix, IsTheProductOnMetal) {
    const Backend gpu = metal();
    if (!gpu) GTEST_SKIP() << "no Metal backend";
    const Matrices probe(gpu.get(), 512, {{GGML_TYPE_Q8_0, 64}}, 1);
    if (!rotated_matrix_supported(gpu.get(), probe.source({64}))) GTEST_SKIP() << "no matrix units";
    expect_the_product(gpu.get());
}

// The kernels do what the CPU does; only the order of the additions of the rotation can round a number the other way.
TEST(RotatedMatrix, MetalAgreesWithTheCpu) {
    const Backend gpu = metal(), host = cpu();
    if (!gpu) GTEST_SKIP() << "no Metal backend";
    const Matrices a(gpu.get(), 2048, {{GGML_TYPE_Q5_K, 256}}, 21), b(host.get(), 2048, {{GGML_TYPE_Q5_K, 256}}, 21);
    if (!rotated_matrix_supported(gpu.get(), a.source({256}))) GTEST_SKIP() << "no matrix units";
    const RotatedMatrices ra(gpu.get(), {a.source({128, 128})}), rb(host.get(), {b.source({128, 128})});
    const std::vector<float> x = make_tokens(2048, 150);
    EXPECT_LT(error(run(gpu.get(), ra.at(0), x), run(host.get(), rb.at(0), x)), 5.0e-4);
}

TEST(RotatedMatrix, ATokenHasTheSameBitsInEveryChunk) {
    const Backend gpu = metal();
    if (!gpu) GTEST_SKIP() << "no Metal backend";
    const Matrices m(gpu.get(), 2048, {{GGML_TYPE_Q8_0, 192}}, 5);
    if (!rotated_matrix_supported(gpu.get(), m.source({192}))) GTEST_SKIP() << "no matrix units";
    const RotatedMatrices rotated(gpu.get(), {m.source({192})});
    const std::vector<float> x = make_tokens(2048, 300);
    const std::vector<float> all = run(gpu.get(), rotated.at(0), x);
    EXPECT_EQ(all, run(gpu.get(), rotated.at(0), x)) << "a second run";
    for (const int64_t T : {1, 127, 128, 129, 260}) {
        const std::vector<float> some = run(gpu.get(), rotated.at(0), {x.begin(), x.begin() + T * 2048});
        EXPECT_TRUE(std::equal(some.begin(), some.end(), all.begin())) << T << " tokens";
    }
}

TEST(RotatedMatrix, AZeroTokenGivesZeros) {
    for (const bool on_gpu : {false, true}) {
        const Backend b = on_gpu ? metal() : cpu();
        if (!b) continue;
        const Matrices m(b.get(), 512, {{GGML_TYPE_Q8_0, 64}}, 5);
        if (!rotated_matrix_supported(b.get(), m.source({64}))) continue;
        const RotatedMatrices rotated(b.get(), {m.source({64})});
        for (const float y : run(b.get(), rotated.at(0), std::vector<float>(512 * 3, 0.0f))) EXPECT_EQ(y, 0.0f);
    }
}

TEST(RotatedMatrix, RefusesWhatItCannotKeep) {
    const Backend b = cpu();
    const Matrices odd(b.get(), 96, {{GGML_TYPE_F32, 64}}, 1), good(b.get(), 512, {{GGML_TYPE_Q8_0, 64}}, 1);
    EXPECT_NE(refusal([&] { RotatedMatrices r(b.get(), {odd.source({64})}); }).find("expected a power of two, actual 96"), std::string::npos);
    EXPECT_FALSE(rotated_matrix_supported(b.get(), odd.source({64}))) << "asking is not an error";
    EXPECT_NE(refusal([&] { RotatedMatrices r(b.get(), {good.source({32})}); }).find("sum of 'part_rows' expected 64, actual 32"), std::string::npos);
    EXPECT_NE(refusal([&] { RotatedMatrices r(b.get(), {{{}, {64}}}); }).find("expected at least one, actual none"), std::string::npos);
    EXPECT_NE(refusal([&] { build_rotated_mul_mat(nullptr, RotatedMatrix{}, nullptr); }).find("expected set, actual empty"), std::string::npos);
}

// layers/moe: the shared expert gives (nearly) the same output with its three matrices in whole numbers, and runs three
// ordinary products less.
TEST(RotatedMatrix, SharedExpertOfTheMoeLayer) {
    constexpr int E = 512, F = 512, X = 4, T = 9;
    const Backend b = cpu();
    const Matrices sh(b.get(), E, {{GGML_TYPE_F32, F}, {GGML_TYPE_F32, F}, {GGML_TYPE_F32, E}, {GGML_TYPE_F32, X}, {GGML_TYPE_F32, 1}}, 31);
    ggml_context* w = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    std::vector<ggml_tensor*> ex;
    for (int i = 0; i < 3; ++i) ex.push_back(ggml_new_tensor_3d(w, GGML_TYPE_F32, E, F, X));
    ggml_tensor* in = ggml_new_tensor_2d(w, GGML_TYPE_F32, E, T);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(w, b.get());
    ggml_backend_buffer_clear(buf, 0);   // the routed experts give zeros: only the shared one is compared
    const std::vector<float> x = make_tokens(E, T);
    ggml_backend_tensor_set(in, x.data(), 0, x.size() * sizeof(float));
    const RotatedMatrices rotated(b.get(), {{{sh.t[0], sh.t[1]}, {F, F}}, {{sh.t[2]}, {E}}});

    std::vector<float> got[2];
    int products[2] = {0, 0};
    for (const bool whole : {false, true}) {
        ggml_context* ctx = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_cgraph* gf = ggml_new_graph(ctx);
        MoELayer layer(sh.t[3], ex[0], ex[1], ex[2], sh.t[0], sh.t[1], sh.t[2], ggml_reshape_1d(ctx, sh.t[4], E),
                       MoELayer::Hparams{X, 2, F, /*has_shared_expert=*/true}, RoutingSource::Router, nullptr,
                       whole ? &rotated.at(0) : nullptr, whole ? &rotated.at(1) : nullptr);
        ggml_tensor* out = layer.build(ctx, gf, in, Phase::Prefill, /*il=*/0);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) products[whole] += ggml_graph_node(gf, i)->op == GGML_OP_MUL_MAT;
        ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(ctx, b.get());
        ASSERT_EQ(ggml_backend_graph_compute(b.get(), gf), GGML_STATUS_SUCCESS);
        got[whole].resize(static_cast<size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, got[whole].data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(gb);
        ggml_free(ctx);
    }
    EXPECT_EQ(products[0] - products[1], 3);
    EXPECT_LT(error(got[1], got[0]), 5.0e-2);
    ggml_backend_buffer_free(buf);
    ggml_free(w);
}
