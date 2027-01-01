// test_mul_mat_few.cpp
//
// A Q4_1 matrix times 2 to 16 tokens on the matrix units (patches/0023): against sums in double
// precision, for every number of tokens and for shapes the kernel takes and shapes it must leave
// to ggml's own kernels. Muse writes with it (docs/architecture.md, §1). No model file.
// The kernel needs a GPU with matrix units; elsewhere the same products run on ggml's kernels.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../src/layers/attention.h"

#include "ggml.h"
#include "ggml-backend.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

using Backend = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;

Backend metal() {
#ifdef GGML_USE_METAL
    return Backend(ggml_backend_metal_init(), ggml_backend_free);
#else
    return Backend(nullptr, ggml_backend_free);
#endif
}

bool has_kernel(ggml_backend_t b) {
#ifdef GGML_USE_METAL
    return b && ggml_backend_metal_has_mul_mat_few(b);
#else
    (void) b;
    return false;
#endif
}

struct Shape { int cols, rows; };

struct Matrix {
    Shape s;
    std::vector<uint8_t> q4_1;
    std::vector<float>   values;   // what the Q4_1 bytes mean
};

Matrix make_matrix(Shape s, uint32_t seed = 3) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> w(static_cast<size_t>(s.cols) * s.rows);
    for (float& v : w) v = normal(rng) * 0.02f;
    Matrix m{s, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q4_1, s.cols) * s.rows), std::vector<float>(w.size())};
    ggml_quantize_chunk(GGML_TYPE_Q4_1, w.data(), m.q4_1.data(), 0, s.rows, s.cols, nullptr);
    ggml_get_type_traits(GGML_TYPE_Q4_1)->to_float(m.q4_1.data(), m.values.data(), static_cast<int64_t>(w.size()));
    return m;
}

// Every token has its own size: a token that ends up in another one's row is far off.
std::vector<float> make_tokens(int cols, int n, uint32_t seed = 9) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> x(static_cast<size_t>(cols) * n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * static_cast<float>(1 + i / cols);
    return x;
}

constexpr float kGuard = 12345.0f;

// The product on the GPU. `skip` floats lie in front of the tokens; numbers in front of and behind the result must stay.
std::vector<float> product(ggml_backend_t b, const Matrix& m, const std::vector<float>& x, int skip = 0) {
    const int n = static_cast<int>(x.size()) / m.s.cols;
    std::unique_ptr<ggml_context, void (*)(ggml_context*)> ctx(ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}), ggml_free);
    ggml_tensor* w      = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_1, m.s.cols, m.s.rows);
    ggml_tensor* all    = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, static_cast<int64_t>(x.size()) + skip);
    ggml_tensor* tokens = ggml_view_2d(ctx.get(), all, m.s.cols, n, m.s.cols * sizeof(float), skip * sizeof(float));
    ggml_tensor* before = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    ggml_tensor* y      = ggml_mul_mat(ctx.get(), w, tokens);
    ggml_tensor* behind = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64);
    std::unique_ptr<ggml_backend_buffer, void (*)(ggml_backend_buffer_t)> buf(ggml_backend_alloc_ctx_tensors(ctx.get(), b), ggml_backend_buffer_free);
    const std::vector<float> guard(64, kGuard);
    ggml_backend_tensor_set(w, m.q4_1.data(), 0, m.q4_1.size());
    ggml_backend_tensor_set(tokens, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(before, guard.data(), 0, 64 * sizeof(float));
    ggml_backend_tensor_set(behind, guard.data(), 0, 64 * sizeof(float));
    ggml_cgraph* gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    EXPECT_EQ(ggml_backend_graph_compute(b, gf), GGML_STATUS_SUCCESS);
    std::vector<float> out(static_cast<size_t>(m.s.rows) * n), g(64);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    for (ggml_tensor* t : {before, behind}) {
        ggml_backend_tensor_get(t, g.data(), 0, 64 * sizeof(float));
        EXPECT_EQ(g, guard) << "numbers beside the result were overwritten";
    }
    return out;
}

// Mean and largest error of a token's sums, in parts of the size such a sum usually has (the root of its squared terms; the
// sum itself can be near zero). 1e-3 is two roundings of a 16-bit weight that never cancel.
void expect_right(const Matrix& m, const std::vector<float>& x, const std::vector<float>& y, const std::string& what) {
    const int n = static_cast<int>(x.size()) / m.s.cols;
    for (int t = 0; t < n; ++t) {
        double size = 0, off = 0, worst = 0;
        for (int r = 0; r < m.s.rows; ++r) {
            double sum = 0, terms = 0;
            for (int k = 0; k < m.s.cols; ++k) {
                const double a = static_cast<double>(m.values[static_cast<size_t>(r) * m.s.cols + k]) * x[static_cast<size_t>(t) * m.s.cols + k];
                sum += a;
                terms += a * a;
            }
            const double d = y[static_cast<size_t>(t) * m.s.rows + r] - sum;
            size += terms;
            off += d * d;
            worst = std::max(worst, std::fabs(d));
        }
        size = std::sqrt(size / m.s.rows);
        EXPECT_LT(std::sqrt(off / m.s.rows) / size, 1e-3) << what << ", token " << t;
        EXPECT_LT(worst / size, 5e-3) << what << ", token " << t;
    }
}

}  // namespace

#define METAL_OR_SKIP(b) \
    Backend b = metal(); \
    if (!b) GTEST_SKIP() << "no Metal"

// causal_attention_supported asks for the same matrix units: where they are, the kernel must have passed its own test.
TEST(MulMatFew, TheKernelPassesItsTestWhereThereAreMatrixUnits) {
    METAL_OR_SKIP(b);
    if (!causal_attention_supported(b.get(), 128, 32, 2, GGML_TYPE_F16)) GTEST_SKIP() << "a GPU without matrix units";
    if (getenv("GGML_METAL_MUL_MAT_FEW_DISABLE")) GTEST_SKIP() << "switched off in the environment";
    EXPECT_TRUE(has_kernel(b.get()));
}

// 1 and 17 tokens belong to ggml's kernels, 2 to 16 to this one.
TEST(MulMatFew, EveryNumberOfTokens) {
    METAL_OR_SKIP(b);
    const Matrix m = make_matrix({1664, 256});
    for (int n = 1; n <= 17; ++n) {
        const auto x = make_tokens(m.s.cols, n);
        expect_right(m, x, product(b.get(), m, x), std::to_string(n) + " tokens");
    }
}

// Fewer steps than SIMD groups, one step alone, rows that do not fill the last tile, a tile not even begun by a second
// one, Muse's own shapes cut down, and 320 and 96 columns, which the kernel cannot take.
TEST(MulMatFew, Shapes) {
    METAL_OR_SKIP(b);
    for (const Shape s : {Shape{128, 64}, {384, 32}, {6656, 200}, {4096, 33}, {1024, 1}, {19968, 96}, {320, 64}, {96, 40}}) {
        const Matrix m = make_matrix(s);
        for (int n : {2, 7, 16}) {
            const auto x = make_tokens(s.cols, n);
            expect_right(m, x, product(b.get(), m, x), std::to_string(s.cols) + " x " + std::to_string(s.rows) + ", " + std::to_string(n) + " tokens");
        }
    }
}

// Tokens that begin in the middle of a buffer: at a multiple of 16 bytes, and not (left to ggml's kernels).
TEST(MulMatFew, TokensInTheMiddleOfABuffer) {
    METAL_OR_SKIP(b);
    const Matrix m = make_matrix({512, 96});
    const auto x = make_tokens(m.s.cols, 9);
    for (int skip : {4, 1024, 3}) expect_right(m, x, product(b.get(), m, x, skip), std::to_string(skip) + " floats in front");
}

// A token's numbers do not depend on who else is in the pass: the scores of a guess are the same in a short check and a long one.
TEST(MulMatFew, ATokenGetsTheSameNumbersInAnyCompany) {
    METAL_OR_SKIP(b);
    if (!has_kernel(b.get())) GTEST_SKIP() << "ggml's kernels make no such promise";
    const Matrix m = make_matrix({2048, 128});
    const auto x = make_tokens(m.s.cols, 16);
    const auto all = product(b.get(), m, x);
    for (int n : {2, 5, 8, 9, 15}) {
        const auto some = product(b.get(), m, std::vector<float>(x.begin(), x.begin() + static_cast<size_t>(n) * m.s.cols));
        EXPECT_TRUE(std::equal(some.begin(), some.end(), all.begin())) << n << " tokens";
    }
}
