// test_top_k_order.cpp
//
// TOP_K on Metal with patch 0012: the k largest columns of a row, those above the
// k-th value in column order, then the ties with it, lowest columns first. So a
// row that only gains masked columns at its end gives the same list, which is what
// lets a Qwen4 check graph be built with spare blocks and still round the same
// (graph_inputs/qsa_plan_input, models/kept_graphs).
//
// No model file required.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

std::vector<int32_t> top_k(ggml_backend_t backend, const std::vector<float>& rows, int64_t cols, int64_t n_rows, int k) {
    ggml_init_params p{1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n_rows);
    ggml_tensor* y = ggml_top_k(ctx, x, k);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, rows.data(), 0, rows.size() * sizeof(float));
    EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    std::vector<int32_t> got(static_cast<size_t>(k * n_rows));
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(int32_t));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return got;
}

// The documented result, worked out on the CPU.
std::vector<int32_t> expected(const float* row, int64_t cols, int k) {
    std::vector<float> v(row, row + cols);
    std::nth_element(v.begin(), v.begin() + (k - 1), v.end(), std::greater<float>());
    const float kth = v[static_cast<size_t>(k - 1)];
    std::vector<int32_t> out;
    for (int64_t i = 0; i < cols; ++i) if (row[i] > kth) out.push_back(static_cast<int32_t>(i));
    for (int64_t i = 0; i < cols && out.size() < static_cast<size_t>(k); ++i)
        if (row[i] == kth) out.push_back(static_cast<int32_t>(i));
    return out;
}

TEST(TopKOrder, SameListWhateverIsMaskedBehindTheRow) {
#ifndef GGML_USE_METAL
    GTEST_SKIP() << "Metal is not compiled in";
#else
    ggml_backend_t backend = ggml_backend_metal_init();
    ASSERT_NE(backend, nullptr);
    constexpr int     kKeep = 512;
    constexpr int64_t kRows = 5;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    // distinct values; many equal ones (a rectified score is often exactly 0); few values, so the k-th is a tie
    for (int kind = 0; kind < 3; ++kind)
        for (int64_t cols : {513, 700, 1024, 2121, 6337, 32768}) {
            std::vector<float> rows(static_cast<size_t>(cols * kRows));
            for (float& v : rows) {
                v = normal(rng);
                if (kind == 1) v = std::max(0.0f, v - 1.5f);
                if (kind == 2) v = std::round(2.0f * v) + 0.0f;   // + 0: no -0, which the kernel ranks below 0
            }
            // As a check pass has it: the last tokens see one block more than the first.
            for (int64_t t = 0; t < 3; ++t) rows[static_cast<size_t>((t + 1) * cols - 1)] = -INFINITY;
            std::vector<int32_t> want;
            for (int64_t t = 0; t < kRows; ++t) {
                const std::vector<int32_t> w = expected(rows.data() + t * cols, cols, kKeep);
                want.insert(want.end(), w.begin(), w.end());
            }
            EXPECT_EQ(top_k(backend, rows, cols, kRows, kKeep), want) << "kind " << kind << ", " << cols << " columns";
            for (int64_t spare : {1, 31, 255, 256}) {
                std::vector<float> wide(static_cast<size_t>((cols + spare) * kRows), -INFINITY);
                for (int64_t t = 0; t < kRows; ++t)
                    std::copy_n(rows.begin() + t * cols, cols, wide.begin() + t * (cols + spare));
                EXPECT_EQ(top_k(backend, wide, cols + spare, kRows, kKeep), want)
                    << "kind " << kind << ", " << cols << " columns and " << spare << " masked";
            }
        }
    ggml_backend_free(backend);
#endif
}

}  // namespace
