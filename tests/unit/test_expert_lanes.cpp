// test_expert_lanes.cpp
//
// MUL_MAT_ID below 32 rows with the kernels of patch 0010 (Q4_K rows of two
// blocks, IQ4_XS rows of 2048 inputs) and patch 0011 (an expert that several
// rows picked is opened once: Q4_K rows of two blocks, from two rows on) on
// Metal, against the same product computed in double from the dequantized
// weights. The shapes next to the patched ones keep ggml's own kernels and must
// be just as exact: the choice is by shape, so a wrong rule shows up here as a
// wrong result.
//
// No model file required.

#include <gtest/gtest.h>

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

struct Case {
    ggml_type   type;
    int64_t     cols, rows;
    bool        own_input;   // every pick has its own input (the "down" matrix) or shares its row's (gate, up)
    const char* what;
};

constexpr int64_t kPicks = 8;

// Who picks what. An id of -1 is an expert that is not in memory: its result is zero.
struct Picks {
    int64_t     n_experts;
    int         missing_every;   // every n-th pick is -1; 0 = none
    const char* what;
};

double relative_error(ggml_backend_t backend, const Case& c, const Picks& picks, int64_t n_rows) {
    const int64_t kExperts = picks.n_experts;
    std::mt19937 rng(static_cast<uint32_t>(c.cols * 31 + c.rows * 7 + n_rows));
    std::normal_distribution<float> normal;
    std::uniform_int_distribution<int32_t> expert(0, static_cast<int32_t>(kExperts) - 1);

    std::vector<float> plain(static_cast<size_t>(c.cols * c.rows * kExperts));
    for (float& v : plain) v = 0.02f * normal(rng);
    const size_t row_bytes = ggml_row_size(c.type, c.cols);
    std::vector<uint8_t> packed(row_bytes * static_cast<size_t>(c.rows * kExperts));
    ggml_quantize_chunk(c.type, plain.data(), packed.data(), 0, c.rows * kExperts, c.cols, nullptr);
    ggml_get_type_traits(c.type)->to_float(packed.data(), plain.data(), c.cols * c.rows * kExperts);

    const int64_t n_inputs = c.own_input ? kPicks : 1;
    std::vector<float> x(static_cast<size_t>(c.cols * n_inputs * n_rows));
    for (float& v : x) v = normal(rng);
    std::vector<int32_t> ids(static_cast<size_t>(kPicks * n_rows));
    for (int32_t& v : ids) v = expert(rng);
    ids.back() = static_cast<int32_t>(kExperts) - 1;   // the last rows of the buffer are read
    if (picks.missing_every > 0)
        for (size_t i = 0; i < ids.size(); i += static_cast<size_t>(picks.missing_every)) ids[i] = -1;

    ggml_init_params p{1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_tensor* w  = ggml_new_tensor_3d(ctx, c.type, c.cols, c.rows, kExperts);
    ggml_tensor* tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.cols, n_inputs, n_rows);
    ggml_tensor* ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kPicks, n_rows);
    ggml_tensor* y  = ggml_mul_mat_id(ctx, w, tx, ti);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    EXPECT_NE(buf, nullptr);
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ti, ids.data(), 0, ids.size() * sizeof(int32_t));
    std::vector<float> stale(static_cast<size_t>(ggml_nelements(y)), 1e6f);   // a result nobody writes must not pass
    ggml_backend_tensor_set(y, stale.data(), 0, stale.size() * sizeof(float));
    EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    std::vector<float> got(static_cast<size_t>(ggml_nelements(y)));
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    double diff = 0.0, norm = 0.0;
    for (int64_t t = 0; t < n_rows; ++t)
        for (int64_t k = 0; k < kPicks; ++k) {
            const float* in = x.data() + (t * n_inputs + (c.own_input ? k : 0)) * c.cols;
            const int32_t id = ids[static_cast<size_t>(t * kPicks + k)];
            const float* m  = plain.data() + (id < 0 ? 0 : id) * c.cols * c.rows;
            for (int64_t r = 0; r < c.rows; ++r) {
                double want = 0.0;
                for (int64_t i = 0; id >= 0 && i < c.cols; ++i) want += static_cast<double>(m[r * c.cols + i]) * in[i];
                const double d = got[static_cast<size_t>((t * kPicks + k) * c.rows + r)] - want;
                diff += d * d;
                norm += want * want;
            }
        }
    return norm > 0.0 ? std::sqrt(diff / norm) : std::sqrt(diff);   // nothing but missing experts: exactly zero
}

TEST(ExpertLanes, MetalMatchesExactProduct) {
#ifndef GGML_USE_METAL
    GTEST_SKIP() << "Metal is not compiled in";
#else
    ggml_backend_t backend = ggml_backend_metal_init();
    ASSERT_NE(backend, nullptr);
    const Case cases[] = {
        {GGML_TYPE_Q4_K,   512,  2048, true,  "patched: Qwen4 down"},
        {GGML_TYPE_Q4_K,   512,  64,   false, "patched: one input per row"},
        {GGML_TYPE_Q4_K,   512,  8,    true,  "patched: one threadgroup"},
        {GGML_TYPE_IQ4_XS, 2048, 512,  false, "patched: Qwen4 gate and up"},
        {GGML_TYPE_IQ4_XS, 2048, 16,   false, "patched: one threadgroup"},
        {GGML_TYPE_Q4_K,   512,  100,  true,  "ggml's: rows not whole threadgroups"},
        {GGML_TYPE_Q4_K,   1024, 64,   true,  "ggml's: four blocks a row"},
        {GGML_TYPE_Q4_K,   256,  64,   true,  "ggml's: one block a row"},
        {GGML_TYPE_IQ4_XS, 2048, 40,   false, "ggml's: rows not whole threadgroups"},
        {GGML_TYPE_IQ4_XS, 512,  512,  true,  "ggml's: short rows"},
    };
    const Picks picks[] = {
        {6,  0, "few experts, many rows each"},
        {1,  0, "one expert for all"},
        {40, 0, "mostly one row each"},
        {6,  3, "some experts missing"},
        {1,  1, "all missing but the zeros are written"},
    };
    for (const Case& c : cases)
        for (const Picks& p : picks) {
            if (p.n_experts > 6 && c.cols * c.rows > 512 * 512) continue;   // a large matrix 40 times tells nothing new
            for (int64_t n_rows : {1, 2, 3, 5, 8, 31})
                EXPECT_LT(relative_error(backend, c, p, n_rows), 2e-6)
                    << ggml_type_name(c.type) << " " << c.cols << " x " << c.rows << ", " << n_rows << " rows (" << c.what << "; " << p.what << ")";
        }
    ggml_backend_free(backend);
#endif
}

}  // namespace
