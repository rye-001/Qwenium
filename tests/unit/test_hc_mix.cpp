// test_hc_mix.cpp
//
// ggml_hc_mix (patches/0015): the parallel streams of a prompt chunk mixed down
// to one without writing the normed streams or the gates, and ggml_dsv4_hc_post
// on F16 streams, against
//
//   - the formula of layers/hyper_connection.h in double precision, and
//   - the ops that every other pass uses (build_hc_mix without one_trip).
//
// Covered: F32 and F16 streams, chunks that do not fill a tile of 128 tokens,
// the same bits for a token in every chunk length and in every run. The Metal
// half needs a GPU with matrix units and is skipped elsewhere. No model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "../../src/layers/hyper_connection.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int64_t E = 128, HC = 4, LR = 256, DIM = E * HC;
constexpr float EPS = 1e-6f;

struct Weights { std::vector<uint8_t> cells; std::vector<float> values; };   // as stored, and unpacked

Weights make_weights(ggml_type type, int64_t n_in, int64_t rows, float size, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, size);
    std::vector<float> raw(static_cast<size_t>(n_in * rows));
    for (float& x : raw) x = normal(rng);
    Weights w;
    w.cells.resize(ggml_row_size(type, n_in) * rows);
    w.values.resize(raw.size());
    ggml_quantize_chunk(type, raw.data(), w.cells.data(), 0, rows, n_in, nullptr);
    ggml_get_type_traits(type)->to_float(w.cells.data(), w.values.data(), n_in * rows);
    return w;
}

struct Mixer { Weights down_inject, up; std::vector<float> norm; };

const Mixer& mixer() {
    static const Mixer m = [] {
        std::mt19937 rng(7);
        std::normal_distribution<float> normal;
        Mixer x{make_weights(GGML_TYPE_Q8_0, DIM, LR + HC, 0.2f, rng), make_weights(GGML_TYPE_Q6_K, LR, DIM, 0.2f, rng), {}};
        for (int64_t i = 0; i < DIM; ++i) x.norm.push_back(1.0f + 0.3f * normal(rng));
        return x;
    }();
    return m;
}

// Streams of different sizes, as the real ones: the norm must be per stream.
// The numbers are ones that F16 holds, so both types start from the same input.
std::vector<float> make_streams(int64_t n_tokens) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    std::vector<float> x;
    for (int64_t t = 0; t < n_tokens; ++t)
        for (int64_t h = 0; h < HC; ++h)
            for (int64_t i = 0; i < E; ++i)
                x.push_back(ggml_fp16_to_fp32(ggml_fp32_to_fp16((h == 2 ? 300.0f : 0.5f + static_cast<float>(h)) * normal(rng))));
    return x;
}

std::vector<float> make_block(int64_t n_tokens) {
    std::mt19937 rng(13);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    std::vector<float> b(static_cast<size_t>(E * n_tokens));
    for (float& v : b) v = normal(rng);
    return b;
}

struct Out { std::vector<float> mixed, inject, streams; };

Out exact(const std::vector<float>& x, const std::vector<float>& block) {
    const Mixer& m = mixer();
    const int64_t T = static_cast<int64_t>(x.size()) / DIM;
    Out o;
    std::vector<double> xn(DIM), lo(LR + HC);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < HC; ++h) {
            const float* v = &x[t * DIM + h * E];
            double sum = 0;
            for (int64_t i = 0; i < E; ++i) sum += double(v[i]) * v[i];
            for (int64_t i = 0; i < E; ++i) xn[h * E + i] = v[i] / std::sqrt(sum / E + EPS) * m.norm[h * E + i];
        }
        for (int64_t r = 0; r < LR + HC; ++r) {
            double s = 0;
            for (int64_t i = 0; i < DIM; ++i) s += m.down_inject.values[r * DIM + i] * xn[i];
            lo[r] = s / HC;
        }
        for (int64_t h = 0; h < HC; ++h) o.inject.push_back(static_cast<float>(lo[LR + h]));
        for (int64_t r = 0; r < LR; ++r) lo[r] /= 1.0 + std::exp(-lo[r]);
        for (int64_t i = 0; i < E; ++i) {
            double mix = 0;
            for (int64_t h = 0; h < HC; ++h) {
                double g = 0;
                for (int64_t r = 0; r < LR; ++r) g += m.up.values[(h * E + i) * LR + r] * lo[r];
                mix += xn[h * E + i] / (1.0 + std::exp(-g));
            }
            o.mixed.push_back(static_cast<float>(mix / HC));
        }
        for (int64_t h = 0; h < HC; ++h)
            for (int64_t i = 0; i < E; ++i)
                o.streams.push_back(static_cast<float>(x[t * DIM + h * E + i] + block[t * E + i] * 2.0 / (1.0 + std::exp(-lo[LR + h]))));
    }
    return o;
}

// build_hc_mix and build_hc_combine on `be`, on streams of the given type.
Out run(ggml_backend_t be, ggml_type type, const std::vector<float>& x, const std::vector<float>& block, bool one_trip, bool* supported = nullptr) {
    const Mixer& m = mixer();
    const int64_t T = static_cast<int64_t>(x.size()) / DIM;
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    HcWeights w;
    w.norm        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HC);
    w.down_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, DIM, LR + HC);
    w.up          = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, LR, DIM);
    if (supported && !(*supported = hc_one_trip_supported(be, w, E, HC))) { ggml_free(ctx); return {}; }
    ggml_tensor* tx = ggml_new_tensor_3d(ctx, type, E, HC, T);
    ggml_tensor* tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, T);
    const HcMix mix = build_hc_mix(ctx, tx, w, EPS, 0, one_trip);
    ggml_tensor* inject  = ggml_cont(ctx, mix.inject);
    ggml_tensor* mixed   = ggml_cont(ctx, mix.mixed);
    ggml_tensor* streams = build_hc_combine(ctx, tx, tb, mix.inject, 0);
    EXPECT_EQ(streams->type, type);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    for (ggml_tensor* t : {mixed, inject, streams}) ggml_build_forward_expand(gf, t);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(w.norm, m.norm.data(), 0, ggml_nbytes(w.norm));
    ggml_backend_tensor_set(w.down_inject, m.down_inject.cells.data(), 0, ggml_nbytes(w.down_inject));
    ggml_backend_tensor_set(w.up, m.up.cells.data(), 0, ggml_nbytes(w.up));
    ggml_backend_tensor_set(tb, block.data(), 0, ggml_nbytes(tb));
    std::vector<ggml_fp16_t> half(x.size());
    ggml_fp32_to_fp16_row(x.data(), half.data(), static_cast<int64_t>(x.size()));
    ggml_backend_tensor_set(tx, type == GGML_TYPE_F16 ? static_cast<const void*>(half.data()) : x.data(), 0, ggml_nbytes(tx));
    EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
    auto get = [](ggml_tensor* t) {
        std::vector<float> v(static_cast<size_t>(ggml_nelements(t)));
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(v.size());
            ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
            ggml_fp16_to_fp32_row(h.data(), v.data(), static_cast<int64_t>(v.size()));
        } else {
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        }
        return v;
    };
    Out o{get(mixed), get(inject), get(streams)};
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return o;
}

// The largest relative error of one row of n numbers.
double worst_row(const std::vector<float>& want, const std::vector<float>& got, int64_t n) {
    if (want.size() != got.size()) return INFINITY;
    double worst = 0;
    for (size_t r = 0; r < want.size(); r += static_cast<size_t>(n)) {
        double num = 0, den = 0;
        for (size_t i = r; i < r + static_cast<size_t>(n); ++i) {
            num += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
            den += double(want[i]) * want[i];
        }
        const double x = std::sqrt(num / den);
        worst = std::isfinite(x) ? std::max(worst, x) : INFINITY;
    }
    return worst;
}

}  // namespace

TEST(HcMix, CpuIsTheFormula) {
    ggml_backend_t be = ggml_backend_cpu_init();
    const std::vector<float> x = make_streams(5), b = make_block(5);
    const Out want = exact(x, b);
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        const Out got = run(be, type, x, b, true);
        EXPECT_LT(worst_row(want.mixed, got.mixed, E), 1e-5) << ggml_type_name(type);
        EXPECT_LT(worst_row(want.inject, got.inject, HC), 1e-5) << ggml_type_name(type);
        EXPECT_LT(worst_row(want.streams, got.streams, E), type == GGML_TYPE_F16 ? 5e-4 : 1e-5) << ggml_type_name(type);
    }
    ggml_backend_free(be);
}

TEST(HcMix, HalfStreamsNeedOneTrip) {
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    HcWeights w;
    w.norm        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, E, HC);
    w.down_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, DIM, LR + HC);
    w.up          = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, LR, DIM);
    ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, E, HC, 2);
    EXPECT_THROW(build_hc_mix(ctx, x, w, EPS, 7), std::runtime_error);
    w.down_inject = nullptr;
    EXPECT_THROW(build_hc_mix(ctx, x, w, EPS, 7, true), std::runtime_error);
    EXPECT_FALSE(hc_one_trip_supported(nullptr, w, E, HC));
    ggml_free(ctx);
}

#ifdef GGML_USE_METAL
TEST(HcMix, MetalMixesEveryTokenOfEveryChunkLength) {
    ggml_backend_t be = ggml_backend_metal_init();
    ASSERT_NE(be, nullptr);
    bool can = false;
    const std::vector<float> x = make_streams(300), b = make_block(300);
    const auto first = [](const std::vector<float>& v, int64_t n) { return std::vector<float>(v.begin(), v.begin() + n); };
    run(be, GGML_TYPE_F16, first(x, DIM), first(b, E), true, &can);
    if (!can) { ggml_backend_free(be); GTEST_SKIP() << "this GPU has no matrix units"; }
    const Out want = exact(x, b), today = run(be, GGML_TYPE_F32, x, b, false);
    printf("largest error of a token: with ggml's steps mixed %.1e, weights %.1e, streams %.1e\n",
           worst_row(want.mixed, today.mixed, E), worst_row(want.inject, today.inject, HC), worst_row(want.streams, today.streams, E));
    for (ggml_type type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        const Out all = run(be, type, x, b, true);
        printf("  one trip, %s streams: mixed %.1e, weights %.1e, streams %.1e\n", ggml_type_name(type),
               worst_row(want.mixed, all.mixed, E), worst_row(want.inject, all.inject, HC), worst_row(want.streams, all.streams, E));
        EXPECT_LT(worst_row(want.mixed, all.mixed, E), 3e-3) << ggml_type_name(type);
        EXPECT_LT(worst_row(want.inject, all.inject, HC), 5e-2) << ggml_type_name(type);
        EXPECT_LT(worst_row(want.streams, all.streams, E), 5e-3) << ggml_type_name(type);
        for (int64_t n : {1, 2, 127, 128, 129, 256, 300}) {
            const Out got = run(be, type, first(x, n * DIM), first(b, n * E), true);
            EXPECT_EQ(got.mixed, first(all.mixed, n * E)) << ggml_type_name(type) << ", " << n << " tokens";
            EXPECT_EQ(got.inject, first(all.inject, n * HC)) << ggml_type_name(type) << ", " << n << " tokens";
            EXPECT_EQ(got.streams, first(all.streams, n * DIM)) << ggml_type_name(type) << ", " << n << " tokens";
        }
    }
    ggml_backend_free(be);
}
#endif
