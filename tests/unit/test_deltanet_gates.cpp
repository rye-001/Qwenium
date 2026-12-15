// test_deltanet_gates.cpp
//
// ggml_deltanet_gates and ggml_deltanet_post_state_sigmoid (patches 0007/0008)
// against the chains of plain ops they replace:
//
//     beta  = sigmoid(beta)
//     decay = softplus(alpha + dt_bias) * a_log
//     gated = rms_norm(x, eps) * w_norm * sigmoid(z)
//
// On Metal the fused kernels must return the SAME BITS as the chain run on
// Metal: that is what lets Qwen4 build them by default. On the CPU backend the
// fused op is compared with a tolerance.
//
// No model file required.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

constexpr int64_t N_HEADS    = 32;
constexpr int64_t HEAD_V_DIM = 128;
constexpr float   EPS        = 1e-6f;

std::vector<float> random_values(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

// Build a graph over `inputs`, fill them, run it and return the bytes of every
// tensor `build` returns, concatenated.
std::vector<float> run(ggml_backend_t backend,
                       const std::vector<std::vector<int64_t>>& shapes,
                       const std::vector<std::vector<float>>& values,
                       const std::function<std::vector<ggml_tensor*>(ggml_context*, const std::vector<ggml_tensor*>&)>& build) {
    ggml_init_params p{4 * 1024 * 1024, nullptr, true};
    ggml_context* ctx = ggml_init(p);
    std::vector<ggml_tensor*> in;
    for (const auto& s : shapes) {
        ggml_tensor* t = ggml_new_tensor(ctx, GGML_TYPE_F32, static_cast<int>(s.size()), s.data());
        ggml_set_input(t);
        in.push_back(t);
    }
    std::vector<ggml_tensor*> outs = build(ctx, in);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    for (ggml_tensor* o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    EXPECT_NE(buf, nullptr);
    for (size_t i = 0; i < in.size(); ++i)
        ggml_backend_tensor_set(in[i], values[i].data(), 0, values[i].size() * sizeof(float));
    EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
    std::vector<float> result;
    for (ggml_tensor* o : outs) {
        const size_t at = result.size();
        result.resize(at + ggml_nelements(o));
        ggml_backend_tensor_get(o, result.data() + at, 0, ggml_nbytes(o));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

size_t bit_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    return n;
}

// Both gates for n_tokens tokens: beta plane first, decay plane second.
std::vector<float> run_gates(ggml_backend_t backend, int64_t n_tokens, uint32_t seed, bool fused) {
    std::mt19937 rng(seed);
    const size_t n = static_cast<size_t>(N_HEADS * n_tokens);
    // alpha reaches past softplus's x > 20 branch and into its series branch
    const std::vector<std::vector<float>> values = {
        random_values(rng, n, -12.0f, 12.0f), random_values(rng, n, -30.0f, 30.0f),
        random_values(rng, N_HEADS, -2.0f, 2.0f), random_values(rng, N_HEADS, -3.0f, -1e-3f)};
    return run(backend, {{N_HEADS, n_tokens}, {N_HEADS, n_tokens}, {N_HEADS}, {N_HEADS}}, values,
               [&](ggml_context* ctx, const std::vector<ggml_tensor*>& in) -> std::vector<ggml_tensor*> {
                   if (fused) return {ggml_deltanet_gates(ctx, in[0], in[1], in[2], in[3])};
                   return {ggml_sigmoid(ctx, in[0]),
                           ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, in[1], in[2])), in[3])};
               });
}

std::vector<float> run_post(ggml_backend_t backend, int64_t n_tokens, uint32_t seed, bool fused) {
    std::mt19937 rng(seed);
    const size_t n = static_cast<size_t>(HEAD_V_DIM * N_HEADS * n_tokens);
    const std::vector<std::vector<float>> values = {
        random_values(rng, n, -0.5f, 0.5f), random_values(rng, n, -8.0f, 8.0f),
        random_values(rng, HEAD_V_DIM, 0.1f, 2.0f)};
    const std::vector<int64_t> xs = {HEAD_V_DIM, N_HEADS, n_tokens, 1};
    return run(backend, {xs, xs, {HEAD_V_DIM}}, values,
               [&](ggml_context* ctx, const std::vector<ggml_tensor*>& in) -> std::vector<ggml_tensor*> {
                   if (fused) return {ggml_deltanet_post_state_sigmoid(ctx, in[0], in[1], in[2], EPS)};
                   ggml_tensor* normed = ggml_mul(ctx, ggml_rms_norm(ctx, in[0], EPS), in[2]);
                   return {ggml_mul(ctx, normed, ggml_sigmoid(ctx, in[1]))};
               });
}

void expect_close(const std::vector<float>& want, const std::vector<float>& got) {
    ASSERT_EQ(want.size(), got.size());
    for (size_t i = 0; i < want.size(); ++i)
        ASSERT_NEAR(want[i], got[i], 1e-5f + 1e-4f * std::fabs(want[i])) << "element " << i;
}

TEST(DeltaNetGatesCpu, MatchesChain) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    for (int64_t t : {1, 3}) {
        expect_close(run_gates(cpu, t, 7, false), run_gates(cpu, t, 7, true));
        expect_close(run_post(cpu, t, 11, false), run_post(cpu, t, 11, true));
    }
    ggml_backend_free(cpu);
}

#ifdef GGML_USE_METAL
TEST(DeltaNetGatesMetal, GatesAreBitIdenticalToTheChain) {
    ggml_backend_t metal = ggml_backend_metal_init();
    ASSERT_NE(metal, nullptr);
    size_t mismatches = 0;
    for (uint32_t seed = 0; seed < 200; ++seed)
        for (int64_t t : {1, 5})
            mismatches += bit_mismatches(run_gates(metal, t, seed, false), run_gates(metal, t, seed, true));
    EXPECT_EQ(mismatches, 0u);
    ggml_backend_free(metal);
}

TEST(DeltaNetGatesMetal, SigmoidPostStateIsBitIdenticalToTheChain) {
    ggml_backend_t metal = ggml_backend_metal_init();
    ASSERT_NE(metal, nullptr);
    size_t mismatches = 0;
    for (uint32_t seed = 0; seed < 50; ++seed)
        for (int64_t t : {1, 3})
            mismatches += bit_mismatches(run_post(metal, t, seed, false), run_post(metal, t, seed, true));
    EXPECT_EQ(mismatches, 0u);
    ggml_backend_free(metal);
}
#endif

}  // namespace
