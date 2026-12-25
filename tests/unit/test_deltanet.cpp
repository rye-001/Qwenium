// test_deltanet.cpp — PR 3.D.2-4
//
// Tests DeltaNetLayer: graph-building module for Gated DeltaNet layers.
// Uses the fused ggml_gated_delta_net op (Phase 3 fused path).
//
// Oracle: shape + finiteness checks. Logit-level comparison against llama.cpp
// is in the PR 3.I.2 integration gate.
//
// Run: ./qwen3-deltanet-tests --gtest_filter="DeltaNetLayer*"

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/layers/deltanet.h"
#include "../../src/state/deltanet_state.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"

// Small dimensions safe for CPU unit tests
static constexpr int N_EMBD        = 32;
static constexpr int D_INNER       = 16;
static constexpr int HEAD_K_DIM    = 8;  // Must match HEAD_V_DIM for fused op
static constexpr int NUM_K_HEADS   = 2;
static constexpr int NUM_V_HEADS   = 2;
static constexpr int HEAD_V_DIM    = D_INNER / NUM_V_HEADS;  // 8
static constexpr int CONV_KERNEL   = 4;
static constexpr int CONV_CHANNELS = D_INNER + 2 * NUM_K_HEADS * HEAD_K_DIM;  // 16 + 2*2*8 = 48
static constexpr int N_SLOTS       = 1;

// ── Helpers ───────────────────────────────────────────────────────────────────

// Make a DeltaNetState with one logical DeltaNet layer.
static DeltaNetState make_dn_state(ggml_backend_t be) {
    DeltaNetState::Hparams hp;
    hp.n_dn_layers   = 1;
    hp.n_slots       = N_SLOTS;
    hp.head_v_dim    = HEAD_V_DIM;
    hp.head_k_dim    = HEAD_K_DIM;
    hp.num_v_heads   = NUM_V_HEADS;
    hp.conv_channels = CONV_CHANNELS;
    hp.conv_kernel   = CONV_KERNEL;
    hp.backend       = be;
    return DeltaNetState(hp);
}

// Fill an inline-allocated (no_alloc=false) tensor with a constant.
static void fill_f32(ggml_tensor* t, float v) {
    float* d = (float*)t->data;
    size_t n = ggml_nelements(t);
    for (size_t i = 0; i < n; ++i) d[i] = v;
}

// Allocate weight tensors in an inline context.
// Returns ctx pointer — caller must ggml_free it.
struct Weights {
    ggml_context* ctx;
    ggml_tensor* qkv;
    ggml_tensor* gate;
    ggml_tensor* beta;
    ggml_tensor* a;
    ggml_tensor* dt_bias;
    ggml_tensor* a_log;
    ggml_tensor* conv;
    ggml_tensor* norm;
    ggml_tensor* out;
};

static Weights make_weights(float val = 0.01f) {
    // Need enough space for all weight tensors
    const size_t total_floats =
        static_cast<size_t>(N_EMBD) * CONV_CHANNELS +   // qkv
        static_cast<size_t>(N_EMBD) * D_INNER       +   // gate
        static_cast<size_t>(N_EMBD) * NUM_V_HEADS   +   // beta
        static_cast<size_t>(N_EMBD) * NUM_V_HEADS   +   // a
        NUM_V_HEADS                                  +   // dt_bias
        1 * NUM_V_HEADS                              +   // a_log
        CONV_CHANNELS * 1 * CONV_KERNEL              +   // conv
        HEAD_V_DIM                                   +   // norm (per-head, not d_inner)
        static_cast<size_t>(D_INNER) * N_EMBD;          // out

    const size_t ctx_size = 64 * ggml_tensor_overhead()
                          + total_floats * sizeof(float) + 4096;

    struct ggml_init_params p{ctx_size, nullptr, false};
    ggml_context* ctx = ggml_init(p);

    Weights w;
    w.ctx     = ctx;
    w.qkv     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, CONV_CHANNELS);
    w.gate    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, D_INNER);
    w.beta    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, NUM_V_HEADS);
    w.a       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, NUM_V_HEADS);
    w.dt_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NUM_V_HEADS);
    w.a_log   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NUM_V_HEADS);
    w.conv    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, CONV_KERNEL, CONV_CHANNELS);
    w.norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HEAD_V_DIM);
    w.out     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_INNER, N_EMBD);

    fill_f32(w.qkv, val);
    fill_f32(w.gate, val);
    fill_f32(w.beta, val);
    fill_f32(w.a, val);
    fill_f32(w.dt_bias, 0.0f);
    fill_f32(w.a_log, -1.0f);   // negative so decay < 1
    fill_f32(w.conv, 0.1f);
    fill_f32(w.norm, 1.0f);     // identity RMSNorm
    fill_f32(w.out, val);

    return w;
}

// Build and execute a DeltaNet prefill graph. Returns output data.
// Returns false on shape mismatch.
static bool run_prefill(ggml_backend_t be, int n_tokens,
                        std::vector<float>* out_data) {
    Weights w = make_weights(0.01f);
    DeltaNetState dn_state = make_dn_state(be);

    // Graph context: must be large enough for all intermediate tensors.
    // The gated_delta_net op can be memory-hungry — give 32 MB.
    const size_t g_sz = 4096 * ggml_tensor_overhead() + 32 * 1024 * 1024;
    struct ggml_init_params gp{g_sz, nullptr, false};
    ggml_context* g_ctx = ggml_init(gp);
    ggml_cgraph*  gf    = ggml_new_graph_custom(g_ctx, 8192, false);

    ggml_tensor* inp = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
    ggml_set_input(inp);
    fill_f32(inp, 0.1f);

    DeltaNetLayer::Hparams hp;
    hp.n_embd        = N_EMBD;
    hp.d_inner       = D_INNER;
    hp.head_k_dim    = HEAD_K_DIM;
    hp.num_k_heads   = NUM_K_HEADS;
    hp.num_v_heads   = NUM_V_HEADS;
    hp.head_v_dim    = HEAD_V_DIM;
    hp.conv_channels = CONV_CHANNELS;
    hp.conv_kernel   = CONV_KERNEL;
    hp.rms_norm_eps  = 1e-6f;

    DeltaNetLayer layer(w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log,
                        w.conv, w.norm, w.out, &dn_state, hp);

    DeltaNetLayer::PrefillArgs args;
    args.n_tokens = static_cast<uint32_t>(n_tokens);
    args.slot_idx = 0;

    ggml_tensor* out = layer.build(g_ctx, gf, inp, /*dn_idx=*/0,
                                   Phase::Prefill, args, nullptr);

    bool ok = (out != nullptr
               && out->ne[0] == N_EMBD
               && out->ne[1] == n_tokens);

    if (ok) {
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_graph_compute(be, gf);

        size_t n = ggml_nelements(out);
        out_data->resize(n);
        // out is in the inline graph context — data pointer is valid
        std::memcpy(out_data->data(), out->data, n * sizeof(float));

        ggml_gallocr_free(alloc);
    }

    ggml_free(g_ctx);
    ggml_free(w.ctx);
    return ok;
}

// ── Test fixture ──────────────────────────────────────────────────────────────

class DeltaNetLayerTest : public ::testing::Test {
protected:
    void SetUp() override {
        backend_ = ggml_backend_cpu_init();
        ASSERT_NE(backend_, nullptr);
    }
    void TearDown() override {
        if (backend_) ggml_backend_free(backend_);
    }
    ggml_backend_t backend_ = nullptr;
};

// ── Prefill path ──────────────────────────────────────────────────────────────

TEST_F(DeltaNetLayerTest, PrefillBuildSucceeds) {
    std::vector<float> out;
    EXPECT_TRUE(run_prefill(backend_, /*n_tokens=*/3, &out));
    EXPECT_EQ(out.size(), static_cast<size_t>(N_EMBD * 3));
}

TEST_F(DeltaNetLayerTest, PrefillOutputIsFinite) {
    std::vector<float> out;
    ASSERT_TRUE(run_prefill(backend_, 3, &out));
    for (size_t i = 0; i < out.size(); ++i)
        EXPECT_TRUE(std::isfinite(out[i])) << "NaN/Inf at i=" << i;
}

TEST_F(DeltaNetLayerTest, PrefillSingleTokenSucceeds) {
    std::vector<float> out;
    EXPECT_TRUE(run_prefill(backend_, 1, &out));
    EXPECT_EQ(out.size(), static_cast<size_t>(N_EMBD));
}

// ── Decode path ───────────────────────────────────────────────────────────────

TEST_F(DeltaNetLayerTest, DecodeBuildSucceeds) {
    Weights w = make_weights(0.01f);
    DeltaNetState dn_state = make_dn_state(backend_);

    const size_t g_sz = 4096 * ggml_tensor_overhead() + 32 * 1024 * 1024;
    struct ggml_init_params gp{g_sz, nullptr, false};
    ggml_context* g_ctx = ggml_init(gp);
    ggml_cgraph*  gf    = ggml_new_graph_custom(g_ctx, 8192, false);

    // Decode: 1 token per batch slot
    ggml_tensor* inp = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, N_EMBD, 1);
    ggml_set_input(inp);
    fill_f32(inp, 0.1f);

    DeltaNetLayer::Hparams hp;
    hp.n_embd        = N_EMBD;
    hp.d_inner       = D_INNER;
    hp.head_k_dim    = HEAD_K_DIM;
    hp.num_k_heads   = NUM_K_HEADS;
    hp.num_v_heads   = NUM_V_HEADS;
    hp.head_v_dim    = HEAD_V_DIM;
    hp.conv_channels = CONV_CHANNELS;
    hp.conv_kernel   = CONV_KERNEL;
    hp.rms_norm_eps  = 1e-6f;

    DeltaNetLayer layer(w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log,
                        w.conv, w.norm, w.out, &dn_state, hp);

    DeltaNetLayer::DecodeArgs dargs;
    dargs.slots = {0};

    ggml_tensor* out = layer.build(g_ctx, gf, inp, 0, Phase::Decode, {}, &dargs);

    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->ne[0], N_EMBD);
    EXPECT_EQ(out->ne[1], 1);

    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(backend_));
    ggml_gallocr_alloc_graph(alloc, gf);
    ggml_backend_graph_compute(backend_, gf);

    float* result = (float*)out->data;
    for (int i = 0; i < N_EMBD; ++i)
        EXPECT_TRUE(std::isfinite(result[i])) << "NaN/Inf at i=" << i;

    ggml_gallocr_free(alloc);
    ggml_free(g_ctx);
    ggml_free(w.ctx);
}

// ── Qwen 3.6 GQA-style heads ──────────────────────────────────────────────────

TEST_F(DeltaNetLayerTest, UnequalKVHeadsSucceeds) {
    // Qwen3.6 uses num_k_heads = 16, num_v_heads = 32.
    // We scale down for the unit test: num_k_heads = 2, num_v_heads = 4.
    const int k_heads = 2;
    const int v_heads = 4;
    const int k_dim = 8;
    const int v_dim = 8;
    const int d_in = v_heads * v_dim; // 32
    const int embd = 64;
    const int channels = d_in + 2 * k_heads * k_dim; // 32 + 32 = 64
    const int seq_len = 3;

    DeltaNetState::Hparams shp;
    shp.n_dn_layers = 1;
    shp.n_slots = 1;
    shp.head_v_dim = v_dim;
    shp.head_k_dim = k_dim;
    shp.num_v_heads = v_heads;
    shp.conv_channels = channels;
    shp.conv_kernel = 4;
    shp.backend = backend_;
    DeltaNetState dn_state(shp);

    const size_t ctx_size = 1024 * 1024;
    struct ggml_init_params p{ctx_size, nullptr, false};
    ggml_context* ctx = ggml_init(p);

    ggml_tensor* w_qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, channels);
    ggml_tensor* w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, d_in);
    ggml_tensor* w_beta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, v_heads);
    ggml_tensor* w_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, v_heads);
    ggml_tensor* w_dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v_heads);
    ggml_tensor* w_alog = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v_heads);
    ggml_tensor* w_conv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, channels);
    ggml_tensor* w_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v_dim);
    ggml_tensor* w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, embd);

    fill_f32(w_qkv, 0.01f);
    fill_f32(w_gate, 0.01f);
    fill_f32(w_beta, 0.01f);
    fill_f32(w_a, 0.01f);
    fill_f32(w_dt, 0.0f);
    fill_f32(w_alog, -1.0f);
    fill_f32(w_conv, 0.1f);
    fill_f32(w_norm, 1.0f);
    fill_f32(w_out, 0.01f);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
    ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, embd, seq_len);
    ggml_set_input(inp);
    fill_f32(inp, 0.1f);

    DeltaNetLayer::Hparams hp;
    hp.n_embd = embd;
    hp.d_inner = d_in;
    hp.head_k_dim = k_dim;
    hp.num_k_heads = k_heads;
    hp.num_v_heads = v_heads;
    hp.head_v_dim = v_dim;
    hp.conv_channels = channels;
    hp.conv_kernel = 4;
    hp.rms_norm_eps = 1e-6f;

    DeltaNetLayer layer(w_qkv, w_gate, w_beta, w_a, w_dt, w_alog,
                        w_conv, w_norm, w_out, &dn_state, hp);

    DeltaNetLayer::PrefillArgs args;
    args.n_tokens = seq_len;
    args.slot_idx = 0;

    ggml_tensor* out = layer.build(ctx, gf, inp, 0, Phase::Prefill, args, nullptr);

    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->ne[0], embd);
    EXPECT_EQ(out->ne[1], seq_len);

    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    ggml_gallocr_alloc_graph(alloc, gf);
    ggml_backend_graph_compute(backend_, gf);

    float* result = (float*)out->data;
    for (int i = 0; i < embd * seq_len; ++i)
        EXPECT_TRUE(std::isfinite(result[i]));

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

// ── State mutation: recurrent state is updated after a forward pass ───────────

TEST_F(DeltaNetLayerTest, PrefillMutatesRecurrentState) {
    Weights w = make_weights(0.05f);
    DeltaNetState dn_state = make_dn_state(backend_);

    const size_t rec_floats = HEAD_V_DIM * HEAD_K_DIM * NUM_V_HEADS;

    // Verify initial state is zeroed
    std::vector<float> before(rec_floats);
    dn_state.get_recurrent(0, 0, before.data());
    for (size_t i = 0; i < rec_floats; ++i)
        ASSERT_EQ(before[i], 0.0f) << "initial state not zero at i=" << i;

    // Run a prefill pass with non-zero input
    {
        const size_t g_sz = 4096 * ggml_tensor_overhead() + 32 * 1024 * 1024;
        struct ggml_init_params gp{g_sz, nullptr, false};
        ggml_context* g_ctx = ggml_init(gp);
        ggml_cgraph*  gf    = ggml_new_graph_custom(g_ctx, 8192, false);

        ggml_tensor* inp = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, N_EMBD, 1);
        ggml_set_input(inp);
        fill_f32(inp, 0.5f);

        DeltaNetLayer::Hparams hp;
        hp.d_inner       = D_INNER;
        hp.head_k_dim    = HEAD_K_DIM;
        hp.num_k_heads   = NUM_K_HEADS;
        hp.num_v_heads   = NUM_V_HEADS;
        hp.head_v_dim    = HEAD_V_DIM;
        hp.conv_channels = CONV_CHANNELS;
        hp.conv_kernel   = CONV_KERNEL;
        hp.rms_norm_eps  = 1e-6f;

        DeltaNetLayer layer(w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log,
                            w.conv, w.norm, w.out, &dn_state, hp);

        DeltaNetLayer::PrefillArgs args;
        args.n_tokens = 1;
        args.slot_idx = 0;

        ggml_tensor* out = layer.build(g_ctx, gf, inp, 0, Phase::Prefill, args, nullptr);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t alloc = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(backend_));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_graph_compute(backend_, gf);
        ggml_gallocr_free(alloc);
        ggml_free(g_ctx);
    }

    // State should have been updated (non-zero)
    std::vector<float> after(rec_floats);
    dn_state.get_recurrent(0, 0, after.data());

    bool any_nonzero = false;
    for (size_t i = 0; i < rec_floats; ++i) {
        if (after[i] != 0.0f) { any_nonzero = true; break; }
    }
    EXPECT_TRUE(any_nonzero) << "Recurrent state was not updated after prefill";

    ggml_free(w.ctx);
}

// ═══════════════════════════════════════════════════════════════════════════
// DeltaNetShape (merged projections) and the state write-back shape
// ═══════════════════════════════════════════════════════════════════════════
//
// merged projections (one token only, when the GGUF stores each pair as one
// tensor): one matmul for qkv+z and one for beta+alpha, split by views,
// instead of four; the default shape keeps the four-matmul graph. The tests
// check the op sequence of both and that the numbers agree. The recurrent
// state is always written by a copy whose source is the plain view of the
// gated_delta_net result (the shape the Metal backend fuses into the op).

namespace {

float pat(size_t i, float seed) { return 0.05f * std::sin(seed + 0.37f * static_cast<float>(i)); }

// Weights whose qkv/gate and beta/a are views of merged tensors, as the Qwen4
// GGUF stores them, with non-uniform values.
struct MergedWeights {
    ggml_context* ctx = nullptr;
    ggml_tensor *qkvz, *ba, *qkv, *gate, *beta, *a, *dt_bias, *a_log, *conv, *norm, *out;
    MergedWeights() {
        const size_t sz = 64 * ggml_tensor_overhead() + 400000 * sizeof(float);
        ggml_init_params p{sz, nullptr, false};
        ctx = ggml_init(p);
        qkvz = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, CONV_CHANNELS + D_INNER);
        ba   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, 2 * NUM_V_HEADS);
        qkv  = ggml_view_2d(ctx, qkvz, N_EMBD, CONV_CHANNELS, qkvz->nb[1], 0);
        gate = ggml_view_2d(ctx, qkvz, N_EMBD, D_INNER, qkvz->nb[1], static_cast<size_t>(CONV_CHANNELS) * qkvz->nb[1]);
        beta = ggml_view_2d(ctx, ba, N_EMBD, NUM_V_HEADS, ba->nb[1], 0);
        a    = ggml_view_2d(ctx, ba, N_EMBD, NUM_V_HEADS, ba->nb[1], static_cast<size_t>(NUM_V_HEADS) * ba->nb[1]);
        dt_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NUM_V_HEADS);
        a_log   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, NUM_V_HEADS);
        conv    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, CONV_KERNEL, CONV_CHANNELS);
        norm    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, HEAD_V_DIM);
        out     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D_INNER, N_EMBD);
        float seed = 0.1f;
        for (ggml_tensor* t : {qkvz, ba, dt_bias, a_log, conv, norm, out}) {
            float* d = static_cast<float*>(t->data);
            for (size_t i = 0; i < static_cast<size_t>(ggml_nelements(t)); ++i) d[i] = pat(i, seed);
            seed += 0.9f;
        }
        fill_f32(norm, 1.0f);
        fill_f32(a_log, -1.0f);
    }
    ~MergedWeights() { ggml_free(ctx); }
};

struct DnRun {
    std::vector<ggml_op> ops;
    int n_mul_mat = 0;
    std::vector<float> out;
    std::vector<float> state;
    const ggml_tensor* state_cpy_src = nullptr;   // the CPY into the recurrent cache: its source (graph is freed after)
    ggml_op state_cpy_src_op = GGML_OP_NONE;
    ggml_op state_cpy_view_src_op = GGML_OP_NONE;
    size_t  state_cpy_view_offs = 0;
    size_t  gdn_tail_offs = 0;
};

DnRun run_dn(ggml_backend_t be, const MergedWeights& w, int n_tokens, const DeltaNetShape& shape) {
    DeltaNetState dn_state = make_dn_state(be);
    const size_t g_sz = 4096 * ggml_tensor_overhead() + 32 * 1024 * 1024;
    ggml_init_params gp{g_sz, nullptr, false};
    ggml_context* g_ctx = ggml_init(gp);
    ggml_cgraph* gf = ggml_new_graph_custom(g_ctx, 8192, false);
    ggml_tensor* inp = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
    ggml_set_input(inp);
    for (size_t i = 0; i < static_cast<size_t>(ggml_nelements(inp)); ++i) static_cast<float*>(inp->data)[i] = 0.3f * pat(i, 2.0f) * 20.0f;

    DeltaNetLayer::Hparams hp;
    hp.n_embd = N_EMBD; hp.d_inner = D_INNER; hp.head_k_dim = HEAD_K_DIM; hp.num_k_heads = NUM_K_HEADS;
    hp.num_v_heads = NUM_V_HEADS; hp.head_v_dim = HEAD_V_DIM; hp.conv_channels = CONV_CHANNELS;
    hp.conv_kernel = CONV_KERNEL; hp.rms_norm_eps = 1e-6f; hp.out_gate = DeltaNetOutGate::Sigmoid;
    DeltaNetLayer layer(w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log, w.conv, w.norm, w.out,
                        &dn_state, hp, shape);
    DeltaNetLayer::PrefillArgs pa; pa.n_tokens = static_cast<uint32_t>(n_tokens); pa.slot_idx = 0;
    ggml_tensor* out = layer.build(g_ctx, gf, inp, 0, Phase::Prefill, pa, nullptr);
    ggml_build_forward_expand(gf, out);

    DnRun r;
    ggml_tensor* rec = dn_state.recurrent_tensor(0);
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor* n = ggml_graph_node(gf, i);
        r.ops.push_back(n->op);
        if (n->op == GGML_OP_MUL_MAT) ++r.n_mul_mat;
        if (n->op == GGML_OP_CPY && n->src[1] && n->src[1]->view_src == rec) {
            r.state_cpy_src_op = n->src[0]->op;
            r.state_cpy_view_src_op = n->src[0]->view_src ? n->src[0]->view_src->op : GGML_OP_NONE;
            r.state_cpy_view_offs = n->src[0]->view_offs;
        }
        if (n->op == GGML_OP_GATED_DELTA_NET) {
            r.gdn_tail_offs = ggml_row_size(GGML_TYPE_F32, n->src[2]->ne[0] * n->src[2]->ne[1] * n->src[2]->ne[2] * n->src[2]->ne[3]);
        }
    }
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    ggml_gallocr_alloc_graph(alloc, gf);
    ggml_backend_graph_compute(be, gf);
    r.out.resize(ggml_nelements(out));
    std::memcpy(r.out.data(), out->data, r.out.size() * sizeof(float));   // inline-context tensor, as the tests above read it
    r.state.resize(static_cast<size_t>(HEAD_V_DIM) * HEAD_K_DIM * NUM_V_HEADS);
    ggml_backend_tensor_get(rec, r.state.data(), 0, r.state.size() * sizeof(float));
    ggml_gallocr_free(alloc);
    ggml_free(g_ctx);
    return r;
}

void expect_same(const std::vector<float>& a, const std::vector<float>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-6f * (1.0f + std::fabs(a[i]))) << "i=" << i;
}

}  // namespace

TEST_F(DeltaNetLayerTest, MergedProjectionsRunTwoMatmulsLessForOneToken) {
    MergedWeights w;
    const DnRun split  = run_dn(backend_, w, 1, DeltaNetShape{});
    const DnRun merged = run_dn(backend_, w, 1, DeltaNetShape{w.qkvz, w.ba});
    EXPECT_EQ(split.n_mul_mat, 5);          // qkv, z, beta, alpha, out
    EXPECT_EQ(merged.n_mul_mat, 3);         // qkv+z, beta+alpha, out
    expect_same(split.out, merged.out);
    expect_same(split.state, merged.state);
}

TEST_F(DeltaNetLayerTest, MergedProjectionsAreIgnoredForMultiTokenPasses) {
    // The views of a multi-token merged output are not contiguous; prefill
    // keeps the original four projection matmuls.
    MergedWeights w;
    const DnRun split  = run_dn(backend_, w, 3, DeltaNetShape{});
    const DnRun merged = run_dn(backend_, w, 3, DeltaNetShape{w.qkvz, w.ba});
    EXPECT_EQ(merged.n_mul_mat, 5);
    EXPECT_EQ(split.ops, merged.ops);
    expect_same(split.out, merged.out);
}

TEST_F(DeltaNetLayerTest, StateWriteBackCopiesThePlainGdnView) {
    MergedWeights w;
    for (const int n_tokens : {1, 3}) {
        SCOPED_TRACE("n_tokens=" + std::to_string(n_tokens));
        const DnRun run = run_dn(backend_, w, n_tokens, DeltaNetShape{});
        // The copy's source is the view of the gdn result itself, not a reshape
        // of it (the backend fuses only the plain view).
        EXPECT_EQ(run.state_cpy_src_op, GGML_OP_VIEW);
        EXPECT_EQ(run.state_cpy_view_src_op, GGML_OP_GATED_DELTA_NET);
        EXPECT_EQ(run.state_cpy_view_offs, run.gdn_tail_offs);    // the snapshot tail, as the fusion requires
    }
}

TEST_F(DeltaNetLayerTest, MergedProjectionWithWrongRowsFailsLoud) {
    MergedWeights w;
    ggml_tensor* bad = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, N_EMBD, CONV_CHANNELS + D_INNER - 1);
    try {
        run_dn(backend_, w, 1, DeltaNetShape{bad, nullptr});
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("w_qkvz"), std::string::npos) << m;
        EXPECT_NE(m.find("expected " + std::to_string(CONV_CHANNELS + D_INNER)), std::string::npos) << m;
        EXPECT_NE(m.find("actual " + std::to_string(CONV_CHANNELS + D_INNER - 1)), std::string::npos) << m;
    }
}

// ── Deferred write + commit (copy speculation) ────────────────────────────────

namespace {

struct DeferRig {
    Weights w = make_weights(0.01f);
    ggml_backend_t be;
    DeltaNetState state;
    explicit DeferRig(ggml_backend_t backend) : be(backend), state(make_dn_state(backend)) {
        state.enable_staging(8, 3);
        // A non-zero start, so a commit that started from zeros would show.
        std::vector<float> rec(state.rec_slot_floats()), conv(state.conv_slot_floats());
        for (size_t i = 0; i < rec.size(); ++i) rec[i] = 0.001f * static_cast<float>(i % 17);
        for (size_t i = 0; i < conv.size(); ++i) conv[i] = 0.01f * static_cast<float>(i % 5);
        state.set_recurrent(0, 0, rec.data());
        state.set_conv(0, 0, conv.data());
    }
    ~DeferRig() { ggml_free(w.ctx); }

    static std::vector<float> token(int t) {
        std::vector<float> x(N_EMBD);
        for (int i = 0; i < N_EMBD; ++i) x[i] = 0.05f * static_cast<float>((i * 7 + t * 13) % 11) - 0.2f;
        return x;
    }

    // One pass over tokens [0, n); staged or writing. Returns the output.
    std::vector<float> pass(int n, bool staged, uint32_t group = 0, uint32_t row0 = 0, int first = 0) {
        ggml_init_params gp{4096 * ggml_tensor_overhead() + 32 * 1024 * 1024, nullptr, false};
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, n);
        for (int t = 0; t < n; ++t) {
            const std::vector<float> x = token(first + t);
            std::memcpy(static_cast<float*>(inp->data) + t * N_EMBD, x.data(), N_EMBD * sizeof(float));
        }
        const DeltaNetStage st = state.stage(0, group, row0);
        ggml_tensor* out = build_deltanet_layer(ctx, gf, inp, &state, 0, 0, n,
            w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log, w.conv, w.norm, w.out,
            N_EMBD, D_INNER, HEAD_K_DIM, NUM_K_HEADS, NUM_V_HEADS, HEAD_V_DIM,
            CONV_CHANNELS, CONV_KERNEL, 1e-6f, 0, DeltaNetOutGate::Silu, DeltaNetShape{},
            staged ? &st : nullptr);
        ggml_build_forward_expand(gf, out);
        compute(gf);
        std::vector<float> r(ggml_nelements(out));
        std::memcpy(r.data(), out->data, r.size() * sizeof(float));
        ggml_free(ctx);
        return r;
    }

    void commit(int n_staged, int keep, uint32_t group = 0, uint32_t row0 = 0) {
        ggml_init_params gp{4096 * ggml_tensor_overhead() + 32 * 1024 * 1024, nullptr, false};
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
        build_deltanet_commit(ctx, gf, &state, 0, 0, n_staged, keep, group, row0);
        compute(gf);
        ggml_free(ctx);
    }

    // One replaying pass over tokens [first, first + n), after `keep` pending ones.
    std::vector<float> replay_pass(int first, int n, int keep) {
        ggml_init_params gp{4096 * ggml_tensor_overhead() + 32 * 1024 * 1024, nullptr, false};
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
        ggml_tensor* inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, n);
        for (int t = 0; t < n; ++t) {
            const std::vector<float> x = token(first + t);
            std::memcpy(static_cast<float*>(inp->data) + t * N_EMBD, x.data(), N_EMBD * sizeof(float));
        }
        DeltaNetReplay r = state.replay(0);
        r.n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        r.cols  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, CONV_KERNEL - 1);
        static_cast<int32_t*>(r.n_rep->data)[0] = keep;
        for (int i = 0; i < CONV_KERNEL - 1; ++i) static_cast<int32_t*>(r.cols->data)[i] = keep + i;
        ggml_tensor* out = build_deltanet_layer(ctx, gf, inp, &state, 0, 0, n,
            w.qkv, w.gate, w.beta, w.a, w.dt_bias, w.a_log, w.conv, w.norm, w.out,
            N_EMBD, D_INNER, HEAD_K_DIM, NUM_K_HEADS, NUM_V_HEADS, HEAD_V_DIM,
            CONV_CHANNELS, CONV_KERNEL, 1e-6f, 0, DeltaNetOutGate::Silu, DeltaNetShape{}, nullptr, &r);
        ggml_build_forward_expand(gf, out);
        compute(gf);
        std::vector<float> o(ggml_nelements(out));
        std::memcpy(o.data(), out->data, o.size() * sizeof(float));
        ggml_free(ctx);
        return o;
    }

    void replay_commit(int keep) {
        ggml_init_params gp{4096 * ggml_tensor_overhead() + 32 * 1024 * 1024, nullptr, false};
        ggml_context* ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
        build_deltanet_replay_commit(ctx, gf, &state, 0, 0, keep);
        compute(gf);
        ggml_free(ctx);
    }

    void compute(ggml_cgraph* gf) {
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_graph_compute(be, gf);
        ggml_gallocr_free(alloc);
    }

    std::pair<std::vector<float>, std::vector<float>> read() const {
        std::vector<float> rec(state.rec_slot_floats()), conv(state.conv_slot_floats());
        state.get_recurrent(0, 0, rec.data());
        state.get_conv(0, 0, conv.data());
        return {rec, conv};
    }
};

}  // namespace

TEST_F(DeltaNetLayerTest, CommitEqualsAPassOverTheKeptTokens) {
    for (const int n : {1, 2, 5, 8}) {
        for (int keep = 1; keep <= n; ++keep) {
            SCOPED_TRACE("n=" + std::to_string(n) + " keep=" + std::to_string(keep));
            DeferRig plain(backend_), deferred(backend_);
            const auto start = deferred.read();
            const std::vector<float> want_out = plain.pass(keep, false);
            const std::vector<float> got_out  = deferred.pass(n, true);
            EXPECT_EQ(deferred.read(), start) << "a staged pass wrote the state";
            // The outputs of the first `keep` tokens do not depend on later ones.
            for (size_t i = 0; i < want_out.size(); ++i) ASSERT_NEAR(got_out[i], want_out[i], 1e-5f) << i;
            deferred.commit(n, keep);
            const auto a = plain.read(), b = deferred.read();
            for (size_t i = 0; i < a.first.size(); ++i) ASSERT_NEAR(b.first[i], a.first[i], 1e-5f) << "rec " << i;
            for (size_t i = 0; i < a.second.size(); ++i) ASSERT_EQ(b.second[i], a.second[i]) << "conv " << i;
        }
    }
}

// A multi-slot pass stages each slot at its own row and conv offset.
TEST_F(DeltaNetLayerTest, CommitAtARowOffsetEqualsAPassOverTheKeptTokens) {
    for (const uint32_t group : {0u, 1u, 2u}) {
        for (const uint32_t row0 : {0u, 3u}) {
            for (int keep = 1; keep <= 5; ++keep) {
                SCOPED_TRACE("group=" + std::to_string(group) + " row0=" + std::to_string(row0) + " keep=" + std::to_string(keep));
                DeferRig plain(backend_), deferred(backend_);
                plain.pass(keep, false);
                deferred.pass(5, true, group, row0);
                deferred.commit(5, keep, group, row0);
                const auto a = plain.read(), b = deferred.read();
                for (size_t i = 0; i < a.first.size(); ++i) ASSERT_NEAR(b.first[i], a.first[i], 1e-5f) << "rec " << i;
                for (size_t i = 0; i < a.second.size(); ++i) ASSERT_EQ(b.second[i], a.second[i]) << "conv " << i;
            }
        }
    }
}

// Rounds in a row, each running the words the round before kept: the outputs of every round and the
// final state are those of a staged pass and a commit per round.
TEST_F(DeltaNetLayerTest, ReplayInTheNextPassEqualsACommitPerPass) {
    const std::vector<std::pair<int, int>> rounds{{5, 2}, {3, 3}, {8, 1}, {1, 1}, {8, 8}, {4, 3}};   // {words, kept}
    DeferRig two(backend_), one(backend_);
    one.state.enable_replay(8);
    one.state.seed_replay(0);
    int at = 0, pending = 0;
    for (const auto& [n, keep] : rounds) {
        SCOPED_TRACE("n=" + std::to_string(n) + " keep=" + std::to_string(keep) + " pending=" + std::to_string(pending));
        const auto before = two.read();
        const std::vector<float> want = two.pass(n, true, 0, 0, at);
        const std::vector<float> got  = one.replay_pass(at, n, pending);
        EXPECT_EQ(got, want);
        EXPECT_EQ(one.read().first, before.first) << "the state is not the one this pass started from";
        two.commit(n, keep);
        pending = keep;
        at += keep;
    }
    one.replay_commit(pending);
    EXPECT_EQ(one.read(), two.read());
}

TEST_F(DeltaNetLayerTest, ReplayFailsLoud) {
    DeferRig rig(backend_);
    EXPECT_THROW(rig.state.replay(0), std::runtime_error);        // not enabled
    rig.state.enable_replay(8);
    rig.state.enable_replay(8);
    EXPECT_THROW(rig.state.enable_replay(4), std::runtime_error);
    EXPECT_THROW(rig.replay_pass(0, 9, 0), std::runtime_error);   // wider than the buffers
    EXPECT_THROW(rig.replay_commit(0), std::runtime_error);
    EXPECT_THROW(rig.replay_commit(9), std::runtime_error);
}

TEST_F(DeltaNetLayerTest, DeferredWriteFailsLoud) {
    DeferRig rig(backend_);
    ggml_init_params gp{1024 * 1024, nullptr, false};
    ggml_context* ctx = ggml_init(gp);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    EXPECT_THROW(build_deltanet_commit(ctx, gf, &rig.state, 0, 0, 4, 5), std::runtime_error);
    EXPECT_THROW(build_deltanet_commit(ctx, gf, &rig.state, 0, 0, 9, 2), std::runtime_error);
    EXPECT_THROW(rig.pass(9, true), std::runtime_error);
    ggml_free(ctx);
    DeltaNetState fresh = make_dn_state(backend_);
    EXPECT_THROW(fresh.stage(0), std::runtime_error);
}
