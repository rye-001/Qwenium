// test_qwen4_readout.cpp — a client reads Qwen4's attention and stops its prompt pass early
// (engine/readout; models/qwen4, layers/qsa write_weights), on the real model.
//
// Qwen4 never forms its attention weights: the table is computed beside the layer. So it is
// checked against what the layer itself did, weights x V = qsa_attn.<il>, for every attention
// layer and head. The rest is what a client counts on: the scores keep their bits under a tap,
// a stop changes nothing below it, nothing leaks into the next request, and what cannot work
// is refused. The table without a model: test_qsa.cpp, Qsa.WeightTable*.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/graph_compute.h"
#include "engine/model.h"
#include "engine/readout.h"
#include "loader/tokenizer.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/qwen4.h"

namespace {

namespace ro = qinf::engine::readout;
using Tokens = std::vector<int32_t>;
using Tap = ForwardPassBase::AttentionTap;

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

constexpr uint32_t kCtx = 4096, kSlot = 1;   // the second of two slots: its rows do not begin at 0
constexpr int kMiddle = 19;                  // an attention layer with layers behind it

Model* g_model = nullptr;
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

class Qwen4Readout : public ::testing::Test {
protected:
    void SetUp() override {
        if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
        else GTEST_SKIP() << "model absent: " << model_path();
        if (!g_model) {
            register_builtin_models();
            g_model = new Model();
            g_model->load_metadata(model_path());
            g_model->set_mmap_weights(true);
            g_model->load_tensors();
        }
        std::ifstream in(std::string(QINF_SOURCE_DIR) + "/tests/fixtures/copy_spec_prompt.md", std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        text = g_model->get_tokenizer()->encode(ss.str());
        ASSERT_GT(text.size(), 8000u);
        sched = g_model->get_scheduler();
        fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, 2, GGML_TYPE_F16);
    }
    Tokens piece(size_t from, size_t n) const { return Tokens(text.begin() + from, text.begin() + from + n); }
    // The slot holding the first `past` tokens of the text, read as any request reads them.
    void fresh(uint32_t past) {
        fp->clear_slot(kSlot);
        fp->set_cache_pos(0, kSlot);
        if (past) fp->feed_tokens(piece(0, past), kSlot, sched, 0);
    }
    ro::Result read(uint32_t past, uint32_t n, const ro::Spec& spec) {
        return ro::prefill(*fp, sched, kSlot, static_cast<int>(past), piece(past, n), spec);
    }
    static std::vector<int> attention_layers() {
        std::vector<int> out;
        for (int il = 3; il < 40; il += 4) out.push_back(il);
        return out;
    }
    Tokens text;
    ggml_backend_sched_t sched = nullptr;
    std::unique_ptr<Qwen4ForwardPass> fp;
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> decode(Qwen4ForwardPass& fp, ggml_backend_sched_t sched, int32_t token) {
    const Tokens tokens{token}, positions{static_cast<int32_t>(fp.get_cache_pos(kSlot))};
    const std::vector<uint32_t> slots{kSlot};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(sched, gf), "test decode");
    std::vector<float> logits = fp.get_output_logits(gf);
    fp.advance_cache(1, kSlot);
    return logits;
}

// Short passes and long ones (other kernels from 32 tokens on), no complete block (3 tokens), a
// start inside a block, and more than 2,051 rows, where the picking leaves rows out.
TEST_F(Qwen4Readout, TableIsWhatTheLayerDid) {
    const std::vector<int> layers = attention_layers();
    struct Case { uint32_t past, n; };
    for (const Case c : {Case{0, 3}, Case{0, 20}, Case{0, 72}, Case{301, 72}, Case{2601, 20}, Case{2601, 72}}) {
        const std::string where = std::to_string(c.n) + " tokens after " + std::to_string(c.past);
        fresh(c.past);
        fp->set_attention_taps(layers);
        const Tokens tokens = piece(c.past, c.n);
        ggml_cgraph* gf = fp->build_prefill_graph(tokens, static_cast<int>(c.past), kSlot, false);
        fp->mark_attention_taps(gf);
        std::vector<ggml_tensor*> att;
        for (int il : layers) {
            att.push_back(ggml_graph_get_tensor(gf, ("qsa_attn." + std::to_string(il)).c_str()));
            ASSERT_NE(att.back(), nullptr);
            ggml_set_output(att.back());
        }
        fp->alloc_readback_graph(sched, gf);
        fp->set_prefill_inputs(gf, tokens, static_cast<int>(c.past));
        qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(sched, gf), "test tap");
        const std::vector<Tap> taps = fp->get_attention_taps(gf);
        fp->set_attention_taps({});
        fp->advance_cache(c.n, kSlot);
        ASSERT_EQ(taps.size(), layers.size());

        const int n_kv = static_cast<int>(c.past + c.n), T = static_cast<int>(c.n);
        double worst = 0, worst_sum = 0;
        int behind = 0, too_many = 0, left_out = 0;
        for (size_t i = 0; i < taps.size(); ++i) {
            const Tap& tap = taps[i];
            const int d = static_cast<int>(att[i]->ne[0]), H = tap.n_head;
            ASSERT_EQ(tap.n_kv, n_kv); ASSERT_EQ(tap.n_q, T); ASSERT_EQ(H, 16);
            std::vector<float> did(static_cast<size_t>(ggml_nelements(att[i])));
            ggml_backend_tensor_get(att[i], did.data(), 0, ggml_nbytes(att[i]));
            ggml_tensor* cache = fp->snapshot_kv_cache()->get_v_cache_tensor(static_cast<int>(i));
            const int width = static_cast<int>(cache->ne[0]), Hkv = width / d;
            std::vector<ggml_fp16_t> half(static_cast<size_t>(width) * n_kv);
            ggml_backend_tensor_get(cache, half.data(), kSlot * cache->nb[2], half.size() * sizeof(ggml_fp16_t));
            std::vector<float> V(half.size());
            ggml_fp16_to_fp32_row(half.data(), V.data(), static_cast<int64_t>(V.size()));
            double off = 0, largest = 0;
            for (int t = 0; t < T; ++t) {
                const int r = static_cast<int>(c.past) + t, complete = (r + 1) / 4;
                std::vector<char> block_read(static_cast<size_t>(n_kv / 4 + 1), 0);
                for (int h = 0; h < H; ++h) {
                    const float* w = tap.rows.data() + static_cast<size_t>(n_kv) * (t + static_cast<size_t>(T) * h);
                    double sum = 0;
                    std::vector<double> y(d, 0.0);
                    for (int j = 0; j < n_kv; ++j) {
                        if (w[j] == 0.0f) continue;
                        if (j > r) ++behind;
                        sum += w[j];
                        block_read[j / 4] = 1;
                        const float* v = V.data() + static_cast<size_t>(j) * width + static_cast<size_t>(h / (H / Hkv)) * d;
                        for (int k = 0; k < d; ++k) y[k] += static_cast<double>(w[j]) * v[k];
                    }
                    worst_sum = std::max(worst_sum, std::fabs(sum - 1.0));
                    const float* want = did.data() + static_cast<size_t>(d) * (h + static_cast<size_t>(H) * t);
                    for (int k = 0; k < d; ++k) {
                        off = std::max(off, std::fabs(y[k] - want[k]));
                        largest = std::max(largest, static_cast<double>(std::fabs(want[k])));
                    }
                }
                const int n_read = static_cast<int>(std::count(block_read.begin(), block_read.begin() + complete, 1));
                if (n_read > 512) ++too_many;
                if (n_read < complete) ++left_out;
            }
            worst = std::max(worst, off / largest);
        }
        printf("[table] %s: weights x V off by at most %.3f %% of the largest number, sums by %.1e\n", where.c_str(), 100 * worst, worst_sum);
        EXPECT_LT(worst, 0.01) << where;
        EXPECT_LT(worst_sum, 1e-3) << where;
        EXPECT_EQ(behind, 0) << where << ": weight on rows after the token";
        EXPECT_EQ(too_many, 0) << where << ": more than 512 blocks read";
        if (c.past > 2051) { EXPECT_EQ(left_out, static_cast<int>(layers.size()) * T) << where << ": every token leaves rows out"; }
    }
}

// 20, 72 and 300 tokens: below and above the lengths where a chunk takes the fast steps.
TEST_F(Qwen4Readout, ATapDoesNotChangeTheScores) {
    for (const uint32_t n : {20u, 72u, 300u}) {
        ro::Spec plain;
        plain.logits = true;
        ro::Spec tapped = plain;
        tapped.tap_layers = {kMiddle, 3};
        tapped.tap_heads  = {10, 0};
        fresh(100);
        const ro::Result want = read(100, n, plain);
        fresh(100);
        const ro::Result got = read(100, n, tapped);
        EXPECT_TRUE(same_bits(want.logits, got.logits)) << n << " tokens";
        ASSERT_EQ(got.taps.size(), 2u);
        EXPECT_EQ(got.taps[0].heads, (std::vector<int>{10, 0}));
        EXPECT_EQ(got.taps[0].n_kv, static_cast<int>(100 + n));
    }
}

TEST_F(Qwen4Readout, AStopChangesNothingBelowIt) {
    ro::Spec whole;
    whole.tap_layers = {kMiddle};
    ro::Spec cut = whole;
    cut.last_layer = kMiddle;
    ro::Spec cut_text;
    cut_text.last_layer = kMiddle;
    fresh(300);
    const ro::Result want = read(300, 72, whole);
    fresh(0);
    read(0, 300, cut_text);   // the text too is read by the first layers only
    const ro::Result got = read(300, 72, cut);
    ASSERT_EQ(want.taps.size(), 1u);
    ASSERT_EQ(got.taps.size(), 1u);
    EXPECT_TRUE(same_bits(want.taps[0].rows, got.taps[0].rows));

    // And it does stop there, in feed_tokens' passes as well (the same graph, without a head).
    fresh(0);
    fp->set_truncate_after_layer(kMiddle);
    ggml_cgraph* gf = fp->build_prefill_graph(piece(0, 72), 0, kSlot, false);
    EXPECT_NE(ggml_graph_get_tensor(gf, "qsa_attn.19"), nullptr);
    EXPECT_EQ(ggml_graph_get_tensor(gf, "qsa_attn.23"), nullptr);
    // A decode step ignores the stop, as on every recipe.
    fp->set_truncate_after_layer(-1);
    fresh(20);
    fp->set_truncate_after_layer(kMiddle);
    gf = fp->build_decoding_graph({7}, {kSlot}, {20});
    EXPECT_NE(ggml_graph_get_tensor(gf, "qsa_attn.39"), nullptr);
    fp->set_truncate_after_layer(-1);
}

// Prompt, decode steps and a check of guesses: the same bits before and after a tapped, cut pass.
TEST_F(Qwen4Readout, NothingLeaksIntoTheNextRequest) {
    const auto request = [&] {
        fresh(0);
        std::vector<float> all = fp->run_prefill(piece(0, 300), 0, kSlot, sched);
        for (int i = 0; i < 3; ++i) {
            const std::vector<float> l = decode(*fp, sched, text[300 + i]);
            all.insert(all.end(), l.begin(), l.end());
        }
        const std::vector<float> l = fp->verify_tokens(piece(303, 6), kSlot, sched);
        fp->commit_verified(6, kSlot, sched);
        all.insert(all.end(), l.begin(), l.end());
        return all;
    };
    const std::vector<float> before = request();
    fresh(0);
    ro::Spec spec;
    spec.last_layer = kMiddle;
    read(0, 200, spec);
    spec.tap_layers = {kMiddle};
    spec.tap_heads  = {10};
    read(200, 72, spec);
    EXPECT_EQ(fp->truncate_after_layer(), -1);
    EXPECT_TRUE(fp->attention_taps().empty());
    EXPECT_TRUE(same_bits(before, request()));
}

// A check of guesses reuses the prompt pass's builder; a stop or a tap left armed must not reach it.
TEST_F(Qwen4Readout, ChecksOfGuessesStayWhole) {
    const auto check = [&](bool armed) {
        fresh(300);
        if (armed) { fp->set_truncate_after_layer(kMiddle); fp->set_attention_taps({kMiddle}); }
        std::vector<float> l = fp->verify_tokens(piece(300, 6), kSlot, sched);
        fp->set_truncate_after_layer(-1);
        fp->set_attention_taps({});
        fp->commit_verified(6, kSlot, sched);
        return l;
    };
    const std::vector<float> want = check(false);
    EXPECT_TRUE(same_bits(want, check(true)));
}

// What the server runs in a long chat: checks on graphs kept from the check before (from 2,048 rows
// on), whose commit rides along in the next one. A client's cut and tapped passes in the OTHER slot
// come between two checks.
TEST_F(Qwen4Readout, AKeptCheckDoesNotSeeATappedPassInTheOtherSlot) {
    constexpr uint32_t kPast = 2200, kChat = 0;
    const auto chat = [&](bool between) {
        fp->clear_slot(kChat);
        fp->set_cache_pos(0, kChat);
        fp->feed_tokens(piece(0, kPast), kChat, sched, 0);
        std::vector<float> all;
        uint32_t at = kPast;
        for (int round = 0; round < 4; ++round) {
            const std::vector<float> l = fp->verify_tokens(piece(at, 6), kChat, sched);
            all.insert(all.end(), l.begin(), l.end());
            fp->commit_verified(3, kChat, sched);   // fewer than checked
            at += 3;
            if (!between) continue;
            fresh(0);
            ro::Spec spec;
            spec.last_layer = kMiddle;
            read(0, 200, spec);
            spec.tap_layers = {kMiddle};
            spec.tap_heads  = {10};
            EXPECT_EQ(read(200, 72, spec).taps.size(), 1u);
        }
        return all;
    };
    const std::vector<float> want = chat(false);
    const auto stats = fp->kept_verify_stats();
    EXPECT_GT(stats.hits, 0u) << "the case is about kept graphs: at least one check expected to reuse one";
    EXPECT_TRUE(same_bits(want, chat(true)));
}

// The tables are extra memory that is never given back: too large a pass is refused before it is
// built, and counts only the layers that get a table. Nothing of this size is allocated here.
TEST_F(Qwen4Readout, RefusesTablesOverTheLimit) {
    // 512 MiB / (16 heads x 4 bytes) = 8,388,608 rows x tokens.
    const auto build = [&](uint32_t row0, uint32_t n, const std::vector<int>& layers, int cut) -> std::string {
        fp->clear_slot(kSlot);
        fp->set_cache_pos(row0, kSlot);
        fp->set_attention_taps(layers);
        fp->set_truncate_after_layer(cut);
        std::string said;
        try { fp->build_prefill_graph(piece(0, n), static_cast<int>(row0), kSlot, false); }
        catch (const std::runtime_error& e) { said = e.what(); }
        fp->set_attention_taps({});
        fp->set_truncate_after_layer(-1);
        fp->clear_slot(kSlot);
        return said;
    };
    EXPECT_EQ(build(2048, 2048, {kMiddle}, -1), "") << "4,096 rows x 2,048 tokens: just the limit";
    const std::string over = build(2047, 2049, {kMiddle}, -1);
    EXPECT_NE(over.find("512 MiB"), std::string::npos) << over;
    EXPECT_NE(build(2048, 2048, {15, kMiddle}, -1).find("actual 1024 MiB"), std::string::npos) << "two tables";
    EXPECT_EQ(build(2048, 2048, {kMiddle, 23}, kMiddle), "") << "the second lies behind the stop: no table";
    EXPECT_EQ(build(2048, 2048, {}, -1), "") << "no tap, no limit";
}

TEST_F(Qwen4Readout, RefusesWhatCannotWork) {
    // A tap in a decode step: the table is not in that graph.
    fresh(20);
    ro::Spec tap;
    tap.tap_layers = {kMiddle};
    EXPECT_THROW(ro::decode(*fp, sched, kSlot, 20, 7, tap), std::runtime_error);
    ggml_backend_sched_reset(sched);
    // A layer without attention.
    ro::Spec delta = tap;
    delta.tap_layers = {kMiddle + 1};
    EXPECT_THROW(read(20, 10, delta), std::runtime_error);
    ggml_backend_sched_reset(sched);
    fp.reset();   // one at a time: each holds caches of its own

    const auto message = [&](const std::function<void()>& f) -> std::string {
        try { f(); } catch (const std::runtime_error& e) { return e.what(); }
        return "";
    };
    // A stop below a layer the drafter reads; at it is fine.
    fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, 2, GGML_TYPE_F16);
    fp->enable_feature_taps(FeatureTapKind::AttnInput, {12, 24}, 2304);
    ro::Spec cut;
    cut.last_layer = kMiddle;
    const std::string below = message([&] { read(0, 40, cut); });
    EXPECT_NE(below.find("truncate_after_layer"), std::string::npos) << below;
    EXPECT_NE(below.find("24"), std::string::npos) << below;
    EXPECT_EQ(fp->get_cache_pos(kSlot), 0u);
    cut.last_layer = 24;
    EXPECT_EQ(message([&] { read(0, 40, cut); }), "");
    fp.reset();

    // Any stop while the MTP head is on, where the file has one.
    fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, 2, GGML_TYPE_F16);
    if (const std::string absent = message([&] { fp->enable_mtp_head(2304); }); !absent.empty())
        GTEST_SKIP() << "all but the MTP refusal checked; no head in this file: " << absent;
    cut.last_layer = 38;
    EXPECT_NE(message([&] { read(0, 40, cut); }).find("MTP head"), std::string::npos);
    cut.last_layer = 39;   // the last layer: not a stop
    EXPECT_EQ(message([&] { read(0, 40, cut); }), "");
}

}  // namespace
