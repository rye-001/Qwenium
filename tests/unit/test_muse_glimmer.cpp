/**
 * test_muse_glimmer.cpp — the Muse Glimmer recipe (models/muse_glimmer).
 *
 * Without a model: config and inventory from hand-made metadata. With
 * MUSE_MODEL_PATH (15.7 GB, one model at a time): the config of the real file,
 * that reading a text at once, in two pieces, and word by word through the
 * decode graph ends in the same next words, and next-word scores against
 * llama.cpp. On a GPU with matrix units, pieces of 129 tokens and more multiply in
 * whole numbers, and F16 K/V rows are read by rule instead of a mask: the scores
 * are checked with F32 rows (masks) and with F16 (rule).
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "engine/model.h"
#include "../../src/models/forward_pass_base.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/muse_glimmer.h"
#include "../../src/session/slot_snapshot.h"

namespace {

ModelMetadata toy_metadata() {
    ModelMetadata m;
    m.architecture             = "muse-glimmer";
    m.block_count              = 4;
    m.attention_head_count     = 32;
    m.attention_head_count_kv  = 2;
    m.attention_key_length     = 128;
    m.embedding_length         = 6656;
    m.context_length           = 1048576;
    m.rms_norm_eps             = 1e-5f;
    m.rope_freq_base           = 500000.0f;
    m.raw_kv.set("muse-glimmer.logit_scale", 0.25f);
    m.raw_kv.set("muse-glimmer.final_logit_softcapping", 20.0f);
    m.raw_kv.set("muse-glimmer.attention.sliding_window", uint32_t{2048});
    m.raw_kv.set("muse-glimmer.attention.sliding_window_pattern",
                 std::vector<bool>{true, true, true, false});
    return m;
}

std::string error_of(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

int top(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

} // namespace

TEST(MuseGlimmerConfigTest, ReadsTheKeys) {
    const auto cfg = MuseGlimmerConfig::from_metadata(toy_metadata());
    EXPECT_EQ(cfg.n_head_kv, 2u);
    EXPECT_FLOAT_EQ(cfg.logit_scale, 0.25f);
    EXPECT_FLOAT_EQ(cfg.final_softcap, 20.0f);
    EXPECT_EQ(cfg.layer_window, (std::vector<uint32_t>{2048, 2048, 2048, 0}));
}

TEST(MuseGlimmerConfigTest, RefusesWhatTheGraphDoesNotCompute) {
    ModelMetadata two_bases = toy_metadata();
    two_bases.raw_kv.set("muse-glimmer.rope.freq_base_swa", 10000.0f);
    EXPECT_NE(error_of([&] { MuseGlimmerConfig::from_metadata(two_bases); }).find("rope.freq_base_swa"),
              std::string::npos);

    ModelMetadata short_pattern = toy_metadata();
    short_pattern.block_count = 5;
    EXPECT_NE(error_of([&] { MuseGlimmerConfig::from_metadata(short_pattern); }).find("expected 5"),
              std::string::npos);
}

TEST(MuseGlimmerConfigTest, InventoryNamesTheMissingTensor) {
    EXPECT_NE(error_of([] { validate_muse_glimmer_inventory(toy_metadata()); }).find("token_embd.weight"),
              std::string::npos);
}

// ── With the real model ──────────────────────────────────────────────────────

class MuseGlimmerModel : public ::testing::Test {
protected:
    void SetUp() override {
        const char* path = std::getenv("MUSE_MODEL_PATH");
        if (!path || !*path) GTEST_SKIP() << "MUSE_MODEL_PATH not set";
        register_builtin_models();
        model_.load_metadata(path);
    }
    Model model_;
};

TEST_F(MuseGlimmerModel, RealConfig) {
    const auto cfg = MuseGlimmerConfig::from_metadata(model_.get_metadata());
    EXPECT_EQ(cfg.n_layers, 52u);
    EXPECT_EQ(cfg.n_embd_head, 128u);
    EXPECT_EQ(cfg.sliding_window, 2048u);
    EXPECT_EQ(std::count(cfg.layer_window.begin(), cfg.layer_window.end(), 0u), 13);
    EXPECT_EQ(cfg.layer_window[3], 0u);
    EXPECT_NEAR(cfg.logit_scale, 0.196f, 1e-3f);
    EXPECT_NO_THROW(validate_muse_glimmer_inventory(model_.get_metadata()));
}

// One token through the decode graph, the way decode_step does it.
std::vector<float> decode_one(ForwardPassBase& fp, ggml_backend_sched_t sched, int32_t token, int pos, uint32_t slot = 0) {
    const std::vector<int32_t>  tokens = {token}, positions = {pos};
    const std::vector<uint32_t> slots  = {slot};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    ggml_backend_sched_alloc_graph(sched, gf);
    fp.set_decode_inputs(gf, tokens, slots, positions);
    ggml_backend_sched_graph_compute(sched, gf);
    fp.advance_cache(1, slot);
    return fp.get_output_logits(gf);
}

TEST_F(MuseGlimmerModel, OnePieceTwoPiecesAndDecodeAgree) {
    model_.load_tensors();
    auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/256, /*max_batch=*/2);
    ggml_backend_sched_t sched = model_.get_scheduler();

    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 59; ++i) text.push_back(1000 + 37 * i);
    const std::vector<float> whole = fp->run_prefill(text, 0, 0, sched);
    ASSERT_EQ(whole.size(), model_.get_metadata().vocab_size);
    EXPECT_LE(*std::max_element(whole.begin(), whole.end()), 20.0f);   // the soft cap

    fp->clear_slot(0);
    fp->feed_tokens({text.begin(), text.begin() + 25}, 0, sched);
    const std::vector<float> two = fp->run_prefill({text.begin() + 25, text.end()}, 25, 0, sched);

    // Word by word: the decode graph and a one-token prefill run the same
    // kernels, so they must agree in every bit.
    const std::vector<int32_t> head(text.begin(), text.begin() + 50);
    fp->clear_slot(0);
    fp->run_prefill(head, 0, 0, sched);
    std::vector<float> decoded;
    for (int i = 50; i < 60; ++i) decoded = decode_one(*fp, sched, text[i], i);
    fp->clear_slot(0);
    fp->run_prefill(head, 0, 0, sched);
    std::vector<float> stepped;
    for (int i = 50; i < 60; ++i) stepped = fp->run_prefill({text[i]}, i, 0, sched);
    EXPECT_EQ(decoded, stepped);

    // The same behind a longer history and with F16 rows, where attention works by rule.
    auto f16 = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/256, /*max_batch=*/2, GGML_TYPE_F16);
    std::vector<int32_t> longer = text;
    longer.insert(longer.end(), text.begin() + 1, text.end());
    longer.insert(longer.end(), text.begin() + 1, text.end());
    const int n = static_cast<int>(longer.size());
    std::vector<float> last[2];
    for (const bool decode : {false, true}) {
        f16->clear_slot(0);
        f16->feed_tokens({longer.begin(), longer.end() - 4}, 0, sched);
        for (int i = n - 4; i < n; ++i)
            last[decode] = decode ? decode_one(*f16, sched, longer[i], i) : f16->run_prefill({longer[i]}, i, 0, sched);
    }
    EXPECT_EQ(last[0], last[1]);

    // Other batch sizes use other Metal kernels: the last digits differ, the
    // next word must not.
    for (const std::vector<float>& other : {two, decoded}) {
        EXPECT_EQ(top(other), top(whole));
        float worst = 0.0f;
        for (size_t i = 0; i < whole.size(); ++i) worst = std::max(worst, std::fabs(other[i] - whole[i]));
        EXPECT_LT(worst, 0.3f);
    }
}

// A prompt pass that stops early (a client reading attention) may not leave out a layer the drafter
// reads: its ring rows would count as written and hold something else.
TEST_F(MuseGlimmerModel, AStopBelowADrafterLayerIsRefused) {
    model_.load_tensors();
    ggml_backend_sched_t sched = model_.get_scheduler();
    auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/512, /*max_batch=*/1, GGML_TYPE_F16);
    const std::vector<int32_t> tokens = {5, 6, 7, 8, 9, 10, 11, 12};
    fp->set_truncate_after_layer(27);
    EXPECT_NO_THROW(fp->feed_tokens(tokens, 0, sched)) << "no drafter: nothing is left out";
    fp->clear_slot(0);
    dynamic_cast<IFeatureTaps&>(*fp).enable_feature_taps(FeatureTapKind::LayerInput, {2, 50}, /*ring_rows=*/256);
    try {
        fp->feed_tokens(tokens, 0, sched);
        ADD_FAILURE() << "a stop after layer 27 with layer 50 tapped expected refused, actual accepted";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("at least 50"), std::string::npos) << e.what();
    }
    EXPECT_EQ(fp->get_cache_pos(0), 0u);
    fp->set_truncate_after_layer(50);
    EXPECT_NO_THROW(fp->feed_tokens(tokens, 0, sched));
}

// Guesses: a check returns the scores of every position, as word by word; the commit
// leaves the slot where the last kept word stands, and the wrong rows behind it do no
// harm. The taps then hold the layer inputs of the kept words.
TEST_F(MuseGlimmerModel, AChecksScoresAndItsCommit) {
    model_.load_tensors();
    ggml_backend_sched_t sched = model_.get_scheduler();
    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 219; ++i) text.push_back(1000 + 37 * (i % 90));
    constexpr int kPast = 200, kRight = 5;
    const size_t vocab = model_.get_metadata().vocab_size;
    const auto far = [](const float* a, const float* b, size_t n) {
        float worst = 0.0f;
        for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
        return worst;
    };
    const auto ring_rows = [](FeatureRing& ring, uint32_t layer, uint32_t first, uint32_t n) {
        std::vector<ggml_fp16_t> half(static_cast<size_t>(n) * ring.width());
        ggml_backend_tensor_get(ring.layer(layer), half.data(), ring.column(0, first) * ring.layer(layer)->nb[1], half.size() * sizeof(ggml_fp16_t));
        std::vector<float> out(half.size());
        ggml_fp16_to_fp32_row(half.data(), out.data(), static_cast<int64_t>(half.size()));
        return out;
    };

    std::vector<float> stepped[2], after[2], rows[2];   // [0] word by word, [1] guessed
    for (const bool guessed : {false, true}) {
        auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/512, /*max_batch=*/1, GGML_TYPE_F16);
        auto* taps = dynamic_cast<IFeatureTaps*>(fp.get());
        ASSERT_NE(taps, nullptr);
        EXPECT_FALSE(taps->supports_feature_tap(FeatureTapKind::AttnInput));
        taps->enable_feature_taps(FeatureTapKind::LayerInput, {2, 50}, /*ring_rows=*/256);
        fp->feed_tokens({text.begin(), text.begin() + kPast}, 0, sched);
        if (guessed) {
            std::vector<int32_t> fed(text.begin() + kPast, text.begin() + kPast + 8);
            for (int i = kRight; i < 8; ++i) fed[i] = 7;   // the last three are wrong
            const std::vector<float> all = fp->verify_tokens(fed, 0, sched);
            ASSERT_EQ(all.size(), 8 * vocab);
            stepped[1].assign(all.begin(), all.begin() + kRight * vocab);
            EXPECT_THROW(fp->feed_tokens({7}, 0, sched, kPast + 8), std::runtime_error) << "a pass before the commit";
            EXPECT_THROW(fp->commit_verified(9, 0, sched), std::runtime_error);
            fp->commit_verified(kRight, 0, sched);
            EXPECT_THROW(fp->commit_verified(1, 0, sched), std::runtime_error) << "committed once";
            EXPECT_THROW(fp->verify_tokens(std::vector<int32_t>(17, 7), 0, sched), std::runtime_error);
        } else {
            for (int i = 0; i < kRight; ++i) {
                const std::vector<float> one = decode_one(*fp, sched, text[kPast + i], kPast + i);
                stepped[0].insert(stepped[0].end(), one.begin(), one.end());
            }
        }
        EXPECT_EQ(fp->get_cache_pos(0), static_cast<uint32_t>(kPast + kRight));
        EXPECT_EQ(taps->feature_ring()->range(0).hi, static_cast<uint32_t>(kPast + kRight));
        rows[guessed] = ring_rows(*taps->feature_ring(), 1, kPast - 3, 3 + kRight);
        after[guessed] = decode_one(*fp, sched, text[kPast + kRight], kPast + kRight);
    }
    for (int i = 0; i < kRight; ++i) {
        const float* a = stepped[0].data() + i * vocab;
        const float* b = stepped[1].data() + i * vocab;
        EXPECT_EQ(std::max_element(a, a + vocab) - a, std::max_element(b, b + vocab) - b) << "word " << i;
        EXPECT_LT(far(a, b, vocab), 0.3f) << "word " << i;
    }
    EXPECT_EQ(top(after[0]), top(after[1]));
    EXPECT_LT(far(after[0].data(), after[1].data(), vocab), 0.3f) << "the next word after the commit";
    double num = 0, den = 0;
    for (size_t i = 0; i < rows[0].size(); ++i) {
        num += (rows[0][i] - rows[1][i]) * (rows[0][i] - rows[1][i]);
        den += rows[0][i] * rows[0][i];
    }
    EXPECT_GT(den, 0.0);
    EXPECT_LT(std::sqrt(num / den), 1.0e-2) << "the tapped layer inputs";
}

// A chat longer than the window memory (6,142 rows): the slot written back from its stored
// spans, the one rewound with a checkpoint and the one that writes beside another slot
// all go on as the slot itself.
TEST_F(MuseGlimmerModel, StoredRewoundAndSharedSlotsGoOnTheSame) {
    model_.load_tensors();
    ggml_backend_sched_t sched = model_.get_scheduler();
    auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/16384, /*max_batch=*/2, GGML_TYPE_F16);
    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 8300; ++i) text.push_back(1000 + (i * 7919) % 50021);
    const auto feed = [&](int from, int to, uint32_t slot) {
        fp->feed_tokens({text.begin() + from, text.begin() + to}, slot, sched, from);
    };

    // Nodes as the server saves them: on the 2,048 grid and at odd ends. Row 0 is the BOS.
    std::vector<qinf::snapshot::SlotSpan> spans;
    const std::vector<int> ends = {2047, 4095, 6143, 7000, 7031, 8191};   // BOS-free
    int at = 0;
    for (const int end : ends) {
        feed(at == 0 ? 0 : at + 1, end + 1, 0);
        spans.push_back(qinf::snapshot::capture_span(*fp, 0, 200000, at, end));
        EXPECT_TRUE(spans.back().state.empty()) << "everything a slot needs is in its rows";
        at = end;
    }
    EXPECT_LT(spans[3].rows.size(), size_t{857} * 52 * 1024 + 1);
    EXPECT_LT(spans[0].rows.size(), spans[1].rows.size() + 2048 * 13 * 1024);
    std::vector<CheckpointedState*> states = fp->checkpointed_states();
    ASSERT_EQ(states.size(), 1u);
    const CheckpointId saved = states[0]->checkpoint(0);
    const int here = ends.back() + 1;
    const std::vector<float> want = fp->run_prefill({text.begin() + here, text.begin() + here + 40}, here, 0, sched);

    feed(0, 300, 1);   // slot 1 held something else
    fp->clear_slot(1);
    at = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        const std::vector<int32_t> tokens(text.begin() + at + 1, text.begin() + ends[i] + 1);
        qinf::snapshot::load_span(*fp, 1, 200000, at, tokens, spans[i].rows, i + 1 == ends.size() ? &spans[i].state : nullptr);
        at = ends[i];
    }
    ASSERT_EQ(fp->get_cache_pos(1), static_cast<uint32_t>(here));
    EXPECT_EQ(fp->run_prefill({text.begin() + here, text.begin() + here + 40}, here, 1, sched), want) << "from the store";

    for (int i = 0; i < 3; ++i) fp->feed_tokens({text.begin(), text.begin() + 2048}, 0, sched, static_cast<int>(fp->get_cache_pos(0)));
    EXPECT_THROW(fp->set_cache_pos(here, 0), std::runtime_error) << "its rows are gone";
    states[0]->restore(saved);
    fp->set_cache_pos(here, 0);
    EXPECT_EQ(fp->run_prefill({text.begin() + here, text.begin() + here + 40}, here, 0, sched), want) << "from a checkpoint";
    states[0]->release(saved);

    // Slot 0 (8,232 rows) and a short slot 1 write together, then slot 0 alone.
    const int p0 = here + 40;
    fp->clear_slot(1);
    feed(0, 20, 1);
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp->build_decoding_graph({text[p0], text[20]}, {0, 1}, {p0, 20});
    ggml_backend_sched_alloc_graph(sched, gf);
    fp->set_decode_inputs(gf, {text[p0], text[20]}, {0, 1}, {p0, 20});
    ggml_backend_sched_graph_compute(sched, gf);
    const std::vector<float> both = fp->get_output_logits(gf);
    const size_t vocab = model_.get_metadata().vocab_size;
    ASSERT_EQ(both.size(), 2 * vocab);
    for (const uint32_t slot : {0u, 1u}) {
        const int p = slot == 0 ? p0 : 20;
        const std::vector<float> alone = fp->run_prefill({text[p]}, p, slot, sched);
        const float* got = both.data() + slot * vocab;
        EXPECT_EQ(std::max_element(got, got + vocab) - got, top(alone)) << "slot " << slot;
        float worst = 0.0f;
        for (size_t i = 0; i < vocab; ++i) worst = std::max(worst, std::fabs(got[i] - alone[i]));
        EXPECT_LT(worst, 0.3f) << "slot " << slot;
    }
}

// One check over two chats, a long one behind its window memory and a short one, with
// different numbers of guesses: the scores of each as its own check gives them, the
// commits apart, the taps of both in their own rows. With and without masks (slot 1 is
// first shorter than attention by rule wants, then longer).
TEST_F(MuseGlimmerModel, ACheckSharedByTwoChats) {
    model_.load_tensors();
    ggml_backend_sched_t sched = model_.get_scheduler();
    const size_t vocab = model_.get_metadata().vocab_size;
    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 7000; ++i) text.push_back(1000 + (i * 7919) % 50021);
    auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/8192, /*max_batch=*/2, GGML_TYPE_F16);
    auto* taps = dynamic_cast<IFeatureTaps*>(fp.get());
    ASSERT_NE(taps, nullptr);
    taps->enable_feature_taps(FeatureTapKind::LayerInput, {2, 50}, /*ring_rows=*/256);
    const auto rows = [&](uint32_t slot, uint32_t first, uint32_t n) {
        FeatureRing& ring = *taps->feature_ring();
        std::vector<ggml_fp16_t> half(static_cast<size_t>(n) * ring.width());
        for (uint32_t i = 0; i < n; ++i)
            ggml_backend_tensor_get(ring.layer(1), half.data() + static_cast<size_t>(i) * ring.width(), ring.column(slot, first + i) * ring.layer(1)->nb[1], ring.width() * sizeof(ggml_fp16_t));
        std::vector<float> out(half.size());
        ggml_fp16_to_fp32_row(half.data(), out.data(), static_cast<int64_t>(half.size()));
        return out;
    };
    int at[2] = {6500, 60};
    for (int from = 0; from < at[0]; from += 2048) fp->feed_tokens({text.begin() + from, text.begin() + std::min(at[0], from + 2048)}, 0, sched, from);
    fp->feed_tokens({text.begin(), text.begin() + at[1]}, 1, sched);
    for (const int short_rows : {60, 200}) {
        if (at[1] < short_rows) {
            fp->feed_tokens({text.begin() + at[1], text.begin() + short_rows}, 1, sched, at[1]);
            at[1] = short_rows;
        }
        const int n[2] = {5, 3}, keep[2] = {2, 3};
        std::vector<float> alone[2], tapped[2];
        std::vector<ForwardPassBase::VerifyRequest> ask;
        for (uint32_t s : {0u, 1u}) {
            ask.push_back({s, {text.begin() + at[s], text.begin() + at[s] + n[s]}});
            alone[s] = fp->verify_tokens(ask[s].tokens, s, sched);
            tapped[s] = rows(s, at[s], n[s]);
            fp->set_cache_pos(at[s], s);
        }
        const std::vector<float> both = fp->verify_batch(ask, sched);
        ASSERT_EQ(both.size(), 8 * vocab);
        EXPECT_THROW(fp->verify_tokens({7}, 0, sched), std::runtime_error) << "a check before the commit";
        EXPECT_THROW(fp->commit_batch({2}, sched), std::runtime_error) << "one entry for two chats";
        EXPECT_THROW(fp->commit_batch({6, 1}, sched), std::runtime_error) << "more than was checked";
        for (int s = 0, row = 0; s < 2; ++s) {
            for (int i = 0; i < n[s]; ++i, ++row) {
                const float *a = alone[s].data() + i * vocab, *b = both.data() + row * vocab;
                float worst = 0.0f;
                for (size_t k = 0; k < vocab; ++k) worst = std::max(worst, std::fabs(a[k] - b[k]));
                EXPECT_LT(worst, 0.3f) << "chat " << s << ", word " << i;
                EXPECT_EQ(std::max_element(a, a + vocab) - a, std::max_element(b, b + vocab) - b) << "chat " << s << ", word " << i;
            }
            const std::vector<float> now = rows(s, at[s], n[s]);
            double num = 0, den = 0;
            for (size_t i = 0; i < now.size(); ++i) {
                num += (now[i] - tapped[s][i]) * (now[i] - tapped[s][i]);
                den += now[i] * now[i];
            }
            EXPECT_GT(den, 0.0);
            EXPECT_LT(std::sqrt(num / den), 1.0e-2) << "the tapped layer inputs of chat " << s;
        }
        fp->commit_batch({static_cast<uint32_t>(keep[0]), static_cast<uint32_t>(keep[1])}, sched);
        EXPECT_THROW(fp->commit_batch({1, 1}, sched), std::runtime_error) << "committed once";
        for (int s : {0, 1}) EXPECT_EQ(fp->get_cache_pos(s), static_cast<uint32_t>(at[s] += keep[s]));
    }
    EXPECT_THROW(fp->verify_batch({{0, {7}}, {0, {7}}}, sched), std::runtime_error) << "a chat twice";
    EXPECT_THROW(fp->verify_batch({{0, std::vector<int32_t>(9, 7)}, {1, std::vector<int32_t>(8, 7)}}, sched), std::runtime_error) << "17 tokens";
    EXPECT_THROW(fp->verify_batch({{0, {7}}, {1, {}}}, sched), std::runtime_error) << "nothing to check";
}

// Second options: every word of a tree is scored as if its branch were the text, the branch that
// was drawn stays, and the chat goes on as if it had been fed as a row. Alone and beside another chat.
TEST_F(MuseGlimmerModel, ACheckWithSecondOptions) {
    model_.load_tensors();
    ggml_backend_sched_t sched = model_.get_scheduler();
    const size_t vocab = model_.get_metadata().vocab_size;
    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 7000; ++i) text.push_back(1000 + (i * 7919) % 50021);
    auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/8192, /*max_batch=*/3, GGML_TYPE_F16);
    auto* taps = dynamic_cast<IFeatureTaps*>(fp.get());
    ASSERT_NE(taps, nullptr);
    taps->enable_feature_taps(FeatureTapKind::LayerInput, {2, 50}, /*ring_rows=*/256);
    FeatureRing& ring = *taps->feature_ring();
    const auto tapped = [&](uint32_t slot, uint32_t first, uint32_t n) {
        std::vector<float> out;
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<ggml_fp16_t> half(ring.width());
            ggml_backend_tensor_get(ring.layer(1), half.data(), static_cast<size_t>(ring.column(slot, first + i)) * ring.layer(1)->nb[1], half.size() * sizeof(half[0]));
            for (ggml_fp16_t x : half) out.push_back(ggml_fp16_to_fp32(x));
        }
        return out;
    };
    const auto expect_same = [&](const float* a, const float* b, const std::string& where) {
        float worst = 0.0f;
        for (size_t k = 0; k < vocab; ++k) worst = std::max(worst, std::fabs(a[k] - b[k]));
        EXPECT_LT(worst, 0.3f) << where;
        EXPECT_EQ(std::max_element(a, a + vocab) - a, std::max_element(b, b + vocab) - b) << where;
    };
    // Slot 0 long (its window rows have moved), slot 1 short, slot 2 a scratch copy of either.
    const int past[2] = {6500, 300};
    for (uint32_t s : {0u, 1u})
        for (int from = 0; from < past[s]; from += 2048) fp->feed_tokens({text.begin() + from, text.begin() + std::min(past[s], from + 2048)}, s, sched, from);

    // 0 - 1 - 2, 0 - 3 - 4, 3 - 5: the third branch lies apart.
    const auto at = [&](int i) { return text[static_cast<size_t>(i)]; };
    const std::vector<int32_t> tokens = {at(3000), at(3001), at(3002), at(4001), at(4002), at(5002)};
    const std::vector<int32_t> parent = {-1, 0, 1, 0, 3, 3};
    const std::vector<std::vector<uint32_t>> branches = {{0, 1, 2}, {0, 3, 4}, {0, 3, 5}};
    for (const bool both : {false, true}) {
        // What plain rows give, slot by slot and branch by branch.
        std::vector<std::vector<float>> want[2];
        for (uint32_t s : {0u, 1u})
            for (const auto& b : branches) {
                std::vector<int32_t> row;
                for (uint32_t i : b) row.push_back(tokens[i]);
                want[s].push_back(fp->verify_tokens(row, s, sched));
                fp->set_cache_pos(static_cast<uint32_t>(past[s]), s);
            }
        std::vector<ForwardPassBase::VerifyRequest> ask = {{0, tokens, parent}};
        if (both) ask.push_back({1, tokens, parent});
        for (const auto& a : ask) ASSERT_TRUE(fp->can_verify_branches(a.slot));
        const std::vector<float> got = fp->verify_batch(ask, sched);
        ASSERT_EQ(got.size(), ask.size() * tokens.size() * vocab);
        for (size_t s = 0; s < ask.size(); ++s)
            for (size_t b = 0; b < branches.size(); ++b)
                for (size_t i = 0; i < 3; ++i)
                    expect_same(want[s][b].data() + i * vocab, got.data() + (s * tokens.size() + branches[b][i]) * vocab,
                                std::string(both ? "two chats" : "alone") + ", chat " + std::to_string(s) + ", branch " + std::to_string(b) + ", word " + std::to_string(i));
        EXPECT_THROW(fp->commit_paths({}, sched), std::runtime_error) << "no path";
        EXPECT_THROW(fp->commit_paths(std::vector<std::vector<uint32_t>>(ask.size(), {0, 3, 3}), sched), std::runtime_error) << "a word twice";
        EXPECT_THROW(fp->commit_paths(std::vector<std::vector<uint32_t>>(ask.size(), {0, 6}), sched), std::runtime_error) << "a word that was not checked";
        fp->commit_paths(std::vector<std::vector<uint32_t>>(ask.size(), branches[2]), sched);
        for (const auto& a : ask) {
            const uint32_t s = a.slot, end = static_cast<uint32_t>(past[s]) + 3;
            ASSERT_EQ(fp->get_cache_pos(s), end);
            const std::vector<float> rows = tapped(s, end - 3, 3);
            const std::vector<float> next = decode_one(*fp, sched, at(6000), static_cast<int>(end), s);
            fp->set_cache_pos(static_cast<uint32_t>(past[s]), s);
            fp->verify_tokens({tokens[0], tokens[3], tokens[5]}, s, sched);
            fp->commit_verified(3, s, sched);
            const std::vector<float> fed = tapped(s, end - 3, 3);
            expect_same(decode_one(*fp, sched, at(6000), static_cast<int>(end), s).data(), next.data(), "the next word of chat " + std::to_string(s));
            double num = 0, den = 0;
            for (size_t i = 0; i < fed.size(); ++i) num += (fed[i] - rows[i]) * (fed[i] - rows[i]), den += fed[i] * fed[i];
            EXPECT_GT(den, 0.0);
            EXPECT_LT(std::sqrt(num / den), 1.0e-2) << "the tapped layer inputs of chat " << s;
            fp->set_cache_pos(static_cast<uint32_t>(past[s]), s);
        }
    }
    // Too few rows for attention by rule: said before, refused when asked anyway.
    fp->feed_tokens({text.begin(), text.begin() + 50}, 2, sched);
    EXPECT_FALSE(fp->can_verify_branches(2));
    EXPECT_THROW(fp->verify_batch({{2, tokens, parent}}, sched), std::runtime_error);
    EXPECT_THROW(fp->verify_batch({{0, tokens, {-1, 0}}}, sched), std::runtime_error) << "a parent is missing";
    EXPECT_THROW(fp->verify_batch({{0, {7, 8}, {-1, 1}}}, sched), std::runtime_error) << "a word that follows itself";
    EXPECT_EQ(fp->verify_tokens({7}, 2, sched).size(), vocab) << "a refused check leaves nothing behind";
}

// Next-word scores against llama.cpp 6a1e889f7 (greedy top 4 of 202,048, same
// file, same pieces): 60 tokens of C++ said 40 times. The first piece is short;
// from the third on the window layers have lost sight of the start. Catches a
// wrong RoPE layout or rotation in the layers that see everything: one token
// alone does not, its position is 0.
TEST_F(MuseGlimmerModel, NextWordScoresMatchLlamaCpp) {
    model_.load_tensors();
    const std::vector<int32_t> words = {
        2751, 392, 744, 2587, 23792, 3571, 1625, 4407, 2751, 392, 744, 2587, 25, 10988, 1625,
        898, 2751, 392, 744, 2587, 1692, 3928, 1625, 898, 2751, 392, 744, 2587, 20496, 1625,
        4407, 2751, 440, 3928, 460, 2751, 440, 79, 5256, 460, 2751, 440, 67030, 1537, 460,
        2751, 440, 151605, 460, 2751, 440, 143031, 460, 2751, 440, 312, 1130, 1980, 96962, 9612};
    std::vector<int32_t> text = {200000};
    for (int i = 0; i < 40; ++i) text.insert(text.end(), words.begin(), words.end());

    struct Piece { int end; std::vector<std::pair<int32_t, float>> top4; };
    const std::vector<Piece> pieces = {
        {41,   {{2751, 18.635f}, {17995, 11.491f}, {7993, 11.091f}, {18883, 10.244f}}},
        {1065, {{460, 16.101f}, {2305, 4.898f}, {42, 3.339f}, {46154, 2.616f}}},
        {2089, {{460, 17.031f}, {2305, 5.119f}, {96962, 4.755f}, {46154, 4.290f}}},
        {2401, {{2751, 17.012f}, {368, 8.035f}, {198, 7.635f}, {15, 6.565f}}}};
    for (const ggml_type rows : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        for (const bool exact : {true, false}) {
            auto fp = create_forward_pass(model_, &model_.get_metadata(), /*context_len=*/2560, /*max_batch=*/1, rows);
            fp->set_output_hidden(exact);   // a pass that is looked into takes ggml's own kernels
            int pos = 0;
            for (const Piece& p : pieces) {
                const std::vector<float> scores = fp->run_prefill(
                    {text.begin() + pos, text.begin() + p.end}, pos, 0, model_.get_scheduler());
                pos = p.end;
                const std::string where = "after " + std::to_string(p.end) + ", rows " + ggml_type_name(rows) + (exact ? ", exact" : "");
                EXPECT_EQ(top(scores), p.top4[0].first) << where;
                // In whole numbers (8 bits) single scores move by up to about 1, the words' chances do not.
                for (const auto& [id, want] : p.top4) {
                    EXPECT_NEAR(scores[id], want, exact ? 0.25f : 1.5f) << "word " << id << " " << where;
                    EXPECT_NEAR(std::exp(scores[id] - scores[p.top4[0].first]), std::exp(want - p.top4[0].second), 0.01)
                        << "word " << id << ", chance against the first word's, " << where;
                }
            }
        }
    }
}
