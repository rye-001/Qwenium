// DFlash2 drafter without a model: the selector walk and the file refusals.
#include <gtest/gtest.h>

#include "models/dflash2_drafter.h"

#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>

TEST(WalkSelector, FollowsThePredecessorItChose) {
    // 2 candidates, 2 positions. Position 0 picks candidate 1, so position 1
    // reads the row of predecessor 1, whose best is candidate 0.
    const std::vector<int32_t> cand{10, 11, 20, 21};
    const std::vector<float> scores{
        0.0f, 2.0f, 0.0f, 2.0f,     // position 0: every predecessor row the same
        0.0f, 9.0f, 3.0f, 0.0f};    // position 1: rows for predecessor 0 and 1
    const DraftGuess g = walk_selector(cand, scores, 2, 2);
    EXPECT_EQ(g.tokens, (std::vector<int32_t>{11, 20}));
    EXPECT_NEAR(g.probs[0], 1.0f / (1.0f + std::exp(-2.0f)), 1e-6f);
    EXPECT_NEAR(g.probs[1], 1.0f / (1.0f + std::exp(-3.0f)), 1e-6f);
}

// ── Drawn selector walk ─────────────────────────────────────────────────────

namespace {
// 3 candidates, 2 positions; the second position's row depends on the predecessor.
const std::vector<int32_t> kCand{10, 11, 12, 20, 21, 22};
const std::vector<float> kScores{
    1.0f, 0.0f, -1.0f,  1.0f, 0.0f, -1.0f,  1.0f, 0.0f, -1.0f,      // position 0
    3.0f, 0.0f, 0.0f,   0.0f, 3.0f, 0.0f,   0.0f, 0.0f, 3.0f};      // position 1, by predecessor
}  // namespace

TEST(WalkSelectorDrawn, PlanIsTheBestPathsProbabilityAndTokensComeFromTheSpread) {
    std::mt19937_64 rng(5);
    const SelectorDraw draw{&rng, 1.0f};
    const DraftGuess best = walk_selector(kCand, kScores, 3, 2);
    const DraftGuess g = walk_selector(kCand, kScores, 3, 2, &draw);
    ASSERT_EQ(g.spread.size(), 2u);
    ASSERT_EQ(g.plan.size(), 2u);
    EXPECT_EQ(g.plan, best.probs);          // what the match walk would carry
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_GT(qinf::dist_prob(g.spread[i], g.tokens[i]), 0.0);
        EXPECT_NEAR(g.probs[i], qinf::dist_prob(g.spread[i], g.tokens[i]), 1e-6);
    }
}

TEST(WalkSelectorDrawn, EachSpreadFollowsTheTokenDrawnBeforeIt) {
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        std::mt19937_64 rng(seed);
        const SelectorDraw draw{&rng, 1.0f};
        const DraftGuess g = walk_selector(kCand, kScores, 3, 2, &draw);
        const int pred = static_cast<int>(g.tokens[0] - 10);
        const float* row = kScores.data() + 9 + pred * 3;
        const qinf::TokenDist want = qinf::softmax_dist(kCand.data() + 3, row, 3, 1.0f);
        EXPECT_EQ(g.spread[1].ids, want.ids);
        for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(g.spread[1].probs[k], want.probs[k], 1e-6);
    }
}

TEST(WalkSelectorDrawn, FirstTokenFrequenciesFollowTheSpreadAtTheRequestsTemperature) {
    for (float temperature : {1.0f, 0.5f}) {
        std::mt19937_64 rng(77);
        const SelectorDraw draw{&rng, temperature};
        const qinf::TokenDist want = qinf::softmax_dist(kCand.data(), kScores.data(), 3, temperature);
        double count[3] = {};
        const int n = 60000;
        for (int i = 0; i < n; ++i) count[walk_selector(kCand, kScores, 3, 2, &draw).tokens[0] - 10] += 1;
        double chi2 = 0;
        for (int k = 0; k < 3; ++k) chi2 += (count[k] - n * want.probs[k]) * (count[k] - n * want.probs[k]) / (n * want.probs[k]);
        EXPECT_LT(chi2, 13.8) << "temperature " << temperature;   // 2 degrees of freedom, 0.001
    }
}

TEST(WalkSelectorDrawn, ADrawWithoutAGeneratorOrTemperatureIsRefused) {
    const SelectorDraw no_rng{nullptr, 1.0f};
    EXPECT_THROW(walk_selector(kCand, kScores, 3, 2, &no_rng), std::runtime_error);
    std::mt19937_64 rng(1);
    const SelectorDraw cold{&rng, 0.0f};
    EXPECT_THROW(walk_selector(kCand, kScores, 3, 2, &cold), std::runtime_error);
}

TEST(ShortHead, FirstIdsAndTheEndOfTheVocabulary) {
    const ShortHead h = ShortHead::of(248320);   // Qwen4
    EXPECT_FALSE(h.whole());
    EXPECT_EQ(h.rows(), ShortHead::kFirst + ShortHead::kLast);
    // Every row names one id, and exactly these ids are covered.
    std::vector<char> seen(h.vocab, 0);
    for (uint32_t r = 0; r < h.rows(); ++r) {
        const int32_t id = h.token_at(r);
        ASSERT_GE(id, 0);
        ASSERT_LT(id, static_cast<int32_t>(h.vocab));
        EXPECT_FALSE(seen[id]) << "id " << id << " twice";
        seen[id] = 1;
    }
    for (uint32_t id = 0; id < h.vocab; ++id) ASSERT_EQ(h.covers(static_cast<int32_t>(id)), seen[id] != 0) << "id " << id;
    EXPECT_EQ(h.token_at(0), 0);
    EXPECT_EQ(h.token_at(h.first), static_cast<int32_t>(h.vocab - h.last));
    EXPECT_EQ(h.token_at(h.rows() - 1), static_cast<int32_t>(h.vocab - 1));
    EXPECT_FALSE(h.covers(-1));
    EXPECT_FALSE(h.covers(static_cast<int32_t>(h.vocab)));
}

TEST(ShortHead, ASmallVocabularyIsScoredWhole) {
    for (const uint32_t vocab : {32000u, ShortHead::kFirst, ShortHead::kFirst + ShortHead::kLast}) {
        const ShortHead h = ShortHead::of(vocab);
        EXPECT_TRUE(h.whole()) << vocab;
        EXPECT_EQ(h.rows(), vocab);
        EXPECT_TRUE(h.covers(static_cast<int32_t>(vocab - 1)));
        EXPECT_EQ(h.token_at(vocab - 1), static_cast<int32_t>(vocab - 1));
    }
    EXPECT_FALSE(ShortHead::of(ShortHead::kFirst + ShortHead::kLast + 1).whole());
}

TEST(WalkSelector, WrongSizesAreRefused) {
    EXPECT_THROW(walk_selector({1, 2}, {0.0f}, 2, 1), std::runtime_error);
}

// ── Refusals ────────────────────────────────────────────────────────────────

static ModelMetadata good_drafter() {
    ModelMetadata m;
    m.architecture = "dflash";
    auto u = [&](const std::string& k, uint32_t v) { m.raw_kv.set("dflash." + k, v); };
    u("block_count", 1); u("embedding_length", 32); u("feed_forward_length", 48);
    u("attention.head_count", 2); u("attention.head_count_kv", 1); u("attention.key_length", 16);
    u("attention.value_length", 16); u("rope.dimension_count", 16); u("block_size", 8);
    u("attention.sliding_window", 64); u("conv_kernel_size", 2); u("conv_group_size", 16);
    u("selector_rank", 4); u("selector_top_k", 4); u("context_length", 1024);
    m.raw_kv.set("dflash.rope.freq_base", 10000.0f);
    m.raw_kv.set("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    m.raw_kv.set("dflash.attention.causal", true);
    m.raw_kv.set("dflash.target_layers", std::vector<uint32_t>{1, 2});
    m.raw_kv.set("dflash.target_feature_tap", std::string("attn_input"));
    m.raw_kv.set("tokenizer.ggml.mask_token_id", uint32_t{99});
    auto t = [&](const std::string& n, std::vector<uint64_t> shape) {
        TensorMetadata tm;
        tm.name = n;
        tm.shape = std::move(shape);
        m.tensor_inventory[n] = tm;
    };
    t("fc.weight", {64, 32}); t("enc.output_norm.weight", {32}); t("output_norm.weight", {32});
    t("selector_hidden.weight", {32, 4}); t("selector_predecessor.weight", {4, 100});
    t("selector_successor.weight", {4, 100});
    const std::string b = "blk.0.";
    t(b + "attn_norm.weight", {32}); t(b + "attn_q.weight", {32, 32}); t(b + "attn_k.weight", {32, 16});
    t(b + "attn_v.weight", {32, 16}); t(b + "attn_output.weight", {32, 32});
    t(b + "attn_q_norm.weight", {16}); t(b + "attn_k_norm.weight", {16});
    t(b + "attn_conv_base", {32, 2, 2}); t(b + "attn_conv_proj.weight", {32, 8});
    t(b + "ffn_conv_base", {32, 2, 2}); t(b + "ffn_conv_proj.weight", {32, 8});
    t(b + "ffn_norm.weight", {32}); t(b + "ffn_gate.weight", {32, 48}); t(b + "ffn_up.weight", {32, 48});
    t(b + "ffn_down.weight", {48, 32});
    return m;
}

static const DraftTargetShape kTarget{32, 100, 4};

static std::string refusal(const std::function<void(ModelMetadata&)>& break_it,
                           DraftTargetShape target = kTarget) {
    ModelMetadata m = good_drafter();
    break_it(m);
    try {
        check_dflash2(m, target);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

TEST(CheckDflash2, AcceptsAFittingDrafter) {
    const Dflash2Config c = check_dflash2(good_drafter(), kTarget);
    EXPECT_EQ(c.target_layers, (std::vector<uint32_t>{1, 2}));
    EXPECT_EQ(c.mask_token, 99);
}

TEST(CheckDflash2, RefusesByNameExpectedAndActual) {
    auto has = [](const std::string& msg, const std::string& part) { return msg.find(part) != std::string::npos; };
    std::string m;
    m = refusal([](ModelMetadata& x) { x.architecture = "llama"; });
    EXPECT_TRUE(has(m, "architecture") && has(m, "'dflash'") && has(m, "'llama'")) << m;
    m = refusal([](ModelMetadata& x) { x.tensor_inventory.erase("selector_hidden.weight"); });
    EXPECT_TRUE(has(m, "selector") && has(m, "absent")) << m;
    m = refusal([](ModelMetadata& x) { x.raw_kv.set("dflash.target_feature_tap", std::string("layer_input")); });
    EXPECT_TRUE(has(m, "target_feature_tap") && has(m, "attn_input") && has(m, "layer_input")) << m;
    m = refusal([](ModelMetadata&) {}, DraftTargetShape{64, 100, 4});
    EXPECT_TRUE(has(m, "hidden size") && has(m, "64") && has(m, "32")) << m;
    m = refusal([](ModelMetadata&) {}, DraftTargetShape{32, 200, 4});
    EXPECT_TRUE(has(m, "selector_predecessor") && has(m, "200") && has(m, "100")) << m;
    m = refusal([](ModelMetadata&) {}, DraftTargetShape{32, 100, 2});
    EXPECT_TRUE(has(m, "target_layers") && has(m, "< 2")) << m;
    m = refusal([](ModelMetadata& x) { x.tensor_inventory.erase("blk.0.ffn_up.weight"); });
    EXPECT_TRUE(has(m, "blk.0.ffn_up.weight") && has(m, "absent")) << m;
    m = refusal([](ModelMetadata& x) { x.tensor_inventory["fc.weight"].shape = {32, 32}; });
    EXPECT_TRUE(has(m, "fc.weight") && has(m, "[64, 32]") && has(m, "[32, 32]")) << m;
}
