// DFlash2 drafter without a model: the selector walk, the words a guess scores and the file refusals.
#include <gtest/gtest.h>

#include "models/dflash2_drafter.h"

#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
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

// ── The words a guess scores ─────────────────────────────────────────────────

// An output head of 3,000 made-up words with its short head (rows [0, 2000) and the last 100), 3 blanks, and a small
// copy that keeps every number: whatever the list changes then comes from the list.
struct GuessCase {
    static constexpr int64_t n = 256, V = 3000, P = 3;
    static constexpr uint32_t K = 16;
    std::vector<float> w, x, rough;
    int32_t n_list = 64;

    GuessCase() : w(n * V), x(n * P) {
        std::mt19937 rng(11);
        std::normal_distribution<float> normal;
        for (float& v : w) v = normal(rng);
        for (float& v : x) v = normal(rng);
        rough = w;
    }
    struct Best { std::vector<int32_t> ids; std::vector<float> scores; };
    // ids and scores ordered by score, blank after blank
    Best best(ggml_backend_t backend, ggml_type type, bool whole_head, bool listed) const {
        const ShortHead head{V, 2000, 100};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}), ggml_free);
        ggml_tensor* output = ggml_new_tensor_2d(ctx.get(), type, n, V);
        ggml_tensor* guess = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, P);
        ggml_tensor* ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, head.rows());
        ShortListHead list;
        if (listed) list = {ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, V), nullptr, n_list};
        const GuessWords out = build_guess_words(ctx.get(), output, guess, head, ids, whole_head, K, list);
        ggml_cgraph* gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out.ids);
        ggml_build_forward_expand(gf, out.scores);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
        std::vector<uint8_t> raw(ggml_nbytes(output));
        if (type == GGML_TYPE_F32) std::memcpy(raw.data(), w.data(), raw.size());
        else ggml_quantize_chunk(type, w.data(), raw.data(), 0, V, n, nullptr);
        ggml_backend_tensor_set(output, raw.data(), 0, raw.size());
        ggml_backend_tensor_set(guess, x.data(), 0, ggml_nbytes(guess));
        std::vector<int32_t> table(head.rows());
        for (uint32_t r = 0; r < head.rows(); ++r) table[r] = head.token_at(r);
        ggml_backend_tensor_set(ids, table.data(), 0, ggml_nbytes(ids));
        if (listed) {
            std::vector<float> down(n * n);
            for (int64_t k = 0; k < n; ++k) down[k * n + k] = 1.0f;
            ggml_backend_tensor_set(list.down, down.data(), 0, ggml_nbytes(list.down));
            ggml_backend_tensor_set(list.rough, rough.data(), 0, ggml_nbytes(list.rough));
        }
        EXPECT_EQ(ggml_backend_graph_compute(backend, gf), GGML_STATUS_SUCCESS);
        Best b{std::vector<int32_t>(K * P), std::vector<float>(K * P)};
        ggml_backend_tensor_get(out.ids, b.ids.data(), 0, ggml_nbytes(out.ids));
        ggml_backend_tensor_get(out.scores, b.scores.data(), 0, ggml_nbytes(out.scores));
        for (int64_t p = 0; p < P; ++p) {
            std::vector<std::pair<float, int32_t>> o;
            for (uint32_t k = 0; k < K; ++k) o.push_back({b.scores[p * K + k], b.ids[p * K + k]});
            std::sort(o.rbegin(), o.rend());
            for (uint32_t k = 0; k < K; ++k) { b.scores[p * K + k] = o[k].first; b.ids[p * K + k] = o[k].second; }
        }
        return b;
    }
};

using TestBackend = std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)>;
static TestBackend metal() {
#ifdef GGML_USE_METAL
    return TestBackend(ggml_backend_metal_init(), ggml_backend_free);
#else
    return TestBackend(nullptr, ggml_backend_free);
#endif
}

// The matrix is Q6_K where listed rows have a kernel; F32 on the CPU, whose product rounds the states to 8 bits for a packed one.
static void check_guess_words(ggml_backend_t backend, ggml_type type) {
    GuessCase c;
    for (const bool whole : {false, true}) {
        const GuessCase::Best plain = c.best(backend, type, whole, false), listed = c.best(backend, type, whole, true);
        EXPECT_EQ(listed.ids, plain.ids) << (whole ? "whole head" : "short head");
        for (size_t i = 0; i < plain.scores.size(); ++i) EXPECT_NEAR(listed.scores[i], plain.scores[i], 2e-4);
        for (const int32_t id : plain.ids) EXPECT_TRUE(whole || id < 2000 || id >= 2900) << "outside the short head: " << id;
    }
    // Words the small copy cannot see: one of the first rows is lost and the next best word moves up; the last rows need no list.
    const GuessCase::Best before = c.best(backend, type, false, true);
    int32_t lost = -1, special = -1;
    for (uint32_t k = 0; k < GuessCase::K; ++k) (before.ids[k] < 2000 ? lost : special) = before.ids[k];
    ASSERT_GE(lost, 0);
    if (special < 0) {   // make one of the last rows the first blank's best word
        special = 2950;
        for (int64_t k = 0; k < GuessCase::n; ++k) c.w[special * GuessCase::n + k] = 0.5f * c.x[k];
    }
    for (const int32_t id : {lost, special}) std::fill_n(c.rough.begin() + id * GuessCase::n, GuessCase::n, 0.0f);
    c.n_list = 32;
    const GuessCase::Best after = c.best(backend, type, false, true);
    const auto first_blank = [&](int32_t id) { return std::count(after.ids.begin(), after.ids.begin() + GuessCase::K, id); };
    EXPECT_EQ(first_blank(lost), 0);
    EXPECT_EQ(first_blank(special), 1);
}

TEST(GuessWords, AListFindsTheWordsOfTheHeadOnTheCpu) {
    const TestBackend be(ggml_backend_cpu_init(), ggml_backend_free);
    check_guess_words(be.get(), GGML_TYPE_F32);
}
TEST(GuessWords, AListFindsTheWordsOfTheHeadOnMetal) {
    const TestBackend be = metal();
    if (!be) GTEST_SKIP() << "no Metal";
    check_guess_words(be.get(), GGML_TYPE_Q6_K);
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
    EXPECT_EQ(c.tap, FeatureTapKind::AttnInput);
    EXPECT_TRUE(c.causal);
}

// Muse Glimmer's drafter says nothing of its tap, its order and its rotation, and was trained on blocks of 16.
TEST(CheckDflash2, AbsentKeysMeanWhatTheFormatSays) {
    ModelMetadata m = good_drafter(), plain;
    plain.architecture = m.architecture;
    plain.tensor_inventory = m.tensor_inventory;
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv",
                          "attention.key_length", "attention.value_length", "attention.sliding_window", "conv_kernel_size",
                          "conv_group_size", "selector_rank", "selector_top_k", "context_length"})
        plain.raw_kv.set(std::string("dflash.") + k, m.raw_kv.get_uint32(std::string("dflash.") + k));
    plain.raw_kv.set("dflash.block_size", uint32_t{16});
    plain.raw_kv.set("dflash.rope.freq_base", 10000.0f);
    plain.raw_kv.set("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    plain.raw_kv.set("dflash.target_layers", std::vector<uint32_t>{1, 2});
    plain.raw_kv.set("tokenizer.ggml.mask_token_id", uint32_t{99});
    const Dflash2Config c = check_dflash2(plain, kTarget);
    EXPECT_EQ(c.tap, FeatureTapKind::LayerInput);
    EXPECT_FALSE(c.causal);
    EXPECT_EQ(c.block, 8u) << "a pass has 8 rows, whatever the drafter was trained on";
}

TEST(CheckDflash2, RefusesByNameExpectedAndActual) {
    auto has = [](const std::string& msg, const std::string& part) { return msg.find(part) != std::string::npos; };
    std::string m;
    m = refusal([](ModelMetadata& x) { x.architecture = "llama"; });
    EXPECT_TRUE(has(m, "architecture") && has(m, "'dflash'") && has(m, "'llama'")) << m;
    m = refusal([](ModelMetadata& x) { x.tensor_inventory.erase("selector_hidden.weight"); });
    EXPECT_TRUE(has(m, "selector") && has(m, "absent")) << m;
    m = refusal([](ModelMetadata& x) { x.raw_kv.set("dflash.target_feature_tap", std::string("ffn_input")); });
    EXPECT_TRUE(has(m, "target_feature_tap") && has(m, "'layer_input' or 'attn_input'") && has(m, "'ffn_input'")) << m;
    m = refusal([](ModelMetadata& x) { x.raw_kv.set("dflash.block_size", uint32_t{4}); });
    EXPECT_TRUE(has(m, "block_size") && has(m, "8 or more") && has(m, "actual 4")) << m;
    m = refusal([](ModelMetadata& x) { x.raw_kv.set("dflash.rope.dimension_count", uint32_t{8}); });
    EXPECT_TRUE(has(m, "rope.dimension_count") && has(m, "expected 16") && has(m, "actual 8")) << m;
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
