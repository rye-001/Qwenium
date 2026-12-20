// MtpHeadDrafter against a fake head: the match rule, drawn guesses, the depth
// gate, and that no draw reaches a decision. No model.
#include <gtest/gtest.h>

#include "models/mtp_head_drafter.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint32_t kVocab = 40;
constexpr uint32_t kWidth = 8;

// A head whose logits after a token t put the most mass on (t + 1) % vocab,
// `sharp` apart from the rest; the residual it returns is the token's id.
struct FakeHead : IMtpHead {
    bool on = true;
    float sharp = 6.0f;
    uint32_t valid = 5;
    int first_calls = 0, next_calls = 0;
    int32_t last_pending = -1;
    std::vector<int32_t> next_tokens;
    std::vector<uint32_t> next_rows;
    std::vector<float> last_hidden_in;

    MtpRow row_for(int32_t t) const {
        MtpRow r;
        r.logits.assign(kVocab, 0.0f);
        r.logits[(t + 1) % kVocab] = sharp;
        r.logits[(t + 2) % kVocab] = sharp * 0.4f;
        r.hidden.assign(kWidth, static_cast<float>(t));
        return r;
    }
    bool has_mtp_head() const override { return true; }
    void enable_mtp_head(uint32_t) override {}
    bool mtp_head_enabled() const override { return on; }
    size_t mtp_head_bytes() const override { return 0; }
    uint32_t mtp_valid_rows(uint32_t) const override { return valid; }
    uint32_t mtp_lag(uint32_t) const override { return 0; }
    void mtp_catch_up(uint32_t) override {}
    MtpRow mtp_first(uint32_t, int32_t pending, bool) override {
        ++first_calls;
        last_pending = pending;
        return row_for(pending);
    }
    MtpRow mtp_next(uint32_t, int32_t token, const std::vector<float>& hidden, uint32_t row) override {
        ++next_calls;
        next_tokens.push_back(token);
        next_rows.push_back(row);
        last_hidden_in = hidden;
        return row_for(token);
    }
    std::vector<float> mtp_residual(uint32_t, uint32_t) const override { return {}; }
    void mtp_set_residual(uint32_t, uint32_t, const std::vector<float>&) override {}
    uint32_t limit = 1000;
    uint32_t mtp_row_limit() const override { return limit; }
    uint32_t mtp_hidden_width() const override { return kWidth; }
};

}  // namespace

TEST(MtpHeadDrafter, MatchRuleTakesTheTopCandidateAndItsProbability) {
    FakeHead h;
    MtpHeadDrafter d(h, {});
    const DraftGuess g = d.draft(0, 7);
    ASSERT_EQ(g.tokens.size(), 1u);
    EXPECT_EQ(g.tokens[0], 8);
    // top two among 20 candidates: e^6, e^2.4, and 18 at e^0
    const double want = std::exp(6.0) / (std::exp(6.0) + std::exp(2.4) + 18.0);
    EXPECT_NEAR(g.probs[0], want, 1e-5);
    EXPECT_TRUE(g.spread.empty());
    EXPECT_TRUE(g.plan.empty());
    EXPECT_EQ(h.last_pending, 7);
    EXPECT_EQ(h.next_calls, 0);
}

TEST(MtpHeadDrafter, DrawnGuessesFollowTheSpreadAtTheRequestsTemperature) {
    for (float temperature : {1.0f, 0.5f}) {
        FakeHead h;
        MtpHeadDrafter d(h, {});
        std::mt19937_64 rng(5);
        const SelectorDraw draw{&rng, temperature};
        std::vector<double> seen(kVocab, 0.0);
        const int n = 40000;
        DraftGuess g;
        for (int i = 0; i < n; ++i) { g = d.draft(0, 7, &draw); seen[g.tokens[0]] += 1; }
        ASSERT_EQ(g.spread.size(), 1u);
        double chi2 = 0;
        for (std::size_t k = 0; k < g.spread[0].ids.size(); ++k) {
            const double e = n * g.spread[0].probs[k];
            chi2 += (seen[g.spread[0].ids[k]] - e) * (seen[g.spread[0].ids[k]] - e) / e;
        }
        EXPECT_LT(chi2, 43.8) << "temperature " << temperature;   // 19 degrees of freedom, 0.001
        // The spread is the candidates' softmax at that temperature.
        EXPECT_EQ(g.spread[0].ids.size(), 20u);
    }
}

TEST(MtpHeadDrafter, ThePlanIsTheMatchRulesProbabilityWhateverWasDrawn) {
    FakeHead h;
    MtpHeadDrafter d(h, {});
    const DraftGuess match = d.draft(0, 7);
    for (uint64_t seed = 1; seed <= 30; ++seed) {
        std::mt19937_64 rng(seed);
        const SelectorDraw draw{&rng, 1.0f};
        const DraftGuess g = d.draft(0, 7, &draw);
        ASSERT_EQ(g.plan.size(), g.tokens.size());
        EXPECT_FLOAT_EQ(g.plan[0], match.probs[0]);
        EXPECT_NEAR(g.probs[0], qinf::dist_prob(g.spread[0], g.tokens[0]), 1e-6);
    }
}

TEST(MtpHeadDrafter, ASecondPassRunsOnlyPastTheDepthGate) {
    MtpDrafterConfig cfg;
    cfg.max_depth = 2;
    {   // sharp: top probability ~ 0.98 >= 0.85
        FakeHead h;
        MtpHeadDrafter d(h, cfg);
        const DraftGuess g = d.draft(0, 7);
        ASSERT_EQ(g.tokens.size(), 2u);
        EXPECT_EQ(g.tokens, (std::vector<int32_t>{8, 9}));
        EXPECT_EQ(h.next_tokens, (std::vector<int32_t>{8}));
        EXPECT_EQ(h.next_rows, (std::vector<uint32_t>{5}));   // the row after the valid ones
        EXPECT_FLOAT_EQ(h.last_hidden_in[0], 7.0f);          // the first row's residual goes in
    }
    {   // flat: no second pass
        FakeHead h;
        h.sharp = 1.0f;
        MtpHeadDrafter d(h, cfg);
        EXPECT_EQ(d.draft(0, 7).tokens.size(), 1u);
        EXPECT_EQ(h.next_calls, 0);
    }
}

TEST(MtpHeadDrafter, DrawnDepthDependsOnTheFirstSpreadNotOnTheDraw) {
    MtpDrafterConfig cfg;
    cfg.max_depth = 3;
    std::vector<int> passes;
    std::vector<std::vector<float>> plans;
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        FakeHead h;
        MtpHeadDrafter d(h, cfg);
        std::mt19937_64 rng(seed);
        const SelectorDraw draw{&rng, 1.0f};
        const DraftGuess g = d.draft(0, 7, &draw);
        passes.push_back(h.next_calls);
        plans.push_back(g.plan);
        ASSERT_EQ(g.tokens.size(), g.plan.size());
        ASSERT_EQ(g.tokens.size(), g.spread.size());
    }
    for (std::size_t i = 1; i < passes.size(); ++i) {
        EXPECT_EQ(passes[i], passes[0]);
        EXPECT_EQ(plans[i], plans[0]);   // the same plan for every draw
    }
    EXPECT_EQ(passes[0], 2);
    EXPECT_EQ(plans[0].size(), 3u);
    EXPECT_FLOAT_EQ(plans[0][2], plans[0][0]);
}

TEST(MtpHeadDrafter, RefusalsNameTheParameter) {
    FakeHead h;
    h.on = false;
    EXPECT_THROW(MtpHeadDrafter(h, {}), std::runtime_error);
    h.on = true;
    MtpDrafterConfig bad;
    bad.max_depth = 0;
    EXPECT_THROW(MtpHeadDrafter(h, bad), std::runtime_error);
    MtpHeadDrafter d(h, {});
    const SelectorDraw no_rng{nullptr, 1.0f};
    EXPECT_THROW(d.draft(0, 7, &no_rng), std::runtime_error);
    std::mt19937_64 rng(1);
    const SelectorDraw cold{&rng, 0.0f};
    EXPECT_THROW(d.draft(0, 7, &cold), std::runtime_error);
}

TEST(MtpHeadDrafter, StopsDraftingAtTheEndOfTheContextInsteadOfThrowing) {
    MtpDrafterConfig cfg;
    cfg.max_depth = 4;
    for (bool drawn : {false, true}) {
        FakeHead h;
        h.valid = 8;
        h.limit = 10;   // rows 8 and 9 fit: the first guess and one more
        MtpHeadDrafter d(h, cfg);
        std::mt19937_64 rng(3);
        const SelectorDraw draw{&rng, 1.0f};
        const DraftGuess g = d.draft(0, 7, drawn ? &draw : nullptr);
        EXPECT_EQ(g.tokens.size(), 3u) << (drawn ? "drawn" : "match");
        EXPECT_EQ(h.next_rows, (std::vector<uint32_t>{8, 9}));
    }
}
