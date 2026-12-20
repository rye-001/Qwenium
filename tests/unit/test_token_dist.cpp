// token_dist.h without a model: the keep-or-replace step of sampled guesses.
// Statistical tests use fixed seeds, so they give the same numbers every run.
#include <gtest/gtest.h>

#include "sampling/token_dist.h"

#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

using qinf::TokenDist;

namespace {

// Pearson chi-square of the counts of `n` draws against `p`, over p's ids and
// any other id that was seen (expected 0 there, so it must not be seen).
double chi_square(const std::map<int32_t, double>& seen, const TokenDist& p, double n, bool* off_support) {
    double chi2 = 0.0;
    *off_support = false;
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        const double e = n * p.probs[i];
        if (e <= 0.0) continue;
        const auto it = seen.find(p.ids[i]);
        const double o = it == seen.end() ? 0.0 : it->second;
        chi2 += (o - e) * (o - e) / e;
    }
    for (const auto& [id, count] : seen)
        if (qinf::dist_prob(p, id) <= 0.0 && count > 0) *off_support = true;
    return chi2;
}

// Draw x from q, apply the rule (or `rule`), return the emitted frequencies.
template <class Rule>
std::map<int32_t, double> emitted(const TokenDist& q, double n, std::mt19937_64& g, Rule rule) {
    std::map<int32_t, double> seen;
    for (double i = 0; i < n; ++i) {
        const int32_t x = qinf::dist_draw(q, qinf::uniform01(g));
        seen[rule(x)] += 1.0;
    }
    return seen;
}

struct Case {
    const char* name;
    TokenDist   p, q;
};

std::vector<Case> cases() {
    return {
        {"q close to p", {{1, 2, 3, 4}, {0.40f, 0.30f, 0.20f, 0.10f}}, {{1, 2, 3, 4}, {0.38f, 0.32f, 0.19f, 0.11f}}},
        {"q far from p", {{1, 2, 3, 4}, {0.70f, 0.20f, 0.05f, 0.05f}}, {{1, 2, 3, 4}, {0.05f, 0.05f, 0.20f, 0.70f}}},
        {"disjoint support", {{1, 2, 3}, {0.5f, 0.3f, 0.2f}}, {{7, 8}, {0.6f, 0.4f}}},
        {"partial overlap", {{1, 2, 3}, {0.5f, 0.3f, 0.2f}}, {{3, 9}, {0.5f, 0.5f}}},
        {"p all on one token", {{5}, {1.0f}}, {{5, 6, 7}, {0.2f, 0.5f, 0.3f}}},
        {"q certain (a copy draft)", {{1, 2, 3}, {0.5f, 0.3f, 0.2f}}, {{2}, {1.0f}}},
        {"p = q", {{1, 2}, {0.5f, 0.5f}}, {{1, 2}, {0.5f, 0.5f}}},
    };
}

constexpr double kN = 400000;

}  // namespace

TEST(VerifyDrawnGuess, EmittedTokenIsDistributedAsP) {
    for (const Case& c : cases()) {
        std::mt19937_64 gq(11), gu(12);
        const auto seen = emitted(c.q, kN, gq, [&](int32_t x) {
            return qinf::verify_drawn_guess(c.p, c.q, x, [&] { return qinf::uniform01(gu); }).token;
        });
        bool off = false;
        const double chi2 = chi_square(seen, c.p, kN, &off);
        // At most 6 degrees of freedom here; 22.5 is the 0.001 critical value.
        EXPECT_LT(chi2, 22.5) << c.name;
        EXPECT_FALSE(off) << c.name << ": emitted a token p gives no mass";
    }
}

// The control: the same test must reject a rule that is not exact. Keeping
// every guess emits q, which differs from p in every case but "p = q".
TEST(VerifyDrawnGuess, ControlKeepingEveryGuessFailsTheTest) {
    for (const Case& c : cases()) {
        std::string name = c.name;
        if (name == "p = q") continue;
        std::mt19937_64 gq(11);
        const auto seen = emitted(c.q, kN, gq, [](int32_t x) { return x; });
        bool off = false;
        const double chi2 = chi_square(seen, c.p, kN, &off);
        EXPECT_TRUE(chi2 > 1000.0 || off) << c.name << " chi2 " << chi2;
    }
}

TEST(VerifyDrawnGuess, AGuessWithNoMassInPIsNeverKept) {
    const TokenDist p{{1, 2}, {0.5f, 0.5f}}, q{{9, 1}, {0.5f, 0.5f}};
    std::mt19937_64 gu(3);
    for (int i = 0; i < 1000; ++i) {
        const auto v = qinf::verify_drawn_guess(p, q, 9, [&] { return qinf::uniform01(gu); });
        EXPECT_FALSE(v.kept);
        EXPECT_NE(v.token, 9);
    }
}

TEST(VerifyDrawnGuess, AGuessQNeverGivesIsRefusedByName) {
    const TokenDist p{{1, 2}, {0.5f, 0.5f}}, q{{1}, {1.0f}};
    EXPECT_THROW(qinf::verify_drawn_guess(p, q, 2, [] { return 0.5; }), std::runtime_error);
}

TEST(VerifyDrawnGuess, PAllOnTheGuessKeepsItWheneverQHasItAtMostOne) {
    const TokenDist p{{5}, {1.0f}}, q{{5}, {1.0f}};
    for (double u : {0.0, 0.5, 0.999999}) {
        const auto v = qinf::verify_drawn_guess(p, q, 5, [&] { return u; });
        EXPECT_TRUE(v.kept);
        EXPECT_EQ(v.token, 5);
    }
}

TEST(VerifyDrawnGuess, RoundingWithNoSurplusFallsBackToP) {
    // A p a hair under 1: the guess is rejected on rounding, nothing is left
    // over (p - q <= 0 everywhere), so p itself is drawn.
    const TokenDist p{{1}, {0.9999999f}}, q{{1}, {1.0f}};
    const auto v = qinf::verify_drawn_guess(p, q, 1, [] { return 0.99999999; });
    EXPECT_FALSE(v.kept);
    EXPECT_EQ(v.token, 1);
}

TEST(DistDraw, NeverReturnsAZeroWeightToken) {
    const TokenDist d{{1, 2, 3}, {0.0f, 1.0f, 0.0f}};
    for (double u : {0.0, 0.3, 0.9999999}) EXPECT_EQ(qinf::dist_draw(d, u), 2);
}

TEST(SoftmaxDist, SumsToOneAndFollowsTemperature) {
    const int32_t ids[] = {4, 5, 6};
    const float logits[] = {2.0f, 1.0f, 0.0f};
    const TokenDist hot = qinf::softmax_dist(ids, logits, 3, 1.0f);
    const TokenDist cold = qinf::softmax_dist(ids, logits, 3, 0.25f);
    double sum = 0;
    for (float p : hot.probs) sum += p;
    EXPECT_NEAR(sum, 1.0, 1e-6);
    EXPECT_NEAR(hot.probs[0], std::exp(2.0) / (std::exp(2.0) + std::exp(1.0) + 1.0), 1e-6);
    EXPECT_GT(cold.probs[0], hot.probs[0]);
    EXPECT_THROW(qinf::softmax_dist(ids, logits, 3, 0.0f), std::runtime_error);
}
