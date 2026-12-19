// Unit tests for src/sampling/sampling.cpp.
//
// The load-bearing property here is that greedy means argmax. GreedySampler
// carried a 1.2 repetition-penalty default until 2026-08, so every
// temperature-0 generation was quietly steered away from the model's actual
// argmax -- which read from the outside as a forward-pass divergence from
// llama.cpp and HF that did not exist. These tests pin the contract so it
// cannot regress silently again.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <string>

#include "../../src/sampling/sampling.h"
#include "../../src/sampling/grammar_vocab.h"

using qinf::GreedySampler;

namespace {

// logits where token 3 is the clear argmax, and token 3 is ALSO in recent
// history -- exactly the shape a repetition penalty perturbs.
std::vector<float> peaked_logits() {
    return {1.0f, 2.0f, 3.0f, 10.0f, 4.0f};
}

}  // namespace

TEST(GreedySamplerTest, DefaultIsTrueArgmaxEvenForARepeatedToken) {
    GreedySampler s;                       // default ctor == what every call site uses
    auto logits = peaked_logits();
    const std::vector<int32_t> history{3, 3, 3};   // token 3 repeated
    EXPECT_EQ(s.sample(logits, history), 3);
}

TEST(GreedySamplerTest, DefaultDoesNotModifyLogits) {
    GreedySampler s;
    auto logits = peaked_logits();
    const auto before = logits;
    const std::vector<int32_t> history{0, 1, 2, 3, 4};
    s.sample(logits, history);
    EXPECT_EQ(logits, before) << "greedy must not perturb the caller's logits";
}

TEST(GreedySamplerTest, ExplicitPenaltyStillAvailableAndDemotesRepeats) {
    // Penalized argmax is not gone -- it just has to be asked for.
    // 10.0 / 2.0 = 5.0, which drops token 3 below token 4 (4.0)? No: 5.0 > 4.0,
    // so use a penalty large enough to actually flip the choice.
    GreedySampler s(/*repetition_penalty=*/4.0f);
    auto logits = peaked_logits();          // argmax = 3 (10.0), runner-up = 4 (4.0)
    const std::vector<int32_t> history{3};
    EXPECT_EQ(s.sample(logits, history), 4) << "10.0/4.0 = 2.5 < 4.0, so 4 wins";
}

TEST(GreedySamplerTest, PenaltyOneIsIdenticalToDefault) {
    GreedySampler def;
    GreedySampler one(1.0f);
    auto a = peaked_logits();
    auto b = peaked_logits();
    const std::vector<int32_t> history{3, 3};
    EXPECT_EQ(def.sample(a, history), one.sample(b, history));
    EXPECT_EQ(a, b);
}

TEST(GreedySamplerTest, EmptyHistoryIsArgmax) {
    GreedySampler s;
    auto logits = peaked_logits();
    EXPECT_EQ(s.sample(logits, {}), 3);
}

TEST(GreedySamplerTest, SparsePathDefaultIsAlsoTrueArgmax) {
    // sample_sparse returns the token ID, not the index into sparse_logits.
    GreedySampler s;
    std::vector<float>   sparse{1.0f, 9.0f, 2.0f};
    std::vector<int32_t> valid{10, 20, 30};
    const std::vector<int32_t> history{20, 20};   // the sparse argmax, repeated
    EXPECT_EQ(s.sample_sparse(sparse, valid, history), 20);
}

TEST(GreedySamplerTest, EmptyLogitsFailLoud) {
    GreedySampler s;
    std::vector<float> empty;
    EXPECT_THROW(s.sample(empty, {}), std::runtime_error);
}

// Banned tokens (tool_choice "none" bans a tool format's call opener,
// docs/plan-tool-calling.md): never returned, on the dense and the sparse path,
// greedy or sampled.
TEST(BannedTokensTest, NeverReturnedDenseOrSparse) {
    GreedySampler g;
    g.set_banned_tokens({3});
    auto logits = peaked_logits();
    EXPECT_EQ(g.sample(logits, {}), 4);   // the runner-up, not the banned argmax
    std::vector<float> sparse = {10.0f, 4.0f};
    EXPECT_EQ(g.sample_sparse(sparse, {3, 4}, {}), 4);

    qinf::TemperatureSampler t(/*temperature=*/1.0f, /*repetition_penalty=*/1.0f, 64, /*top_k=*/5, /*top_p=*/1.0f);
    t.seed(7);
    t.set_banned_tokens({3});
    for (int i = 0; i < 200; ++i) {
        std::vector<float> l = {1.0f, 1.0f, 1.0f, 50.0f, 1.0f};
        ASSERT_NE(t.sample(l, {}, {}), 3);
        std::vector<float> sp = {50.0f, 1.0f};
        ASSERT_NE(t.sample_sparse(sp, {3, 4}, {}), 3);
    }
}

TEST(BannedTokensTest, NoBanLeavesSamplingUnchanged) {
    GreedySampler s;
    auto logits = peaked_logits();
    const auto before = logits;
    EXPECT_EQ(s.sample(logits, {}), 3);
    EXPECT_EQ(logits, before);
}

// The reasoning gate (tool_choice "required", docs/plan-tool-calling.md P4):
// the grammar does not constrain the reasoning block between the opener and
// the closer, and neither marker is fed to it.
namespace {
//                                    0    1    2      3       4
const std::vector<std::string> kVocab = {"a", "b", "<t>", "</t>", "x"};
std::vector<float> favour(int id) {
    std::vector<float> l(kVocab.size(), 1.0f);
    l[id] = 10.0f;
    return l;
}
}  // namespace

TEST(GrammarGateTest, ReasoningRunsFreeThenTheGrammarHolds) {
    auto g = qinf::GrammarVocab::parse_impl("root ::= \"ab\"");
    GreedySampler s;
    s.set_grammar(g.get());
    s.build_token_trie(kVocab);
    s.set_grammar_gate(/*opener=*/2, /*closer=*/3, /*start_inside=*/false);

    auto l = favour(4);   // "x" is not grammar-valid; the opener is the allowed runner-up
    l[2] = 9.0f;
    int t = s.sample(l, {}, kVocab);
    EXPECT_EQ(t, 2);
    s.accept_token(t);
    EXPECT_FALSE(s.grammar_active());
    l = favour(4);         // inside the reasoning anything goes
    t = s.sample(l, {}, kVocab);
    EXPECT_EQ(t, 4);
    s.accept_token(t);
    l = favour(3);
    t = s.sample(l, {}, kVocab);
    EXPECT_EQ(t, 3);
    s.accept_token(t);
    EXPECT_TRUE(s.grammar_active());
    l = favour(4);         // after the closer the grammar holds: "a", then "b"
    t = s.sample(l, {}, kVocab);
    EXPECT_EQ(t, 0);
    s.accept_token(t);
    l = favour(4);
    EXPECT_EQ(s.sample(l, {}, kVocab), 1);
    s.accept_token(1);
    EXPECT_TRUE(g->is_accepting_state());
}

TEST(GrammarGateTest, AFirstTokenThatIsNotTheOpenerActivatesTheGrammar) {
    auto g = qinf::GrammarVocab::parse_impl("root ::= \"ab\"");
    GreedySampler s;
    s.set_grammar(g.get());
    s.build_token_trie(kVocab);
    s.set_grammar_gate(2, 3, false);
    auto l = favour(0);
    EXPECT_EQ(s.sample(l, {}, kVocab), 0);
    s.accept_token(0);
    l = favour(2);         // the opener is no longer allowed: only "b"
    EXPECT_EQ(s.sample(l, {}, kVocab), 1);
}

TEST(GrammarGateTest, StartInsideIsUnconstrainedUntilTheCloser) {
    auto g = qinf::GrammarVocab::parse_impl("root ::= \"ab\"");
    GreedySampler s;
    s.set_grammar(g.get());
    s.build_token_trie(kVocab);
    s.set_grammar_gate(2, 3, /*start_inside=*/true);
    EXPECT_FALSE(s.grammar_active());
    EXPECT_TRUE(s.peek_valid_set().empty());   // no sparse set while ungated text runs
    auto l = favour(1);
    EXPECT_EQ(s.sample(l, {}, kVocab), 1);
    s.accept_token(1);
    s.accept_token(3);
    EXPECT_TRUE(s.grammar_active());
    l = favour(1);
    EXPECT_EQ(s.sample(l, {}, kVocab), 0);
}

// min_p: keep tokens with p >= min_p * p_max, after top_k/top_p, before the draw.
// Logits {ln 10, ln 5, ln 1, ln 0.2} give probs proportional to {10, 5, 1, 0.2}:
// the ratio to the top is 1, 0.5, 0.1, 0.02.
namespace {
std::vector<float> ratio_logits() {
    return {std::log(10.0f), std::log(5.0f), std::log(1.0f), std::log(0.2f)};
}
std::set<int> drawn(float min_p, bool sparse, int draws = 20000) {
    qinf::TemperatureSampler t(/*temperature=*/1.0f, /*repetition_penalty=*/1.0f, 64,
                               /*top_k=*/0, /*top_p=*/1.0f, min_p);
    t.seed(11);
    std::set<int> seen;
    for (int i = 0; i < draws; ++i) {
        auto l = ratio_logits();
        seen.insert(sparse ? t.sample_sparse(l, {0, 1, 2, 3}, {}) : t.sample(l, {}, {}));
    }
    return seen;
}
}  // namespace

TEST(MinPTest, ZeroKeepsEveryToken) {
    EXPECT_EQ(drawn(0.0f, false), (std::set<int>{0, 1, 2, 3}));
    EXPECT_EQ(drawn(0.0f, true),  (std::set<int>{0, 1, 2, 3}));
}

TEST(MinPTest, DropsTokensBelowTheFractionOfTheTop) {
    // 0.05 drops the 0.02-ratio token only.
    EXPECT_EQ(drawn(0.05f, false), (std::set<int>{0, 1, 2}));
    EXPECT_EQ(drawn(0.05f, true),  (std::set<int>{0, 1, 2}));
    // 0.3 keeps ratio >= 0.3: tokens 0 and 1.
    EXPECT_EQ(drawn(0.3f, false), (std::set<int>{0, 1}));
    EXPECT_EQ(drawn(0.3f, true),  (std::set<int>{0, 1}));
}

TEST(MinPTest, OneKeepsOnlyTheTopToken) {
    EXPECT_EQ(drawn(1.0f, false), (std::set<int>{0}));
    EXPECT_EQ(drawn(1.0f, true),  (std::set<int>{0}));
}

TEST(MinPTest, CutsJustEitherSideOfARatioAndRunsAfterTopK) {
    // token 1 has ratio 0.5: kept at 0.49, dropped at 0.51 (not tested at exactly
    // 0.5 -- that is a float rounding coin flip, not a contract).
    EXPECT_EQ(drawn(0.49f, false), (std::set<int>{0, 1}));
    EXPECT_EQ(drawn(0.51f, false), (std::set<int>{0}));
    // top_k=2 leaves tokens 0 and 1; min_p then trims within that set.
    qinf::TemperatureSampler t(1.0f, 1.0f, 64, /*top_k=*/2, /*top_p=*/1.0f, /*min_p=*/0.6f);
    t.seed(3);
    for (int i = 0; i < 200; ++i) {
        auto l = ratio_logits();
        ASSERT_EQ(t.sample(l, {}, {}), 0);
    }
}

TEST(MinPTest, DefaultConstructedSamplerHasItOff) {
    qinf::TemperatureSampler t(1.0f, 1.0f, 64, 0, 1.0f);   // the pre-min_p signature
    t.seed(5);
    std::set<int> seen;
    for (int i = 0; i < 20000; ++i) { auto l = ratio_logits(); seen.insert(t.sample(l, {}, {})); }
    EXPECT_EQ(seen, (std::set<int>{0, 1, 2, 3}));
}

// top_k_by_logit against a full sort, the definition: same ids, same order.
TEST(TopKTest, EqualsTheHeadOfAFullSort) {
    std::mt19937 g(17);
    std::normal_distribution<float> normal(0.0f, 2.5f);
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<size_t> sizes = {1, 2, 63, 64, 65, 84, 85, 1000, 20011};
    for (size_t n : sizes) {
        for (int kind = 0; kind < 6; ++kind) {
            std::vector<float> l(n);
            for (size_t i = 0; i < n; ++i) {
                switch (kind) {
                    case 0: l[i] = normal(g); break;                          // distinct
                    case 1: l[i] = std::round(normal(g)); break;              // many ties
                    case 2: l[i] = g() % 50 ? -inf : normal(g); break;        // grammar mask
                    case 3: l[i] = -inf; break;                               // all masked
                    case 4: l[i] = static_cast<float>(i); break;              // every block enters
                    default: l[i] = -static_cast<float>(i); break;            // none enters
                }
            }
            std::vector<std::pair<int, float>> all;
            for (size_t i = 0; i < n; ++i) all.emplace_back(static_cast<int>(i), l[i]);
            std::stable_sort(all.begin(), all.end(),
                             [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t k : {size_t{1}, size_t{20}, size_t{64}, n}) {
                if (k > n) continue;
                const std::vector<std::pair<int, float>> want(all.begin(), all.begin() + static_cast<long>(k));
                EXPECT_EQ(qinf::top_k_by_logit(l, k), want) << "n=" << n << " k=" << k << " kind=" << kind;
            }
        }
    }
}

TEST(TopKTest, KOutOfRangeFailsLoud) {
    EXPECT_THROW(qinf::top_k_by_logit({1.0f, 2.0f}, 0), std::runtime_error);
    EXPECT_THROW(qinf::top_k_by_logit({1.0f, 2.0f}, 3), std::runtime_error);
}

// ── final_distribution: the numbers sample() draws from ─────────────────────

namespace {

std::vector<float> spread_logits() {
    return {3.0f, 2.5f, 2.0f, 1.0f, 0.5f, 0.0f, -1.0f, -3.0f};
}

}  // namespace

TEST(FinalDistribution, IsExactlyWhatSampleDrawsFrom) {
    // Same seed: sample() must return the token a discrete draw over the
    // reported probabilities gives, for every filter at once.
    for (const auto& [top_k, top_p, min_p, temp] :
         std::vector<std::tuple<int, float, float, float>>{
             {0, 1.0f, 0.0f, 1.0f}, {4, 1.0f, 0.0f, 0.8f}, {0, 0.8f, 0.0f, 1.0f},
             {0, 1.0f, 0.2f, 1.3f}, {5, 0.9f, 0.1f, 0.7f}}) {
        qinf::TemperatureSampler a(temp, 1.0f, 64, top_k, top_p, min_p), b(temp, 1.0f, 64, top_k, top_p, min_p);
        a.seed(77);
        std::mt19937 mirror(77);
        for (int i = 0; i < 300; ++i) {
            std::vector<float> l1 = spread_logits(), l2 = spread_logits();
            const qinf::TokenDist d = b.final_distribution(l2, {}, {});
            std::discrete_distribution<> dd(d.probs.begin(), d.probs.end());
            ASSERT_EQ(a.sample(l1, {}, {}), d.ids[dd(mirror)]) << "draw " << i;
        }
    }
}

TEST(FinalDistribution, AppliesTemperatureTopKTopPMinPBansAndPenalty) {
    {   // top_k keeps the best k, best first, summing to 1
        qinf::TemperatureSampler s(1.0f, 1.0f, 64, 3, 1.0f, 0.0f);
        std::vector<float> l = spread_logits();
        const qinf::TokenDist d = s.final_distribution(l, {}, {});
        ASSERT_EQ(d.ids, (std::vector<int32_t>{0, 1, 2}));
        EXPECT_NEAR(d.probs[0] + d.probs[1] + d.probs[2], 1.0, 1e-5);
        EXPECT_GT(d.probs[0], d.probs[1]);
    }
    {   // a lower temperature sharpens
        qinf::TemperatureSampler warm(1.0f, 1.0f, 64, 0, 1.0f, 0.0f), cold(0.5f, 1.0f, 64, 0, 1.0f, 0.0f);
        std::vector<float> l1 = spread_logits(), l2 = spread_logits();
        EXPECT_GT(cold.final_distribution(l2, {}, {}).probs[0], warm.final_distribution(l1, {}, {}).probs[0]);
    }
    {   // min_p drops what is under min_p * the best
        qinf::TemperatureSampler s(1.0f, 1.0f, 64, 0, 1.0f, 0.5f);
        std::vector<float> l = spread_logits();
        const qinf::TokenDist d = s.final_distribution(l, {}, {});
        for (float p : d.probs) EXPECT_GE(p, 0.5f * d.probs[0] - 1e-6f);
        EXPECT_LT(d.ids.size(), l.size());
    }
    {   // a ban removes the token; a penalty demotes a recent one
        qinf::TemperatureSampler s(1.0f, 2.0f, 64, 0, 1.0f, 0.0f);
        s.set_banned_tokens({1});
        std::vector<float> l = spread_logits();
        const qinf::TokenDist d = s.final_distribution(l, {0}, {});
        EXPECT_EQ(qinf::dist_prob(d, 1), 0.0);
        std::vector<float> l2 = spread_logits();
        qinf::TemperatureSampler plain(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
        EXPECT_LT(qinf::dist_prob(d, 0) , qinf::dist_prob(plain.final_distribution(l2, {}, {}), 0));
    }
}

TEST(FinalDistribution, TemperatureZeroAndGreedyPutAllMassOnTheArgmax) {
    qinf::TemperatureSampler t(0.0f, 1.0f, 64, 0, 1.0f, 0.0f);
    qinf::GreedySampler g;
    std::vector<float> l1 = spread_logits(), l2 = spread_logits();
    EXPECT_EQ(t.final_distribution(l1, {}, {}).ids, (std::vector<int32_t>{0}));
    const qinf::TokenDist d = g.final_distribution(l2, {}, {});
    EXPECT_EQ(d.ids, (std::vector<int32_t>{0}));
    EXPECT_EQ(d.probs, (std::vector<float>{1.0f}));
    EXPECT_THROW(g.uniform01(), std::runtime_error);   // no generator
}

TEST(FinalDistribution, ConsumesNoRandomNumbers) {
    qinf::TemperatureSampler a(1.0f, 1.0f, 64, 0, 1.0f, 0.0f), b(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
    a.seed(5);
    b.seed(5);
    std::vector<float> l = spread_logits();
    (void)a.final_distribution(l, {}, {});
    std::vector<float> l1 = spread_logits(), l2 = spread_logits();
    EXPECT_EQ(a.sample(l1, {}, {}), b.sample(l2, {}, {}));
}

TEST(FinalDistribution, UniformComesFromTheSamplersOwnGenerator) {
    qinf::TemperatureSampler a(1.0f, 1.0f, 64, 0, 1.0f, 0.0f), b(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
    a.seed(9);
    b.seed(9);
    for (int i = 0; i < 20; ++i) {
        const double u = a.uniform01();
        EXPECT_GE(u, 0.0);
        EXPECT_LT(u, 1.0);
        EXPECT_EQ(u, b.uniform01());
    }
}
