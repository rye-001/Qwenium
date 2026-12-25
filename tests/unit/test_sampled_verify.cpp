// sampled_verify.h without a model: sampled guesses next to the snapshot opener.
//
// The opener forces its opening tokens after the reply's first </analysis>. Under
// sampled verification p must then be all on the forced token and the opener must
// advance once per emitted token, whether a guess at the tag is kept or rejected.
#include <gtest/gtest.h>

#include "server/sampled_verify.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace qinf;

namespace {

constexpr int kV = 8;          // ids: 1 = "</analysis>", 5 and 6 = "<state_snapshot>" with its blanks
const std::map<int32_t, std::string> kText = {{1, "</analysis>"}, {5, "\n\n<state_snapshot>"}, {6, "x"}};

std::unique_ptr<compaction::SnapshotOpener> make_opener() {
    return std::make_unique<compaction::SnapshotOpener>(
        [](const std::string& s) -> std::vector<int32_t> {
            return s.rfind("\n\n", 0) == 0 ? std::vector<int32_t>{5, 6} : std::vector<int32_t>{6};
        },
        [](int32_t id) { const auto it = kText.find(id); return it == kText.end() ? std::string("t") : it->second; });
}

// A source that hands over one fixed drawn draft; every row of the model is uniform.
struct FixedDrawn : IDraftSource {
    std::vector<int32_t> tokens;
    std::vector<TokenDist> spread;
    std::vector<int32_t> propose(const DraftContext&) override { return {}; }
    DrawnDraft propose_drawn(const DraftContext&) override { return {tokens, spread}; }
    bool needs_hidden_state() const override { return false; }
};

// One copy_step over the fixed draft. Returns what was emitted.
std::vector<int32_t> step(SpeculativeDecoder::SampledVerify sv, const std::vector<int32_t>& generated,
                          std::vector<int32_t> tokens, std::vector<TokenDist> spread) {
    auto src = std::make_unique<FixedDrawn>();
    src->tokens = std::move(tokens);
    src->spread = std::move(spread);
    SpeculativeDecoder dec(std::move(src), kV);
    std::vector<int32_t> out;
    const bool did = dec.copy_step(
        {}, generated, 16,
        [](const std::vector<int32_t>& t) { return std::vector<float>(t.size() * kV, 0.0f); },
        [](uint32_t) {},
        [](std::vector<float>&) -> int32_t { throw std::runtime_error("match rule used for a drawn draft"); },
        [&](int32_t t) { out.push_back(t); return true; }, 0, &sv);
    EXPECT_TRUE(did);
    return out;
}

TokenDist q(std::initializer_list<std::pair<int32_t, float>> l) {
    TokenDist d;
    for (auto& [id, p] : l) { d.ids.push_back(id); d.probs.push_back(p); }
    return d;
}

}  // namespace

TEST(SampledVerifyOpener, ARejectedGuessRightAtTheTagStillGetsTheForcedToken) {
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        TemperatureSampler sampler(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
        sampler.seed(seed);
        auto opener = make_opener();
        const std::vector<std::string> vocab;
        // Step 1: the model writes </analysis> (kept: q(1) is small), then a guess at the
        // forced position is wrong (q puts 0.9 on 3, p all on 5): rejected, replaced by 5.
        auto sv = make_sampled_verify(sampler, opener.get(), vocab);
        const auto a = step(sv, {0}, {1, 3}, {q({{1, 0.1f}, {3, 0.9f}}), q({{3, 0.9f}, {4, 0.1f}})});
        ASSERT_GE(a.size(), 2u);
        EXPECT_EQ(a[0], 1);
        EXPECT_EQ(a[1], 5) << "seed " << seed;
        EXPECT_EQ(opener->forced_next(), 6) << "the opener advanced once per emitted token";
        // Step 2: the last forced token, again with a wrong guess.
        auto sv2 = make_sampled_verify(sampler, opener.get(), vocab);
        const auto b = step(sv2, {0, 1, 5}, {3}, {q({{3, 0.9f}, {4, 0.1f}})});
        ASSERT_GE(b.size(), 1u);
        EXPECT_EQ(b[0], 6);
        EXPECT_TRUE(opener->opened());
        EXPECT_FALSE(opener->changed());
    }
}

TEST(SampledVerifyOpener, AGuessThatIsTheForcedTokenIsKept) {
    TemperatureSampler sampler(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
    sampler.seed(3);
    auto opener = make_opener();
    const std::vector<std::string> vocab;
    auto sv = make_sampled_verify(sampler, opener.get(), vocab);
    const auto a = step(sv, {0}, {1, 5, 6},
                        {q({{1, 0.1f}, {3, 0.9f}}), q({{5, 0.5f}, {3, 0.5f}}), q({{6, 0.5f}, {3, 0.5f}})});
    ASSERT_GE(a.size(), 3u);
    EXPECT_EQ((std::vector<int32_t>{a[0], a[1], a[2]}), (std::vector<int32_t>{1, 5, 6}));
    EXPECT_TRUE(opener->opened());
    EXPECT_FALSE(opener->changed());
}

TEST(SampledVerifyOpener, ControlWithoutTheOpenerTheTagIsNotForced) {
    int deviated = 0;
    for (uint64_t seed = 1; seed <= 40; ++seed) {
        TemperatureSampler sampler(1.0f, 1.0f, 64, 0, 1.0f, 0.0f);
        sampler.seed(seed);
        const std::vector<std::string> vocab;
        auto sv = make_sampled_verify(sampler, nullptr, vocab);
        const auto a = step(sv, {0}, {1, 3}, {q({{1, 0.1f}, {3, 0.9f}}), q({{3, 0.9f}, {4, 0.1f}})});
        if (a.size() >= 2 && a[1] != 5) ++deviated;
    }
    EXPECT_GT(deviated, 20);   // uniform p: almost never the one token the opener would force
}

TEST(SampledVerifyOpener, TemperatureAndTheAcceptHookAreTheSamplers) {
    GreedySampler greedy;
    const std::vector<std::string> vocab;
    EXPECT_EQ(make_sampled_verify(greedy, nullptr, vocab).temperature, 0.0f);
    TemperatureSampler t(0.7f, 1.0f, 64, 0, 1.0f, 0.0f);
    EXPECT_FLOAT_EQ(make_sampled_verify(t, nullptr, vocab).temperature, 0.7f);
}

TEST(SampledVerifyOpener, AListedRowGivesTheForcedTokenToo) {
    TemperatureSampler sampler(1.0f, 1.0f, 64, 3, 1.0f, 0.0f);
    auto opener = make_opener();
    const std::vector<std::string> vocab;
    const auto sv = make_sampled_verify(sampler, opener.get(), vocab);
    std::vector<float> scores = {1.0f, 3.0f, 2.0f};
    EXPECT_EQ(sv.dist_listed(scores, {7, 2, 4}).ids, (std::vector<int32_t>{2, 4, 7})) << "before the tag: the sampler's odds";
    sv.accept(1);   // </analysis>
    scores = {1.0f, 3.0f, 2.0f};
    EXPECT_EQ(sv.dist_listed(scores, {7, 2, 4}).ids, (std::vector<int32_t>{5})) << "then the token the opener forces, listed or not";
}
