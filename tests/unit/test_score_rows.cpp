// test_score_rows.cpp
//
// sampling/score_rows and what reads it: a short list of scored words must give the odds and the draws of the
// whole row whenever it holds the words that can be drawn, say so when it may not, and be read by the
// speculation step like whole rows. Toy numbers, no model.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "sampling/sampling.h"
#include "sampling/score_rows.h"
#include "sampling/speculative.h"

using namespace qinf;

namespace {

constexpr int kWords = 5000, kList = 600;

std::vector<float> scores_of_all_words(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> v(kWords);
    for (float& x : v) x = 5.0f * normal(rng) + 10.0f;   // so far apart that the best word is often drawn
    return v;
}

struct List {
    std::vector<int32_t> ids;
    std::vector<float>   scores, rough;
};

// The kList best words by a rough score that is off by `offset` and by an error of size `error`.
List pick(const std::vector<float>& all, float offset, float error, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> rough(all);
    for (float& x : rough) x += error * normal(rng) - offset;
    std::vector<int32_t> order(all.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + kList, order.end(), [&](int a, int b) { return rough[a] > rough[b]; });
    List l;
    l.ids.assign(order.begin(), order.begin() + kList);
    std::sort(l.ids.begin(), l.ids.end());
    for (int32_t id : l.ids) {
        l.scores.push_back(all[id]);
        l.rough.push_back(rough[id]);
    }
    return l;
}

bool holds(const List& l, float lowest) { return short_list_holds(l.scores.data(), l.rough.data(), l.scores.size(), lowest); }

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

}  // namespace

TEST(ScoreRows, AListGivesTheOddsAndTheDrawsOfTheWholeRow) {
    for (const auto& [t, k, p, m] : std::vector<std::tuple<float, int, float, float>>{
             {1.0f, 20, 0.95f, 0.05f}, {0.6f, 40, 0.9f, 0.0f}, {1.3f, 5, 1.0f, 0.1f}, {0.0f, 20, 0.95f, 0.05f}}) {
        TemperatureSampler whole(t, 1.0f, 64, k, p, m), listed(t, 1.0f, 64, k, p, m);
        whole.seed(11);
        listed.seed(11);
        ASSERT_TRUE(listed.takes_lists());
        for (uint32_t s = 0; s < 40; ++s) {
            const std::vector<float> all = scores_of_all_words(s);
            const List l = pick(all, 3.0f, 0.05f, s);
            std::vector<float> a = all, b = l.scores;
            const TokenDist want = whole.final_distribution(a, {}, {}), got = listed.final_distribution_sparse(b, l.ids, {});
            EXPECT_EQ(got.ids, want.ids);
            EXPECT_EQ(got.probs, want.probs);
            for (const int32_t id : want.ids) EXPECT_GE(all[id], listed.lowest_drawable(l.scores)) << "a word below the floor was drawable";
            a = all;
            b = l.scores;
            EXPECT_EQ(listed.sample_sparse(b, l.ids, {}), whole.sample(a, {}, {})) << "same seed, same draw";
        }
    }
}

TEST(ScoreRows, OnlyASamplerThatNeedsFewWordsTakesLists) {
    EXPECT_FALSE(TemperatureSampler(1.0f, 1.0f, 64, 0, 0.95f, 0.05f).takes_lists()) << "no top_k: any word counts";
    EXPECT_FALSE(TemperatureSampler(1.0f, 1.0f, 64, 500, 0.95f, 0.05f).takes_lists());
    EXPECT_FALSE(TemperatureSampler(1.0f, 1.1f, 64, 20, 0.95f, 0.05f).takes_lists()) << "a penalty reorders words";
    TemperatureSampler banned(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    banned.set_banned_tokens({3});
    EXPECT_FALSE(banned.takes_lists());
    TemperatureSampler pruned(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    const std::unordered_set<int32_t> out = {3};
    pruned.set_pruned_vocab(&out);
    EXPECT_FALSE(pruned.takes_lists());
    GreedySampler greedy;
    EXPECT_FALSE(greedy.takes_lists());
    EXPECT_NE(refusal([&] { greedy.lowest_drawable({1.0f}); }).find("takes_lists"), std::string::npos);
}

TEST(ScoreRows, AListSaysWhetherItHolds) {
    const std::vector<float> all = scores_of_all_words(1);
    const float best = *std::max_element(all.begin(), all.end());
    for (const float offset : {-50.0f, 0.0f, 7.0f}) {   // an offset per row changes nothing
        EXPECT_TRUE(holds(pick(all, offset, 0.05f, 2), best - 3.0f)) << offset;
        EXPECT_FALSE(holds(pick(all, offset, 3.0f, 2), best - 3.0f)) << "rough scores this far off promise nothing, offset " << offset;
        const List l = pick(all, offset, 0.05f, 2);
        const float last = *std::min_element(l.scores.begin(), l.scores.end());
        EXPECT_FALSE(holds(l, last)) << "a word at the end of the list has neighbours outside";
    }
    List l = pick(all, 0.0f, 0.05f, 2);
    l.scores[7] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(holds(l, best - 3.0f));
    EXPECT_FALSE(short_list_holds(l.scores.data(), l.rough.data(), 1, 0.0f));
}

// ── The speculation step ─────────────────────────────────────────────────────

namespace {

// A fixed draft, drawn (with its spread) or not.
struct Fixed : IDraftSource {
    std::vector<int32_t> tokens;
    std::vector<TokenDist> spread;
    std::vector<int32_t> propose(const DraftContext&) override { return tokens; }
    DrawnDraft propose_drawn(const DraftContext&) override { return {tokens, spread}; }
    bool needs_hidden_state() const override { return false; }
};

struct Step { std::vector<int32_t> out; uint32_t keep = 0; };

// One step over rows that are whole or listed; the next word depends on the fed one.
Step step(bool listed, bool drawn, uint32_t seed, bool with_reader = true, size_t drop = 0) {
    TemperatureSampler sampler(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    sampler.seed(seed);
    auto src = std::make_unique<Fixed>();
    for (uint32_t i = 0; i < 4; ++i) {   // guesses that are often right
        const std::vector<float> all = scores_of_all_words(i == 0 ? 7 : 1000 + src->tokens.back());
        std::vector<float> row = all;
        const TokenDist p = sampler.final_distribution(row, {}, {});
        src->tokens.push_back(p.ids[0]);
        src->spread.push_back({{p.ids[0], (p.ids[0] + 1) % kWords}, {0.7f, 0.3f}});
    }
    const std::vector<int32_t> draft = src->tokens;
    SpeculativeDecoder dec(std::move(src), kWords);
    SpeculativeDecoder::SampledVerify sv;
    sv.temperature = 1.0f;
    sv.dist = [&](std::vector<float>& row) { return sampler.final_distribution(row, {}, {}); };
    if (with_reader)
        sv.dist_listed = [&](std::vector<float>& s, const std::vector<int32_t>& ids) { return sampler.final_distribution_sparse(s, ids, {}); };
    sv.uniform = [&] { return sampler.uniform01(); };
    SpeculativeDecoder::SampleListedFunc read;
    if (with_reader) read = [&](std::vector<float>& s, const std::vector<int32_t>& ids) { return sampler.sample_sparse(s, ids, {}); };
    Step r;
    dec.copy_step({}, {0}, 8,
        [&](const std::vector<int32_t>& fed) {
            ScoreRows rows;
            for (size_t i = 0; i < fed.size(); ++i) {
                const std::vector<float> all = scores_of_all_words(i == 0 ? 7 : 1000 + fed[i]);
                if (!listed) { rows.values.insert(rows.values.end(), all.begin(), all.end()); continue; }
                const List l = pick(all, 1.0f, 0.05f, 5);
                rows.values.insert(rows.values.end(), l.scores.begin(), l.scores.end());
                rows.ids.insert(rows.ids.end(), l.ids.begin(), l.ids.end());
            }
            rows.values.resize(rows.values.size() - drop);
            return rows;
        },
        [&](uint32_t keep) { r.keep = keep; },
        [&](std::vector<float>& row) { return static_cast<int32_t>(sampler.sample(row, {}, {})); },
        [&](int32_t t) { r.out.push_back(t); return true; }, 0, drawn ? &sv : nullptr, read);
    return r;
}

}  // namespace

TEST(ScoreRows, TheSpeculationStepReadsListsLikeWholeRows) {
    size_t several = 0;
    for (const bool drawn : {false, true})
        for (uint32_t seed = 0; seed < 25; ++seed) {
            const Step whole = step(false, drawn, seed), listed = step(true, drawn, seed);
            ASSERT_FALSE(whole.out.empty());
            EXPECT_EQ(listed.out, whole.out) << "drawn " << drawn << ", seed " << seed;
            EXPECT_EQ(listed.keep, whole.keep);
            several += whole.out.size() > 1;
        }
    EXPECT_GT(several, 10u) << "the drafts must be accepted now and then";
}

TEST(ScoreRows, TheSpeculationStepRefusesListsItCannotRead) {
    for (const bool drawn : {false, true})
        EXPECT_NE(refusal([&] { step(true, drawn, 1, /*with_reader=*/false); }).find("listed rows expected a function"), std::string::npos);
    EXPECT_NE(refusal([&] { step(true, false, 1, true, /*drop=*/1); }).find("one score per word"), std::string::npos);
    EXPECT_NE(refusal([&] { step(false, false, 1, true, /*drop=*/1); }).find("logits size expected"), std::string::npos);
}
