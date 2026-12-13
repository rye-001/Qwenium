// SuffixPathDraft (sampling/suffix_path_draft.h). Model-free: token vectors.
#include "suffix_path_draft.h"

#include <gtest/gtest.h>

#include <vector>

using qinf::DraftContext;
using qinf::SuffixPathConfig;
using qinf::SuffixPathDraft;

namespace {

std::vector<int32_t> propose(SuffixPathDraft& d, const std::vector<int32_t>& prompt,
                             const std::vector<int32_t>& generated) {
    static const std::vector<float> no_hidden;
    DraftContext ctx{prompt, generated, no_hidden, 0, 0, -1};
    return d.propose(ctx);
}

}  // namespace

TEST(SuffixPathDraft, CopiesWhatFollowedTheLongestMatch) {
    SuffixPathDraft d;
    // "7 1 2 3 4 5" then again "1 2 3": the continuation is 4 5.
    EXPECT_EQ(propose(d, {7, 1, 2, 3, 4, 5, 9}, {1, 2, 3}), (std::vector<int32_t>{4, 5, 9}));
}

TEST(SuffixPathDraft, DraftLengthIsCappedByTheMatchLength) {
    SuffixPathDraft d;
    // Match "2 3" (length 2) → at most 2 tokens.
    EXPECT_EQ(propose(d, {2, 3, 4, 5, 6, 7, 8}, {2, 3}), (std::vector<int32_t>{4, 5}));
}

TEST(SuffixPathDraft, NoMatchNoDraft) {
    SuffixPathDraft d;
    EXPECT_TRUE(propose(d, {1, 2, 3}, {4, 5}).empty());
    EXPECT_TRUE(propose(d, {}, {4}).empty());
}

TEST(SuffixPathDraft, StopsWhenTheContinuationIsAmbiguous) {
    SuffixPathDraft d;
    // After "1 2" come 3 and 4 equally often: share 0.5 < tau 0.6.
    EXPECT_TRUE(propose(d, {1, 2, 3, 8, 1, 2, 4, 9}, {1, 2}).empty());
    // Two of three continue with 3 (0.67 >= 0.6); after that "8" is on both.
    EXPECT_EQ(propose(d, {1, 2, 3, 8, 1, 2, 4, 9, 1, 2, 3, 8, 6}, {1, 2}), (std::vector<int32_t>{3, 8}));
}

TEST(SuffixPathDraft, ALongerMatchWinsOverMoreFrequentShortOnes) {
    SuffixPathDraft d;
    EXPECT_EQ(propose(d, {5, 1, 2, 7, 9, 1, 2, 8, 9, 1, 2, 8}, {5, 1, 2}), (std::vector<int32_t>{7, 9, 1}));
}

TEST(SuffixPathDraft, EndsAfterAStopToken) {
    SuffixPathConfig c;
    c.stop_tokens = {4};
    SuffixPathDraft d(c);
    EXPECT_EQ(propose(d, {1, 2, 3, 4, 5, 6}, {1, 2, 3}), (std::vector<int32_t>{4}));
}

TEST(SuffixPathDraft, IndexFollowsAChangingStreamAndFeedsTheGlobalStore) {
    SuffixPathDraft d;
    EXPECT_TRUE(propose(d, {100}, {1, 2}).empty());
    EXPECT_TRUE(propose(d, {100}, {1, 2, 3, 4}).empty());
    EXPECT_EQ(d.global_size(), 0u);
    // Another conversation: the previous output 1 2 3 4 moves to the store,
    // and is drafted from.
    EXPECT_EQ(propose(d, {200}, {1, 2}), (std::vector<int32_t>{3, 4}));
    EXPECT_EQ(d.global_size(), 5u);   // 4 tokens + separator
    // A rebuilt index equals a fresh one.
    SuffixPathDraft fresh;
    fresh.add_to_global({1, 2, 3, 4});
    EXPECT_EQ(propose(fresh, {200}, {1, 2}), (std::vector<int32_t>{3, 4}));
}

TEST(SuffixPathDraft, ShrinkingStreamIsIndexedCorrectly) {
    SuffixPathDraft d;
    propose(d, {1, 2, 3, 4, 5}, {6, 7});
    // The same stream cut back and continued differently.
    EXPECT_EQ(propose(d, {1, 2, 3, 4, 5}, {1, 2}), (std::vector<int32_t>{3, 4}));
}

TEST(SuffixPathDraft, WindowBoundsTheLocalSearch) {
    SuffixPathConfig c;
    c.max_indexed_tokens = 4;
    SuffixPathDraft d(c);
    EXPECT_TRUE(propose(d, {1, 2, 3, 9, 9, 9, 9, 9}, {1, 2}).empty());
}

TEST(SuffixPathDraft, GlobalStoreIsBounded) {
    SuffixPathConfig c;
    c.max_global_tokens = 16;
    SuffixPathDraft d(c);
    for (int i = 0; i < 20; ++i) d.add_to_global({1, 2, 3, 4});
    EXPECT_LE(d.global_size(), 16u);
}

// ── Length by expected value (--suffix-length value, the server's default) ──

namespace {

constexpr int32_t kThink = 900, kThinkEnd = 901, kTool = 902, kToolEnd = 903, kTurn = 904;

qinf::draft_value::AcceptTable flat_table(float p) {
    qinf::draft_value::AcceptTable t{};
    for (auto& r : t.p)
        for (auto& m : r)
            for (auto& s : m)
                for (auto& c : s) c = p;
    return t;
}

SuffixPathConfig by_value(const qinf::draft_value::AcceptTable& t) {
    SuffixPathConfig c;
    c.by_value = true;
    c.table = &t;
    c.markers = {kThink, kThinkEnd, kTool, kToolEnd, kTurn};
    return c;
}

}  // namespace

TEST(SuffixPathDraft, ByValueDraftsNothingWhenAcceptanceIsTooLow) {
    const auto table = flat_table(0.2f);
    SuffixPathDraft d(by_value(table));
    EXPECT_TRUE(propose(d, {7, 1, 2, 3, 4, 5, 9}, {1, 2, 3}).empty());
}

TEST(SuffixPathDraft, ByValueDraftsThePathWhenItIsWorthIt) {
    const auto table = flat_table(0.99f);
    SuffixPathDraft d(by_value(table));
    EXPECT_EQ(propose(d, {7, 1, 2, 3, 4, 5, 9}, {1, 2, 3}), (std::vector<int32_t>{4, 5, 9}));
}

TEST(SuffixPathDraft, ByValueReadsTheRegionFromTheStream) {
    auto table = flat_table(0.99f);
    for (auto& m : table.p[static_cast<int>(qinf::draft_value::Region::Thinking)])
        for (auto& s : m)
            for (auto& c : s) c = 0.1f;               // thinking: never worth it
    SuffixPathDraft d(by_value(table));
    const std::vector<int32_t> history{7, 1, 2, 3, 4, 5, 9};
    std::vector<int32_t> prompt = history;
    prompt.push_back(kThink);
    EXPECT_TRUE(propose(d, prompt, {1, 2, 3}).empty());
    // The same suffix after the reasoning closed is drafted.
    EXPECT_EQ(propose(d, prompt, {kThinkEnd, 1, 2, 3}), (std::vector<int32_t>{4, 5, 9}));
}

TEST(SuffixPathDraft, ByValueNeedsATable) {
    SuffixPathConfig c;
    c.by_value = true;
    EXPECT_THROW(SuffixPathDraft{c}, std::runtime_error);
}

TEST(SuffixPathDraft, ThePathCarriesItsSharesAndCounts) {
    SuffixPathDraft d;
    static const std::vector<float> no_hidden;
    // Two earlier "1 2", and the token before the last one matches neither.
    const std::vector<int32_t> prompt{8, 1, 2, 3, 9, 1, 2, 4, 0}, generated{1, 2};
    const SuffixPathDraft::Path p = d.path({prompt, generated, no_hidden, 0, 0, -1}, false, 0.05);
    ASSERT_FALSE(p.tokens.empty());
    ASSERT_EQ(p.steps.size(), p.tokens.size());
    EXPECT_EQ(p.match, 2);
    EXPECT_EQ(p.steps[0].count, 2);
    EXPECT_DOUBLE_EQ(p.steps[0].share, 0.5);
}

TEST(SuffixPathDraft, SlotsKeepTheirOwnIndexAndShareTheGlobalStore) {
    SuffixPathDraft d;
    static const std::vector<float> no_hidden;
    const std::vector<int32_t> pa{100}, ga{1, 2, 3, 4}, pb{200}, gb{1, 2};
    DraftContext a{pa, ga, no_hidden, 0, 0, -1}, b{pb, gb, no_hidden, 1, 0, -1};
    // Alternating between two slots is not "another stream took over".
    for (int i = 0; i < 3; ++i) {
        d.propose(a);
        EXPECT_TRUE(d.propose(b).empty()) << "slot 1 has nothing to copy from";
        EXPECT_EQ(d.global_size(), 0u);
    }
    // Slot 0 moves to another conversation: its old output goes to the store,
    // and slot 1 drafts from it.
    const std::vector<int32_t> pc{300}, gc{7};
    DraftContext c{pc, gc, no_hidden, 0, 0, -1};
    d.propose(c);
    EXPECT_EQ(d.propose(b), (std::vector<int32_t>{3, 4}));
}

