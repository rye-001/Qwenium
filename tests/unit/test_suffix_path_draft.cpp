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
