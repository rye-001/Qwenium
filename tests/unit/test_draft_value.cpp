// test_draft_value.cpp — the region tracker and the draft-length choice. Pure.
#include <gtest/gtest.h>

#include "sampling/draft_value.h"

#include <vector>

using namespace qinf::draft_value;

namespace {

constexpr int32_t kThink = 100, kThinkEnd = 101, kTool = 102, kToolEnd = 103, kTurn = 104;
const Markers kMarkers{kThink, kThinkEnd, kTool, kToolEnd, kTurn};

// A table where every path token is accepted with probability `p`.
AcceptTable flat(float p) {
    AcceptTable t{};
    for (auto& r : t.p)
        for (auto& m : r)
            for (auto& s : m)
                for (auto& c : s) c = p;
    return t;
}

std::vector<PathStep> path_of(std::size_t n) { return std::vector<PathStep>(n, PathStep{1.0, 1}); }

}  // namespace

TEST(RegionTracker, AReplyThatOpensInItsReasoningIsThinkingUntilItCloses) {
    const std::vector<int32_t> prompt{kTurn, 1, 2, kTurn, 3, kThink, 4};
    EXPECT_EQ(region_of(prompt, {}, kMarkers), Region::Thinking);
    EXPECT_EQ(region_of(prompt, {5, 6}, kMarkers), Region::Thinking);
    EXPECT_EQ(region_of(prompt, {5, kThinkEnd, 6}, kMarkers), Region::Text);
    EXPECT_EQ(region_of(prompt, {5, kThinkEnd, 6, kTool, 7}, kMarkers), Region::ToolCall);
    EXPECT_EQ(region_of(prompt, {kThinkEnd, kTool, 7, kToolEnd, 8}, kMarkers), Region::Text);
    EXPECT_EQ(region_of(prompt, {kThinkEnd, kTool, 7, kToolEnd, kTool}, kMarkers), Region::ToolCall);
}

TEST(RegionTracker, TheLatestMarkerInTheHistoryDecides) {
    // Thinking off: the generation prompt closes an empty block.
    EXPECT_EQ(region_of({kTool, 1, kToolEnd, kTurn, kThink, kThinkEnd}, {}, kMarkers), Region::Text);
    // Earlier turns' tool calls do not leak past a new turn.
    EXPECT_EQ(region_of({kTool, 1, kTurn, 2}, {3}, kMarkers), Region::Text);
    EXPECT_EQ(region_of({1, 2, 3}, {4}, kMarkers), Region::Text);   // no marker at all
    EXPECT_EQ(region_of({}, {}, kMarkers), Region::Text);
    // A model without the tokens (-1) never matches the store's separator.
    EXPECT_EQ(region_of({-1}, {-1}, Markers{}), Region::Text);
}

TEST(VerifyCost, IsOneForAPlainStepAndRisesWithTheDraft) {
    EXPECT_DOUBLE_EQ(verify_cost(1), 1.0);
    EXPECT_DOUBLE_EQ(verify_cost(2), 1.32);
    EXPECT_DOUBLE_EQ(verify_cost(16), 3.60);
    EXPECT_GT(verify_cost(9) - verify_cost(8), 5 * (verify_cost(8) - verify_cost(7))) << "the jump behind the kept graphs";
    for (int k = 2; k <= 40; ++k) EXPECT_GT(verify_cost(k), verify_cost(k - 1)) << k;
}

TEST(BestLength, NothingIsDraftedWhenNoLengthBeatsAPlainStep) {
    // One token at p: (1 + p) / 1.32 > 1 needs p > 0.32.
    EXPECT_EQ(best_length(flat(0.30f), Region::Thinking, 8, path_of(15), 1.0).length, 0);
    EXPECT_GT(best_length(flat(0.40f), Region::Thinking, 8, path_of(15), 1.0).length, 0);
    EXPECT_EQ(best_length(flat(0.99f), Region::Text, 8, {}, 1.0).length, 0);
}

TEST(BestLength, ASurerPathIsDraftedLonger) {
    const int weak = best_length(flat(0.45f), Region::Text, 8, path_of(15), 1.0).length;
    const int fair = best_length(flat(0.80f), Region::Text, 8, path_of(15), 1.0).length;
    const Choice sure = best_length(flat(0.99f), Region::Text, 8, path_of(15), 1.0);
    EXPECT_GE(weak, 1);
    EXPECT_LE(weak, 3);
    EXPECT_GT(fair, weak);
    EXPECT_EQ(sure.length, 15);
    EXPECT_GT(sure.value, 4.0);
    EXPECT_EQ(best_length(flat(0.99f), Region::Text, 8, path_of(3), 1.0).length, 3);
}

TEST(BestLength, TheValueIsTheExpectedTokensOverTheCost) {
    const Choice c = best_length(flat(0.5f), Region::Text, 8, path_of(1), 1.0);
    EXPECT_EQ(c.length, 1);
    EXPECT_DOUBLE_EQ(c.value, 1.5 / 1.32);
    EXPECT_EQ(best_length(flat(0.5f), Region::Text, 8, path_of(1), 1.2).length, 0);   // a higher floor
}

TEST(AcceptTable, BucketsCoverTheirRanges) {
    EXPECT_EQ(match_bucket(2), 0);
    EXPECT_EQ(match_bucket(4), 1);
    EXPECT_EQ(match_bucket(8), 2);
    EXPECT_EQ(match_bucket(16), 3);
    EXPECT_EQ(match_bucket(32), 4);
    EXPECT_EQ(match_bucket(79), 5);
    EXPECT_EQ(share_bucket(0.5), 0);
    EXPECT_EQ(share_bucket(0.75), 1);
    EXPECT_EQ(share_bucket(1.0), 2);
    EXPECT_EQ(count_bucket(1), 0);
    EXPECT_EQ(count_bucket(9), 1);
}

TEST(AcceptTable, TheShippedTableIsAProbabilityEverywhere) {
    for (const auto& r : kQwen4Accept.p)
        for (const auto& m : r)
            for (const auto& s : m)
                for (float p : s) {
                    EXPECT_GT(p, 0.0f);
                    EXPECT_LT(p, 1.0f);
                }
    // What it is for: a long unanimous match in a tool call is near certain, a
    // short split one in thinking is not worth a draft.
    EXPECT_GT(kQwen4Accept.p[static_cast<int>(Region::ToolCall)][5][2][1], 0.9f);
    EXPECT_LT(kQwen4Accept.p[static_cast<int>(Region::Thinking)][0][0][0], 0.32f);
}

// ── Several slots in one pass ──────────────────────────────────────────────

TEST(MultiSlot, CostGrowsWithRowsSlotsAndCommits) {
    EXPECT_DOUBLE_EQ(batched_cost(2), 1.40);
    EXPECT_DOUBLE_EQ(multi_verify_cost(2, 2, 0), 1.40);   // no draft = the batched step
    EXPECT_DOUBLE_EQ(multi_verify_cost(2, 4, 0), 1.84);
    EXPECT_NEAR(multi_verify_cost(2, 5, 0), 1.945, 1e-9);   // between the measured points
    EXPECT_NEAR(multi_verify_cost(3, 3, 0), 1.76, 1e-9);
    EXPECT_NEAR(multi_verify_cost(3, 16, 0), 3.77, 1e-9);
    EXPECT_NEAR(multi_verify_cost(2, 4, 2) - multi_verify_cost(2, 4, 0), 0.08, 1e-9);
    for (int rows = 4; rows <= 16; ++rows)
        EXPECT_GT(multi_verify_cost(2, rows, 1), multi_verify_cost(2, rows - 1, 1)) << rows;
}

TEST(MultiSlot, NothingWorthDraftingKeepsTheBatchedPath) {
    const Allocation a = allocate({{0.2, 0.1}, {}}, {15, 15}, 16);
    EXPECT_EQ(a.length, (std::vector<int>{0, 0}));
    EXPECT_NEAR(a.value, 2 / 1.40, 1e-9);
}

TEST(MultiSlot, LikelyTokensAreTakenAcrossSlotsUnderTheRowBound) {
    const std::vector<double> sure(15, 0.99), poor(15, 0.05);
    const Allocation a = allocate({sure, poor}, {15, 15}, 16);
    EXPECT_GT(a.length[0], 8);
    EXPECT_EQ(a.length[1], 0);
    EXPECT_GT(a.value, 2 / 1.40);
    const Allocation b = allocate({sure, sure, sure}, {15, 15, 15}, 16);
    EXPECT_LE(b.length[0] + b.length[1] + b.length[2] + 3, 16);
    EXPECT_GT(b.length[0] + b.length[1] + b.length[2], 9);
}

TEST(MultiSlot, ASlotsCapIsRespected) {
    const std::vector<double> sure(15, 0.99);
    const Allocation a = allocate({sure, sure}, {0, 3}, 16);
    EXPECT_EQ(a.length[0], 0);
    EXPECT_LE(a.length[1], 3);
    EXPECT_GT(a.length[1], 0);
}

// Two slots with a measured list: flat from 4 to 8 tokens and dear from 9 on, as on Muse Glimmer.
TEST(MultiSlot, AMeasuredListPricesTwoSlots) {
    PriceList p = kQwen4Prices;
    for (int k = 2; k <= 16; ++k) p.shared[k] = k < 4 ? 1.3 : k <= 8 ? 1.65 + 0.01 * k : 2.6 + 0.01 * k;
    const std::vector<double> fair = {0.7, 0.5, 0.35, 0.25, 0.2, 0.15, 0.1};
    const Allocation a = allocate({fair, fair}, {15, 15}, 16, p);
    EXPECT_EQ(a.length, (std::vector<int>{3, 3})) << "the flat stretch is filled and not left";
    EXPECT_NEAR(a.value, (2 + 2 * 1.55) / p.shared[8], 1e-9);
    EXPECT_EQ(allocate({fair, {}}, {15, 0}, 16, p).length, (std::vector<int>{6, 0})) << "a slot that may not guess leaves its room";
    EXPECT_EQ(allocate({fair, fair}, {15, 15}, 16).length, allocate({fair, fair}, {15, 15}, 16, kQwen4Prices).length);
    // Three slots have no list of their own.
    EXPECT_EQ(allocate({fair, fair, fair}, {15, 15, 15}, 16, p).length, allocate({fair, fair, fair}, {15, 15, 15}, 16).length);
}
