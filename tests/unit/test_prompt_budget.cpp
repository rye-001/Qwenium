// test_prompt_budget.cpp — co-located unit test for src/cli/prompt_budget.h.
// The CLI's pre-prefill prompt-size guard and the decode-side rows-left budget,
// without a model: one row is kept for the reply, the refusal names the ceiling
// and the actual count (the fail-loud contract) in the server's words, it is a
// PromptTooLarge (chat recovers from it by type), and a context of 0 means "no
// limit".

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "../../src/cli/prompt_budget.h"

TEST(PromptBudget, KeepsOneRowForTheReply) {
    EXPECT_NO_THROW(require_prompt_fits(63, 64));
    EXPECT_NO_THROW(require_prompt_fits(0, 64));
    EXPECT_THROW(require_prompt_fits(64, 64), PromptTooLarge);   // fills the context
    EXPECT_THROW(require_prompt_fits(65, 64), PromptTooLarge);
}

TEST(PromptBudget, RefusalNamesCeilingThenActual) {
    try {
        require_prompt_fits(131993, 131072);
        FAIL() << "expected a refusal";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("prompt too large"), std::string::npos);
        EXPECT_NE(msg.find("131071"), std::string::npos);   // expected ceiling
        EXPECT_NE(msg.find("131993"), std::string::npos);   // actual count
    }
}

TEST(PromptBudget, MessageMatchesTheServerGuard) {
    // src/server/inference_server.h builds the same sentence; a drift here is
    // a drift in what the two front ends tell the user.
    try {
        require_prompt_fits(200, 64);
        FAIL() << "expected a refusal";
    } catch (const std::runtime_error& e) {
        EXPECT_EQ(e.what(),
                  std::string("prompt too large; expected: <= 63 tokens, "
                              "actual: 200"));
    }
}

TEST(PromptBudget, ZeroContextMeansNoLimit) {
    EXPECT_NO_THROW(require_prompt_fits(1000000, 0));
}

TEST(PromptBudget, RowsLeftCountsDownToZeroAndNeverPastIt) {
    EXPECT_EQ(rows_left(0, 12), 12u);
    EXPECT_EQ(rows_left(11, 12), 1u);    // exactly one row left: one plain step
    EXPECT_EQ(rows_left(12, 12), 0u);    // full
    EXPECT_EQ(rows_left(50, 12), 0u);    // clamped, never negative
}

TEST(PromptBudget, RowsLeftIsUnboundedWithoutALimit) {
    // --ctx-size 0 means "no limit": the decode loops must not read that as
    // "no room", or generation would stop after one token.
    EXPECT_EQ(rows_left(0, 0), std::numeric_limits<std::size_t>::max());
    EXPECT_EQ(rows_left(1000000, 0), std::numeric_limits<std::size_t>::max());
}

TEST(PromptBudget, SpeculativeStepNeedsRoomForTheDecodeRowPlusTheDraft) {
    // room_for_speculation(rows_left, widest_draft): a verify writes one row per
    // draft token on top of the row the step's own token needs.
    EXPECT_FALSE(room_for_speculation(0, 0));
    EXPECT_FALSE(room_for_speculation(1, 1));   // one draft, no row for the token
    EXPECT_TRUE(room_for_speculation(2, 1));
    EXPECT_FALSE(room_for_speculation(3, 3));
    EXPECT_TRUE(room_for_speculation(4, 3));
    // No limit ⇒ speculation is never refused for want of room.
    EXPECT_TRUE(room_for_speculation(rows_left(0, 0), 64));
}