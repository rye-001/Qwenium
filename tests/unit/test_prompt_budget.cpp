// test_prompt_budget.cpp — co-located unit test for src/cli/prompt_budget.h.
// The CLI's pre-prefill prompt-size guard, without a model: one row is kept for
// the reply, the refusal names the ceiling and the actual count (the fail-loud
// contract) in the server's words, it is a PromptTooLarge (chat recovers from
// it by type), and a context of 0 means "no limit".

#include <gtest/gtest.h>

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