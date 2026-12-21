// test_expert_stop_rule.cpp — the spin or sleep rule of the signal stop (engine/expert_stop_rule.h). Pure.

#include <gtest/gtest.h>

#include "../../src/engine/expert_stop_rule.h"

using qinf::engine::ExpertStopRule;

namespace {
// `n` stops of which a steady share `p` missed (evenly spread, no randomness).
void feed(ExpertStopRule& r, int n, double p) {
    double acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += p;
        const bool miss = acc >= 1.0;
        if (miss) acc -= 1.0;
        r.observe(miss);
    }
}
}  // namespace

TEST(ExpertStopRule, StartsInSleep) {
    ExpertStopRule r;
    EXPECT_FALSE(r.spin());
    EXPECT_DOUBLE_EQ(r.miss_share(), 1.0);
}

TEST(ExpertStopRule, SpinsOnceMissesAreRareAndSleepsWhenTheyAreCommon) {
    // the shares measured on the M5 Pro (Qwen4 IQ4_XS at 51/102/128/170/218 of 256 experts)
    struct Case { double share; bool spin; };
    for (const Case c : {Case{0.88, false}, Case{0.57, false}, Case{0.42, false}, Case{0.25, true}, Case{0.07, true}, Case{0.0, true}}) {
        ExpertStopRule r;
        feed(r, 400, c.share);
        EXPECT_EQ(r.spin(), c.spin) << "share " << c.share << " average " << r.miss_share();
    }
}

TEST(ExpertStopRule, FromTheSleepStartItTakesAboutOnePassOfStopsToSwitchWhenNothingMisses) {
    ExpertStopRule r;
    int n = 0;
    while (!r.spin() && n < 1000) { r.observe(false); ++n; }
    EXPECT_GT(n, 20);   // not at the first quiet stops
    EXPECT_LT(n, 50);   // within about one 40-layer pass
}

TEST(ExpertStopRule, ABurstOfMissesTakesItBackToSleepAndItComesBackWithoutThem) {
    ExpertStopRule r;
    feed(r, 300, 0.0);
    ASSERT_TRUE(r.spin());
    feed(r, 40, 1.0);                       // a pass of all misses
    EXPECT_FALSE(r.spin());
    feed(r, 200, 0.1);
    EXPECT_TRUE(r.spin());
}

TEST(ExpertStopRule, TheThresholdIsAThird) {
    EXPECT_DOUBLE_EQ(ExpertStopRule::kSpinBelowMissShare, 1.0 / 3.0);
}
