// test_slot_checkpoints.cpp — the per-slot recurrent-checkpoint set, model-free.
//
// Pins src/server/slot_checkpoints.h: where a prefill places checkpoints
// (system end, every 16384 tokens, prompt end, reuse boundary), the cap and the
// eviction rule, the pick of the deepest checkpoint at or below a common
// prefix, and that --slot-checkpoints 1 (and 2) is exactly the legacy pair.
// Scheduler-level behaviour (cuts handed to the engine, rewinds, forks, drops)
// is in test_inference_server.cpp.

#include <vector>

#include <gtest/gtest.h>

#include "../../src/server/slot_checkpoints.h"

namespace sc = qinf::slot_ckpt;
using Entries = std::vector<sc::Entry>;
using Positions = std::vector<size_t>;

namespace {

sc::Policy policy(size_t cap) {
    sc::Policy p;
    p.cap = cap;
    return p;
}

Positions pos_of(const Entries& e) { return sc::positions_of(e); }

unsigned roles_at(const Entries& e, size_t pos) {
    for (const auto& x : e)
        if (x.pos == pos) return x.roles;
    return 0;
}

}  // namespace

TEST(SlotCheckpointPolicy, CapsOneAndTwoAreTheLegacyPair) {
    EXPECT_TRUE(policy(1).legacy());
    EXPECT_TRUE(policy(2).legacy());
    EXPECT_FALSE(policy(3).legacy());
    EXPECT_FALSE(policy(8).legacy());
}

TEST(SystemEnd, IsJustPastTheFirstStopTokenAtLeastTheMinimumIn) {
    EXPECT_EQ(sc::system_end_from_stops({}, 1024), 0u);
    EXPECT_EQ(sc::system_end_from_stops({2977}, 1024), 2978u);
    // A short leading message (Qwen4's 11-token one) is skipped: the next stop is the system end.
    EXPECT_EQ(sc::system_end_from_stops({11, 1690, 3057}, 1024), 1691u);
    EXPECT_EQ(sc::system_end_from_stops({11, 700}, 1024), 0u);
    EXPECT_EQ(sc::system_end_from_stops({1022}, 1024), 0u);   // 1023 tokens: too short
    EXPECT_EQ(sc::system_end_from_stops({1023}, 1024), 1024u);
}

TEST(PlanPrefill, AColdLongPromptSavesSystemEndPeriodicAndPromptEnd) {
    const auto plan = sc::plan_prefill({}, 0, 40000, 3000, policy(8));
    EXPECT_EQ(plan.save, (Positions{3000, 16384, 32768, 39996}));
    EXPECT_TRUE(plan.drop.empty());
    EXPECT_EQ(pos_of(plan.entries), plan.save);
    EXPECT_EQ(roles_at(plan.entries, 3000), unsigned(sc::kSystemEnd));
    EXPECT_EQ(roles_at(plan.entries, 16384), unsigned(sc::kPeriodic));
    EXPECT_EQ(roles_at(plan.entries, 39996), unsigned(sc::kPromptEnd));
}

TEST(PlanPrefill, AWarmSuffixPlacesNothingBeforeWhereItStarts) {
    // The slot already holds [0, 20000): the system end and 16384 are behind it.
    Entries existing;
    sc::add_role(existing, 3000, sc::kSystemEnd);
    sc::add_role(existing, 16384, sc::kPeriodic);
    sc::add_role(existing, 20000, sc::kBoundary);
    const auto plan = sc::plan_prefill(existing, 20000, 40000, 3000, policy(8));
    EXPECT_EQ(plan.save, (Positions{32768, 39996}));
    EXPECT_EQ(pos_of(plan.entries), (Positions{3000, 16384, 20000, 32768, 39996}));
}

TEST(PlanPrefill, ASystemEndInsideThePromptTailIsNotPlaced) {
    const auto at_end = sc::plan_prefill({}, 0, 3000, 2998, policy(8));   // not before the prompt end
    EXPECT_EQ(at_end.save, (Positions{2996}));
    const auto none = sc::plan_prefill({}, 0, 3000, 0, policy(8));        // no system end known
    EXPECT_EQ(none.save, (Positions{2996}));
}

TEST(PlanPrefill, ATinyPromptTakesNoCheckpoint) {
    Entries existing;
    sc::add_role(existing, 2, sc::kBoundary);
    const auto plan = sc::plan_prefill(existing, 2, 4, 0, policy(8));   // n <= tail
    EXPECT_TRUE(plan.save.empty());
    EXPECT_EQ(plan.entries.size(), 1u);
}

TEST(PlanPrefill, APromptEndThatFallsBehindTheStartSitsOnTheStart) {
    // A 2-token suffix: the prompt end (n - 4) is before `start`; the old rule
    // checkpoints at the start (cut 0). It is the boundary's position: one state.
    Entries existing;
    sc::add_role(existing, 5000, sc::kBoundary);
    const auto plan = sc::plan_prefill(existing, 5000, 5002, 0, policy(8));
    EXPECT_TRUE(plan.save.empty());
    EXPECT_EQ(roles_at(plan.entries, 5000), unsigned(sc::kBoundary | sc::kPromptEnd));
}

TEST(PlanPrefill, NeverPlacesTwoEntriesAtOnePosition) {
    // The system end is also the 16384-multiple: one entry, both roles.
    const auto plan = sc::plan_prefill({}, 0, 20000, 16384, policy(8));
    EXPECT_EQ(plan.save, (Positions{16384, 19996}));
    EXPECT_EQ(roles_at(plan.entries, 16384), unsigned(sc::kSystemEnd | sc::kPeriodic));
}

TEST(Evict, TakesTheEntryWhoseLossCostsTheFewestTokens) {
    Entries e;
    sc::add_role(e, 2000, sc::kSystemEnd);
    sc::add_role(e, 16384, sc::kPeriodic);
    sc::add_role(e, 32768, sc::kPeriodic);
    sc::add_role(e, 49152, sc::kPeriodic);
    sc::add_role(e, 60000, sc::kPromptEnd);
    // 16384 is 14384 past its predecessor; 32768 and 49152 are 16384 past theirs.
    const auto dropped = sc::evict(e, 4);
    EXPECT_EQ(dropped, (Positions{16384}));
    EXPECT_EQ(pos_of(e), (Positions{2000, 32768, 49152, 60000}));
    // Now 32768 is 30768 past the system end, 49152 is 16384 past 32768.
    EXPECT_EQ(sc::evict(e, 3), (Positions{49152}));
}

TEST(Evict, ATieGoesToTheLowerPosition) {
    Entries e;
    sc::add_role(e, 1000, sc::kSystemEnd);
    sc::add_role(e, 11000, sc::kPeriodic);   // gap 10000
    sc::add_role(e, 21000, sc::kPeriodic);   // gap 10000
    sc::add_role(e, 40000, sc::kPromptEnd);
    EXPECT_EQ(sc::evict(e, 3), (Positions{11000}));
}

TEST(Evict, NeverTakesTheSystemEndTheNewestPromptEndOrTheNewestBoundary) {
    Entries e;
    sc::add_role(e, 1500, sc::kSystemEnd);
    sc::add_role(e, 1501, sc::kBoundary);     // a gap of 1: the cheapest to lose
    sc::add_role(e, 1504, sc::kPromptEnd);    // a gap of 3
    sc::add_role(e, 16384, sc::kPeriodic);
    EXPECT_EQ(sc::evict(e, 3), (Positions{16384}));
    EXPECT_EQ(pos_of(e), (Positions{1500, 1501, 1504}));
    // Nothing unprotected is left: the set stays over a cap it cannot meet.
    EXPECT_TRUE(sc::evict(e, 2).empty());
    EXPECT_EQ(e.size(), 3u);
}

TEST(Evict, AnOlderPromptEndAndBoundaryAreOrdinaryEntries) {
    Entries e;
    sc::add_role(e, 1500, sc::kSystemEnd);
    sc::add_role(e, 8000, sc::kPromptEnd);    // an old turn's
    sc::add_role(e, 8010, sc::kBoundary);     // an old turn's
    sc::add_role(e, 30000, sc::kPromptEnd);   // the newest
    sc::add_role(e, 30010, sc::kBoundary);    // the newest
    const auto dropped = sc::evict(e, 4);
    EXPECT_EQ(dropped, (Positions{8010}));    // 10 tokens past 8000: the cheapest
    EXPECT_EQ(sc::newest_with_role(e, sc::kPromptEnd), 30000u);
    EXPECT_EQ(sc::newest_with_role(e, sc::kBoundary), 30010u);
}

TEST(PlanPrefill, TheCapHoldsAndAPlannedEntryThatLosesIsNeverSaved) {
    // cap 3: system end + newest boundary + the prompt end are all there is room for.
    Entries existing;
    sc::add_role(existing, 3000, sc::kSystemEnd);
    sc::add_role(existing, 20000, sc::kBoundary);
    const auto plan = sc::plan_prefill(existing, 20000, 40000, 3000, policy(3));
    // 32768 was planned, then evicted (an old boundary stays, the new prompt end is protected):
    EXPECT_LE(plan.entries.size(), 3u);
    for (size_t p : plan.save) EXPECT_TRUE(sc::has_entry(plan.entries, p)) << p;
    EXPECT_EQ(sc::newest_with_role(plan.entries, sc::kPromptEnd), 39996u);
    EXPECT_NE(roles_at(plan.entries, 3000) & sc::kSystemEnd, 0u);
}

TEST(PlanPrefill, AnEvictedExistingEntryIsDropped) {
    Entries existing;
    sc::add_role(existing, 3000, sc::kSystemEnd);
    sc::add_role(existing, 9000, sc::kPromptEnd);
    sc::add_role(existing, 9010, sc::kBoundary);
    const auto plan = sc::plan_prefill(existing, 9010, 12000, 3000, policy(3));
    EXPECT_EQ(plan.save, (Positions{11996}));
    EXPECT_EQ(plan.drop, (Positions{9000}));   // the old prompt end made room
    EXPECT_EQ(pos_of(plan.entries), (Positions{3000, 9010, 11996}));
}

TEST(PlanPrefill, TheLegacyPairKeepsOnlyTheBoundaryAndTheNewPromptEnd) {
    for (size_t cap : {size_t(1), size_t(2)}) {
        Entries existing;
        sc::add_role(existing, 3000, sc::kSystemEnd);       // a set-mode leftover: not kept
        sc::add_role(existing, 4996, sc::kPromptEnd);       // last prompt's end: replaced
        sc::add_role(existing, 5000, sc::kBoundary);
        const auto plan = sc::plan_prefill(existing, 5000, 40000, 3000, policy(cap));
        EXPECT_EQ(plan.save, (Positions{39996})) << cap;    // no system end, no periodic
        EXPECT_EQ(plan.drop, (Positions{3000, 4996})) << cap;
        EXPECT_EQ(pos_of(plan.entries), (Positions{5000, 39996})) << cap;
        EXPECT_EQ(roles_at(plan.entries, 5000), unsigned(sc::kBoundary));
    }
}

TEST(PlanPrefill, TheLegacyPairReplacesAPromptEndSittingOnTheNewOne) {
    // Rewound to the old prompt end (5000), and the new prompt ends there too:
    // the position is saved again, not dropped.
    Entries existing;
    sc::add_role(existing, 5000, sc::kPromptEnd);
    const auto plan = sc::plan_prefill(existing, 5000, 5002, 0, policy(1));
    EXPECT_EQ(plan.save, (Positions{5000}));
    EXPECT_TRUE(plan.drop.empty());
    EXPECT_EQ(pos_of(plan.entries), (Positions{5000}));
}

TEST(PlanBoundary, AddsTheRoleAndSaysWhetherAStateMustBeSaved) {
    Entries e;
    sc::add_role(e, 3000, sc::kSystemEnd);
    Positions drop;
    EXPECT_TRUE(sc::plan_boundary(e, 20000, policy(8), drop));
    EXPECT_TRUE(drop.empty());
    EXPECT_EQ(pos_of(e), (Positions{3000, 20000}));
    // A boundary where an entry already sits saves nothing.
    EXPECT_FALSE(sc::plan_boundary(e, 3000, policy(8), drop));
    EXPECT_EQ(roles_at(e, 3000), unsigned(sc::kSystemEnd | sc::kBoundary));
}

TEST(PlanBoundary, EvictsWhenTheSetIsFull) {
    Entries e;
    sc::add_role(e, 3000, sc::kSystemEnd);
    sc::add_role(e, 9000, sc::kPromptEnd);
    sc::add_role(e, 9010, sc::kBoundary);
    Positions drop;
    EXPECT_TRUE(sc::plan_boundary(e, 12000, policy(3), drop));
    // Newest boundary 12000 and system end are protected; the prompt end (9000)
    // is the newest prompt end, so the old boundary goes.
    EXPECT_EQ(drop, (Positions{9010}));
    EXPECT_EQ(pos_of(e), (Positions{3000, 9000, 12000}));
}

TEST(PlanBoundary, TheLegacyPairReplacesItsOldBoundary) {
    Entries e;
    sc::add_role(e, 4000, sc::kBoundary);
    sc::add_role(e, 9000, sc::kPromptEnd);
    Positions drop;
    // The prompt end already sits at 9000: it becomes the boundary too, nothing to save.
    EXPECT_FALSE(sc::plan_boundary(e, 9000, policy(1), drop));
    EXPECT_EQ(drop, (Positions{4000}));
    EXPECT_EQ(roles_at(e, 9000), unsigned(sc::kBoundary | sc::kPromptEnd));
}

TEST(Restorable, TheLegacyPairRestoresOnlyThePromptEnd) {
    Entries e;
    sc::add_role(e, 3000, sc::kSystemEnd);
    sc::add_role(e, 9000, sc::kPromptEnd);
    sc::add_role(e, 9010, sc::kBoundary);
    EXPECT_EQ(sc::restorable_positions(e, policy(1)), (Positions{9000}));
    EXPECT_EQ(sc::restorable_positions(e, policy(8)), (Positions{3000, 9000, 9010}));
}

TEST(Deepest, IsTheLargestPositionAtOrBelowTheLimit) {
    const Positions p{3000, 16384, 32768, 39996};
    EXPECT_EQ(sc::deepest_at_or_below(p, 50000), 39996u);
    EXPECT_EQ(sc::deepest_at_or_below(p, 39995), 32768u);
    EXPECT_EQ(sc::deepest_at_or_below(p, 32768), 32768u);
    EXPECT_EQ(sc::deepest_at_or_below(p, 2999), 0u);
    EXPECT_EQ(sc::deepest_at_or_below({}, 100), 0u);
}

TEST(TrimAbove, DropsEveryEntryPastTheCut) {
    Entries e;
    sc::add_role(e, 3000, sc::kSystemEnd);
    sc::add_role(e, 16384, sc::kPeriodic);
    sc::add_role(e, 39996, sc::kPromptEnd);
    EXPECT_EQ(sc::trim_above(e, 20000), (Positions{39996}));
    EXPECT_EQ(pos_of(e), (Positions{3000, 16384}));
}
