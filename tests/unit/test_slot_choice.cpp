// Unit tests for slot_choice::place (src/server/slot_choice): the route a
// request takes, decided from token streams alone -- no server, no engine.
// The picks it is built from (warm_prefix_pick_set, slot_fork_pick, ...) are
// tested with the server's in test_inference_server.cpp.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "../../src/server/slot_choice.h"

namespace {

namespace sc = qinf::slot_choice;
using Tokens = std::vector<int32_t>;

struct State {
    std::vector<Tokens> residents{{1, 2, 3}, {}};
    std::vector<uint64_t> keep_score{3, 0};
    Tokens tokens{1, 2, 3, 4};
    sc::PlacementInput input(bool warm, std::vector<char> active = {0, 0}) const {
        sc::PlacementInput in;
        in.warm_text = warm;
        in.cache_on = warm;
        in.residents = &residents;
        in.active = std::move(active);
        in.keep_score = &keep_score;
        if (warm) {
            in.tokens = &tokens;
            in.checkpoint_sets.resize(residents.size());
            in.prompt_ends.assign(residents.size(), 0);
        }
        return in;
    }
};

TEST(Placement, AStrictPrefixIsAWarmHit) {
    const State s;
    const sc::Placement p = sc::place(s.input(true));
    EXPECT_EQ(p.route, sc::Route::WarmHit);
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 3u);
}

TEST(Placement, ADivergentReplyRewindsToTheCheckpoint) {
    State s;
    s.tokens = {1, 2, 9, 9};
    sc::PlacementInput in = s.input(true);
    in.checkpoint_sets[0] = {2};
    in.idle_s = {1000.0, 0.0};
    const sc::Placement p = sc::place(in);
    EXPECT_EQ(p.route, sc::Route::WarmRewind);
    EXPECT_EQ(p.lcp, 2u);
}

TEST(Placement, AMissNamesTheClosestStream) {
    State s;
    s.tokens = {1, 9, 9, 9};
    sc::PlacementInput in = s.input(true);
    in.prompt_ends[0] = 2;
    const sc::Placement p = sc::place(in);
    EXPECT_EQ(p.route, sc::Route::Cold);
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.closest.slot_id, 0);
    EXPECT_EQ(p.closest.matched, 1u);
    EXPECT_EQ(p.closest_checkpoint, 2u);
}

TEST(Placement, AMissForksFromADecodingSlot) {
    State s;
    const Tokens busy{1, 2, 3};
    sc::PlacementInput in = s.input(true, {1, 0});
    in.fork_sources.resize(2);
    in.fork_sources[0].stream = &busy;
    in.fork_sources[0].len = 3;
    in.fork_kv_only = true;
    in.fork_min_tokens = 2;
    const sc::Placement p = sc::place(in);
    EXPECT_EQ(p.route, sc::Route::Fork);
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.fork.src, 0);
    EXPECT_EQ(p.fork.at, 3u);
}

TEST(Placement, WithoutTheCacheTheFirstFreeSlot) {
    const State s;
    EXPECT_EQ(sc::place(s.input(false, {1, 0})).slot_id, 1);
    EXPECT_EQ(sc::place(s.input(false, {1, 1})).slot_id, -1);
}

TEST(Placement, ImageAndCachedTextOwnTheirPrefill) {
    const State s;
    sc::PlacementInput in = s.input(false);
    in.cached_text = true;
    EXPECT_EQ(sc::place(in).route, sc::Route::CachedText);
    in.image = true;
    EXPECT_EQ(sc::place(in).route, sc::Route::Image);
}

TEST(Placement, AHeldConversationKeepsItsSlotAndCut) {
    EXPECT_EQ(sc::held_placement(1, 7, false).route, sc::Route::WarmHit);
    EXPECT_EQ(sc::held_placement(1, 7, true).route, sc::Route::WarmRewind);
}

}  // namespace
