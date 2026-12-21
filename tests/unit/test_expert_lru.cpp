// test_expert_lru.cpp — the per-layer expert cache bookkeeping (engine/expert_lru.h).
// Pure: no ggml, no files, no model.

#include <gtest/gtest.h>

#include <set>
#include <vector>

#include "../../src/engine/expert_lru.h"

using qinf::engine::ExpertLru;

namespace {
struct Step {
    std::vector<int32_t> places;
    std::vector<ExpertLru::Miss> misses;
};
Step run(ExpertLru& lru, std::vector<int32_t> ids) {
    Step s;
    lru.assign(ids.data(), ids.size(), s.places, s.misses);
    return s;
}
}  // namespace

TEST(ExpertLru, ColdStartFillsPlacesInOrderAndReportsEveryExpertOnce) {
    ExpertLru lru(8, 4);
    const Step s = run(lru, {5, 2, 5, 7});
    ASSERT_EQ(s.misses.size(), 3u);               // 5, 2, 7 — the repeat is not a second load
    EXPECT_EQ(s.misses[0].expert, 5);
    EXPECT_EQ(s.misses[1].expert, 2);
    EXPECT_EQ(s.misses[2].expert, 7);
    EXPECT_EQ(s.places[0], s.places[2]);          // both 5s share a place
    EXPECT_EQ(lru.place_of(5), s.places[0]);
    EXPECT_EQ(lru.expert_at(s.places[1]), 2);
}

TEST(ExpertLru, HitsLoadNothing) {
    ExpertLru lru(8, 4);
    run(lru, {1, 2, 3});
    const Step s = run(lru, {3, 1});
    EXPECT_TRUE(s.misses.empty());
    EXPECT_EQ(s.places[0], lru.place_of(3));
    EXPECT_EQ(s.places[1], lru.place_of(1));
}

TEST(ExpertLru, EvictsTheLeastRecentlyUsed) {
    ExpertLru lru(8, 3);
    run(lru, {0, 1, 2});
    run(lru, {0});                // 1 is now the oldest, then 2
    const Step s = run(lru, {5}); // must take 1's place
    ASSERT_EQ(s.misses.size(), 1u);
    EXPECT_EQ(lru.place_of(1), -1);
    EXPECT_GE(lru.place_of(0), 0);
    EXPECT_GE(lru.place_of(2), 0);
    EXPECT_EQ(lru.expert_at(s.misses[0].place), 5);
}

TEST(ExpertLru, TheIdsOfOneStepAreNeverEvictedByThatStep) {
    // 3 places, all old; a step asks for the OLDEST (hit) and two new ones. The
    // hit must survive: the misses take the other two places.
    ExpertLru lru(8, 3);
    run(lru, {0, 1, 2});          // 0 is the oldest
    const Step s = run(lru, {6, 0, 7});
    EXPECT_GE(lru.place_of(0), 0) << "a hit of the current step was evicted";
    EXPECT_EQ(s.misses.size(), 2u);
    std::set<int32_t> places(s.places.begin(), s.places.end());
    EXPECT_EQ(places.size(), 3u) << "two ids of one step share a place";
    for (size_t i = 0; i < s.places.size(); ++i) {
        const int32_t ids[] = {6, 0, 7};
        EXPECT_EQ(lru.expert_at(s.places[i]), ids[i]);
    }
}

TEST(ExpertLru, MoreDistinctExpertsThanPlacesIsRefusedWithTheNumbers) {
    ExpertLru lru(8, 3);
    try {
        run(lru, {0, 1, 2, 3});
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("distinct experts of one step"), std::string::npos) << m;
        EXPECT_NE(m.find("<= 3"), std::string::npos) << m;
    }
}

TEST(ExpertLru, OutOfRangeIdIsRefusedNamingIt) {
    ExpertLru lru(8, 4);
    try {
        run(lru, {1, 9});
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("0..7"), std::string::npos) << m;
        EXPECT_NE(m.find("actual 9"), std::string::npos) << m;
    }
}

TEST(ExpertLru, ForgetDropsAFailedLoadAndTheNextStepReloadsIt) {
    ExpertLru lru(8, 4);
    const Step a = run(lru, {3, 4});
    lru.forget(a.places[0]);
    EXPECT_EQ(lru.place_of(3), -1);
    const Step b = run(lru, {3});
    ASSERT_EQ(b.misses.size(), 1u);
    EXPECT_EQ(b.misses[0].expert, 3);
}

TEST(ExpertLru, ConstructorRefusesMorePlacesThanExperts) {
    EXPECT_THROW(ExpertLru(4, 5), std::runtime_error);
    EXPECT_THROW(ExpertLru(4, 0), std::runtime_error);
}

TEST(ExpertLru, EveryPlaceIsConsistentAfterManyRandomSteps) {
    ExpertLru lru(32, 8);
    uint32_t x = 12345;
    for (int step = 0; step < 500; ++step) {
        std::vector<int32_t> ids;
        const int n = 1 + step % 8;
        for (int i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; ids.push_back(static_cast<int32_t>((x >> 8) % 32)); }
        const Step s = run(lru, ids);
        for (size_t i = 0; i < ids.size(); ++i) EXPECT_EQ(lru.expert_at(s.places[i]), ids[i]);
        for (int e = 0; e < 32; ++e) {
            const int p = lru.place_of(e);
            if (p >= 0) EXPECT_EQ(lru.expert_at(p), e);
        }
    }
}

// ── fill: the cache after a pass that ran from a layer buffer ────────────────

namespace {
std::vector<ExpertLru::Miss> fill(ExpertLru& lru, std::vector<int32_t> ids) {
    std::vector<ExpertLru::Miss> copies;
    lru.fill(ids.data(), ids.size(), copies);
    return copies;
}
}  // namespace

TEST(ExpertLruFill, ColdCacheHoldsTheLastDistinctExpertsAndTheOldestOfThemIsEvictedFirst) {
    ExpertLru lru(8, 4);
    // Token order 0 1 2 3 4 5 1 6: the last four distinct are 4 5 1 6 (oldest first).
    const auto copies = fill(lru, {0, 1, 2, 3, 4, 5, 1, 6});
    ASSERT_EQ(copies.size(), 4u);
    EXPECT_EQ(copies[0].expert, 4);   // copied oldest first, into the lowest free places
    EXPECT_EQ(copies[1].expert, 5);
    EXPECT_EQ(copies[2].expert, 1);
    EXPECT_EQ(copies[3].expert, 6);
    for (int e : {4, 5, 1, 6}) EXPECT_GE(lru.place_of(e), 0) << e;
    for (int e : {0, 2, 3, 7}) EXPECT_EQ(lru.place_of(e), -1) << e;
    // LRU order = the pass's order: new experts evict 4, then 5, then 1, then 6.
    const int victims[] = {4, 5, 1, 6}, fresh[] = {7, 0, 2, 3};
    for (int k = 0; k < 4; ++k) {
        const Step s = run(lru, {fresh[k]});
        ASSERT_EQ(s.misses.size(), 1u);
        EXPECT_EQ(lru.place_of(victims[k]), -1) << "expected " << victims[k] << " to be the one evicted";
    }
}

TEST(ExpertLruFill, ExpertsAlreadyCachedKeepTheirPlaceAndAreRefreshedInPassOrder) {
    ExpertLru lru(8, 4);
    run(lru, {0, 1, 2, 3});                         // places 0..3, oldest use = expert 0
    const int32_t p0 = lru.place_of(0), p3 = lru.place_of(3);
    const auto copies = fill(lru, {5, 0, 6});       // newest first: 6 0 5
    ASSERT_EQ(copies.size(), 2u);                   // 5 and 6; 0 is already there
    EXPECT_EQ(copies[0].expert, 5);
    EXPECT_EQ(copies[1].expert, 6);
    EXPECT_EQ(lru.place_of(0), p0);                 // unchanged
    EXPECT_EQ(lru.place_of(3), p3);                 // not in the pass: stays, but is now the oldest
    EXPECT_EQ(lru.place_of(1), -1);                 // the least recent of the others went first
    EXPECT_EQ(lru.place_of(2), -1);
    // Evicted in order: 3 (untouched), then 5, then 0, then 6.
    const int victims[] = {3, 5, 0, 6}, fresh[] = {7, 1, 2, 4};
    for (int k = 0; k < 4; ++k) {
        run(lru, {fresh[k]});
        EXPECT_EQ(lru.place_of(victims[k]), -1) << "expected " << victims[k] << " to be the one evicted";
    }
}

TEST(ExpertLruFill, APassWithFewerDistinctExpertsThanPlacesLeavesTheRestAsItWasButOlder) {
    ExpertLru lru(8, 4);
    run(lru, {0, 1, 2, 3});
    const auto copies = fill(lru, {2, 2, 6, 6});    // distinct, newest first: 6 2
    ASSERT_EQ(copies.size(), 1u);
    EXPECT_EQ(copies[0].expert, 6);
    EXPECT_EQ(lru.place_of(0), -1);                 // 0 was the least recent: it made room
    EXPECT_GE(lru.place_of(1), 0);
    EXPECT_GE(lru.place_of(3), 0);
    EXPECT_GE(lru.place_of(2), 0);
}

TEST(ExpertLruFill, AnIdOutOfRangeIsRefusedWithItsPosition) {
    ExpertLru lru(8, 4);
    std::vector<ExpertLru::Miss> copies;
    const int32_t ids[] = {1, 9, 2};
    try {
        lru.fill(ids, 3, copies);
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("actual 9"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("position 1"), std::string::npos) << e.what();
    }
}
