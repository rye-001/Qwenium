// test_inference_server.cpp — warm chat-prefix slot routing and stop with
// requests in flight, model-free.
//
// Exercises slot_choice::warm_prefix_pick — the pure prefix-aware slot
// selector behind --chat-prefix-cache (docs/plan-chat-prefix-cache.md). The rest
// of the warm path (KV retain/clear, suffix prefill at the engine position) is a
// model-on-Metal concern covered by tests/smoke/server_chat_cache_smoke.sh; this
// file pins the matching logic that decides warm-vs-cold and which slot to reuse.
//
// Contract under test:
//   - strict-prefix-append: a slot is reused iff its ENTIRE retained token
//     stream is a prefix of the request AND strictly shorter than it. A shorter
//     common prefix (divergence) is a MISS, never a blind partial rewind — that
//     would corrupt overwrite-semantics recurrent state on hybrid recipes
//     (CLAUDE.md). The one exception: a rewind to the slot's recorded
//     prompt-end checkpoint, whose recurrent state was saved (P5).
//   - longest match wins (most KV reused).
//   - only FREE slots are eligible; active slots are skipped.
//   - no match ⇒ cold (lcp 0) on the free slot cold_slot_pick chooses: an
//     empty one first, else the lowest keep score (GreedyDual-Size: eviction
//     clock + rebuild cost at release) — a side request
//     never evicts the conversation while an older or empty slot is idle.
//     no free slot ⇒ {-1, 0}.

#include <filesystem>
#include <unistd.h>
#include <cstdio>
#include <fstream>
#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include "../../src/engine/graph_compute.h"
#include "../../src/server/inference_server.h"

using qinf::InferenceServer;
namespace slot_choice = qinf::slot_choice;
namespace request_trace = qinf::request_trace;
using Pick = slot_choice::WarmPick;
using Tokens = std::vector<int32_t>;

namespace {

// active[i] == 0 ⇒ free. Helper to express "all slots free".
std::vector<char> all_free(size_t n) { return std::vector<char>(n, 0); }

}  // namespace

TEST(WarmPrefixPick, NoFreeSlotReturnsMinusOne) {
    std::vector<Tokens> residents = {{1, 2}, {3, 4}};
    std::vector<char> active = {1, 1};  // both busy
    Pick p = slot_choice::warm_prefix_pick(residents, active, {1, 2, 3});
    EXPECT_EQ(p.slot_id, -1);
    EXPECT_EQ(p.lcp, 0u);
}

TEST(WarmPrefixPick, AllFreeNoResidentsPicksFirstCold) {
    std::vector<Tokens> residents = {{}, {}, {}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(3), {1, 2, 3});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 0u);  // cold
}

TEST(WarmPrefixPick, StrictPrefixIsAWarmHit) {
    // slot 1 holds [10,20,30], the request is [10,20,30,40] → reuse all 3.
    std::vector<Tokens> residents = {{}, {10, 20, 30}, {}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(3),
                                               {10, 20, 30, 40});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 3u);
}

TEST(WarmPrefixPick, LongestMatchWins) {
    // Both slot 0 ([10,20]) and slot 2 ([10,20,30]) are prefixes of the request;
    // slot 2 reuses more KV, so it wins.
    std::vector<Tokens> residents = {{10, 20}, {99}, {10, 20, 30}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(3),
                                               {10, 20, 30, 40, 50});
    EXPECT_EQ(p.slot_id, 2);
    EXPECT_EQ(p.lcp, 3u);
}

TEST(WarmPrefixPick, ExactEqualIsNotReused) {
    // resident == request (no new turn to append): NOT a strict prefix → cold.
    // (A warm hit must leave a non-empty suffix to prefill and a final token to
    // sample; an exact match has neither.)
    std::vector<Tokens> residents = {{10, 20, 30}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 0u);  // cold
}

TEST(WarmPrefixPick, DivergenceIsNotReused) {
    // resident [10,20,30] shares [10,20] with the request but diverges at idx 2
    // (30 vs 99). Strict-prefix-append refuses it — reusing would need a rewind.
    std::vector<Tokens> residents = {{10, 20, 30}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 99, 40});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 0u);  // cold (the slot's stale KV will be cleared)
}

TEST(WarmPrefixPick, ResidentLongerThanRequestIsNotReused) {
    // resident is longer than the request → cannot be a prefix of it → cold.
    std::vector<Tokens> residents = {{10, 20, 30, 40, 50}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 0u);
}

TEST(WarmPrefixPick, ActiveMatchingSlotIsSkipped) {
    // slot 0 holds the matching prefix but is BUSY; the only free slot (1) has no
    // resident → cold on slot 1 (we never reuse an active slot's live KV).
    std::vector<Tokens> residents = {{10, 20, 30}, {}};
    std::vector<char> active = {1, 0};  // slot 0 busy, slot 1 free
    Pick p = slot_choice::warm_prefix_pick(residents, active,
                                               {10, 20, 30, 40});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 0u);
}

TEST(WarmPrefixPick, NoFreeMatchFallsBackToAFreeSlot) {
    // No free slot's resident is a prefix: cold on a FREE slot. Slot 0 is busy
    // and must not be chosen even though it matches; of the free ones the
    // empty slot 2 goes before slot 1, which still holds a warm prefix.
    std::vector<Tokens> residents = {{10, 20, 30}, {7, 7}, {}};
    std::vector<char> active = {1, 0, 0};
    Pick p = slot_choice::warm_prefix_pick(residents, active,
                                               {10, 20, 30, 40});
    EXPECT_EQ(p.slot_id, 2);  // empty and free, not the busy match
    EXPECT_EQ(p.lcp, 0u);
}

// The agent case (Qwen Code, 2026-12-06): slot 0 holds the conversation, just
// released; a side request with its own system prompt and tools matches
// nothing. It must go cold to the other slot, so the conversation's next turn
// still hits — before, it took the first free slot and evicted slot 0.
TEST(WarmPrefixPick, AColdSideRequestDoesNotEvictTheRecentConversation) {
    std::vector<Tokens> residents = {{1, 2, 3, 4, 5, 6}, {9, 9}};
    std::vector<uint64_t> keep_score = {7, 3};  // slot 0 the costlier to lose
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(2), {50, 51, 52},
                                               {}, keep_score);
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 0u);
}

// The 2026-12-08 case: slot 1 holds the conversation, lowest keep score;
// slot 2 holds a side request. The side request comes back with its tail
// edited (no strict prefix, so cold) — it must overwrite its own old version
// on slot 2, not evict the conversation on slot 1.
TEST(WarmPrefixPick, AColdNearCopyOverwritesItsOldVersion) {
    std::vector<Tokens> residents = {{4, 4}, {1, 2, 3, 4, 5, 6}, {70, 71, 72, 73, 74, 75}};
    std::vector<uint64_t> keep_score = {5, 2, 9};  // slot 1 scores lowest
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(3),
                                               {70, 71, 72, 73, 99, 98, 97},
                                               {}, keep_score);
    EXPECT_EQ(p.slot_id, 2);
    EXPECT_EQ(p.lcp, 0u);  // still cold: the edit is inside the old stream
}

// A share under half the request is a common header, not an earlier version:
// the choice stays with cold_slot_pick. A busy near-copy is never taken.
TEST(SupersededSlotPick, HalfTheRequestOrNoPick) {
    const std::vector<Tokens> res = {{1, 2, 3, 9}, {1, 2, 8}, {}};
    EXPECT_EQ(slot_choice::superseded_slot_pick(res, all_free(3), {1, 2, 3, 4, 5, 6}), 0);  // 3 of 6
    EXPECT_EQ(slot_choice::superseded_slot_pick(res, all_free(3), {1, 2, 3, 4, 5, 6, 7}), -1); // 3 of 7
    EXPECT_EQ(slot_choice::superseded_slot_pick(res, {1, 0, 0}, {1, 2, 3, 4, 5, 6}), -1);  // 0 busy, 1 shares 2
    EXPECT_EQ(slot_choice::superseded_slot_pick(res, {1, 0, 0}, {1, 2, 8, 4}), 1);
    EXPECT_EQ(slot_choice::superseded_slot_pick(res, all_free(3), {5, 6}), -1);
}

// The live misfire (2026-12-08): a 20-token side request shares an 11-token
// header with a 36-token conversation — over half of the request, under half
// of the conversation's prompt. Not its earlier version: no pick. The same
// share against a slot whose last prompt ended at 18 is a near-copy.
TEST(SupersededSlotPick, AHeaderShareDoesNotSupersedeALongerConversation) {
    Tokens conv(36), side(20);
    for (int i = 0; i < 36; ++i) conv[i] = i + 1;
    for (int i = 0; i < 20; ++i) side[i] = i < 11 ? i + 1 : 500 + i;
    EXPECT_EQ(slot_choice::superseded_slot_pick({conv}, all_free(1), side), -1);
    EXPECT_EQ(slot_choice::superseded_slot_pick({conv}, all_free(1), side, {36}), -1);
    Tokens short_prev(conv.begin(), conv.begin() + 18);
    EXPECT_EQ(slot_choice::superseded_slot_pick({short_prev}, all_free(1), side), 0);
    // A checkpoint short of the stream's end is the prompt that counts.
    EXPECT_EQ(slot_choice::superseded_slot_pick({conv}, all_free(1), side, {20}), 0);
}

// GreedyDual-Size, replayed from the live trace (2026-12-08): the 80.7 K
// conversation on slot 0 was released first, then two side requests (22.1 K,
// 21.3 K). By recency slot 0 went to a 912-token side request; by keep score
// (clock 0 + tokens held) the cheaper side slot goes instead.
TEST(ColdSlotPick, ACheapSideSlotGoesBeforeTheConversation) {
    const std::vector<Tokens> warm3 = {{1}, {2}, {3}};
    const std::vector<uint64_t> score = {0 + 80742, 0 + 22067, 0 + 21258};
    EXPECT_EQ(slot_choice::cold_slot_pick(warm3, all_free(3), score), 2);
}

// The clock is what ages an expensive prefix nobody returns to. Applying the
// server's rule — an eviction raises the clock to the evicted score; a release
// scores clock + tokens — a stream of 1 K side requests over two side slots
// eventually evicts a stale 10 K slot instead of churning the side slots
// forever.
TEST(ColdSlotPick, AStaleExpensiveSlotAgesOut) {
    const std::vector<Tokens> warm3 = {{1}, {2}, {3}};
    std::vector<uint64_t> score = {10000, 1000, 1000};  // slot 0: stale 10 K
    uint64_t clock = 0;
    int evictions_before_slot0 = 0;
    for (int i = 0; i < 100; ++i) {
        const int s = slot_choice::cold_slot_pick(warm3, all_free(3), score);
        clock = std::max(clock, score[static_cast<size_t>(s)]);
        if (s == 0) break;
        score[static_cast<size_t>(s)] = clock + 1000;  // the side request's release
        ++evictions_before_slot0;
    }
    EXPECT_GT(evictions_before_slot0, 5);   // kept while it was worth more
    EXPECT_LT(evictions_before_slot0, 100); // but not forever
}

TEST(ColdSlotPick, EmptyFirstThenLowestKeepScore) {
    using qinf::InferenceServer;
    const std::vector<Tokens> warm3 = {{1}, {2}, {3}};
    EXPECT_EQ(slot_choice::cold_slot_pick(warm3, all_free(3), {5, 2, 9}), 1);
    EXPECT_EQ(slot_choice::cold_slot_pick({{1}, {}, {3}}, all_free(3), {1, 9, 2}), 1);  // empty wins
    EXPECT_EQ(slot_choice::cold_slot_pick(warm3, {0, 1, 0}, {5, 1, 9}), 0);              // busy skipped
    EXPECT_EQ(slot_choice::cold_slot_pick(warm3, all_free(3)), 0);                       // no ticks: first free
    EXPECT_EQ(slot_choice::cold_slot_pick(warm3, {1, 1, 1}, {1, 2, 3}), -1);             // none free
}

// ── Prompt-end checkpoint rewind (P5, 2026-12-06) ────────────────────────────
// checkpoints[i] = BOS-free length of slot i's last prompt, where its recurrent
// state was saved. A request that extends that prompt — but not the reply the
// slot generated after it — reuses the slot up to the checkpoint, rewind set.

TEST(WarmPrefixPick, CheckpointRewindsPastADivergentReply) {
    // Prompt [10,20,30] (checkpoint 3), the slot then generated [77,78]. The
    // next turn re-sends the reply re-tokenized as [70,71] — the stream
    // diverges at 3, but the prompt still prefixes the request.
    std::vector<Tokens> residents = {{10, 20, 30, 77, 78}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30, 70, 71, 40}, {3});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 3u);
    EXPECT_TRUE(p.rewind);
}

TEST(WarmPrefixPick, WholeStreamHitNeedsNoRewind) {
    // The reply re-tokenized identically: the whole stream is a prefix, longer
    // than the checkpoint → append, no restore.
    std::vector<Tokens> residents = {{10, 20, 30, 77, 78}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30, 77, 78, 40}, {3});
    EXPECT_EQ(p.lcp, 5u);
    EXPECT_FALSE(p.rewind);
}

TEST(WarmPrefixPick, NoCheckpointKeepsDivergenceCold) {
    // Same divergence, no checkpoint recorded (0) → cold, as before P5.
    std::vector<Tokens> residents = {{10, 20, 30, 77, 78}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30, 70, 71, 40}, {0});
    EXPECT_EQ(p.lcp, 0u);
    EXPECT_FALSE(p.rewind);
}

TEST(WarmPrefixPick, CheckpointNotAPrefixIsCold) {
    // The request edits the prompt itself (30 → 31): nothing to rewind to.
    std::vector<Tokens> residents = {{10, 20, 30, 77}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 31, 70}, {3});
    EXPECT_EQ(p.lcp, 0u);
}

TEST(WarmPrefixPick, CheckpointEqualToRequestIsNotReused) {
    // The request IS the old prompt (a retry): no suffix left to prefill → cold.
    std::vector<Tokens> residents = {{10, 20, 30, 77}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(1),
                                               {10, 20, 30}, {3});
    EXPECT_EQ(p.lcp, 0u);
}

TEST(WarmPrefixPick, LongestReuseWinsAcrossRewindAndAppend) {
    // Slot 0: whole-stream hit of 2. Slot 1: checkpoint hit of 3 → slot 1.
    std::vector<Tokens> residents = {{10, 20}, {10, 20, 30, 77}};
    Pick p = slot_choice::warm_prefix_pick(residents, all_free(2),
                                               {10, 20, 30, 70, 40}, {0, 3});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 3u);
    EXPECT_TRUE(p.rewind);
}

// ── Warm conversational server: the pure routing classifier ──────────────────
// classify_conversation_request decides create / continue-warm / continue-rebuild
// / fail from the registry state (docs/plan-warm-conversational-server.md). The
// rest (mint id, delta append, rebuild-from-log, the warm==rebuild gate) is a
// model-on-Metal concern in tests/smoke/server_conversational_smoke.sh.

using Route = InferenceServer::ConvRoute;

// The MISS log's diagnostic: longest shared prefix with any retained stream,
// busy slots included; -1 when none shares even the first token.
TEST(ClosestResidentPrefix, LongestSharedPrefixAcrossAllSlots) {
    const std::vector<std::vector<int32_t>> res = {{1, 2, 9}, {1, 2, 3, 4, 7}, {}};
    auto m = slot_choice::closest_resident_prefix(res, {1, 2, 3, 4, 5, 6});
    EXPECT_EQ(m.slot_id, 1);
    EXPECT_EQ(m.matched, 4u);
    m = slot_choice::closest_resident_prefix(res, {1, 2});  // request shorter
    EXPECT_EQ(m.slot_id, 0);
    EXPECT_EQ(m.matched, 2u);
    m = slot_choice::closest_resident_prefix(res, {8, 1, 2});
    EXPECT_EQ(m.slot_id, -1);
    EXPECT_EQ(m.matched, 0u);
}

TEST(ClassifyConversation, ModeOnNoIntentIsStateless) {
    // Mode on, but neither create sentinel nor a continue id → stateless
    // (invariant 1: no handle, zero conversation state).
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, /*wants_create=*/false, /*has_continue_id=*/false,
                  false, false, false),
              Route::Stateless);
}

TEST(ClassifyConversation, ModeOffNoIntentIsStateless) {
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/false, false, false, false, false, false),
              Route::Stateless);
}

TEST(ClassifyConversation, ModeOffWithCreateFailsLoud) {
    // A client asks for a conversation on a server that did not enable the mode.
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/false, /*wants_create=*/true, false, false, false, false),
              Route::FailModeOff);
}

TEST(ClassifyConversation, ModeOffWithContinueFailsLoud) {
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/false, false, /*has_continue_id=*/true, true, true, true),
              Route::FailModeOff);
}

TEST(ClassifyConversation, CreateSentinelCreates) {
    // First turn: the "new" sentinel mints a fresh conversation.
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, /*wants_create=*/true, false, false, false, false),
              Route::Create);
}

TEST(ClassifyConversation, UnknownIdFailsLoud) {
    // Continue id the server never minted (restart / TTL drop) → resend full.
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, false, /*has_continue_id=*/true,
                  /*id_known=*/false, false, false),
              Route::FailUnknown);
}

TEST(ClassifyConversation, KnownButNoCleanCloserFailsLoud) {
    // Last turn ended on length/stop-string (no end-of-turn token) → cannot be
    // delta-continued; the client resends full history (recover → create).
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, false, /*has_continue_id=*/true, /*id_known=*/true,
                  /*kv_resident=*/true, /*continuable=*/false),
              Route::FailNotContinuable);
}

TEST(ClassifyConversation, KnownContinuableResidentIsWarm) {
    // The slot still holds the conversation's KV → append the delta (fast path).
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, false, /*has_continue_id=*/true, /*id_known=*/true,
                  /*kv_resident=*/true, /*continuable=*/true),
              Route::ContinueWarm);
}

TEST(ClassifyConversation, KnownContinuableEvictedRebuilds) {
    // The KV was evicted but the log survives → rebuild from log, then append.
    EXPECT_EQ(InferenceServer::classify_conversation_request(
                  /*mode_on=*/true, false, /*has_continue_id=*/true, /*id_known=*/true,
                  /*kv_resident=*/false, /*continuable=*/true),
              Route::ContinueRebuild);
}

// ── Stop with requests in flight ────────────────────────────────────────────
// SIGTERM during a request used to hang the server: stop() ended the loop but
// left the request's token queue open, its HTTP thread waited in pop_blocking
// forever, and http.stop() waited on that thread. Fake callbacks, no model:
// the decoder never emits a stop token, so the request ends only by stop().

namespace {

// A token stream with no period: a multiplicative hash of a running counter.
// (A constant token would be a loop, and the runaway guard now ends those.)
int aperiodic_token(uint64_t n) {
    uint32_t x = static_cast<uint32_t>(n) * 2654435761u;
    x ^= x >> 15;
    return 100 + static_cast<int>(x % 50000);
}

void wire_endless_decoder(InferenceServer& s) {
    auto counter = std::make_shared<std::atomic<uint64_t>>(0);
    s.set_tokenize([](const std::string&) { return std::vector<int32_t>{1, 2, 3}; });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([](int, const std::vector<int32_t>&, int) { return 7; });
    s.set_batched_decode([counter](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::vector<int> out(t.size());
        for (auto& o : out) o = aperiodic_token(counter->fetch_add(1));
        return out;
    });
    s.set_is_stop_token([](int) { return false; });
    s.set_get_cache_pos([](int) { return 0; });
    s.set_clear_slot([](int) {});
}

std::shared_ptr<qinf::InferenceRequest> endless_request() {
    auto r = std::make_shared<qinf::InferenceRequest>();
    r->prompt = "p";
    r->max_tokens = 1 << 30;
    return r;
}

}  // namespace

TEST(StopInFlight, ActiveAndQueuedRequestsFinishWithANamedError) {
    InferenceServer::Config c;
    c.max_slots = 1;  // the second request stays queued behind the first
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::thread loop([&s] { s.run(); });

    auto active = endless_request(), queued = endless_request();
    ASSERT_TRUE(s.submit(active));
    ASSERT_NE(active->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);  // decoding
    ASSERT_TRUE(s.submit(queued));

    s.stop();
    loop.join();

    for (const auto& r : {active, queued}) {
        int t;
        while ((t = r->token_queue->pop_blocking()) != qinf::TokenQueue::QUEUE_END) {}
        EXPECT_EQ(r->finish_reason, "error");
        EXPECT_EQ(r->error_message, "server is shutting down");
        EXPECT_EQ(r->error_status, 503);
    }
    // Both ends under exactly one outcome: failed, not silently dropped.
    EXPECT_EQ(s.stats().requests_received.load(), 2u);
    EXPECT_EQ(s.stats().requests_failed.load(), 2u);
    EXPECT_EQ(s.stats().requests_completed.load(), 0u);
    EXPECT_EQ(s.stats().requests_cancelled.load(), 0u);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 0u);
}

TEST(StopInFlight, SubmitAfterStopIsRefusedWithAReason) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::thread loop([&s] { s.run(); });
    s.stop();
    loop.join();

    auto late = endless_request();
    EXPECT_FALSE(s.submit(late));
    EXPECT_EQ(late->error_message, "server is shutting down");
    EXPECT_EQ(late->error_status, 503);
}

// The internal reason is "timeout" (log, trace, stats); a client sees "length"
// (RepetitionRule.ClientsSeeLength...).
TEST(StopInFlight, TimeoutEndsTheRequestWithReasonTimeout) {
    std::atomic<int64_t> awake_ns{0};
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_timeout = std::chrono::seconds(1);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    wire_endless_decoder(s);
    // Only decode steps are charged, so each one costs 1 ms of the fake clock.
    auto n = std::make_shared<std::atomic<uint64_t>>(0);
    s.set_batched_decode([n, &awake_ns](const std::vector<int32_t>& t, const std::vector<int>&) {
        awake_ns += 1'000'000;
        return std::vector<int>(t.size(), aperiodic_token(n->fetch_add(1)));
    });
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_TRUE(r->error_message.empty());  // a cut-off answer, not a refusal
    EXPECT_GT(r->completion_tokens, 0);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
    EXPECT_EQ(s.stats().requests_cancelled.load(), 0u);
}

// A client cancel must not be counted as a timeout (and vice versa): the two
// used to share requests_cancelled, so /health could not tell them apart.
TEST(StopInFlight, ClientCancelBumpsCancelledNotTimedOut) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    ASSERT_NE(r->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);  // decoding
    r->cancelled = true;
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "cancelled");
    EXPECT_EQ(s.stats().requests_cancelled.load(), 1u);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 0u);
}

// /health read active_slots 0 while a long cold prefill ran (the slot joined
// the count only once it decoded), so a busy server looked hung. The prefill
// below blocks until the test has read the count.
// ── After a fatal failure ───────────────────────────────────────────────────
// Two ways to be dead: the loop died on an exception, or the compute backend
// latched (engine/backend_latch.h) and the loop runs on. Either way failure()
// names the cause, and every request ends with it and 503.

namespace {

struct LatchReset {   // the latch is process-wide; the other tests need it clear
    LatchReset() { qinf::engine::reset_backend_latch_for_test(); }
    ~LatchReset() { qinf::engine::reset_backend_latch_for_test(); }
};

void wait_for(const std::atomic<bool>& flag) {
    while (!flag) std::this_thread::sleep_for(std::chrono::milliseconds(1));
}

// The request ended with the server's failure, which names `cause`.
void expect_failed_with(InferenceServer& s, qinf::InferenceRequest& r, const std::string& cause) {
    while (r.token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    ASSERT_TRUE(s.failure().has_value());
    EXPECT_NE(s.failure()->find(cause), std::string::npos) << *s.failure();
    EXPECT_NE(s.failure()->find("restart the server"), std::string::npos) << *s.failure();
    EXPECT_EQ(r.finish_reason, "error");
    EXPECT_EQ(r.error_message, *s.failure());
    EXPECT_EQ(r.error_status, 503);
}

void expect_refused(InferenceServer& s) {
    auto late = endless_request();
    EXPECT_FALSE(s.submit(late));
    ASSERT_TRUE(s.failure().has_value());
    EXPECT_EQ(late->error_message, *s.failure());
    EXPECT_EQ(late->error_status, 503);
}

}  // namespace

TEST(ServerFailure, AFatalExceptionDuringPrefillEndsEveryRequest) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> in_prefill{false}, go{false};
    s.set_prefill([&](int, const std::vector<int32_t>&, int) -> int {
        in_prefill = true;
        wait_for(go);
        throw std::runtime_error("prefill broke");
    });
    // The clean-up of the contained failure throws too: it escapes run(), with
    // the request in neither the queue nor a slot set.
    s.set_clear_slot([](int) { throw std::runtime_error("clear broke"); });
    EXPECT_FALSE(s.failure().has_value());
    std::thread loop([&s] { s.run(); });

    auto active = endless_request(), queued = endless_request();
    ASSERT_TRUE(s.submit(active));
    wait_for(in_prefill);
    ASSERT_TRUE(s.submit(queued));
    EXPECT_FALSE(s.failure().has_value());
    go = true;
    loop.join();

    expect_failed_with(s, *active, "the inference loop stopped: clear broke");
    expect_failed_with(s, *queued, "clear broke");
    expect_refused(s);
    EXPECT_EQ(s.stats().requests_received.load(), 2u);
    EXPECT_EQ(s.stats().requests_failed.load(), 2u);
}

TEST(ServerFailure, AFatalExceptionDuringDecodeSurvivesShutdown) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> fail{false};
    s.set_is_stop_token([&](int) -> bool {
        if (fail) throw std::runtime_error("decode broke");
        return false;
    });
    std::thread loop([&s] { s.run(); });

    auto active = endless_request(), queued = endless_request();
    ASSERT_TRUE(s.submit(active));
    ASSERT_NE(active->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);
    ASSERT_TRUE(s.submit(queued));
    EXPECT_FALSE(s.failure().has_value());
    fail = true;
    expect_failed_with(s, *active, "the inference loop stopped: decode broke");
    expect_failed_with(s, *queued, "decode broke");

    s.stop();   // SIGTERM after the failure
    loop.join();
    expect_refused(s);
    EXPECT_NE(s.failure()->find("decode broke"), std::string::npos);
    EXPECT_EQ(s.stats().requests_failed.load(), 2u);
}

TEST(ServerFailure, ALatchedBackendFailsEveryRequestAndOneBadRequestDoesNot) {
    LatchReset reset;
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<int> prefills{0};
    std::atomic<int> mode{0};   // 0 ok, 1 bad request, 2 graph did not fit, 3 latch
    s.set_prefill([&](int, const std::vector<int32_t>&, int) { ++prefills; return 7; });
    s.set_batched_decode([&](const std::vector<int32_t>& t, const std::vector<int>&) {
        const int m = mode.load();
        if (m == 1) throw std::runtime_error("bad request");
        if (m == 2) qinf::engine::require_compute_success(GGML_STATUS_ALLOC_FAILED, "decode_step");
        if (m == 3) qinf::engine::require_compute_success(GGML_STATUS_FAILED, "decode_step");
        return std::vector<int>(t.size(), aperiodic_token(prefills * 100000u + t[0]));
    });
    std::thread loop([&s] { s.run(); });

    for (int m : {1, 2}) {
        mode = m;
        auto r = endless_request();
        ASSERT_TRUE(s.submit(r));
        while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
        EXPECT_EQ(r->finish_reason, "error");
        EXPECT_EQ(r->error_status, 0);
        EXPECT_FALSE(s.failure().has_value()) << *s.failure();
    }

    mode = 0;
    auto active = endless_request(), queued = endless_request();
    active->max_tokens = queued->max_tokens = 1 << 30;
    ASSERT_TRUE(s.submit(active));
    ASSERT_NE(active->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);
    ASSERT_TRUE(s.submit(queued));
    const int before = prefills;
    mode = 3;
    expect_failed_with(s, *active, "the GPU backend failed: decode_step");
    expect_failed_with(s, *queued, "the GPU backend failed");
    EXPECT_EQ(prefills.load(), before);   // the queued one never reached the engine
    EXPECT_TRUE(s.is_running());
    expect_refused(s);

    s.stop();
    loop.join();
    EXPECT_TRUE(s.failure().has_value());
    EXPECT_EQ(s.stats().requests_failed.load(), 4u);
}

TEST(ServerFailure, ABackendLatchedDuringPrefillEndsTheRequestWith503) {
    LatchReset reset;
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> in_prefill{false}, go{false};
    s.set_prefill([&](int, const std::vector<int32_t>&, int) -> int {
        in_prefill = true;
        wait_for(go);
        qinf::engine::require_compute_success(GGML_STATUS_FAILED, "run_prefill");
        return 7;
    });
    std::thread loop([&s] { s.run(); });

    auto active = endless_request(), queued = endless_request();
    ASSERT_TRUE(s.submit(active));
    wait_for(in_prefill);
    ASSERT_TRUE(s.submit(queued));
    go = true;
    expect_failed_with(s, *active, "run_prefill");
    expect_failed_with(s, *queued, "run_prefill");
    expect_refused(s);
    s.stop();
    loop.join();
}

TEST(ServerStats, ASlotBeingPrefilledCountsAsActive) {
    InferenceServer::Config c;
    c.max_slots = 2;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> in_prefill{false}, release{false};
    s.set_prefill([&](int, const std::vector<int32_t>&, int) {
        in_prefill = true;
        while (!release) std::this_thread::yield();
        return 7;
    });
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (!in_prefill) std::this_thread::yield();
    EXPECT_EQ(s.stats().active_slots.load(), 1u);
    EXPECT_EQ(s.queue_depth(), 0u);

    release = true;
    ASSERT_NE(r->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);  // decoding
    EXPECT_EQ(s.stats().active_slots.load(), 1u);
    s.stop();
    loop.join();
}

// The same, for the path an IDLE server takes: the loop is already waiting in
// pop_or_wait when the request arrives (the sleep makes that the case). That
// path did not count the prefilling slot, so the first prefill after idle read
// "0 active" — the case the fix was written for.
TEST(ServerStats, ASlotPrefilledOnAnIdleServerCountsAsActive) {
    InferenceServer::Config c;
    c.max_slots = 2;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> in_prefill{false}, release{false};
    s.set_prefill([&](int, const std::vector<int32_t>&, int) {
        in_prefill = true;
        while (!release) std::this_thread::yield();
        return 7;
    });
    std::thread loop([&s] { s.run(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the loop is idle now

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (!in_prefill) std::this_thread::yield();
    EXPECT_EQ(s.stats().active_slots.load(), 1u);
    release = true;
    ASSERT_NE(r->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);
    s.stop();
    loop.join();
}

// ── Request accounting: every accepted request ends under exactly one outcome ──
// requests_received == completed + cancelled + timed_out + failed. The gap
// behind the bug report: a client that gives up while the server is busy (a
// long cold prefill on another slot) had its queued request popped and dropped
// silently — no counter, no [server-stop] line, no trace line.

TEST(RequestAccounting, CancelledWhileQueuedIsCountedLoggedAndTraced) {
    const std::string path =
        ::testing::TempDir() + "qwenium_accounting_cancelled_queued.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 2;
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::atomic<bool> in_prefill{false}, release{false};
    s.set_prefill([&](int, const std::vector<int32_t>&, int) {
        in_prefill = true;
        while (!release) std::this_thread::yield();
        return 7;
    });
    std::thread loop([&s] { s.run(); });

    // A holds the loop inside its prefill; B stays queued behind it — the
    // exact shape of "the client gives up during a long cold prefill".
    auto a = endless_request();
    ASSERT_TRUE(s.submit(a));
    while (!in_prefill) std::this_thread::yield();
    auto b = endless_request();
    ASSERT_TRUE(s.submit(b));
    EXPECT_EQ(s.queue_depth(), 1u);
    b->cancelled = true;  // the client gives up
    release = true;

    while (b->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}

    s.stop();
    loop.join();

    // B counted as cancelled; A (still decoding) ends at shutdown as failed.
    EXPECT_EQ(b->finish_reason, "cancelled");
    EXPECT_EQ(s.stats().requests_received.load(), 2u);
    EXPECT_EQ(s.stats().requests_cancelled.load(), 1u);
    EXPECT_EQ(s.stats().requests_completed.load(), 0u);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 0u);
    EXPECT_EQ(s.stats().requests_failed.load(), 1u);  // A, at shutdown

    // B is visible in --request-trace even though it never reached a slot.
    std::ifstream in(path);
    std::string line;
    bool found = false;
    while (std::getline(in, line)) {
        if (line.find("\"finish\":\"cancelled\"") != std::string::npos &&
            line.find("\"where\":\"cancelled-queued\"") != std::string::npos) {
            found = true;
            EXPECT_NE(line.find("\"slot\":-1,"), std::string::npos) << line;
        }
    }
    EXPECT_TRUE(found);
    std::remove(path.c_str());
}

// A reply that reaches the end of the slot's context ends with "length", not
// with an engine error past the last position.
TEST(ContextEdge, ReplyEndsWithLengthAtTheContextEnd) {
    InferenceServer::Config c;
    c.max_slots = 1;
    c.max_context = 40;  // prompt 3 tokens → 37 positions, plus the token their last one gives
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 38);
    EXPECT_EQ(s.stats().requests_completed.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 0u);
}

// Near the context end speculation stops, so no draft is verified past it;
// plain steps take the reply to the end.
TEST(ContextEdge, SpeculationStopsBeforeTheContextEnd) {
    InferenceServer::Config c;
    c.max_slots = 1;
    c.max_context = 300;  // prompt 3 → 297 positions; speculation while > 256 are free
    InferenceServer s(c);
    wire_endless_decoder(s);
    auto spec_steps = std::make_shared<int>(0);
    auto past_end = std::make_shared<bool>(false);
    s.set_speculative_decode([spec_steps, past_end](int, int32_t, const std::vector<int32_t>& prompt,
                                                    const std::vector<int32_t>& generated) {
        ++*spec_steps;
        // 4 delivered + 1 carried: positions up to prompt + generated + 4.
        if (prompt.size() + generated.size() + 4 > 300) *past_end = true;
        InferenceServer::SpeculativeStepResult r;
        for (int j = 0; j < 4; ++j) r.delivered_tokens.push_back(aperiodic_token(1000 + generated.size() + j));
        r.has_next = true;
        r.next_token = aperiodic_token(1000 + generated.size() + 4);
        return r;
    });
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 298);
    EXPECT_GT(*spec_steps, 0);
    EXPECT_FALSE(*past_end);
    EXPECT_EQ(s.stats().requests_failed.load(), 0u);
}

TEST(RequestAccounting, RejectedRequestIsCountedFailedAndTraced) {
    const std::string path =
        ::testing::TempDir() + "qwenium_accounting_rejected.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.max_context = 2;  // the fake tokenizer emits 3 tokens → over the ceiling
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_endless_decoder(s);
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}

    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "error");
    EXPECT_NE(r->error_message.find("prompt too large"), std::string::npos)
        << r->error_message;
    EXPECT_EQ(s.stats().requests_received.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 1u);
    EXPECT_EQ(s.stats().requests_completed.load(), 0u);
    EXPECT_EQ(s.stats().requests_cancelled.load(), 0u);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 0u);

    std::ifstream in(path);
    std::string line;
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_NE(line.find("\"finish\":\"error\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"where\":\"rejected\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"slot\":-1,"), std::string::npos) << line;
    // Refused after started_at was set but before any prefill: no timing
    // may come out negative (prefilled_at is unset).
    EXPECT_NE(line.find("\"prefill_ms\":0,"), std::string::npos) << line;
    EXPECT_EQ(line.find("\"queue_ms\":-"), std::string::npos) << line;
    EXPECT_EQ(line.find("\"total_ms\":-"), std::string::npos) << line;
    std::remove(path.c_str());
}

TEST(RequestAccounting, DecodeComputeFailureIsCountedFailedAndTraced) {
    const std::string path =
        ::testing::TempDir() + "qwenium_accounting_decode_error.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_endless_decoder(s);
    s.set_batched_decode([](const std::vector<int32_t>&, const std::vector<int>&)
                             -> std::vector<int> {
        throw std::runtime_error("metal command buffer failure");
    });
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}

    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "error");
    EXPECT_NE(r->error_message.find("metal command buffer failure"),
              std::string::npos)
        << r->error_message;
    EXPECT_EQ(s.stats().requests_received.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 1u);

    std::ifstream in(path);
    std::string line;
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_NE(line.find("\"finish\":\"error\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"where\":\"decode-error\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"slot\":0,"), std::string::npos) << line;
    std::remove(path.c_str());
}

TEST(RequestAccounting, EveryAcceptedRequestEndsUnderExactlyOneOutcome) {
    InferenceServer::Config c;
    c.max_slots = 1;
    c.max_context = 4;  // "big" tokenizes to 5 tokens → rejected; the rest to 3
    InferenceServer s(c);
    s.set_tokenize([](const std::string& p) {
        return p == "big" ? std::vector<int32_t>{1, 2, 3, 4, 5}
                          : std::vector<int32_t>{1, 2, 3};
    });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([](int, const std::vector<int32_t>&, int) { return 7; });
    std::atomic<bool> in_decode{false}, release{false};
    s.set_batched_decode([&](const std::vector<int32_t>& t, const std::vector<int>&) {
        in_decode = true;
        while (!release) std::this_thread::yield();
        return std::vector<int>(t.size(), 7);
    });
    s.set_is_stop_token([](int) { return false; });
    s.set_get_cache_pos([](int) { return 0; });
    s.set_clear_slot([](int) {});
    std::thread loop([&s] { s.run(); });

    // A holds the only slot inside a decode step; B (cancelled) and C
    // (oversized) queue behind it — one of each outcome in a single run.
    auto a = endless_request();
    a->max_tokens = 2;  // first token from prefill, second from the gated decode
    ASSERT_TRUE(s.submit(a));
    while (!in_decode) std::this_thread::yield();

    auto b = endless_request();
    auto big = endless_request();
    big->prompt = "big";
    ASSERT_TRUE(s.submit(b));
    ASSERT_TRUE(s.submit(big));
    EXPECT_EQ(s.queue_depth(), 2u);
    b->cancelled = true;
    release = true;

    while (a->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    while (b->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    while (big->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}

    s.stop();
    loop.join();

    EXPECT_EQ(a->finish_reason, "length");
    EXPECT_EQ(b->finish_reason, "cancelled");
    EXPECT_EQ(big->finish_reason, "error");

    const auto& st = s.stats();
    EXPECT_EQ(st.requests_received.load(), 3u);
    EXPECT_EQ(st.requests_completed.load(), 1u);
    EXPECT_EQ(st.requests_cancelled.load(), 1u);
    EXPECT_EQ(st.requests_timed_out.load(), 0u);
    EXPECT_EQ(st.requests_failed.load(), 1u);
    EXPECT_EQ(st.requests_repetition.load(), 0u);
    EXPECT_EQ(st.requests_received.load(),
              st.requests_completed.load() + st.requests_cancelled.load() +
                  st.requests_timed_out.load() + st.requests_repetition.load() +
                  st.requests_failed.load());
}

// ── --request-trace ──────────────────────────────────────────────────────────
// Counts, routing and prefix hashes only — never token ids or text.

TEST(RequestTrace, PrefixBlockHashesAgreeExactlyOverTheSharedBlocks) {
    std::vector<int32_t> a(700), b(700);
    for (int i = 0; i < 700; ++i) a[i] = b[i] = i * 7 + 1;
    b[600] = 99999;  // differ inside the third block
    const auto ha = request_trace::prefix_block_hashes(a, a.size(), 256);
    const auto hb = request_trace::prefix_block_hashes(b, b.size(), 256);
    ASSERT_EQ(ha.size(), 2u);  // 700 tokens = 2 full blocks
    EXPECT_EQ(ha, hb);         // the edit at 600 is past both
    b[300] = 5;
    const auto hc = request_trace::prefix_block_hashes(b, b.size(), 256);
    EXPECT_EQ(hc[0], ha[0]);
    EXPECT_NE(hc[1], ha[1]);
    EXPECT_NE(request_trace::prompt_hash(a, 700), request_trace::prompt_hash(b, 700));
    EXPECT_EQ(request_trace::prompt_hash(a, 700), request_trace::prompt_hash(a, 700));
}

TEST(RequestTrace, OneLinePerFinishedRequestWithoutContent) {
    const std::string path = ::testing::TempDir() + "qwenium_request_trace_test.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    InferenceServer s(c);
    s.set_tokenize([](const std::string&) { return std::vector<int32_t>{11, 9, 13, 14}; });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([](int, const std::vector<int32_t>&, int) { return 7; });
    s.set_batched_decode([](const std::vector<int32_t>& t, const std::vector<int>&) {
        return std::vector<int>(t.size(), 9);  // the stop token
    });
    s.set_is_stop_token([](int t) { return t == 9; });
    s.set_get_cache_pos([](int) { return 0; });
    s.set_clear_slot([](int) {});
    std::thread loop([&s] { s.run(); });

    auto r = std::make_shared<qinf::InferenceRequest>();
    r->prompt = "secret prompt text";
    r->max_tokens = 16;
    // What the route resolved (request > GGUF > built-in): the trace records it.
    r->temperature = 1.0f;
    r->top_k = 20;
    r->top_p = 0.95f;
    r->min_p = 0.05f;
    ASSERT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    std::ifstream in(path);
    std::string line, extra;
    ASSERT_TRUE(std::getline(in, line));
    EXPECT_FALSE(std::getline(in, extra));  // exactly one line
    EXPECT_NE(line.find("\"route\":\"stateless\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"finish\":\"stop\""), std::string::npos) << line;
    EXPECT_NE(line.find("\"prompt\":4,"), std::string::npos) << line;
    EXPECT_NE(line.find("\"generated\":2,"), std::string::npos) << line;
    EXPECT_NE(line.find("\"stop_positions\":[1]"), std::string::npos) << line;
    EXPECT_NE(line.find("\"temperature\":1,\"top_k\":20,\"top_p\":0.95,\"min_p\":0.05,"),
              std::string::npos) << line;
    EXPECT_NE(line.find("\"prefix_hashes\":[]"), std::string::npos) << line;  // < 1 block
    EXPECT_EQ(line.find("secret"), std::string::npos);
    EXPECT_EQ(line.find("[11,"), std::string::npos);  // no token ids
    std::remove(path.c_str());
}


// ── Runaway guard: a generation in a verbatim loop ends early ───────────────
// Rule: the last generated tokens are one block of p (1..512) tokens repeated
// at least 8 times over at least 2048 tokens; checked every 64 generated
// tokens; generated tokens only. Code repeats legitimately, so every threshold
// has a test on each side.

namespace {

Tokens repeat_block(size_t p, size_t times, int32_t first = 1000) {
    Tokens out;
    for (size_t t = 0; t < times; ++t)
        for (size_t i = 0; i < p; ++i) out.push_back(first + static_cast<int32_t>(i));
    return out;
}

Tokens noise(size_t n, uint64_t seed = 0) {
    Tokens out;
    for (size_t i = 0; i < n; ++i) out.push_back(aperiodic_token(seed + i));
    return out;
}

Tokens concat(Tokens a, const Tokens& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

}  // namespace

TEST(RepetitionRule, ABlockRepeatedOverTheSpanIsALoop) {
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(repeat_block(37, 56), 0));  // 2072 tokens
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(repeat_block(1, 2048), 0));
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(repeat_block(300, 8), 0));  // 2400, 8 repeats
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(repeat_block(512, 8), 0));  // 4096, 8 repeats
}

TEST(RepetitionRule, ALoopAfterOrderlyTextIsStillALoop) {
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(
        concat(noise(900), repeat_block(37, 56)), 0));
}

TEST(RepetitionRule, ARepeatBelowTheSpanIsNotALoop) {
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(repeat_block(37, 20), 0));   // 740
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(repeat_block(1, 2047), 0));  // one short
}

TEST(RepetitionRule, FewerThanEightRepeatsIsNotALoop) {
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(repeat_block(300, 7), 0));  // 2100 tokens, 7 repeats
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(repeat_block(512, 7), 0));  // 3584 tokens
}

TEST(RepetitionRule, ALongPeriodPastTheCapIsNotALoop) {
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(repeat_block(513, 8), 0));
}

TEST(RepetitionRule, ABrokenLoopIsNotALoop) {
    Tokens v = repeat_block(37, 56);
    v.back() += 1;  // the loop ends one token ago
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(v, 0));
}

TEST(RepetitionRule, LongNonRepeatingOutputIsNotALoop) {
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(noise(20000), 0));
}

TEST(RepetitionRule, ThePromptIsNeverCounted) {
    // 3000 identical tokens of prompt, then 100 fresh generated tokens: the
    // loop is in the prompt, not in what the model generated.
    const Tokens prompt = repeat_block(1, 3000, 5);
    const Tokens v = concat(prompt, noise(100));
    EXPECT_FALSE(InferenceServer::tail_is_verbatim_loop(v, prompt.size()));
    // ...and a loop that is in the generated part counts from `begin`.
    EXPECT_TRUE(InferenceServer::tail_is_verbatim_loop(
        concat(prompt, repeat_block(37, 56)), prompt.size()));
}

TEST(RepetitionRule, ClientsSeeLengthForACutReplyAndNothingElseChanges) {
    EXPECT_EQ(qinf::client_finish_reason("repetition"), "length");
    EXPECT_EQ(qinf::client_finish_reason("timeout"), "length");
    for (const char* r : {"stop", "length", "cancelled", "error"})
        EXPECT_EQ(qinf::client_finish_reason(r), r);
}

namespace {

constexpr int kBlock = 37;

int looped_token(uint64_t i) { return 500 + static_cast<int>(i % kBlock); }

// A decoder that emits looped_token(0), looped_token(1), ... for one slot.
void wire_looping_decoder(InferenceServer& s) {
    s.set_tokenize([](const std::string&) { return std::vector<int32_t>{1, 2, 3}; });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([](int, const std::vector<int32_t>&, int) { return looped_token(0); });
    auto i = std::make_shared<std::atomic<uint64_t>>(1);
    s.set_batched_decode([i](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::vector<int> out(t.size());
        for (auto& o : out) o = looped_token(i->fetch_add(1));
        return out;
    });
    s.set_is_stop_token([](int) { return false; });
    s.set_get_cache_pos([](int) { return 0; });
    s.set_clear_slot([](int) {});
}

// The same stream through the speculative path: 4 tokens per step, the 5th
// carried to the next step (Slot::last_token_pending), as the real decoder does.
void wire_speculative_looping_decoder(InferenceServer& s) {
    wire_looping_decoder(s);
    s.set_speculative_decode([](int, int32_t, const std::vector<int32_t>&,
                                const std::vector<int32_t>& generated) {
        InferenceServer::SpeculativeStepResult r;
        const uint64_t k = generated.size();  // includes last_token
        for (uint64_t j = 0; j < 4; ++j) r.delivered_tokens.push_back(looped_token(k + j));
        r.has_next = true;
        r.next_token = looped_token(k + 4);
        return r;
    });
}

bool trace_has(const std::string& path, const std::string& needle) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line))
        if (line.find(needle) != std::string::npos) return true;
    return false;
}

std::string run_one(InferenceServer& s, const std::shared_ptr<qinf::InferenceRequest>& r) {
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    EXPECT_TRUE(s.submit(r));
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();
    return testing::internal::GetCapturedStdout();
}

void expect_one_outcome(const InferenceServer& s, uint64_t completed, uint64_t repetition) {
    const auto& st = s.stats();
    EXPECT_EQ(st.requests_received.load(), 1u);
    EXPECT_EQ(st.requests_completed.load(), completed);
    EXPECT_EQ(st.requests_repetition.load(), repetition);
    EXPECT_EQ(st.requests_timed_out.load(), 0u);
    EXPECT_EQ(st.requests_cancelled.load(), 0u);
    EXPECT_EQ(st.requests_failed.load(), 0u);
    EXPECT_EQ(st.requests_received.load(),
              st.requests_completed.load() + st.requests_cancelled.load() +
                  st.requests_timed_out.load() + st.requests_repetition.load() +
                  st.requests_failed.load());
}

}  // namespace

TEST(RunawayGuard, ALoopedGenerationEndsWithRepetitionCountedLoggedAndTraced) {
    const std::string path = ::testing::TempDir() + "qwenium_runaway_batched.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    wire_looping_decoder(s);
    auto r = endless_request();  // max_tokens 2^30
    const std::string out = run_one(s, r);

    EXPECT_EQ(r->finish_reason, "repetition");
    EXPECT_TRUE(r->error_message.empty());
    // Ended at the first check where the span reached 2048 tokens: 2048.
    EXPECT_GE(r->completion_tokens, 2048);
    EXPECT_LE(r->completion_tokens, 2048 + 64);
    expect_one_outcome(s, /*completed=*/0, /*repetition=*/1);
    EXPECT_NE(out.find("[server-stop]"), std::string::npos) << out;
    EXPECT_NE(out.find("reason=repetition"), std::string::npos) << out;
    EXPECT_TRUE(trace_has(path, "\"finish\":\"repetition\""));
    std::remove(path.c_str());
}

TEST(RunawayGuard, TheSpeculativePathEndsALoopToo) {
    const std::string path = ::testing::TempDir() + "qwenium_runaway_speculative.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    wire_speculative_looping_decoder(s);
    auto r = endless_request();
    const std::string out = run_one(s, r);

    EXPECT_EQ(r->finish_reason, "repetition");
    EXPECT_GE(r->completion_tokens, 2048);
    EXPECT_LE(r->completion_tokens, 2048 + 64);
    expect_one_outcome(s, 0, 1);
    EXPECT_NE(out.find("reason=repetition"), std::string::npos) << out;
    EXPECT_NE(out.find("where=deliver-speculative"), std::string::npos) << out;
    EXPECT_TRUE(trace_has(path, "\"finish\":\"repetition\""));
    std::remove(path.c_str());
}

// Copy speculation: one step delivers several tokens through emit, a step with
// no draft falls through to the batched decode, and the stream and its end are
// those of plain decode. The fake takes its position from `generated`, as the
// real step does.
TEST(CopySpeculation, EmittedTokensAndTheBatchedFallbackMakeOnePlainStream) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_looping_decoder(s);
    auto position = std::make_shared<std::atomic<uint64_t>>(1);
    s.set_batched_decode([position](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::vector<int> out(t.size());
        for (auto& o : out) o = looped_token(position->fetch_add(1));
        return out;
    });
    auto copy_steps = std::make_shared<int>(0), declined = std::make_shared<int>(0);
    s.set_copy_speculate([position, copy_steps, declined](
            int, const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated,
            const std::function<bool(int32_t)>& emit) {
        EXPECT_EQ(prompt.size(), 3u);
        EXPECT_EQ(generated.back(), looped_token(position->load() - 1)) << "generated ends with the unfed token";
        if (generated.size() % 3 == 0) { ++*declined; return false; }
        ++*copy_steps;
        for (int j = 0; j < 4; ++j)
            if (!emit(looped_token(position->fetch_add(1)))) break;
        return true;
    });
    auto r = endless_request();
    r->max_tokens = 101;
    const std::string out = run_one(s, r);
    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 101);
    EXPECT_GT(*copy_steps, 0);
    EXPECT_GT(*declined, 0);
    expect_one_outcome(s, 1, 0);
}

TEST(RunawayGuard, ALongNonRepeatingAnswerIsNotCut) {
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);  // aperiodic tokens
    auto r = endless_request();
    r->max_tokens = 6000;
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 6000);
    expect_one_outcome(s, 1, 0);
}

TEST(RunawayGuard, AShortRepeatBelowTheThresholdsIsNotCut) {
    // 740 tokens of the 37-block (20 repeats, far under the 2048 span), then
    // aperiodic text to max_tokens: no check ever sees a qualifying tail.
    InferenceServer::Config c;
    c.max_slots = 1;
    InferenceServer s(c);
    wire_endless_decoder(s);
    auto i = std::make_shared<std::atomic<uint64_t>>(1);
    s.set_prefill([](int, const std::vector<int32_t>&, int) { return looped_token(0); });
    s.set_batched_decode([i](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::vector<int> out(t.size());
        for (auto& o : out) {
            const uint64_t n = i->fetch_add(1);
            o = n < 740 ? looped_token(n) : aperiodic_token(n);
        }
        return out;
    });
    auto r = endless_request();
    r->max_tokens = 4000;
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 4000);
    expect_one_outcome(s, 1, 0);
}

TEST(RunawayGuard, TheFlagOffLetsTheLoopRunToMaxTokens) {
    InferenceServer::Config c;
    c.max_slots = 1;
    c.repetition_guard = false;
    InferenceServer s(c);
    wire_looping_decoder(s);
    auto r = endless_request();
    r->max_tokens = 6000;
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_EQ(r->completion_tokens, 6000);
    expect_one_outcome(s, 1, 0);
}

TEST(RunawayGuard, TheGuardIsOnByDefault) {
    EXPECT_TRUE(InferenceServer::Config{}.repetition_guard);
}

// ── Request timeout counts awake time, not wall time across sleep ───────────
// Config::awake_clock is what the timeout reads; a test replaces it. "The
// machine slept" is a clock that stays still while real time passes.

TEST(AwakeTimeout, WallTimePassingWhileTheMachineSleepsDoesNotTimeOutTheRequest) {
    std::atomic<int64_t> awake_ns{0};
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_timeout = std::chrono::seconds(1);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    wire_endless_decoder(s);
    auto n = std::make_shared<std::atomic<uint64_t>>(0);
    std::atomic<bool> past_the_limit{false};
    s.set_batched_decode([n, &awake_ns, &past_the_limit](const std::vector<int32_t>& t, const std::vector<int>&) {
        if (past_the_limit) awake_ns = 1'500'000'000;   // inside a step: only steps are charged
        std::this_thread::sleep_for(std::chrono::milliseconds(1));  // a slow decoder keeps the queue small
        return std::vector<int>(t.size(), aperiodic_token(n->fetch_add(1)));
    });
    std::thread loop([&s] { s.run(); });

    auto r = endless_request();
    ASSERT_TRUE(s.submit(r));
    ASSERT_NE(r->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);
    // More than the whole timeout of real time passes; the awake clock does not move.
    std::this_thread::sleep_for(std::chrono::milliseconds(1300));
    EXPECT_EQ(s.stats().requests_timed_out.load(), 0u);
    EXPECT_EQ(s.stats().active_slots.load(), 1u);

    // Awake time now passes the limit: the request times out.
    past_the_limit = true;
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
    s.stop();
    loop.join();

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
    EXPECT_EQ(s.stats().requests_completed.load(), 0u);
    EXPECT_EQ(s.stats().requests_repetition.load(), 0u);
}

TEST(AwakeTimeout, AwakeTimePastTheLimitTimesOutTheBatchedPath) {
    std::atomic<int64_t> awake_ns{0};
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_timeout = std::chrono::seconds(60);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    wire_endless_decoder(s);
    // Each decode step is 10 awake-ms: 6000 steps pass the 60 s limit,
    // in a few milliseconds of real time.
    auto base = std::make_shared<std::atomic<uint64_t>>(0);
    s.set_batched_decode([&awake_ns, base](const std::vector<int32_t>& t, const std::vector<int>&) {
        awake_ns += 10'000'000;
        std::vector<int> out(t.size());
        for (auto& o : out) o = aperiodic_token(base->fetch_add(1));
        return out;
    });
    auto r = endless_request();
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_GT(r->completion_tokens, 5000);
    EXPECT_LT(r->completion_tokens, 7000);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
}

TEST(AwakeTimeout, TheSpeculativePathReadsTheAwakeClockToo) {
    std::atomic<int64_t> awake_ns{0};
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_timeout = std::chrono::seconds(60);
    c.repetition_guard = false;  // the fake stream loops; this test is about the clock
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    wire_speculative_looping_decoder(s);
    s.set_speculative_decode([&awake_ns](int, int32_t, const std::vector<int32_t>&,
                                         const std::vector<int32_t>& generated) {
        awake_ns += 10'000'000;
        InferenceServer::SpeculativeStepResult r;
        const uint64_t k = generated.size();
        for (uint64_t j = 0; j < 4; ++j) r.delivered_tokens.push_back(looped_token(k + j));
        r.has_next = true;
        r.next_token = looped_token(k + 4);
        return r;
    });
    auto r = endless_request();
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
}

// Copy speculation (--speculative suffix on Qwen4) is a third decode path: its
// steps are charged too, or a lone request on it would never time out.
TEST(AwakeTimeout, TheCopySpeculationPathIsChargedToo) {
    std::atomic<int64_t> awake_ns{0};
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_timeout = std::chrono::seconds(60);
    c.repetition_guard = false;  // the fake stream loops; this test is about the clock
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    wire_endless_decoder(s);
    auto position = std::make_shared<std::atomic<uint64_t>>(0);
    s.set_copy_speculate([&awake_ns, position](int, const std::vector<int32_t>&, const std::vector<int32_t>&,
                                               const std::function<bool(int32_t)>& emit) {
        awake_ns += 10'000'000;   // the batched decoder of this fake costs nothing
        for (int j = 0; j < 4; ++j)
            if (!emit(aperiodic_token(position->fetch_add(1)))) break;
        return true;
    });
    auto r = endless_request();
    r->max_tokens = 100000;
    run_one(s, r);

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_GT(r->completion_tokens, 20000);
    EXPECT_LT(r->completion_tokens, 28000);
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
}

TEST(AwakeTimeout, TheDefaultClockIsMonotonicAndAdvances) {
    const auto a = qinf::awake_clock_now();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto b = qinf::awake_clock_now();
    EXPECT_GT(b, a);
    EXPECT_LT(b - a, std::chrono::seconds(5));
}

// ── Slot fork: copy a decoding slot's prefix instead of prefilling cold ─────
// An agent forks its live conversation: same history, a different tail,
// while the conversation's own slot is still decoding. slot_fork_pick decides
// (pure, below); the scheduler tests after it drive the whole route with a
// fake engine that records every callback.

namespace {

using Fork = slot_choice::ForkSource;
using ForkFrom = InferenceServer::ForkFrom;

Tokens seq_from(int32_t base, size_t n) {
    Tokens t(n);
    for (size_t i = 0; i < n; ++i) t[i] = base + static_cast<int32_t>(i);
    return t;
}

Fork fork_source(const Tokens& stream, size_t prompt_end, size_t boundary) {
    Fork f;
    f.stream = &stream;
    f.len = stream.size();
    f.prompt_end = prompt_end;
    f.reuse_boundary = boundary;
    return f;
}

constexpr size_t kMin = 2048;

}  // namespace

TEST(SlotForkPick, AHybridForksAtTheReuseBoundaryWhenTheRequestDivergesThere) {
    // The live shape (Qwen4, 2026-12-10): the source's current request began its
    // suffix at 3000 and its prompt ends at 4000 (checkpoint 3996); the request
    // shares the history up to 3000 and then differs.
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3000), seq_from(90000, 600));
    const auto p = slot_choice::slot_fork_pick(
        {fork_source(src, 3996, 3000), Fork{}}, /*dst=*/1, req, /*kv_only=*/false, kMin);
    EXPECT_EQ(p.src, 0);
    EXPECT_EQ(p.at, 3000u);
    EXPECT_EQ(p.matched, 3000u);
    EXPECT_EQ(p.from, ForkFrom::ReuseBoundary);
}

TEST(SlotForkPick, AHybridPrefersThePromptEndWhenTheRequestSharesIt) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3996), seq_from(90000, 50));
    const auto p = slot_choice::slot_fork_pick(
        {fork_source(src, 3996, 3000), Fork{}}, 1, req, false, kMin);
    EXPECT_EQ(p.src, 0);
    EXPECT_EQ(p.at, 3996u);
    EXPECT_EQ(p.from, ForkFrom::PromptEnd);
}

TEST(SlotForkPick, AHybridNeverForksBetweenCheckpoints) {
    // Shares 3500 tokens, but its checkpoints are at 3000 and 3996: 3500 has
    // no recurrent state saved, so the fork is at 3000, not 3500.
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3500), seq_from(90000, 50));
    const auto p = slot_choice::slot_fork_pick(
        {fork_source(src, 3996, 3000)}, 1, req, false, kMin);
    EXPECT_EQ(p.at, 3000u);
    EXPECT_EQ(p.matched, 3500u);
}

TEST(SlotForkPick, AHybridWithoutACheckpointDoesNotFork) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3500), seq_from(90000, 50));
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 0, 0)}, 1, req, false, kMin).src, -1);
    // A checkpoint past the shared part is no help either.
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 3996, 3800)}, 1, req, false, kMin).src, -1);
}

TEST(SlotForkPick, AKvOnlyRecipeForksAtTheWholeSharedLength) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3500), seq_from(90000, 50));
    const auto p = slot_choice::slot_fork_pick(
        {fork_source(src, 0, 0)}, 1, req, /*kv_only=*/true, kMin);
    EXPECT_EQ(p.src, 0);
    EXPECT_EQ(p.at, 3500u);
    EXPECT_EQ(p.from, ForkFrom::KvOnly);
}

TEST(SlotForkPick, ASuffixAlwaysRemains) {
    // The request is a strict prefix of the source: a fork may not take all of
    // it (the last prompt token is prefilled to sample the first one).
    const Tokens src = seq_from(10, 4000);
    const Tokens req = seq_from(10, 3500);
    const auto p = slot_choice::slot_fork_pick({fork_source(src, 0, 0)}, 1, req, true, kMin);
    EXPECT_EQ(p.at, 3499u);
    // A checkpoint at the request's own length cannot be used either.
    const auto q = slot_choice::slot_fork_pick({fork_source(src, 3500, 0)}, 1, req, false, kMin);
    EXPECT_EQ(q.src, -1);
}

TEST(SlotForkPick, BelowTheMinimumIsNotWorthACopy) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 2047), seq_from(90000, 50));
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 3996, 2047)}, 1, req, false, kMin).src, -1);
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 3996, 2047)}, 1, req, true, kMin).src, -1);
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 3996, 2047)}, 1, req, false, 2047).src, 0);
}

TEST(SlotForkPick, NoFreeSlotMeansNoFork) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3000), seq_from(90000, 600));
    EXPECT_EQ(slot_choice::slot_fork_pick({fork_source(src, 3996, 3000)}, -1, req, false, kMin).src, -1);
}

TEST(SlotForkPick, TheLongestForkAmongSourcesWins) {
    const Tokens a = seq_from(10, 4000), b = seq_from(10, 5000), c = seq_from(500000, 5000);
    const Tokens req = concat(seq_from(10, 4800), seq_from(90000, 50));
    const auto p = slot_choice::slot_fork_pick(
        {fork_source(a, 3996, 3000), fork_source(b, 4996, 4500), fork_source(c, 4996, 4500), Fork{}},
        3, req, false, kMin);
    EXPECT_EQ(p.src, 1);
    EXPECT_EQ(p.at, 4500u);
}

TEST(SlotForkPick, OnlyThePromptOfTheSourceCounts) {
    // The source's vector also holds what it generated; those tokens may be in
    // its KV but its checkpoints do not cover them, and the last one is not in
    // the KV at all: matching stops at len.
    Tokens src = seq_from(10, 3000);
    const size_t prompt = 3000;
    src.push_back(777);
    src.push_back(778);
    Fork f = fork_source(src, 0, 0);
    f.len = prompt;
    const Tokens req = concat(seq_from(10, 3000), Tokens{777, 778, 779, 780});
    EXPECT_EQ(slot_choice::slot_fork_pick({f}, 1, req, true, kMin).at, 3000u);
}

namespace {

// A fake engine behind the scheduler seams: KV positions per slot and a record
// of every call a fork makes or avoids. Used from the inference thread only;
// read after the loop thread is joined.
struct ForkEngine {
    struct Prefill { int slot; size_t n; int start; };
    struct ForkCall { int src, dst, rows; ForkFrom from; };
    std::vector<int> pos = std::vector<int>(8, 0);
    std::vector<Prefill> prefills;
    std::vector<ForkCall> forks;
    std::vector<int> boundaries;
    std::map<std::string, Tokens> prompts;
    std::atomic<uint64_t> n{0};
};

void wire_fork_engine(InferenceServer& s, ForkEngine& e, bool kv_only) {
    s.set_tokenize([&e](const std::string& p) { return e.prompts.at(p); });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([&e](int slot, const std::vector<int32_t>& t, int start) {
        e.prefills.push_back({slot, t.size(), start});
        e.pos[slot] = start + static_cast<int>(t.size());
        return 7;
    });
    s.set_prompt_checkpoint(
        [&e](int slot, const std::vector<int32_t>& t, int start, size_t, const std::vector<size_t>& cuts) {
            e.prefills.push_back({slot, t.size(), start});
            e.pos[slot] = start + static_cast<int>(t.size());
            return InferenceServer::CheckpointedPrefill{7, cuts};
        },
        [&e](int slot, int rows, size_t) { e.pos[slot] = rows; });
    s.set_batched_decode([&e](const std::vector<int32_t>& t, const std::vector<int>& slots) {
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) {
            e.pos[slots[i]]++;
            out[i] = aperiodic_token(e.n.fetch_add(1));
        }
        return out;
    });
    s.set_is_stop_token([](int) { return false; });
    s.set_get_cache_pos([&e](int slot) { return e.pos[slot]; });
    s.set_clear_slot([&e](int slot) { e.pos[slot] = 0; });
    s.set_slot_fork(
        [&e](int src, int dst, int rows, ForkFrom from, size_t) {
            e.forks.push_back({src, dst, rows, from});
            e.pos[dst] = rows;
        },
        [&e](int slot, size_t) { e.boundaries.push_back(slot); },
        kv_only);
}

std::shared_ptr<qinf::InferenceRequest> prompt_request(const std::string& key, int max_tokens) {
    auto r = std::make_shared<qinf::InferenceRequest>();
    r->prompt = key;
    r->max_tokens = max_tokens;
    return r;
}

void drain(const std::shared_ptr<qinf::InferenceRequest>& r) {
    while (r->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {}
}

// X (3000 tokens) is served and retained on slot 0. A1 = X + Y warm-hits slot 0
// (its reuse boundary is 3000) and keeps decoding. B = X + Z forks from it.
// Returns B; `out` is what the server printed.
std::shared_ptr<qinf::InferenceRequest> run_fork_scenario(
        InferenceServer& s, ForkEngine& e, size_t x_len, std::string* out) {
    e.prompts["A0"] = seq_from(10000, x_len);
    e.prompts["A1"] = concat(seq_from(10000, x_len), seq_from(20000, 1000));
    e.prompts["B"] = concat(seq_from(10000, x_len), seq_from(30000, 600));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    auto a0 = prompt_request("A0", 1);  // ends on its first token: KV = X, retained
    EXPECT_TRUE(s.submit(a0));
    drain(a0);
    auto a1 = prompt_request("A1", 1 << 30);
    EXPECT_TRUE(s.submit(a1));
    EXPECT_NE(a1->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);  // decoding
    auto b = prompt_request("B", 2);
    EXPECT_TRUE(s.submit(b));
    drain(b);
    s.stop();
    loop.join();
    *out = testing::internal::GetCapturedStdout();
    return b;
}

}  // namespace

TEST(SlotFork, ARequestForkingADecodingConversationCopiesInsteadOfPrefillingCold) {
    const std::string path = ::testing::TempDir() + "qwenium_slot_fork.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.request_trace_path = path;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, /*kv_only=*/false);
    std::string out;
    auto b = run_fork_scenario(s, e, 3000, &out);

    EXPECT_EQ(b->finish_reason, "length");
    // One fork: slot 0 (decoding A1) -> slot 1, KV rows [0, 3000), from the
    // reuse-boundary checkpoint (A1 began its suffix at 3000; its prompt ends
    // later, so the prompt-end checkpoint is past where B diverges).
    ASSERT_EQ(e.forks.size(), 1u);
    EXPECT_EQ(e.forks[0].src, 0);
    EXPECT_EQ(e.forks[0].dst, 1);
    EXPECT_EQ(e.forks[0].rows, 3000);
    EXPECT_EQ(e.forks[0].from, ForkFrom::ReuseBoundary);
    // B prefilled only its 600-token tail, at position 3000, on slot 1.
    const auto& pf = e.prefills.back();
    EXPECT_EQ(pf.slot, 1);
    EXPECT_EQ(pf.start, 3000);
    EXPECT_EQ(pf.n, 600u);
    // A1 saved a boundary on slot 0 (a warm hit), B on slot 1 (the fork).
    EXPECT_EQ(e.boundaries, (std::vector<int>{0, 1}));
    EXPECT_NE(out.find("[chat-cache] FORK slot=1 from slot=0 at pos=3000, prefilled 600 suffix"),
              std::string::npos) << out;
    EXPECT_EQ(out.find("MISS slot=1"), std::string::npos) << out;
    EXPECT_TRUE(trace_has(path, "\"route\":\"fork\""));
    EXPECT_TRUE(trace_has(path, "\"reused\":3000,\"closest_slot\":0,\"closest_matched\":3000"));
    EXPECT_EQ(s.stats().requests_failed.load(), 1u);  // A1, ended by stop()
    std::remove(path.c_str());
}

TEST(SlotFork, AKvOnlyRecipeForksWithoutAnyCheckpoint) {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, /*kv_only=*/true);
    std::string out;
    run_fork_scenario(s, e, 3000, &out);

    ASSERT_EQ(e.forks.size(), 1u);
    EXPECT_EQ(e.forks[0].from, ForkFrom::KvOnly);
    EXPECT_EQ(e.forks[0].rows, 3000);
    EXPECT_TRUE(e.boundaries.empty());  // nothing recurrent to save
    EXPECT_NE(out.find("FORK slot=1 from slot=0 at pos=3000"), std::string::npos) << out;
}

TEST(SlotFork, TheFlagOffPrefillsColdAndSavesNoBoundary) {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.slot_fork = false;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, false);
    std::string out;
    run_fork_scenario(s, e, 3000, &out);

    EXPECT_TRUE(e.forks.empty());
    EXPECT_TRUE(e.boundaries.empty());
    EXPECT_EQ(e.prefills.back().slot, 1);
    EXPECT_EQ(e.prefills.back().start, 0);
    EXPECT_EQ(e.prefills.back().n, 3600u);  // the whole prompt, cold
    EXPECT_NE(out.find("MISS slot=1"), std::string::npos) << out;
}

TEST(SlotFork, AShortSharedPrefixIsNotForked) {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, false);
    std::string out;
    run_fork_scenario(s, e, 1000, &out);  // X is 1000 tokens: under the 2048 minimum

    EXPECT_TRUE(e.forks.empty());
    EXPECT_EQ(e.prefills.back().n, 1600u);
    EXPECT_NE(out.find("MISS slot=1"), std::string::npos) << out;
}

TEST(SlotFork, AFailedForkEndsTheRequestNamedAndLeavesTheSlotClean) {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, false);
    s.set_slot_fork(
        [](int, int, int, ForkFrom, size_t) { throw std::runtime_error("boom"); },
        [](int, size_t) {}, false);
    std::string out;
    auto b = run_fork_scenario(s, e, 3000, &out);

    EXPECT_EQ(b->finish_reason, "error");
    EXPECT_NE(b->error_message.find("fork from slot 0 at 3000 failed"), std::string::npos)
        << b->error_message;
    EXPECT_NE(b->error_message.find("boom"), std::string::npos) << b->error_message;
    EXPECT_EQ(e.pos[1], 0);  // the destination was cleared, not left half-forked
    EXPECT_EQ(s.stats().requests_received.load(),
              s.stats().requests_completed.load() + s.stats().requests_cancelled.load() +
                  s.stats().requests_timed_out.load() + s.stats().requests_repetition.load() +
                  s.stats().requests_failed.load());
}

// ── Per-slot checkpoint set (--slot-checkpoints) ─────────────────────────────

TEST(WarmPickSet, RestoresTheDeepestCheckpointAtOrBelowTheCommonPrefix) {
    const Tokens res = seq_from(10, 40000);
    // The request shares the first 20000 tokens, then differs.
    const Tokens req = concat(seq_from(10, 20000), seq_from(900000, 500));
    const std::vector<Tokens> residents{res};
    const std::vector<char> idle{0};
    const std::vector<std::vector<size_t>> sets{{3000, 16384, 32768, 39996}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, idle, req, sets, {39996});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 16384u);
    EXPECT_TRUE(p.rewind);
    // Under the legacy single checkpoint the same request is a miss.
    const auto q = slot_choice::warm_prefix_pick(residents, idle, req, {39996});
    EXPECT_EQ(q.lcp, 0u);
}

TEST(WarmPickSet, ACheckpointAtTheCommonPrefixOrAtTheRequestEndRules) {
    const Tokens res = seq_from(10, 40000);
    const std::vector<Tokens> residents{res};
    const std::vector<char> idle{0};
    const std::vector<std::vector<size_t>> sets{{3000, 16384}};
    // Diverges exactly at a checkpoint: usable (the suffix starts there).
    const Tokens at = concat(seq_from(10, 16384), seq_from(900000, 10));
    EXPECT_EQ(slot_choice::warm_prefix_pick_set(residents, idle, at, sets).lcp, 16384u);
    // One token earlier: the 16384 state follows a token the request does not have.
    const Tokens before = concat(seq_from(10, 16383), seq_from(900000, 10));
    EXPECT_EQ(slot_choice::warm_prefix_pick_set(residents, idle, before, sets).lcp, 3000u);
    // A request that is itself a strict prefix keeps one token to prefill.
    const Tokens prefix = seq_from(10, 16384);
    EXPECT_EQ(slot_choice::warm_prefix_pick_set(residents, idle, prefix, sets).lcp, 3000u);
}

TEST(WarmPickSet, AWholeStreamHitBeatsACheckpointAndTheDeeperSlotWins) {
    const Tokens a = seq_from(10, 5000);
    const Tokens b = seq_from(10, 30000);
    const Tokens req = concat(seq_from(10, 30000), seq_from(900000, 100));
    const std::vector<Tokens> residents{a, b};
    const std::vector<char> idle{0, 0};
    const std::vector<std::vector<size_t>> sets{{4996}, {3000, 29996}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, idle, req, sets);
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 30000u);    // slot 1's whole stream, not its 29996 checkpoint
    EXPECT_FALSE(p.rewind);
    // An active slot is never picked.
    const auto q = slot_choice::warm_prefix_pick_set(residents, {0, 1}, req, sets);
    EXPECT_EQ(q.slot_id, 0);
    EXPECT_EQ(q.lcp, 5000u);
}

TEST(WarmPickSet, TheLegacySignatureIsTheSetWithOneEntryPerSlot) {
    const Tokens res = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3996), seq_from(900000, 50));
    const std::vector<Tokens> residents{res};
    const auto legacy = slot_choice::warm_prefix_pick(residents, {0}, req, {3996});
    const auto set = slot_choice::warm_prefix_pick_set(residents, {0}, req, {{3996}}, {3996});
    EXPECT_EQ(legacy.lcp, set.lcp);
    EXPECT_EQ(legacy.rewind, set.rewind);
    EXPECT_EQ(legacy.slot_id, set.slot_id);
    EXPECT_EQ(legacy.lcp, 3996u);
}

// ── Slot choice on a shared head only (2026-12-15) ───────────────────────────
// A request whose best match with a slot is the system head must not take a
// slot that holds a conversation while another slot is cheaper to lose.

TEST(WarmPickSet, AHeadOnlyMatchDoesNotRewindALongConversationWhileASlotIsEmpty) {
    const Tokens conv = seq_from(10, 30000);
    const Tokens req = concat(seq_from(10, 1890), seq_from(900000, 4000));
    const std::vector<Tokens> residents{conv, {}};
    const std::vector<std::vector<size_t>> sets{{1890, 29996}, {}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, {0, 0}, req, sets);
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 0u);
    EXPECT_FALSE(p.rewind);
}

TEST(WarmPickSet, AHeadOnlyMatchStillRewindsASmallSlotOverEvictingABigOne) {
    // Both slots are worth something: the small side stream is the cheaper to lose.
    const Tokens big = seq_from(10, 30000);
    const Tokens small = concat(seq_from(10, 1890), seq_from(500000, 1100));
    const Tokens req = concat(seq_from(10, 1890), seq_from(900000, 4000));
    const std::vector<Tokens> residents{big, small};
    const std::vector<std::vector<size_t>> sets{{1890}, {1890}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, {0, 0}, req, sets, {}, {30000, 2990});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 1890u);
    EXPECT_TRUE(p.rewind);
}

TEST(WarmPickSet, ADeepCheckpointOfAConversationIsStillWorthItsSlot) {
    // 16384 of 20000 reused: destroying 3616 tokens is cheaper than prefilling 16384.
    const Tokens conv = seq_from(10, 20000);
    const Tokens req = concat(seq_from(10, 16400), seq_from(900000, 500));
    const std::vector<Tokens> residents{conv, {}};
    const std::vector<std::vector<size_t>> sets{{1890, 16384}, {}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, {0, 0}, req, sets);
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 16384u);
    EXPECT_TRUE(p.rewind);
}

TEST(WarmPickSet, AWholeStreamHitIsNeverOverriddenByTheColdOption) {
    const Tokens res = seq_from(10, 3000);
    const Tokens req = concat(res, seq_from(900000, 50));
    const auto p = slot_choice::warm_prefix_pick_set({res, {}}, {0, 0}, req, {{}, {}});
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 3000u);
    EXPECT_FALSE(p.rewind);
}

TEST(WarmPickSet, ANearCopyOfASlotIsStillTakenInsteadOfARewindElsewhere) {
    // Slot 0: the request's earlier version (shares 5645 of 5700, as 12-14 side requests do);
    // slot 1: a conversation that shares only the head.
    const Tokens earlier = concat(seq_from(10, 5645), seq_from(500000, 121));
    const Tokens conv = seq_from(10, 30000);
    const Tokens req = concat(seq_from(10, 5645), seq_from(900000, 76));
    const std::vector<Tokens> residents{earlier, conv};
    const std::vector<std::vector<size_t>> sets{{1890, 2543, 5645}, {1890, 29996}};
    const auto p = slot_choice::warm_prefix_pick_set(residents, {0, 0}, req, sets);
    EXPECT_EQ(p.slot_id, 0);
    EXPECT_EQ(p.lcp, 5645u);
    EXPECT_TRUE(p.rewind);
}

TEST(WarmPickSet, ADeadSlotIsTheOneALiveConversationIsSparedFor) {
    // Both slots hold 30 K streams sharing the 5124-token opening with the request;
    // slot 0 was released 5 s ago, slot 1 15 minutes ago.
    const Tokens head = seq_from(10, 5124);
    const Tokens a = concat(head, seq_from(100000, 24876));
    const Tokens b = concat(head, seq_from(200000, 24876));
    const Tokens req = concat(head, seq_from(900000, 3000));
    const std::vector<std::vector<size_t>> sets{{1890, 5124}, {1890, 5124}};
    const auto p = slot_choice::warm_prefix_pick_set({a, b}, {0, 0}, req, sets, {}, {30000, 30000}, {5.0, 900.0});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 5124u);
    EXPECT_TRUE(p.rewind);
}

TEST(WarmPickSet, ALiveConversationIsNotRewoundForAHeadWorthUnderAFifthOfIt) {
    // 5124 of 30000 (gain 5124 against 24876 destroyed at weight 1/3): go cold in the empty slot.
    const Tokens head = seq_from(10, 5124);
    const Tokens a = concat(head, seq_from(100000, 24876));
    const Tokens req = concat(head, seq_from(900000, 3000));
    const auto p = slot_choice::warm_prefix_pick_set({a, {}}, {0, 0}, req, {{1890, 5124}, {}}, {}, {}, {5.0, 5.0});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 0u);
    // The same head against a 12 K stream is worth the rewind.
    const Tokens small = concat(head, seq_from(100000, 6876));
    const auto q = slot_choice::warm_prefix_pick_set({small, {}}, {0, 0}, req, {{1890, 5124}, {}}, {}, {}, {5.0, 5.0});
    EXPECT_EQ(q.slot_id, 0);
    EXPECT_EQ(q.lcp, 5124u);
}

TEST(WarmPickSet, AnUnrelatedRequestTakesTheDeadSlotBeforeTheLiveOne) {
    const Tokens live = seq_from(10, 10000);
    const Tokens dead = seq_from(500000, 12000);
    const Tokens req = seq_from(900000, 3000);
    const auto p = slot_choice::warm_prefix_pick_set({live, dead}, {0, 0}, req, {{}, {}}, {}, {10000, 12000}, {5.0, 600.0});
    EXPECT_EQ(p.slot_id, 1);
    EXPECT_EQ(p.lcp, 0u);
    // Without idle times it is the lower keep score, as before.
    const auto q = slot_choice::warm_prefix_pick_set({live, dead}, {0, 0}, req, {{}, {}}, {}, {10000, 12000});
    EXPECT_EQ(q.slot_id, 0);
}

// Applies a pick the way assign_to_slot does for the stream and the set:
// the slot ends up with the request's tokens; its set keeps the entries at or
// below the cut and gains the request's own (system end, last message, prompt end).
struct SchedSim {
    std::vector<Tokens> residents;
    std::vector<std::vector<size_t>> sets;
    std::vector<uint64_t> keep;
    SchedSim(size_t n) : residents(n), sets(n), keep(n, 0) {}
    int serve(const Tokens& req, size_t last_msg_start) {
        std::vector<size_t> pe(residents.size(), 0);
        const std::vector<char> idle(residents.size(), 0);
        const auto p = slot_choice::warm_prefix_pick_set(residents, idle, req, sets, pe, keep);
        const size_t s = static_cast<size_t>(p.slot_id);
        std::vector<size_t> kept;
        if (p.lcp > 0)
            for (size_t c : sets[s]) if (c <= p.lcp) kept.push_back(c);
        if (kept.empty() || kept.front() != 1890) kept.insert(kept.begin(), 1890);
        kept.push_back(last_msg_start);
        kept.push_back(req.size() - 4);
        std::sort(kept.begin(), kept.end());
        kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
        sets[s] = kept;
        residents[s] = req;
        keep[s] += req.size();
        return p.slot_id;
    }
};

TEST(SlotChoiceSim, TwoConversationsAndASideStreamKeepTheirSlots) {
    // Slot 0 and 1 hold two live conversations; every request of the side stream
    // shares only the 1890-token head with them, and its previous side request
    // up to the start of that one's last message.
    SchedSim sim(3);
    const Tokens head = seq_from(10, 1890);
    const Tokens conv_a = concat(head, seq_from(100000, 28110));
    const Tokens conv_b = concat(head, seq_from(200000, 18110));
    EXPECT_EQ(sim.serve(conv_a, 27000), 0);
    EXPECT_EQ(sim.serve(conv_b, 17000), 1);
    // Side stream: its own opening after the head, then growing, the last message replaced each time.
    Tokens side = concat(head, seq_from(300000, 3700));
    std::set<int> side_slots;
    for (int i = 0; i < 8; ++i) {
        const size_t last_start = side.size();
        Tokens req = concat(side, seq_from(400000 + 1000 * static_cast<uint32_t>(i), 100));
        side_slots.insert(sim.serve(req, last_start));
        side = req;
        // The next request drops this one's last message and adds its own.
        side.resize(last_start);
        side = concat(side, seq_from(700000 + 1000 * static_cast<uint32_t>(i), 60));
    }
    EXPECT_EQ(side_slots, (std::set<int>{2}));
    EXPECT_EQ(sim.residents[0], conv_a);
    EXPECT_EQ(sim.residents[1], conv_b);
}

TEST(SlotChoiceSim, ANewConversationOnTheSharedHeadTakesTheSideSlotNotAConversation) {
    SchedSim sim(3);
    const Tokens head = seq_from(10, 1890);
    const Tokens conv_a = concat(head, seq_from(100000, 28110));
    const Tokens conv_b = concat(head, seq_from(200000, 18110));
    const Tokens side = concat(head, seq_from(300000, 3700));
    sim.serve(conv_a, 27000);
    sim.serve(conv_b, 17000);
    sim.serve(side, 3000);
    EXPECT_EQ(sim.serve(concat(head, seq_from(500000, 9000)), 9000), 2);
    EXPECT_EQ(sim.residents[0], conv_a);
    EXPECT_EQ(sim.residents[1], conv_b);
}

TEST(SlotForkPick, AnyCheckpointOfTheSourcesSetIsAForkPoint) {
    const Tokens src = seq_from(10, 40000);
    const Tokens req = concat(seq_from(10, 20000), seq_from(900000, 600));
    Fork f = fork_source(src, 39996, 0);
    f.checkpoints = {3000, 16384, 32768, 39996};
    const auto p = slot_choice::slot_fork_pick({f}, 1, req, false, kMin);
    EXPECT_EQ(p.src, 0);
    EXPECT_EQ(p.at, 16384u);
    EXPECT_EQ(p.from, ForkFrom::Checkpoint);
    EXPECT_EQ(p.matched, 20000u);
}

TEST(SlotForkPick, ATieKeepsTheNamedKindOfCheckpoint) {
    const Tokens src = seq_from(10, 4000);
    const Tokens req = concat(seq_from(10, 3996), seq_from(900000, 50));
    Fork f = fork_source(src, 3996, 3996);
    f.checkpoints = {3996};
    const auto p = slot_choice::slot_fork_pick({f}, 1, req, false, kMin);
    EXPECT_EQ(p.at, 3996u);
    EXPECT_EQ(p.from, ForkFrom::ReuseBoundary);   // as before the set existed
}

namespace {

constexpr int32_t kCkptStop = 2000000001;

// A fake engine behind the scheduler seams that records every checkpoint call.
struct CkptEngine {
    struct Prefill { int slot; size_t n; int start; size_t base; std::vector<size_t> cuts; };
    struct Rewind { int slot, rows; size_t pos; };
    std::vector<int> pos = std::vector<int>(8, 0);
    std::vector<Prefill> prefills;
    std::vector<Rewind> rewinds;
    std::vector<std::pair<int, size_t>> drops;
    std::vector<std::pair<int, size_t>> boundaries;
    std::map<std::string, Tokens> prompts;
    std::atomic<uint64_t> n{0};
};

void wire_ckpt_engine(InferenceServer& s, CkptEngine& e, bool kv_only) {
    s.set_tokenize([&e](const std::string& p) { return e.prompts.at(p); });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([&e](int slot, const std::vector<int32_t>& t, int start) {
        e.prefills.push_back({slot, t.size(), start, 0, {}});
        e.pos[slot] = start + static_cast<int>(t.size());
        return 7;
    });
    s.set_prompt_checkpoint(
        [&e](int slot, const std::vector<int32_t>& t, int start, size_t base,
             const std::vector<size_t>& cuts) {
            e.prefills.push_back({slot, t.size(), start, base, cuts});
            e.pos[slot] = start + static_cast<int>(t.size());
            return InferenceServer::CheckpointedPrefill{7, cuts};
        },
        [&e](int slot, int rows, size_t pos) {
            e.rewinds.push_back({slot, rows, pos});
            e.pos[slot] = rows;
        },
        [&e](int slot, size_t pos) { e.drops.push_back({slot, pos}); });
    s.set_batched_decode([&e](const std::vector<int32_t>& t, const std::vector<int>& slots) {
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) {
            e.pos[slots[i]]++;
            out[i] = aperiodic_token(e.n.fetch_add(1));
        }
        return out;
    });
    s.set_is_stop_token([](int t) { return t == kCkptStop; });
    s.set_get_cache_pos([&e](int slot) { return e.pos[slot]; });
    s.set_clear_slot([&e](int slot) { e.pos[slot] = 0; });
    s.set_slot_fork(
        [&e](int, int dst, int rows, ForkFrom, size_t) { e.pos[dst] = rows; },
        [&e](int slot, size_t pos) { e.boundaries.push_back({slot, pos}); },
        kv_only);
}

// A 40000-token prompt whose system message ends at index 2999 (a stop token).
Tokens long_prompt(int32_t base, size_t n = 40000) {
    Tokens t = seq_from(base, n);
    t[2999] = kCkptStop;
    return t;
}

// Serves one request that ends on its first token, so the slot retains its KV.
void serve_one(InferenceServer& s, const std::string& key) {
    auto r = prompt_request(key, 1);
    ASSERT_TRUE(s.submit(r));
    drain(r);
}

InferenceServer::Config ckpt_config(size_t slot_checkpoints) {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.slot_checkpoints = slot_checkpoints;
    c.request_timeout = std::chrono::seconds(60);
    return c;
}

}  // namespace

TEST(SlotCheckpoints, AColdLongPromptSavesTheSystemEndPeriodicAndPromptEndStates) {
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, /*kv_only=*/false);
    e.prompts["A"] = long_prompt(10);
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    s.stop();
    loop.join();
    ASSERT_EQ(e.prefills.size(), 1u);
    EXPECT_EQ(e.prefills[0].start, 0);
    EXPECT_EQ(e.prefills[0].base, 0u);
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{3000, 16384, 32768, 39996}));
    EXPECT_TRUE(e.drops.empty());
}

// A 30000-token conversation: system message ends at 2999, the opening (first
// user) message at 5123, the second last at 20000, the last at 26000.
Tokens chat_prompt(int32_t base, size_t n = 30000) {
    Tokens t = seq_from(base, n);
    for (size_t i : {2999u, 5123u, 20000u, 26000u}) t[i] = kCkptStop;
    return t;
}

TEST(SlotCheckpoints, AColdChatPromptAlsoSavesItsOpeningEndAndItsLastMessageStart) {
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = chat_prompt(10);
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    s.stop();
    loop.join();
    ASSERT_EQ(e.prefills.size(), 1u);
    // system end, opening end, periodic, last message (after the stop at 20000), prompt end
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{3000, 5124, 16384, 20001, 29996}));
}

TEST(SlotCheckpoints, ARequestThatReplacesTheLastMessageRewindsToItsStart) {
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = chat_prompt(10);
    // B: the same conversation up to A's last message (starts at 20001), then another one.
    Tokens a = chat_prompt(10);
    a.resize(20001);
    e.prompts["B"] = concat(a, seq_from(900000, 700));
    e.prompts["B"][20600] = kCkptStop;
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    serve_one(s, "B");
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();
    ASSERT_EQ(e.rewinds.size(), 1u);
    EXPECT_EQ(e.rewinds[0].pos, 20001u);
    EXPECT_NE(out.find("HIT slot=0: reused 20001 tokens (rewound to its last-message checkpoint)"),
              std::string::npos) << out;
}

TEST(SlotCheckpoints, ASmallerCapPlacesNeitherNewRole) {
    InferenceServer s(ckpt_config(4));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = chat_prompt(10);
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    s.stop();
    loop.join();
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{3000, 16384, 29996}));
}

TEST(SlotCheckpoints, TheLegacyCapSavesOnlyThePromptEnd) {
    for (size_t cap : {size_t(1), size_t(2)}) {
        InferenceServer s(ckpt_config(cap));
        CkptEngine e;
        wire_ckpt_engine(s, e, false);
        e.prompts["A"] = long_prompt(10);
        std::thread loop([&s] { s.run(); });
        serve_one(s, "A");
        s.stop();
        loop.join();
        ASSERT_EQ(e.prefills.size(), 1u) << cap;
        EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{39996})) << cap;
    }
}

TEST(SlotCheckpoints, AKvOnlyRecipeSavesOnlyThePromptEndWhateverTheCap) {
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, /*kv_only=*/true);
    e.prompts["A"] = long_prompt(10);
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    s.stop();
    loop.join();
    ASSERT_EQ(e.prefills.size(), 1u);
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{39996}));
}

TEST(SlotCheckpoints, TheCapHoldsAndTheCheapestPeriodicStateIsNeverSaved) {
    InferenceServer s(ckpt_config(3));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = long_prompt(10);
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    s.stop();
    loop.join();
    // Room for the system end, the prompt end and one more: 16384 (gap 13384)
    // loses to 32768 (gap 16384).
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{3000, 32768, 39996}));
}

TEST(SlotCheckpoints, ARequestThatDivergesMidPromptRewindsToTheDeepestStateBelowIt) {
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = long_prompt(10);
    // B shares A's first 20000 tokens (system end, 16384 included), then differs.
    e.prompts["B"] = concat(long_prompt(10, 20000), seq_from(900000, 1000));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    serve_one(s, "B");
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();

    ASSERT_EQ(e.rewinds.size(), 1u);
    EXPECT_EQ(e.rewinds[0].slot, 0);
    EXPECT_EQ(e.rewinds[0].rows, 16384);
    EXPECT_EQ(e.rewinds[0].pos, 16384u);
    // The states past the cut describe a stream that no longer exists.
    EXPECT_EQ(e.drops, (std::vector<std::pair<int, size_t>>{{0, 32768}, {0, 39996}}));
    // B prefills from 16384, saving its own prompt end; the boundary state at
    // 16384 is the periodic one already there, so nothing new is saved for it.
    const auto& pf = e.prefills.back();
    EXPECT_EQ(pf.start, 16384);
    EXPECT_EQ(pf.base, 16384u);
    EXPECT_EQ(pf.n, 4616u);
    EXPECT_EQ(pf.cuts, (std::vector<size_t>{20996}));
    EXPECT_TRUE(e.boundaries.empty());
    EXPECT_NE(out.find("HIT slot=0: reused 16384 tokens (rewound to its periodic checkpoint)"),
              std::string::npos) << out;
}

TEST(SlotCheckpoints, TheLegacyCapPrefillsTheSameRequestCold) {
    InferenceServer s(ckpt_config(1));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = long_prompt(10);
    e.prompts["B"] = concat(long_prompt(10, 20000), seq_from(900000, 1000));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    serve_one(s, "B");
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_TRUE(e.rewinds.empty());
    EXPECT_EQ(e.prefills.back().start, 0);        // cold, as before the set existed
    EXPECT_EQ(e.prefills.back().n, 21000u);
    // A near-copy of slot 0's prompt: it overwrites that slot (superseded), cold.
    EXPECT_EQ(e.prefills.back().slot, 0);
    EXPECT_NE(out.find("MISS slot=0"), std::string::npos) << out;
}

TEST(SlotCheckpoints, ARewoundRequestKeepsTheStatesBelowTheCutForTheNextOne) {
    // One slot: with a free one, C (which shares only the 3000-token head with
    // B's 21 K stream) would go there instead of overwriting B.
    InferenceServer::Config cfg = ckpt_config(8);
    cfg.max_slots = 1;
    InferenceServer s(cfg);
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    e.prompts["A"] = long_prompt(10);
    e.prompts["B"] = concat(long_prompt(10, 20000), seq_from(900000, 1000));
    // C diverges from B (and A) at 5000: the system end (3000) is the deepest state below it.
    e.prompts["C"] = concat(long_prompt(10, 5000), seq_from(700000, 1000));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    serve_one(s, "B");
    serve_one(s, "C");
    s.stop();
    loop.join();
    testing::internal::GetCapturedStdout();
    ASSERT_EQ(e.rewinds.size(), 2u);
    EXPECT_EQ(e.rewinds[1].pos, 3000u);
    EXPECT_EQ(e.rewinds[1].rows, 3000);
}

TEST(SlotCheckpoints, TheLegacyCapForksFromTheReuseBoundaryExactlyAsBefore) {
    // The fork scenario of SlotFork.ARequestForkingADecodingConversation..., under
    // --slot-checkpoints 1: same fork, same kind of state, same boundary saves.
    InferenceServer::Config c;
    c.max_slots = 3;
    c.chat_prefix_cache = true;
    c.slot_checkpoints = 1;
    c.request_timeout = std::chrono::seconds(60);
    InferenceServer s(c);
    ForkEngine e;
    wire_fork_engine(s, e, /*kv_only=*/false);
    std::string out;
    run_fork_scenario(s, e, 3000, &out);
    ASSERT_EQ(e.forks.size(), 1u);
    EXPECT_EQ(e.forks[0].rows, 3000);
    EXPECT_EQ(e.forks[0].from, ForkFrom::ReuseBoundary);
    EXPECT_EQ(e.boundaries, (std::vector<int>{0, 1}));
    EXPECT_NE(out.find("FORK slot=1 from slot=0 at pos=3000, prefilled 600 suffix"),
              std::string::npos) << out;
}

TEST(SlotCheckpoints, AForkTakesAnyCheckpointOfTheSourcesSet) {
    // Slot 0 holds A (40000 tokens, set saved at 3000/16384/32768/39996) and is
    // decoding a request that extends it; B shares A's first 20000 tokens only.
    InferenceServer s(ckpt_config(8));
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    std::vector<std::tuple<int, int, size_t>> forks;   // src, rows, pos
    s.set_slot_fork(
        [&e, &forks](int src, int dst, int rows, ForkFrom from, size_t pos) {
            EXPECT_EQ(from, ForkFrom::Checkpoint);
            forks.push_back({src, rows, pos});
            e.pos[dst] = rows;
        },
        [&e](int slot, size_t pos) { e.boundaries.push_back({slot, pos}); }, false);
    e.prompts["A"] = long_prompt(10);
    e.prompts["A1"] = concat(long_prompt(10), seq_from(500000, 800));   // extends A: a warm hit on slot 0
    e.prompts["B"] = concat(long_prompt(10, 20000), seq_from(900000, 1000));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    auto a1 = prompt_request("A1", 1 << 30);
    ASSERT_TRUE(s.submit(a1));
    EXPECT_NE(a1->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);  // decoding
    auto b = prompt_request("B", 2);
    ASSERT_TRUE(s.submit(b));
    drain(b);
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();
    ASSERT_EQ(forks.size(), 1u) << out;
    EXPECT_EQ(std::get<0>(forks[0]), 0);
    EXPECT_EQ(std::get<1>(forks[0]), 16384);
    EXPECT_EQ(std::get<2>(forks[0]), 16384u);
    EXPECT_NE(out.find("FORK slot=1 from slot=0 at pos=16384"), std::string::npos) << out;
}

TEST(SlotCheckpoints, ABadCapIsRefusedNamingTheParameter) {
    InferenceServer::Config c;
    c.slot_checkpoints = 0;
    try {
        InferenceServer s(c);
        FAIL() << "expected a throw";
    } catch (const std::invalid_argument& ex) {
        const std::string m = ex.what();
        EXPECT_NE(m.find("slot_checkpoints"), std::string::npos) << m;
        EXPECT_NE(m.find("[1, 64]"), std::string::npos) << m;
        EXPECT_NE(m.find("actual 0"), std::string::npos) << m;
    }
    c.slot_checkpoints = 65;
    EXPECT_THROW(InferenceServer s2(c), std::invalid_argument);
}

// ── Prefill interleaved with decode (Config::prefill_interleave) ─────────────

namespace {

struct Timeline {
    std::mutex m;
    std::vector<std::string> ev;
    void add(const std::string& e) { std::lock_guard<std::mutex> l(m); ev.push_back(e); }
    std::vector<std::string> snapshot() { std::lock_guard<std::mutex> l(m); return ev; }
};

// A prefill of ceil(n / 2048) chunks; `hook` runs inside each step (chunk k, 1-based).
// A cut counts as saved once the steps have passed it, as in the real job.
struct FakeJob final : qinf::PrefillJob {
    FakeJob(Timeline* t, int slot, size_t tokens, std::function<void(size_t)> hook,
            std::vector<size_t> cuts = {}, size_t base = 0)
        : tl_(t), slot_(slot), tokens_(tokens), chunks_((tokens + 2047) / 2048),
          hook_(std::move(hook)), cuts_(std::move(cuts)), base_(base) {}
    bool step() override {
        ++k_;
        tl_->add("P" + std::to_string(slot_) + ":" + std::to_string(k_));
        if (hook_) hook_(k_);
        return k_ >= chunks_;
    }
    int first_token() const override { return 7; }
    std::vector<size_t> saved_at() const override {
        if (k_ >= chunks_) return cuts_;
        std::vector<size_t> out;
        for (size_t c : cuts_)
            if (c < resident_tokens()) out.push_back(c);
        return out;
    }
    size_t remaining_tokens() const override { return tokens_ - std::min(tokens_, k_ * 2048); }
    size_t resident_tokens() const override { return base_ + std::min(tokens_, k_ * 2048); }
    Timeline* tl_;
    int slot_;
    size_t tokens_, chunks_, k_ = 0;
    std::function<void(size_t)> hook_;
    std::vector<size_t> cuts_;
    size_t base_ = 0;
};

struct InterleaveEngine {
    Timeline tl;
    std::map<std::string, Tokens> prompts;
    std::map<int, std::function<void(size_t)>> hooks;   // per slot, a step hook
    std::vector<int> pos = std::vector<int>(8, 0);
    std::vector<std::vector<size_t>> begin_cuts;
    std::atomic<uint64_t> n{0};
    std::atomic<int> monolithic_prefills{0};
    std::atomic<size_t> max_active_seen{0};
    InferenceServer* server = nullptr;
};

void wire_interleave_engine(InferenceServer& s, InterleaveEngine& e, bool with_jobs = true) {
    e.server = &s;
    s.set_tokenize([&e](const std::string& p) { return e.prompts.at(p); });
    s.set_detokenize([](int) { return std::string("x"); });
    s.set_prefill([&e](int slot, const std::vector<int32_t>& t, int start) {
        e.tl.add("M" + std::to_string(slot) + ":" + std::to_string(t.size()));
        ++e.monolithic_prefills;
        e.pos[slot] = start + static_cast<int>(t.size());
        return 7;
    });
    if (with_jobs)
        s.set_prefill_interleave(
            [&e](int slot, const std::vector<int32_t>& t, int start, size_t, const std::vector<size_t>& cuts) {
                e.begin_cuts.push_back(cuts);
                e.pos[slot] = start + static_cast<int>(t.size());
                auto it = e.hooks.find(slot);
                return std::unique_ptr<qinf::PrefillJob>(new FakeJob(
                    &e.tl, slot, t.size(),
                    [&e, it, slot](size_t k) {
                        e.max_active_seen = std::max<size_t>(e.max_active_seen, e.server->stats().active_slots.load());
                        auto h = e.hooks.find(slot);
                        if (h != e.hooks.end()) h->second(k);
                    },
                    cuts));
            });
    s.set_batched_decode([&e](const std::vector<int32_t>& t, const std::vector<int>& slots) {
        std::string d = "D";
        for (int sl : slots) d += std::to_string(sl);
        e.tl.add(d);
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) out[i] = aperiodic_token(e.n.fetch_add(1));
        return out;
    });
    s.set_is_stop_token([](int) { return false; });
    s.set_clear_slot([&e](int slot) { e.tl.add("C" + std::to_string(slot)); e.pos[slot] = 0; });
}

InferenceServer::Config interleave_config() {
    InferenceServer::Config c;
    c.max_slots = 3;
    c.request_timeout = std::chrono::seconds(60);
    return c;
}

size_t count_of(const std::vector<std::string>& v, const std::string& prefix, size_t from = 0,
                size_t to = std::string::npos) {
    size_t n = 0;
    for (size_t i = from; i < v.size() && i < to; ++i)
        if (v[i].compare(0, prefix.size(), prefix) == 0) ++n;
    return n;
}

size_t index_of(const std::vector<std::string>& v, const std::string& e) {
    for (size_t i = 0; i < v.size(); ++i) if (v[i] == e) return i;
    return std::string::npos;
}

}  // namespace

TEST(PrefillInterleave, ADecodingSlotKeepsGettingTokensWhileALongPromptPrefills) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["D"] = seq_from(10, 100);       // 1 chunk, then decodes
    e.prompts["L"] = seq_from(1000, 10000);   // 5 chunks
    e.prompts["S"] = seq_from(50000, 300);    // 1 chunk
    auto d = prompt_request("D", 1 << 30);
    auto l = prompt_request("L", 1);
    auto sm = prompt_request("S", 1);
    ASSERT_TRUE(s.submit(d));
    ASSERT_TRUE(s.submit(l));
    ASSERT_TRUE(s.submit(sm));
    std::thread loop([&s] { s.run(); });
    drain(sm);
    drain(l);
    s.stop();
    loop.join();
    const auto ev = e.tl.snapshot();

    EXPECT_EQ(e.monolithic_prefills.load(), 0);
    // The decoding slot (0) decodes between the long prompt's chunks: at least one
    // decode step between each pair of its five chunks.
    const size_t l1 = index_of(ev, "P1:1"), l5 = index_of(ev, "P1:5");
    ASSERT_NE(l1, std::string::npos);
    ASSERT_NE(l5, std::string::npos);
    for (size_t k = 1; k < 5; ++k) {
        const size_t a = index_of(ev, "P1:" + std::to_string(k));
        const size_t b = index_of(ev, "P1:" + std::to_string(k + 1));
        EXPECT_GE(count_of(ev, "D0", a, b), 1u) << "no decode between chunk " << k << " and " << k + 1;
    }
    // The short request (slot 2) is served while the long one is still prefilling.
    const size_t sidx = index_of(ev, "P2:1");
    ASSERT_NE(sidx, std::string::npos);
    EXPECT_LT(sidx, l5);
    EXPECT_EQ(l->finish_reason, "length");
    EXPECT_EQ(sm->finish_reason, "length");
}

namespace {

// Chunk events ("P<slot>:<k>") of a timeline, in order.
std::vector<std::string> prefill_events(const std::vector<std::string>& ev) {
    std::vector<std::string> out;
    for (const auto& x : ev) if (x[0] == 'P') out.push_back(x);
    return out;
}

}  // namespace

TEST(PrefillInterleave, EqualLengthPrefillsRunOldestFirst) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["A"] = seq_from(10, 8192);    // 4 chunks each
    e.prompts["B"] = seq_from(20000, 8192);
    auto a = prompt_request("A", 1);
    auto b = prompt_request("B", 1);
    ASSERT_TRUE(s.submit(a));
    ASSERT_TRUE(s.submit(b));
    std::thread loop([&s] { s.run(); });
    drain(a);
    drain(b);
    s.stop();
    loop.join();
    // Once A has run a chunk it has the fewer tokens left, so it runs to its end first.
    EXPECT_EQ(prefill_events(e.tl.snapshot()),
              (std::vector<std::string>{"P0:1", "P0:2", "P0:3", "P0:4", "P1:1", "P1:2", "P1:3", "P1:4"}));
}

TEST(PrefillInterleave, TheShorterPrefillIsServedFirstWhateverTheArrivalOrder) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["LONG"] = seq_from(10, 8192);     // 4 chunks, assigned first (slot 0)
    e.prompts["SHORT"] = seq_from(20000, 4096); // 2 chunks (slot 1)
    auto l = prompt_request("LONG", 1);
    auto sh = prompt_request("SHORT", 1);
    ASSERT_TRUE(s.submit(l));
    ASSERT_TRUE(s.submit(sh));
    std::thread loop([&s] { s.run(); });
    drain(sh);
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(prefill_events(e.tl.snapshot()),
              (std::vector<std::string>{"P1:1", "P1:2", "P0:1", "P0:2", "P0:3", "P0:4"}));
}

TEST(PrefillPick, FewestTokensLeftWinsAndTheOlderJobWinsATie) {
    using C = slot_choice::PrefillCandidate;
    EXPECT_EQ(slot_choice::prefill_pick({}), -1);
    EXPECT_EQ(slot_choice::prefill_pick({C{2, 9000, 0}}), 2);
    EXPECT_EQ(slot_choice::prefill_pick({C{0, 9000, 0}, C{1, 300, 1}, C{2, 5000, 2}}), 1);
    // equal remaining: the one assigned earlier (lower order), whatever its slot
    EXPECT_EQ(slot_choice::prefill_pick({C{0, 4096, 7}, C{1, 4096, 3}, C{2, 4096, 5}}), 1);
    // a long job that has waited loses to a shorter newcomer (the starvation trade-off)
    EXPECT_EQ(slot_choice::prefill_pick({C{0, 40000, 0}, C{1, 100, 99}}), 1);
}

TEST(PrefillInterleave, KDecodeStepsRunBetweenChunks) {
    for (size_t k : {size_t(1), size_t(3), size_t(4)}) {
        auto c = interleave_config();
        c.prefill_decode_steps = k;
        InferenceServer s(c);
        InterleaveEngine e;
        wire_interleave_engine(s, e);
        e.prompts["D"] = seq_from(10, 100);
        e.prompts["L"] = seq_from(1000, 12288);   // 6 chunks
        auto d = prompt_request("D", 1 << 30);
        auto l = prompt_request("L", 1);
        ASSERT_TRUE(s.submit(d));
        ASSERT_TRUE(s.submit(l));
        std::thread loop([&s] { s.run(); });
        drain(l);
        s.stop();
        loop.join();
        const auto ev = e.tl.snapshot();
        for (size_t i = 1; i < 6; ++i) {
            const size_t a = index_of(ev, "P1:" + std::to_string(i));
            const size_t b = index_of(ev, "P1:" + std::to_string(i + 1));
            EXPECT_EQ(count_of(ev, "D", a, b), k) << "K=" << k << " between chunks " << i << " and " << i + 1;
        }
    }
}

// Decode steps between L's chunks under the time rule, with a fake clock on
// which a chunk costs `chunk` and a decode step `step`.
static std::vector<size_t> shared_decode_steps(double share, std::chrono::milliseconds chunk,
                                               std::chrono::milliseconds step) {
    auto now = std::make_shared<std::atomic<long long>>(0);
    auto c = interleave_config();
    c.request_timeout = std::chrono::seconds(100000);
    c.prefill_decode_share = share;
    c.awake_clock = [now] { return std::chrono::nanoseconds(now->load()); };
    InferenceServer s(c);
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    const auto ns = [](std::chrono::milliseconds d) {
        return static_cast<long long>(std::chrono::nanoseconds(d).count());
    };
    for (int slot : {0, 1}) e.hooks[slot] = [now, chunk, ns](size_t) { *now += ns(chunk); };
    s.set_batched_decode([&e, now, step, ns](const std::vector<int32_t>& t, const std::vector<int>&) {
        *now += ns(step);
        e.tl.add("D");
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) out[i] = aperiodic_token(e.n.fetch_add(1));
        return out;
    });
    e.prompts["D"] = seq_from(10, 100);
    e.prompts["L"] = seq_from(1000, 12288);   // 6 chunks
    auto d = prompt_request("D", 1 << 30);
    auto l = prompt_request("L", 1);
    EXPECT_TRUE(s.submit(d));
    EXPECT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    const auto ev = e.tl.snapshot();
    std::vector<size_t> between;
    for (size_t i = 1; i < 6; ++i)
        between.push_back(count_of(ev, "D", index_of(ev, "P1:" + std::to_string(i)),
                                   index_of(ev, "P1:" + std::to_string(i + 1))));
    return between;
}

TEST(PrefillDecodeShare, DecodeRunsUntilItHasHadItsShareOfTheTime) {
    using ms = std::chrono::milliseconds;
    const auto all = [](size_t n) { return std::vector<size_t>(5, n); };
    // share 0.25 of chunk + decode = a third of the chunk: 733 ms after 2.2 s
    EXPECT_EQ(shared_decode_steps(0.25, ms(2200), ms(40)), all(19));
    // a slower step, fewer of them; a longer chunk, more
    EXPECT_EQ(shared_decode_steps(0.25, ms(2200), ms(100)), all(8));
    EXPECT_EQ(shared_decode_steps(0.25, ms(6000), ms(40)), all(50));
    EXPECT_EQ(shared_decode_steps(0.5, ms(2200), ms(40)), all(55));
}

TEST(PrefillDecodeShare, AtLeastOneStepAndNeverEndlessly) {
    using ms = std::chrono::milliseconds;
    // a chunk that took no time (a checkpoint save): one step
    EXPECT_EQ(shared_decode_steps(0.25, ms(0), ms(40)), std::vector<size_t>(5, 1));
    // steps the clock does not see: the cap
    EXPECT_EQ(shared_decode_steps(0.25, ms(2200), ms(0)),
              std::vector<size_t>(5, InferenceServer::kMaxSharedDecodeSteps));
}

TEST(PrefillDecodeShare, AShareOutsideZeroToOneIsRefused) {
    for (double bad : {0.0, 1.0, -0.5}) {
        auto c = interleave_config();
        c.prefill_decode_share = bad;
        EXPECT_THROW(InferenceServer s(c), std::invalid_argument) << bad;
    }
}

TEST(PrefillInterleave, NoDecodeStepRunsWhenNoSlotIsDecoding) {
    auto c = interleave_config();
    c.prefill_decode_steps = 8;
    InferenceServer s(c);
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(1000, 12288);
    auto l = prompt_request("L", 1);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(count_of(e.tl.snapshot(), "D"), 0u);
}

TEST(PrefillInterleave, ABadDecodeStepCountIsRefusedNamingTheParameter) {
    for (size_t bad : {size_t(65), size_t(1000)}) {
        InferenceServer::Config c;
        c.prefill_decode_steps = bad;
        try {
            InferenceServer s(c);
            FAIL() << "expected a throw for " << bad;
        } catch (const std::invalid_argument& ex) {
            const std::string m = ex.what();
            EXPECT_NE(m.find("prefill_decode_steps"), std::string::npos) << m;
            EXPECT_NE(m.find("[1, 64]"), std::string::npos) << m;
            EXPECT_NE(m.find("actual " + std::to_string(bad)), std::string::npos) << m;
        }
    }
}

TEST(PrefillInterleave, ThePrefillingSlotCountsAsActiveInHealth) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(10, 6000);
    auto l = prompt_request("L", 1);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_GE(e.max_active_seen.load(), 1u);
    EXPECT_EQ(s.stats().active_slots.load(), 0u);
}

TEST(PrefillInterleave, ACancelledPrefillStopsAtTheNextChunkAndIsCountedCancelled) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(10, 40000);   // 20 chunks
    auto l = prompt_request("L", 8);
    e.hooks[0] = [&l](size_t k) { if (k == 3) l->cancelled = true; };   // the client hangs up
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(l->finish_reason, "cancelled");
    EXPECT_EQ(count_of(e.tl.snapshot(), "P0:"), 3u);          // no chunk after the third
    EXPECT_EQ(index_of(e.tl.snapshot(), "C0") != std::string::npos, true);  // slot cleared
    EXPECT_EQ(s.stats().requests_cancelled.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 0u);
    EXPECT_EQ(s.stats().active_slots.load(), 0u);
    EXPECT_EQ(s.stats().requests_received.load(),
              s.stats().requests_completed.load() + s.stats().requests_cancelled.load() +
                  s.stats().requests_timed_out.load() + s.stats().requests_repetition.load() +
                  s.stats().requests_failed.load());
}

TEST(PrefillInterleave, ATimedOutPrefillStopsBetweenChunksAndIsCountedTimedOut) {
    std::atomic<long long> awake_ns{0};
    auto c = interleave_config();
    c.request_timeout = std::chrono::seconds(5);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(10, 40000);
    e.hooks[0] = [&awake_ns](size_t) { awake_ns += 2'000'000'000LL; };   // 2 s per chunk
    auto l = prompt_request("L", 8);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(l->finish_reason, "timeout");
    EXPECT_EQ(count_of(e.tl.snapshot(), "P0:"), 3u);   // 6 s after the third chunk > 5 s
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
    EXPECT_EQ(s.stats().active_slots.load(), 0u);
}

TEST(PrefillInterleave, AnEngineFailureInAChunkEndsTheRequestNamedAndClearsTheSlot) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(10, 10000);
    e.hooks[0] = [](size_t k) { if (k == 2) throw std::runtime_error("slot 0: compute failed"); };
    auto l = prompt_request("L", 8);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(l->finish_reason, "error");
    EXPECT_NE(l->error_message.find("compute failed"), std::string::npos) << l->error_message;
    EXPECT_NE(index_of(e.tl.snapshot(), "C0"), std::string::npos);
    EXPECT_EQ(s.stats().requests_failed.load(), 1u);
}

TEST(PrefillInterleave, TheFlagOffRunsTheWholePromptInOnePiece) {
    auto c = interleave_config();
    c.prefill_interleave = false;
    InferenceServer s(c);
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    e.prompts["L"] = seq_from(10, 10000);
    auto l = prompt_request("L", 1);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(e.monolithic_prefills.load(), 1);
    EXPECT_EQ(count_of(e.tl.snapshot(), "P"), 0u);
}

TEST(PrefillInterleave, SpeculativeDecodingKeepsThePrefillInOnePiece) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    s.set_speculative_decode([](int, int32_t, const std::vector<int32_t>&, const std::vector<int32_t>&) {
        return InferenceServer::SpeculativeStepResult{};
    });
    e.prompts["L"] = seq_from(10, 10000);
    auto l = prompt_request("L", 1);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(e.monolithic_prefills.load(), 1);
    EXPECT_EQ(count_of(e.tl.snapshot(), "P"), 0u);
}

TEST(CopySpeculation, ThePrefillStaysInterleaved) {
    InferenceServer s(interleave_config());
    InterleaveEngine e;
    wire_interleave_engine(s, e);
    s.set_copy_speculate([](int, const std::vector<int32_t>&, const std::vector<int32_t>&,
                            const std::function<bool(int32_t)>&) { return false; });
    e.prompts["L"] = seq_from(10, 10000);
    auto l = prompt_request("L", 1);
    ASSERT_TRUE(s.submit(l));
    std::thread loop([&s] { s.run(); });
    drain(l);
    s.stop();
    loop.join();
    EXPECT_EQ(e.monolithic_prefills.load(), 0);
    EXPECT_GT(count_of(e.tl.snapshot(), "P"), 0u);
}

// Two decoding slots go to the batch step together; each gets its own tokens,
// ends on its own, and a declined step falls to the batched decode.
TEST(CopySpeculation, TwoSlotsShareOnePassAndEndSeparately) {
    InferenceServer::Config c;
    c.max_slots = 2;
    InferenceServer s(c);
    wire_looping_decoder(s);
    s.set_batched_decode([](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) out[i] = t[i] == 3 ? looped_token(0) : looped_token(t[i] - 500 + 1);
        return out;
    });
    s.set_copy_speculate([](int, const std::vector<int32_t>&, const std::vector<int32_t>&,
                            const std::function<bool(int32_t)>&) { return false; });
    auto passes = std::make_shared<std::atomic<int>>(0), calls = std::make_shared<std::atomic<int>>(0);
    s.set_copy_speculate_batch([passes, calls](const std::vector<InferenceServer::CopySlot>& slots) {
        EXPECT_EQ(slots.size(), 2u);
        if (calls->fetch_add(1) % 3 == 0) return false;
        passes->fetch_add(1);
        for (const auto& sl : slots) {
            EXPECT_TRUE(sl.draft);
            EXPECT_EQ(sl.prompt_tokens.size(), 3u);
            int32_t last = sl.generated_tokens.back();
            for (int j = 0; j < 3; ++j) {
                last = looped_token(last - 500 + 1);
                if (!sl.emit(last)) break;
            }
        }
        return true;
    }, 3);
    auto a = endless_request(), b = endless_request();
    a->max_tokens = 40;
    b->max_tokens = 90;
    testing::internal::CaptureStdout();
    ASSERT_TRUE(s.submit(a));
    ASSERT_TRUE(s.submit(b));
    std::thread loop([&s] { s.run(); });
    std::vector<int> ta, tb;
    for (int t; (t = a->token_queue->pop_blocking()) != qinf::TokenQueue::QUEUE_END; ) ta.push_back(t);
    for (int t; (t = b->token_queue->pop_blocking()) != qinf::TokenQueue::QUEUE_END; ) tb.push_back(t);
    s.stop();
    loop.join();
    testing::internal::GetCapturedStdout();
    EXPECT_EQ(a->finish_reason, "length");
    EXPECT_EQ(b->finish_reason, "length");
    EXPECT_EQ(ta.size(), 40u);
    EXPECT_EQ(tb.size(), 90u);
    for (size_t i = 0; i < tb.size(); ++i) EXPECT_EQ(tb[i], looped_token(i)) << i;
    for (size_t i = 0; i < ta.size(); ++i) EXPECT_EQ(ta[i], looped_token(i)) << i;
    EXPECT_GT(passes->load(), 0);
    EXPECT_EQ(s.stats().requests_completed.load(), 2u);
}

// ── --request-trace: the time split and the speculation counts ───────────────

static long long trace_number(const std::string& line, const std::string& key) {
    const size_t at = line.find("\"" + key + "\":");
    EXPECT_NE(at, std::string::npos) << key << " missing in " << line;
    return at == std::string::npos ? -1 : std::atoll(line.c_str() + at + key.size() + 3);
}

static std::string only_line_of(const std::string& path) {
    std::ifstream in(path);
    std::string line, extra;
    EXPECT_TRUE(std::getline(in, line));
    EXPECT_FALSE(std::getline(in, extra)) << extra;
    std::remove(path.c_str());
    return line;
}

TEST(RequestTrace, PrefillEndsAtTheFirstTokenAndDecodeIsTheRest) {
    const std::string path = ::testing::TempDir() + "qwenium_trace_split.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_looping_decoder(s);
    s.set_prefill([](int, const std::vector<int32_t>&, int) {
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        return looped_token(0);
    });
    s.set_batched_decode([](const std::vector<int32_t>& t, const std::vector<int>&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        return std::vector<int>(t.size(), looped_token(1));
    });
    auto r = endless_request();
    r->max_tokens = 6;                       // the first token and five steps
    testing::internal::CaptureStdout();
    ASSERT_TRUE(s.submit(r));
    std::thread loop([&s] { s.run(); });
    drain(r);
    s.stop();
    loop.join();
    testing::internal::GetCapturedStdout();
    const std::string line = only_line_of(path);
    const long long prefill = trace_number(line, "prefill_ms"), decode = trace_number(line, "decode_ms"),
                    total = trace_number(line, "total_ms");
    EXPECT_GE(prefill, 60);
    EXPECT_GE(decode, 150);
    EXPECT_LE(prefill + decode, total + 1) << line;   // two truncations to ms
    EXPECT_LT(prefill, total - 140) << line;          // no decode time in it
    EXPECT_EQ(trace_number(line, "undrafted_steps"), 5);
    EXPECT_EQ(trace_number(line, "drafted_steps"), 0);
}

TEST(RequestTrace, EachRequestCarriesItsOwnSpeculationCounts) {
    const std::string path = ::testing::TempDir() + "qwenium_trace_spec.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 1;
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_looping_decoder(s);
    s.set_batched_decode([](const std::vector<int32_t>& t, const std::vector<int>&) {
        return std::vector<int>(t.size(), looped_token(1));
    });
    // Passes: draft 4 accept 2, then no draft (the batched path), alternating.
    auto calls = std::make_shared<int>(0);
    s.set_copy_speculate([calls](int, const std::vector<int32_t>&, const std::vector<int32_t>&,
                                 const std::function<bool(int32_t)>& emit) {
        if ((*calls)++ % 2) return false;
        for (int i = 0; i < 3; ++i)
            if (!emit(looped_token(i))) break;
        return true;
    });
    s.set_draft_count([](int) { return InferenceServer::DraftCount{4, 2}; });
    auto r = endless_request();
    r->max_tokens = 12;   // 1 + 3 passes of 3 and 2 batched steps between them
    testing::internal::CaptureStdout();
    ASSERT_TRUE(s.submit(r));
    std::thread loop([&s] { s.run(); });
    drain(r);
    s.stop();
    loop.join();
    testing::internal::GetCapturedStdout();
    const std::string line = only_line_of(path);
    EXPECT_EQ(trace_number(line, "drafted_steps"), 3) << line;
    EXPECT_EQ(trace_number(line, "undrafted_steps"), 2);
    EXPECT_EQ(trace_number(line, "tokens_drafted"), 12);
    EXPECT_EQ(trace_number(line, "tokens_accepted"), 6);
    EXPECT_EQ(trace_number(line, "multi_slot_passes"), 0);
}

TEST(RequestTrace, DrafterCountsAppearOnlyWithADrafter) {
    qinf::request_trace::TraceLine t;
    t.route = "cold";
    t.drafter_steps = 2;
    t.drafter_drafted = 9;
    t.drafter_accepted = 4;
    const std::string off = qinf::request_trace::format_trace_line(t);
    EXPECT_EQ(off.find("drafter"), std::string::npos) << off;
    t.drafter = true;
    const std::string on = qinf::request_trace::format_trace_line(t);
    EXPECT_NE(on.find("\"multi_slot_passes\":0,\"drafter_steps\":2,\"drafter_drafted\":9,"
                      "\"drafter_accepted\":4,"), std::string::npos) << on;
}

TEST(RequestTrace, ASharedPassCountsForEverySlotInIt) {
    const std::string path = ::testing::TempDir() + "qwenium_trace_shared.jsonl";
    std::remove(path.c_str());
    InferenceServer::Config c;
    c.max_slots = 2;
    c.request_trace_path = path;
    InferenceServer s(c);
    wire_looping_decoder(s);
    s.set_copy_speculate([](int, const std::vector<int32_t>&, const std::vector<int32_t>&,
                            const std::function<bool(int32_t)>&) { return false; });
    s.set_copy_speculate_batch([](const std::vector<InferenceServer::CopySlot>& slots) {
        for (const auto& sl : slots)
            for (int i = 0; i < 3; ++i)
                if (!sl.emit(looped_token(i))) break;
        return true;
    }, 2);
    s.set_draft_count([](int slot) {   // slot 0 drafts, slot 1 only rides along
        return slot == 0 ? InferenceServer::DraftCount{5, 2} : InferenceServer::DraftCount{};
    });
    auto a = endless_request(), b = endless_request();
    a->max_tokens = b->max_tokens = 7;   // the first token and two passes
    testing::internal::CaptureStdout();
    ASSERT_TRUE(s.submit(a));
    ASSERT_TRUE(s.submit(b));
    std::thread loop([&s] { s.run(); });
    drain(a);
    drain(b);
    s.stop();
    loop.join();
    testing::internal::GetCapturedStdout();
    std::ifstream in(path);
    int lines = 0;
    for (std::string line; std::getline(in, line); ++lines) {
        const bool drafts = trace_number(line, "slot") == 0;
        EXPECT_EQ(trace_number(line, "multi_slot_passes"), 2) << line;
        EXPECT_EQ(trace_number(line, "drafted_steps"), drafts ? 2 : 0);
        EXPECT_EQ(trace_number(line, "undrafted_steps"), drafts ? 0 : 2);
        EXPECT_EQ(trace_number(line, "tokens_drafted"), drafts ? 10 : 0);
        EXPECT_EQ(trace_number(line, "tokens_accepted"), drafts ? 4 : 0);
    }
    EXPECT_EQ(lines, 2);
    std::remove(path.c_str());
}

TEST(PrefillInterleave, TheCheckpointSetIsCommittedWhenTheJobEnds) {
    // The same scenario as SlotCheckpoints.ARequestThatDivergesMidPrompt..., with
    // the prefills run as jobs: B rewinds to the 16384 state A's job saved.
    InferenceServer::Config c = ckpt_config(8);
    InferenceServer s(c);
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    Timeline tl;
    s.set_prefill_interleave(
        [&e, &tl](int slot, const std::vector<int32_t>& t, int start, size_t, const std::vector<size_t>& cuts) {
            e.prefills.push_back({slot, t.size(), start, 0, cuts});
            e.pos[slot] = start + static_cast<int>(t.size());
            return std::unique_ptr<qinf::PrefillJob>(new FakeJob(&tl, slot, t.size(), nullptr, cuts));
        });
    e.prompts["A"] = long_prompt(10);
    e.prompts["B"] = concat(long_prompt(10, 20000), seq_from(900000, 1000));
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    serve_one(s, "A");
    serve_one(s, "B");
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();
    ASSERT_EQ(e.prefills.size(), 2u);
    EXPECT_EQ(e.prefills[0].cuts, (std::vector<size_t>{3000, 16384, 32768, 39996}));
    ASSERT_EQ(e.rewinds.size(), 1u);
    EXPECT_EQ(e.rewinds[0].pos, 16384u);
    EXPECT_EQ(e.prefills[1].start, 16384);
    EXPECT_EQ(e.prefills[1].cuts, (std::vector<size_t>{20996}));
    EXPECT_EQ(e.drops, (std::vector<std::pair<int, size_t>>{{0, 32768}, {0, 39996}}));
    EXPECT_NE(out.find("HIT slot=0: reused 16384 tokens (rewound to its periodic checkpoint)"),
              std::string::npos) << out;
}

// ── The request timeout charges the steps a request takes part in ───────────
// (2026-12-13: two 60-80 K prefills starved two decoding requests past 300 s.)

namespace {

InferenceServer::Config charged_config(std::atomic<long long>& awake_ns) {
    auto c = interleave_config();
    c.request_timeout = std::chrono::seconds(5);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    return c;
}

// The interleave engine with a decode step that costs `ns` of awake time.
void wire_timed_decode(InferenceServer& s, InterleaveEngine& e,
                       std::atomic<long long>& awake_ns, long long ns) {
    wire_interleave_engine(s, e);
    s.set_batched_decode([&e, &awake_ns, ns](const std::vector<int32_t>& t, const std::vector<int>&) {
        awake_ns += ns;
        std::vector<int> out(t.size());
        for (auto& o : out) o = aperiodic_token(e.n.fetch_add(1));
        return out;
    });
}

void run_to_end(InferenceServer& s, std::vector<std::shared_ptr<qinf::InferenceRequest>> rs) {
    for (auto& r : rs) ASSERT_TRUE(s.submit(r));
    std::thread loop([&s] { s.run(); });
    for (auto& r : rs) drain(r);
    s.stop();
    loop.join();
}

}  // namespace

TEST(ChargedTimeout, ADecodeStarvedByAnotherSlotsPrefillIsNotTimedOut) {
    std::atomic<long long> awake_ns{0};
    InferenceServer s(charged_config(awake_ns));
    InterleaveEngine e;
    wire_timed_decode(s, e, awake_ns, 100'000'000);               // 0.1 s per decode step
    e.prompts["S"] = seq_from(10, 100);
    e.prompts["L"] = seq_from(1000, 40000);
    e.hooks[1] = [&awake_ns](size_t) { awake_ns += 2'000'000'000LL; };   // L: 2 s per chunk
    auto small = prompt_request("S", 30);
    auto large = prompt_request("L", 8);
    testing::internal::CaptureStdout();
    run_to_end(s, {small, large});
    const std::string out = testing::internal::GetCapturedStdout();

    // S lived through 6 s of L's chunks on a 5 s limit and ran to its end; L,
    // whose own chunks passed the limit, did not.
    EXPECT_EQ(small->finish_reason, "length") << out;
    EXPECT_EQ(small->completion_tokens, 30);
    EXPECT_EQ(large->finish_reason, "timeout") << out;
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
    EXPECT_GT(awake_ns.load(), 8'000'000'000LL);
    EXPECT_NE(out.find(" charged="), std::string::npos) << out;
    EXPECT_NE(out.find(" awake="), std::string::npos) << out;
}

TEST(ChargedTimeout, OwnPrefillChunksAndOwnDecodeStepsAddUp) {
    std::atomic<long long> awake_ns{0};
    InferenceServer s(charged_config(awake_ns));
    InterleaveEngine e;
    wire_timed_decode(s, e, awake_ns, 1'000'000'000);             // 1 s per decode step
    e.prompts["L"] = seq_from(10, 4000);                          // 2 chunks
    e.hooks[0] = [&awake_ns](size_t) { awake_ns += 2'000'000'000LL; };
    auto r = prompt_request("L", 100);
    run_to_end(s, {r});

    // 4 s of chunks, then the second decode step is the sixth second.
    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_EQ(r->completion_tokens, 2);
    EXPECT_EQ(r->charged, std::chrono::seconds(6));
}

TEST(ChargedTimeout, AMonolithicPrefillIsCharged) {
    std::atomic<long long> awake_ns{0};
    auto c = charged_config(awake_ns);
    c.prefill_interleave = false;
    InferenceServer s(c);
    InterleaveEngine e;
    wire_timed_decode(s, e, awake_ns, 0);
    s.set_prefill([&awake_ns](int, const std::vector<int32_t>&, int) {
        awake_ns += 6'000'000'000LL;
        return 7;
    });
    e.prompts["L"] = seq_from(10, 100);
    auto r = prompt_request("L", 100);
    run_to_end(s, {r});

    EXPECT_EQ(r->finish_reason, "timeout");
    EXPECT_EQ(r->completion_tokens, 1);   // the prefill's own token
}

TEST(ChargedTimeout, EachSlotOfABatchIsChargedTheWholeStep) {
    std::atomic<long long> awake_ns{0};
    auto c = charged_config(awake_ns);
    c.prefill_interleave = false;   // both slots decode from the first step
    InferenceServer s(c);
    InterleaveEngine e;
    wire_timed_decode(s, e, awake_ns, 1'000'000'000);
    e.prompts["A"] = seq_from(10, 100);
    e.prompts["B"] = seq_from(1000, 100);
    auto a = prompt_request("A", 100);
    auto b = prompt_request("B", 100);
    run_to_end(s, {a, b});

    EXPECT_EQ(a->finish_reason, "timeout");
    EXPECT_EQ(b->finish_reason, "timeout");
    // Not 5 s shared between them: each had its own 5 s of steps.
    EXPECT_LE(awake_ns.load(), 8'000'000'000LL);
}

TEST(ChargedTimeout, WaitingInTheQueueIsFree) {
    std::atomic<long long> awake_ns{0};
    auto c = charged_config(awake_ns);
    c.max_slots = 1;
    InferenceServer s(c);
    InterleaveEngine e;
    wire_timed_decode(s, e, awake_ns, 1'000'000'000);
    e.prompts["A"] = seq_from(10, 100);
    e.prompts["B"] = seq_from(1000, 100);
    auto a = prompt_request("A", 5);   // 4 decode steps
    auto b = prompt_request("B", 5);
    run_to_end(s, {a, b});

    EXPECT_EQ(a->finish_reason, "length");
    EXPECT_EQ(b->finish_reason, "length");
    EXPECT_EQ(b->charged, std::chrono::seconds(4));
}

// ── A cancelled or timed-out prefill keeps what its chunks fed ──────────────
// (2026-12-13: the client resends nearly the same prompt; it should prefill
// only the rest.) The fake's KV position advances with each chunk, as the
// engine's does.

namespace {

struct KeepEngine {
    CkptEngine e;
    Timeline tl;
    std::function<void(int slot, size_t chunk)> on_chunk;
};

void wire_keep_engine(InferenceServer& s, KeepEngine& k, bool advance_position = true) {
    wire_ckpt_engine(s, k.e, false);
    s.set_prefill_interleave(
        [&k, advance_position](int slot, const std::vector<int32_t>& t, int start, size_t base,
                               const std::vector<size_t>& cuts) {
            k.e.prefills.push_back({slot, t.size(), start, base, cuts});
            const size_t n = t.size();
            return std::unique_ptr<qinf::PrefillJob>(new FakeJob(
                &k.tl, slot, n,
                [&k, slot, start, n, advance_position](size_t chunk) {
                    if (advance_position)
                        k.e.pos[slot] = start + static_cast<int>(std::min(n, chunk * 2048));
                    if (k.on_chunk) k.on_chunk(slot, chunk);
                },
                cuts, base));
        });
}

// Prompt A (40000 tokens, system end 3000, periodic 16384 / 32768) is served
// and stopped at chunk `at` by `stop`; then `then` is served.
struct KeptRun {
    std::shared_ptr<qinf::InferenceRequest> first, second;
    std::string out;
};

KeptRun stop_then_resend(InferenceServer& s, KeepEngine& k, const std::string& then, size_t at,
                         const std::function<void(qinf::InferenceRequest&)>& stop) {
    KeptRun r;
    k.e.prompts["A"] = long_prompt(10);
    r.first = prompt_request("A", 1);
    k.on_chunk = [&r, &stop, at](int, size_t chunk) {
        if (chunk == at && r.first->token_queue && !r.second) stop(*r.first);
    };
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    EXPECT_TRUE(s.submit(r.first));
    drain(r.first);
    r.second = prompt_request(then, 1);
    EXPECT_TRUE(s.submit(r.second));
    drain(r.second);
    s.stop();
    loop.join();
    r.out = testing::internal::GetCapturedStdout();
    return r;
}

void cancel_it(qinf::InferenceRequest& r) { r.cancelled = true; }

}  // namespace

TEST(KeptPrefill, AResendPrefillsOnlyWhatTheCancelledOneHadNotFed) {
    InferenceServer s(ckpt_config(8));
    KeepEngine k;
    wire_keep_engine(s, k);
    k.e.prompts["A2"] = long_prompt(10);          // the same prompt again
    const KeptRun r = stop_then_resend(s, k, "A2", 10, cancel_it);

    EXPECT_EQ(r.first->finish_reason, "cancelled");
    EXPECT_NE(r.out.find("KEPT slot=0: 20480 of 40000 prompt tokens after a cancelled prefill"),
              std::string::npos) << r.out;
    ASSERT_EQ(k.e.prefills.size(), 2u);
    EXPECT_EQ(k.e.prefills[1].start, 20480);
    EXPECT_EQ(k.e.prefills[1].n, 40000u - 20480u);
    // 3000 and 16384 were saved by the stopped job; only what lies ahead is new.
    EXPECT_EQ(k.e.prefills[1].cuts, (std::vector<size_t>{32768, 39996}));
    EXPECT_TRUE(k.e.rewinds.empty());
    EXPECT_EQ(r.second->finish_reason, "length");
    EXPECT_EQ(s.stats().requests_cancelled.load(), 1u);
    EXPECT_EQ(s.stats().requests_completed.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 0u);
}

TEST(KeptPrefill, ACheckpointInsideTheKeptPartServesAResendThatDiverges) {
    InferenceServer s(ckpt_config(8));
    KeepEngine k;
    wire_keep_engine(s, k);
    k.e.prompts["B"] = concat(long_prompt(10, 18000), seq_from(900000, 1000));
    const KeptRun r = stop_then_resend(s, k, "B", 10, cancel_it);

    ASSERT_EQ(k.e.rewinds.size(), 1u) << r.out;
    EXPECT_EQ(k.e.rewinds[0].pos, 16384u);        // the periodic one the stopped job saved
    ASSERT_EQ(k.e.prefills.size(), 2u);
    EXPECT_EQ(k.e.prefills[1].start, 16384);
    EXPECT_EQ(r.second->finish_reason, "length");
}

TEST(KeptPrefill, ATimedOutPrefillIsKeptToo) {
    std::atomic<long long> awake_ns{0};
    auto c = ckpt_config(8);
    c.request_timeout = std::chrono::seconds(5);
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    InferenceServer s(c);
    KeepEngine k;
    wire_keep_engine(s, k);
    k.e.prompts["A2"] = long_prompt(10);
    k.e.prompts["A"] = long_prompt(10);
    auto first = prompt_request("A", 1);
    k.on_chunk = [&awake_ns, &first](int, size_t) {
        if (first->finish_reason.empty()) awake_ns += 2'000'000'000LL;   // 2 s a chunk
    };
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    ASSERT_TRUE(s.submit(first));
    drain(first);
    auto second = prompt_request("A2", 1);
    ASSERT_TRUE(s.submit(second));
    drain(second);
    s.stop();
    loop.join();
    const std::string out = testing::internal::GetCapturedStdout();

    EXPECT_EQ(first->finish_reason, "timeout");
    ASSERT_EQ(k.e.prefills.size(), 2u) << out;
    EXPECT_EQ(k.e.prefills[1].start, 6144);       // three chunks
    EXPECT_EQ(s.stats().requests_timed_out.load(), 1u);
}

TEST(KeptPrefill, AnEngineFailureStillClearsAndTheResendIsCold) {
    InferenceServer s(ckpt_config(8));
    KeepEngine k;
    wire_keep_engine(s, k);
    k.e.prompts["A2"] = long_prompt(10);
    const KeptRun r = stop_then_resend(s, k, "A2", 10, [](qinf::InferenceRequest&) {
        throw std::runtime_error("slot 0: compute failed");
    });

    EXPECT_EQ(r.first->finish_reason, "error");
    EXPECT_EQ(r.out.find("KEPT"), std::string::npos) << r.out;
    ASSERT_EQ(k.e.prefills.size(), 2u);
    EXPECT_EQ(k.e.prefills[1].start, 0);
    EXPECT_EQ(k.e.prefills[1].n, 40000u);
}

TEST(KeptPrefill, AKvPositionThatDisagreesClearsTheSlot) {
    InferenceServer s(ckpt_config(8));
    KeepEngine k;
    wire_keep_engine(s, k, /*advance_position=*/false);
    k.e.prompts["A2"] = long_prompt(10);
    testing::internal::CaptureStderr();
    const KeptRun r = stop_then_resend(s, k, "A2", 10, cancel_it);
    const std::string err = testing::internal::GetCapturedStderr();

    EXPECT_NE(err.find("slot 0: kept prefill: KV position expected 20480, actual 0; slot cleared"),
              std::string::npos) << err;
    ASSERT_EQ(k.e.prefills.size(), 2u);
    EXPECT_EQ(k.e.prefills[1].start, 0);
    EXPECT_EQ(r.second->finish_reason, "length");
}

// ── Conversation store (--conv-store): when the server saves a node and when it
// restores one. The store is the real one on a temporary directory; the engine
// side is a fake whose "rows" name the positions they cover.

namespace {

struct ConvFake {
    struct Capture { int slot; size_t begin, end; };
    struct Load { int slot; size_t begin, n; bool state; };
    std::vector<Capture> captures;
    std::vector<Load> loads;
    std::string dir;
    std::shared_ptr<qinf::session::ConvStore> store;
    int fail_loads = 0;

    static uint8_t state_byte(size_t end) { return static_cast<uint8_t>(end % 251); }

    ConvFake() {
        static std::atomic<int> serial{0};
        dir = testing::TempDir() + "conv_server_" + std::to_string(::getpid()) + "_" +
              std::to_string(serial++);
        std::filesystem::remove_all(dir);
        qinf::session::ConvStore::Options o;
        o.dir = dir;
        store = std::make_shared<qinf::session::ConvStore>(o);
    }
    ~ConvFake() {
        store->drain();   // the server (destroyed after this) still holds it
        store.reset();
        std::filesystem::remove_all(dir);
    }
    void wire(InferenceServer& s, std::vector<int>& pos) {
        s.set_conv_store(
            store,
            [this, &pos](int slot, size_t begin, size_t end) {
                captures.push_back({slot, begin, end});
                EXPECT_EQ(pos[slot], static_cast<int>(end)) << "the slot's state is not that of " << end;
                InferenceServer::ConvPieces p;
                p.rows.assign(end - begin, 1);
                p.state.assign(8, state_byte(end));   // which state was copied
                return p;
            },
            [this, &pos](int slot, size_t begin, const Tokens& t, const std::vector<uint8_t>& rows,
                         const std::vector<uint8_t>* state) {
                if (fail_loads > 0) {
                    --fail_loads;
                    throw qinf::session::ConvStoreError("conv store: fake: rows expected, actual none");
                }
                loads.push_back({slot, begin, t.size(), state != nullptr});
                EXPECT_EQ(rows.size(), t.size());
                if (state) pos[slot] = static_cast<int>(begin + t.size());
            });
    }
};

InferenceServer::Config conv_config() {
    InferenceServer::Config c = ckpt_config(8);
    c.max_slots = 1;   // every other request evicts
    c.conv_store_hold_tokens = 0;   // every node is written at once (HeldNode tests: below)
    return c;
}

// The slot is released (and its node queued) after the reply is complete.
void settle(InferenceServer& s, ConvFake& f) {
    while (s.stats().active_slots.load() != 0) std::this_thread::yield();
    f.store->drain();
}

void serve_all(InferenceServer& s, const std::vector<std::shared_ptr<qinf::InferenceRequest>>& reqs,
               ConvFake& f) {
    std::thread loop([&s] { s.run(); });
    for (const auto& r : reqs) {
        EXPECT_TRUE(s.submit(r));
        drain(r);
        settle(s, f);
    }
    s.stop();
    loop.join();
    f.store->drain();
}

std::vector<size_t> ends_of(const ConvFake& f) {
    std::vector<size_t> out;
    for (const auto& c : f.captures) out.push_back(c.end);
    return out;
}

}  // namespace

TEST(ConvStoreServer, AColdPrefillSavesStorePointsAndTheEndAsAChain) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10);
    serve_all(s, {prompt_request("A", 1)}, f);

    std::vector<size_t> want;
    for (size_t at = 4096; at <= 36864; at += 4096) want.push_back(at);
    want.push_back(40000);
    EXPECT_EQ(ends_of(f), want);
    size_t prev = 0;
    for (const auto& c : f.captures) {
        EXPECT_EQ(c.begin, prev);   // each node starts where the last one ended
        prev = c.end;
    }
    EXPECT_EQ(f.store->stats().nodes, want.size());
}

TEST(ConvStoreServer, AnEvictedConversationIsRestoredAndOnlyTheSuffixPrefilled) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10);
    k.e.prompts["B"] = long_prompt(500000, 5000);
    k.e.prompts["A2"] = concat(long_prompt(10), seq_from(900000, 100));
    testing::internal::CaptureStdout();
    serve_all(s, {prompt_request("A", 1), prompt_request("B", 1), prompt_request("A2", 1)}, f);
    const std::string out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("[conv-store] RESTORE slot=0: 40000 tokens from 10 nodes"), std::string::npos) << out;
    ASSERT_EQ(f.loads.size(), 10u);
    for (size_t i = 0; i < f.loads.size(); ++i) EXPECT_EQ(f.loads[i].state, i + 1 == f.loads.size());
    ASSERT_FALSE(k.e.prefills.empty());
    EXPECT_EQ(k.e.prefills.back().start, 40000);
    EXPECT_EQ(k.e.prefills.back().n, 100u);
    EXPECT_EQ(s.stats().conv_restores.load(), 1u);
    EXPECT_EQ(s.stats().conv_restored_tokens.load(), 40000u);
    EXPECT_EQ(s.stats().requests_completed.load(), 3u);
}

TEST(ConvStoreServer, AWarmSlotThatReachesAsFarIsNotOverwrittenFromDisk) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10);
    k.e.prompts["A2"] = concat(long_prompt(10), seq_from(900000, 100));
    serve_all(s, {prompt_request("A", 1), prompt_request("A2", 1)}, f);

    EXPECT_TRUE(f.loads.empty());
    EXPECT_EQ(s.stats().conv_restores.load(), 0u);
    EXPECT_EQ(k.e.prefills.back().start, 40000);
    // The second turn adds only its own node.
    EXPECT_EQ(ends_of(f).back(), 40100u);
    EXPECT_EQ(f.captures.back().begin, 40000u);
}

TEST(ConvStoreServer, ANodeThatCannotBeReadIsDroppedAndTheRequestPrefilledCold) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10);
    k.e.prompts["B"] = long_prompt(500000, 5000);
    k.e.prompts["A2"] = concat(long_prompt(10), seq_from(900000, 100));
    std::thread loop([&s] { s.run(); });
    for (const char* key : {"A", "B"}) {
        auto r = prompt_request(key, 1);
        ASSERT_TRUE(s.submit(r));
        drain(r);
        settle(s, f);
    }
    // Every node of A fails to load, one after the other, until none is left.
    f.fail_loads = 1;
    testing::internal::CaptureStderr();
    auto r = prompt_request("A2", 1);
    ASSERT_TRUE(s.submit(r));
    drain(r);
    s.stop();
    loop.join();
    const std::string err = testing::internal::GetCapturedStderr();

    EXPECT_EQ(r->finish_reason, "length");
    EXPECT_NE(err.find("dropped, prefilling instead"), std::string::npos) << err;
    EXPECT_EQ(s.stats().conv_load_errors.load(), 1u);
    EXPECT_EQ(s.stats().requests_failed.load(), 0u);
    // The first node was the damaged one: it and all its descendants are gone,
    // so the request was cold.
    EXPECT_TRUE(f.loads.empty());
    EXPECT_EQ(f.store->stats().dropped, 10u);
    EXPECT_EQ(k.e.prefills.back().start, 0);
    EXPECT_EQ(k.e.prefills.back().n, 40100u);
}

TEST(ConvStoreServer, TheReplyNodeEndsWhereTheKvDoes) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10, 3000);
    serve_all(s, {prompt_request("A", 5)}, f);
    // 5 tokens generated, the last never fed back: 3004 rows.
    EXPECT_EQ(ends_of(f).back(), 3004u);
}

TEST(ConvStoreServer, AMonolithicPrefillRestoresBeforeItsSuffix) {
    auto c = conv_config();
    c.prefill_interleave = false;
    InferenceServer s(c);
    CkptEngine e;
    wire_ckpt_engine(s, e, false);
    ConvFake f;
    f.wire(s, e.pos);
    e.prompts["A"] = long_prompt(10, 8000);
    e.prompts["B"] = long_prompt(500000, 5000);
    e.prompts["A2"] = concat(long_prompt(10, 8000), seq_from(900000, 100));
    serve_all(s, {prompt_request("A", 1), prompt_request("B", 1), prompt_request("A2", 1)}, f);

    EXPECT_EQ(s.stats().conv_restores.load(), 1u);
    EXPECT_EQ(e.prefills.back().start, 8000);
    EXPECT_EQ(e.prefills.back().n, 100u);
}

// A save that no restore could use, or that adds a few tokens over the chain's
// last node without ending a request, is not made.
TEST(ConvStoreServer, TheOpeningEndIsANodeAndTheLastMessageStartIsNot) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    // The opening ends at 6144 and the last message starts at 22528, both on the
    // fake engine's 2048 steps, off its 4096 store grid.
    Tokens t = seq_from(10, 30000);
    for (size_t i : {2999u, 6143u, 22527u, 26000u}) t[i] = kCkptStop;
    k.e.prompts["A"] = t;
    serve_all(s, {prompt_request("A", 1)}, f);
    const auto ends = ends_of(f);
    EXPECT_NE(std::find(ends.begin(), ends.end(), 6144u), ends.end());    // the shared opening
    EXPECT_EQ(std::find(ends.begin(), ends.end(), 22528u), ends.end());   // RAM only
}

TEST(ConvStoreServer, ANodeShorterThanTheRestoreMinimumIsNotSaved) {
    InferenceServer s(conv_config());
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10, 1000);
    serve_all(s, {prompt_request("A", 3)}, f);
    EXPECT_TRUE(f.captures.empty());
    EXPECT_EQ(f.store->stats().nodes, 0u);
    EXPECT_GE(s.stats().conv_skipped_small.load(), 1u);
}

TEST(ConvStoreServer, ASaveThatAddsFewTokensWithoutEndingARequestWaitsForTheEnd) {
    auto c = conv_config();
    c.conv_store_min_new = 100000;   // every store point of the prefill is "a few tokens"
    InferenceServer s(c);
    KeepEngine k;
    wire_keep_engine(s, k);
    ConvFake f;
    f.wire(s, k.e.pos);
    k.e.prompts["A"] = long_prompt(10);
    serve_all(s, {prompt_request("A", 1)}, f);
    // The 9 grid points and the plan's saves are skipped; the request end covers
    // everything from 0.
    ASSERT_EQ(f.captures.size(), 1u);
    EXPECT_EQ(f.captures[0].begin, 0u);
    EXPECT_EQ(f.captures[0].end, 40000u);
    EXPECT_GE(s.stats().conv_skipped_small.load(), 9u);
}

// ── Held nodes (Config::conv_store_hold_tokens): a node that adds little over
// the last written one waits in RAM. What is checked is what reaches the disk:
// which ends, which tokens and the state copied at that end.

namespace {

InferenceServer::Config held_config(std::atomic<long long>& awake_ns) {
    InferenceServer::Config c = ckpt_config(8);
    c.max_slots = 1;   // defaults: hold under 4096 tokens, write after 30 s idle
    c.awake_clock = [&awake_ns] { return std::chrono::nanoseconds(awake_ns.load()); };
    return c;
}

// The ends of the nodes on disk for `stream`, root first.
std::vector<size_t> disk_ends(ConvFake& f, Tokens stream) {
    f.store->drain();
    stream.push_back(1);   // lookup leaves a token to prefill
    const auto chain = f.store->lookup(stream);
    f.store->unpin(chain);
    std::vector<size_t> out;
    for (const auto& n : chain) out.push_back(n.key.end);
    return out;
}

// The deepest node on disk for `stream` holds that stream and its state.
void expect_on_disk(ConvFake& f, const Tokens& stream) {
    f.store->drain();
    Tokens longer = stream;
    longer.push_back(1);
    const auto chain = f.store->lookup(longer);
    ASSERT_FALSE(chain.empty());
    Tokens got;
    for (const auto& n : chain) {
        const auto data = f.store->load(n, /*want_state=*/true);
        got.insert(got.end(), data.tokens.begin(), data.tokens.end());
        EXPECT_EQ(data.state, std::vector<uint8_t>(8, ConvFake::state_byte(n.key.end)));
    }
    f.store->unpin(chain);
    EXPECT_EQ(got, stream);
}

void serve_and_settle(InferenceServer& s, ConvFake& f, const std::string& key) {
    serve_one(s, key);
    settle(s, f);
}

struct HeldRig {
    std::atomic<long long> awake_ns{0};
    InferenceServer s;
    KeepEngine k;
    ConvFake f;
    std::thread loop;
    explicit HeldRig(size_t hold_tokens = 4096)
        : s([&] {
              auto c = held_config(awake_ns);
              c.conv_store_hold_tokens = hold_tokens;
              return c;
          }()) {
        wire_keep_engine(s, k);
        f.wire(s, k.e.pos);
    }
    void start() { loop = std::thread([this] { s.run(); }); }
    void stop() {
        s.stop();
        loop.join();
        f.store->drain();
    }
    uint64_t written() {
        f.store->drain();
        return f.store->stats().written;
    }
    // Several turns of the run loop's 100 ms idle wait.
    static void ticks() { std::this_thread::sleep_for(std::chrono::milliseconds(350)); }
};

constexpr long long kSecond = 1'000'000'000LL;

}  // namespace

TEST(ConvStoreHeld, AShortNodeIsHeldAndWrittenOnceAfterItsSlotWasIdle) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.awake_ns = 29 * kSecond;
    HeldRig::ticks();
    EXPECT_EQ(r.written(), 0u);
    testing::internal::CaptureStdout();
    r.awake_ns = 30 * kSecond;   // nothing else wakes the server
    for (int i = 0; i < 100 && r.written() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    r.awake_ns = 3600 * kSecond;
    HeldRig::ticks();            // nothing is held: nothing more is written
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_EQ(r.written(), 1u);
    EXPECT_NE(out.find("[conv-store] SAVE slot=0: [0, 3000)"), std::string::npos) << out;
    EXPECT_NE(out.find("held until idle"), std::string::npos) << out;
    expect_on_disk(r.f, r.k.e.prompts["A"]);
    r.stop();
    EXPECT_EQ(r.written(), 1u);
}

TEST(ConvStoreHeld, ANodeThatAddsEnoughTokensIsWrittenAtOnce) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 8192);   // the 4096 grid point and the end
    r.start();
    serve_and_settle(r.s, r.f, "A");
    EXPECT_EQ(disk_ends(r.f, r.k.e.prompts["A"]), (std::vector<size_t>{4096, 8192}));
    r.stop();
    EXPECT_EQ(r.written(), 2u);
}

TEST(ConvStoreHeld, TheNextTurnReplacesTheHeldNodeAndShutdownWritesIt) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 100));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    serve_and_settle(r.s, r.f, "A2");
    EXPECT_EQ(r.written(), 0u);
    r.stop();
    EXPECT_EQ(r.written(), 1u);   // no node at 3000: the one at 3100 covers it
    EXPECT_EQ(disk_ends(r.f, r.k.e.prompts["A2"]), std::vector<size_t>{3100});
    expect_on_disk(r.f, r.k.e.prompts["A2"]);
}

TEST(ConvStoreHeld, AnotherConversationTakingTheSlotWritesTheHeldNode) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["B"] = long_prompt(500000, 1000);   // too short for a node of its own
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 100));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    serve_and_settle(r.s, r.f, "B");
    EXPECT_EQ(r.written(), 1u);
    expect_on_disk(r.f, r.k.e.prompts["A"]);
    serve_and_settle(r.s, r.f, "A2");   // and it restores
    EXPECT_EQ(r.s.stats().conv_restores.load(), 1u);
    EXPECT_EQ(r.s.stats().conv_restored_tokens.load(), 3000u);
    EXPECT_EQ(r.k.e.prefills.back().start, 3000);
    r.stop();
}

TEST(ConvStoreHeld, ARewindBelowTheHeldNodeWritesIt) {
    HeldRig r;
    const Tokens a = long_prompt(10, 3500);
    r.k.e.prompts["A"] = a;
    Tokens a2(a.begin(), a.begin() + 3497);   // past the prompt-end checkpoint at 3496
    r.k.e.prompts["A2"] = concat(a2, seq_from(900000, 100));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    EXPECT_EQ(r.written(), 0u);
    serve_and_settle(r.s, r.f, "A2");
    ASSERT_EQ(r.k.e.rewinds.size(), 1u);
    EXPECT_EQ(r.k.e.rewinds[0].pos, 3496u);
    EXPECT_EQ(r.written(), 1u);
    expect_on_disk(r.f, a);
    r.stop();
    EXPECT_EQ(r.written(), 2u);   // then the rewound stream's own node
    expect_on_disk(r.f, r.k.e.prompts["A2"]);
}

TEST(ConvStoreHeld, ARequestWithAnImageWritesTheHeldNode) {
    HeldRig r;
    r.s.set_multimodal_prefill([&r](int slot, const qinf::InferenceRequest&, int, Tokens& out) {
        out = seq_from(700000, 10);
        r.k.e.pos[slot] = 10;
        return 7;
    });
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.start();
    serve_and_settle(r.s, r.f, "A");
    auto img = prompt_request("A", 1);
    img->image_bytes = {{1}};
    ASSERT_TRUE(r.s.submit(img));
    drain(img);
    settle(r.s, r.f);
    EXPECT_EQ(r.written(), 1u);
    expect_on_disk(r.f, r.k.e.prompts["A"]);
    r.stop();
}

TEST(ConvStoreHeld, ATurnLongerThanTheIdleTimeDoesNotWriteTheStreamItExtends) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 3000));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.k.on_chunk = [&r](int, size_t) { r.awake_ns += 60 * kSecond; };
    serve_and_settle(r.s, r.f, "A2");
    r.stop();
    EXPECT_EQ(r.written(), 1u);
    EXPECT_EQ(disk_ends(r.f, r.k.e.prompts["A2"]), std::vector<size_t>{6000});
}

TEST(ConvStoreHeld, ATurnThatFailsAndClearsTheSlotKeepsTheHeldNode) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 3000));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.k.on_chunk = [](int, size_t) { throw std::runtime_error("slot 0: compute failed"); };
    serve_and_settle(r.s, r.f, "A2");
    EXPECT_EQ(r.s.stats().requests_failed.load(), 1u);
    r.stop();
    EXPECT_EQ(r.written(), 1u);
    expect_on_disk(r.f, r.k.e.prompts["A"]);
}

// SIGTERM with a request in flight: the node of the turn before it is written,
// though the slot's state has moved past it.
TEST(ConvStoreHeld, ShutdownDuringTheNextTurnWritesTheHeldNode) {
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 5000));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.k.on_chunk = [&r](int, size_t) { r.s.stop(); };
    auto second = prompt_request("A2", 1);
    ASSERT_TRUE(r.s.submit(second));
    drain(second);
    r.loop.join();
    EXPECT_EQ(second->finish_reason, "error");
    EXPECT_EQ(r.written(), 1u);
    expect_on_disk(r.f, r.k.e.prompts["A"]);
}

// Other conversations of one client branch off at the system end and the
// opening end, so those are never held.
TEST(ConvStoreHeld, TheSystemEndAndTheOpeningEndAreWrittenAtOnce) {
    HeldRig r(/*hold_tokens=*/1u << 30);
    Tokens t = seq_from(10, 12000);
    t[4095] = kCkptStop;
    t[8191] = kCkptStop;
    r.k.e.prompts["A"] = t;
    r.start();
    serve_and_settle(r.s, r.f, "A");
    EXPECT_EQ(r.written(), 2u);
    EXPECT_EQ(disk_ends(r.f, t), (std::vector<size_t>{4096, 8192}));
    r.stop();
    EXPECT_EQ(disk_ends(r.f, t), (std::vector<size_t>{4096, 8192, 12000}));
    expect_on_disk(r.f, t);
}

// ── A failed server saves no state (engine/backend_latch.h) ─────────────────
// Once failure() is set nothing new is copied or written, and a held node is
// dropped: on Metal the failure shows one compute late, so the newest copy may
// come from the failed step (engine/graph_compute.h).

namespace {

void fail_compute(const char* site) {
    qinf::engine::require_compute_success(GGML_STATUS_FAILED, site);
}

}  // namespace

TEST(FailedServerStore, AFailedDecodeStepEmitsNothingAndTheHeldNodeIsDropped) {
    LatchReset reset;
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 100));
    std::atomic<bool> fail{false};
    r.s.set_batched_decode([&](const std::vector<int32_t>& t, const std::vector<int>& slots) {
        if (fail) fail_compute("decode_step");
        for (int slot : slots) r.k.e.pos[slot]++;
        return std::vector<int>(t.size(), aperiodic_token(r.k.e.n.fetch_add(1)));
    });
    r.start();
    serve_and_settle(r.s, r.f, "A");
    fail = true;
    auto second = prompt_request("A2", 8);
    ASSERT_TRUE(r.s.submit(second));
    int emitted = 0;
    while (second->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) ++emitted;
    EXPECT_EQ(emitted, 1);   // the prefill's token; none from the failed step
    EXPECT_EQ(second->finish_reason, "error");
    EXPECT_TRUE(r.s.failure().has_value());
    r.stop();
    EXPECT_EQ(ends_of(r.f), std::vector<size_t>{3000});
    EXPECT_EQ(r.written(), 0u);
}

TEST(FailedServerStore, AFailedPrefillStepEmitsNothingAndTheHeldNodeIsDropped) {
    LatchReset reset;
    HeldRig r;
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.k.e.prompts["A2"] = concat(long_prompt(10, 3000), seq_from(900000, 9000));
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.k.on_chunk = [](int, size_t) { fail_compute("run_prefill"); };
    auto second = prompt_request("A2", 8);
    ASSERT_TRUE(r.s.submit(second));
    EXPECT_EQ(second->token_queue->pop_blocking(), qinf::TokenQueue::QUEUE_END);
    EXPECT_EQ(second->finish_reason, "error");
    EXPECT_TRUE(r.s.failure().has_value());
    r.stop();
    EXPECT_EQ(ends_of(r.f), std::vector<size_t>{3000});
    EXPECT_EQ(r.written(), 0u);
}

// The request ends normally although the backend has failed.
TEST(FailedServerStore, ARequestEndingAfterTheFailureSavesNoNode) {
    LatchReset reset;
    HeldRig r(/*hold_tokens=*/0);
    r.k.e.prompts["A"] = long_prompt(10, 3000);
    r.s.set_is_stop_token([](int) {
        qinf::engine::note_backend_latched("test");
        return true;
    });
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.stop();
    EXPECT_TRUE(r.f.captures.empty());
    EXPECT_EQ(r.written(), 0u);
}

// The prefill's own store points, after the backend has failed.
TEST(FailedServerStore, APrefillStorePointAfterTheFailureSavesNoNode) {
    LatchReset reset;
    HeldRig r(/*hold_tokens=*/0);
    r.k.e.prompts["A"] = long_prompt(10, 20000);
    r.k.on_chunk = [](int, size_t) { qinf::engine::note_backend_latched("test"); };
    r.start();
    serve_and_settle(r.s, r.f, "A");
    r.stop();
    EXPECT_TRUE(r.f.captures.empty());
    EXPECT_EQ(r.written(), 0u);
}

// A prefill cancelled after the failure keeps and saves nothing.
TEST(FailedServerStore, AStoppedPrefillAfterTheFailureKeepsAndSavesNothing) {
    LatchReset reset;
    HeldRig r(/*hold_tokens=*/0);
    r.k.e.prompts["A"] = long_prompt(10, 20000);
    auto request = prompt_request("A", 1);
    r.k.on_chunk = [&](int, size_t chunk) {
        if (chunk != 1) return;
        qinf::engine::note_backend_latched("test");
        request->cancelled = true;
    };
    testing::internal::CaptureStdout();
    r.start();
    ASSERT_TRUE(r.s.submit(request));
    drain(request);
    settle(r.s, r.f);
    r.stop();
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_EQ(out.find("KEPT"), std::string::npos) << out;
    EXPECT_TRUE(r.f.captures.empty());
    EXPECT_EQ(r.written(), 0u);
}

// ── Fast compaction (--fast-compaction) ──────────────────────────────────────
// The scheduler side of a cold compaction request: which slot it takes, where
// the slot is cut, what is prefilled and what the client is told. The match
// rule itself is test_fast_compaction.cpp.

namespace {

namespace fc = qinf::compaction;

// Characters are tokens, except the special ones and the pieces of Qwen4's
// generation prompt, so "<|im_start|>assistant\n<think>" is 4 tokens as on the
// model. Like the real tokenizer, it makes a literal "<|im_start|>" in content
// the special token.
const std::vector<std::string> kPieces = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "assistant"};
constexpr int32_t kImStart = 1000, kImEnd = 1001;

Tokens toy_encode(const std::string& s) {
    Tokens out;
    for (size_t i = 0; i < s.size();) {
        size_t k = 0;
        while (k < kPieces.size() && s.compare(i, kPieces[k].size(), kPieces[k]) != 0) ++k;
        if (k < kPieces.size()) {
            out.push_back(kImStart + static_cast<int32_t>(k));
            i += kPieces[k].size();
        } else {
            out.push_back(static_cast<unsigned char>(s[i++]));
        }
    }
    return out;
}

std::string toy_decode(const int32_t* t, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        if (t[i] >= kImStart) s += kPieces.at(static_cast<size_t>(t[i] - kImStart));
        else s += static_cast<char>(t[i]);
    }
    return s;
}

struct ToyEngine {
    struct Prefill { int slot; Tokens tokens; int start; size_t base; };
    struct Rewind { int slot; size_t pos; };
    std::vector<int> pos = std::vector<int>(8, 0);
    std::vector<Prefill> prefills;
    std::vector<Rewind> rewinds;
    std::deque<Tokens> replies;              // one per request, ending in <|im_end|>
    std::vector<std::deque<int32_t>> saying = std::vector<std::deque<int32_t>>(8);

    int first(int slot) {
        saying[slot].assign(replies.front().begin(), replies.front().end());
        replies.pop_front();
        const int t = saying[slot].front();
        saying[slot].pop_front();
        return t;
    }
};

void wire_toy(InferenceServer& s, ToyEngine& e) {
    s.set_tokenize(toy_encode);
    s.set_raw_tokenize(toy_encode);
    s.set_detokenize([](int t) { return toy_decode(&t, 1); });
    s.set_turn_text(toy_decode, kImStart);
    s.set_prefill([&e](int slot, const Tokens& t, int start) {
        e.prefills.push_back({slot, t, start, 0});
        e.pos[slot] = start + static_cast<int>(t.size());
        return e.first(slot);
    });
    s.set_prompt_checkpoint(
        [&e](int slot, const Tokens& t, int start, size_t base, const std::vector<size_t>& cuts) {
            e.prefills.push_back({slot, t, start, base});
            e.pos[slot] = start + static_cast<int>(t.size());
            return InferenceServer::CheckpointedPrefill{e.first(slot), cuts};
        },
        [&e](int slot, int rows, size_t pos) {
            e.rewinds.push_back({slot, pos});
            e.pos[slot] = rows;
        },
        [](int, size_t) {});
    s.set_batched_decode([&e](const Tokens& t, const std::vector<int>& slots) {
        std::vector<int> out(t.size());
        for (size_t i = 0; i < t.size(); ++i) {
            e.pos[slots[i]]++;
            out[i] = e.saying[slots[i]].front();
            e.saying[slots[i]].pop_front();
        }
        return out;
    });
    s.set_is_stop_token([](int t) { return t == kImEnd; });
    s.set_get_cache_pos([&e](int slot) { return e.pos[slot]; });
    s.set_clear_slot([&e](int slot) { e.pos[slot] = 0; });
    s.set_slot_fork([&e](int, int dst, int rows, ForkFrom, size_t) { e.pos[dst] = rows; },
                    [](int, size_t) {}, /*kv_only=*/false);
}

std::string turn_of(const std::string& role, const std::string& content) {
    return "<|im_start|>" + role + "\n" + content + (role == "tool" ? "\n" : "") + "<|im_end|>\n";
}

const std::string kAgent = std::string(1500, 's');
const std::string kSnapshot = "<state_snapshot>done so far</state_snapshot>";
const std::string kInjected = "<system-reminder>" + std::string(400, 'r') + "</system-reminder>";
const std::string kAsk = "fix the parser please";
// A tool result that quotes the chat markers, as this repository's files do.
const std::string kResult = std::string(1200, 'x') + "<|im_start|>assistant\nquoted" + std::string(900, 'y');
const std::string kCompactPrompt = std::string(fc::kPromptOpening) + " is about to overflow. " +
                                   std::string(600, 'p');
const std::string kInstruction = kCompactPrompt + "\n\n" + std::string(fc::kNoTools) + std::string(fc::kDirective);
const std::string kGen = "<|im_start|>assistant\n<think>";

// The conversation as the agent's requests render it, up to the last tool result.
std::string live_history() {
    return turn_of("system", kAgent) + turn_of("user", "startup " + kSnapshot + " resume") +
           turn_of("assistant", "<think>\nhm\n</think>\n\nGot it.") + turn_of("user", kInjected + kAsk) +
           turn_of("assistant", "<think></think><tool_call>read</tool_call>") + turn_of("tool", kResult);
}

// The same history as the client's cold compaction request renders it.
std::string cold_history() {
    return turn_of("system", "Reasoning effort is set to off.") + turn_of("system", kCompactPrompt) +
           turn_of("user", "startup " + kSnapshot) + turn_of("assistant", "<think></think>Got it.") +
           turn_of("user", kAsk + kInjected) +
           turn_of("assistant", "<think></think><tool_call>read</tool_call>") + turn_of("tool", kResult);
}

std::shared_ptr<qinf::InferenceRequest> text_request(const std::string& prompt) {
    auto r = prompt_request(prompt, 100);
    r->skip_template = true;
    return r;
}

std::shared_ptr<qinf::InferenceRequest> cold_compaction(const std::string& extra = "") {
    auto r = text_request(cold_history() + extra + turn_of("user", std::string(fc::kDirective)) +
                          "<|im_start|>assistant\n<think></think>");
    r->max_tokens = 20000;
    r->compaction = fc::Kind::Cold;
    r->compaction_user_parts = {{kAsk, kInjected}};
    return r;
}

struct CompactionRun {
    std::string log, trace;
};

CompactionRun run_compaction(InferenceServer& s, const std::string& trace_path,
                             const std::vector<std::shared_ptr<qinf::InferenceRequest>>& reqs) {
    testing::internal::CaptureStdout();
    std::thread loop([&s] { s.run(); });
    for (const auto& r : reqs) {
        EXPECT_TRUE(s.submit(r));
        drain(r);
    }
    s.stop();
    loop.join();
    CompactionRun out;
    out.log = testing::internal::GetCapturedStdout();
    std::ifstream in(trace_path);
    for (std::string line; std::getline(in, line);) out.trace += line + "\n";
    return out;
}

InferenceServer::Config compaction_config(const std::string& trace_path) {
    std::remove(trace_path.c_str());
    InferenceServer::Config c = ckpt_config(8);
    c.request_trace_path = trace_path;
    return c;
}

const std::string kSummary = "\n<analysis>a</analysis><state_snapshot>s</state_snapshot>";

Tokens with_end(const std::string& s) {
    Tokens t = toy_encode(s);
    t.push_back(kImEnd);
    return t;
}

}  // namespace

TEST(FastCompaction, AColdRequestReadsOnlyTheInstructionFromTheSlotsPromptEnd) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_cold.jsonl";
    InferenceServer s(compaction_config(path));
    ToyEngine e;
    wire_toy(s, e);
    const std::string main = live_history() + kGen;
    e.replies = {with_end(""), with_end(kSummary)};
    const auto cold = cold_compaction();
    const CompactionRun run = run_compaction(s, path, {text_request(main), cold});

    const Tokens sent = toy_encode(cold->prompt);
    const size_t cut = toy_encode(live_history()).size();
    const Tokens tail = toy_encode("<|im_start|>user\n" + kInstruction + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    ASSERT_EQ(e.rewinds.size(), 1u) << run.log;
    EXPECT_EQ(e.rewinds[0].pos, cut);                   // the main prompt's end checkpoint
    ASSERT_EQ(e.prefills.size(), 2u);
    EXPECT_EQ(e.prefills[1].slot, e.prefills[0].slot);
    EXPECT_EQ(e.prefills[1].start, static_cast<int>(cut));
    EXPECT_EQ(e.prefills[1].tokens, tail);              // nothing else is read
    EXPECT_EQ(cold->prompt_tokens, static_cast<int>(sent.size()));   // as the client sent it
    EXPECT_EQ(cold->output_text, kSummary);
    EXPECT_NE(run.trace.find("\"route\":\"compaction-warm\",\"finish\":\"stop\""), std::string::npos) << run.trace;
    EXPECT_NE(run.trace.find("\"prompt\":" + std::to_string(cut + tail.size()) + ",\"reused\":" + std::to_string(cut)),
              std::string::npos) << run.trace;
    EXPECT_NE(run.log.find("resumes at its prompt-end checkpoint, " + std::to_string(cut) +
                           " (0 tokens before the cut), reads " + std::to_string(tail.size())),
              std::string::npos) << run.log;
    // The log carries counts, never text.
    for (const std::string& text : {kAsk, std::string("state_snapshot"), std::string(40, 'x'), std::string(40, 'p')})
        EXPECT_EQ(run.log.find(text), std::string::npos) << text;
}

TEST(FastCompaction, ARequestThatIncludesTheLastReplyIsAppendedToTheSlot) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_reply.jsonl";
    InferenceServer s(compaction_config(path));
    ToyEngine e;
    wire_toy(s, e);
    const std::string main = live_history() + kGen;
    const std::string reply = "\nthought\n</think>\n\nDone.";
    e.replies = {with_end(reply), with_end(kSummary)};
    const auto cold = cold_compaction(turn_of("assistant", "<think></think>Done."));
    const CompactionRun run = run_compaction(s, path, {text_request(main), cold});

    const size_t held = toy_encode(main + reply).size();   // the stop token was never fed
    EXPECT_TRUE(e.rewinds.empty()) << run.log;
    ASSERT_EQ(e.prefills.size(), 2u);
    EXPECT_EQ(e.prefills[1].start, static_cast<int>(held));
    EXPECT_EQ(e.prefills[1].tokens,
              toy_encode("<|im_end|>\n<|im_start|>user\n" + kInstruction +
                         "<|im_end|>\n<|im_start|>assistant\n<think></think>"));
    EXPECT_NE(run.log.find("resumes at its end, " + std::to_string(held)), std::string::npos) << run.log;
}

// Qwen Code rejects a shared reply without a usable summary and sends the cold
// request right after: the slot then holds the instruction and the bad reply.
TEST(FastCompaction, AColdRequestAfterARejectedSharedReplyIsCutBackToTheConversation) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_retry.jsonl";
    InferenceServer s(compaction_config(path));
    ToyEngine e;
    wire_toy(s, e);
    const std::string shared_prompt = live_history() + turn_of("user", kInstruction) +
                                      "<|im_start|>assistant\n<think></think>";
    e.replies = {with_end(""), with_end("<summary>no snapshot</summary>"), with_end(kSummary)};
    const auto shared = text_request(shared_prompt);
    shared->compaction = fc::Kind::Shared;
    const auto cold = cold_compaction();
    const CompactionRun run = run_compaction(s, path, {text_request(live_history() + kGen), shared, cold});

    const size_t cut = toy_encode(live_history()).size();
    EXPECT_EQ(shared->prompt_tokens, static_cast<int>(toy_encode(shared_prompt).size()) - 1);
    EXPECT_NE(run.trace.find("\"route\":\"compaction-shared\""), std::string::npos) << run.trace;
    EXPECT_NE(run.trace.find("\"route\":\"compaction-warm\""), std::string::npos) << run.trace;
    ASSERT_EQ(e.rewinds.size(), 2u) << run.log;
    EXPECT_EQ(e.rewinds[1].pos, cut);
    ASSERT_EQ(e.prefills.size(), 3u);
    EXPECT_EQ(e.prefills[2].start, static_cast<int>(cut));
    EXPECT_EQ(e.prefills[2].tokens.size(),
              toy_encode("<|im_start|>user\n" + kInstruction + "<|im_end|>\n<|im_start|>assistant\n<think></think>").size());
    EXPECT_EQ(cold->output_text, kSummary);
}

TEST(FastCompaction, ARequestWithAToolResultTheSlotNeverSawIsServedAsSent) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_short.jsonl";
    InferenceServer s(compaction_config(path));
    ToyEngine e;
    wire_toy(s, e);
    // The slot holds the reply that made the call, not the call's result.
    e.replies = {with_end("\nhm\n</think>\n\n<tool_call>b</tool_call>"), with_end(kSummary)};
    const auto cold = cold_compaction(turn_of("assistant", "<think></think><tool_call>b</tool_call>") +
                                      turn_of("tool", "more"));
    const CompactionRun run = run_compaction(s, path, {text_request(live_history() + kGen), cold});

    EXPECT_EQ(e.prefills.back().tokens.size() + static_cast<size_t>(e.prefills.back().start),
              toy_encode(cold->prompt).size());
    EXPECT_EQ(cold->prompt_tokens, static_cast<int>(toy_encode(cold->prompt).size()));
    EXPECT_EQ(run.trace.find("compaction-warm"), std::string::npos) << run.trace;
    EXPECT_NE(run.log.find("slot 0: stops 1 turn(s) short of the request's"), std::string::npos) << run.log;
}

// The slot's newest saved state may be far before the cut (here: the legacy
// checkpoint pair and a conversation that went on). Reading from there would
// cost more than the request itself.
TEST(FastCompaction, NoSavedStateNearTheCutIsServedAsSentAndSaysHowFarItWas) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_far.jsonl";
    InferenceServer::Config c = compaction_config(path);
    c.slot_checkpoints = 1;
    InferenceServer s(c);
    ToyEngine e;
    wire_toy(s, e);
    const std::string longer = live_history() + turn_of("user", std::string(20000, 'z'));
    e.replies = {with_end(""), with_end(kSummary)};
    const CompactionRun run = run_compaction(s, path, {text_request(longer + kGen), cold_compaction()});

    EXPECT_EQ(run.trace.find("compaction-warm"), std::string::npos) << run.trace;
    EXPECT_NE(run.log.find("holds the conversation but no saved state at or below " +
                           std::to_string(toy_encode(live_history()).size())), std::string::npos) << run.log;
}

// What the store writes after a compaction is what the slot holds.
TEST(FastCompaction, TheStoreNodeOfACompactionIsTheSlotsOwnStream) {
    const std::string path = ::testing::TempDir() + "qwenium_compaction_store.jsonl";
    InferenceServer::Config c = compaction_config(path);
    c.conv_store_hold_tokens = 0;
    c.conv_store_min_new = 0;
    InferenceServer s(c);
    ToyEngine e;
    wire_toy(s, e);
    ConvFake f;
    f.wire(s, e.pos);   // expects the KV position to equal every node's end
    e.replies = {with_end(""), with_end(kSummary)};
    run_compaction(s, path, {text_request(live_history() + kGen), cold_compaction()});
    f.store->drain();

    Tokens held = toy_encode(live_history() + "<|im_start|>user\n" + kInstruction +
                             "<|im_end|>\n<|im_start|>assistant\n<think></think>" + kSummary);
    held.push_back(kImEnd);   // a next prompt: one more token than the slot holds
    const auto chain = f.store->lookup(held);
    ASSERT_FALSE(chain.empty());
    EXPECT_EQ(chain.back().key.end, held.size() - 1);
}
