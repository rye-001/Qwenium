// test_prefill_plan.cpp — the engine-call list of one text prefill, model-free.
//
// Pins src/server/prefill_plan.h against a reference that spells out what the
// monolithic path does today (http_server.cpp run_prefill with cuts, over
// ForwardPassBase::feed_tokens / run_prefill and their chunk recursion): the
// interleaved prefill must make exactly these calls, in this order, or its
// numerics differ from --no-prefill-interleave.

#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "../../src/server/prefill_plan.h"

namespace pp = qinf::prefill_plan;
using pp::Action;
using pp::Kind;

namespace {

struct Rec { Kind kind; size_t begin, end, pos; };

bool operator==(const Rec& a, const Rec& b) {
    return a.kind == b.kind && a.begin == b.begin && a.end == b.end && a.pos == b.pos;
}

// ForwardPassBase::feed_tokens over seq[a,b): chunked when longer than K.
void ref_feed(std::vector<Rec>& out, size_t a, size_t b, size_t K) {
    if (K > 0 && b - a > K) {
        for (size_t off = 0; off < b - a; off += K)
            out.push_back({Kind::Feed, a + off, a + std::min(b - a, off + K), 0});
        return;
    }
    out.push_back({Kind::Feed, a, b, 0});
}

// ForwardPassBase::run_prefill over seq[a,b): head-less chunks, then the last
// chunk re-enters run_prefill with the head (<= K, so it does not chunk again).
void ref_run_prefill(std::vector<Rec>& out, size_t a, size_t b, size_t K) {
    if (K > 0 && b - a > K) {
        size_t off = 0;
        for (; (b - a) - off > K; off += K) out.push_back({Kind::Feed, a + off, a + off + K, 0});
        ref_run_prefill(out, a + off, b, K);
        return;
    }
    out.push_back({Kind::Final, a, b, 0});
}

// http_server.cpp run_prefill with cuts (feed supported).
std::vector<Rec> reference(size_t n, size_t base, size_t shift, const std::vector<size_t>& cuts,
                           size_t K) {
    std::vector<Rec> out;
    size_t fed = 0;
    for (size_t pos : cuts) {
        const size_t cut = pos - base + shift;
        if (cut > fed) ref_feed(out, fed, cut, K);
        fed = cut;
        out.push_back({Kind::Save, 0, 0, pos});
    }
    ref_run_prefill(out, fed, n, K);
    return out;
}

std::vector<Rec> as_rec(const std::vector<Action>& a) {
    std::vector<Rec> out;
    for (const Action& x : a) out.push_back({x.kind, x.begin, x.end, x.pos});
    return out;
}

}  // namespace

TEST(PrefillPlan, MatchesTheMonolithicCallsForManySizesAndCuts) {
    const std::vector<size_t> sizes = {1, 5, 2047, 2048, 2049, 4096, 4097, 6000, 10000, 40000};
    for (size_t K : {size_t(2048), size_t(4096)})   // the usual chunk, and Qwen4's with streamed experts
    for (size_t shift : {size_t(0), size_t(1)}) {
        for (size_t base : {size_t(0), size_t(3000)}) {
            if (base > 0 && shift > 0) continue;   // BOS only at position 0
            for (size_t toks : sizes) {
                const size_t n = toks + shift;
                std::vector<std::vector<size_t>> cut_sets = {{}, {base}};
                if (toks > 10) cut_sets.push_back({base + toks - 4});
                if (toks > 5000) cut_sets.push_back({base + 1700, base + 4100, base + toks - 4});
                if (toks > 20000) cut_sets.push_back({base + 3000, base + 16384, base + toks - 4});
                for (const auto& cuts : cut_sets) {
                    pp::Inputs in;
                    in.n = n; in.base = base; in.shift = shift; in.cuts = cuts;
                    in.feed_chunk = K; in.head_chunk = K;
                    EXPECT_EQ(as_rec(pp::make_plan(in)), reference(n, base, shift, cuts, K))
                        << "n=" << n << " base=" << base << " shift=" << shift
                        << " cuts=" << cuts.size();
                }
            }
        }
    }
}

TEST(PrefillPlan, ARecipeWithoutChunkingMakesOneCallPerSpan) {
    pp::Inputs in;
    in.n = 9000; in.cuts = {3000, 8996};
    const auto plan = pp::make_plan(in);   // chunk widths 0
    const std::vector<Rec> want = {
        {Kind::Feed, 0, 3000, 0}, {Kind::Save, 0, 0, 3000},
        {Kind::Feed, 3000, 8996, 0}, {Kind::Save, 0, 0, 8996},
        {Kind::Final, 8996, 9000, 0}};
    EXPECT_EQ(as_rec(plan), want);
}

TEST(PrefillPlan, ARecipeThatCannotSplitSavesOnceAtTheEnd) {
    pp::Inputs in;
    in.n = 5001; in.base = 0; in.shift = 1; in.cuts = {2000, 4996};
    in.feed_supported = false;
    const auto plan = pp::make_plan(in);
    ASSERT_EQ(plan.size(), 2u);
    EXPECT_EQ(plan[0].kind, Kind::Final);
    EXPECT_EQ(plan[0].begin, 0u);
    EXPECT_EQ(plan[0].end, 5001u);
    EXPECT_EQ(plan[1].kind, Kind::Save);
    EXPECT_EQ(plan[1].pos, 5000u);   // BOS-free end
}

TEST(PrefillPlan, NoCutsIsJustTheFinalSpan) {
    pp::Inputs in;
    in.n = 5000; in.feed_chunk = 2048; in.head_chunk = 2048;
    const auto plan = pp::make_plan(in);
    const std::vector<Rec> want = {{Kind::Feed, 0, 2048, 0}, {Kind::Feed, 2048, 4096, 0},
                                   {Kind::Final, 4096, 5000, 0}};
    EXPECT_EQ(as_rec(plan), want);
}

TEST(PrefillPlan, TheFinalActionIsAlwaysTheLastComputeAndComesOnce) {
    pp::Inputs in;
    in.n = 30000; in.cuts = {3000, 16384, 29996}; in.feed_chunk = 2048; in.head_chunk = 2048;
    const auto plan = pp::make_plan(in);
    size_t finals = 0;
    for (const Action& a : plan) finals += a.kind == Kind::Final;
    EXPECT_EQ(finals, 1u);
    EXPECT_EQ(plan.back().kind, Kind::Final);
    EXPECT_EQ(plan.back().end, in.n);
    EXPECT_LE(plan.back().end - plan.back().begin, 2048u);
}

// A stopped prefill keeps what its chunks fed, and the resend prefills from
// there (server: InferenceServer::end_prefill_early). From any chunk boundary
// the resumed plan must be exactly the actions the stopped one had left, so the
// chunk offsets, and with them the numerics, are those of one uninterrupted run.
TEST(PrefillPlan, ResumingAtAChunkBoundaryPlansTheRemainingActions) {
    namespace pp = qinf::prefill_plan;
    pp::Inputs full;
    full.n = 40000;
    full.cuts = {3000, 16384, 32768, 39996};
    full.feed_chunk = 2048;
    full.head_chunk = 2048;
    const std::vector<pp::Action> plan = pp::make_plan(full);

    size_t boundaries = 0;
    for (size_t i = 0; i < plan.size(); ++i) {
        if (plan[i].kind != pp::Kind::Feed) continue;
        const size_t at = plan[i].end;
        pp::Inputs rest = full;
        rest.n = full.n - at;
        rest.base = at;
        rest.cuts.clear();
        for (size_t c : full.cuts)
            if (c > at) rest.cuts.push_back(c);
        const std::vector<pp::Action> resumed = pp::make_plan(rest);

        size_t j = i + 1;
        // A save at `at` itself was still pending when the prefill stopped.
        while (j < plan.size() && plan[j].kind == pp::Kind::Save && plan[j].pos == at) ++j;
        ASSERT_EQ(resumed.size(), plan.size() - j) << "resume at " << at;
        for (size_t k = 0; k < resumed.size(); ++k) {
            const pp::Action& a = plan[j + k];
            EXPECT_EQ(resumed[k].kind, a.kind) << "resume at " << at << ", action " << k;
            if (a.kind == pp::Kind::Save) {
                EXPECT_EQ(resumed[k].pos, a.pos);
            } else {
                EXPECT_EQ(resumed[k].begin + at, a.begin) << "resume at " << at << ", action " << k;
                EXPECT_EQ(resumed[k].end + at, a.end) << "resume at " << at << ", action " << k;
            }
        }
        ++boundaries;
    }
    EXPECT_GT(boundaries, 20u);
}

// What the engine is told to get ready for: the next span that reads tokens, across saves; nothing after the last.
TEST(PrefillPlan, NextReadSkipsSavesAndEndsWithThePlan) {
    pp::Inputs in;
    in.n = 7000; in.cuts = {3000, 5000}; in.feed_chunk = 2048; in.head_chunk = 2048;
    const std::vector<Action> plan = pp::make_plan(in);
    size_t reads = 0, at = 0;
    for (size_t i = 0; i < plan.size(); ++i) {
        if (plan[i].kind == Kind::Save) continue;
        EXPECT_EQ(plan[i].begin, at);
        at = plan[i].end;
        ++reads;
        const Action* n = pp::next_read(plan, i);
        if (plan[i].kind == Kind::Final) { EXPECT_EQ(n, nullptr); continue; }
        ASSERT_NE(n, nullptr);
        EXPECT_NE(n->kind, Kind::Save);
        EXPECT_EQ(n->begin, plan[i].end);   // the announced tokens follow the current ones directly
    }
    EXPECT_EQ(at, 7000u);
    EXPECT_GE(reads, 4u);
}
