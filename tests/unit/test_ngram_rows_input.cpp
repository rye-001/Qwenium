// test_ngram_rows_input.cpp — the n-gram hash (llama.cpp qwen4exp rule) and
// the per-slot token history. Hand-computed known answers; no model file.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "../../src/graph_inputs/ngram_rows_input.h"

namespace {

// ngram_size 3, one head per n-gram length: head 0 = bigram, head 1 = trigram.
NgramHashParams params() {
    NgramHashParams p;
    p.ngram_size       = 3;
    p.heads_per_ngram  = 1;
    p.eos_token        = 9;
    p.multipliers      = {3, 5, 7};
    p.head_offsets     = {0, 100};
    p.head_vocab_sizes = {100, 1000};
    return p;
}

std::vector<int32_t> hash(int32_t tok, int32_t p1, int32_t p2) {
    const NgramHashParams p = params();
    const int32_t prev[2] = {p1, p2};
    std::vector<int32_t> rows(p.n_heads());
    ngram_hash_token(p, tok, prev, rows.data());
    return rows;
}

}  // namespace

// ctx = [2, 4, 6]: bigram 2·3 ^ 4·5 = 6 ^ 20 = 18 → 18 % 100 + 0;
// trigram 18 ^ 6·7 = 18 ^ 42 = 56 → 56 % 1000 + 100.
TEST(NgramHash, KnownAnswer) {
    EXPECT_EQ(hash(2, 4, 6), (std::vector<int32_t>{18, 156}));
}

// An EOS one back cuts the window: ctx = [2, 9, 9] → 6 ^ 45 = 43; 43 ^ 63 = 20.
TEST(NgramHash, EosPredecessorCutsTheWindow) {
    EXPECT_EQ(hash(2, 9, 6), (std::vector<int32_t>{43, 120}));
}

// A missing predecessor (sequence start) reads as EOS, exactly like a cut.
TEST(NgramHash, MissingPredecessorReadsAsEos) {
    EXPECT_EQ(hash(2, -1, -1), hash(2, 9, 6));
    EXPECT_EQ(hash(2, 4, -1), (std::vector<int32_t>{18, (18 ^ 63) % 1000 + 100}));
}

// The token's own EOS does not cut its own window: ctx = [9, 4, 6] → 27 ^ 20 = 15; 15 ^ 42 = 37.
TEST(NgramHash, OwnEosDoesNotCut) {
    EXPECT_EQ(hash(9, 4, 6), (std::vector<int32_t>{15, 137}));
}

TEST(NgramHash, ValidateRefusesShortArrays) {
    NgramHashParams p = params();
    p.head_vocab_sizes = {100};
    EXPECT_THROW(p.validate(), std::runtime_error);
    p = params();
    p.head_vocab_sizes[1] = 0;
    EXPECT_THROW(p.validate(), std::runtime_error);
    EXPECT_NO_THROW(params().validate());
}

// A rewind overwrites rows; predecessors are read by KV row, so the
// overwritten token is what the next step sees.
TEST(NgramHistory, RecordReadRewindClone) {
    NgramHistory h;
    h.by_slot.assign(2, {});
    h.record(0, 0, 11); h.record(0, 1, 12); h.record(0, 2, 13);
    EXPECT_EQ(h.at(0, 1), 12);
    EXPECT_EQ(h.at(0, -1), -1);
    EXPECT_EQ(h.at(0, 7), -1);
    h.record(0, 1, 22);                       // rewound to 1, a different token
    EXPECT_EQ(h.at(0, 1), 22);
    h.clone_slot(0, 1, 2);                    // first two rows only
    EXPECT_EQ(h.at(1, 0), 11);
    EXPECT_EQ(h.at(1, 1), 22);
    EXPECT_EQ(h.at(1, 2), -1);
    h.clear_slot(0);
    EXPECT_EQ(h.at(0, 0), -1);
    EXPECT_THROW(h.record(0, -1, 5), std::runtime_error);
}

// ── plan_ngram_rows: the rows a step will upload, found before the step records itself ──

namespace {

// What NgramRowsInput::set_input did before plan_ngram_rows existed: record the
// whole step, then hash each row against the history.
std::vector<int32_t> record_then_hash(const NgramHashParams& p, NgramHistory& h, const std::vector<uint32_t>& slots,
                                      const std::vector<int64_t>& kv, const std::vector<int32_t>& tokens) {
    for (size_t r = 0; r < tokens.size(); ++r) h.record(slots[r], kv[r], tokens[r]);
    std::vector<int32_t> rows(tokens.size() * p.n_heads());
    std::vector<int32_t> prev(p.ngram_size - 1);
    for (size_t r = 0; r < tokens.size(); ++r) {
        for (size_t s = 1; s < p.ngram_size; ++s) prev[s - 1] = h.at(slots[r], kv[r] - static_cast<int64_t>(s));
        ngram_hash_token(p, tokens[r], prev.data(), rows.data() + r * p.n_heads());
    }
    return rows;
}

NgramHistory history_with(uint32_t n_slots, int64_t rows_per_slot) {
    NgramHistory h;
    h.by_slot.assign(n_slots, {});
    for (uint32_t s = 0; s < n_slots; ++s)
        for (int64_t r = 0; r < rows_per_slot; ++r) h.record(s, r, static_cast<int32_t>((s * 131 + r * 7) % 90));
    return h;
}

}  // namespace

// One slot continuing from its history: the first rows read their predecessors
// from the history, the later ones from earlier tokens of the same step.
TEST(NgramPlanRows, OneSlotContinuingMatchesRecordThenHash) {
    const NgramHashParams p = params();
    NgramHistory a = history_with(1, 10), b = history_with(1, 10);
    const std::vector<int32_t>  tokens = {5, 17, 3, 9, 41, 8};
    const std::vector<uint32_t> slots(tokens.size(), 0);
    std::vector<int64_t> kv;
    for (size_t r = 0; r < tokens.size(); ++r) kv.push_back(10 + static_cast<int64_t>(r));
    const std::vector<int32_t> planned = plan_ngram_rows(p, a, slots, kv, tokens);
    EXPECT_EQ(planned, record_then_hash(p, b, slots, kv, tokens));
    EXPECT_EQ(a.by_slot[0].size(), 10u);   // planning recorded nothing
}

// A fresh slot (no history): rows 0 and 1 have missing predecessors, which read as EOS.
TEST(NgramPlanRows, FreshSlotFromRowZero) {
    const NgramHashParams p = params();
    NgramHistory a = history_with(1, 0), b = history_with(1, 0);
    const std::vector<int32_t>  tokens = {5, 17, 3, 9};
    const std::vector<uint32_t> slots(4, 0);
    const std::vector<int64_t>  kv = {0, 1, 2, 3};
    EXPECT_EQ(plan_ngram_rows(p, a, slots, kv, tokens), record_then_hash(p, b, slots, kv, tokens));
}

// Two slots in one pass (verify_batch): each slot's rows are consecutive; the
// second slot's first rows must not read the first slot's tokens.
TEST(NgramPlanRows, TwoSlotsInOnePass) {
    const NgramHashParams p = params();
    NgramHistory a = history_with(3, 12), b = history_with(3, 12);
    const std::vector<int32_t>  tokens = {5, 17, 3, 9, 41, 8, 2};
    const std::vector<uint32_t> slots  = {2, 2, 2, 0, 0, 0, 0};
    const std::vector<int64_t>  kv     = {12, 13, 14, 12, 13, 14, 15};
    EXPECT_EQ(plan_ngram_rows(p, a, slots, kv, tokens), record_then_hash(p, b, slots, kv, tokens));
}

// A decode step: one row per slot, at different depths.
TEST(NgramPlanRows, OneRowPerSlot) {
    const NgramHashParams p = params();
    NgramHistory a = history_with(3, 20), b = history_with(3, 20);
    const std::vector<int32_t>  tokens = {5, 17, 3};
    const std::vector<uint32_t> slots  = {0, 1, 2};
    const std::vector<int64_t>  kv     = {20, 7, 19};
    EXPECT_EQ(plan_ngram_rows(p, a, slots, kv, tokens), record_then_hash(p, b, slots, kv, tokens));
}

// A rewind: the history holds tokens past the new write point; they are not predecessors of the rewritten rows.
TEST(NgramPlanRows, RewoundSlotIgnoresStaleRows) {
    const NgramHashParams p = params();
    NgramHistory a = history_with(1, 16), b = history_with(1, 16);
    const std::vector<int32_t>  tokens = {44, 45};
    const std::vector<uint32_t> slots  = {0, 0};
    const std::vector<int64_t>  kv     = {9, 10};   // rows 9.. rewritten while the history still holds rows 9..15
    EXPECT_EQ(plan_ngram_rows(p, a, slots, kv, tokens), record_then_hash(p, b, slots, kv, tokens));
}

// Reading ahead: planned together with the chunk in front of it, the next chunk's rows are those it plans itself later,
// although that chunk's tokens are not in the history yet (its first tokens hash with that chunk's last ones).
TEST(NgramPlanRows, TheNextChunkPlannedAheadEqualsItsOwnPlan) {
    const NgramHashParams p = params();
    NgramHistory h = history_with(2, 20);
    const std::vector<int32_t> cur = {3, 14, 15, 9, 26}, next = {53, 58, 97, 9, 32, 38};
    std::vector<int32_t> span = cur;
    span.insert(span.end(), next.begin(), next.end());
    std::vector<int64_t> kv(span.size());
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = 20 + static_cast<int64_t>(i);
    const auto both = plan_ngram_rows(p, h, std::vector<uint32_t>(span.size(), 1), kv, span);
    for (size_t i = 0; i < cur.size(); ++i) h.record(1, 20 + static_cast<int64_t>(i), cur[i]);
    const auto own = plan_ngram_rows(p, h, std::vector<uint32_t>(next.size(), 1), {kv.begin() + 5, kv.end()}, next);
    EXPECT_EQ(std::vector<int32_t>(both.begin() + static_cast<long>(cur.size() * p.n_heads()), both.end()), own);
}

TEST(NgramPlanRows, MismatchedLengthsAreRefused) {
    const NgramHashParams p = params();
    NgramHistory h = history_with(1, 4);
    EXPECT_THROW(plan_ngram_rows(p, h, {0, 0}, {0}, {1, 2}), std::runtime_error);
}
