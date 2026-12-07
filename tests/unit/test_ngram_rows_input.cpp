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
