#pragma once
// replay_rows_input.h — typed graph inputs of a check pass that first replays the words the check before it kept.
//
// Responsibility: fill, for `keep` replayed words,
//   "replay_n"          I32 [1]           how many pending words the recurrence runs before the new ones
//   "replay_dn_cols"    I32 [dn history]  the conv window after them: columns keep, keep+1, ...
//   "replay_ngram_cols" I32 [n-gram history]  the same for the n-gram conv
//   Values, not shapes, so a kept graph serves every `keep`, 0 (nothing pending) included.
// `keep` is the caller's variable, read at set_input.
// Unit test: tests/unit/test_replay_rows_input.cpp

#include "graph_input.h"

#include <cstdint>

class ReplayRowsInput : public GraphInput {
public:
    ReplayRowsInput(const uint32_t& keep, uint32_t max_keep) : keep_(keep), max_keep_(max_keep) {}

    void set_input(const StepContext& step) override;
    const char* slot_name() const override { return n_; }

    static constexpr const char* n_          = "replay_n";
    static constexpr const char* dn_cols_    = "replay_dn_cols";
    static constexpr const char* ngram_cols_ = "replay_ngram_cols";

private:
    const uint32_t& keep_;
    uint32_t        max_keep_;
};
