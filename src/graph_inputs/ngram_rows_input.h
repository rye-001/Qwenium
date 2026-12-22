#pragma once
// ngram_rows_input.h — the "ngram_rows" slot: which rows of Qwen4's n-gram
// table each token reads (layers/ngram_embedding).
//
// For a token t with predecessors p1 (one back) and p2 (two back), the window
// is ctx = [t, p1, p2]. Scanning back, a missing predecessor (before the
// sequence start) or an EOS cuts the window: it and everything older read as
// EOS. (The token's own EOS does not cut its own window.) For each n-gram
// length n = 2..ngram_size:
//
//   mixed = (u64)ctx[0]·m[0] ^ (u64)ctx[1]·m[1] ^ … ^ (u64)ctx[n−1]·m[n−1]   (wrapping)
//   row_h = mixed % vocab_size[h] + offset[h]      for the heads_per_ngram heads h of length n
//
// Reference: llama.cpp src/models/qwen4exp.cpp llm_graph_input_qwen4exp_ple::set_input (b13015).
//
// Predecessors come from NgramHistory: per slot, the token at each KV row.
// set_input first records this step's tokens at their KV rows, then hashes —
// so tokens earlier in the same batch count, and a rewind (set_cache_pos)
// needs no bookkeeping: rows are overwritten before they are read again. This
// is the same idea as llama.cpp keeping token ids in its KV cells.
//
// Unit test: tests/unit/test_ngram_rows_input.cpp

#include "graph_input.h"

#include <cstdint>
#include <vector>

struct NgramHashParams {
    uint32_t              ngram_size      = 0;   // 3
    uint32_t              heads_per_ngram = 0;   // 8
    int32_t               eos_token       = -1;
    std::vector<uint64_t> multipliers;           // ngram_size entries
    std::vector<uint64_t> head_offsets;          // n_heads() entries
    std::vector<uint64_t> head_vocab_sizes;      // n_heads() entries

    uint32_t n_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    // Fail-loud on a malformed set (array lengths, zero vocab, int32 overflow).
    void validate() const;
};

// rows_out[0 .. n_heads) for one token. prev[s−1] = the token s positions back,
// or −1 when there is none.
void ngram_hash_token(const NgramHashParams& p, int32_t token, const int32_t* prev,
                      int32_t* rows_out);

// Per slot, the token id at each KV row.
struct NgramHistory {
    std::vector<std::vector<int32_t>> by_slot;   // [n_slots][kv row]

    void record(uint32_t slot, int64_t kv_row, int32_t token);
    // −1 when kv_row < 0 or never recorded.
    int32_t at(uint32_t slot, int64_t kv_row) const;
    void clear_slot(uint32_t slot) { by_slot.at(slot).clear(); }
    void clone_slot(uint32_t src, uint32_t dst, int64_t n_rows);
};

// The rows set_input uploads for these tokens, without recording them in the
// history: a caller that knows a step's tokens before its graph is built can
// start the page-in of those rows early (graph_inputs/ngram_row_prefetch).
// slots[r] and kv_rows[r] are row r's slot and KV row. Rows of one slot are
// consecutive and ascending, so the token s back is tokens[r-s] when that row
// has the same slot and a KV row s lower, and the history's otherwise: the
// same answer set_input gets after recording the step. [n_rows · n_heads].
std::vector<int32_t> plan_ngram_rows(const NgramHashParams& params, const NgramHistory& history,
                                     const std::vector<uint32_t>& slots, const std::vector<int64_t>& kv_rows,
                                     const std::vector<int32_t>& tokens);

class NgramRowPrefetch;

class NgramRowsInput : public GraphInput {
public:
    static constexpr const char* slot_ = "ngram_rows";

    // prefill_slot: the slot a prefill step writes (StepContext carries slots
    // only for batched decode, where every row names its own).
    // prefetch (optional): started with the rows once they are hashed.
    NgramRowsInput(const NgramHashParams& params, NgramHistory& history, uint32_t prefill_slot,
                   NgramRowPrefetch* prefetch = nullptr)
        : params_(params), history_(history), prefill_slot_(prefill_slot), prefetch_(prefetch) {}

    void set_input(const StepContext& step) override;
    const char* slot_name() const override { return slot_; }

private:
    const NgramHashParams& params_;
    NgramHistory&          history_;
    uint32_t               prefill_slot_;
    NgramRowPrefetch*      prefetch_;
};
