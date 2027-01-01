#pragma once
// kv_cache_window.h — K/V rows of layers that see only the last `window` tokens.
//
// Responsibility: keep, per slot, the rows such a layer can still need, in one
//   piece (attention reads a view, never two ends of a ring), for a chat of any
//   length. A slot has 2 * (window - 1) + max_pass rows; when a pass does not
//   fit behind the ones it holds, the last window - 1 move to the front first.
// Positions: outside, a row is named by its position in the chat. A slot holds
//   rows [first_row, end); row p lies at local row p - first_row of cache().
//   The graph code uses cache() with local rows, as any simple_kv_cache.
// Rewind: free as far as the rows reach (set_pos). Further back the rows are
//   gone: set_pos refuses, and a checkpoint taken there brings them back.
// Store: a node gives the last window - 1 of its rows, no more; a chain of
//   nodes ending at any point holds that point's whole window.
// State owned: one simple_kv_cache; host copies for the checkpoints.
// Unit test: tests/unit/test_kv_cache_window.cpp

#include "checkpointed_state.h"
#include "kv_cache_simple.h"
#include "kv_row_store.h"

#include <cstdint>
#include <vector>

class WindowKvCache : public CheckpointedState, public KvRowStore {
public:
    // window: rows a token sees, itself included. max_pass: the most tokens one pass
    // adds. n_ctx_max: the slot's context; a short one gets all its rows and never moves.
    WindowKvCache(uint32_t n_layers, uint32_t window, uint32_t max_pass, uint32_t n_ctx_max, uint32_t n_slots,
                  uint32_t n_embd_k, uint32_t n_embd_v, ggml_type type, ggml_backend_t backend);

    // Before the graph of a pass that adds n tokens to `slot` is built.
    void make_room(uint32_t slot, uint32_t n);
    void advance(uint32_t n, uint32_t slot);
    void set_pos(uint32_t pos, uint32_t slot);
    void clear_slot(uint32_t slot);
    // The row of position `to` becomes a copy of the one of position `from`; both are held.
    void copy_row(uint32_t slot, uint32_t from, uint32_t to);
    // dst holds what src has of the window behind row n; if src has given those rows up,
    // dst holds none, and only a checkpoint restored into it makes it usable.
    void clone_slot(uint32_t src, uint32_t dst, uint32_t n);

    uint32_t pos(uint32_t slot) const { return slots_.at(slot).first + cache_.get_pos(slot); }
    uint32_t first_row(uint32_t slot) const { return slots_.at(slot).first; }
    simple_kv_cache* cache() { return &cache_; }
    uint32_t rows_per_slot() const { return cache_.get_n_ctx_max(); }
    size_t memory_bytes() const { return cache_.memory_bytes(); }

    // CheckpointedState
    CheckpointId checkpoint(int slot) override;
    void restore(CheckpointId id) override;
    void restore_into(CheckpointId id, uint32_t dst_slot) override;
    void release(CheckpointId id) override;
    size_t checkpoint_bytes() const override { return cache_.row_bytes() * reach_; }

    // KvRowStore
    size_t span_bytes(uint32_t r0, uint32_t r1) const override;
    void read_rows(uint32_t slot, uint32_t r0, uint32_t r1, uint8_t* out) const override;
    void write_rows(uint32_t slot, uint32_t r0, uint32_t r1, const uint8_t* in) override;
    uint64_t path_tag() const override;
    void set_path_salt(uint64_t salt) override { cache_.set_path_salt(salt); }

private:
    struct Slot {
        uint32_t first = 0;    // position of local row 0
        bool     void_ = false;  // positions without rows (a memory plan, a clone of rows given up)
    };
    struct Checkpoint {
        bool     valid = false;
        uint32_t slot = 0, first = 0, end = 0;
        std::vector<uint8_t> rows;
    };
    // The first row a token at `pos` needs.
    uint32_t needs_from(uint32_t pos) const { return pos > reach_ ? pos - reach_ : 0; }
    void slide(uint32_t slot);
    const Checkpoint& valid(CheckpointId id, const char* what) const;

    uint32_t reach_;       // window - 1: rows before its own that a token sees
    simple_kv_cache cache_;
    std::vector<Slot> slots_;
    std::vector<Checkpoint> checkpoints_;
    std::vector<CheckpointId> free_ids_;
    std::vector<uint8_t> scratch_;
};
