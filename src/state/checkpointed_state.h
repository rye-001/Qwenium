#pragma once
// checkpointed_state.h — slot state that a rewind cannot get back by itself.
//
// Responsibility: the contract a server's checkpoint set works on: save a
//   slot's state where it stands, put it back later, into the same slot or
//   another. Rows that are only appended need none of it (moving the position
//   back is the rewind); state that is overwritten (DeltaNetState) and rows
//   that are given up (WindowKvCache) do.
// Not a base for update rules: how a state changes from pass to pass is its
//   owner's business and differs between the two.
// Rules: a CheckpointId is valid until release(); restoring does not release it.
// Unit tests: test_deltanet_state.cpp, test_kv_cache_window.cpp

#include "recurrent_state.h"   // CheckpointId
#include "session/snapshot_io.h"

#include <cstddef>
#include <cstdint>

class CheckpointedState {
public:
    virtual ~CheckpointedState() = default;

    virtual CheckpointId checkpoint(int slot) = 0;
    virtual void restore(CheckpointId id) = 0;                          // into the slot it was taken from
    virtual void restore_into(CheckpointId id, uint32_t dst_slot) = 0;
    virtual void release(CheckpointId id) = 0;
    virtual size_t checkpoint_bytes() const = 0;                        // host bytes one holds, at most

    // The conversation store: what a slot needs BESIDE its rows (KvRowStore) to go
    // on at a node's end. Nothing for a state that is rows itself.
    virtual void write_span_state(qinf::session::SnapshotWriter& /*w*/, uint32_t /*slot*/) const {}
    virtual void read_span_state(qinf::session::SnapshotReader& /*r*/, uint32_t /*slot*/) {}
};
