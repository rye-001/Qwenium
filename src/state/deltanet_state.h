#pragma once
// deltanet_state.h — per-slot recurrent + conv state for DeltaNet layers.
//
// Responsibility: manage the fixed-size state (S matrix + causal-conv window)
//   for Gated DeltaNet layers. Implements LayerState. Provides
//   checkpoint/restore for grammar backtracking and speculative-decoding
//   rejection. Backend-backed so state lives on the same device (Metal/CPU)
//   as the inference compute.
// Public surface:
//   LayerState interface (reset_sequence, memory_bytes)
//   checkpoint / restore / release — full-state snapshots per slot
//   recurrent_tensor / conv_tensor — ggml tensor handles for graph building
//   get/set_recurrent, get/set_conv — direct CPU↔backend I/O for management
//   clear_slot / clone_slot — lifecycle helpers
// State owned: per-layer backend tensors [state_floats, n_slots] (recurrent)
//   and [(conv_kernel-1)*conv_channels, n_slots] (conv window). CPU-side
//   snapshot vectors for checkpoint storage.
// Invariants:
//   - Each CheckpointId is valid exactly once. release() on an already-released
//     id throws std::runtime_error naming the id (fail-loud contract).
//   - Checkpoint ids are recycled via a free-list so the id space is bounded.
//   - restore() does NOT release the checkpoint — caller must release() after.
//   - state is always zeroed on construction and after reset_sequence().
// Reference: docs/modular-layer-architecture.md § State Management Lifecycles
//   and § DeltaNet (Gated Delta Rule).
// Unit test: tests/unit/test_deltanet_state.cpp

#include "layer_state.h"
#include "checkpointed_state.h"
#include "recurrent_state.h"  // for CheckpointId / kInvalidCheckpoint
#include "session/section_ids.h"
#include "session/snapshot_section.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qinf::session {
class SnapshotWriter;
class SnapshotReader;
}  // namespace qinf::session

// Staging for one layer of a verify pass whose recurrent write is deferred
// (copy speculation): the recurrence inputs of the new tokens and, per slot of
// the pass, the conv history with its new columns appended. One slot's view of
// it: its tokens are rows [row0, row0 + n) of k/v/g/beta, and its conv sequence
// starts conv0 floats into `conv`. See DeltaNetState::stage.
struct DeltaNetStage {
    ggml_tensor* k    = nullptr;  // [head_k_dim, num_v_heads, max_tokens]
    ggml_tensor* v    = nullptr;  // [head_v_dim, num_v_heads, max_tokens]
    ggml_tensor* g    = nullptr;  // [1, num_v_heads, max_tokens]  decay gate
    ggml_tensor* beta = nullptr;  // [1, num_v_heads, max_tokens]
    // (max_slots·(conv_kernel-1) + max_tokens) · conv_channels floats. The
    // caller reads it in its own layout (history followed by the new columns).
    ggml_tensor* conv = nullptr;
    uint32_t     max_tokens = 0;   // rows available from row0
    uint32_t     row0 = 0;
    size_t       conv0 = 0;
};

// The words of one check pass, kept so that the NEXT pass can run the accepted ones
// first (replay) instead of a commit of its own between the two. Fixed sizes: the
// place of a word does not depend on how many the pass had. Time is the last
// dimension of every tensor, conv included (the state's conv row has it first).
// `n_rep` and `cols` are inputs of the graph under construction, not owned here.
struct DeltaNetReplay {
    ggml_tensor* k    = nullptr;  // [head_k_dim, num_v_heads, max_tokens]
    ggml_tensor* v    = nullptr;  // [head_v_dim, num_v_heads, max_tokens]
    ggml_tensor* gb   = nullptr;  // [1, num_v_heads, 2·max_tokens]: decay gates, then betas
    ggml_tensor* conv = nullptr;  // [conv_channels, conv_kernel-1 + max_tokens]: history, then new columns
    uint32_t     max_tokens = 0;
    ggml_tensor* n_rep = nullptr; // I32 [1]: words to replay
    ggml_tensor* cols  = nullptr; // I32 [conv_kernel-1]: the columns of `conv` that are the history after them
};

class DeltaNetState : public LayerState, public CheckpointedState {
public:
    struct Hparams {
        uint32_t       n_dn_layers;    // number of DeltaNet layers (logical index 0..n-1)
        uint32_t       n_slots;        // maximum parallel sequences
        uint32_t       head_v_dim;     // value head dimension (d_inner / num_v_heads)
        uint32_t       head_k_dim;     // key head dimension (ssm_state_size)
        uint32_t       num_v_heads;    // number of value heads (ssm_group_count)
        uint32_t       conv_channels;  // full conv channel width
        uint32_t       conv_kernel;    // causal conv1d kernel size (e.g. 4)
        ggml_backend_t backend;        // nullptr → CPU backend
    };

    explicit DeltaNetState(const Hparams& hp);

    // LayerState interface.
    void   reset_sequence(int seq_id) override;
    size_t memory_bytes() const override;

    // Snapshot the full DeltaNet state (recurrent + conv, all layers) for seq_id.
    // Returns a CheckpointId usable for restore() or release().
    CheckpointId checkpoint(int seq_id) override;

    // Overwrite the live state for the original seq_id from the snapshot.
    // Does NOT release the checkpoint; caller must call release() when done.
    void restore(CheckpointId id) override;

    // Overwrite the live state of dst_slot (any slot, not only the one the
    // snapshot was taken from) with the snapshot. Same rules as restore(): the
    // checkpoint stays valid, caller releases it. A slot fork uses this to put
    // a source slot's earlier state into a fresh slot (docs/architecture.md §6,
    // slot fork). restore(id) == restore_into(id, the checkpoint's own slot).
    void restore_into(CheckpointId id, uint32_t dst_slot) override;

    // Host bytes one checkpoint holds (all layers, recurrent + conv).
    size_t checkpoint_bytes() const override {
        return static_cast<size_t>(hp_.n_dn_layers) *
               (rec_slot_floats_ + conv_slot_floats_) * sizeof(float);
    }

    // Free the snapshot. Throws std::runtime_error on double-release or kInvalidCheckpoint.
    void release(CheckpointId id) override;

    // Return the ggml tensor for layer dn_idx suitable for view-based graph building.
    // Shape: [rec_slot_floats, n_slots], type F32.
    ggml_tensor* recurrent_tensor(uint32_t dn_idx);

    // Return the ggml tensor for the conv window of layer dn_idx.
    // Shape: [(conv_kernel-1)*conv_channels, n_slots], type F32.
    ggml_tensor* conv_tensor(uint32_t dn_idx);

    // Called at the start of every CPU read or write of the state below, so of every
    // checkpoint, restore, clone, clear and snapshot too. An owner that lets passes run
    // ahead of the state (Qwen4ForwardPass::settle) brings it up to date here, and no
    // reader has to know. The hook must be a no-op once the state is current.
    void set_before_access(std::function<void()> hook) { before_access_ = std::move(hook); }

    // Direct CPU↔backend read/write (for clear_slot, clone_slot, checkpoint/restore).
    void get_recurrent(uint32_t dn_idx, uint32_t slot, float* dst) const;
    void set_recurrent(uint32_t dn_idx, uint32_t slot, const float* src);
    void get_conv(uint32_t dn_idx, uint32_t slot, float* dst) const;
    void set_conv(uint32_t dn_idx, uint32_t slot, const float* src);

    // --- L2 session snapshot (OverwriteRecurrent lane) ---
    // Serialize / restore the full recurrent + conv state for one slot across
    // all DeltaNet layers. Authoritative — L2 skips prefill, so this state is
    // stored, never feed_tokens-rebuilt. deserialize validates layer count and
    // per-slot float widths fail-loud. Co-located section: DeltaNetStateSection.
    void serialize_slot(qinf::session::SnapshotWriter& w, uint32_t slot) const;
    void deserialize_slot(qinf::session::SnapshotReader& r, uint32_t slot);
    void write_span_state(qinf::session::SnapshotWriter& w, uint32_t slot) const override { serialize_slot(w, slot); }
    void read_span_state(qinf::session::SnapshotReader& r, uint32_t slot) override { deserialize_slot(r, slot); }

    // Allocate the staging buffers for passes of up to max_tokens rows over up
    // to max_slots slots (once; a second call with another size throws). Not
    // part of the state: never checkpointed, cloned or cleared.
    void enable_staging(uint32_t max_tokens, uint32_t max_slots = 1);
    // Staging of layer dn_idx for the pass's slot number `group`, whose tokens
    // start at row `row0`. Throws unless enable_staging ran.
    DeltaNetStage stage(uint32_t dn_idx, uint32_t group = 0, uint32_t row0 = 0) const;
    uint32_t staging_max_tokens() const { return staging_max_; }

    // Allocate the replay buffers for passes of up to max_tokens rows of one slot at a
    // time (once; another size throws). Not part of the state, like the staging.
    void enable_replay(uint32_t max_tokens);
    DeltaNetReplay replay(uint32_t dn_idx) const;
    size_t replay_bytes() const { return replay_buf_ ? ggml_backend_buffer_get_size(replay_buf_.get()) : 0; }
    // Start a chain of replaying passes from the state as it is: the slot's conv
    // window becomes columns [0, conv_kernel-1) of the replay buffers.
    void seed_replay(uint32_t slot);

    // Zero all state across all layers for the given slot.
    void clear_slot(uint32_t slot);

    // Copy all state from src_slot to dst_slot across all layers.
    void clone_slot(uint32_t src_slot, uint32_t dst_slot);

    uint32_t n_dn_layers()     const { return hp_.n_dn_layers; }
    uint32_t n_slots_count()   const { return hp_.n_slots; }
    size_t   rec_slot_floats() const { return rec_slot_floats_; }
    size_t   conv_slot_floats() const { return conv_slot_floats_; }
    uint32_t head_k_dim()      const { return hp_.head_k_dim; }
    uint32_t num_v_heads()     const { return hp_.num_v_heads; }
    uint32_t conv_kernel()     const { return hp_.conv_kernel; }

private:
    Hparams  hp_;
    size_t   rec_slot_floats_;    // head_v_dim * head_k_dim * num_v_heads
    size_t   conv_slot_floats_;   // (conv_kernel - 1) * conv_channels

    std::unique_ptr<ggml_context,       void(*)(ggml_context*)>          ctx_;
    std::unique_ptr<ggml_backend_buffer, void(*)(ggml_backend_buffer*)>  buf_;

    uint32_t staging_max_ = 0;
    uint32_t staging_slots_ = 0;
    std::unique_ptr<ggml_context,        void(*)(ggml_context*)>        stage_ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, void(*)(ggml_backend_buffer*)> stage_buf_{nullptr, ggml_backend_buffer_free};
    std::vector<DeltaNetStage> stages_;       // [n_dn_layers] once enabled

    std::unique_ptr<ggml_context,        void(*)(ggml_context*)>        replay_ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, void(*)(ggml_backend_buffer*)> replay_buf_{nullptr, ggml_backend_buffer_free};
    std::vector<DeltaNetReplay> replays_;     // [n_dn_layers] once enabled
    std::function<void()> before_access_;

    std::vector<ggml_tensor*> rec_tensors_;   // [n_dn_layers]: [rec_slot_floats, n_slots]
    std::vector<ggml_tensor*> conv_tensors_;  // [n_dn_layers]: [conv_slot_floats, n_slots]

    struct Checkpoint {
        int   seq_id = -1;
        bool  valid  = false;
        // CPU-side snapshots of all-layers state for one slot
        std::vector<std::vector<float>> rec;   // [n_dn_layers][rec_slot_floats]
        std::vector<std::vector<float>> conv;  // [n_dn_layers][conv_slot_floats]
    };
    std::vector<Checkpoint>   checkpoints_;
    std::vector<CheckpointId> free_ids_;

    void init_storage();
    void validate_slot(uint32_t slot, const char* caller) const;
    void validate_checkpoint(CheckpointId id, const char* caller) const;
};

// L2 OverwriteRecurrent section: serializes one slot's full DeltaNet state.
class DeltaNetStateSection : public qinf::session::SnapshotSection {
public:
    DeltaNetStateSection(DeltaNetState& state, uint32_t slot)
        : state_(state), slot_(slot) {}
    qinf::session::SectionId id() const override {
        return qinf::session::kDeltaNetStateSectionId;
    }
    qinf::session::StateLane lane() const override {
        return qinf::session::StateLane::OverwriteRecurrent;
    }
    void write(qinf::session::SnapshotWriter& w) const override {
        state_.serialize_slot(w, slot_);
    }
    void read(qinf::session::SnapshotReader& r) override {
        state_.deserialize_slot(r, slot_);
    }

private:
    DeltaNetState& state_;
    uint32_t       slot_;
};
