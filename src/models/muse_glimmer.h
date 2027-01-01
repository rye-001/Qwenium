#pragma once
// muse_glimmer.h — Muse Glimmer 1.5 (30B, Meta) model recipe, text only.
//
// 52 equal layers: attention, then a dense SwiGLU network, each between two RMS
// norms (before and after, like Gemma 3). What is its own:
//   1. A gate on the attention output: sigmoid(attn_gate @ x) times the output,
//      element by element, before the output projection. x = the normed input of
//      the attention half.
//   2. The norms AFTER each half use their own epsilon (1e-8).
//   3. The token embeddings are RMS-normed without a weight, not scaled.
//   4. The logits are scaled (muse-glimmer.logit_scale), then soft-capped.
//   5. Three layers in four see only the last `sliding_window` tokens, every
//      fourth sees everything (sliding_window_pattern). Only the window layers
//      rotate Q and K by position: the others have no notion of position.
//   6. 32 query heads share 2 K/V heads.
//   7. RoPE turns neighbouring dims as pairs (ggml's NORMAL layout, as in
//      Llama), not the two halves (NEOX) like every other recipe here.
//
// All of it is composed here from the shared modules (norm, attention, ffn): no
// layer module knows Muse. One block function serves prefill and decode, so the
// two cannot drift.
//
// State: the layers that see everything keep every K/V row (kv_cache_), the
// window layers the rows their window can still need (window_kv_). So a slot
// rewinds freely only a little way; further back it needs a checkpoint, as a
// recurrent model does (checkpointed_states). Every slot of a pass attends its
// own rows: nothing is gathered over slots.
//
// Speed, on GPUs with matrix units (asked at load): from 129 tokens on the matrices
// are unpacked once per pass and multiplied in whole numbers, and with F16 rows
// attention works by a rule instead of a mask. A pass that is looked into
// (reads_intermediates) and everything else takes ggml's kernels.
//
// Guesses: a check is a pass over the guessed tokens that returns every
// position's scores (verify_tokens); the commit moves the K/V position back to
// the last right one, there is no other state. LayerInput taps give the DFlash2
// drafter the residual stream entering its layers.
//
// Responsibility: residual stream and layer composition of Muse Glimmer.
// Public surface: MuseGlimmerConfig, validate_muse_glimmer_inventory,
//   MuseGlimmerForwardPass (ForwardPassBase).
// Reference: llama.cpp src/models/muse-glimmer.cpp.
// Unit test: tests/unit/test_muse_glimmer.cpp

#include "forward_pass_base.h"
#include "i_feature_taps.h"
#include "../layers/rotated_matrix.h"
#include "../state/kv_cache_simple.h"
#include "../state/kv_cache_window.h"
#include "../loader/tokenizer_config.h"

#include <memory>
#include <vector>

struct ModelMetadata;

struct MuseGlimmerConfig {
    uint32_t n_layers;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_embd_head;     // key / value length per head
    uint32_t hidden_dim;
    uint32_t context_len;
    float    rms_norm_eps;    // every norm except the two after the halves
    float    rope_base;
    float    logit_scale;
    float    final_softcap;   // 0 = off
    uint32_t sliding_window;
    std::vector<uint32_t> layer_window;   // per layer: sliding_window, or 0 = sees everything

    // Reads the GGUF keys. Throws std::runtime_error naming key, expected and
    // actual value when one is missing or outside what this recipe computes.
    static MuseGlimmerConfig from_metadata(const ModelMetadata& meta);
};

TokenizerConfig muse_glimmer_tokenizer_config();

// Throws std::runtime_error naming the first missing tensor.
void validate_muse_glimmer_inventory(const ModelMetadata& meta);

class MuseGlimmerForwardPass : public ForwardPassBase, public IFeatureTaps {
public:
    MuseGlimmerForwardPass(const Model& model, const ModelMetadata* metadata,
                           uint32_t context_len, uint32_t max_batch_size = 1,
                           ggml_type kv_type = GGML_TYPE_F32);

    ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& tokens,
                                     int pos, uint32_t slot_idx = 0,
                                     bool want_logits = true) override;
    ggml_cgraph* build_decoding_graph(const std::vector<int32_t>& tokens,
                                      const std::vector<uint32_t>& slots,
                                      const std::vector<int32_t>& positions) override;

    bool feed_tokens_supported() const override { return true; }
    // Attention only: a chunk boundary changes nothing but the batch size.
    bool supports_chunked_prefill() const override { return true; }
    bool supports_flash_attn() const override { return true; }

    // Guesses, of one slot or of two in one pass. 16: ggml's kernels for few rows end there.
    static constexpr uint32_t kMaxVerify = 16, kMaxVerifySlots = 2;
    bool supports_copy_speculation() const override { return true; }
    uint32_t max_verify_tokens() const override { return kMaxVerify; }
    std::vector<float> verify_tokens(const std::vector<int32_t>& tokens, uint32_t slot,
                                     ggml_backend_sched_t scheduler) override;
    void commit_verified(uint32_t keep, uint32_t slot, ggml_backend_sched_t scheduler) override;
    uint32_t max_verify_slots() const override { return kMaxVerifySlots; }
    std::vector<float> verify_batch(const std::vector<VerifyRequest>& requests, ggml_backend_sched_t scheduler) override;
    void commit_batch(const std::vector<uint32_t>& keep, ggml_backend_sched_t scheduler) override;
    // Second options need attention by rule: a GPU with matrix units and enough rows in the slot.
    bool can_verify_branches(uint32_t slot) const override;
    void commit_paths(const std::vector<std::vector<uint32_t>>& paths, ggml_backend_sched_t scheduler) override;

    bool supports_feature_tap(FeatureTapKind kind) const override { return kind == FeatureTapKind::LayerInput; }
    void enable_feature_taps(FeatureTapKind kind, const std::vector<uint32_t>& layers, uint32_t ring_rows) override;
    FeatureRing* feature_ring() override { return taps_.get(); }

    void advance_cache(uint32_t n_tokens, uint32_t slot_idx) override {
        if (taps_) taps_->write(slot_idx, kv_cache_->get_pos(slot_idx), n_tokens);
        kv_cache_->advance(n_tokens, slot_idx);
        if (window_kv_) window_kv_->advance(n_tokens, slot_idx);
    }
    void clear_slot(uint32_t slot_idx) override {
        forget_check(slot_idx);
        if (taps_) taps_->clear(slot_idx);
        kv_cache_->clear_slot(slot_idx);
        if (window_kv_) window_kv_->clear_slot(slot_idx);
    }
    void set_cache_pos(uint32_t pos, uint32_t slot_idx) override {
        forget_check(slot_idx);   // says itself where the slot stands
        if (window_kv_) window_kv_->set_pos(pos, slot_idx);   // refuses a rewind whose rows are gone
        if (taps_) taps_->rewind(slot_idx, pos);
        kv_cache_->set_pos(pos, slot_idx);
    }
    uint32_t get_cache_pos(uint32_t slot_idx) const override { return kv_cache_->get_pos(slot_idx); }
    void clone_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens) override {
        if (taps_) taps_->clear(dst_slot);
        kv_cache_->clone_slot(src_slot, dst_slot, n_tokens);
        if (window_kv_) window_kv_->clone_slot(src_slot, dst_slot, n_tokens);
    }
    // Rows written from outside (the conversation store) carry no features.
    void restore_token_history(uint32_t slot, uint32_t /*first_row*/, const std::vector<int32_t>& /*tokens*/) override {
        if (taps_) taps_->clear(slot);
    }

    // Not snapshot_kv_cache(): the session and prefix files know no window, and
    // without it they are refused by name.
    std::vector<CheckpointedState*> checkpointed_states() override {
        if (window_kv_) return {window_kv_.get()};
        return {};
    }
    bool supports_conversation_store() const override { return true; }
    std::vector<KvRowStore*> row_stores() override {
        std::vector<KvRowStore*> out = {kv_cache_.get()};
        if (window_kv_) out.push_back(window_kv_.get());
        return out;
    }

private:
    // What a pass is, beyond its tokens: slots[g] owns the next n[g] of them.
    struct Pass {
        std::vector<uint32_t> slots, n;
        bool                  rotated  = false;     // multiplies in whole numbers
        bool                  flash    = false;     // how attention with a mask runs
        // Masks of the full and of the window layers, [columns, tokens of the pass];
        // null: attention by rule. A slot takes its own rows and first columns.
        ggml_tensor*          full_mask   = nullptr;
        ggml_tensor*          window_mask = nullptr;
        ggml_tensor*          tap_cols = nullptr;   // where this pass's rows go in the feature ring
    };
    simple_kv_cache* cache_of(uint32_t window) { return window ? window_kv_->cache() : kv_cache_.get(); }
    // Room in the window, then by rule or with masks: as every slot of the pass allows.
    void prepare(ggml_cgraph* gf, Pass& pass);
    ggml_tensor* build_mask(ggml_cgraph* gf, const Pass& pass, uint32_t window);
    ggml_tensor* build_slot_attention(ggml_cgraph* gf, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, uint32_t il, const Pass& pass);

    // Embedding lookup and the weightless norm.
    ggml_tensor* build_input(ggml_cgraph* gf, const std::vector<int32_t>& tokens);
    ggml_tensor* build_block(ggml_cgraph* gf, ggml_tensor* inpL, ggml_tensor* inp_pos,
                             uint32_t il, uint32_t n_tokens, const Pass& pass);
    // The input for the rows of a pass that go into the ring; null without taps.
    ggml_tensor* build_tap_cols(ggml_cgraph* gf, uint32_t n_tokens, uint32_t slot_idx, uint32_t first_row);
    // A check awaiting its commit: rows [first, first + n) of `slot`.
    struct Check { uint32_t slot, first, n; };
    // While the graph of a check with second options is built: per token of the pass, which tokens of
    // its slot it sees (build_causal_attention). Empty = rows.
    std::vector<uint16_t> branches_;
    // Throws when `slot` still waits for its commit.
    void require_settled(uint32_t slot, const char* what) const;
    void forget_check(uint32_t slot) {
        for (size_t g = unsettled_.size(); g-- > 0;)
            if (unsettled_[g].slot == slot) unsettled_.erase(unsettled_.begin() + static_cast<std::ptrdiff_t>(g));
    }

    MuseGlimmerConfig                config_;
    uint32_t                         n_slots_;
    std::unique_ptr<simple_kv_cache> kv_cache_;         // the layers that see everything
    std::unique_ptr<WindowKvCache>   window_kv_;        // the others; null when there are none
    std::vector<int>                 cache_layer_;      // per layer its place in its cache
    std::vector<ggml_tensor*>        post_attn_norm_;   // blk.N.post_attention_norm.weight
    std::vector<ggml_tensor*>        post_ffn_norm_;    // blk.N.post_ffw_norm.weight

    std::unique_ptr<FeatureRing> taps_;          // null = off: no node, no memory
    std::vector<int32_t>         tap_of_layer_;  // per layer its place in the ring, -1 = not tapped
    std::vector<Check>           unsettled_;     // in the order of the pass

    // Reading many tokens: a layer's matrices in whole numbers, unpacked once per
    // pass (layers/rotated_matrix, OnTheWay). Null where the backend cannot.
    enum Matrix : size_t { kQ, kK, kV, kAttnGate, kAttnOut, kFfnGate, kFfnUp, kFfnDown, kMatrices };
    void rotate_matrices();
    const RotatedMatrix& rotated(uint32_t il, Matrix m) const { return rotated_->at(il * kMatrices + m); }
    std::unique_ptr<RotatedMatrices> rotated_;

    // Attention by rule, 16 query heads reading the rows of their K/V head together
    // (layers/attention, build_causal_attention). False where the backend cannot.
    bool causal_attention_ = false;
};
