#pragma once
// qwen4.h — Forward pass for Qwen4 (GGUF architecture "qwen4exp";
// Qwen4-35B-A3B, 2026-12).
//
// Architecture: the Qwen 3.5-family layout — 40 layers, every 4th full
//   (gated) attention, the rest Gated DeltaNet, every layer routed MoE (256
//   experts, top-8, shared expert), M-RoPE — under three changes:
//
//   1. Hyper-connections (layers/hyper_connection): the residual is 4 parallel
//      streams [n_embd, 4, T]. A low-rank gated mixer replaces each pre-norm;
//      a learned scatter replaces each residual add; the last mixer is the
//      output norm (no output_norm.weight).
//   2. An n-gram hash embedding at layer 1 (layers/ngram_embedding,
//      graph_inputs/ngram_rows_input): 16 rows of a 160 M × 128 table per
//      token, host-mapped (never copied to Metal), plus a dilated conv whose
//      9-token history is per-slot state.
//   3. DeltaNet's output gate is sigmoid, not silu (DeltaNetOutGate::Sigmoid).
//
//   The token mixer and FFN are qwen35_family's (build_qwen35_mixer_*,
//   build_qwen35_ffn — D1); this recipe owns only the residual wiring.
//
// DENSE-ONLY (user decision 2026-12-05). The full layers are QSA in the
//   checkpoint: a lightning indexer keeps each query's top 2048 tokens. With
//   ≤ 2048 visible tokens every token is kept, so plain causal attention is the
//   same computation; above that it is not. The constructor refuses
//   context_len > attention.indexer.top_k rather than silently attend densely.
//   QSA (indexer cache + selection) is the planned second step.
//
// Not yet supported, fail-loud: images, the NextN/MTP head (held out of the
//   stack), speculative rollback and slot snapshots (snapshot_recurrent throws:
//   the n-gram conv history is a second recurrent state the single-DeltaNetState
//   rollback paths would not restore), the persistent decode graph, flash attention.
//
// State owned:
//   simple_kv_cache  — 10 attention layers
//   DeltaNetState    — 30 DeltaNet layers (recurrent + conv)
//   DeltaNetState    — 1 conv-only row: the n-gram conv history, [hc·n_embd × 9]
//                      per slot (D4's "second conv row"; its recurrent part is a
//                      single unused float — it reuses DeltaNetState for the
//                      backend buffer and clear/clone, nothing else)
//   NgramHistory     — per slot, the token id at each KV row (host)
//
// Reference: llama.cpp src/models/qwen4exp.cpp (b13015).

#include "forward_pass_base.h"
#include "qwen35.h"                 // Qwen35Config
#include "../layers/hyper_connection.h"
#include "../layers/ngram_embedding.h"
#include "../layers/moe.h"
#include "../state/kv_cache_simple.h"
#include "../state/deltanet_state.h"
#include "../graph_inputs/ngram_rows_input.h"
#include "../graph_inputs/mrope_positions_input.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

void validate_qwen4_inventory(const ModelMetadata& meta);

struct Qwen4Config {
    Qwen35Config    base;             // the family layout (keys under "qwen4exp.")
    uint32_t        hc            = 0;  // hyper_connection.count (4)
    uint32_t        hc_low_rank   = 0;  // hyper_connection.low_rank (256)
    uint32_t        indexer_top_k = 0;  // attention.indexer.top_k (2048) — the dense-only ceiling
    uint32_t        ngram_layer   = 0;  // ple.layers[0] (1)
    uint32_t        ngram_kernel  = 0;  // ple.conv_kernel (4)
    uint32_t        ngram_head_dim = 0; // embedding_length_per_layer_input (128)
    NgramHashParams hash;

    static Qwen4Config from_metadata(const ModelMetadata& meta);
};

class Qwen4ForwardPass : public ForwardPassBase {
public:
    Qwen4ForwardPass(const Model&         model,
                     const ModelMetadata* metadata,
                     uint32_t             context_len,
                     uint32_t             max_batch_size = 1,
                     ggml_type            kv_type = GGML_TYPE_F32);
    ~Qwen4ForwardPass() override = default;

    int n_pos_per_token() const {
        return cfg_.base.mrope_sections.active ? MRopePositionsInput::kComponents : 1;
    }

    ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& tokens, int pos,
                                     uint32_t slot_idx = 0, bool want_logits = true) override;
    ggml_cgraph* build_decoding_graph(const std::vector<int32_t>& tokens,
                                      const std::vector<uint32_t>& slots,
                                      const std::vector<int32_t>&  positions) override;

    bool feed_tokens_supported() const override { return true; }

    void advance_cache(uint32_t n_tokens, uint32_t slot_idx) override {
        kv_cache_->advance(n_tokens, slot_idx);
    }
    void clear_slot(uint32_t slot_idx) override {
        kv_cache_->clear_slot(slot_idx);
        dn_state_->clear_slot(slot_idx);
        ngram_state_->clear_slot(slot_idx);
        ngram_history_.clear_slot(slot_idx);
    }
    void set_cache_pos(uint32_t pos, uint32_t slot_idx) override {
        kv_cache_->set_pos(pos, slot_idx);
    }
    uint32_t get_cache_pos(uint32_t slot_idx) const override {
        return kv_cache_->get_pos(slot_idx);
    }
    void clone_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens) override {
        kv_cache_->clone_slot(src_slot, dst_slot, n_tokens);
        dn_state_->clone_slot(src_slot, dst_slot);
        ngram_state_->clone_slot(src_slot, dst_slot);
        ngram_history_.clone_slot(src_slot, dst_slot, n_tokens);
    }

    simple_kv_cache* snapshot_kv_cache() override { return kv_cache_.get(); }
    DeltaNetState* snapshot_recurrent() override {
        throw std::runtime_error(
            "qwen4exp: snapshot_recurrent expected a single recurrent state, actual two "
            "(DeltaNet + the n-gram conv history) — speculative rollback and slot snapshots "
            "are not supported for Qwen4 yet");
    }

private:
    // Raw per-layer weights; views of merged tensors are made per graph.
    struct LayerWeights {
        TransformerBlock blk;               // attention / DeltaNet / MoE fields used by qwen35_family
        ggml_tensor*     qkv_gate   = nullptr;  // merged [n_embd, qkv + z]   (DeltaNet), or null
        ggml_tensor*     beta_alpha = nullptr;  // merged [n_embd, 2·v_heads] (DeltaNet), or null
        HcWeights        hc_attn;
        HcWeights        hc_ffn;
    };

    void bind_weights();
    // blk with the merged DeltaNet projections split into views (in the graph ctx).
    TransformerBlock block_for(uint32_t il);
    // The [n_embd, hc] view of a stored [n_embd·hc] gamma.
    HcWeights hc_view(const HcWeights& w);
    NgramWeights ngram_view();
    NgramShape   ngram_shape() const;
    ggml_tensor* build_layers(ggml_cgraph* gf, ggml_tensor* res, ggml_tensor* inp_pos,
                              ggml_tensor* ngram_emb, bool decode, uint32_t n_tok,
                              uint32_t slot_idx, const std::vector<uint32_t>& slots,
                              const std::vector<int32_t>& positions,
                              ggml_tensor* kq_mask, ggml_tensor* gather_indices);

    Qwen4Config cfg_;
    uint32_t    n_main_layers_ = 0;
    std::vector<int32_t> kv_layer_map_;
    std::vector<int32_t> dn_layer_map_;
    MoELayer::Hparams moe_hp_;

    std::vector<LayerWeights> layers_;
    HcWeights    hc_head_;
    NgramWeights ngram_w_;

    std::unique_ptr<simple_kv_cache> kv_cache_;
    std::unique_ptr<DeltaNetState>   dn_state_;
    std::unique_ptr<DeltaNetState>   ngram_state_;
    NgramHistory                     ngram_history_;
};
