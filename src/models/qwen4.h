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
// QSA sparse attention (layers/qsa, E1–E5 2026-12-05): each full-attention
//   layer keeps a query's top 2048 tokens (512 blocks of 4, chosen by a
//   lightning indexer) plus its own partial block, read with
//   flash_attn_ext_rows from an F16 KV cache. Context up to 192 K per slot.
//
// Not yet supported, fail-loud: images, the NextN/MTP head (held out of the
//   stack), slot snapshots and the checkpoint-style speculative rollback
//   (snapshot_recurrent throws: the n-gram conv history is a second recurrent
//   state the single-DeltaNetState paths would not restore), flash attention.
//   Copy speculation is supported by deferred commit (verify_tokens /
//   commit_verified): the verify pass stages the recurrence inputs and conv
//   histories and writes neither state; the commit runs the recurrence over the
//   accepted prefix. The persistent decode graph
//   is supported at exact width (supports_persistent_decode).
//   The --chat-prefix-cache prompt-end rewind is supported: it goes through
//   recurrent_states(), which names both states (P5, 2026-12-06).
//
// State owned:
//   simple_kv_cache  — 10 attention layers (F16)
//   simple_kv_cache  — the QSA indexer cache (F16, K-only): raw indexer key
//                      per row, a block's pooled key in its last row
//   DeltaNetState    — 30 DeltaNet layers (recurrent + conv)
//   DeltaNetState    — 1 conv-only row: the n-gram conv history, [hc·n_embd × 9]
//                      per slot (D4's "second conv row"; its recurrent part is a
//                      single unused float — it reuses DeltaNetState for the
//                      backend buffer and clear/clone, nothing else)
//   NgramHistory     — per slot, the token id at each KV row (host)
//   FeatureRing      — only when a drafter asks (IFeatureTaps): the attention
//                      input of the tapped layers per position, a slot's range
//                      following the KV position. Off = no node, no memory.
//
// Reference: llama.cpp src/models/qwen4exp.cpp (b13015).

#include "forward_pass_base.h"
#include "i_feature_taps.h"
#include "i_mtp_head.h"
#include "i_short_list.h"
#include "graph_arena.h"
#include "kept_graphs.h"
#include "qwen35.h"                 // Qwen35Config
#include "../layers/hyper_connection.h"
#include "../layers/ngram_embedding.h"
#include "../layers/qsa.h"
#include "../layers/moe.h"
#include "../state/kv_cache_simple.h"
#include "../state/deltanet_state.h"
#include "../graph_inputs/ngram_rows_input.h"
#include "../graph_inputs/ngram_row_prefetch.h"
#include "../graph_inputs/mrope_positions_input.h"
#include "../graph_inputs/qsa_plan_input.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

void validate_qwen4_inventory(const ModelMetadata& meta);

struct Qwen4Config {
    Qwen35Config    base;             // the family layout (keys under "qwen4exp.")
    uint32_t        hc            = 0;  // hyper_connection.count (4)
    uint32_t        hc_low_rank   = 0;  // hyper_connection.low_rank (256)
    uint32_t        indexer_top_k = 0;  // attention.indexer.top_k (2048 tokens kept per query)
    uint32_t        indexer_heads = 0;  // attention.indexer.head_count (4)
    uint32_t        indexer_dim   = 0;  // attention.indexer.key_length (128)
    uint32_t        kpool         = 0;  // attention.compress_ratios (4): QSA block size
    uint32_t        ngram_layer   = 0;  // ple.layers[0] (1)
    uint32_t        ngram_kernel  = 0;  // ple.conv_kernel (4)
    uint32_t        ngram_head_dim = 0; // embedding_length_per_layer_input (128)
    NgramHashParams hash;

    static Qwen4Config from_metadata(const ModelMetadata& meta);
};

class Qwen4ForwardPass : public ForwardPassBase, public IFeatureTaps, public IMtpHead, public IShortList {
public:
    Qwen4ForwardPass(const Model&         model,
                     const ModelMetadata* metadata,
                     uint32_t             context_len,
                     uint32_t             max_batch_size = 1,
                     ggml_type            kv_type = GGML_TYPE_F32);
    ~Qwen4ForwardPass() override;

    // E5: flash_attn_ext_rows reads F16 (or quantized) K/V; an F32 cache would be converted on
    // every step, so F32 is stored as F16. Registered too (model_registry.h, stored_kv_type).
    static ggml_type stored_kv_type(ggml_type requested) {
        return requested == GGML_TYPE_F32 ? GGML_TYPE_F16 : requested;
    }

    int n_pos_per_token() const {
        return cfg_.base.mrope_sections.active ? MRopePositionsInput::kComponents : 1;
    }

    ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& tokens, int pos,
                                     uint32_t slot_idx = 0, bool want_logits = true) override;
    ggml_cgraph* build_decoding_graph(const std::vector<int32_t>& tokens,
                                      const std::vector<uint32_t>& slots,
                                      const std::vector<int32_t>&  positions) override;

    bool feed_tokens_supported() const override { return true; }

    // Persistent decode graph at EXACT width (no padding, so bit-identical to
    // the per-step rebuild): every per-step quantity is a graph-input value
    // refilled each step — tokens, positions, n-gram rows, and the QSA plan
    // (QsaPlanInput recomputes it from the StepContext). What changes the graph
    // itself is the QSA plan's SIZES, which decode_shape_key returns.
    bool supports_persistent_decode() const override { return true; }
    DecodeShapeKey decode_shape_key(const std::vector<uint32_t>& slots,
                                    const std::vector<int32_t>& positions) override;
    void verify_decode_graph_shape(ggml_cgraph* gf, const DecodeShapeKey& key) override;
    // Text-only, so no image span can straddle a chunk (E2).
    bool supports_chunked_prefill() const override { return true; }
    // With streamed experts every chunk above the store's short path reads all layers' experts
    // from the SSD, 34 GB for Q8_0, whatever its length; at 4,096 tokens the GPU's own work hides
    // that. 8,192 tokens behind 8 K, Q8_0, 16 GB cache, M5 Pro: 799 tok/s in chunks of 2,048,
    // 1,431 of 4,096, 1,564 of 8,192; compute buffer 0.5, 1.1, 2.2 GB. Not with the MTP head: its
    // ring of residuals is sized for chunks of 2,048 (server/engine_adapter.h, kMtpRingRows).
    static constexpr size_t kStreamedPrefillChunk = 4096;
    size_t prefill_chunk() const override { return expert_banks_ && !mtp_ring_ ? kStreamedPrefillChunk : kPrefillChunk; }
    // Its n-gram table rows are paged in while the chunk before it is on the GPU.
    void announce_next_chunk(const std::vector<int32_t>& tokens, uint32_t slot, int pos) override {
        next_chunk_ = {tokens, slot, pos};
    }

    bool supports_copy_speculation() const override { return true; }
    bool supports_conversation_store() const override { return true; }
    uint32_t max_verify_tokens() const override { return kMaxVerify; }
    // Allocate what a verify pass needs now (it is otherwise created by the first verify): the
    // staging buffers and the kept check graphs, so a front end that checks memory at start counts them.
    void reserve_verify_staging() override;
    KeptVerifyStats kept_verify_stats() const override;
    // Test hook: off builds every verify graph anew at exact sizes, as a prefill does. Same bits either way.
    void set_keep_verify_graphs(bool on) { settle(); keep_checks_ = on; if (!on) kept_.reset(); }
    // Test hook, before the first verify: off commits every verify in a pass of its own.
    void set_replay_commits(bool on) { settle(); replay_commits_ = on; kept_.reset(); }
    std::vector<float> verify_tokens(const std::vector<int32_t>& tokens, uint32_t slot,
                                     ggml_backend_sched_t scheduler) override;
    void commit_verified(uint32_t keep, uint32_t slot, ggml_backend_sched_t scheduler) override;

    // ── IShortList: kept check graphs only ─────────────────────────────────
    void set_short_list(const ShortListHead& head) override;
    bool can_verify_listed(uint32_t slot, uint32_t n) const override { return short_list_ && can_keep_check(slot, n); }
    Listed verify_tokens_listed(const std::vector<int32_t>& tokens, uint32_t slot, ggml_backend_sched_t scheduler) override;
    std::vector<float> whole_scores(ggml_backend_sched_t scheduler) override;

    uint32_t max_verify_slots() const override { return kMaxVerifySlots; }
    std::vector<float> verify_batch(const std::vector<VerifyRequest>& requests,
                                    ggml_backend_sched_t scheduler) override;
    void commit_batch(const std::vector<uint32_t>& keep, ggml_backend_sched_t scheduler) override;

    // ── IFeatureTaps: AttnInput = the layer's HcMix.mixed ──────────────────
    bool supports_feature_tap(FeatureTapKind kind) const override { return kind == FeatureTapKind::AttnInput; }
    void enable_feature_taps(FeatureTapKind kind, const std::vector<uint32_t>& layers,
                             uint32_t ring_rows) override;
    FeatureRing* feature_ring() override { return taps_.get(); }

    // ── IMtpHead: the NextN block as a drafter (qwen4_mtp.cpp) ─────────────
    bool has_mtp_head() const override { return cfg_.base.has_mtp_head(); }
    void enable_mtp_head(uint32_t ring_rows) override;
    bool mtp_head_enabled() const override { return mtp_ring_ != nullptr; }
    size_t mtp_head_bytes() const override;
    size_t mtp_compute_bytes() const override;
    uint32_t mtp_valid_rows(uint32_t slot) const override;
    uint32_t mtp_lag(uint32_t slot) const override;
    void mtp_catch_up(uint32_t slot) override;
    MtpRow mtp_first(uint32_t slot, int32_t pending, bool want_hidden) override;
    MtpRow mtp_next(uint32_t slot, int32_t token, const std::vector<float>& hidden, uint32_t row) override;
    // Test hook: head cache rows [0, rows) of `slot` as floats: K/V keys, V values,
    // indexer keys (raw, and pooled in each block's last row). F16 or F32 caches only.
    std::vector<std::vector<float>> mtp_dump(uint32_t slot, uint32_t rows) const;
    // Test hook: forget every head row of `slot` (the next catch-up recomputes them from the ring).
    void mtp_discard(uint32_t slot) { mtp_forget(slot, 0); }
    // Test hook: the residual ring's rows [first, end) of `slot` (must still be in the ring).
    std::vector<float> mtp_residuals(uint32_t slot, uint32_t first, uint32_t end) const;
    std::vector<float> mtp_residual(uint32_t slot, uint32_t row) const override;
    void mtp_set_residual(uint32_t slot, uint32_t row, const std::vector<float>& residual) override;
    uint32_t mtp_row_limit() const override { return kv_cache_->get_n_ctx_max(); }
    uint32_t mtp_hidden_width() const override { return cfg_.hc * static_cast<uint32_t>(meta_.embedding_length); }

    void advance_cache(uint32_t n_tokens, uint32_t slot_idx) override {
        if (taps_) taps_->write(slot_idx, kv_cache_->get_pos(slot_idx), n_tokens);
        if (mtp_ring_) mtp_ring_->write(slot_idx, kv_cache_->get_pos(slot_idx), n_tokens);
        kv_cache_->advance(n_tokens, slot_idx);
        // A prefill chunk (more rows than a verify pass takes): the head follows at
        // once, so the ring never holds more unseen rows than one chunk.
        // (A pass whose tokens were never recorded, the scheduler's worst-case reserve,
        // has nothing to follow.)
        if (mtp_ring_ && n_tokens > kMaxVerify && ngram_history_.at(slot_idx, kv_cache_->get_pos(slot_idx) - 1) >= 0)
            mtp_catch_up(slot_idx);
    }
    void clear_slot(uint32_t slot_idx) override {
        // A cleared slot's pending verify is moot; the others stay pending.
        bool all_cleared = true;
        for (Staged& s : staged_) {
            if (s.slot == slot_idx) s.cleared = true;
            all_cleared = all_cleared && s.cleared;
        }
        if (all_cleared) staged_.clear();
        if (unsettled_.keep > 0 && unsettled_.slot == slot_idx) unsettled_ = {};
        if (row_step_ > 0) fresh_.at(slot_idx) = true;   // the next conversation may need less room
        kv_cache_->clear_slot(slot_idx);
        idx_cache_->clear_slot(slot_idx);
        dn_state_->clear_slot(slot_idx);
        ngram_state_->clear_slot(slot_idx);
        ngram_history_.clear_slot(slot_idx);
        if (taps_) taps_->clear(slot_idx);
        mtp_forget(slot_idx, 0);
    }
    void set_cache_pos(uint32_t pos, uint32_t slot_idx) override {
        if (taps_) taps_->rewind(slot_idx, pos);
        if (mtp_ring_) mtp_ring_->rewind(slot_idx, pos);
        mtp_forget(slot_idx, pos);
        kv_cache_->set_pos(pos, slot_idx);
    }
    uint32_t get_cache_pos(uint32_t slot_idx) const override {
        return kv_cache_->get_pos(slot_idx);
    }
    // Room per slot (qwen4_rows.cpp).
    bool grow_slots_by(uint32_t step) override;
    void make_room(uint32_t slot, uint32_t rows) override;
    const SlotRows& slot_rows() const { return slot_rows_; }
    // "" = the slot may grow; else why not: what growing takes and 1 GiB to spare must be available.
    static std::string slot_room_refusal(uint32_t slot, uint32_t have, uint32_t want, uint64_t need_bytes, uint64_t available_bytes);
    // Available memory without the model's own pages: under --mmap-weights a server that slept has let go of them, macOS
    // counts them as available, and the pass that follows takes them all back. Asleep = the Mac holds less wired than they are.
    static uint64_t available_beside_weights(uint64_t available_bytes, uint64_t wired_bytes, uint64_t mapped_weight_bytes);

    void clone_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens) override {
        if (row_step_ > 0 && src_slot != dst_slot) fresh_.at(dst_slot) = true;
        make_room(dst_slot, n_tokens);
        kv_cache_->clone_slot(src_slot, dst_slot, n_tokens);
        idx_cache_->clone_slot(src_slot, dst_slot, n_tokens);
        dn_state_->clone_slot(src_slot, dst_slot);
        ngram_state_->clone_slot(src_slot, dst_slot);
        ngram_history_.clone_slot(src_slot, dst_slot, n_tokens);
        if (taps_) taps_->clear(dst_slot);
        mtp_clone(src_slot, dst_slot, n_tokens);
    }

    simple_kv_cache* snapshot_kv_cache() override { return kv_cache_.get(); }
    // Every row store a restore from disk must write: the KV and the indexer cache,
    // and with the MTP head on, the head's two. The list is part of the compat
    // header, so a node written with the head is never read without it, nor the
    // other way round. Their element types go into the same header through
    // path_tag(), so rows written while the indexer was F32, or while it kept
    // raw and pooled keys in two tables, are never read as today's rows.
    std::vector<simple_kv_cache*> snapshot_kv_caches() override {
        if (mtp_ring_) return {kv_cache_.get(), idx_cache_.get(), mtp_kv_.get(), mtp_idx_.get()};
        return {kv_cache_.get(), idx_cache_.get()};
    }
    void restore_token_history(uint32_t slot, uint32_t first_row,
                               const std::vector<int32_t>& tokens) override {
        if (taps_) taps_->clear(slot);   // rows written from outside carry no features
        mtp_restored(slot, first_row, tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i)
            ngram_history_.record(slot, static_cast<int64_t>(first_row + i), tokens[i]);
    }
    // Both recurrent states. The KV and indexer caches need no copy on a rewind:
    // rows past the cut are rewritten, a block re-pooled when it completes
    // again, and NgramHistory is keyed by row.
    std::vector<DeltaNetState*> recurrent_states() override {
        return {dn_state_.get(), ngram_state_.get()};
    }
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
        QsaAttnWeights   qsa;                   // full-attention layers only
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
                              const QsaPlanTensors& qsa);
    QsaAttnParams qsa_params() const;
    // Prompt chunks of kSharedReadingTokens and more read their K/V rows together (layers/qsa,
    // ggml_qsa_attn), when the backend can. Shorter passes fill too few tiles to gain; the verify
    // passes (at most kMaxVerify tokens) stay on the one-list-per-token kernel with the decode steps.
    static constexpr uint32_t kSharedReadingTokens = 32;
    bool shared_reading_ = false;
    // Prompt chunks of kOneVisitTokens and more visit an expert once for all its tokens
    // (layers/moe, ggml_moe_swiglu), when the backend can and the weights are resident.
    static constexpr uint32_t kOneVisitTokens = 256;
    bool one_visit_ = false;
    // Prompt chunks of kOneTripTokens and more mix the streams in one op and carry them as F16
    // from the n-gram layer on (layers/hyper_connection, ggml_hc_mix), when the backend can.
    static constexpr uint32_t kOneTripTokens = 32;
    bool one_trip_ = false;
    // Prompt chunks of kRotatedTokens and more multiply the input projections of a layer and its
    // shared expert in whole numbers (layers/rotated_matrix, ggml_mul_mat_rot), when the backend can
    // and the experts are resident. Second copies of those weights, 1.07 GB. The output projections
    // (ssm_out, attn_output) stay: their results are too small a sum of large parts.
    static constexpr uint32_t kRotatedTokens = 128;
    std::unique_ptr<RotatedMatrices> rotated_;
    std::vector<RotatedLayer> rotated_layers_;
    void rotate_matrices(ggml_backend_t backend);
    QsaPlanParams qsa_plan_params() const;
    // One KV row per decode token: the cache position of its slot. The step's
    // `positions` must equal it (text only: rope position == KV row).
    std::vector<uint32_t> decode_kv_rows(const std::vector<uint32_t>& slots,
                                         const std::vector<int32_t>& positions) const;

    // ── MTP head (qwen4_mtp.cpp); every member idle until enable_mtp_head ──
    struct MtpPass;
    // Slot's valid head rows drop to at most `rows` (a rewind, a clear, a restore).
    void mtp_forget(uint32_t slot, uint32_t rows);
    void mtp_clone(uint32_t src, uint32_t dst, uint32_t n_tokens);
    // Rows [first, first + n) of the head's caches were written from outside (a
    // restore from disk): they count as valid when they continue the valid ones.
    // The ring holds no residuals then; the caller sets the last one.
    void mtp_restored(uint32_t slot, uint32_t first, size_t n);
    void mtp_run(const MtpPass& pass, std::vector<float>* logits, std::vector<float>* hidden_out);
    // Head rows [valid, end) of `slot` from the trunk's residual ring; `pending`
    // (>= 0) is the token of the trunk's next, unfed row. logits/hidden, when
    // given, are the last row's.
    void mtp_advance(uint32_t slot, uint32_t end, int32_t pending,
                     std::vector<float>* logits, std::vector<float>* hidden_out);
    void mtp_bind_weights();
    // Writes the trunk's final residual rows of this pass into the head's ring.
    void mtp_write_ring(ggml_cgraph* gf, ggml_tensor* res, uint32_t n_tok, uint32_t slot_idx, bool decode);

    std::unique_ptr<FeatureRing>     mtp_ring_;    // null = off: no node, no memory; F32 residuals
    std::unique_ptr<simple_kv_cache> mtp_kv_;
    std::unique_ptr<simple_kv_cache> mtp_idx_;
    std::unique_ptr<GraphArena>      mtp_arena_;
    GraphInputSet                    mtp_inputs_;
    ggml_backend_sched_t             mtp_sched_ = nullptr;
    LayerWeights                     mtp_layer_;
    ggml_tensor *mtp_eh_proj_ = nullptr, *mtp_enorm_ = nullptr, *mtp_hnorm_ = nullptr;
    HcWeights                        mtp_head_hc_;
    std::vector<uint32_t>            mtp_valid_;   // per slot: head rows [mtp_first_, mtp_valid_) hold true inputs
    std::vector<uint32_t>            mtp_first_;   // per slot: 0, or where a partial start began
    uint32_t                         mtp_skipped_ = 0;   // rows ever started past (residuals missing), for the log

    Qwen4Config cfg_;
    uint32_t    n_main_layers_ = 0;
    ggml_type   kv_type_ = GGML_TYPE_F16;   // the trunk's K/V type; the head's follows it
    std::vector<int32_t> kv_layer_map_;
    std::vector<int32_t> dn_layer_map_;
    MoELayer::Hparams moe_hp_;

    std::vector<LayerWeights> layers_;
    HcWeights    hc_head_;
    NgramWeights ngram_w_;

    static constexpr uint32_t kMaxContext = 196608;   // 192 K per slot (E1 2026-12-05: 128 K)
    // The pending token plus up to 15 drafted. Above 16 rows ggml-metal runs
    // the dense weights through mul_mm, whose results differ from the narrower
    // kernels' by whole logit units on some positions (measured, K = 17).
    static constexpr uint32_t kMaxVerify = 16;
    // Threads that page in the n-gram table rows of a step (graph_inputs/ngram_row_prefetch).
    static constexpr int kNgramPrefetchThreads = 16;

    static constexpr uint32_t kMaxVerifySlots = 3;   // the cost table's reach

    // One-slot verify passes run on graphs kept by shape (run_kept_check): built with room for the next
    // kSpareBlocks QSA blocks, one per number of tokens, the least recently used rebuilt when the
    // conversation outgrows it. On 198 K recorded rounds 8 graphs with 256 spare blocks were ready for
    // 97 % of the one-slot rounds (6 % with exact sizes, 91 % with 64 blocks; 16 graphs added nothing).
    // Wider passes (long copies) are built each time: their logits would double the memory.
    static constexpr uint32_t kKeptChecks  = 8;
    static constexpr uint32_t kKeptTokens  = 8;
    static constexpr uint32_t kSpareBlocks = 256;
    static constexpr size_t   kKeptArenaBytes = 4 * 1024 * 1024;   // such a graph takes 2.6 MB; reserve_kept_checks checks it
    std::unique_ptr<KeptGraphs> kept_;
    bool keep_checks_ = true;
    bool keeping_     = false;   // set while a kept graph is built: room to grow, inputs refilled from each step
    struct KeptScope;
    bool can_keep_check(uint32_t slot, uint32_t n) const;
    void reserve_kept_checks();
    // Runs it; the caller reads the outputs. `listed`: with the short-list head instead of the whole one.
    ggml_cgraph* run_kept_check(const std::vector<int32_t>& tokens, uint32_t slot, bool listed);

    // What every one-slot verify does around its pass (checks, staging, the note for the commit).
    void verify_around(const std::vector<int32_t>& tokens, uint32_t slot, ggml_backend_sched_t scheduler,
                       const std::function<void()>& pass);

    // set_short_list: a kept check then has two forms, each under its own key.
    ShortListHead      short_list_;
    bool               listing_ = false;        // set with keeping_ while a check with the short-list head is built
    std::vector<float> listed_states_;          // the normed states of the last listed verify, for whole_scores

    // The requests of the verify pass awaiting its commit, in request order;
    // empty when none. row0: the request's first row in the pass. A one-token
    // request of a batch pass is not staged (the pass wrote its state).
    struct Staged { uint32_t slot = 0, base = 0, n = 0, row0 = 0; bool staged = true, cleared = false; };
    std::vector<Staged> staged_;
    bool   staging_ = false;   // set while the single-slot verify graph is built
    // The multi-slot pass under construction (verify_batch); null otherwise.
    const std::vector<Staged>* batch_ = nullptr;
    // The pass under construction reads a prompt: no decode step and no check of guesses.
    bool is_prompt_pass(bool decode) const { return !decode && !batch_ && !keeping_ && !staging_; }
    // The tables of an attention tap are extra memory here, rows x tokens x heads per armed layer, and the
    // scheduler never gives a buffer back: 2,048 tokens over 100 K rows would be 12 GB, wired. Refused
    // before anything is built. 512 MiB: 72 tokens over 100 K rows for one layer (user, 2026-12-31).
    static constexpr size_t kMaxTableBytes = 512ull * 1024 * 1024;
    void require_tables_fit(size_t n_tok, size_t n_rows) const;
    // Narrower than reads_intermediates: an attention tap computes its table beside the layer's own
    // steps (layers/qsa, write_weights), so a tapped pass keeps the fast ones and its scores' bits.
    bool plain_ops() const { return policy_.output_hidden || routing_capture_ != nullptr; }
    void commit_staged(const std::vector<uint32_t>& keep, ggml_backend_sched_t scheduler);

    // Commits that ride along (replay_commits_, kept check graphs only): commit_verified only
    // notes how many words were kept, and the slot's next check runs them ahead of its own
    // (DeltaNetReplay). It saves a GPU pass and a CPU-GPU round trip per round. Until then the
    // recurrent states are `keep` words behind the KV position; settle(), the commit as a pass
    // of its own, comes before every other pass and, through DeltaNetState::set_before_access,
    // before anyone reads or writes them from outside.
    struct Unsettled { uint32_t slot = 0, keep = 0; };   // keep 0: the states are current
    Unsettled unsettled_;
    bool      replay_commits_ = true;
    bool      replayed_ = false;          // the verify awaiting its commit left its words in the replay buffers
    uint32_t  replay_keep_ = 0;           // what the check about to run replays (ReplayRowsInput)
    ggml_backend_sched_t settle_sched_ = nullptr;   // the caller's, from the last verify
    void settle();
    // Fail-loud: no pass may touch a slot whose verify is uncommitted.
    void require_committed(const std::vector<uint32_t>& slots, const char* what) const;

    std::unique_ptr<simple_kv_cache> kv_cache_;
    std::unique_ptr<simple_kv_cache> idx_cache_;      // QSA indexer cache (E3), F16
    // Room per slot (qwen4_rows.cpp): the layout all row tables share. QsaPlanInput
    // holds a pointer to slot_rows_.
    std::vector<simple_kv_cache*> row_tables() const;
    void set_slot_rows(const SlotRows& next, bool keep);
    SlotRows          slot_rows_;
    uint32_t          row_step_ = 0;         // 0: every slot has all its room from the start
    std::vector<bool> fresh_;                // the slot was emptied since its room was last asked for
    bool              reserving_ = false;    // graphs are built to be measured, not run
    bool              rows_broken_ = false;
    std::unique_ptr<DeltaNetState>   dn_state_;
    std::unique_ptr<DeltaNetState>   ngram_state_;
    NgramHistory                     ngram_history_;
    // Pages in the n-gram table rows of a step ahead of the CPU gather; null when the table is not in host memory.
    std::unique_ptr<NgramRowPrefetch> ngram_prefetch_;
    // Starts that page-in for tokens whose rows are known before the graph is built.
    void prefetch_ngram_rows(const std::vector<int32_t>& tokens, const std::vector<uint32_t>& slots,
                             const std::vector<int64_t>& kv_rows);
    // The same for a prompt chunk, then, once its own rows are in, for the announced chunk behind it.
    void prefetch_chunk_rows(const std::vector<int32_t>& tokens, uint32_t slot, int pos);
    struct NextChunk {
        std::vector<int32_t> tokens;   // empty: nothing announced
        uint32_t             slot = 0;
        int                  pos  = 0;
    };
    NextChunk next_chunk_;             // announce_next_chunk's hint; the next prefill graph takes it

    std::unique_ptr<FeatureRing> taps_;          // null = off: no node, no memory
    std::vector<int32_t>         tap_of_layer_;  // [n_layers]: ring tensor, or -1
    uint32_t                     n_slots_ = 1;
};
