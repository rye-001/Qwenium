#include "qwen36.h"
#include "qwen35_family.h"
#include "engine/graph_compute.h"

#include "../layers/attention.h"
#include "../layers/deltanet.h"
#include "../layers/ffn.h"
#include "../qinf_error.h"
#include "../graph_inputs/tokens_input.h"
#include "../graph_inputs/positions_input.h"
#include "../graph_inputs/attn_mask_input.h"
#include "../graph_inputs/gather_indices_input.h"
#include "../graph_inputs/kv_write_indices_input.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <memory>

// ── Qwen35MoEConfig::from_metadata ───────────────────────────────────────────


// ── Constructor ──────────────────────────────────────────────────────────────

Qwen36ForwardPass::Qwen36ForwardPass(
    const Model&    model,
    const ModelMetadata* metadata,
    uint32_t             context_len,
    uint32_t             max_batch_size,
    ggml_type            kv_type)
    : ForwardPassBase(model, metadata)
{
    const auto& m = *metadata;

    // Construct the typed config; validates qwen35moe-specific invariants.
    cfg_ = Qwen35MoEConfig::from_metadata(m);

    // Cache attention hparams — these never change per token.
    n_embd_head_ = static_cast<int>(m.attention_key_length);   // 256
    n_head_       = static_cast<int>(m.attention_head_count);   // 16
    n_head_kv_    = static_cast<int>(m.attention_head_count_kv);// 2
    n_rot_        = static_cast<int>(cfg_.rope_dimension_count); // 64 (partial)

    // MoE hparams — same for every layer.
    moe_hp_ = MoELayer::Hparams{
        static_cast<int>(cfg_.expert_count),             // 256
        static_cast<int>(cfg_.expert_used_count),        // 8
        static_cast<int>(cfg_.expert_feed_forward_length), // 512
        true                                             // has_shared_expert
    };

    // Main decode stack excludes the trailing NextN/MTP head block(s), which
    // are bound (model.cpp) but not executed here (docs/plan-mtp-decode.md §4).
    n_main_layers_ = m.block_count - cfg_.nextn_predict_layers;

    // Build physical→logical layer index maps over the main stack only.
    kv_layer_map_.assign(n_main_layers_, -1);
    dn_layer_map_.assign(n_main_layers_, -1);
    int kv_idx = 0, dn_idx = 0;
    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        if (cfg_.is_full_attention_layer(il))
            kv_layer_map_[il] = kv_idx++;
        else
            dn_layer_map_[il] = dn_idx++;
    }
    const int n_kv_layers = kv_idx;  // 10
    const int n_dn_layers = dn_idx;  // 30

    // Fail loud, before any allocation, if this checkpoint's DeltaNet layer
    // count and the requested slot count would overflow the shared decode
    // graph node budget (qwen35_family.h — was a raw GGML_ASSERT abort).
    validate_deltanet_decode_batch_size(
        static_cast<uint32_t>(n_dn_layers), cfg_.is_moe(), max_batch_size);

    std::cout << "[qwen36] Hybrid cache: " << n_kv_layers
              << " attention layers (KV), " << n_dn_layers
              << " DeltaNet layers (recurrent state)" << std::endl;

    // KV cache — 10 attention layers, F32, on Metal if available.
    ggml_backend_t cache_backend = model_.has_metal_backend()
        ? model_.get_backend_metal()
        : model_.get_backend_cpu();

    const uint32_t n_embd_k = static_cast<uint32_t>(n_head_kv_ * n_embd_head_);
    const uint32_t n_embd_v = n_embd_k;

    kv_cache_ = std::make_unique<simple_kv_cache>(
        static_cast<uint32_t>(n_kv_layers),
        context_len,
        max_batch_size,
        n_embd_k, n_embd_v,
        kv_type, kv_type,
        cache_backend);

    // DeltaNet state — 30 DeltaNet layers, backend-backed.
    const uint32_t d_inner       = cfg_.ssm_inner_size;     // 4096
    const uint32_t num_v_heads   = cfg_.ssm_time_step_rank; // 32
    const uint32_t num_k_heads   = cfg_.ssm_group_count;    // 16
    const uint32_t head_v_dim    = d_inner / num_v_heads; // 128
    const uint32_t conv_channels = d_inner + 2 * num_k_heads * cfg_.ssm_state_size; // 8192

    DeltaNetState::Hparams dn_state_hp{
        static_cast<uint32_t>(n_dn_layers),
        max_batch_size,
        head_v_dim,
        cfg_.ssm_state_size,  // head_k_dim = 128
        num_v_heads,
        conv_channels,
        cfg_.ssm_conv_kernel, // 4
        cache_backend
    };
    dn_state_ = std::make_unique<DeltaNetState>(dn_state_hp);

    // NextN/MTP head's private KV: 1 layer, 1 slot, draft-window context only
    // (reset per mtp_draft call — §4.4). ~128 KB; allocated only when the GGUF
    // carries the head.
    if (cfg_.has_mtp_head()) {
        mtp_kv_ = std::make_unique<simple_kv_cache>(
            /*n_layers=*/1, /*n_ctx_max=*/32, /*n_batch_max=*/1,
            n_embd_k, n_embd_v,
            kv_type, kv_type,
            cache_backend);
        std::cout << "[qwen36] MTP/NextN head present (block "
                  << n_main_layers_ << ") — draft capability on" << std::endl;
    }
}

// ── Private helpers ──────────────────────────────────────────────────────────

// Inline MoE FFN for one physical layer, after the pre-FFN norm has been applied.
// Returns the FFN output (before residual). il is the physical layer index.
static ggml_tensor* build_moe_layer(
    ggml_context* ctx,
    ggml_cgraph*  gf,
    ggml_tensor*  cur,
    const TransformerBlock& blk,
    const MoELayer::Hparams& hp,
    int il,
    RoutingSource routing,
    const qinf::layers::IExpertBanks* banks)
{
    MoELayer moe(
        blk.moe_router_weight,
        blk.moe_exp_gate_weight,
        blk.moe_exp_up_weight,
        blk.moe_exp_down_weight,
        blk.moe_shexp_gate_w,
        blk.moe_shexp_up_weight,
        blk.moe_shexp_down_weight,
        blk.moe_shexp_gate,
        hp,
        routing,
        banks);
    return moe.build(ctx, gf, cur, Phase::Prefill, il);
}


// ── build_prefill_graph ──────────────────────────────────────────────────────

ggml_cgraph* Qwen36ForwardPass::build_prefill_graph(
    const std::vector<int32_t>& tokens,
    int pos, uint32_t slot_idx, bool want_logits)
{
    reset_context();
    ggml_cgraph* gf = new_graph();

    const auto& m        = meta_;
    const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
    // n_main_layers_ excludes any NextN head block; effective_layer_count
    // further truncates for teacher-forced lens verification
    // (docs/plan-lens-server-shape.md §3.4) — default policy is untruncated,
    // so this is n_main_layers_ unchanged.
    const uint32_t n_layers = policy_.effective_layer_count(n_main_layers_);

    // Derive DeltaNet state hparams from the typed config for the helper.
    const uint32_t d_inner       = cfg_.ssm_inner_size;
    const uint32_t num_v_heads   = cfg_.ssm_time_step_rank;
    const uint32_t num_k_heads   = cfg_.ssm_group_count;
    const uint32_t head_v_dim    = d_inner / num_v_heads;
    const uint32_t conv_channels = d_inner + 2 * num_k_heads * cfg_.ssm_state_size;
    DeltaNetState::Hparams dn_hp{
        0, 0,             // n_dn_layers / n_slots not used in helper
        head_v_dim,
        cfg_.ssm_state_size,
        num_v_heads,
        conv_channels,
        cfg_.ssm_conv_kernel,
        nullptr
    };

    // Typed inputs (replaces set_inputs). The causal mask is added with its
    // tensor below; build_output_head appends SparseHeadInput on the sparse
    // path.
    //
    // MUST be cleared BEFORE the image splice below: build_image_substitution
    // registers the ImageEmbeddingsInput that uploads the encoder output, so a
    // clear() after the splice silently discards it and the image span keeps
    // whatever the buffer held — the model then sees periodic noise rather than
    // the image. gemma3, gemma4 and qwen35 all order it this way.
    register_qwen35_common_inputs(graph_inputs_, cfg_);
    add_routing_replay_input();

    // 1. Token embedding
    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    // 1b. Image-token substitution (Seam B — the one C3 boundary site between
    //     this recipe and the vision subsystem, P4). Qwen3.6 has no embedding
    //     scale, so the image rows go in directly. Image-span attention stays
    //     CAUSAL: Qwen-VL is causal over image tokens, unlike Gemma 3's nominal
    //     bidi — so there is no mask parameter here at all.
    //
    //     The grid width is handed to set_prefill_inputs via the base's
    //     mrope_img_grid_w_, where MRopePositionsInput turns it into per-token
    //     (t, h, w, e) components. Refuse a spatially-unstructured image rather
    //     than encode it as a 1-D run.
    if (!image_embd_.empty()) {
        if (cfg_.mrope_sections.active && image_grid_w_ == 0)
            throw std::runtime_error(
                "Qwen36ForwardPass: slot \"set_image_embeddings.grid_w\" "
                "expected > 0 (this recipe uses M-RoPE and needs the image's "
                "soft-token grid), actual: 0");
        if (image_grid_w_ != 0 &&
            image_n_tokens_ % image_grid_w_ != 0)
            throw std::runtime_error(
                "Qwen36ForwardPass: slot \"set_image_embeddings\" expected "
                "n_tokens divisible by grid_w, actual: " +
                std::to_string(image_n_tokens_) + " % " +
                std::to_string(image_grid_w_));

        inpL = build_image_substitution(
            gf, inpL, std::move(image_embd_), image_span_start_,
            image_n_tokens_, static_cast<int>(m.embedding_length), n_tok);
        mrope_img_grid_w_ = cfg_.mrope_sections.active ? image_grid_w_ : 0u;
        image_span_start_ = -1;   // consume-on-use (image_embd_ moved out)
        image_n_tokens_   = 0;
        image_grid_w_     = 0;
        image_grid_h_     = 0;
    }

    // Under M-RoPE the rope position and the KV row count diverge once an image
    // has been written (an image writes nx·ny rows but advances the position by
    // max(nx, ny)). The mask indexes KV rows, so tell it where this batch's rows
    // start; without it the causal test silently hides most of the image.
    if (cfg_.mrope_sections.active)
        mrope_kv_base_ = static_cast<int>(get_cache_pos(slot_idx));

    // 2. Position tensor (shared by all attention layers)
    ggml_tensor* inp_pos = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, n_tok * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    // (Typed inputs are set up above, before the image splice — see the note
    //  there on why the ordering is load-bearing.)

    // One causal mask for the whole graph, [rows so far + n_tok, n_tok], cast
    // once for flash. Every main-stack attention layer reads the same mask, and
    // a mask per layer is a graph leaf per layer — all live at once, so cold
    // prefill memory was n_attention_layers x 4 x n² (as qwen35, 2026-12-07).
    ggml_tensor* kq_mask = ggml_new_tensor_2d(
        arena_.ctx(), GGML_TYPE_F32,
        get_cache_pos(slot_idx) + static_cast<int64_t>(n_tok), n_tok);
    set_tensor_name(gf, kq_mask, "kq_mask");
    ggml_build_forward_expand(gf, kq_mask);
    graph_inputs_.add(std::make_unique<AttnMaskInput>("kq_mask", 0u));
    ggml_tensor* prefill_mask = kq_mask;
    if (use_flash_attn_prefill()) {
        prefill_mask = ggml_cast(arena_.ctx(), kq_mask, GGML_TYPE_F16);
        ggml_set_name(prefill_mask, "kq_mask_f16");
    }

    // 3. Transformer loop (main stack only; NextN head held out — §4)
    // Layer body shared with qwen35 — models/qwen35_family.h. The two hybrids
    // differ only in the FFN, which is the moe_hp parameter (non-null here).
    const Qwen35LayerCommon lc{
        arena_.ctx(), gf, &cfg_, &meta_, kv_cache_.get(), dn_state_.get(),
        &moe_hp_, use_flash_attn_prefill(),
        policy_.routing_source(), DeltaNetOutGate::Silu, prefill_mask,
        /*dn_fused_gates=*/false, /*dn_staged=*/false, /*dn_stage_group=*/0, /*dn_stage_row0=*/0,
        expert_banks_};

    for (uint32_t il = 0; il < n_layers; ++il) {
        const bool ssm = cfg_.is_ssm_layer(il);
        const uint32_t dn_idx =
            ssm ? static_cast<uint32_t>(dn_layer_map_[il]) : 0u;
        const int kv_idx = ssm ? 0 : kv_layer_map_[il];
        inpL = build_qwen35_layer_prefill(lc, inpL, model_.get_block(il),
                                          inp_pos, n_tok, slot_idx,
                                          dn_idx, kv_idx, il);
    }

    // 4. Final norm + LM head.
    // THE single per-recipe head-presence guard site (docs/plan-feed-tokens.md
    // → Head-presence locality constraint: exactly one site, identical in
    // shape across recipes — not scattered want_logits conditionals). When
    // want_logits=false (feed_tokens), the head is pruned: state-write roots
    // — KV cpy_k/v and DeltaNet conv + recurrent ggml_cpy — are independently
    // ggml_build_forward_expand'd inside the layer builders, so the head-less
    // graph still advances both state types. KV-append vs recurrent-overwrite
    // stays at the cache-object level; the recurrence kernel is not forked.
    // The else-branch anchors the residual tip as a graph output (the pruned
    // logits node used to be the scheduler's backend-propagation anchor;
    // without it ggml_gallocr aborts on buffer_id < 0). Numerically inert.
    // D3: expose the pre-final-norm hidden (all positions) so the MTP head can
    // condition on it. Marking an existing node as output adds no compute ⇒
    // off-path is byte-identical; the verify pass needs all K positions, which
    // is exactly inpL before the head slice. Named before the head builds.
    if (output_hidden()) {
        set_tensor_name(gf, inpL, "hidden_out");
        ggml_set_output(inpL);
        ggml_build_forward_expand(gf, inpL);
    }

    if (want_logits) {
        build_output_head(gf, build_out_ids_slice(gf, inpL));
    } else {
        ggml_build_forward_expand(gf, inpL);
        ggml_set_output(inpL);
    }

    return gf;
}

// ── build_decoding_graph ─────────────────────────────────────────────────────

ggml_cgraph* Qwen36ForwardPass::build_decoding_graph(
    const std::vector<int32_t>& tokens,
    const std::vector<uint32_t>& slots,
    const std::vector<int32_t>&  positions)
{
    reset_context();
    ggml_cgraph* gf = new_graph();

    const auto&    m      = meta_;
    const uint32_t n_batch = static_cast<uint32_t>(tokens.size());

    // Derive DeltaNet state hparams from the typed config for the helper.
    const uint32_t d_inner       = cfg_.ssm_inner_size;
    const uint32_t num_v_heads   = cfg_.ssm_time_step_rank;
    const uint32_t num_k_heads   = cfg_.ssm_group_count;
    const uint32_t head_v_dim    = d_inner / num_v_heads;
    const uint32_t conv_channels = d_inner + 2 * num_k_heads * cfg_.ssm_state_size;
    DeltaNetState::Hparams dn_hp{
        0, 0, head_v_dim, cfg_.ssm_state_size,
        num_v_heads, conv_channels, cfg_.ssm_conv_kernel, nullptr
    };

    // 1. Token embedding
    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    // 2. Position tensor (one per batch element)
    ggml_tensor* inp_pos = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, n_batch * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    // 3. KV gather mask — shared across all attention layers. Width is
    // bucketed (padded tail −inf-masked, zero-init rows) so one decode graph
    // shape survives a whole bucket of steps — plan-persistent-decode-graph.md.
    uint32_t max_pos = 0;
    for (uint32_t s : slots) {
        uint32_t p = get_cache_pos(s);
        if (p > max_pos) max_pos = p;
    }
    const uint32_t n_kv_len =
        decode_kv_len(max_pos + 1, kv_cache_->get_n_ctx_max());

    ggml_tensor* kq_mask = ggml_new_tensor_4d(arena_.ctx(), GGML_TYPE_F32,
                                               n_kv_len, 1, 1, n_batch);
    ggml_set_input(kq_mask);
    ggml_set_name(kq_mask, "kq_mask_b");
    ggml_build_forward_expand(gf, kq_mask);

    ggml_tensor* gather_indices = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, static_cast<int64_t>(n_batch * n_kv_len));
    ggml_set_input(gather_indices);
    ggml_set_name(gather_indices, "gather_indices");

    // KV write rows as input VALUES (persistent-graph write path); Cpy mode
    // is the byte-gate reference and builds no such tensor.
    ggml_tensor* kv_write_idx = nullptr;
    if (kv_write_mode() == KvWriteMode::SetRows) {
        kv_write_idx = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I64, n_batch);
        ggml_set_input(kv_write_idx);
        ggml_set_name(kv_write_idx, KvWriteIndicesInput::slot_);
    }

    // Typed inputs (replaces set_batched_inputs). The gather stride MUST be
    // n_ctx_max: gather_k reshapes the cache to a flat
    // [n_embd, n_ctx_max * n_batch_max] and ggml_get_rows indexes into that, so
    // slot s position t is row s*n_ctx_max + t. This used to pass Stride::NKvLen
    // (s*n_kv_len + t), which is correct ONLY for slot 0 — where both reduce to
    // t — and silently read rows out of slot 0's region for every other slot.
    // Latent rather than live: qwen36 has only ever been driven single-slot (CLI
    // and probes, and the lens pins slot 0). Fixed 2026-08-29; qwen35 and gemma3
    // always did it this way.
    register_qwen35_decode_inputs(graph_inputs_, cfg_,
                                  kv_cache_->get_n_ctx_max(),
                                  /*with_kv_write_indices=*/kv_write_idx != nullptr);
    add_routing_replay_input();

    // Flash attention (opt-in --flash-attn) needs an F16 mask —
    // ggml_flash_attn_ext hard-asserts it. Cast ONCE per graph, not once per
    // layer: the F32 tensor above stays the graph input AttnMaskInput fills,
    // and every attention layer shares this one converted view.
    ggml_tensor* attn_mask = kq_mask;
    if (use_flash_attn()) {
        attn_mask = ggml_cast(arena_.ctx(), kq_mask, GGML_TYPE_F16);
        ggml_set_name(attn_mask, "kq_mask_b_f16");
    }

    // 4. Transformer loop (main stack only; NextN head held out — §4)
    // Layer body shared with qwen35 — models/qwen35_family.h.
    const Qwen35LayerCommon lc{
        arena_.ctx(), gf, &cfg_, &meta_, kv_cache_.get(), dn_state_.get(),
        &moe_hp_, use_flash_attn(),
        policy_.routing_source(), DeltaNetOutGate::Silu, /*prefill_mask=*/nullptr,
        /*dn_fused_gates=*/false, /*dn_staged=*/false, /*dn_stage_group=*/0, /*dn_stage_row0=*/0,
        expert_banks_};

    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        const bool ssm = cfg_.is_ssm_layer(il);
        const uint32_t dn_idx =
            ssm ? static_cast<uint32_t>(dn_layer_map_[il]) : 0u;
        const int kv_idx = ssm ? 0 : kv_layer_map_[il];
        inpL = build_qwen35_layer_decode(lc, inpL, model_.get_block(il),
                                         inp_pos, attn_mask, gather_indices,
                                         kv_write_idx, slots, positions,
                                         dn_idx, kv_idx, il);
    }

    // D3: expose the pre-final-norm hidden (all active slots) on the decode
    // graph too (Phase-3 "prefill + batched decode" scope). Off ⇒ byte-identical.
    if (output_hidden()) {
        set_tensor_name(gf, inpL, "hidden_out");
        ggml_set_output(inpL);
        ggml_build_forward_expand(gf, inpL);
    }

    build_output_head(gf, inpL);
    return gf;
}

// ── MTP / NextN head (docs/plan-mtp-decode.md §4, Phase 3) ───────────────────
// One draft step. Mirrors llama.cpp qwen35moe graph_mtp node-for-node:
//   concat( enorm(embed(tok)), hnorm(h) ) → eh_proj → gated-attn(private KV)
//   → +residual → post_attention_norm → MoE(+shared expert) → +residual
//   → shared_head_norm → { "mtp_h_next" (chained hidden), "mtp_logits" }.
// enorm/hnorm are plain RMS·w per the reference (NOT the Gemma (1+w) form —
// Phase 0's inference from the weight means was corrected by the reference
// impl; the differential fixture is the arbiter if this ever mismatches).
// Inputs are bespoke named tensors filled manually by mtp_draft — this graph
// deliberately does not use the typed GraphInputSet machinery, because it is
// private to the recipe and never flows through run_prefill/decode_step.
ggml_cgraph* Qwen36ForwardPass::build_mtp_graph(uint32_t n_past)
{
    reset_context();
    ggml_cgraph* gf = new_graph();

    const auto&    m  = meta_;
    const uint32_t il = n_main_layers_;           // 40 — the NextN block
    const auto&   blk = model_.get_block(il);

    // Inputs: the token being extended (1), and the hidden it rides on.
    ggml_tensor* t_tok = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I32, 1);
    ggml_set_input(t_tok);
    set_tensor_name(gf, t_tok, "mtp_tokens");
    ggml_build_forward_expand(gf, t_tok);

    ggml_tensor* t_h = ggml_new_tensor_2d(arena_.ctx(), GGML_TYPE_F32, m.embedding_length, 1);
    ggml_set_input(t_h);
    set_tensor_name(gf, t_h, "mtp_h");
    ggml_build_forward_expand(gf, t_h);

    // One drafted token, but M-RoPE still wants its four position components.
    ggml_tensor* t_pos = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, 1 * n_pos_per_token());
    ggml_set_input(t_pos);
    set_tensor_name(gf, t_pos, "mtp_pos");
    ggml_build_forward_expand(gf, t_pos);

    // enorm(embed) ‖ hnorm(hidden) → eh_proj. Concat order [embed; hidden]
    // matches the reference ggml_concat(e_norm, h_norm, 0) — reversing it is
    // the classic silent bug (§4.3).
    ggml_tensor* e  = ggml_get_rows(arena_.ctx(), model_.get_token_embedding_weight(), t_tok);
    e               = build_norm(gf, e, blk.nextn_enorm, il);
    ggml_tensor* hn = build_norm(gf, t_h, blk.nextn_hnorm, il);
    ggml_tensor* cur = ggml_concat(arena_.ctx(), e, hn, 0);            // [2*n_embd, 1]
    cur = ggml_mul_mat(arena_.ctx(), blk.nextn_eh_proj, cur);          // [n_embd, 1]
    set_tensor_name(gf, cur, "mtp_eh_proj");

    // The NextN block proper — same gated attention + MoE as a main attention
    // layer, on the private single-slot KV (layer 0, slot 0).
    ggml_tensor* inpSA = cur;
    cur = build_norm(gf, cur, blk.attn_norm_weight, il);
    cur = build_gated_attention(
        arena_.ctx(), gf, mtp_kv_.get(), cur, t_pos,
        /*kv_cache_layer=*/0, /*n_tokens=*/1, /*slot_idx=*/0, static_cast<int>(il),
        blk.attn_q_weight, blk.attn_q_norm_weight,
        blk.attn_k_weight, blk.attn_k_norm_weight,
        blk.attn_v_weight, blk.attn_output_weight,
        n_embd_head_, n_head_, n_head_kv_,
        n_rot_, m.rope_freq_base,
        static_cast<int>(m.context_length),
        m.rms_norm_eps,
        cfg_.mrope_sections,
        use_flash_attn());
    cur = ggml_add(arena_.ctx(), cur, inpSA);

    ggml_tensor* ffn_inp = cur;
    cur = build_norm(gf, cur, blk.ffn_norm_weight, il);
    cur = build_moe_layer(arena_.ctx(), gf, cur, blk, moe_hp_, static_cast<int>(il),
                              policy_.routing_source(), expert_banks_);
    cur = ggml_add(arena_.ctx(), cur, ffn_inp);

    // shared_head_norm → chained hidden out; then the SHARED output head.
    cur = build_norm(gf, cur, blk.nextn_shared_head_norm, -1);
    set_tensor_name(gf, cur, "mtp_h_next");
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    ggml_tensor* head_w = model_.get_output_weight()
        ? model_.get_output_weight()
        : model_.get_token_embedding_weight();   // tied-embeddings fallback (reference does the same)
    ggml_tensor* logits = ggml_mul_mat(arena_.ctx(), head_w, cur);     // [n_vocab, 1]
    set_tensor_name(gf, logits, "mtp_logits");
    ggml_set_output(logits);
    ggml_build_forward_expand(gf, logits);

    (void)n_past;  // shape is n_past-independent; the KV views read get_pos()
    return gf;
}

std::vector<int32_t> Qwen36ForwardPass::mtp_draft(
    uint32_t                  slot,
    const std::vector<float>& hidden,
    int32_t                   last_token,
    int                       pos,
    uint32_t                  k,
    ggml_backend_sched_t      sched)
{
    (void)slot;  // private KV is single-slot: reset per call, so slots never mix
    if (!mtp_supported())
        throw std::runtime_error(
            "mtp_draft: mtp_supported expected=true, actual=false — "
            "this GGUF carries no NextN head (qwen35moe.nextn_predict_layers=0)");
    if (hidden.size() != meta_.embedding_length)
        throw std::runtime_error(
            "mtp_draft: hidden size expected=" +
            std::to_string(meta_.embedding_length) + ", actual=" +
            std::to_string(hidden.size()));
    if (k == 0) return {};
    if (k >= 32)
        throw std::runtime_error(
            "mtp_draft: k expected < 32 (private head KV window), actual=" +
            std::to_string(k));

    const int n_vocab = static_cast<int>(meta_.vocab_size);
    const std::string mask_name = "kq_mask." + std::to_string(n_main_layers_);

    // Stateless across decode steps (§4.6): every draft attempt starts from an
    // empty head KV and re-seeds from (hidden, last_token).
    mtp_kv_->set_pos(0, 0);

    std::vector<int32_t> drafted;
    std::vector<float>   h = hidden;
    std::vector<float>   logits(n_vocab);
    int32_t              tok = last_token;

    for (uint32_t i = 0; i < k; ++i) {
        ggml_backend_sched_reset(sched);
        ggml_cgraph* gf = build_mtp_graph(/*n_past=*/i);
        ggml_backend_sched_alloc_graph(sched, gf);

        ggml_tensor* t_tok  = ggml_graph_get_tensor(gf, "mtp_tokens");
        ggml_tensor* t_h    = ggml_graph_get_tensor(gf, "mtp_h");
        ggml_tensor* t_pos  = ggml_graph_get_tensor(gf, "mtp_pos");
        ggml_tensor* t_mask = ggml_graph_get_tensor(gf, mask_name.c_str());
        if (!t_tok || !t_h || !t_pos || !t_mask)
            throw std::runtime_error(
                "mtp_draft: graph input expected present, actual missing: " +
                std::string(!t_tok ? "mtp_tokens" : !t_h ? "mtp_h"
                          : !t_pos ? "mtp_pos" : mask_name));

        const int32_t p = pos + static_cast<int32_t>(i);
        ggml_backend_tensor_set(t_tok, &tok, 0, sizeof(int32_t));
        ggml_backend_tensor_set(t_h,   h.data(), 0, ggml_nbytes(t_h));
        // Under M-RoPE this tensor holds four components for the single
        // drafted row; text drafting gives them all the same position, which
        // is what MRopePositionsInput does for the main graphs.
        const std::vector<int32_t> p_components(
            static_cast<size_t>(n_pos_per_token()), p);
        ggml_backend_tensor_set(t_pos, p_components.data(), 0,
                                p_components.size() * sizeof(int32_t));
        // Single query token attending to all i+1 KV entries: no masking.
        const std::vector<float> mask_zeros(i + 1, 0.0f);
        ggml_backend_tensor_set(t_mask, mask_zeros.data(), 0,
                                mask_zeros.size() * sizeof(float));

        qinf::engine::require_compute_success(
            ggml_backend_sched_graph_compute(sched, gf), "qwen36_mtp_draft");

        ggml_tensor* t_logits = ggml_graph_get_tensor(gf, "mtp_logits");
        ggml_tensor* t_hn     = ggml_graph_get_tensor(gf, "mtp_h_next");
        if (!t_logits || !t_hn)
            throw std::runtime_error(
                "mtp_draft: graph output expected present, actual missing: " +
                std::string(!t_logits ? "mtp_logits" : "mtp_h_next"));
        ggml_backend_tensor_get(t_logits, logits.data(), 0,
                                n_vocab * sizeof(float));
        ggml_backend_tensor_get(t_hn, h.data(), 0, h.size() * sizeof(float));

        mtp_kv_->advance(1, 0);

        // Greedy: draft tokens are model-verified downstream (§5 D4).
        int best = 0;
        for (int j = 1; j < n_vocab; ++j)
            if (logits[j] > logits[best]) best = j;
        drafted.push_back(best);
        tok = best;
    }

    return drafted;
}

// set_inputs / set_batched_inputs removed: inputs are now populated by the
// typed GraphInputSet (graph_inputs_) built in build_prefill_graph and
// build_decoding_graph. See docs/plan-typed-graph-inputs.md.

// ── Inventory validator ──────────────────────────────────────────────────────

void validate_qwen36_inventory(const ModelMetadata& meta)
{
    const auto& inv = meta.tensor_inventory;
    auto require = [&](const std::string& name) {
        if (inv.find(name) == inv.end())
            throw std::runtime_error(
                "qwen35moe: missing tensor '" + name +
                "': expected in model weights, got absent");
    };

    require("token_embd.weight");
    require("output_norm.weight");

    static const std::vector<std::string> moe_tensors = {
        "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"
    };
    static const std::vector<std::string> attn_tensors = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"
    };
    static const std::vector<std::string> dn_tensors = {
        "ssm_a", "ssm_conv1d.weight", "ssm_dt.bias",
        "ssm_alpha.weight", "ssm_beta.weight",
        "attn_qkv.weight", "attn_gate.weight",
        "ssm_norm.weight", "ssm_out.weight"
    };

    // NextN / MTP head: the four tensors that turn the trailing block(s) into a
    // multi-token-prediction head (docs/plan-mtp-decode.md §4). Optional group:
    //   nextn_predict_layers == 0            → no head, capability off (fine).
    //   nextn_predict_layers  > 0, all found → capability on.
    //   nextn_predict_layers  > 0, any missing → fail-loud naming it (below).
    static const std::vector<std::string> nextn_tensors = {
        "nextn.eh_proj.weight", "nextn.enorm.weight",
        "nextn.hnorm.weight",   "nextn.shared_head_norm.weight"
    };

    const uint32_t fai   = meta.raw_kv.get_uint32("qwen35moe.full_attention_interval");
    const uint32_t nextn = meta.nextn_predict_layers();
    if (nextn >= meta.block_count)
        throw std::runtime_error(
            "qwen35moe: field 'nextn_predict_layers' expected < block_count (" +
            std::to_string(meta.block_count) + "), got " + std::to_string(nextn));
    const uint32_t n_main = meta.block_count - nextn;

    for (uint32_t i = 0; i < meta.block_count; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool is_nextn = (i >= n_main);
        require(p + "attn_norm.weight");
        require(p + "post_attention_norm.weight");
        for (const auto& t : moe_tensors) require(p + t);
        // Inline arithmetic: validator runs at load time, before Qwen35MoEConfig is constructed.
        // NextN blocks are attention-typed regardless of position.
        const bool is_full = is_nextn || ((fai > 0) && ((i % fai) == (fai - 1)));
        if (is_full)
            for (const auto& t : attn_tensors) require(p + t);
        else
            for (const auto& t : dn_tensors)   require(p + t);
        if (is_nextn)
            for (const auto& t : nextn_tensors) require(p + t);
    }
}
