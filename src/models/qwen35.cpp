#include "qwen35.h"
#include "qwen35_family.h"

#include <string>
#include "../layers/attention.h"
#include "../layers/deltanet.h"
#include "../layers/ffn.h"
#include "../qinf_error.h"
#include "../graph_inputs/tokens_input.h"
#include "../graph_inputs/positions_input.h"
#include "../graph_inputs/attn_mask_input.h"
#include "../graph_inputs/gather_indices_input.h"
#include "../graph_inputs/kv_write_indices_input.h"

#include <memory>

#include "ggml.h"
#include "ggml-cpu.h"
#include <iostream>
#include <cmath>

// ── Qwen35Config::from_metadata ──────────────────────────────────────────────

Qwen35Config Qwen35Config::from_metadata(const ModelMetadata& meta) {
    // The GGUF key prefix is the architecture string itself, so one reader
    // serves qwen35 (dense hybrid) and qwen35moe (Qwen 3.6, MoE hybrid) and
    // every message names the key the checkpoint should have carried.
    const std::string p   = meta.architecture;
    // qwen4exp (Qwen4) is this family's layout — DeltaNet + gated attention,
    // M-RoPE, routed experts, a NextN head — under hyper-connections; its
    // recipe (qwen4.cpp) reads the same keys under its own prefix.
    const bool        moe = (meta.architecture == "qwen35moe" ||
                             meta.architecture == "qwen4exp");
    auto key = [&p](const char* suffix) { return p + suffix; };

    const uint32_t ssm_state_size          = meta.raw_kv.get_uint32(key(".ssm.state_size"));
    const uint32_t ssm_inner_size          = meta.raw_kv.get_uint32(key(".ssm.inner_size"));
    const uint32_t ssm_time_step_rank      = meta.raw_kv.get_uint32(key(".ssm.time_step_rank"));
    const uint32_t ssm_group_count         = meta.raw_kv.get_uint32(key(".ssm.group_count"));
    const uint32_t ssm_conv_kernel         = meta.raw_kv.get_uint32(key(".ssm.conv_kernel"));
    const uint32_t full_attention_interval = meta.raw_kv.get_uint32(key(".full_attention_interval"));

    // MoE-only keys. Absent on a dense checkpoint, where they stay 0 and
    // is_moe() reads false.
    const uint32_t expert_count = moe ? meta.raw_kv.get_uint32(key(".expert_count")) : 0u;
    const uint32_t expert_used_count =
        moe ? meta.raw_kv.get_uint32(key(".expert_used_count")) : 0u;
    const uint32_t expert_feed_forward_length =
        moe ? meta.raw_kv.get_uint32(key(".expert_feed_forward_length")) : 0u;

    // Required for qwen35moe (asserted > 0 below); optional for qwen35, where
    // absence falls back to the full head dimension at the use sites.
    const uint32_t rope_dimension_count =
        moe ? meta.raw_kv.get_uint32(key(".rope.dimension_count"))
            : meta.raw_kv.get_uint32_opt(key(".rope.dimension_count")).value_or(0u);

    // M-RoPE sections (P2). Effective n_rot mirrors the use sites: the declared
    // rope_dimension_count when present, else the full head dimension.
    MRopeSections mrope_sections{};
    {
        const std::string sections_key = key(".rope.dimension_sections");
        if (auto widths = meta.raw_kv.get_int32_array_opt(sections_key)) {
            const int n_rot = rope_dimension_count > 0
                ? static_cast<int>(rope_dimension_count)
                : static_cast<int>(meta.attention_key_length);
            mrope_sections =
                MRopeSections::from_widths(*widths, sections_key.c_str(), n_rot);
            // Interleaved, as trained (Qwen3-VL lineage; llama.cpp → IMROPE).
            mrope_sections.interleaved = true;
        }
    }

    const uint32_t nextn_predict_layers = meta.nextn_predict_layers();

    QINF_ASSERT(ssm_state_size > 0,
        "Qwen35Config: field \"ssm_state_size\" expected > 0, got 0 "
        "(GGUF key: " + key(".ssm.state_size") + ")");
    QINF_ASSERT(ssm_inner_size > 0,
        "Qwen35Config: field \"ssm_inner_size\" expected > 0, got 0 "
        "(GGUF key: " + key(".ssm.inner_size") + ")");
    QINF_ASSERT(ssm_time_step_rank > 0,
        "Qwen35Config: field \"ssm_time_step_rank\" expected > 0, got 0 "
        "(GGUF key: " + key(".ssm.time_step_rank") + ")");
    QINF_ASSERT(ssm_group_count > 0,
        "Qwen35Config: field \"ssm_group_count\" expected > 0, got 0 "
        "(GGUF key: " + key(".ssm.group_count") + ")");
    QINF_ASSERT(ssm_conv_kernel > 0,
        "Qwen35Config: field \"ssm_conv_kernel\" expected > 0, got 0 "
        "(GGUF key: " + key(".ssm.conv_kernel") + ")");
    QINF_ASSERT(full_attention_interval > 0,
        "Qwen35Config: field \"full_attention_interval\" expected > 0, got 0 "
        "(GGUF key: " + key(".full_attention_interval") + ")");
    QINF_ASSERT(nextn_predict_layers < meta.block_count,
        "Qwen35Config: field \"nextn_predict_layers\" expected < block_count (" +
        std::to_string(meta.block_count) + "), got " +
        std::to_string(nextn_predict_layers) +
        " (GGUF key: " + key(".nextn_predict_layers") + ")");
    // NOTE: read via ModelMetadata::nextn_predict_layers(), not raw_kv — the
    // loader already normalizes this key across the family.

    if (moe) {
        QINF_ASSERT(expert_count > 0,
            "Qwen35Config: field \"expert_count\" expected > 0, got 0 "
            "(GGUF key: " + key(".expert_count") + ")");
        QINF_ASSERT(expert_feed_forward_length > 0,
            "Qwen35Config: field \"expert_feed_forward_length\" expected > 0, got 0 "
            "(GGUF key: " + key(".expert_feed_forward_length") + ")");
        QINF_ASSERT(expert_used_count <= expert_count,
            "Qwen35Config: field \"expert_used_count\" expected <= expert_count (" +
            std::to_string(expert_count) + "), got " +
            std::to_string(expert_used_count));
        QINF_ASSERT(rope_dimension_count > 0,
            "Qwen35Config: field \"rope_dimension_count\" expected > 0, got 0 "
            "(GGUF key: " + key(".rope.dimension_count") + ")");
    }

    Qwen35Config cfg;
    cfg.ssm_conv_kernel            = ssm_conv_kernel;
    cfg.ssm_state_size             = ssm_state_size;
    cfg.ssm_group_count            = ssm_group_count;
    cfg.ssm_time_step_rank         = ssm_time_step_rank;
    cfg.ssm_inner_size             = ssm_inner_size;
    cfg.expert_count               = expert_count;
    cfg.expert_used_count          = expert_used_count;
    cfg.expert_feed_forward_length = expert_feed_forward_length;
    cfg.rope_dimension_count       = rope_dimension_count;
    cfg.mrope_sections             = mrope_sections;
    cfg.full_attention_interval    = full_attention_interval;
    cfg.nextn_predict_layers       = nextn_predict_layers;
    return cfg;
}

// ============================================================
// Constructor: hybrid cache setup
// ============================================================

Qwen35ForwardPass::Qwen35ForwardPass(
    const Model& model, const ModelMetadata* metadata,
    uint32_t context_len, uint32_t max_batch_size, ggml_type kv_type)
    : ForwardPassBase(model, metadata)
{
    // Construct the typed config; validates qwen35-specific invariants.
    cfg_ = Qwen35Config::from_metadata(*metadata);

    ggml_backend_t cache_backend = model_.has_metal_backend()
        ? model_.get_backend_metal()
        : model_.get_backend_cpu();

    // Count layers and build index mappings
    uint32_t n_attn_layers = 0;
    uint32_t n_ssm_layers = 0;

    // Trailing NextN / MTP head blocks are loaded but are not part of the
    // residual stream; the decode stack is n_main_layers_ deep.
    n_main_layers_ = meta_.block_count - cfg_.nextn_predict_layers;

    kv_layer_map_.resize(n_main_layers_, -1);
    ssm_layer_map_.resize(n_main_layers_, -1);

    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        if (cfg_.is_full_attention_layer(il)) {
            kv_layer_map_[il] = static_cast<int32_t>(n_attn_layers++);
        } else {
            ssm_layer_map_[il] = static_cast<int32_t>(n_ssm_layers++);
        }
    }

    // Fail loud, before any allocation, if this checkpoint's DeltaNet layer
    // count and the requested slot count would overflow the shared decode
    // graph node budget (qwen35_family.h — was a raw GGML_ASSERT abort).
    validate_deltanet_decode_batch_size(n_ssm_layers, cfg_.is_moe(), max_batch_size);

    std::cout << "[qwen35] Hybrid cache: " << n_attn_layers
              << " attention layers (KV), " << n_ssm_layers
              << " SSM layers (recurrent state)";
    if (cfg_.has_mtp_head())
        std::cout << " (+" << cfg_.nextn_predict_layers
                  << " NextN head block, excluded from the decode stack)";
    std::cout << std::endl;

    // KV cache — attention layers only.
    uint32_t n_embd_k = meta_.attention_key_length * meta_.attention_head_count_kv;
    uint32_t n_embd_v = meta_.attention_value_length * meta_.attention_head_count_kv;

    kv_cache_ = std::make_unique<simple_kv_cache>(
        n_attn_layers, context_len, max_batch_size,
        n_embd_k, n_embd_v,
        kv_type, kv_type,
        cache_backend
    );

    // DeltaNet recurrent state — GatedDeltaNet layers only
    // conv_channels = d_inner + 2 * n_group * d_state = 2048 + 2*16*128 = 6144
    const uint32_t d_inner_dn     = cfg_.ssm_inner_size;
    const uint32_t num_v_heads_dn = cfg_.ssm_time_step_rank;
    const uint32_t num_k_heads_dn = cfg_.ssm_group_count;
    const uint32_t head_v_dim_dn  = d_inner_dn / num_v_heads_dn;
    const uint32_t conv_channels_dn =
        d_inner_dn + 2 * num_k_heads_dn * cfg_.ssm_state_size;

    DeltaNetState::Hparams dn_hp{
        n_ssm_layers,
        max_batch_size,
        head_v_dim_dn,
        cfg_.ssm_state_size,  // head_k_dim
        num_v_heads_dn,
        conv_channels_dn,
        cfg_.ssm_conv_kernel,
        cache_backend
    };
    dn_state_ = std::make_unique<DeltaNetState>(dn_hp);
}

// ============================================================
// build_prefill_graph — hybrid layer loop
// ============================================================

struct ggml_cgraph* Qwen35ForwardPass::build_prefill_graph(
    const std::vector<int32_t>& tokens, int pos, uint32_t slot_idx,
    bool want_logits)
{
    reset_context();
    ggml_cgraph* gf = new_graph();

    // excludes any NextN head block; effective_layer_count further truncates
    // for teacher-forced lens verification (docs/plan-lens-server-shape.md
    // §3.4) — default policy is untruncated, so this is n_main_layers_ unchanged.
    const uint32_t n_layers = policy_.effective_layer_count(n_main_layers_);
    const size_t n_tokens   = tokens.size();

    // Typed inputs for this graph (replaces set_inputs). Cleared here so
    // build_output_head can append SparseHeadInput when the sparse path is
    // armed; per-attention-layer masks are added in the layer loop.
    register_qwen35_common_inputs(graph_inputs_, cfg_);
    add_routing_replay_input();

    // 1. Token embedding
    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    // 1b. Image-token substitution (Seam B — the one boundary site between this
    //     recipe and the vision subsystem). Qwen 3.5-family models apply no
    //     embedding scale, so the image rows go in directly. Image-span
    //     attention stays CAUSAL: Qwen-VL is causal over image tokens, unlike
    //     Gemma 3's bidi — so there is no mask parameter here at all.
    //
    //     The grid width is handed to set_prefill_inputs via the base's
    //     mrope_img_grid_w_, where MRopePositionsInput turns it into per-token
    //     (t, h, w, e) components. Refuse a spatially-unstructured image rather
    //     than encode it as a 1-D run.
    if (!image_embd_.empty()) {
        if (cfg_.mrope_sections.active && image_grid_w_ == 0)
            throw std::runtime_error(
                "Qwen35ForwardPass: slot \"set_image_embeddings.grid_w\" "
                "expected > 0 (this recipe uses M-RoPE and needs the image's "
                "soft-token grid), actual: 0");
        if (image_grid_w_ != 0 && image_n_tokens_ % image_grid_w_ != 0)
            throw std::runtime_error(
                "Qwen35ForwardPass: slot \"set_image_embeddings\" expected "
                "n_tokens divisible by grid_w, actual: " +
                std::to_string(image_n_tokens_) + " % " +
                std::to_string(image_grid_w_));

        inpL = build_image_substitution(
            gf, inpL, std::move(image_embd_), image_span_start_,
            image_n_tokens_, static_cast<int>(meta_.embedding_length), n_tokens);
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

    // Position tensor (for attention layers with RoPE). M-RoPE needs four
    // position components per token — see MRopePositionsInput.
    ggml_tensor* inp_pos = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, n_tokens * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    ggml_tensor* cur;

    // 2. Layer loop
    // One causal mask for the whole graph, [rows so far + n_tokens, n_tokens],
    // cast once for flash. Every attention layer of this recipe reads the same
    // mask, and a mask per layer is a graph leaf per layer — all live at once,
    // which is what made cold prefill memory 8 x 4 x n² (2026-12-07). Registered
    // AFTER the image splice above (graph_inputs_ ordering).
    ggml_tensor* kq_mask = ggml_new_tensor_2d(
        arena_.ctx(), GGML_TYPE_F32,
        get_cache_pos(slot_idx) + static_cast<int64_t>(n_tokens), n_tokens);
    set_tensor_name(gf, kq_mask, "kq_mask");
    ggml_build_forward_expand(gf, kq_mask);
    graph_inputs_.add(std::make_unique<AttnMaskInput>("kq_mask", 0u));
    ggml_tensor* prefill_mask = kq_mask;
    if (use_flash_attn_prefill()) {
        prefill_mask = ggml_cast(arena_.ctx(), kq_mask, GGML_TYPE_F16);
        ggml_set_name(prefill_mask, "kq_mask_f16");
    }

    // The layer body is shared with qwen35moe (Qwen 3.6) — see
    // models/qwen35_family.h. The two recipes ran equivalent copies of it until
    // 2026-08-29; the FFN choice is the only thing that differed, and it is now
    // a parameter (moe_hp null here ⇒ dense SwiGLU).
    const Qwen35LayerCommon lc{
        arena_.ctx(), gf, &cfg_, &meta_, kv_cache_.get(), dn_state_.get(),
        /*moe_hp=*/nullptr, use_flash_attn_prefill(),
        policy_.routing_source(), DeltaNetOutGate::Silu, prefill_mask};

    for (uint32_t il = 0; il < n_layers; ++il) {
        const uint32_t dn_idx = cfg_.is_ssm_layer(il)
            ? static_cast<uint32_t>(ssm_layer_map_[il]) : 0u;
        const int kv_idx = cfg_.is_ssm_layer(il) ? 0 : kv_layer_map_[il];
        inpL = build_qwen35_layer_prefill(lc, inpL, model_.get_block(il),
                                          inp_pos, n_tokens, slot_idx,
                                          dn_idx, kv_idx, il);
    }

    // 3. Output head.
    // THE single per-recipe head-presence guard site for qwen35
    // (docs/plan-feed-tokens.md → Head-presence locality constraint: exactly
    // one site, identical in shape across recipes — not scattered want_logits
    // conditionals). want_logits=false (feed_tokens) prunes the head; KV
    // cpy_k/v and DeltaNet conv + recurrent ggml_cpy state-write roots are
    // independently ggml_build_forward_expand'd in the layer builders, so the
    // head-less graph still advances both state types. The else-branch
    // anchors the residual tip as a graph output: the scheduler propagates
    // backend assignment from outputs, and the pruned logits node used to be
    // that anchor (without it ggml_gallocr aborts on buffer_id < 0). This
    // anchor is numerically inert — it forces compute, not different state.
    if (want_logits) {
        build_output_head(gf, build_out_ids_slice(gf, inpL));
    } else {
        ggml_build_forward_expand(gf, inpL);
        ggml_set_output(inpL);
    }
    return gf;
}

// set_inputs / set_batched_inputs removed: inputs are now populated by the
// typed GraphInputSet (graph_inputs_) built in build_prefill_graph and
// build_decoding_graph. See docs/plan-typed-graph-inputs.md.

// ============================================================
// build_decoding_graph — multi-slot single-token decode
// ============================================================

ggml_cgraph* Qwen35ForwardPass::build_decoding_graph(
    const std::vector<int32_t>& tokens,
    const std::vector<uint32_t>& slots,
    const std::vector<int32_t>& positions)
{
    reset_context();
    ggml_cgraph* gf = ggml_new_graph_custom(arena_.ctx(), FP_GRAPH_SIZE, false);

    const uint32_t n_layers = n_main_layers_;   // excludes any NextN head block
    const size_t n_batch    = tokens.size();
    const int64_t n_embd    = meta_.embedding_length;

    // 1. Token embedding (batched)
    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    // 2. Position tensor (four components per row under M-RoPE)
    ggml_tensor* inp_pos = ggml_new_tensor_1d(
        arena_.ctx(), GGML_TYPE_I32, n_batch * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    // 3. Attention mask + gather indices (used by attention layers only).
    // Width is bucketed (padded tail −inf-masked, zero-init rows) so one
    // decode graph shape survives a whole bucket of steps —
    // plan-persistent-decode-graph.md.
    uint32_t max_pos = 0;
    for (uint32_t s : slots) {
        uint32_t p = get_cache_pos(s);
        if (p > max_pos) max_pos = p;
    }
    uint32_t n_kv_len = decode_kv_len(max_pos + 1, kv_cache_->get_n_ctx_max());

    ggml_tensor* kq_mask = ggml_new_tensor_4d(arena_.ctx(), GGML_TYPE_F32,
        n_kv_len, 1, 1, n_batch);
    ggml_set_input(kq_mask);
    ggml_set_name(kq_mask, "kq_mask_b");
    ggml_build_forward_expand(gf, kq_mask);

    uint32_t n_total_indices = n_batch * n_kv_len;
    ggml_tensor* gather_indices = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I32, n_total_indices);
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

    // Typed inputs for the decode graph (replaces set_batched_inputs).
    // Single shared causal mask + KV gather; build_output_head appends
    // SparseHeadInput when the grammar sparse path is armed.
    register_qwen35_decode_inputs(graph_inputs_, cfg_,
                                  kv_cache_->get_n_ctx_max(),
                                  /*with_kv_write_indices=*/kv_write_idx != nullptr);
    add_routing_replay_input();

    // 4. Layer loop
    ggml_tensor* cur;

    // Flash attention (opt-in --flash-attn) needs an F16 mask —
    // ggml_flash_attn_ext hard-asserts it. Cast ONCE per graph, not once per
    // layer: the F32 tensor above stays the graph input AttnMaskInput fills,
    // and every attention layer shares this one converted view.
    ggml_tensor* attn_mask = kq_mask;
    if (use_flash_attn()) {
        attn_mask = ggml_cast(arena_.ctx(), kq_mask, GGML_TYPE_F16);
        ggml_set_name(attn_mask, "kq_mask_b_f16");
    }

    // Shared layer body — see the prefill loop above and qwen35_family.h.
    const Qwen35LayerCommon lc{
        arena_.ctx(), gf, &cfg_, &meta_, kv_cache_.get(), dn_state_.get(),
        /*moe_hp=*/nullptr, use_flash_attn(),
        policy_.routing_source()};

    for (uint32_t il = 0; il < n_layers; ++il) {
        const uint32_t dn_idx = cfg_.is_ssm_layer(il)
            ? static_cast<uint32_t>(ssm_layer_map_[il]) : 0u;
        const int kv_idx = cfg_.is_ssm_layer(il) ? 0 : kv_layer_map_[il];
        inpL = build_qwen35_layer_decode(lc, inpL, model_.get_block(il),
                                         inp_pos, attn_mask, gather_indices,
                                         kv_write_idx, slots, positions,
                                         dn_idx, kv_idx, il);
    }

    // 5. Output head — shared helper (final norm + LM head). Routes through
    //    build_output_head so the sparse decode path (sparse_decode_ids_ →
    //    ggml_get_rows on the output weight) is honored, matching the prefill
    //    path (line ~265) and Qwen3.6. Dense behavior is unchanged: with no
    //    sparse ids armed, this is build_norm + ggml_mul_mat over the full
    //    output weight (or token-embedding fallback), identical to the prior
    //    hand-rolled code.
    build_output_head(gf, inpL);

    return gf;
}


// ── Inventory validator ──────────────────────────────────────────────────────

void validate_qwen35_inventory(const ModelMetadata& meta)
{
    const auto& inv = meta.tensor_inventory;
    auto require = [&](const std::string& name, const std::string& ctx) {
        if (inv.find(name) == inv.end())
            throw std::runtime_error(
                "qwen35: missing tensor '" + name +
                "': expected in " + ctx + ", got absent");
    };
    require("token_embd.weight", "model weights");
    require("output_norm.weight", "model weights");

    static const std::vector<std::string> shared = {
        "attn_norm.weight", "post_attention_norm.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    static const std::vector<std::string> attn_tensors = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"
    };
    static const std::vector<std::string> ssm_tensors = {
        "ssm_a", "ssm_conv1d.weight", "ssm_dt.bias",
        "ssm_alpha.weight", "ssm_beta.weight",
        "attn_qkv.weight", "attn_gate.weight",
        "ssm_norm.weight", "ssm_out.weight"
    };
    // NextN / MTP head: the four tensors that turn the trailing block(s) into a
    // multi-token-prediction head (docs/plan-mtp-decode.md §4).  Optional group:
    //   nextn_predict_layers == 0            → no head, capability off (fine).
    //   nextn_predict_layers  > 0, all found → capability on.
    //   nextn_predict_layers  > 0, any missing → fail-loud naming it (below).
    static const std::vector<std::string> nextn_tensors = {
        "nextn.eh_proj.weight", "nextn.enorm.weight",
        "nextn.hnorm.weight",   "nextn.shared_head_norm.weight"
    };

    const uint32_t fai   = meta.raw_kv.get_uint32("qwen35.full_attention_interval");
    const uint32_t nextn = meta.nextn_predict_layers();
    if (nextn >= meta.block_count)
        throw std::runtime_error(
            "qwen35: field 'nextn_predict_layers' expected < block_count (" +
            std::to_string(meta.block_count) + "), got " + std::to_string(nextn));
    const uint32_t n_main = meta.block_count - nextn;

    for (uint32_t i = 0; i < meta.block_count; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool is_nextn = (i >= n_main);
        for (const auto& t : shared) require(p + t, "block " + std::to_string(i));
        // Inline arithmetic: the validator runs at load time, before Qwen35Config
        // is constructed.  NextN blocks are attention-typed regardless of position.
        const bool is_full = is_nextn || ((fai > 0) && ((i % fai) == (fai - 1)));
        const auto& chosen = is_full ? attn_tensors : ssm_tensors;
        const std::string kind = is_nextn ? "NextN" : (is_full ? "attention" : "SSM");
        for (const auto& t : chosen) {
            if (inv.find(p + t) == inv.end())
                throw std::runtime_error(
                    "qwen35: missing tensor '" + p + t +
                    "': expected in " + kind + " layer " + std::to_string(i) +
                    ", got absent");
        }
        if (is_nextn)
            for (const auto& t : nextn_tensors)
                require(p + t, "NextN layer " + std::to_string(i));
    }
}