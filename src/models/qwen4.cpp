#include "qwen4.h"
#include "qwen35_family.h"

#include "../engine/model.h"
#include "../graph_inputs/qsa_plan_input.h"
#include "../graph_inputs/feature_tap_rows_input.h"
#include "../graph_inputs/replay_rows_input.h"
#include "../qinf_error.h"
#include "../engine/graph_compute.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

// ── Config ───────────────────────────────────────────────────────────────────

namespace {

// A small index list, as whichever integer array type the writer chose
// (llama.cpp writes ple.layers as INT32[]).
std::vector<uint32_t> read_u32_list(const ModelMetadata& meta, const std::string& key) {
    if (!meta.raw_kv.contains(key))
        throw std::runtime_error("Qwen4Config: key '" + key + "' expected a uint32/int32 array, actual absent");
    try {
        return meta.raw_kv.get_uint32_array(key);
    } catch (const std::runtime_error&) {
        // not uint32[] — fall through to int32[]
    }
    {
        const std::vector<int32_t>* v = &meta.raw_kv.get_int32_array(key);
        std::vector<uint32_t> out;
        for (int32_t x : *v) {
            if (x < 0) throw std::runtime_error("Qwen4Config: key '" + key + "' expected non-negative entries, actual " +
                                                std::to_string(x));
            out.push_back(static_cast<uint32_t>(x));
        }
        return out;
    }
}

}  // namespace

Qwen4Config Qwen4Config::from_metadata(const ModelMetadata& meta)
{
    if (meta.architecture != "qwen4exp")
        throw std::runtime_error("Qwen4Config: architecture expected 'qwen4exp', actual '" + meta.architecture + "'");
    const std::string p = "qwen4exp.";
    Qwen4Config c;
    c.base           = Qwen35Config::from_metadata(meta);
    c.hc             = meta.raw_kv.get_uint32(p + "hyper_connection.count");
    c.hc_low_rank    = meta.raw_kv.get_uint32(p + "hyper_connection.low_rank");
    c.indexer_top_k  = meta.raw_kv.get_uint32(p + "attention.indexer.top_k");
    c.indexer_heads  = meta.raw_kv.get_uint32(p + "attention.indexer.head_count");
    c.indexer_dim    = meta.raw_kv.get_uint32(p + "attention.indexer.key_length");
    // One block size for the whole model (llama.cpp refuses mixed ratios too).
    {
        const std::vector<uint32_t> ratios = read_u32_list(meta, p + "attention.compress_ratios");
        for (uint32_t r : ratios) {
            if (r == 0) continue;
            QINF_ASSERT(c.kpool == 0 || c.kpool == r,
                "Qwen4Config: attention.compress_ratios expected one block size, actual " +
                std::to_string(c.kpool) + " and " + std::to_string(r));
            c.kpool = r;
        }
    }
    c.ngram_kernel   = meta.raw_kv.get_uint32(p + "ple.conv_kernel");
    c.ngram_head_dim = meta.raw_kv.get_uint32(p + "embedding_length_per_layer_input");

    const std::vector<uint32_t> ple_layers = read_u32_list(meta, p + "ple.layers");
    QINF_ASSERT(ple_layers.size() == 1,
        "Qwen4Config: key '" + p + "ple.layers' expected exactly 1 layer, actual " + std::to_string(ple_layers.size()));
    c.ngram_layer = ple_layers[0];

    c.hash.ngram_size       = meta.raw_kv.get_uint32(p + "ple.ngram_size");
    c.hash.heads_per_ngram  = meta.raw_kv.get_uint32(p + "ple.heads_per_ngram");
    c.hash.eos_token        = static_cast<int32_t>(meta.raw_kv.get_uint32(p + "ple.eos_token_id"));
    c.hash.multipliers      = meta.raw_kv.get_uint64_array(p + "ple.layer_multipliers");
    c.hash.head_offsets     = meta.raw_kv.get_uint64_array(p + "ple.head_offsets");
    c.hash.head_vocab_sizes = meta.raw_kv.get_uint64_array(p + "ple.head_vocab_sizes");
    c.hash.validate();

    QINF_ASSERT(c.hc > 1, "Qwen4Config: field 'hyper_connection.count' expected > 1, actual " + std::to_string(c.hc));
    QINF_ASSERT(c.hc_low_rank > 0, "Qwen4Config: field 'hyper_connection.low_rank' expected > 0, actual 0");
    QINF_ASSERT(c.indexer_top_k > 0, "Qwen4Config: field 'attention.indexer.top_k' expected > 0, actual 0");
    QINF_ASSERT(c.kpool > 1 && c.indexer_top_k % c.kpool == 0,
        "Qwen4Config: QSA block size expected > 1 and dividing top_k (" + std::to_string(c.indexer_top_k) +
        "), actual " + std::to_string(c.kpool));
    QINF_ASSERT(c.indexer_heads > 0 && c.indexer_dim > 0,
        "Qwen4Config: attention.indexer.head_count/key_length expected > 0, actual " +
        std::to_string(c.indexer_heads) + "/" + std::to_string(c.indexer_dim));
    QINF_ASSERT(c.ngram_kernel > 0, "Qwen4Config: field 'ple.conv_kernel' expected > 0, actual 0");
    QINF_ASSERT(c.base.is_ssm_layer(c.ngram_layer),
        "Qwen4Config: n-gram layer expected a DeltaNet layer, actual full-attention layer " + std::to_string(c.ngram_layer));
    QINF_ASSERT(c.hash.n_heads() * c.ngram_head_dim == meta.embedding_length,
        "Qwen4Config: n-gram heads × head_dim expected n_embd (" + std::to_string(meta.embedding_length) +
        "), actual " + std::to_string(c.hash.n_heads() * c.ngram_head_dim));

    // The file states the layer types explicitly too; they must agree with
    // full_attention_interval, which is what the family code schedules by.
    if (auto rec = meta.raw_kv.get_bool_array_opt(p + "attention.recurrent_layers")) {
        const uint32_t n_main = meta.block_count - c.base.nextn_predict_layers;
        for (uint32_t il = 0; il < n_main && il < rec->size(); ++il)
            QINF_ASSERT((*rec)[il] == c.base.is_ssm_layer(il),
                "Qwen4Config: attention.recurrent_layers[" + std::to_string(il) + "] expected " +
                (c.base.is_ssm_layer(il) ? "true" : "false") + " (full_attention_interval), actual the opposite");
    }
    return c;
}

// ── Inventory ────────────────────────────────────────────────────────────────

void validate_qwen4_inventory(const ModelMetadata& meta)
{
    const auto& inv = meta.tensor_inventory;
    auto has = [&](const std::string& n) { return inv.find(n) != inv.end(); };
    auto require = [&](const std::string& n) {
        if (!has(n))
            throw std::runtime_error("qwen4exp: missing tensor '" + n + "': expected in model weights, got absent");
    };
    auto require_one_of = [&](const std::string& merged, const std::vector<std::string>& split) {
        if (has(merged)) return;
        for (const auto& s : split) require(s);
    };

    require("token_embd.weight");
    require("output.weight");
    require("output_hc_norm.weight");
    require("output_hc_down.weight");
    require("output_hc_up.weight");
    require("per_layer_token_embd.weight");

    const uint32_t nextn  = meta.nextn_predict_layers();
    if (nextn >= meta.block_count)
        throw std::runtime_error("qwen4exp: field 'nextn_predict_layers' expected < block_count, got " + std::to_string(nextn));
    const uint32_t n_main = meta.block_count - nextn;
    const uint32_t fai    = meta.raw_kv.get_uint32("qwen4exp.full_attention_interval");

    for (uint32_t i = 0; i < n_main; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        for (const char* hc : {"hc_attn_", "hc_ffn_"}) {
            require(b + hc + "norm.weight");
            require(b + hc + "up.weight");
            require_one_of(b + hc + "down_inject.weight", {b + hc + "down.weight", b + hc + "inject.weight"});
        }
        for (const char* t : {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_exps.weight",
                              "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight",
                              "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
            require(b + t);
        const bool full = (fai > 0) && ((i % fai) == (fai - 1));
        if (full) {
            for (const char* t : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "attn_q_norm.weight", "attn_k_norm.weight",
                                  "indexer.q_proj.weight", "indexer.k_proj.weight",
                                  "indexer.q_norm.weight", "indexer.k_norm.weight"})
                require(b + t);
        } else {
            for (const char* t : {"ssm_a", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"})
                require(b + t);
            require_one_of(b + "attn_qkv_gate.weight", {b + "attn_qkv.weight", b + "attn_gate.weight"});
            require_one_of(b + "ssm_beta_alpha.weight", {b + "ssm_beta.weight", b + "ssm_alpha.weight"});
        }
    }
}

// ── Construction ─────────────────────────────────────────────────────────────

Qwen4ForwardPass::Qwen4ForwardPass(const Model& model, const ModelMetadata* metadata,
                                   uint32_t context_len, uint32_t max_batch_size, ggml_type kv_type)
    : ForwardPassBase(model, metadata)
{
    const auto& m = *metadata;
    cfg_ = Qwen4Config::from_metadata(m);
    n_main_layers_ = m.block_count - cfg_.base.nextn_predict_layers;
    n_slots_ = max_batch_size;

    // E1 (2026-12-05): Qwen4 runs QSA sparse attention, so its context is bounded
    // by memory, not by an O(n²) attention. 192 K per slot is the tested ceiling; the reading
    // kernel's marks (patches/0013: a bit per row in 32 KB of threadgroup memory) end just below 256 K.
    QINF_ASSERT(context_len <= kMaxContext,
        "Qwen4ForwardPass: parameter 'context_len' expected <= " + std::to_string(kMaxContext) +
        ", actual " + std::to_string(context_len));
    if (stored_kv_type(kv_type) != kv_type) {
        kv_type = stored_kv_type(kv_type);
        std::cout << "[qwen4] KV cache F16 (QSA attention; --kv-type q8_0 also accepted)" << std::endl;
    }

    kv_type_ = kv_type;
    kv_layer_map_.assign(n_main_layers_, -1);
    dn_layer_map_.assign(n_main_layers_, -1);
    int n_kv = 0, n_dn = 0;
    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        if (cfg_.base.is_full_attention_layer(il)) kv_layer_map_[il] = n_kv++;
        else                                       dn_layer_map_[il] = n_dn++;
    }
    validate_deltanet_decode_batch_size(static_cast<uint32_t>(n_dn), /*is_moe=*/true, max_batch_size);

    moe_hp_ = MoELayer::Hparams{
        static_cast<int>(cfg_.base.expert_count),
        static_cast<int>(cfg_.base.expert_used_count),
        static_cast<int>(cfg_.base.expert_feed_forward_length),
        true};

    ggml_backend_t backend = model_.has_metal_backend() ? model_.get_backend_metal() : model_.get_backend_cpu();

    const uint32_t n_embd_kv = m.attention_head_count_kv * m.attention_key_length;
    kv_cache_ = std::make_unique<simple_kv_cache>(static_cast<uint32_t>(n_kv), context_len, max_batch_size,
                                                  n_embd_kv, n_embd_kv, kv_type, kv_type, backend);
    slot_rows_ = kv_cache_->rows();
    // E3: the QSA indexer cache — same append semantics and row layout as the
    // KV cache, so it is a second simple_kv_cache, K-only: a row holds its raw
    // indexer key, a block's last row the block's pooled key (layers/qsa). F16
    // like the KV rows, 2.5 KB per token; get_rows returns F32.
    idx_cache_ = std::make_unique<simple_kv_cache>(static_cast<uint32_t>(n_kv), context_len, max_batch_size,
                                                   cfg_.indexer_dim, /*n_embd_v=*/0u,
                                                   GGML_TYPE_F16, GGML_TYPE_F16, backend);

    const uint32_t d_inner  = cfg_.base.ssm_inner_size;
    const uint32_t v_heads  = cfg_.base.ssm_time_step_rank;
    const uint32_t k_heads  = cfg_.base.ssm_group_count;
    const uint32_t conv_ch  = d_inner + 2 * k_heads * cfg_.base.ssm_state_size;
    dn_state_ = std::make_unique<DeltaNetState>(DeltaNetState::Hparams{
        static_cast<uint32_t>(n_dn), max_batch_size, d_inner / v_heads, cfg_.base.ssm_state_size,
        v_heads, conv_ch, cfg_.base.ssm_conv_kernel, backend});

    // The n-gram conv history: a conv-only row of hc·n_embd channels over
    // (kernel−1)·dilation earlier tokens. conv_kernel is history + 1 because
    // DeltaNetState sizes its conv row as (conv_kernel − 1) · conv_channels.
    const NgramShape sh = ngram_shape();
    ngram_state_ = std::make_unique<DeltaNetState>(DeltaNetState::Hparams{
        1u, max_batch_size, 1u, 1u, 1u, cfg_.hc * m.embedding_length,
        static_cast<uint32_t>(sh.history() + 1), backend});
    ngram_history_.by_slot.assign(max_batch_size, {});
    dn_state_->set_before_access([this] { settle(); });
    ngram_state_->set_before_access([this] { settle(); });

    bind_weights();
    shared_reading_ = model_.has_metal_backend() &&
        qsa_shared_reading_supported(backend, qsa_params(), kv_type, context_len, cfg_.kpool, cfg_.indexer_top_k / cfg_.kpool);

    one_visit_ = model_.has_metal_backend();
    for (const LayerWeights& w : layers_)
        one_visit_ = one_visit_ && moe_one_visit_supported(backend, w.blk.moe_exp_gate_weight, w.blk.moe_exp_up_weight,
                                                           w.blk.moe_exp_down_weight, moe_hp_.top_k);

    one_trip_ = model_.has_metal_backend();
    for (const LayerWeights& w : layers_)
        for (const HcWeights* hw : {&w.hc_attn, &w.hc_ffn})
            one_trip_ = one_trip_ && hc_one_trip_supported(backend, *hw, m.embedding_length, cfg_.hc);

    rotate_matrices(backend);

    std::cout << "[qwen4] " << n_kv << " QSA attention layers (top " << cfg_.indexer_top_k << " of blocks of "
              << cfg_.kpool << ", ctx " << context_len << (shared_reading_ ? ", shared reading" : "") << (one_visit_ ? ", one-visit experts" : "") << (one_trip_ ? ", one-trip streams" : "") << (rotated_ ? ", whole-number matrices" : "") << "), "
              << n_dn << " DeltaNet layers, hc=" << cfg_.hc << ", n-gram layer " << cfg_.ngram_layer
              << (cfg_.base.has_mtp_head() ? ", MTP head held out" : "") << std::endl;
}

void Qwen4ForwardPass::rotate_matrices(ggml_backend_t backend)
{
    if (!model_.has_metal_backend()) return;
    const int32_t d = static_cast<int32_t>(meta_.attention_key_length);
    const int32_t n_z   = static_cast<int32_t>(cfg_.base.ssm_inner_size);
    const int32_t n_qkv = n_z + static_cast<int32_t>(2 * cfg_.base.ssm_group_count * cfg_.base.ssm_state_size);
    std::vector<RotatedSource> sources;   // three per layer: attn, shexp gate + up, shexp down
    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        const LayerWeights& L = layers_[il];
        // Streamed experts mean that memory is short: no second copies then.
        if (!L.blk.moe_exp_gate_weight->data) return;
        if (cfg_.base.is_full_attention_layer(il))
            sources.push_back({{L.qsa.q, L.qsa.k, L.qsa.v},
                               {2 * d * static_cast<int32_t>(meta_.attention_head_count),
                                d * static_cast<int32_t>(meta_.attention_head_count_kv),
                                d * static_cast<int32_t>(meta_.attention_head_count_kv)}});
        else if (L.qkv_gate)
            sources.push_back({{L.qkv_gate}, {n_qkv, n_z}});
        else
            sources.push_back({{L.blk.attn_qkv_weight, L.blk.attn_gate_weight}, {n_qkv, n_z}});
        ggml_tensor* gate = L.blk.moe_shexp_gate_w;
        sources.push_back({{gate, L.blk.moe_shexp_up_weight},
                           {static_cast<int32_t>(gate->ne[1]), static_cast<int32_t>(L.blk.moe_shexp_up_weight->ne[1])}});
        sources.push_back({{L.blk.moe_shexp_down_weight}, {static_cast<int32_t>(L.blk.moe_shexp_down_weight->ne[1])}});
    }
    for (const RotatedSource& s : sources)
        if (!rotated_matrix_supported(backend, s)) return;
    rotated_ = std::make_unique<RotatedMatrices>(backend, sources);
    for (uint32_t il = 0; il < n_main_layers_; ++il)
        rotated_layers_.push_back({rotated_->at(3 * il), rotated_->at(3 * il + 1), rotated_->at(3 * il + 2)});
}

void Qwen4ForwardPass::bind_weights()
{
    auto req = [&](const std::string& n) -> ggml_tensor* {
        ggml_tensor* t = model_.find_tensor(n);
        if (!t) throw std::runtime_error("qwen4exp: tensor '" + n + "' expected loaded, actual absent");
        return t;
    };
    auto opt = [&](const std::string& n) { return model_.find_tensor(n); };
    auto hc_weights = [&](const std::string& pre) {
        HcWeights w;
        w.norm = req(pre + "norm.weight");
        w.up   = req(pre + "up.weight");
        w.down_inject = opt(pre + "down_inject.weight");
        if (!w.down_inject) {
            w.down   = req(pre + "down.weight");
            w.inject = req(pre + "inject.weight");
        }
        return w;
    };

    layers_.resize(n_main_layers_);
    for (uint32_t il = 0; il < n_main_layers_; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        LayerWeights& L = layers_[il];
        TransformerBlock& t = L.blk;
        t.moe_router_weight     = req(b + "ffn_gate_inp.weight");
        t.moe_shexp_gate        = req(b + "ffn_gate_inp_shexp.weight");
        t.moe_exp_gate_weight   = req(b + "ffn_gate_exps.weight");
        t.moe_exp_up_weight     = req(b + "ffn_up_exps.weight");
        t.moe_exp_down_weight   = req(b + "ffn_down_exps.weight");
        t.moe_shexp_gate_w      = req(b + "ffn_gate_shexp.weight");
        t.moe_shexp_up_weight   = req(b + "ffn_up_shexp.weight");
        t.moe_shexp_down_weight = req(b + "ffn_down_shexp.weight");
        if (cfg_.base.is_full_attention_layer(il)) {
            t.attn_q_weight      = req(b + "attn_q.weight");
            t.attn_k_weight      = req(b + "attn_k.weight");
            t.attn_v_weight      = req(b + "attn_v.weight");
            t.attn_output_weight = req(b + "attn_output.weight");
            t.attn_q_norm_weight = req(b + "attn_q_norm.weight");
            t.attn_k_norm_weight = req(b + "attn_k_norm.weight");
            L.qsa.q      = t.attn_q_weight;   L.qsa.q_norm = t.attn_q_norm_weight;
            L.qsa.k      = t.attn_k_weight;   L.qsa.k_norm = t.attn_k_norm_weight;
            L.qsa.v      = t.attn_v_weight;   L.qsa.out    = t.attn_output_weight;
            L.qsa.idx_q      = req(b + "indexer.q_proj.weight");
            L.qsa.idx_k      = req(b + "indexer.k_proj.weight");
            L.qsa.idx_q_norm = req(b + "indexer.q_norm.weight");
            L.qsa.idx_k_norm = req(b + "indexer.k_norm.weight");
        } else {
            t.ssm_a             = req(b + "ssm_a");
            t.ssm_conv1d_weight = req(b + "ssm_conv1d.weight");
            t.ssm_dt_bias       = req(b + "ssm_dt.bias");
            t.ssm_norm_weight   = req(b + "ssm_norm.weight");
            t.ssm_out_weight    = req(b + "ssm_out.weight");
            L.qkv_gate = opt(b + "attn_qkv_gate.weight");
            if (!L.qkv_gate) { t.attn_qkv_weight = req(b + "attn_qkv.weight"); t.attn_gate_weight = req(b + "attn_gate.weight"); }
            L.beta_alpha = opt(b + "ssm_beta_alpha.weight");
            if (!L.beta_alpha) { t.ssm_beta_weight = req(b + "ssm_beta.weight"); t.ssm_alpha_weight = req(b + "ssm_alpha.weight"); }
        }
        L.hc_attn = hc_weights(b + "hc_attn_");
        L.hc_ffn  = hc_weights(b + "hc_ffn_");
    }

    hc_head_.norm = req("output_hc_norm.weight");
    hc_head_.down = req("output_hc_down.weight");
    hc_head_.up   = req("output_hc_up.weight");

    const std::string nb = "blk." + std::to_string(cfg_.ngram_layer) + ".";
    ngram_w_.table      = req("per_layer_token_embd.weight");
    ngram_w_.key        = req(nb + "ple_key.weight");
    ngram_w_.value      = req(nb + "ple_value.weight");
    ngram_w_.norm_key   = req(nb + "ple_norm_key.weight");
    ngram_w_.norm_query = req(nb + "ple_norm_query.weight");
    ngram_w_.norm_conv  = req(nb + "ple_norm_conv.weight");
    ngram_w_.conv       = req(nb + "ple_conv1d.weight");
    if (ggml_tensor* s = opt("per_layer_token_embd.scale")) {
        QINF_ASSERT(s->type == GGML_TYPE_F32 && ggml_nelements(s) == 1,
            "qwen4exp: tensor 'per_layer_token_embd.scale' expected one F32, actual other");
        ggml_backend_tensor_get(s, &ngram_w_.table_scale, 0, sizeof(float));
    }
    QINF_ASSERT(ngram_w_.table->ne[0] == static_cast<int64_t>(cfg_.ngram_head_dim),
        "qwen4exp: tensor 'per_layer_token_embd.weight' ne0 expected " + std::to_string(cfg_.ngram_head_dim) +
        ", actual " + std::to_string(ngram_w_.table->ne[0]));
    // The table is host-mapped (model_registry): a row's first read is a page fault. Page the rows in on
    // their own threads before the gather needs them.
    if (ngram_w_.table->data && ngram_w_.table->buffer && ggml_backend_buffer_is_host(ngram_w_.table->buffer))
        ngram_prefetch_ = std::make_unique<NgramRowPrefetch>(
            ngram_w_.table->data, ngram_w_.table->nb[1], ngram_w_.table->ne[1], kNgramPrefetchThreads);
}

void Qwen4ForwardPass::prefetch_ngram_rows(const std::vector<int32_t>& tokens, const std::vector<uint32_t>& slots,
                                           const std::vector<int64_t>& kv_rows)
{
    if (!ngram_prefetch_) return;
    const std::vector<int32_t> rows = plan_ngram_rows(cfg_.hash, ngram_history_, slots, kv_rows, tokens);
    ngram_prefetch_->start(rows.data(), rows.size());
}

void Qwen4ForwardPass::prefetch_chunk_rows(const std::vector<int32_t>& tokens, uint32_t slot, int pos)
{
    NextChunk next;
    std::swap(next, next_chunk_);   // a hint serves one graph, whether it fits or not
    if (!ngram_prefetch_) return;
    const bool ahead = !next.tokens.empty() && next.slot == slot && next.pos == pos + static_cast<int>(tokens.size());
    // Planned as one span: the next chunk's first tokens hash with this chunk's last ones, which the history does not hold yet.
    std::vector<int32_t> span = tokens;
    if (ahead) span.insert(span.end(), next.tokens.begin(), next.tokens.end());
    std::vector<int64_t> kv(span.size());
    for (size_t t = 0; t < span.size(); ++t) kv[t] = static_cast<int64_t>(pos) + static_cast<int64_t>(t);
    const std::vector<int32_t> rows = plan_ngram_rows(cfg_.hash, ngram_history_, std::vector<uint32_t>(span.size(), slot), kv, span);
    const size_t own = tokens.size() * cfg_.hash.n_heads();
    ngram_prefetch_->start(rows.data(), own);
    if (ahead) ngram_prefetch_->start_ahead(rows.data() + own, rows.size() - own);
}

// ── Feature taps ─────────────────────────────────────────────────────────────

void Qwen4ForwardPass::enable_feature_taps(FeatureTapKind kind, const std::vector<uint32_t>& layers,
                                           uint32_t ring_rows)
{
    if (!supports_feature_tap(kind))
        throw std::runtime_error("qwen4exp feature taps: parameter 'kind' expected attn_input, actual layer_input");
    if (taps_)
        throw std::runtime_error("qwen4exp feature taps: expected off, actual already enabled");
    std::vector<int32_t> map(n_main_layers_, -1);
    for (size_t k = 0; k < layers.size(); ++k) {
        if (layers[k] >= n_main_layers_ || map[layers[k]] >= 0)
            throw std::runtime_error("qwen4exp feature taps: parameter 'layers' expected distinct layers < " +
                                     std::to_string(n_main_layers_) + ", actual " + std::to_string(layers[k]));
        map[layers[k]] = static_cast<int32_t>(k);
    }
    ggml_backend_t backend = model_.has_metal_backend() ? model_.get_backend_metal() : model_.get_backend_cpu();
    taps_ = std::make_unique<FeatureRing>(static_cast<uint32_t>(layers.size()),
                                          static_cast<uint32_t>(meta_.embedding_length),
                                          ring_rows, n_slots_, backend);
    tap_of_layer_ = std::move(map);
}

// ── Graph helpers ────────────────────────────────────────────────────────────

QsaAttnParams Qwen4ForwardPass::qsa_params() const
{
    return QsaAttnParams{
        static_cast<int>(meta_.attention_key_length), static_cast<int>(meta_.attention_head_count),
        static_cast<int>(meta_.attention_head_count_kv), static_cast<int>(cfg_.base.rope_dimension_count),
        static_cast<int>(cfg_.indexer_heads), static_cast<int>(cfg_.indexer_dim),
        meta_.rope_freq_base, static_cast<int>(meta_.context_length), meta_.rms_norm_eps,
        cfg_.base.mrope_sections};
}

NgramShape Qwen4ForwardPass::ngram_shape() const
{
    return NgramShape{static_cast<int64_t>(cfg_.hash.n_heads()),
                      static_cast<int64_t>(cfg_.hash.ngram_size),
                      static_cast<int64_t>(cfg_.ngram_kernel)};
}

HcWeights Qwen4ForwardPass::hc_view(const HcWeights& w)
{
    HcWeights v = w;
    const int64_t n_embd = meta_.embedding_length;
    v.norm = ggml_reshape_2d(arena_.ctx(), w.norm, n_embd, cfg_.hc);
    return v;
}

NgramWeights Qwen4ForwardPass::ngram_view()
{
    NgramWeights v = ngram_w_;
    const int64_t n_embd = meta_.embedding_length;
    v.norm_key   = ggml_reshape_2d(arena_.ctx(), ngram_w_.norm_key,   n_embd, cfg_.hc);
    v.norm_query = ggml_reshape_2d(arena_.ctx(), ngram_w_.norm_query, n_embd, cfg_.hc);
    v.norm_conv  = ggml_reshape_2d(arena_.ctx(), ngram_w_.norm_conv,  n_embd, cfg_.hc);
    return v;
}

TransformerBlock Qwen4ForwardPass::block_for(uint32_t il)
{
    const LayerWeights& L = layers_[il];
    TransformerBlock t = L.blk;
    ggml_context* ctx = arena_.ctx();
    if (L.qkv_gate) {
        const int64_t n_qkv = cfg_.base.ssm_inner_size + 2 * cfg_.base.ssm_group_count * cfg_.base.ssm_state_size;
        const int64_t n_z   = cfg_.base.ssm_inner_size;
        QINF_ASSERT(L.qkv_gate->ne[1] == n_qkv + n_z,
            "qwen4exp: blk." + std::to_string(il) + ".attn_qkv_gate rows expected " + std::to_string(n_qkv + n_z) +
            " (qkv + z), actual " + std::to_string(L.qkv_gate->ne[1]));
        // Rows [0, n_qkv) are the joint QKV projection, the rest the Z gate.
        t.attn_qkv_weight  = ggml_view_2d(ctx, L.qkv_gate, L.qkv_gate->ne[0], n_qkv, L.qkv_gate->nb[1], 0);
        t.attn_gate_weight = ggml_view_2d(ctx, L.qkv_gate, L.qkv_gate->ne[0], n_z, L.qkv_gate->nb[1],
                                          static_cast<size_t>(n_qkv) * L.qkv_gate->nb[1]);
    }
    // The merged tensors themselves, so DeltaNet can run one matmul for each
    // pair (DeltaNetShape; one-token passes only).
    t.attn_qkv_gate_merged  = L.qkv_gate;
    t.ssm_beta_alpha_merged = L.beta_alpha;
    if (L.beta_alpha) {
        const int64_t nv = cfg_.base.ssm_time_step_rank;
        QINF_ASSERT(L.beta_alpha->ne[1] == 2 * nv,
            "qwen4exp: blk." + std::to_string(il) + ".ssm_beta_alpha rows expected " + std::to_string(2 * nv) +
            ", actual " + std::to_string(L.beta_alpha->ne[1]));
        // Rows [0, nv) are beta, [nv, 2nv) alpha.
        t.ssm_beta_weight  = ggml_view_2d(ctx, L.beta_alpha, L.beta_alpha->ne[0], nv, L.beta_alpha->nb[1], 0);
        t.ssm_alpha_weight = ggml_view_2d(ctx, L.beta_alpha, L.beta_alpha->ne[0], nv, L.beta_alpha->nb[1],
                                          static_cast<size_t>(nv) * L.beta_alpha->nb[1]);
    }
    return t;
}

ggml_tensor* Qwen4ForwardPass::build_layers(ggml_cgraph* gf, ggml_tensor* res, ggml_tensor* inp_pos,
                                            ggml_tensor* ngram_emb, bool decode, uint32_t n_tok,
                                            uint32_t slot_idx, const std::vector<uint32_t>& slots,
                                            const std::vector<int32_t>& positions,
                                            const QsaPlanTensors& qsa)
{
    ggml_context* ctx = arena_.ctx();
    const float eps = meta_.rms_norm_eps;
    const NgramShape sh = ngram_shape();
    // A kept check graph replays the words the check before it kept (values, so one graph serves every count).
    const bool replaying = keeping_ && replay_commits_;
    ggml_tensor *replay_n = nullptr, *replay_dn_cols = nullptr, *replay_ngram_cols = nullptr;
    if (replaying) {
        auto input = [&](const char* name, int64_t n) {
            ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
            ggml_set_input(t);
            set_tensor_name(gf, t, name);
            ggml_build_forward_expand(gf, t);
            return t;
        };
        replay_n          = input(ReplayRowsInput::n_, 1);
        replay_dn_cols    = input(ReplayRowsInput::dn_cols_, dn_state_->conv_kernel() - 1);
        replay_ngram_cols = input(ReplayRowsInput::ngram_cols_, sh.history());
        graph_inputs_.add(std::make_unique<ReplayRowsInput>(replay_keep_, kKeptTokens));
    }
    MoELayer::Hparams moe_hp = moe_hp_;
    moe_hp.one_visit = one_visit_ && !expert_banks_ && !plain_ops() && !decode && !batch_ && !keeping_ &&
                       n_tok >= kOneVisitTokens;
    const bool one_trip = one_trip_ && !plain_ops() && !decode && !batch_ && !keeping_ && n_tok >= kOneTripTokens;
    const bool rotated = rotated_ && !plain_ops() && !decode && !batch_ && !keeping_ && n_tok >= kRotatedTokens;
    Qwen35LayerCommon lc{
        ctx, gf, &cfg_.base, &meta_, kv_cache_.get(), dn_state_.get(),
        &moe_hp, /*use_flash=*/false, policy_.routing_source(), DeltaNetOutGate::Sigmoid,
        /*prefill_mask=*/nullptr, /*dn_fused_gates=*/!plain_ops(),
        /*dn_staged=*/staging_ && !replaying, /*dn_stage_group=*/0, /*dn_stage_row0=*/0, expert_banks_, replay_n, replay_dn_cols};
    const int64_t hc_dim = static_cast<int64_t>(cfg_.hc) * meta_.embedding_length;

    // Feature taps: where this step's rows go in the ring (an input value).
    ggml_tensor* tap_cols = nullptr;
    if (taps_) {
        const int64_t n_cols = std::min<int64_t>(n_tok, taps_->rows());
        tap_cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_cols);
        ggml_set_input(tap_cols);
        set_tensor_name(gf, tap_cols, FeatureTapRowsInput::slot_);
        ggml_build_forward_expand(gf, tap_cols);
        graph_inputs_.add(std::make_unique<FeatureTapRowsInput>(
            taps_->rows(), slot_idx, decode || batch_ ? 0u : get_cache_pos(slot_idx)));
    }

    // A client's stop and its attention taps are for prompt passes; checks and decode steps stay whole.
    const bool prompt = is_prompt_pass(decode);
    const uint32_t n_layers = prompt ? policy_.effective_layer_count(n_main_layers_) : n_main_layers_;
    for (uint32_t il = 0; il < n_layers; ++il) {
        if (il == cfg_.ngram_layer && batch_) {
            // A multi-slot pass: one conv sequence per request, ragged.
            ggml_tensor* conv_all = ngram_state_->conv_tensor(0);
            ggml_tensor* out = nullptr;
            for (size_t g = 0; g < batch_->size(); ++g) {
                const Staged& rq = (*batch_)[g];
                ggml_tensor* row = ggml_reshape_3d(ctx, ggml_view_1d(ctx, conv_all, sh.history() * hc_dim,
                                                   static_cast<size_t>(rq.slot) * conv_all->nb[1]), hc_dim, sh.history(), 1);
                ggml_tensor* e = ggml_view_2d(ctx, ngram_emb, ngram_emb->ne[0], rq.n, ngram_emb->nb[1],
                                              rq.row0 * ngram_emb->nb[1]);
                ggml_tensor* r = ggml_view_3d(ctx, res, res->ne[0], res->ne[1], rq.n, res->nb[1], res->nb[2],
                                              rq.row0 * res->nb[2]);
                ggml_tensor* new_state = nullptr;
                ggml_tensor* history_and_new = nullptr;
                ggml_tensor* o = build_ngram_inject(ctx, ngram_view(), e, r, row, sh, rq.n, 1, eps, static_cast<int>(il),
                                                    &new_state, rq.staged ? &history_and_new : nullptr);
                if (rq.staged) {
                    const DeltaNetStage st = ngram_state_->stage(0, static_cast<uint32_t>(g), rq.row0);
                    ggml_tensor* dst = ggml_view_3d(ctx, st.conv, hc_dim, history_and_new->ne[1], 1,
                                                    hc_dim * ggml_element_size(st.conv),
                                                    hc_dim * history_and_new->ne[1] * ggml_element_size(st.conv),
                                                    st.conv0 * ggml_element_size(st.conv));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, history_and_new, dst));
                } else {
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_3d(ctx, new_state, hc_dim, sh.history(), 1,
                                                           new_state->nb[1], new_state->nb[2], 0), row));
                }
                out = out ? ggml_concat(ctx, out, o, 2) : o;
            }
            res = out;
        } else if (il == cfg_.ngram_layer) {
            // The conv history rows of the slot(s) this step writes.
            ggml_tensor* conv_all = ngram_state_->conv_tensor(0);       // [hist·hc_dim, n_slots]
            const std::vector<uint32_t> step_slots = decode ? slots : std::vector<uint32_t>{slot_idx};
            const int64_t n_seqs       = static_cast<int64_t>(step_slots.size());
            const int64_t n_seq_tokens = decode ? 1 : n_tok;
            auto row_of = [&](uint32_t s) {
                return ggml_reshape_3d(ctx, ggml_view_1d(ctx, conv_all, sh.history() * hc_dim,
                                                         static_cast<size_t>(s) * conv_all->nb[1]),
                                       hc_dim, sh.history(), 1);
            };
            ggml_tensor* state_in = row_of(step_slots[0]);
            for (size_t b = 1; b < step_slots.size(); ++b)
                state_in = ggml_concat(ctx, state_in, row_of(step_slots[b]), 2);
            if (replaying) {   // the history after the replayed words, out of what the check before staged
                ggml_tensor* staged = ngram_state_->stage(0).conv;
                state_in = ggml_reshape_3d(ctx, ggml_get_rows(ctx,
                    ggml_view_2d(ctx, staged, hc_dim, sh.history() + kKeptTokens, hc_dim * ggml_element_size(staged), 0),
                    replay_ngram_cols), hc_dim, sh.history(), 1);
            }

            ggml_tensor* new_state = nullptr;
            ggml_tensor* history_and_new = nullptr;
            res = build_ngram_inject(ctx, ngram_view(), ngram_emb, res, state_in, sh,
                                     n_seq_tokens, n_seqs, eps, static_cast<int>(il), &new_state,
                                     staging_ ? &history_and_new : nullptr);
            if (staging_) {
                // Deferred write: the commit windows this.
                ggml_tensor* staged = ngram_state_->stage(0).conv;
                ggml_tensor* dst = ggml_view_3d(ctx, staged, hc_dim, history_and_new->ne[1], 1,
                                                hc_dim * ggml_element_size(staged),
                                                hc_dim * history_and_new->ne[1] * ggml_element_size(staged), 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, history_and_new, dst));
            } else
            for (size_t b = 0; b < step_slots.size(); ++b) {
                ggml_tensor* src = ggml_view_3d(ctx, new_state, hc_dim, sh.history(), 1,
                                                new_state->nb[1], new_state->nb[2], b * new_state->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, src, row_of(step_slots[b])));
            }
        }

        // The n-gram layer adds to the streams in F32; from there on only the mixes read them.
        if (one_trip && il == cfg_.ngram_layer) res = ggml_cast(ctx, res, GGML_TYPE_F16);

        lc.rotated = rotated ? &rotated_layers_[il] : nullptr;
        const TransformerBlock blk = block_for(il);
        const bool ssm = cfg_.base.is_ssm_layer(il);
        const uint32_t dn_idx = ssm ? static_cast<uint32_t>(dn_layer_map_[il]) : 0u;
        const int kv_idx = ssm ? 0 : kv_layer_map_[il];

        HcMix a = build_hc_mix(ctx, res, hc_view(layers_[il].hc_attn), eps, static_cast<int>(il), one_trip);
        if (taps_ && tap_of_layer_[il] >= 0) {
            const int64_t n_cols = tap_cols->ne[0];
            ggml_tensor* rows = ggml_view_2d(ctx, a.mixed, a.mixed->ne[0], n_cols, a.mixed->nb[1],
                                             (a.mixed->ne[1] - n_cols) * a.mixed->nb[1]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, taps_->layer(tap_of_layer_[il]), rows, tap_cols));
        }
        ggml_tensor* cur = nullptr;
        if (!ssm) {
            // QSA: the attention layers bypass qwen35_family's mixer (E4).
            QsaAttnParams qp = qsa_params();
            qp.shared_reading = shared_reading_ && !decode && !batch_ && !keeping_ && n_tok >= kSharedReadingTokens;
            const std::vector<int>& armed = policy_.attention_taps;
            qp.write_weights = prompt && std::find(armed.begin(), armed.end(), static_cast<int>(il)) != armed.end();
            QsaAttnWeights qw = layers_[il].qsa;
            qw.qkv_rotated = rotated ? &rotated_layers_[il].attn : nullptr;
            cur = build_qsa_attention(ctx, gf, a.mixed, qw, qp,
                                      kv_cache_->get_k_cache_tensor(kv_idx), kv_cache_->get_v_cache_tensor(kv_idx),
                                      idx_cache_->get_k_cache_tensor(kv_idx),
                                      qsa, inp_pos, static_cast<int>(il));
        } else if (batch_) {
            // One DeltaNet chain per request, over its rows.
            ggml_tensor* out = nullptr;
            for (size_t g = 0; g < batch_->size(); ++g) {
                const Staged& rq = (*batch_)[g];
                Qwen35LayerCommon one = lc;
                one.dn_staged      = rq.staged;
                one.dn_stage_group = static_cast<uint32_t>(g);
                one.dn_stage_row0  = rq.row0;
                ggml_tensor* in = ggml_view_2d(ctx, a.mixed, a.mixed->ne[0], rq.n, a.mixed->nb[1], rq.row0 * a.mixed->nb[1]);
                ggml_tensor* o = build_qwen35_mixer_prefill(one, in, blk, inp_pos, rq.n, rq.slot, dn_idx, kv_idx, il);
                out = out ? ggml_concat(ctx, out, o, 1) : o;
            }
            cur = out;
        } else if (decode) {
            cur = build_qwen35_mixer_decode(lc, a.mixed, blk, inp_pos, /*kq_mask=*/nullptr, /*gather=*/nullptr,
                                            /*kv_write_idx=*/nullptr, slots, positions, dn_idx, kv_idx, il);
        } else {
            cur = build_qwen35_mixer_prefill(lc, a.mixed, blk, inp_pos, n_tok, slot_idx, dn_idx, kv_idx, il);
        }
        res = build_hc_combine(ctx, res, cur, a.inject, static_cast<int>(il));

        HcMix f = build_hc_mix(ctx, res, hc_view(layers_[il].hc_ffn), eps, static_cast<int>(il), one_trip);
        cur = build_qwen35_ffn(lc, f.mixed, blk, decode ? Phase::Decode : Phase::Prefill, il);
        res = build_hc_combine(ctx, res, cur, f.inject, static_cast<int>(il));
    }
    if (mtp_ring_) mtp_write_ring(gf, res, n_tok, slot_idx, decode);
    return res;
}

// ── Prefill ──────────────────────────────────────────────────────────────────

void Qwen4ForwardPass::require_tables_fit(size_t n_tok, size_t n_rows) const
{
    size_t layers = 0;
    for (uint32_t il = 0; il < policy_.effective_layer_count(n_main_layers_); ++il)
        layers += cfg_.base.is_full_attention_layer(il) &&
                  std::find(policy_.attention_taps.begin(), policy_.attention_taps.end(), static_cast<int>(il)) != policy_.attention_taps.end();
    const size_t bytes = layers * n_rows * n_tok * meta_.attention_head_count * sizeof(float);
    if (bytes > kMaxTableBytes)
        throw std::runtime_error("qwen4exp prefill: slot 'attention_taps': expected tables of at most " + std::to_string(kMaxTableBytes >> 20) +
                                 " MiB in one pass, actual " + std::to_string(bytes >> 20) + " MiB (" + std::to_string(layers) + " layers, " +
                                 std::to_string(n_tok) + " tokens over " + std::to_string(n_rows) + " rows, " +
                                 std::to_string(meta_.attention_head_count) + " heads): read the text untapped and tap only the tokens that ask");
}

ggml_cgraph* Qwen4ForwardPass::build_prefill_graph(const std::vector<int32_t>& tokens, int pos,
                                                   uint32_t slot_idx, bool want_logits)
{
    const bool prompt = is_prompt_pass(/*decode=*/false);
    if (prompt && policy_.effective_layer_count(n_main_layers_) < n_main_layers_) {
        if (mtp_ring_)
            throw std::runtime_error("qwen4exp prefill: slot 'truncate_after_layer': expected -1 while the MTP head is on (it reads the last of " +
                                     std::to_string(n_main_layers_) + " layers), actual " + std::to_string(policy_.truncate_after_layer));
        if (taps_) require_cut_reaches_taps("qwen4exp", policy_.truncate_after_layer, tap_of_layer_);
    }
    if (prompt && !policy_.attention_taps.empty()) require_tables_fit(tokens.size(), get_cache_pos(slot_idx) + tokens.size());
    if (!keeping_) settle();
    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    const uint32_t n_tok = static_cast<uint32_t>(tokens.size());
    const int64_t n_embd = meta_.embedding_length;
    const int64_t hc     = cfg_.hc;
    require_committed({slot_idx}, "prefill");
    make_room(slot_idx, get_cache_pos(slot_idx) + n_tok);
    // Page in this chunk's n-gram rows while the graph is built, allocated and filled (the rows are the same as set_input's).
    prefetch_chunk_rows(tokens, slot_idx, pos);

    register_qwen35_common_inputs(graph_inputs_, cfg_.base);
    add_routing_replay_input();
    const uint32_t row0 = get_cache_pos(slot_idx);
    QsaStepPlan plan = make_qsa_plan(std::vector<uint32_t>(n_tok, slot_idx), [&] {
        std::vector<uint32_t> r(n_tok);
        for (uint32_t t = 0; t < n_tok; ++t) r[t] = row0 + t;
        return r; }(), slot_rows_, cfg_.kpool, cfg_.indexer_top_k / cfg_.kpool,
        static_cast<uint32_t>(n_pos_per_token()), keeping_ ? kSpareBlocks : 0);
    if (prompt && !policy_.attention_taps.empty()) name_open_rows(plan, row0);
    const QsaPlanTensors qsa = build_qsa_plan_tensors(ctx, gf, plan);
    if (keeping_) {   // run again for later steps: the plan is recomputed from each one
        QsaPlanParams pp = qsa_plan_params();
        pp.spare_step = kSpareBlocks;
        pp.pool_first = plan.pool_first;
        graph_inputs_.add(std::make_unique<QsaPlanInput>(pp));
    } else {
        graph_inputs_.add(std::make_unique<QsaPlanInput>(std::move(plan), &slot_rows_));
    }
    graph_inputs_.add(std::make_unique<NgramRowsInput>(cfg_.hash, ngram_history_, slot_idx, ngram_prefetch_.get()));
    if (cfg_.base.mrope_sections.active)
        mrope_kv_base_ = static_cast<int>(get_cache_pos(slot_idx));

    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    const NgramShape sh = ngram_shape();
    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, sh.n_heads * n_tok);
    ggml_set_input(rows);
    set_tensor_name(gf, rows, NgramRowsInput::slot_);
    ggml_build_forward_expand(gf, rows);
    ggml_tensor* emb = build_ngram_gather(ctx, ngram_w_, rows, sh, n_tok);

    ggml_tensor* res = build_hc_expand(ctx, inpL, hc);
    res = build_layers(gf, res, inp_pos, emb, /*decode=*/false, n_tok, slot_idx, {}, {}, qsa);

    if (!want_logits) {
        ggml_build_forward_expand(gf, res);
        ggml_set_output(res);
        return gf;
    }
    // Slice to the logit-producing position(s) on the flat residual, then the
    // final mixer — which is the output norm — and the LM head.
    ggml_tensor* flat = build_out_ids_slice(gf, ggml_reshape_2d(ctx, res, n_embd * hc, n_tok));
    if (flat->type != GGML_TYPE_F32) flat = ggml_cast(ctx, flat, GGML_TYPE_F32);   // one-trip streams, every position kept
    ggml_tensor* res_out = ggml_reshape_3d(ctx, flat, n_embd, hc, flat->ne[1]);
    HcMix head = build_hc_mix(ctx, res_out, hc_view(hc_head_), meta_.rms_norm_eps, -1);
    if (listing_) {
        const ShortListScores s = build_short_list_head(ctx, short_list_, model_.get_output_weight(), head.mixed);
        for (const auto& [t, name] : {std::pair{head.mixed, "final_norm"}, {s.ids, "short_ids"}, {s.rough, "short_rough"},
                                      {s.scores, "short_scores"}}) {
            set_tensor_name(gf, t, name);
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
        return gf;
    }
    build_output_head_prenormed(gf, head.mixed);
    return gf;
}

// ── Decode ───────────────────────────────────────────────────────────────────

ggml_cgraph* Qwen4ForwardPass::build_decoding_graph(const std::vector<int32_t>& tokens,
                                                    const std::vector<uint32_t>& slots,
                                                    const std::vector<int32_t>&  positions)
{
    settle();
    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    const uint32_t n_batch = static_cast<uint32_t>(tokens.size());
    require_committed(slots, "decode");
    for (uint32_t s : slots) make_room(s, get_cache_pos(s) + 1);

    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");

    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_batch * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    register_qwen35_common_inputs(graph_inputs_, cfg_.base);
    QsaPlanParams plan_params = qsa_plan_params();
    const QsaStepPlan plan = make_qsa_plan(slots, decode_kv_rows(slots, positions), slot_rows_,
                                           plan_params.kpool, plan_params.top_blocks, plan_params.n_pos);
    const QsaPlanTensors qsa = build_qsa_plan_tensors(ctx, gf, plan);
    // The plan is RECOMPUTED from each step's slots and rows (not carried from
    // this build), so a retained graph is refilled with the current step's rows.
    plan_params.pool_first = plan.pool_first;
    graph_inputs_.add(std::make_unique<QsaPlanInput>(plan_params));
    add_routing_replay_input();
    graph_inputs_.add(std::make_unique<NgramRowsInput>(cfg_.hash, ngram_history_, /*prefill_slot=*/0u, ngram_prefetch_.get()));

    const NgramShape sh = ngram_shape();
    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, sh.n_heads * n_batch);
    ggml_set_input(rows);
    set_tensor_name(gf, rows, NgramRowsInput::slot_);
    ggml_build_forward_expand(gf, rows);
    ggml_tensor* emb = build_ngram_gather(ctx, ngram_w_, rows, sh, n_batch);

    ggml_tensor* res = build_hc_expand(ctx, inpL, cfg_.hc);
    res = build_layers(gf, res, inp_pos, emb, /*decode=*/true, n_batch, 0, slots, positions, qsa);

    HcMix head = build_hc_mix(ctx, res, hc_view(hc_head_), meta_.rms_norm_eps, -1);
    build_output_head_prenormed(gf, head.mixed);
    return gf;
}

// ── Copy speculation: verify, then commit ────────────────────────────────────

void Qwen4ForwardPass::require_committed(const std::vector<uint32_t>& slots, const char* what) const {
    for (const Staged& p : staged_) {
        if (p.cleared || !p.staged) continue;
        for (uint32_t s : slots)
            if (s == p.slot)
                throw std::runtime_error(std::string("qwen4exp ") + what + ": slot " + std::to_string(s) +
                                         " expected no uncommitted verify, actual " + std::to_string(p.n) +
                                         " tokens awaiting commit");
    }
}

void Qwen4ForwardPass::reserve_verify_staging()
{
    dn_state_->enable_staging(kMaxVerify, kMaxVerifySlots);
    ngram_state_->enable_staging(kMaxVerify, kMaxVerifySlots);
    if (keep_checks_ && replay_commits_ && !expert_banks_) dn_state_->enable_replay(kKeptTokens);
    if (keep_checks_ && !expert_banks_ && !kept_) reserve_kept_checks();
}

ForwardPassBase::KeptVerifyStats Qwen4ForwardPass::kept_verify_stats() const
{
    if (!kept_) return {};
    return {kept_->capacity(), kept_->hits(), kept_->misses(), kept_->bytes()};
}

// ── Kept check graphs ────────────────────────────────────────────────────────

// The entry's graph is built and filled in its own arena and inputs, through the recipe's helpers (as the MTP head's is).
struct Qwen4ForwardPass::KeptScope {
    Qwen4ForwardPass* f;
    KeptGraphs::Entry& e;
    bool listed;
    KeptScope(Qwen4ForwardPass* pass, KeptGraphs::Entry& entry, bool with_list) : f(pass), e(entry), listed(with_list) { swap(true); }
    ~KeptScope() { swap(false); }
    void swap(bool on) {
        f->arena_.swap(e.arena);
        std::swap(f->graph_inputs_, e.inputs);
        f->keeping_ = on;
        f->listing_ = on && listed;
    }
};

// Not kept: a pass whose graph depends on more than its shape (expert streaming's scheduler hook, a
// readout, replayed routing, image positions), one wider than the reserved memory, and one below the
// length where the QSA list is full, where every completed block changes the shape.
bool Qwen4ForwardPass::can_keep_check(uint32_t slot, uint32_t n) const
{
    return keep_checks_ && n <= kKeptTokens && !expert_banks_ && !reads_intermediates() && !policy_.routing_replay &&
           !has_rope_divergence(slot) && (get_cache_pos(slot) + n) / cfg_.kpool >= cfg_.indexer_top_k / cfg_.kpool;
}

// The entries and their compute memory, sized for the widest check at the end of the context. Without it
// the first use of each entry, and each growth of the conversation, allocates a Metal buffer mid-request
// (8 ms measured, against 1.4 for a build). Only slot 0's position moves meanwhile, no row and no state.
void Qwen4ForwardPass::reserve_kept_checks()
{
    std::vector<ggml_backend_t> backends;
    if (model_.has_metal_backend()) backends.push_back(model_.get_backend_metal());
    backends.push_back(model_.get_backend_cpu());
    auto kept = std::make_unique<KeptGraphs>(backends, kKeptChecks, kKeptArenaBytes);
    const uint32_t n_ctx = kv_cache_->get_n_ctx_max(), pos = kv_cache_->get_pos(0);
    if (n_ctx > kKeptTokens) {
        const std::vector<int32_t> tokens(kKeptTokens, 0);
        const uint32_t base = n_ctx - kKeptTokens;
        const bool slice = slice_prefill_head();
        const auto as_verify = [&](bool on) {
            kv_cache_->set_pos(on ? base : pos, 0);
            set_slice_prefill_head(on ? false : slice);
            staging_ = on;
            reserving_ = on;   // sized for the end of the context, not run: no slot needs that room
        };
        as_verify(true);
        try {
            for (auto& e : kept->entries()) {
                const KeptScope scope(this, *e, static_cast<bool>(short_list_));   // the larger of the two forms
                ggml_cgraph* gf = build_prefill_graph(tokens, static_cast<int>(base), 0);
                if (const size_t used = ggml_used_mem(arena_.ctx()); used > kKeptArenaBytes / 4 * 3)
                    throw std::runtime_error("qwen4exp kept checks: a graph of " + std::to_string(kKeptTokens) +
                                             " tokens expected to take at most 3/4 of kKeptArenaBytes (" +
                                             std::to_string(kKeptArenaBytes) + "), actual " + std::to_string(used));
                if (!ggml_backend_sched_reserve(e->sched, gf))
                    throw std::runtime_error("qwen4exp kept checks: reserving a check of " + std::to_string(kKeptTokens) +
                                             " tokens at row " + std::to_string(base) + " expected to succeed, actual failure");
            }
        } catch (...) {
            as_verify(false);
            throw;
        }
        as_verify(false);
    }
    mrope_kv_base_ = -1;
    kept_ = std::move(kept);
}

// The verify pass on a kept graph: same graph as run_prefill's plus room to grow, same bits
// (test_qwen4_copy_speculation). The caller has set staging_.
ggml_cgraph* Qwen4ForwardPass::run_kept_check(const std::vector<int32_t>& tokens, uint32_t slot, bool listed)
{
    const uint32_t n = static_cast<uint32_t>(tokens.size()), base = get_cache_pos(slot);
    make_room(slot, base + n);   // before the key: more room is another layout, another graph
    const std::vector<uint32_t> slots(n, slot);
    std::vector<int32_t>  positions(n);   // text only: rope position == KV row
    std::iota(positions.begin(), positions.end(), static_cast<int32_t>(base));
    const QsaPlanParams pp = qsa_plan_params();
    const QsaPlanShape sh = make_qsa_plan_shape(slots, std::vector<uint32_t>(positions.begin(), positions.end()),
                                                pp.n_ctx_max, pp.kpool, pp.top_blocks, pp.n_pos, kSpareBlocks);
    // The slot is baked in (its DeltaNet and n-gram state rows); so are the rings, on or off.
    if (replay_commits_) {
        if (unsettled_.keep > 0 && unsettled_.slot != slot) settle();   // one slot's words at a time
        replay_keep_ = unsettled_.keep;
        if (replay_keep_ == 0) {   // the states are current: a chain starts from their conv windows
            dn_state_->seed_replay(slot);
            std::vector<float> history(ngram_state_->conv_slot_floats());
            ngram_state_->get_conv(0, slot, history.data());
            ggml_backend_tensor_set(ngram_state_->stage(0).conv, history.data(), 0, history.size() * sizeof(float));
        }
    }
    KeptGraphs::Entry& e = kept_->take(DecodeShapeKey{{slot, sh.n_tokens, sh.n_new, sh.n_pool, sh.n_top, sh.tail_len,
                                                       taps_ ? 1 : 0, mtp_ring_ ? 1 : 0, listed ? 1 : 0,
                                                       static_cast<int64_t>(slot_rows_.version)}});
    {
        const KeptScope scope(this, e, listed);
        if (!e.gf) {
            ggml_backend_sched_reset(e.sched);
            ggml_cgraph* gf = build_prefill_graph(tokens, static_cast<int>(base), slot);
            if (!ggml_backend_sched_alloc_graph(e.sched, gf))
                throw std::runtime_error("qwen4exp kept check: allocating a check of " + std::to_string(n) +
                                         " tokens expected to succeed, actual failure");
            mrope_kv_base_ = -1;   // consumed by set_prefill_inputs elsewhere; here every row is explicit
            e.gf = gf;
        }
        set_decode_inputs(e.gf, tokens, slots, positions);
    }
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(e.sched, e.gf), "verify (kept graph)");
    unsettled_ = {};   // replayed: the states stand where this check began
    replayed_ = replay_commits_;
    advance_cache(n, slot);
    return e.gf;
}

std::vector<float> Qwen4ForwardPass::verify_tokens(const std::vector<int32_t>& tokens, uint32_t slot,
                                                   ggml_backend_sched_t scheduler)
{
    std::vector<float> logits;
    verify_around(tokens, slot, scheduler, [&] {
        logits = can_keep_check(slot, static_cast<uint32_t>(tokens.size()))
                     ? get_output_logits(run_kept_check(tokens, slot, /*listed=*/false))
                     : run_prefill(tokens, get_rope_pos(slot), slot, scheduler);
    });
    return logits;
}

// ── IShortList ───────────────────────────────────────────────────────────────

void Qwen4ForwardPass::set_short_list(const ShortListHead& head)
{
    if (!head || !head.margin) throw std::runtime_error("qwen4exp short list: slot 'head' expected its tensors with margins, actual null");
    if (kept_) throw std::runtime_error("qwen4exp short list: expected before the check graphs are reserved, actual after");
    if (!short_list_supported(model_.get_backend_metal(), model_.get_output_weight()))
        throw std::runtime_error("qwen4exp short list: output matrix expected a type the backend scores by listed rows (q6_K on Metal), actual " +
                                 std::string(ggml_type_name(model_.get_output_weight()->type)));
    short_list_ = head;
}

IShortList::Listed Qwen4ForwardPass::verify_tokens_listed(const std::vector<int32_t>& tokens, uint32_t slot,
                                                          ggml_backend_sched_t scheduler)
{
    if (!can_verify_listed(slot, static_cast<uint32_t>(tokens.size())))
        throw std::runtime_error("qwen4exp listed verify: can_verify_listed expected=true actual=false (slot " +
                                 std::to_string(slot) + ", " + std::to_string(tokens.size()) + " tokens)");
    Listed out;
    verify_around(tokens, slot, scheduler, [&] {
        ggml_cgraph* gf = run_kept_check(tokens, slot, /*listed=*/true);
        const auto read = [gf](const char* name, auto& to) {
            ggml_tensor* t = ggml_graph_get_tensor(gf, name);
            if (!t) throw std::runtime_error(std::string("qwen4exp listed verify: tensor '") + name + "' expected in the graph, actual missing");
            to.resize(static_cast<size_t>(ggml_nelements(t)));
            ggml_backend_tensor_get(t, to.data(), 0, ggml_nbytes(t));
        };
        read("short_ids", out.ids);
        read("short_rough", out.rough);
        read("short_scores", out.scores);
        read("final_norm", listed_states_);
    });
    return out;
}

std::vector<float> Qwen4ForwardPass::whole_scores(ggml_backend_sched_t scheduler)
{
    if (listed_states_.empty())
        throw std::runtime_error("qwen4exp whole scores: expected a listed verify before, actual none");
    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_tensor* output = model_.get_output_weight();
    ggml_tensor* x = ggml_new_tensor_2d(arena_.ctx(), GGML_TYPE_F32, output->ne[0],
                                        static_cast<int64_t>(listed_states_.size()) / output->ne[0]);
    ggml_set_input(x);
    ggml_set_name(x, "listed_states");
    ggml_tensor* logits = ggml_mul_mat(arena_.ctx(), output, x);
    ggml_set_name(logits, "logits");
    ggml_build_forward_expand(gf, logits);
    ggml_backend_sched_reset(scheduler);
    if (!ggml_backend_sched_alloc_graph(scheduler, gf))
        throw std::runtime_error("qwen4exp whole scores: allocating " + std::to_string(x->ne[1]) +
                                 " positions expected to succeed, actual failure");
    ggml_backend_tensor_set(x, listed_states_.data(), 0, ggml_nbytes(x));
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(scheduler, gf), "whole scores");
    std::vector<float> all = get_output_logits(gf);
    ggml_backend_sched_reset(scheduler);   // the caller may be about to use it
    listed_states_.clear();
    return all;
}

void Qwen4ForwardPass::verify_around(const std::vector<int32_t>& tokens, uint32_t slot, ggml_backend_sched_t scheduler,
                                     const std::function<void()>& pass)
{
    const uint32_t n = static_cast<uint32_t>(tokens.size());
    if (n < 1 || n > kMaxVerify)
        throw std::runtime_error("qwen4exp verify: slot 'tokens' expected 1.." + std::to_string(kMaxVerify) +
                                 ", actual " + std::to_string(n));
    if (!staged_.empty())
        throw std::runtime_error("qwen4exp verify: slot " + std::to_string(slot) +
                                 " expected no uncommitted verify, actual one of slot " +
                                 std::to_string(staged_.front().slot));
    reserve_verify_staging();
    settle_sched_ = scheduler;
    replayed_ = false;
    listed_states_.clear();

    const uint32_t base = get_cache_pos(slot);
    const bool slice = slice_prefill_head();
    set_slice_prefill_head(false);   // every row of the verify is read
    staging_ = true;
    {   // The draft is known: page its n-gram rows in while the verify graph is built.
        const int64_t rope = get_rope_pos(slot);
        std::vector<int64_t> kv(n);
        for (uint32_t t = 0; t < n; ++t) kv[t] = rope + t;
        prefetch_ngram_rows(tokens, std::vector<uint32_t>(n, slot), kv);
    }
    try {
        pass();
    } catch (...) {
        staging_ = false;
        set_slice_prefill_head(slice);
        throw;
    }
    staging_ = false;
    set_slice_prefill_head(slice);
    staged_ = {{slot, base, n, 0}};
}

// Several slots' rows in one decode-style graph: one token/position/slot row per
// token (QSA, the n-gram rows and the positions are per row already), and one
// DeltaNet and n-gram conv chain per slot (batch_).
std::vector<float> Qwen4ForwardPass::verify_batch(const std::vector<VerifyRequest>& requests,
                                                  ggml_backend_sched_t scheduler)
{
    if (!staged_.empty())
        throw std::runtime_error("qwen4exp verify_batch: expected no uncommitted verify, actual one of slot " +
                                 std::to_string(staged_.front().slot));
    if (requests.empty() || requests.size() > kMaxVerifySlots)
        throw std::runtime_error("qwen4exp verify_batch: slot 'requests' expected 1.." +
                                 std::to_string(kMaxVerifySlots) + ", actual " + std::to_string(requests.size()));
    std::vector<int32_t>  tokens, positions;
    std::vector<uint32_t> slots;
    std::vector<Staged>   plan_rows;
    for (const VerifyRequest& rq : requests) {
        if (rq.tokens.empty())
            throw std::runtime_error("qwen4exp verify_batch: slot " + std::to_string(rq.slot) +
                                     " expected at least one token, actual none");
        for (const Staged& p : plan_rows)
            if (p.slot == rq.slot)
                throw std::runtime_error("qwen4exp verify_batch: slot " + std::to_string(rq.slot) +
                                         " expected once, actual twice");
        const uint32_t base = get_cache_pos(rq.slot);
        const uint32_t n = static_cast<uint32_t>(rq.tokens.size());
        plan_rows.push_back({rq.slot, base, n, static_cast<uint32_t>(tokens.size()), /*staged=*/n > 1});
        for (uint32_t i = 0; i < n; ++i) {
            tokens.push_back(rq.tokens[i]);
            slots.push_back(rq.slot);
            positions.push_back(static_cast<int32_t>(base + i));
        }
    }
    if (tokens.size() > kMaxVerify)
        throw std::runtime_error("qwen4exp verify_batch: total tokens expected <= " + std::to_string(kMaxVerify) +
                                 ", actual " + std::to_string(tokens.size()));
    for (const Staged& p : plan_rows) make_room(p.slot, p.base + p.n);
    dn_state_->enable_staging(kMaxVerify, kMaxVerifySlots);
    ngram_state_->enable_staging(kMaxVerify, kMaxVerifySlots);
    settle();   // before the pass stages its own words
    replayed_ = false;
    prefetch_ngram_rows(tokens, slots, std::vector<int64_t>(positions.begin(), positions.end()));

    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    const uint32_t n_batch = static_cast<uint32_t>(tokens.size());
    ggml_tensor* inpL = embedding(gf, tokens);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_batch * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);
    register_qwen35_common_inputs(graph_inputs_, cfg_.base);
    QsaPlanParams pp = qsa_plan_params();
    const QsaStepPlan plan = make_qsa_plan(slots, std::vector<uint32_t>(positions.begin(), positions.end()),
                                           slot_rows_, pp.kpool, pp.top_blocks, pp.n_pos);
    const QsaPlanTensors qsa = build_qsa_plan_tensors(ctx, gf, plan);
    pp.pool_first = plan.pool_first;
    graph_inputs_.add(std::make_unique<QsaPlanInput>(pp));
    add_routing_replay_input();
    graph_inputs_.add(std::make_unique<NgramRowsInput>(cfg_.hash, ngram_history_, /*prefill_slot=*/0u, ngram_prefetch_.get()));
    const NgramShape sh = ngram_shape();
    ggml_tensor* rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, sh.n_heads * n_batch);
    ggml_set_input(rows);
    set_tensor_name(gf, rows, NgramRowsInput::slot_);
    ggml_build_forward_expand(gf, rows);
    ggml_tensor* emb = build_ngram_gather(ctx, ngram_w_, rows, sh, n_batch);
    ggml_tensor* res = build_hc_expand(ctx, inpL, cfg_.hc);
    batch_ = &plan_rows;
    try {
        res = build_layers(gf, res, inp_pos, emb, /*decode=*/false, n_batch, 0, slots, positions, qsa);
    } catch (...) {
        batch_ = nullptr;
        throw;
    }
    batch_ = nullptr;
    HcMix head = build_hc_mix(ctx, res, hc_view(hc_head_), meta_.rms_norm_eps, -1);
    build_output_head_prenormed(gf, head.mixed);

    ggml_backend_sched_reset(scheduler);
    ggml_backend_sched_alloc_graph(scheduler, gf);
    set_decode_inputs(gf, tokens, slots, positions);
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(scheduler, gf), "verify_batch");
    std::vector<float> logits = get_output_logits(gf);
    for (const Staged& p : plan_rows) advance_cache(p.n, p.slot);
    staged_ = std::move(plan_rows);
    return logits;
}

void Qwen4ForwardPass::commit_verified(uint32_t keep, uint32_t slot, ggml_backend_sched_t scheduler)
{
    if (staged_.size() != 1 || staged_.front().slot != slot)
        throw std::runtime_error("qwen4exp commit: slot " + std::to_string(slot) +
                                 " expected a verify awaiting commit, actual none");
    commit_staged({keep}, scheduler);
}

void Qwen4ForwardPass::commit_batch(const std::vector<uint32_t>& keep, ggml_backend_sched_t scheduler)
{
    if (staged_.empty())
        throw std::runtime_error("qwen4exp commit_batch: expected a verify awaiting commit, actual none");
    commit_staged(keep, scheduler);
}

void Qwen4ForwardPass::commit_staged(const std::vector<uint32_t>& keep, ggml_backend_sched_t scheduler)
{
    if (keep.size() != staged_.size())
        throw std::runtime_error("qwen4exp commit: slot 'keep' expected " + std::to_string(staged_.size()) +
                                 " entries, actual " + std::to_string(keep.size()));
    for (size_t g = 0; g < staged_.size(); ++g)
        if (!staged_[g].cleared && (keep[g] < 1 || keep[g] > staged_[g].n))
            throw std::runtime_error("qwen4exp commit: slot 'keep' expected 1.." + std::to_string(staged_[g].n) +
                                     " (slot " + std::to_string(staged_[g].slot) + "), actual " +
                                     std::to_string(keep[g]));
    if (replayed_) {   // the next check of the slot takes them along
        replayed_ = false;
        const Staged p = staged_.front();
        staged_.clear();
        if (p.cleared) return;
        unsettled_ = {p.slot, keep[0]};
        set_cache_pos(p.base + keep[0], p.slot);
        return;
    }
    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    const uint32_t n_dn = dn_state_->n_dn_layers();
    const NgramShape sh = ngram_shape();
    const int64_t hc_dim = static_cast<int64_t>(cfg_.hc) * meta_.embedding_length;
    ggml_tensor* conv_all = ngram_state_->conv_tensor(0);
    bool any = false;
    for (size_t g = 0; g < staged_.size(); ++g) {
        const Staged& p = staged_[g];
        if (p.cleared || !p.staged) continue;
        any = true;
        const uint32_t group = static_cast<uint32_t>(g);
        for (uint32_t i = 0; i < n_dn; ++i)
            build_deltanet_commit(ctx, gf, dn_state_.get(), i, p.slot, p.n, keep[g], group, p.row0);
        const DeltaNetStage st = ngram_state_->stage(0, group, p.row0);
        ggml_tensor* staged = ggml_view_1d(ctx, st.conv, (sh.history() + p.n) * hc_dim,
                                           st.conv0 * ggml_element_size(st.conv));
        ggml_tensor* dst = ggml_view_2d(ctx, conv_all, hc_dim, sh.history(), hc_dim * ggml_element_size(conv_all),
                                        static_cast<size_t>(p.slot) * conv_all->nb[1]);
        build_ngram_history_commit(ctx, gf, staged, dst, sh, p.n, keep[g]);
    }
    if (any) {
        ggml_backend_sched_reset(scheduler);
        ggml_backend_sched_alloc_graph(scheduler, gf);
        qinf::engine::require_compute_success(
            ggml_backend_sched_graph_compute(scheduler, gf), "commit_verified");
    }
    for (size_t g = 0; g < staged_.size(); ++g)
        if (!staged_[g].cleared) set_cache_pos(staged_[g].base + keep[g], staged_[g].slot);
    staged_.clear();
}

void Qwen4ForwardPass::settle()
{
    if (unsettled_.keep == 0) return;
    const Unsettled u = unsettled_;
    unsettled_ = {};
    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    for (uint32_t i = 0; i < dn_state_->n_dn_layers(); ++i)
        build_deltanet_replay_commit(ctx, gf, dn_state_.get(), i, u.slot, u.keep);
    const NgramShape sh = ngram_shape();
    ggml_tensor* conv_all = ngram_state_->conv_tensor(0);
    const int64_t hc_dim = static_cast<int64_t>(cfg_.hc) * meta_.embedding_length;
    build_ngram_history_commit(ctx, gf, ngram_state_->stage(0).conv,
        ggml_view_2d(ctx, conv_all, hc_dim, sh.history(), hc_dim * ggml_element_size(conv_all), static_cast<size_t>(u.slot) * conv_all->nb[1]),
        sh, u.keep, u.keep);
    ggml_backend_sched_reset(settle_sched_);
    if (!ggml_backend_sched_alloc_graph(settle_sched_, gf))
        throw std::runtime_error("qwen4exp settle: allocating the commit of " + std::to_string(u.keep) +
                                 " tokens of slot " + std::to_string(u.slot) + " expected to succeed, actual failure");
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(settle_sched_, gf), "settle");
    ggml_backend_sched_reset(settle_sched_);   // the caller may be about to use it
}

// ── Persistent decode graph (exact width) ────────────────────────────────────

QsaPlanParams Qwen4ForwardPass::qsa_plan_params() const
{
    QsaPlanParams p;
    p.n_ctx_max  = kv_cache_->get_n_ctx_max();
    p.rows       = &slot_rows_;
    p.kpool      = cfg_.kpool;
    p.top_blocks = cfg_.indexer_top_k / cfg_.kpool;
    p.n_pos      = static_cast<uint32_t>(n_pos_per_token());
    return p;
}

std::vector<uint32_t> Qwen4ForwardPass::decode_kv_rows(const std::vector<uint32_t>& slots,
                                                       const std::vector<int32_t>& positions) const
{
    if (positions.size() != slots.size())
        throw std::runtime_error("qwen4exp decode: slot 'positions' expected one per slot (" +
                                 std::to_string(slots.size()) + "), actual " + std::to_string(positions.size()));
    std::vector<uint32_t> rows(slots.size());
    for (size_t b = 0; b < slots.size(); ++b) {
        rows[b] = get_cache_pos(slots[b]);
        if (positions[b] != static_cast<int32_t>(rows[b]))
            throw std::runtime_error("qwen4exp decode: slot " + std::to_string(slots[b]) +
                                     " position expected the KV row " + std::to_string(rows[b]) +
                                     " (text only: rope position == KV row), actual " + std::to_string(positions[b]));
    }
    return rows;
}

// Everything that fixes the decode graph's topology or tensor shapes besides the
// active-slot set (which the cache keys separately: it selects the DeltaNet and
// n-gram state rows baked into the graph):
//   n_tokens  tokens / positions / n-gram rows / logits widths
//   n_new     blocks completed this step: the pooling subgraph exists iff > 0,
//             and new_members / new_rep / new_pos are sized by it
//   n_pool    pool_rep (or how many pooled keys are read in place) / pool_members / pool_mask and the
//             indexer's score width
//   n_top     top_k width (min(n_pool, 512)), hence the gathered row list
//   tail_len  the padded tail of the row list
//   n_sel     n_top·kpool + tail_len: the flash_attn_ext_rows row-list width
//   kpool, n_pos  constant per model; listed so a key is self-describing
//   version   the layout of the slots' rows: the graph names tables of that layout
// Every other per-step quantity (tokens, positions, KV rows, QSA row lists and
// masks) is an input VALUE refilled by set_decode_inputs.
DecodeShapeKey Qwen4ForwardPass::decode_shape_key(const std::vector<uint32_t>& slots,
                                                  const std::vector<int32_t>& positions)
{
    settle();   // a retained graph runs without build_decoding_graph; this resets the arena, so it is rebuilt
    for (uint32_t s : slots) make_room(s, get_cache_pos(s) + 1);   // before the key, as in run_kept_check
    const QsaPlanParams pp = qsa_plan_params();
    const QsaPlanShape sh = make_qsa_plan_shape(slots, decode_kv_rows(slots, positions), pp.n_ctx_max,
                                                pp.kpool, pp.top_blocks, pp.n_pos);
    // plain_ops is the fused-gates choice: a graph with fused gates is not the one a routing capture or a
    // hidden output needs.
    return DecodeShapeKey{{sh.n_tokens, sh.n_new, sh.n_pool, sh.n_top, sh.tail_len, sh.n_sel(), sh.n_pos, sh.kpool,
                           plain_ops() ? 0 : 1, static_cast<int64_t>(slot_rows_.version)}};
}

void Qwen4ForwardPass::verify_decode_graph_shape(ggml_cgraph* gf, const DecodeShapeKey& key)
{
    if (key.v.size() != 10)
        throw std::runtime_error("qwen4exp: decode shape key expected 10 entries, actual " + key.describe());
    const int64_t n_tokens = key.v[0], n_new = key.v[1], n_pool = key.v[2], tail_len = key.v[4];

    auto need = [&](const char* name, int dim, int64_t want) {
        ggml_tensor* t = ggml_graph_get_tensor(gf, name);
        if (!t)
            throw std::runtime_error(std::string("qwen4exp: retained decode graph tensor '") + name +
                                     "' expected present for key " + key.describe() + ", actual absent");
        if (t->ne[dim] != want)
            throw std::runtime_error(std::string("qwen4exp: retained decode graph tensor '") + name + "' dim " +
                                     std::to_string(dim) + " expected " + std::to_string(want) + " for key " +
                                     key.describe() + ", actual " + std::to_string(t->ne[dim]));
    };
    need("tokens", 0, n_tokens);
    need("qsa_step_rows", 0, n_tokens);
    need("qsa_tail_rows", 0, tail_len);
    need("qsa_tail_rows", 1, n_tokens);
    if (n_pool > 0) {
        if (ggml_graph_get_tensor(gf, "qsa_pool_rep")) need("qsa_pool_rep", 0, n_pool);   // absent: read in place
        need("qsa_pool_members", 1, n_pool);
        need("qsa_pool_mask", 0, n_pool);
        need("qsa_pool_mask", 1, n_tokens);
    }
    // n_new: present (and sized) iff the key says a block completes this step.
    if (n_new > 0) {
        need("qsa_new_rep", 0, n_new);
        need("qsa_new_members", 0, n_new * key.v[7]);
    } else if (ggml_graph_get_tensor(gf, "qsa_new_rep")) {
        throw std::runtime_error("qwen4exp: retained decode graph has a pooling subgraph (qsa_new_rep) but key " +
                                 key.describe() + " expected n_new 0");
    }
}
