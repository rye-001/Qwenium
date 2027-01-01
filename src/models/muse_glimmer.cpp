#include "muse_glimmer.h"

#include "../engine/graph_compute.h"
#include "../graph_inputs/attn_mask_input.h"
#include "../graph_inputs/feature_tap_rows_input.h"
#include "../graph_inputs/positions_input.h"
#include "../graph_inputs/tokens_input.h"
#include "../layers/attention.h"
#include "../layers/ffn.h"
#include "../layers/norm.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

// The norms after the two halves. Not in the GGUF; llama.cpp hardcodes it too.
constexpr float kPostNormEps = 1e-8f;
const char* const kArch = "muse-glimmer";
// From this many tokens on, unpacking a matrix once and multiplying in whole numbers
// is clearly faster than ggml_mul_mat, which unpacks again for every 128 tokens (M5 Pro,
// all matrices: 128 tokens 0.92x the time, 160 tokens 0.65x, 2,048 tokens 0.41x).
constexpr uint32_t kRotatedTokens = 129;

} // namespace

// ── Config, tokenizer, inventory ──────────────────────────────────────────────

MuseGlimmerConfig MuseGlimmerConfig::from_metadata(const ModelMetadata& meta)
{
    const std::string prefix = std::string(kArch) + ".";
    MuseGlimmerConfig cfg;
    cfg.n_layers       = meta.block_count;
    cfg.n_head         = meta.attention_head_count;
    cfg.n_head_kv      = meta.attention_head_count_kv;
    cfg.n_embd_head    = meta.attention_key_length;
    cfg.hidden_dim     = meta.embedding_length;
    cfg.context_len    = meta.context_length;
    cfg.rms_norm_eps   = meta.rms_norm_eps;
    cfg.rope_base      = meta.rope_freq_base;
    cfg.logit_scale    = meta.raw_kv.get_float(prefix + "logit_scale");
    cfg.final_softcap  = meta.raw_kv.get_float_opt(prefix + "final_logit_softcapping").value_or(0.0f);
    cfg.sliding_window = meta.raw_kv.get_uint32(prefix + "attention.sliding_window");

    // One RoPE base for all layers is what the graph builds.
    const float swa_base = meta.raw_kv.get_float_opt(prefix + "rope.freq_base_swa").value_or(cfg.rope_base);
    if (swa_base != cfg.rope_base)
        throw std::runtime_error(
            "muse-glimmer: 'rope.freq_base_swa': expected the value of rope.freq_base (" +
            std::to_string(cfg.rope_base) + "), got: " + std::to_string(swa_base));

    // true = the layer sees only the window (three of every four in the 30B).
    const std::string pattern_key = prefix + "attention.sliding_window_pattern";
    const std::vector<bool>& pattern = meta.raw_kv.get_bool_array(pattern_key);
    if (pattern.size() != cfg.n_layers)
        throw std::runtime_error(
            "muse-glimmer: '" + pattern_key + "': expected " + std::to_string(cfg.n_layers) +
            " entries (one per layer), got: " + std::to_string(pattern.size()));
    cfg.layer_window.reserve(cfg.n_layers);
    for (const bool windowed : pattern)
        cfg.layer_window.push_back(windowed ? cfg.sliding_window : 0u);
    return cfg;
}

TokenizerConfig muse_glimmer_tokenizer_config()
{
    // Byte-level BPE; the split rule comes from tokenizer.ggml.pre ("inkling2").
    TokenizerConfig cfg;
    cfg.add_bos_token = true;
    return cfg;
}

void validate_muse_glimmer_inventory(const ModelMetadata& meta)
{
    const auto& inv = meta.tensor_inventory;
    auto require = [&](const std::string& name) {
        if (inv.find(name) == inv.end())
            throw std::runtime_error("muse-glimmer: missing tensor '" + name +
                                     "': expected in model weights, got absent");
    };
    for (const char* t : {"token_embd.weight", "output_norm.weight", "output.weight"}) require(t);
    for (uint32_t il = 0; il < meta.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* t : {
                 "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                 "attn_q_norm.weight", "attn_k_norm.weight", "attn_gate.weight",
                 "attn_output.weight", "post_attention_norm.weight",
                 "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                 "post_ffw_norm.weight"})
            require(p + t);
    }
}

// ── ForwardPass ───────────────────────────────────────────────────────────────

MuseGlimmerForwardPass::MuseGlimmerForwardPass(
    const Model& model, const ModelMetadata* metadata,
    uint32_t context_len, uint32_t max_batch_size, ggml_type kv_type)
    : ForwardPassBase(model, metadata),
      config_(MuseGlimmerConfig::from_metadata(*metadata)), n_slots_(max_batch_size)
{
    ggml_backend_t cache_backend = model_.has_metal_backend()
        ? model_.get_backend_metal()
        : model_.get_backend_cpu();
    const uint32_t n_embd_kv = config_.n_embd_head * config_.n_head_kv;
    uint32_t n_full = 0, n_window = 0;
    for (const uint32_t w : config_.layer_window) cache_layer_.push_back(static_cast<int>(w ? n_window++ : n_full++));
    if (n_full == 0)
        throw std::runtime_error("muse-glimmer: 'sliding_window_pattern': expected at least one layer that sees everything, got: none");
    kv_cache_ = std::make_unique<simple_kv_cache>(
        n_full, context_len, max_batch_size,
        n_embd_kv, n_embd_kv, kv_type, kv_type, cache_backend);
    if (n_window > 0)
        window_kv_ = std::make_unique<WindowKvCache>(
            n_window, config_.sliding_window, static_cast<uint32_t>(kPrefillChunk), context_len, max_batch_size,
            n_embd_kv, n_embd_kv, kv_type, cache_backend);

    // Not in the generic TransformerBlock (like Gemma 3's).
    auto tensor = [&](uint32_t il, const char* suffix) {
        const std::string name = "blk." + std::to_string(il) + "." + suffix;
        ggml_tensor* t = ggml_get_tensor(model_.get_context(), name.c_str());
        if (!t) throw std::runtime_error("MuseGlimmerForwardPass: tensor '" + name +
                                         "': expected in model context, got absent");
        return t;
    };
    for (uint32_t il = 0; il < config_.n_layers; ++il) {
        post_attn_norm_.push_back(tensor(il, "post_attention_norm.weight"));
        post_ffn_norm_.push_back(tensor(il, "post_ffw_norm.weight"));
    }
    rotate_matrices();
    causal_attention_ = model_.has_metal_backend() &&
        causal_attention_supported(cache_backend, static_cast<int>(config_.n_embd_head), static_cast<int>(config_.n_head),
                                   static_cast<int>(config_.n_head_kv), kv_type);
}

void MuseGlimmerForwardPass::rotate_matrices()
{
    if (!model_.has_metal_backend()) return;
    ggml_backend_t backend = model_.get_backend_metal();
    std::vector<RotatedSource> sources;
    for (uint32_t il = 0; il < config_.n_layers; ++il) {
        const auto& w = model_.get_block(il);
        for (ggml_tensor* m : {w.attn_q_weight, w.attn_k_weight, w.attn_v_weight, w.attn_gate_weight,   // enum Matrix
                               w.attn_output_weight, w.ffn_gate_weight, w.ffn_up_weight, w.ffn_down_weight}) {
            sources.push_back({{m}, {static_cast<int32_t>(m->ne[1])}});
            if (!rotated_matrix_supported(backend, sources.back(), RotatedRows::OnTheWay)) return;
        }
    }
    rotated_ = std::make_unique<RotatedMatrices>(backend, sources, RotatedRows::OnTheWay);
}

// ── Guesses: check, commit, taps ──────────────────────────────────────────────

void MuseGlimmerForwardPass::require_settled(uint32_t slot, const char* what) const
{
    for (const Check& c : unsettled_)
        if (c.slot == slot)
            throw std::runtime_error(std::string("muse-glimmer ") + what + ": slot " + std::to_string(slot) +
                                     ": expected the commit after the check of " + std::to_string(c.n) +
                                     " tokens, got: another pass");
}

std::vector<float> MuseGlimmerForwardPass::verify_tokens(
    const std::vector<int32_t>& tokens, uint32_t slot, ggml_backend_sched_t scheduler)
{
    const uint32_t n = static_cast<uint32_t>(tokens.size()), first = get_cache_pos(slot);
    if (n < 1 || n > kMaxVerify)
        throw std::runtime_error("muse-glimmer verify_tokens: 'tokens': expected 1.." + std::to_string(kMaxVerify) +
                                 ", got: " + std::to_string(n));
    if (!unsettled_.empty()) require_settled(unsettled_.front().slot, "verify_tokens");
    // A prompt pass that scores every position.
    const bool sliced = slice_prefill_head();
    set_slice_prefill_head(false);
    std::vector<float> scores;
    try {
        scores = run_prefill(tokens, static_cast<int>(first), slot, scheduler);
    } catch (...) {
        set_slice_prefill_head(sliced);
        throw;
    }
    set_slice_prefill_head(sliced);
    unsettled_.push_back({slot, first, n});
    return scores;
}

void MuseGlimmerForwardPass::commit_verified(uint32_t keep, uint32_t slot, ggml_backend_sched_t scheduler)
{
    if (unsettled_.size() != 1 || unsettled_.front().slot != slot)
        throw std::runtime_error("muse-glimmer commit_verified: slot " + std::to_string(slot) +
                                 ": expected its check, alone, awaiting the commit, got: " +
                                 std::to_string(unsettled_.size()) + " checks" +
                                 (unsettled_.empty() ? "" : ", the first of slot " + std::to_string(unsettled_.front().slot)));
    commit_batch({keep}, scheduler);
}

std::vector<float> MuseGlimmerForwardPass::verify_batch(
    const std::vector<VerifyRequest>& requests, ggml_backend_sched_t scheduler)
{
    if (requests.empty() || requests.size() > kMaxVerifySlots)
        throw std::runtime_error("muse-glimmer verify_batch: 'requests': expected 1.." + std::to_string(kMaxVerifySlots) +
                                 ", got: " + std::to_string(requests.size()));
    if (!unsettled_.empty()) require_settled(unsettled_.front().slot, "verify_batch");
    // A decode pass whose slots bring several tokens each. `rows`: where a token lies in the tables and in the
    // feature ring, one after the other; `places`: where it stands in the text, the same for two options.
    std::vector<int32_t>  tokens, rows, places;
    std::vector<uint16_t> seen;
    bool                  branched = false;
    std::vector<uint32_t> slots;
    std::vector<Check>    checks;
    for (const VerifyRequest& rq : requests) {
        const Check c = {rq.slot, get_cache_pos(rq.slot), static_cast<uint32_t>(rq.tokens.size())};
        if (c.n == 0)
            throw std::runtime_error("muse-glimmer verify_batch: slot " + std::to_string(c.slot) + ": expected 1 token or more, got: 0");
        for (const Check& other : checks)
            if (other.slot == c.slot)
                throw std::runtime_error("muse-glimmer verify_batch: slot " + std::to_string(c.slot) + ": expected once, got: twice");
        if (!rq.parent.empty() && (rq.parent.size() != c.n || rq.parent[0] != -1))
            throw std::runtime_error("muse-glimmer verify_batch: slot " + std::to_string(c.slot) + ": 'parent': expected " +
                                     std::to_string(c.n) + " entries, the first -1, got: " + std::to_string(rq.parent.size()) +
                                     " entries, the first " + std::to_string(rq.parent[0]));
        branched = branched || !rq.parent.empty();
        const size_t at = tokens.size();
        for (uint32_t i = 0; i < c.n; ++i) {
            const int32_t parent = rq.parent.empty() ? static_cast<int32_t>(i) - 1 : rq.parent[i];
            if (i > 0 && (parent < 0 || parent >= static_cast<int32_t>(i)))
                throw std::runtime_error("muse-glimmer verify_batch: slot " + std::to_string(c.slot) + ": 'parent' of token " +
                                         std::to_string(i) + ": expected a token before it, got: " + std::to_string(parent));
            tokens.push_back(rq.tokens[i]);
            slots.push_back(c.slot);
            rows.push_back(static_cast<int32_t>(c.first + i));
            places.push_back(i ? places[at + static_cast<size_t>(parent)] + 1 : static_cast<int32_t>(c.first));
            seen.push_back(static_cast<uint16_t>((i ? seen[at + static_cast<size_t>(parent)] : 0u) | (i < kMaxVerify ? 1u << i : 0u)));
        }
        if (!rq.parent.empty() && !can_verify_branches(c.slot))
            throw std::runtime_error("muse-glimmer verify_batch: slot " + std::to_string(c.slot) +
                                     ": 'parent': expected none where can_verify_branches is false, got: second options");
        checks.push_back(c);
    }
    if (tokens.size() > kMaxVerify)
        throw std::runtime_error("muse-glimmer verify_batch: tokens of all slots: expected at most " + std::to_string(kMaxVerify) +
                                 ", got: " + std::to_string(tokens.size()));
    ggml_backend_sched_reset(scheduler);
    if (branched) branches_ = std::move(seen);
    ggml_cgraph* gf = nullptr;
    try {
        gf = build_decoding_graph(tokens, slots, rows);
    } catch (...) {
        branches_.clear();
        throw;
    }
    branches_.clear();
    ggml_backend_sched_alloc_graph(scheduler, gf);
    if (branched) {
        const std::vector<int64_t> kv_rows(rows.begin(), rows.end());
        StepContext step;
        step.gf        = gf;
        step.tokens    = &tokens;
        step.positions = &places;
        step.slots     = &slots;
        step.kv_rows   = &kv_rows;
        graph_inputs_.set_input(step);
    } else {
        set_decode_inputs(gf, tokens, slots, rows);
    }
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(scheduler, gf), "verify_batch");
    std::vector<float> scores = get_output_logits(gf);
    for (const Check& c : checks) advance_cache(c.n, c.slot);
    unsettled_ = std::move(checks);
    return scores;
}

void MuseGlimmerForwardPass::commit_batch(const std::vector<uint32_t>& keep, ggml_backend_sched_t /*scheduler*/)
{
    if (unsettled_.empty() || keep.size() != unsettled_.size())
        throw std::runtime_error("muse-glimmer commit: 'keep': expected one entry per check awaiting its commit (" +
                                 std::to_string(unsettled_.size()) + "), got: " + std::to_string(keep.size()));
    for (size_t g = 0; g < keep.size(); ++g)
        if (keep[g] < 1 || keep[g] > unsettled_[g].n)
            throw std::runtime_error("muse-glimmer commit: slot " + std::to_string(unsettled_[g].slot) + ": 'keep': expected 1.." +
                                     std::to_string(unsettled_[g].n) + ", got: " + std::to_string(keep[g]));
    const std::vector<Check> checks = std::move(unsettled_);
    unsettled_.clear();
    for (size_t g = 0; g < checks.size(); ++g)
        set_cache_pos(checks[g].first + keep[g], checks[g].slot);   // rows behind it are written again
}

bool MuseGlimmerForwardPass::can_verify_branches(uint32_t slot) const
{
    return causal_attention_ && !reads_intermediates() && get_cache_pos(slot) + 1 >= kCausalAttentionMinRows;
}

void MuseGlimmerForwardPass::commit_paths(const std::vector<std::vector<uint32_t>>& paths, ggml_backend_sched_t scheduler)
{
    if (unsettled_.empty() || paths.size() != unsettled_.size())
        throw std::runtime_error("muse-glimmer commit_paths: 'paths': expected one per check awaiting its commit (" +
                                 std::to_string(unsettled_.size()) + "), got: " + std::to_string(paths.size()));
    std::vector<uint32_t> keep;
    for (size_t g = 0; g < paths.size(); ++g) {
        const Check& c = unsettled_[g];
        bool rises = !paths[g].empty() && paths[g][0] == 0 && paths[g].back() < c.n;
        for (size_t j = 1; rises && j < paths[g].size(); ++j) rises = paths[g][j] > paths[g][j - 1];
        if (!rises)
            throw std::runtime_error("muse-glimmer commit_paths: slot " + std::to_string(c.slot) + ": expected tokens of its check of " +
                                     std::to_string(c.n) + ", from token 0 on and rising, got: another list of " + std::to_string(paths[g].size()));
        keep.push_back(static_cast<uint32_t>(paths[g].size()));
    }
    // The tokens that stay side by side: a path rises, so no row is overwritten before it is read.
    for (size_t g = 0; g < paths.size(); ++g)
        for (uint32_t j = 1; j < keep[g]; ++j) {
            const Check& c = unsettled_[g];
            if (paths[g][j] == j) continue;
            kv_cache_->copy_row(c.slot, c.first + paths[g][j], c.first + j);
            if (window_kv_) window_kv_->copy_row(c.slot, c.first + paths[g][j], c.first + j);
            if (taps_) taps_->copy_row(c.slot, c.first + paths[g][j], c.first + j);
        }
    commit_batch(keep, scheduler);
}

void MuseGlimmerForwardPass::enable_feature_taps(
    FeatureTapKind kind, const std::vector<uint32_t>& layers, uint32_t ring_rows)
{
    if (!supports_feature_tap(kind))
        throw std::runtime_error("muse-glimmer feature taps: 'kind': expected layer_input, got: attn_input");
    if (taps_) throw std::runtime_error("muse-glimmer feature taps: expected off, got: already enabled");
    std::vector<int32_t> map(config_.n_layers, -1);
    for (size_t k = 0; k < layers.size(); ++k) {
        if (layers[k] >= config_.n_layers || map[layers[k]] >= 0)
            throw std::runtime_error("muse-glimmer feature taps: 'layers': expected distinct layers < " +
                                     std::to_string(config_.n_layers) + ", got: " + std::to_string(layers[k]));
        map[layers[k]] = static_cast<int32_t>(k);
    }
    taps_ = std::make_unique<FeatureRing>(static_cast<uint32_t>(layers.size()), config_.hidden_dim, ring_rows,
                                          n_slots_,
                                          model_.has_metal_backend() ? model_.get_backend_metal() : model_.get_backend_cpu());
    tap_of_layer_ = std::move(map);
}

ggml_tensor* MuseGlimmerForwardPass::build_tap_cols(
    ggml_cgraph* gf, uint32_t n_tokens, uint32_t slot_idx, uint32_t first_row)
{
    if (!taps_) return nullptr;
    ggml_tensor* cols = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I64, std::min(n_tokens, taps_->rows()));
    ggml_set_input(cols);
    set_tensor_name(gf, cols, FeatureTapRowsInput::slot_);
    ggml_build_forward_expand(gf, cols);
    graph_inputs_.add(std::make_unique<FeatureTapRowsInput>(taps_->rows(), slot_idx, first_row));
    return cols;
}

// ── Graphs ────────────────────────────────────────────────────────────────────

ggml_tensor* MuseGlimmerForwardPass::build_input(ggml_cgraph* gf, const std::vector<int32_t>& tokens)
{
    ggml_tensor* inpL = embedding(gf, tokens);
    set_tensor_name(gf, inpL, "inpL");
    inpL = ggml_rms_norm(arena_.ctx(), inpL, config_.rms_norm_eps);
    set_tensor_name(gf, inpL, "inpL_normed");
    return inpL;
}

// ── Attention over each slot's own rows ───────────────────────────────────────

void MuseGlimmerForwardPass::prepare(ggml_cgraph* gf, Pass& pass)
{
    bool by_rule = causal_attention_ && !reads_intermediates();
    for (size_t g = 0; g < pass.slots.size(); ++g) {
        if (window_kv_) window_kv_->make_room(pass.slots[g], pass.n[g]);
        by_rule = by_rule && kv_cache_->get_pos(pass.slots[g]) + pass.n[g] >= kCausalAttentionMinRows;
    }
    if (by_rule) return;
    if (!branches_.empty())
        throw std::runtime_error("muse-glimmer: a check with second options: expected attention by rule for every slot of the pass, "
                                 "got: a slot of fewer than " + std::to_string(kCausalAttentionMinRows) + " rows");
    pass.full_mask = build_mask(gf, pass, 0);
    if (window_kv_) pass.window_mask = build_mask(gf, pass, config_.sliding_window);
}

ggml_tensor* MuseGlimmerForwardPass::build_mask(ggml_cgraph* gf, const Pass& pass, uint32_t window)
{
    uint32_t n_cols = 0, n_tokens = 0;
    std::vector<uint32_t> first_rows;   // of each token; a pass of one slot names it once
    for (size_t g = 0; g < pass.slots.size(); ++g) {
        n_cols = std::max(n_cols, cache_of(window)->get_pos(pass.slots[g]) + pass.n[g]);
        n_tokens += pass.n[g];
        first_rows.insert(first_rows.end(), pass.slots.size() == 1 ? 1 : pass.n[g], window ? window_kv_->first_row(pass.slots[g]) : 0);
    }
    ggml_tensor* m = ggml_new_tensor_2d(arena_.ctx(), GGML_TYPE_F32, n_cols, n_tokens);
    ggml_set_input(m);
    const std::string name = "kq_mask.w" + std::to_string(window);
    ggml_set_name(m, name.c_str());
    ggml_build_forward_expand(gf, m);
    graph_inputs_.add(std::make_unique<AttnMaskInput>(name, window, -1, 0, std::move(first_rows)));
    if (!pass.flash) return m;
    m = ggml_cast(arena_.ctx(), m, GGML_TYPE_F16);   // flash attention reads F16
    ggml_set_name(m, (name + ".f16").c_str());
    return m;
}

ggml_tensor* MuseGlimmerForwardPass::build_slot_attention(
    ggml_cgraph* gf, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, uint32_t il, const Pass& pass)
{
    ggml_context*    ctx    = arena_.ctx();
    const uint32_t   window = config_.layer_window[il];
    simple_kv_cache* cache  = cache_of(window);
    ggml_tensor*     mask   = window ? pass.window_mask : pass.full_mask;
    const int     d = static_cast<int>(config_.n_embd_head), layer = static_cast<int>(il);
    const float   scale = 1.0f / std::sqrt(static_cast<float>(d));
    ggml_tensor* out = nullptr;
    int64_t first = 0;   // the slot's first token in the pass
    for (size_t g = 0; g < pass.slots.size(); first += pass.n[g], ++g) {
        const uint32_t slot = pass.slots[g];
        const int64_t  n = pass.n[g];
        const auto of_slot = [&](ggml_tensor* t) {   // [d, heads, tokens of the slot]
            return pass.slots.size() == 1 ? t : ggml_view_3d(ctx, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], first * t->nb[2]);
        };
        ggml_tensor *qs = of_slot(q), *ks = of_slot(k), *vs = of_slot(v), *cur = nullptr;
        if (!mask) {
            cur = build_causal_attention(ctx, gf, cache, qs, ks, vs, scale, window, cache_layer_[il], slot, layer,
                                         branches_.empty() ? nullptr : branches_.data() + first);
        } else {
            const int64_t n_rows = cache->get_pos(slot) + n;
            ggml_tensor* own = n_rows == mask->ne[0] && pass.slots.size() == 1
                ? mask : ggml_view_2d(ctx, mask, n_rows, n, mask->nb[1], first * mask->nb[1]);
            if (!ggml_is_contiguous(own)) own = ggml_cont(ctx, own);   // several tokens of the shorter slot
            cur = build_attention(ctx, gf, cache, qs, ks, vs, cache_layer_[il], scale, pass.n[g], slot, layer,
                                  d, d, static_cast<int>(config_.n_head_kv), /*softcap=*/0.0f, pass.flash, own);
        }
        out = out ? ggml_concat(ctx, out, cur, 1) : cur;
    }
    return out;
}

ggml_tensor* MuseGlimmerForwardPass::build_block(
    ggml_cgraph* gf, ggml_tensor* inpL, ggml_tensor* inp_pos,
    uint32_t il, uint32_t n_tokens, const Pass& pass)
{
    ggml_context* ctx   = arena_.ctx();
    const auto&   w     = model_.get_block(il);
    const int     layer = static_cast<int>(il);
    const int     d     = static_cast<int>(config_.n_embd_head);

    auto mul = [&](ggml_tensor* m, Matrix which, ggml_tensor* in) {
        return pass.rotated ? build_rotated_mul_mat(ctx, rotated(il, which), in).at(0) : ggml_mul_mat(ctx, m, in);
    };

    if (pass.tap_cols && tap_of_layer_[il] >= 0) {
        const int64_t n_rows = pass.tap_cols->ne[0];   // a pass wider than the ring leaves its last rows
        ggml_tensor* rows = ggml_view_2d(ctx, inpL, inpL->ne[0], n_rows, inpL->nb[1], (inpL->ne[1] - n_rows) * inpL->nb[1]);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, taps_->layer(tap_of_layer_[il]), rows, pass.tap_cols));
    }

    // A. Attention half.
    ggml_tensor* x = build_norm(gf, inpL, w.attn_norm_weight, layer);

    ggml_tensor* q = ggml_reshape_3d(ctx, mul(w.attn_q_weight, kQ, x), d, config_.n_head,    n_tokens);
    ggml_tensor* k = ggml_reshape_3d(ctx, mul(w.attn_k_weight, kK, x), d, config_.n_head_kv, n_tokens);
    ggml_tensor* v = ggml_reshape_3d(ctx, mul(w.attn_v_weight, kV, x), d, config_.n_head_kv, n_tokens);
    q = build_norm(gf, q, w.attn_q_norm_weight, layer);
    k = build_norm(gf, k, w.attn_k_norm_weight, layer);
    // Meta's layout: neighbouring dims are a pair (Qwen and Gemma pair the halves, NEOX).
    auto rope = [&](ggml_tensor* t) {
        return ggml_rope_ext(ctx, t, inp_pos, nullptr, d, GGML_ROPE_TYPE_NORMAL,
                             static_cast<int>(config_.context_len), config_.rope_base,
                             1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    // The layers that see everything carry no positions at all.
    if (config_.layer_window[il] != 0) {
        q = rope(q);
        k = rope(k);
    }

    ggml_tensor* cur = build_slot_attention(gf, q, k, v, il, pass);

    // The gate looks at the same normed input as Q, K and V.
    ggml_tensor* gate = ggml_sigmoid(ctx, mul(w.attn_gate_weight, kAttnGate, x));
    set_tensor_name(gf, gate, "attn_gate_sig", layer);
    cur = mul(w.attn_output_weight, kAttnOut, ggml_mul(ctx, cur, gate));
    cur = build_rms_norm(ctx, cur, post_attn_norm_[il], kPostNormEps, layer);

    ggml_tensor* ffn_inp = ggml_add(ctx, cur, inpL);
    set_tensor_name(gf, ffn_inp, "ffn_inp", layer);

    // B. Feed-forward half.
    cur = build_norm(gf, ffn_inp, w.ffn_norm_weight, layer);
    RotatedFfn ffn;
    if (pass.rotated) ffn = {&rotated(il, kFfnGate), &rotated(il, kFfnUp), &rotated(il, kFfnDown)};
    cur = build_ffn_swiglu(ctx, gf, cur, w.ffn_gate_weight, w.ffn_up_weight, w.ffn_down_weight, layer,
                           Phase::Prefill, pass.rotated ? &ffn : nullptr);
    cur = build_rms_norm(ctx, cur, post_ffn_norm_[il], kPostNormEps, layer);

    cur = ggml_add(ctx, cur, ffn_inp);
    set_tensor_name(gf, cur, "layer_out", layer);
    return cur;
}

ggml_cgraph* MuseGlimmerForwardPass::build_prefill_graph(
    const std::vector<int32_t>& tokens, int /*pos*/, uint32_t slot_idx, bool want_logits)
{
    require_settled(slot_idx, "prefill");
    if (taps_) require_cut_reaches_taps("muse-glimmer", policy_.truncate_after_layer, tap_of_layer_);
    reset_context();
    ggml_cgraph* gf = new_graph();
    // Truncated only for lens verification; otherwise every layer.
    const uint32_t n_layers = policy_.effective_layer_count(config_.n_layers);
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());

    ggml_tensor* cur = build_input(gf, tokens);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    graph_inputs_.clear();
    graph_inputs_.add(std::make_unique<TokensInput>());
    graph_inputs_.add(std::make_unique<PositionsInput>());
    Pass pass;
    pass.slots = {slot_idx};
    pass.n     = {n_tokens};
    pass.flash = use_flash_attn_prefill();
    prepare(gf, pass);
    pass.tap_cols    = build_tap_cols(gf, n_tokens, slot_idx, kv_cache_->get_pos(slot_idx));
    pass.rotated     = rotated_ && !reads_intermediates() && n_tokens >= kRotatedTokens;
    for (uint32_t il = 0; il < n_layers; ++il)
        cur = build_block(gf, cur, inp_pos, il, n_tokens, pass);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    // The one head guard of this recipe (docs/plan-feed-tokens.md).
    if (want_logits)
        build_output_head(gf, build_out_ids_slice(gf, cur), /*valid_idx=*/nullptr,
                          config_.final_softcap, config_.logit_scale);
    return gf;
}

ggml_cgraph* MuseGlimmerForwardPass::build_decoding_graph(
    const std::vector<int32_t>& tokens,
    const std::vector<uint32_t>& slots,
    const std::vector<int32_t>& positions)
{
    for (const uint32_t s : slots) require_settled(s, "decode");
    reset_context();
    ggml_cgraph* gf = new_graph();
    const uint32_t n_tokens = static_cast<uint32_t>(tokens.size());   // over all slots

    ggml_tensor* cur = build_input(gf, tokens);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(arena_.ctx(), GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);

    // One token a slot, or the several of a check (verify_batch), one slot after the other.
    Pass pass;
    for (size_t r = 0; r < slots.size(); ++r) {
        if (r == 0 || slots[r] != slots[r - 1]) {
            pass.slots.push_back(slots[r]);
            pass.n.push_back(0);
        }
        const uint32_t next = get_cache_pos(slots[r]) + pass.n.back()++;
        if (static_cast<uint32_t>(positions[r]) != next)
            throw std::runtime_error("muse-glimmer decode: slot " + std::to_string(slots[r]) + ": expected its next position " +
                                     std::to_string(next) + ", got: " + std::to_string(positions[r]));
    }

    graph_inputs_.clear();
    graph_inputs_.add(std::make_unique<TokensInput>());
    graph_inputs_.add(std::make_unique<PositionsInput>());
    pass.flash = use_flash_attn();
    prepare(gf, pass);
    pass.tap_cols = build_tap_cols(gf, n_tokens, /*slot_idx=*/0, /*first_row=*/0);   // the step names slot and row
    for (uint32_t il = 0; il < config_.n_layers; ++il)
        cur = build_block(gf, cur, inp_pos, il, n_tokens, pass);

    build_output_head(gf, cur, /*valid_idx=*/nullptr, config_.final_softcap, config_.logit_scale);
    return gf;
}
