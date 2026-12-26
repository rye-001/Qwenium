// qwen4_mtp.cpp — Qwen4's NextN block run as a drafter (IMtpHead).
//
// The head is one QSA attention block + the MoE FFN (blk.<n_main>) fed by the
// embedding of a token and the trunk's hyper-connection residual of the row
// before it, then the shared output head. Its own K/V and indexer caches hold
// a row for every token the trunk saw; its input residuals come from a
// device-side ring the trunk's graphs write (F32, 32 KB a row), so nothing is
// read back to the host.
//
// What it owns, all created only by enable_mtp_head (off = no node in any
// trunk graph, no memory): the residual ring, the two caches, a scheduler, and
// a graph arena of its own, so a head pass never resets the trunk's retained
// decode graph.
//
// Reference (read only): llama.cpp src/models/qwen4exp.cpp graph_mtp.

#include "qwen4.h"
#include "qwen35_family.h"

#include "../engine/model.h"
#include "../engine/graph_compute.h"
#include "../graph_inputs/feature_tap_rows_input.h"
#include "../graph_inputs/qsa_plan_input.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
// Head rows per pass. Large enough that a prefill chunk takes a few passes.
constexpr uint32_t kMtpChunk = 256;

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("qwen4exp mtp head: " + what + " expected " + expected + ", actual " + actual);
}
}  // namespace

// One pass of the head over rows [row0, row0 + tokens.size()) of one slot.
struct Qwen4ForwardPass::MtpPass {
    uint32_t             slot = 0;
    uint32_t             row0 = 0;
    std::vector<int32_t> tokens;
    const float*         host_h = nullptr;   // n x width residuals; null = the ring (row r reads row r-1)
    bool                 want_logits = false;
    bool                 want_hidden = false;
    bool                 reserve_only = false;   // size the scheduler, run nothing
};

Qwen4ForwardPass::~Qwen4ForwardPass()
{
    if (mtp_sched_) ggml_backend_sched_free(mtp_sched_);
}

// ── Enable ───────────────────────────────────────────────────────────────────

void Qwen4ForwardPass::mtp_bind_weights()
{
    const std::string b = "blk." + std::to_string(n_main_layers_) + ".";
    auto req = [&](const std::string& n) -> ggml_tensor* {
        ggml_tensor* t = model_.find_tensor(n);
        if (!t) refuse("tensor '" + n + "'", "loaded", "absent");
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
    LayerWeights& L = mtp_layer_;
    TransformerBlock& t = L.blk;
    t.moe_router_weight     = req(b + "ffn_gate_inp.weight");
    t.moe_shexp_gate        = req(b + "ffn_gate_inp_shexp.weight");
    t.moe_exp_gate_weight   = req(b + "ffn_gate_exps.weight");
    t.moe_exp_up_weight     = req(b + "ffn_up_exps.weight");
    t.moe_exp_down_weight   = req(b + "ffn_down_exps.weight");
    t.moe_shexp_gate_w      = req(b + "ffn_gate_shexp.weight");
    t.moe_shexp_up_weight   = req(b + "ffn_up_shexp.weight");
    t.moe_shexp_down_weight = req(b + "ffn_down_shexp.weight");
    L.qsa.q      = req(b + "attn_q.weight");  L.qsa.q_norm = req(b + "attn_q_norm.weight");
    L.qsa.k      = req(b + "attn_k.weight");  L.qsa.k_norm = req(b + "attn_k_norm.weight");
    L.qsa.v      = req(b + "attn_v.weight");  L.qsa.out    = req(b + "attn_output.weight");
    L.qsa.idx_q      = req(b + "indexer.q_proj.weight");
    L.qsa.idx_k      = req(b + "indexer.k_proj.weight");
    L.qsa.idx_q_norm = req(b + "indexer.q_norm.weight");
    L.qsa.idx_k_norm = req(b + "indexer.k_norm.weight");
    L.hc_attn = hc_weights(b + "hc_attn_");
    L.hc_ffn  = hc_weights(b + "hc_ffn_");
    mtp_eh_proj_ = req(b + "nextn.eh_proj.weight");
    mtp_enorm_   = req(b + "nextn.enorm.weight");
    mtp_hnorm_   = req(b + "nextn.hnorm.weight");
    mtp_head_hc_.norm = req(b + "nextn.hc_head_norm.weight");
    mtp_head_hc_.down = req(b + "nextn.hc_head_down.weight");
    mtp_head_hc_.up   = req(b + "nextn.hc_head_up.weight");

    // Weight types are the file's business (the trunk's and the head's quants
    // may differ); only the shapes and the norms' element type are checked.
    const int64_t n_embd = meta_.embedding_length;
    const int64_t hd = n_embd * cfg_.hc;
    if (mtp_eh_proj_->ne[0] != 2 * n_embd || mtp_eh_proj_->ne[1] != n_embd)
        refuse("tensor '" + b + "nextn.eh_proj.weight' shape",
               std::to_string(2 * n_embd) + " x " + std::to_string(n_embd),
               std::to_string(mtp_eh_proj_->ne[0]) + " x " + std::to_string(mtp_eh_proj_->ne[1]));
    if (ggml_nelements(mtp_enorm_) != n_embd || mtp_enorm_->type != GGML_TYPE_F32)
        refuse("tensor '" + b + "nextn.enorm.weight'", "F32 x " + std::to_string(n_embd),
               std::string(ggml_type_name(mtp_enorm_->type)) + " x " + std::to_string(ggml_nelements(mtp_enorm_)));
    if (ggml_nelements(mtp_hnorm_) != hd || mtp_hnorm_->type != GGML_TYPE_F32)
        refuse("tensor '" + b + "nextn.hnorm.weight'", "F32 x " + std::to_string(hd),
               std::string(ggml_type_name(mtp_hnorm_->type)) + " x " + std::to_string(ggml_nelements(mtp_hnorm_)));
}

void Qwen4ForwardPass::enable_mtp_head(uint32_t ring_rows)
{
    if (!has_mtp_head())
        refuse("the file's 'nextn_predict_layers'", ">= 1", "0 (no head in this file)");
    if (cfg_.base.nextn_predict_layers != 1)
        refuse("the file's 'nextn_predict_layers'", "1", std::to_string(cfg_.base.nextn_predict_layers));
    if (mtp_ring_) refuse("state", "off", "already enabled");
    if (row_step_ > 0) refuse("the slots' room", "all of it (the head goes on before grow_slots_by)", "growing already");
    if (ring_rows < 2 * kMtpChunk)
        refuse("parameter 'ring_rows'", ">= " + std::to_string(2 * kMtpChunk), std::to_string(ring_rows));

    mtp_bind_weights();

    ggml_backend_t backend = model_.has_metal_backend() ? model_.get_backend_metal() : model_.get_backend_cpu();
    const uint32_t n_ctx = kv_cache_->get_n_ctx_max();
    const uint32_t n_embd_kv = meta_.attention_head_count_kv * meta_.attention_key_length;
    // The head's K/V takes the trunk's element type; its indexer cache is F16
    // like the trunk's.
    mtp_kv_ = std::make_unique<simple_kv_cache>(1u, n_ctx, n_slots_, n_embd_kv, n_embd_kv,
                                                kv_type_, kv_type_, backend);
    mtp_idx_ = std::make_unique<simple_kv_cache>(1u, n_ctx, n_slots_, cfg_.indexer_dim, /*n_embd_v=*/0u,
                                                 GGML_TYPE_F16, GGML_TYPE_F16, backend);
    mtp_ring_ = std::make_unique<FeatureRing>(1u, mtp_hidden_width(), ring_rows, n_slots_, backend, GGML_TYPE_F32);
    mtp_arena_ = std::make_unique<GraphArena>();
    if (model_.has_metal_backend()) {
        ggml_backend_t backends[] = {model_.get_backend_metal(), model_.get_backend_cpu()};
        mtp_sched_ = ggml_backend_sched_new(backends, nullptr, 2, FP_GRAPH_SIZE, /*parallel=*/true, /*op_offload=*/false);
    } else {
        ggml_backend_t backends[] = {model_.get_backend_cpu()};
        mtp_sched_ = ggml_backend_sched_new(backends, nullptr, 1, FP_GRAPH_SIZE, false, false);
    }
    if (!mtp_sched_) refuse("scheduler", "created", "null");
    mtp_valid_.assign(n_slots_, 0u);
    mtp_first_.assign(n_slots_, 0u);

    // Size the scheduler for the largest pass, deep in the context, so startup
    // either has the memory or fails.
    MtpPass reserve;
    reserve.row0 = n_ctx > kMtpChunk ? n_ctx - kMtpChunk : 0;
    reserve.tokens.assign(std::min(kMtpChunk, n_ctx), 0);
    reserve.want_logits = true;
    reserve.want_hidden = true;
    reserve.reserve_only = true;
    mtp_run(reserve, nullptr, nullptr);

    std::cout << "[qwen4] MTP head on: " << (mtp_head_bytes() >> 20) << " MiB (caches + residual ring of "
              << ring_rows << " rows a slot)" << std::endl;
}

size_t Qwen4ForwardPass::mtp_compute_bytes() const
{
    if (!mtp_sched_) return 0;
    size_t n = 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(mtp_sched_); ++i)
        n += ggml_backend_sched_get_buffer_size(mtp_sched_, ggml_backend_sched_get_backend(mtp_sched_, i));
    return n;
}

size_t Qwen4ForwardPass::mtp_head_bytes() const
{
    if (!mtp_ring_) return 0;
    return mtp_kv_->memory_bytes() + mtp_idx_->memory_bytes() + mtp_ring_->bytes();
}

// ── Cursors ──────────────────────────────────────────────────────────────────

uint32_t Qwen4ForwardPass::mtp_valid_rows(uint32_t slot) const
{
    if (!mtp_ring_) return 0;
    return mtp_valid_.at(slot);
}

uint32_t Qwen4ForwardPass::mtp_lag(uint32_t slot) const
{
    if (!mtp_ring_) return 0;
    const uint32_t pos = kv_cache_->get_pos(slot);
    return pos > mtp_valid_.at(slot) ? pos - mtp_valid_[slot] : 0u;
}

void Qwen4ForwardPass::mtp_forget(uint32_t slot, uint32_t rows)
{
    if (!mtp_ring_) return;
    mtp_valid_.at(slot) = std::min(mtp_valid_[slot], rows);
    if (mtp_valid_[slot] == 0 || mtp_first_[slot] > mtp_valid_[slot]) mtp_first_[slot] = 0;
    if (rows == 0) mtp_valid_[slot] = 0;
}

void Qwen4ForwardPass::mtp_restored(uint32_t slot, uint32_t first, size_t n)
{
    if (!mtp_ring_) return;
    mtp_ring_->clear(slot);
    // Rows [0, first) are good when the slot's valid rows reach `first` (a chain
    // loaded in order, or a node overlapping rows already there); anything else
    // leaves a gap, and the head starts again.
    if (first <= mtp_valid_.at(slot)) {
        mtp_valid_[slot] = first + static_cast<uint32_t>(n);
        if (first == 0) mtp_first_[slot] = 0;
    } else {
        mtp_forget(slot, 0);
    }
}

std::vector<float> Qwen4ForwardPass::mtp_residual(uint32_t slot, uint32_t row) const
{
    if (!mtp_ring_) return {};
    const FeatureRingRange& r = mtp_ring_->range(slot);
    if (row < r.lo || row >= r.hi) return {};
    ggml_tensor* t = mtp_ring_->layer(0);
    std::vector<float> out(mtp_ring_->width());
    ggml_backend_tensor_get(t, out.data(), static_cast<size_t>(mtp_ring_->column(slot, row)) * t->nb[1],
                            out.size() * sizeof(float));
    return out;
}

void Qwen4ForwardPass::mtp_set_residual(uint32_t slot, uint32_t row, const std::vector<float>& residual)
{
    if (!mtp_ring_ || residual.empty()) return;
    if (residual.size() != mtp_ring_->width())
        refuse("residual size", std::to_string(mtp_ring_->width()), std::to_string(residual.size()));
    ggml_tensor* t = mtp_ring_->layer(0);
    ggml_backend_tensor_set(t, residual.data(), static_cast<size_t>(mtp_ring_->column(slot, row)) * t->nb[1],
                            residual.size() * sizeof(float));
    mtp_ring_->write(slot, row, 1);
}

void Qwen4ForwardPass::mtp_clone(uint32_t src, uint32_t dst, uint32_t n_tokens)
{
    if (!mtp_ring_) return;
    mtp_ring_->clear(dst);
    mtp_valid_.at(dst) = 0;
    mtp_first_.at(dst) = 0;
    if (n_tokens == 0 || src == dst) return;
    // The copy needs the source's head rows through n_tokens - 1 and the trunk's
    // residual of that row (the next head row's input).
    if (mtp_valid_[src] < n_tokens) mtp_advance(src, n_tokens, -1, nullptr, nullptr);
    const FeatureRingRange& r = mtp_ring_->range(src);
    if (mtp_valid_[src] < n_tokens || r.lo > n_tokens - 1 || r.hi < n_tokens) return;   // the clone starts without a head
    mtp_kv_->clone_slot(src, dst, n_tokens);
    mtp_idx_->clone_slot(src, dst, n_tokens);
    ggml_tensor* ring = mtp_ring_->layer(0);
    std::vector<uint8_t> col(ring->nb[1]);
    ggml_backend_tensor_get(ring, col.data(), static_cast<size_t>(mtp_ring_->column(src, n_tokens - 1)) * ring->nb[1], col.size());
    ggml_backend_tensor_set(ring, col.data(), static_cast<size_t>(mtp_ring_->column(dst, n_tokens - 1)) * ring->nb[1], col.size());
    mtp_ring_->write(dst, n_tokens - 1, 1);
    mtp_valid_[dst] = n_tokens;
    mtp_first_[dst] = mtp_first_[src];
}

// ── Passes ───────────────────────────────────────────────────────────────────

void Qwen4ForwardPass::mtp_write_ring(ggml_cgraph* gf, ggml_tensor* res, uint32_t n_tok, uint32_t slot_idx, bool decode)
{
    ggml_context* ctx = arena_.ctx();
    const int64_t hd = static_cast<int64_t>(mtp_hidden_width());
    const int64_t n_cols = std::min<int64_t>(n_tok, mtp_ring_->rows());
    ggml_tensor* cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_cols);
    ggml_set_input(cols);
    set_tensor_name(gf, cols, "mtp_ring_rows");
    ggml_build_forward_expand(gf, cols);
    graph_inputs_.add(std::make_unique<FeatureTapRowsInput>(
        mtp_ring_->rows(), slot_idx, decode || batch_ ? 0u : get_cache_pos(slot_idx), "mtp_ring_rows"));
    ggml_tensor* flat = ggml_reshape_2d(ctx, res, hd, n_tok);
    ggml_tensor* rows = ggml_view_2d(ctx, flat, hd, n_cols, flat->nb[1], (n_tok - n_cols) * flat->nb[1]);
    if (rows->type != GGML_TYPE_F32) rows = ggml_cast(ctx, rows, GGML_TYPE_F32);   // one-trip streams are F16
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, mtp_ring_->layer(0), rows, cols));
}

void Qwen4ForwardPass::mtp_run(const MtpPass& ps, std::vector<float>* logits, std::vector<float>* hidden_out)
{
    if (!ps.reserve_only) make_room(ps.slot, ps.row0 + static_cast<uint32_t>(ps.tokens.size()));
    // The head builds in its own arena and typed inputs: the trunk's retained
    // decode graph lives in the main ones.
    struct Scope {
        Qwen4ForwardPass* f;
        explicit Scope(Qwen4ForwardPass* p) : f(p) { go(); }
        ~Scope() { go(); }
        void go() { f->arena_.swap(*f->mtp_arena_); std::swap(f->graph_inputs_, f->mtp_inputs_); }
    } scope(this);

    reset_context();
    ggml_cgraph* gf = new_graph();
    ggml_context* ctx = arena_.ctx();
    const uint32_t n = static_cast<uint32_t>(ps.tokens.size());
    if (n == 0) refuse("pass rows", ">= 1", "0");
    const int il = static_cast<int>(n_main_layers_);
    const int64_t n_embd = meta_.embedding_length;
    const int64_t hc = cfg_.hc;
    const int64_t hd = n_embd * hc;
    const float eps = meta_.rms_norm_eps;

    ggml_tensor* inpL = embedding(gf, ps.tokens);
    ggml_tensor* inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n * n_pos_per_token());
    ggml_set_input(inp_pos);
    set_tensor_name(gf, inp_pos, "inp_pos");
    ggml_build_forward_expand(gf, inp_pos);
    register_qwen35_common_inputs(graph_inputs_, cfg_.base);
    QsaPlanParams pp = qsa_plan_params();
    std::vector<uint32_t> slots(n, ps.slot), rows(n);
    std::vector<int32_t> positions(n);
    for (uint32_t i = 0; i < n; ++i) { rows[i] = ps.row0 + i; positions[i] = static_cast<int32_t>(ps.row0 + i); }
    const QsaStepPlan plan = make_qsa_plan(slots, rows, slot_rows_, pp.kpool, pp.top_blocks, pp.n_pos);
    const QsaPlanTensors qsa = build_qsa_plan_tensors(ctx, gf, plan);
    pp.pool_first = plan.pool_first;
    graph_inputs_.add(std::make_unique<QsaPlanInput>(pp));
    add_routing_replay_input();

    // The residual of the row before each head row: from the host (the head's
    // own previous output) or gathered from the ring (the trunk's).
    ggml_tensor *t_h = nullptr, *t_idx = nullptr, *t_mask = nullptr;
    if (ps.host_h) {
        t_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd, n);
        ggml_set_input(t_h);
        ggml_set_name(t_h, "mtp_h");
        ggml_build_forward_expand(gf, t_h);
    } else {
        t_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        t_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n);
        for (ggml_tensor* t : {t_idx, t_mask}) { ggml_set_input(t); ggml_build_forward_expand(gf, t); }
        ggml_set_name(t_idx, "mtp_h_cols");
        ggml_set_name(t_mask, "mtp_h_mask");
        t_h = ggml_mul(ctx, ggml_get_rows(ctx, mtp_ring_->layer(0), t_idx), t_mask);
    }

    ggml_tensor* h_norm = ggml_mul(ctx, ggml_rms_norm(ctx, t_h, eps), mtp_hnorm_);
    h_norm = ggml_reshape_3d(ctx, h_norm, n_embd, hc, n);
    ggml_tensor* e_norm = ggml_mul(ctx, ggml_rms_norm(ctx, inpL, eps), mtp_enorm_);
    e_norm = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, e_norm, n_embd, 1, n), n_embd, hc, n, 1);
    ggml_tensor* cat = ggml_concat(ctx, e_norm, h_norm, 0);
    ggml_tensor* res = ggml_mul_mat(ctx, mtp_eh_proj_, ggml_reshape_2d(ctx, cat, 2 * n_embd, hc * n));
    res = ggml_reshape_3d(ctx, res, n_embd, hc, n);

    const Qwen35LayerCommon lc{
        ctx, gf, &cfg_.base, &meta_, mtp_kv_.get(), dn_state_.get(),
        &moe_hp_, /*use_flash=*/false, policy_.routing_source(), DeltaNetOutGate::Sigmoid,
        /*prefill_mask=*/nullptr, /*dn_fused_gates=*/true, /*dn_staged=*/false, /*dn_stage_group=*/0,
        /*dn_stage_row0=*/0, /*expert_banks=*/nullptr};   // the head's experts are resident: never the banks

    HcMix a = build_hc_mix(ctx, res, hc_view(mtp_layer_.hc_attn), eps, il);
    ggml_tensor* cur = build_qsa_attention(ctx, gf, a.mixed, mtp_layer_.qsa, qsa_params(),
                                           mtp_kv_->get_k_cache_tensor(0), mtp_kv_->get_v_cache_tensor(0),
                                           mtp_idx_->get_k_cache_tensor(0),
                                           qsa, inp_pos, il);
    res = build_hc_combine(ctx, res, cur, a.inject, il);
    HcMix f = build_hc_mix(ctx, res, hc_view(mtp_layer_.hc_ffn), eps, il);
    cur = build_qwen35_ffn(lc, f.mixed, mtp_layer_.blk, Phase::Prefill, il);
    res = build_hc_combine(ctx, res, cur, f.inject, il);

    ggml_tensor* flat = ggml_reshape_2d(ctx, res, hd, n);
    ggml_tensor* last = ggml_cont(ctx, ggml_view_2d(ctx, flat, hd, 1, flat->nb[1], (n - 1) * flat->nb[1]));
    ggml_set_name(last, "mtp_h_next");
    ggml_set_output(last);
    ggml_build_forward_expand(gf, last);
    if (ps.want_logits) {
        HcMix head = build_hc_mix(ctx, ggml_reshape_3d(ctx, last, n_embd, hc, 1), hc_view(mtp_head_hc_), eps, -1);
        build_output_head_prenormed(gf, head.mixed);
    }

    // The head's scheduler is not attached to the expert store: a moe_slot node here would stop at
    // nobody and read past a cache. Its experts are resident (stage 5b), so there must be none.
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i)
        if (std::strncmp(ggml_graph_node(gf, i)->name, "moe_slot", 8) == 0)
            refuse("the head's graph", "no moe_slot node (its experts are resident)",
                   std::string("node ") + ggml_graph_node(gf, i)->name);

    ggml_backend_sched_reset(mtp_sched_);
    if (ps.reserve_only) {
        if (!ggml_backend_sched_reserve(mtp_sched_, gf)) refuse("scheduler reserve", "ok", "failed");
        ggml_backend_sched_reset(mtp_sched_);
        return;
    }
    if (!ggml_backend_sched_alloc_graph(mtp_sched_, gf)) refuse("graph allocation", "ok", "failed");
    set_decode_inputs(gf, ps.tokens, slots, positions);
    if (ps.host_h) {
        ggml_backend_tensor_set(t_h, ps.host_h, 0, ggml_nbytes(t_h));
    } else {
        const FeatureRingRange& rg = mtp_ring_->range(ps.slot);
        std::vector<int32_t> cols(n, 0);
        std::vector<float> mask(n, 0.0f);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = ps.row0 + i;
            if (r > 0 && rg.lo <= r - 1 && r - 1 < rg.hi) {
                cols[i] = static_cast<int32_t>(mtp_ring_->column(ps.slot, r - 1));
                mask[i] = 1.0f;
            }
        }
        ggml_backend_tensor_set(t_idx, cols.data(), 0, n * sizeof(int32_t));
        ggml_backend_tensor_set(t_mask, mask.data(), 0, n * sizeof(float));
    }
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(mtp_sched_, gf), "mtp head pass");
    if (ps.want_logits && logits) *logits = get_output_logits(gf);
    else ggml_backend_sched_synchronize(mtp_sched_);
    if (ps.want_hidden && hidden_out) {
        hidden_out->resize(static_cast<size_t>(hd));
        ggml_backend_tensor_get(last, hidden_out->data(), 0, ggml_nbytes(last));
    }
}

// Head rows [valid, end) of `slot`. Row r's token is the trunk's fed token for
// r < the trunk's position, and `pending` for r == it. Row r's residual is the
// ring's row r-1; where the ring no longer holds it the head starts later, with
// older rows missing (it drafts worse, never wrongly: the trunk verifies).
void Qwen4ForwardPass::mtp_advance(uint32_t slot, uint32_t end, int32_t pending,
                                   std::vector<float>* logits, std::vector<float>* hidden_out)
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    const uint32_t pos = kv_cache_->get_pos(slot);
    if (end > pos + 1 || (end == pos + 1 && pending < 0))
        refuse("rows to advance to", "<= " + std::to_string(pos) + " or the pending token's row",
               std::to_string(end));
    const bool wants = logits != nullptr || hidden_out != nullptr;
    const FeatureRingRange& rg = mtp_ring_->range(slot);
    uint32_t s = mtp_valid_[slot];
    if (wants && s >= end) s = end - 1;   // the last row again, for its outputs

    const auto have = [&](uint32_t r) { return r == 0 || (rg.lo <= r - 1 && r - 1 < rg.hi); };
    if (s < end && !have(s)) {
        uint32_t ns = rg.empty() ? end : std::max(s, rg.lo + 1);
        if (ns >= end) ns = wants ? end - 1 : end;   // the pass for the outputs runs on a zero residual
        mtp_skipped_ += ns - s;
        s = ns;
        mtp_first_[slot] = s;
        mtp_valid_[slot] = s;
    }
    while (s < end) {
        MtpPass ps;
        ps.slot = slot;
        ps.row0 = s;
        const uint32_t n = std::min(kMtpChunk, end - s);
        ps.tokens.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = s + i;
            ps.tokens[i] = r < pos ? ngram_history_.at(slot, r) : pending;
            if (ps.tokens[i] < 0)
                refuse("token of row " + std::to_string(r) + " of slot " + std::to_string(slot), ">= 0",
                       std::to_string(ps.tokens[i]) + " (never recorded)");
        }
        const bool last = s + n == end;
        ps.want_logits = last && logits != nullptr;
        ps.want_hidden = last && hidden_out != nullptr;
        mtp_run(ps, ps.want_logits ? logits : nullptr, ps.want_hidden ? hidden_out : nullptr);
        s += n;
        mtp_valid_[slot] = std::max(mtp_valid_[slot], s);
    }
}

void Qwen4ForwardPass::mtp_catch_up(uint32_t slot)
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    const uint32_t pos = kv_cache_->get_pos(slot);
    if (mtp_valid_.at(slot) < pos) mtp_advance(slot, pos, -1, nullptr, nullptr);
}

MtpRow Qwen4ForwardPass::mtp_first(uint32_t slot, int32_t pending, bool want_hidden)
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    if (pending < 0) refuse("parameter 'pending'", ">= 0", std::to_string(pending));
    MtpRow out;
    mtp_advance(slot, kv_cache_->get_pos(slot) + 1, pending, &out.logits, want_hidden ? &out.hidden : nullptr);
    return out;
}

MtpRow Qwen4ForwardPass::mtp_next(uint32_t slot, int32_t token, const std::vector<float>& hidden, uint32_t row)
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    if (hidden.size() != mtp_hidden_width())
        refuse("parameter 'hidden' size", std::to_string(mtp_hidden_width()), std::to_string(hidden.size()));
    if (row >= kv_cache_->get_n_ctx_max())
        refuse("parameter 'row'", "< " + std::to_string(kv_cache_->get_n_ctx_max()), std::to_string(row));
    MtpPass ps;
    ps.slot = slot;
    ps.row0 = row;
    ps.tokens = {token};
    ps.host_h = hidden.data();
    ps.want_logits = true;
    ps.want_hidden = true;
    MtpRow out;
    mtp_run(ps, &out.logits, &out.hidden);
    return out;
}

std::vector<std::vector<float>> Qwen4ForwardPass::mtp_dump(uint32_t slot, uint32_t rows) const
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    std::vector<std::vector<float>> out;
    for (ggml_tensor* t : {mtp_kv_->get_k_cache_tensor(0), mtp_kv_->get_v_cache_tensor(0),
                           mtp_idx_->get_k_cache_tensor(0)}) {
        if (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32)
            refuse("cache element type", "F16 or F32", ggml_type_name(t->type));
        const size_t bytes = static_cast<size_t>(rows) * t->nb[1];
        std::vector<uint8_t> raw(bytes);
        ggml_backend_tensor_get(t, raw.data(), static_cast<size_t>(slot_rows_.first.at(slot)) * t->nb[1], bytes);
        const size_t n = static_cast<size_t>(rows) * t->ne[0];
        std::vector<float> f(n);
        if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), f.data(), n);
        else std::memcpy(f.data(), raw.data(), n * sizeof(float));
        out.push_back(std::move(f));
    }
    return out;
}

std::vector<float> Qwen4ForwardPass::mtp_residuals(uint32_t slot, uint32_t first, uint32_t end) const
{
    if (!mtp_ring_) refuse("state", "enabled", "off");
    const FeatureRingRange& r = mtp_ring_->range(slot);
    if (first < r.lo || end > r.hi) refuse("residual rows", "inside [" + std::to_string(r.lo) + ", " + std::to_string(r.hi) + ")",
                                           "[" + std::to_string(first) + ", " + std::to_string(end) + ")");
    ggml_tensor* t = mtp_ring_->layer(0);
    const size_t w = mtp_ring_->width();
    std::vector<float> out(static_cast<size_t>(end - first) * w);
    for (uint32_t p = first; p < end; ++p)
        ggml_backend_tensor_get(t, out.data() + static_cast<size_t>(p - first) * w,
                                static_cast<size_t>(mtp_ring_->column(slot, p)) * t->nb[1], w * sizeof(float));
    return out;
}
