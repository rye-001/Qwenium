#include "qsa.h"

#include "../graph_inputs/qsa_plan_input.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

namespace {

// Queries per flash_attn_ext_rows call (see step 5).
constexpr int64_t kAttnChunk = 128;

void name_q(ggml_tensor* t, const char* base, int il) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s.%d", base, il);
    ggml_set_name(t, buf);
}

ggml_tensor* input(ggml_context* ctx, ggml_cgraph* gf, ggml_type type, int64_t n0, int64_t n1, const char* name) {
    ggml_tensor* t = n1 > 0 ? ggml_new_tensor_2d(ctx, type, n0, n1) : ggml_new_tensor_1d(ctx, type, n0);
    ggml_set_input(t);
    ggml_set_name(t, name);
    ggml_build_forward_expand(gf, t);
    return t;
}

// [ne0, rows] 2-D view of a [ne0, n_ctx_max, n_slots] cache tensor.
ggml_tensor* flat_rows(ggml_context* ctx, ggml_tensor* cache) {
    return ggml_view_2d(ctx, cache, cache->ne[0], cache->ne[1] * cache->ne[2], cache->nb[1], 0);
}

// Step 5 with one row list per token: the picked blocks' member rows plus the
// tail. top / score are null while the slot has no complete block.
ggml_tensor* attend_own_lists(ggml_context* ctx, ggml_tensor* Q, ggml_tensor* K, ggml_tensor* V,
                              ggml_tensor* top, ggml_tensor* score, const QsaPlanTensors& plan,
                              float kq_scale, int il)
{
    const int64_t d = Q->ne[0], H = Q->ne[1], T = Q->ne[2], kp = plan.kpool;
    ggml_tensor* sel_rows = plan.tail_rows;                                           // I32 [n_sel, T]
    // The tail mask is an F32 input, so no cast here; the one cast to F16 is below.
    ggml_tensor* sel_mask = plan.tail_mask;                                           // F32 [n_sel, T]
    if (top) {
        ggml_tensor* rows = ggml_get_rows(ctx, plan.pool_members, ggml_reshape_1d(ctx, top, plan.n_top * T));
        rows = ggml_reshape_2d(ctx, rows, kp * plan.n_top, T);                        // [kp·n_top, T]

        // A picked block is live when visible: its score is finite (≥ 0), an
        // invisible one is −inf. log(clamp(s + 1, 0, 1)) maps that to 0 / −inf.
        ggml_tensor* ts = ggml_get_rows(ctx, ggml_reshape_3d(ctx, score, 1, plan.n_pool, T), top); // [1, n_top, T]
        // log(clamp(s + 1, 0, 1)) is 0 for s >= 0 and -inf for s = -inf, and min(s, 0)
        // is the same two values (a visible score is a rectified sum, never negative):
        // one node instead of three.
        ggml_tensor* live = ggml_clamp(ctx, ts, -INFINITY, 0.0f);
        live = ggml_reshape_2d(ctx, ggml_repeat_4d(ctx, live, kp, plan.n_top, T, 1), kp * plan.n_top, T);
        sel_rows = ggml_concat(ctx, rows, plan.tail_rows, 0);
        sel_mask = ggml_concat(ctx, live, sel_mask, 0);
    }
    const int64_t n_sel = sel_rows->ne[0];
    ggml_tensor* mask = ggml_reshape_4d(ctx, ggml_cast(ctx, sel_mask, GGML_TYPE_F16), n_sel, 1, 1, T);
    // A concat result is already contiguous; the cont would be a copy kernel for nothing.
    if (!ggml_is_contiguous(sel_rows)) sel_rows = ggml_cont(ctx, sel_rows);
    // With no complete block yet, sel_rows IS the qsa_tail_rows input: renaming it would hide the slot.
    if (plan.n_pool > 0) name_q(sel_rows, "qsa_rows", il);
    ggml_tensor* kh = ggml_permute(ctx, K, 0, 2, 1, 3);                               // [d, R, Hkv]
    ggml_tensor* vh = ggml_permute(ctx, V, 0, 2, 1, 3);
    ggml_tensor* q4 = ggml_reshape_4d(ctx, Q, d, 1, H, T);                                       // one slice per token
    // Metal's row-list kernel gathers each slice's K/V rows into scratch first:
    // 2·d·n_sel·Hkv bytes per token for K and again for V (~4.7 MB/token here).
    // Over a whole prefill that is tens of GB, so attend kAttnChunk queries at
    // a time; each chunk's scratch is freed before the next (llama.cpp
    // "run attention in sub-ubatch chunks").
    std::vector<ggml_tensor*> parts;
    for (int64_t t0 = 0; t0 < T; t0 += kAttnChunk) {
        const int64_t c = std::min<int64_t>(kAttnChunk, T - t0);
        ggml_tensor* qc = ggml_view_4d(ctx, q4, d, 1, H, c, q4->nb[1], q4->nb[2], q4->nb[3], t0 * q4->nb[3]);
        ggml_tensor* mc = ggml_view_4d(ctx, mask, n_sel, 1, 1, c, mask->nb[1], mask->nb[2], mask->nb[3], t0 * mask->nb[3]);
        ggml_tensor* rc = ggml_view_2d(ctx, sel_rows, n_sel, c, sel_rows->nb[1], t0 * sel_rows->nb[1]);
        parts.push_back(ggml_flash_attn_ext_rows(ctx, qc, kh, vh, mc, rc, kq_scale, 0.0f, 0.0f));
    }
    while (parts.size() > 1) {                                                        // [d, H, 1, c] along dim 3
        std::vector<ggml_tensor*> next;
        for (size_t i = 0; i + 1 < parts.size(); i += 2) next.push_back(ggml_concat(ctx, parts[i], parts[i + 1], 3));
        if (parts.size() % 2) next.push_back(parts.back());
        parts.swap(next);
    }
    return parts[0];
}

// The weights of step 5 as a table over the slot's own rows (QsaAttnParams::write_weights).
// Q [d, H, T]; K [d·Hkv, R], the whole cache table after this step's write.
ggml_tensor* weight_table(ggml_context* ctx, ggml_tensor* Q, ggml_tensor* K, int64_t Hkv,
                          ggml_tensor* top, ggml_tensor* score, const QsaPlanTensors& plan, float kq_scale)
{
    const int64_t d = Q->ne[0], H = Q->ne[1], T = Q->ne[2], kp = plan.kpool, n_kv = plan.n_kv;
    // Which rows each token read, 1 / 0. The two parts never meet: a picked block is complete,
    // the token's own is open. (The ready row list cannot be scattered instead: its padding
    // names the token's own row again, masked.)
    ggml_tensor* seen = plan.open_rows;                                               // [n_kv, T]
    if (top) {
        // A visible block's score is >= 0, an invisible one's -inf.
        ggml_tensor* ts   = ggml_get_rows(ctx, ggml_reshape_3d(ctx, score, 1, plan.n_pool, T), top);   // [1, n_top, T]
        ggml_tensor* live = ggml_clamp(ctx, ggml_scale_bias(ctx, ts, 1.0f, 1.0f), 0.0f, 1.0f);
        ggml_tensor* none = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, plan.n_pool, T), 0.0f);
        ggml_tensor* rows = ggml_repeat_4d(ctx, ggml_set_rows(ctx, none, live, top), kp, plan.n_pool, T, 1);
        rows = ggml_reshape_2d(ctx, rows, kp * plan.n_pool, T);
        if (const int64_t behind = n_kv - kp * plan.n_pool; behind > 0)
            rows = ggml_pad(ctx, rows, static_cast<int>(behind), 0, 0, 0);
        seen = ggml_add(ctx, rows, seen);
    }
    ggml_tensor* k = ggml_view_3d(ctx, K, d, Hkv, n_kv, ggml_row_size(K->type, d), K->nb[1], plan.slot_first * K->nb[1]);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);                                             // [d, n_kv, Hkv]
    ggml_tensor* q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));                // [d, T, H]
    q = ggml_reshape_3d(ctx, q, d, T * (H / Hkv), Hkv);                               // the heads of one K/V head together
    ggml_tensor* kq = ggml_mul_mat(ctx, k, q);
    GGML_ASSERT(ggml_prec_set_acc(kq, GGML_PREC_F32));   // as build_attention's table
    return ggml_soft_max_ext(ctx, ggml_reshape_3d(ctx, kq, n_kv, T, H), ggml_log(ctx, seen), kq_scale, 0.0f);
}

}  // namespace

QsaPlanTensors build_qsa_plan_tensors(ggml_context* ctx, ggml_cgraph* gf, const QsaStepPlan& p)
{
    QsaPlanTensors t;
    t.kpool = p.kpool; t.n_new = p.n_new; t.n_pool = p.n_pool; t.n_top = p.n_top; t.n_tokens = p.n_tokens;
    const int64_t T = p.n_tokens;
    t.step_rows = input(ctx, gf, GGML_TYPE_I64, T, 0, "qsa_step_rows");
    t.tail_rows = input(ctx, gf, GGML_TYPE_I32, p.tail_len, T, "qsa_tail_rows");
    t.tail_mask = input(ctx, gf, GGML_TYPE_F32, p.tail_len, T, "qsa_tail_mask");
    if (p.n_new > 0) {
        t.new_members = input(ctx, gf, GGML_TYPE_I32, static_cast<int64_t>(p.kpool) * p.n_new, 0, "qsa_new_members");
        t.new_rep     = input(ctx, gf, GGML_TYPE_I64, p.n_new, 0, "qsa_new_rep");
        t.new_pos     = input(ctx, gf, GGML_TYPE_I32, static_cast<int64_t>(p.n_pos) * p.n_new, 0, "qsa_new_pos");
    }
    if (!p.open_rows.empty()) {
        t.slot_first = p.slot_first;
        t.n_kv       = p.n_kv;
        t.open_rows  = input(ctx, gf, GGML_TYPE_F32, p.n_kv, T, "qsa_open_rows");
    }
    if (p.n_pool > 0) {
        t.pool_first = p.pool_first;
        if (p.pool_first < 0) t.pool_rep = input(ctx, gf, GGML_TYPE_I32, p.n_pool, 0, "qsa_pool_rep");
        t.pool_members = input(ctx, gf, GGML_TYPE_I32, p.kpool, p.n_pool, "qsa_pool_members");
        t.pool_mask    = input(ctx, gf, GGML_TYPE_F16, p.n_pool, T, "qsa_pool_mask");
    }
    return t;
}

bool qsa_shared_reading_supported(ggml_backend_t backend, const QsaAttnParams& hp, ggml_type kv_type,
                                  uint32_t n_ctx_max, uint32_t kpool, uint32_t top_blocks)
{
    if (kv_type != GGML_TYPE_F16) return false;   // the op is defined for F16 cells only
    // The op at its largest: every block of a full context in the pool. Only shapes, no data.
    constexpr int64_t T = 4;
    const int64_t n_pool = n_ctx_max / kpool, n_top = std::min<int64_t>(n_pool, top_blocks);
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* kv = ggml_new_tensor_3d(ctx, kv_type, hp.n_embd_head, hp.n_head_kv, n_ctx_max);
    ggml_tensor* op = ggml_qsa_attn(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hp.n_embd_head, hp.n_head, T), kv, kv,
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, T),
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, T),
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool),
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool - 1, T),
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kpool - 1, T), 1.0f);
    const bool ok = ggml_backend_supports_op(backend, op);
    ggml_free(ctx);
    return ok;
}

ggml_tensor* build_qsa_attention(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* x,
                                 const QsaAttnWeights& w, const QsaAttnParams& hp,
                                 ggml_tensor* kv_k, ggml_tensor* kv_v,
                                 ggml_tensor* idx,
                                 const QsaPlanTensors& plan, ggml_tensor* inp_pos, int il)
{
    const int64_t d = hp.n_embd_head, H = hp.n_head, Hkv = hp.n_head_kv;
    const int64_t T = x->ne[1];
    const int64_t di = hp.idx_dim, Hi = hp.idx_heads;
    const int64_t kp = plan.kpool;
    if (T != plan.n_tokens)
        throw std::runtime_error("build_qsa_attention: x tokens expected plan.n_tokens (" + std::to_string(plan.n_tokens) +
                                 "), actual " + std::to_string(T) + " (layer " + std::to_string(il) + ")");
    if (kv_k->ne[0] != d * Hkv || idx->ne[0] != di)
        throw std::runtime_error("build_qsa_attention: cache rows expected kv " + std::to_string(d * Hkv) + " / idx " +
                                 std::to_string(di) + ", actual " + std::to_string(kv_k->ne[0]) + " / " +
                                 std::to_string(idx->ne[0]) + " (layer " + std::to_string(il) + ")");

    // ── 1. Gated attention prologue (as build_gated_attention) ──────────────
    ggml_tensor *qfull = nullptr, *kfull = nullptr, *vfull = nullptr;                 // [2·H·d, T], [d·Hkv, T] twice
    if (w.qkv_rotated) {
        const std::vector<ggml_tensor*> parts = build_rotated_mul_mat(ctx, *w.qkv_rotated, x);
        if (parts.size() != 3 || parts[0]->ne[0] != 2 * H * d || parts[1]->ne[0] != d * Hkv || parts[2]->ne[0] != d * Hkv)
            throw std::runtime_error("build_qsa_attention: slot \"qkv_rotated\" expected parts of " + std::to_string(2 * H * d) + ", " +
                                     std::to_string(d * Hkv) + " and " + std::to_string(d * Hkv) + " rows, actual " +
                                     std::to_string(parts.size()) + " parts, the first of " + std::to_string(parts[0]->ne[0]) +
                                     " (layer " + std::to_string(il) + ")");
        qfull = parts[0];
        kfull = parts[1];
        vfull = parts[2];
    } else {
        qfull = ggml_mul_mat(ctx, w.q, x);
        kfull = ggml_mul_mat(ctx, w.k, x);
        vfull = ggml_mul_mat(ctx, w.v, x);
    }
    const size_t es = ggml_element_size(qfull);
    ggml_tensor* Q = ggml_view_3d(ctx, qfull, d, H, T, es * d * 2, es * d * 2 * H, 0);
    Q = ggml_mul(ctx, ggml_rms_norm(ctx, Q, hp.rms_eps), w.q_norm);
    ggml_tensor* gate = ggml_cont_2d(ctx, ggml_view_3d(ctx, qfull, d, H, T, es * d * 2, es * d * 2 * H, es * d), d * H, T);
    ggml_tensor* K = ggml_reshape_3d(ctx, kfull, d, Hkv, T);
    K = ggml_mul(ctx, ggml_rms_norm(ctx, K, hp.rms_eps), w.k_norm);
    ggml_tensor* V = ggml_reshape_3d(ctx, vfull, d, Hkv, T);
    Q = build_rope_gated(ctx, Q, inp_pos, hp.n_rot, hp.context_length, hp.freq_base, hp.mrope);
    K = build_rope_gated(ctx, K, inp_pos, hp.n_rot, hp.context_length, hp.freq_base, hp.mrope);

    // ── 2. KV write by absolute row ─────────────────────────────────────────
    ggml_tensor* k_all = ggml_set_rows(ctx, flat_rows(ctx, kv_k), ggml_reshape_2d(ctx, K, d * Hkv, T), plan.step_rows);
    ggml_tensor* v_all = ggml_set_rows(ctx, flat_rows(ctx, kv_v), ggml_reshape_2d(ctx, V, d * Hkv, T), plan.step_rows);
    ggml_build_forward_expand(gf, k_all);
    ggml_build_forward_expand(gf, v_all);

    // ── 3. Indexer cache: raw keys, then pool the blocks this step completes
    // (the pooled key goes over the raw key of the block's last row)
    ggml_tensor* k_raw  = ggml_mul_mat(ctx, w.idx_k, x);                              // [di, T]
    ggml_tensor* idx_all = ggml_set_rows(ctx, flat_rows(ctx, idx), k_raw, plan.step_rows);
    ggml_build_forward_expand(gf, idx_all);
    if (plan.n_new > 0) {
        ggml_tensor* mem = ggml_get_rows(ctx, idx_all, plan.new_members);              // [di, kp·n_new]
        mem = ggml_reshape_3d(ctx, mem, di, kp, plan.n_new);
        ggml_tensor* pooled = nullptr;
        for (int64_t k = 0; k < kp; ++k) {
            ggml_tensor* s = ggml_view_2d(ctx, mem, di, plan.n_new, mem->nb[2], k * mem->nb[1]);
            pooled = pooled ? ggml_add(ctx, pooled, s) : ggml_cont(ctx, s);
        }
        pooled = ggml_scale(ctx, pooled, 1.0f / static_cast<float>(kp));
        pooled = ggml_mul(ctx, ggml_rms_norm(ctx, pooled, hp.rms_eps), w.idx_k_norm);
        pooled = build_rope_gated(ctx, ggml_reshape_3d(ctx, pooled, di, 1, plan.n_new), plan.new_pos,
                                  hp.n_rot, hp.context_length, hp.freq_base, hp.mrope);
        idx_all = ggml_set_rows(ctx, idx_all, ggml_reshape_2d(ctx, pooled, di, plan.n_new), plan.new_rep);
        ggml_build_forward_expand(gf, idx_all);
    }

    // ── 4. Score visible blocks, keep the top ones ──────────────────────────
    ggml_tensor* top   = nullptr;                                                     // I32 [n_top, T]
    ggml_tensor* score = nullptr;                                                     // F32 [n_pool, T]
    if (plan.n_pool > 0) {
        // One slot's pooled keys are every kpool-th row of the table: scored where they lie. A copy of
        // all of them, widened to F32, was 1.2 ms of a check at 100 K (docs/architecture.md, section 10).
        const size_t step = kp * idx_all->nb[1];
        ggml_tensor* pk = plan.pool_first >= 0
            ? ggml_view_3d(ctx, idx_all, di, 1, plan.n_pool, step, step, plan.pool_first * idx_all->nb[1])
            : ggml_reshape_3d(ctx, ggml_get_rows(ctx, idx_all, plan.pool_rep), di, 1, plan.n_pool);
        ggml_tensor* qi = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.idx_q, x), di, Hi, T);
        qi = ggml_mul(ctx, ggml_rms_norm(ctx, qi, hp.rms_eps), w.idx_q_norm);
        qi = build_rope_gated(ctx, qi, inp_pos, hp.n_rot, hp.context_length, hp.freq_base, hp.mrope);
        // Uniform head weights 1/sqrt(d): the reference sums the rectified head scores.
        ggml_tensor* hw = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hi, T),
                                    1.0f / std::sqrt(static_cast<float>(di)));
        score = ggml_lightning_indexer(ctx, qi, pk, hw, plan.pool_mask);  // [n_pool, T]
        name_q(score, "qsa_score", il);

        top = ggml_top_k(ctx, score, plan.n_top);
    }

    // ── 5. Attention over the whole cache, each token its own rows ──────────
    const int64_t R = kv_k->ne[1] * kv_k->ne[2];
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d));
    ggml_tensor* Qt = ggml_reshape_3d(ctx, Q, d, H, T);
    ggml_tensor* Kr = ggml_reshape_3d(ctx, k_all, d, Hkv, R);
    ggml_tensor* Vr = ggml_reshape_3d(ctx, v_all, d, Hkv, R);
    ggml_tensor* att = hp.shared_reading && top
        ? ggml_qsa_attn(ctx, Qt, Kr, Vr, top, score, plan.pool_members, plan.tail_rows, plan.tail_mask, kq_scale)
        : attend_own_lists(ctx, Qt, Kr, Vr, top, score, plan, kq_scale, il);
    name_q(att, "qsa_attn", il);
    if (hp.write_weights) {
        if (!plan.open_rows || static_cast<int64_t>(plan.kpool) * plan.n_pool > plan.n_kv)
            throw std::runtime_error("build_qsa_attention: write_weights expected a plan with open_rows and no spare blocks, actual " +
                                     (plan.open_rows ? std::to_string(plan.n_pool) + " blocks over " + std::to_string(plan.n_kv) + " rows"
                                                     : std::string("no open_rows")) + " (layer " + std::to_string(il) + ")");
        ggml_tensor* weights = weight_table(ctx, Qt, k_all, Hkv, top, score, plan, kq_scale);
        name_q(weights, "kq_soft", il);
        ggml_build_forward_expand(gf, weights);
    }
    ggml_tensor* cur = ggml_reshape_2d(ctx, att, d * H, T);

    // ── 6. Gate + output ────────────────────────────────────────────────────
    cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, gate));
    cur = ggml_mul_mat(ctx, w.out, cur);
    name_q(cur, "qsa_out", il);
    return cur;
}
