#include "deltanet.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

// ── Internal helpers ──────────────────────────────────────────────────────────

static void dn_set_name(ggml_cgraph* gf, ggml_tensor* t, const char* base, int il) {
    char name[64];
    snprintf(name, sizeof(name), "%s.%d", base, il);
    ggml_set_name(t, name);
    ggml_build_forward_expand(gf, t);
}

// ── Free function ─────────────────────────────────────────────────────────────

ggml_tensor* build_deltanet_layer(
    ggml_context*   ctx,
    ggml_cgraph*    gf,
    ggml_tensor*    cur,
    DeltaNetState*  dn_state,
    uint32_t        dn_idx,
    uint32_t        slot_idx,
    uint32_t        n_tokens,
    ggml_tensor*    w_qkv,
    ggml_tensor*    w_gate,
    ggml_tensor*    w_beta,
    ggml_tensor*    w_a,
    ggml_tensor*    w_dt_bias,
    ggml_tensor*    w_a_log,
    ggml_tensor*    w_conv,
    ggml_tensor*    w_norm,
    ggml_tensor*    w_out,
    int             n_embd,
    int             d_inner,
    int             head_k_dim,
    int             num_k_heads,
    int             num_v_heads,
    int             head_v_dim,
    int             conv_channels,
    int             conv_kernel,
    float           rms_norm_eps,
    int             il,
    DeltaNetOutGate out_gate,
    const DeltaNetShape& shape,
    const DeltaNetStage* stage,
    const DeltaNetReplay* replay)
{
    const int64_t n_seq_tokens = static_cast<int64_t>(n_tokens);
    const int64_t n_seqs       = 1;

    if (stage && n_tokens > stage->max_tokens)
        throw std::runtime_error(
            "build_deltanet_layer: slot \"stage\" expected n_tokens <= " + std::to_string(stage->max_tokens) +
            ", actual " + std::to_string(n_tokens) + " (layer " + std::to_string(il) + ")");

    if (replay && (stage || n_tokens > replay->max_tokens || !replay->n_rep || !replay->cols))
        throw std::runtime_error(
            "build_deltanet_layer: slot \"replay\" expected no stage, n_tokens <= " + std::to_string(replay->max_tokens) +
            " and both graph inputs, actual stage " + (stage ? "set" : "null") + ", n_tokens " + std::to_string(n_tokens) +
            " (layer " + std::to_string(il) + ")");

    // ── 1. Input projections ─────────────────────────────────────────────────

    // See DeltaNetShape: one token and merged tensors → one matmul per pair.
    const bool merged = n_seq_tokens == 1;
    ggml_tensor* qkv_mixed = nullptr;
    ggml_tensor* z         = nullptr;
    if (shape.qkvz_rotated) {
        const std::vector<ggml_tensor*> parts = build_rotated_mul_mat(ctx, *shape.qkvz_rotated, cur);
        if (parts.size() != 2 || parts[0]->ne[0] != conv_channels || parts[1]->ne[0] != d_inner)
            throw std::runtime_error(
                "build_deltanet_layer: slot \"qkvz_rotated\" expected parts of " + std::to_string(conv_channels) + " and " +
                std::to_string(d_inner) + " rows, actual " + std::to_string(parts.size()) + " parts, the first of " +
                std::to_string(parts[0]->ne[0]) + " (layer " + std::to_string(il) + ")");
        qkv_mixed = parts[0];
        z         = parts[1];
    } else if (merged && shape.w_qkvz) {
        if (shape.w_qkvz->ne[1] != conv_channels + d_inner)
            throw std::runtime_error(
                "build_deltanet_layer: slot \"w_qkvz\" expected " + std::to_string(conv_channels + d_inner) +
                " rows (qkv + z), actual " + std::to_string(shape.w_qkvz->ne[1]) + " (layer " + std::to_string(il) + ")");
        // Rows [0, conv_channels) are the joint QKV projection, the rest the Z gate.
        ggml_tensor* both = ggml_mul_mat(ctx, shape.w_qkvz, cur);   // [conv_channels + d_inner, 1]
        qkv_mixed = ggml_view_2d(ctx, both, conv_channels, 1, both->nb[1], 0);
        z         = ggml_view_2d(ctx, both, d_inner, 1, both->nb[1],
                                 static_cast<size_t>(conv_channels) * ggml_element_size(both));
    } else {
        qkv_mixed = ggml_mul_mat(ctx, w_qkv, cur);
        z         = ggml_mul_mat(ctx, w_gate, cur);
    }
    // QKV mixed: [n_embd, conv_channels] @ [n_embd, n_tokens]^T → [conv_channels, n_tokens]
    qkv_mixed = ggml_reshape_3d(ctx, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    dn_set_name(gf, qkv_mixed, "dn_qkv", il);

    // Z (output gate): [n_embd, d_inner] @ cur → [d_inner, n_tokens]
    dn_set_name(gf, z, "dn_z", il);

    // ── 2. Beta and decay-gate projections ───────────────────────────────────

    ggml_tensor* beta  = nullptr;
    ggml_tensor* alpha = nullptr;
    if (merged && shape.w_ba) {
        if (shape.w_ba->ne[1] != 2 * num_v_heads)
            throw std::runtime_error(
                "build_deltanet_layer: slot \"w_ba\" expected " + std::to_string(2 * num_v_heads) +
                " rows (beta + alpha), actual " + std::to_string(shape.w_ba->ne[1]) + " (layer " + std::to_string(il) + ")");
        // Rows [0, nv) are beta, [nv, 2nv) alpha.
        ggml_tensor* both = ggml_mul_mat(ctx, shape.w_ba, cur);     // [2·nv, 1]
        beta  = ggml_view_2d(ctx, both, num_v_heads, 1, both->nb[1], 0);
        alpha = ggml_view_2d(ctx, both, num_v_heads, 1, both->nb[1],
                             static_cast<size_t>(num_v_heads) * ggml_element_size(both));
    } else {
        beta  = ggml_mul_mat(ctx, w_beta, cur);
        alpha = ggml_mul_mat(ctx, w_a, cur);
    }

    ggml_tensor* decay_gate = nullptr;
    if (shape.fused_gates) {
        // One op for both gates: plane 0 of the result is beta, plane 1 the
        // decay gate, each [num_v_heads, n_tokens]; viewed as the 4D shape the
        // recurrence reads.
        ggml_tensor* gates = ggml_deltanet_gates(ctx, beta, alpha, w_dt_bias, w_a_log);
        const size_t row = static_cast<size_t>(num_v_heads) * ggml_element_size(gates);
        beta = ggml_view_4d(ctx, gates, 1, num_v_heads, n_seq_tokens, n_seqs,
                            ggml_element_size(gates), row, row * n_seq_tokens, 0);
        decay_gate = ggml_view_4d(ctx, gates, 1, num_v_heads, n_seq_tokens, n_seqs,
                                  ggml_element_size(gates), row, row * n_seq_tokens, gates->nb[2]);
        dn_set_name(gf, beta, "dn_beta", il);
    } else {
        // Beta: sigmoid([n_embd, num_v_heads] @ cur) → [1, num_v_heads, n_tokens, 1]
        beta = ggml_reshape_4d(ctx, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
        beta = ggml_sigmoid(ctx, beta);
        dn_set_name(gf, beta, "dn_beta", il);

        // Alpha → decay gate: softplus(alpha @ cur + dt_bias) * A_log
        alpha = ggml_reshape_3d(ctx, alpha, num_v_heads, n_seq_tokens, n_seqs);
        ggml_tensor* alpha_biased = ggml_add(ctx, alpha, w_dt_bias);
        ggml_tensor* alpha_sp     = ggml_softplus(ctx, alpha_biased);
        decay_gate                = ggml_mul(ctx, alpha_sp, w_a_log);
        decay_gate = ggml_reshape_4d(ctx, decay_gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    }
    dn_set_name(gf, decay_gate, "dn_decay", il);

    // ── 3. Causal conv1d ─────────────────────────────────────────────────────

    ggml_tensor* conv_all = dn_state->conv_tensor(dn_idx);
    const int64_t conv_state_elems = static_cast<int64_t>(conv_kernel - 1) * conv_channels;

    // Extract the sliding window for this slot; with `replay`, the window after the replayed words.
    ggml_tensor* conv_states = nullptr;
    ggml_tensor* replay_window = nullptr;
    if (replay) {
        ggml_tensor* window = ggml_get_rows(ctx, replay->conv, replay->cols);   // [conv_channels, conv_kernel-1]
        replay_window = window;
        conv_states = ggml_transpose(ctx, window);
    } else {
        conv_states = ggml_view_1d(ctx, conv_all,
            conv_state_elems, static_cast<size_t>(slot_idx) * conv_all->nb[1]);
        conv_states = ggml_reshape_3d(ctx, conv_states, conv_kernel - 1, conv_channels, n_seqs);
    }
    dn_set_name(gf, conv_states, "dn_conv_st", il);

    // Concatenate conv window with new QKV tokens (along time axis = dim 0)
    ggml_tensor* qkv_t = ggml_transpose(ctx, qkv_mixed);
    ggml_tensor* conv_input = ggml_concat(ctx, conv_states, qkv_t, 0);
    dn_set_name(gf, conv_input, "dn_conv_in", il);

    // The replay buffers' writes. The Metal backend runs no two writes to one tensor side by
    // side, so each stands next to a step that runs anyway: a wait of its own, times 30
    // layers, costs what the missing commit pass saves.
    auto put = [&](ggml_tensor* x, ggml_tensor* dst, int64_t at) {   // x's last dimension from place `at` on
        const bool columns = dst == replay->conv;                    // the only 2D one
        ggml_tensor* to = columns
            ? ggml_view_2d(ctx, dst, dst->ne[0], x->ne[1], dst->nb[1], at * dst->nb[1])
            : ggml_view_3d(ctx, dst, dst->ne[0], dst->ne[1], x->ne[2], dst->nb[1], dst->nb[2], at * dst->nb[2]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx,
            ggml_view_3d(ctx, x, x->ne[0], x->ne[1], columns ? 1 : x->ne[2], x->nb[1], x->nb[2], 0), to));
    };

    // Deferred write: keep history ‖ new columns for the commit to window.
    if (stage) {
        ggml_tensor* dst = ggml_view_2d(ctx, stage->conv,
            conv_input->ne[0], conv_channels, conv_input->ne[0] * ggml_element_size(stage->conv),
            stage->conv0 * ggml_element_size(stage->conv));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, conv_input, dst));
    }

    // Update conv state: keep last (conv_kernel-1) tokens
    ggml_tensor* last_conv = ggml_view_3d(ctx, conv_input,
        conv_kernel - 1, conv_channels, n_seqs,
        conv_input->nb[1], conv_input->nb[2],
        static_cast<size_t>(conv_input->ne[0] - (conv_kernel - 1)) * ggml_element_size(conv_input));
    ggml_tensor* conv_dst = ggml_view_1d(ctx, conv_all,
        conv_state_elems, static_cast<size_t>(slot_idx) * conv_all->nb[1]);
    if (!stage && !replay) ggml_build_forward_expand(gf, ggml_cpy(ctx, last_conv, conv_dst));

    // Depthwise conv1d + SiLU activation
    ggml_tensor* conv_out = ggml_ssm_conv(ctx, conv_input, w_conv);
    conv_out = ggml_silu(ctx, conv_out);
    dn_set_name(gf, conv_out, "dn_conv_out", il);
    if (replay) put(qkv_mixed, replay->conv, conv_kernel - 1);   // the new columns go behind the window

    // ── 4. Split conv output into Q, K, V ────────────────────────────────────

    const int64_t qkv_dim  = static_cast<int64_t>(head_k_dim) * num_k_heads * 2
                             + static_cast<int64_t>(head_v_dim) * num_v_heads;
    const int64_t nb1_qkv  = ggml_row_size(conv_out->type, qkv_dim);

    ggml_tensor* q_conv = ggml_view_4d(ctx, conv_out,
        head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
        ggml_row_size(conv_out->type, head_k_dim),
        nb1_qkv, nb1_qkv * n_seq_tokens, 0);

    ggml_tensor* k_conv = ggml_view_4d(ctx, conv_out,
        head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
        ggml_row_size(conv_out->type, head_k_dim),
        nb1_qkv, nb1_qkv * n_seq_tokens,
        static_cast<size_t>(head_k_dim) * num_k_heads * ggml_element_size(conv_out));

    ggml_tensor* v_conv = ggml_view_4d(ctx, conv_out,
        head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
        ggml_row_size(conv_out->type, head_v_dim),
        nb1_qkv, nb1_qkv * n_seq_tokens,
        ggml_row_size(conv_out->type, 2LL * head_k_dim * num_k_heads));

    // ── 5. L2-normalise Q and K ───────────────────────────────────────────────

    // PR 4.2.B: l2_norm × 2 + repeat_4d × 2 fused into a single dispatch via
    // ggml_deltanet_pre_state. Output packs Q and K into one tensor; we view
    // it back into separate Q and K to keep the gated_delta_net call site
    // unchanged. See patches/0004 (CPU) and patches/0005 (Metal).
    // The recurrence repeats the K heads over the V heads itself; only the staging
    // and replay buffers hold them repeated.
    const int64_t n_qk = stage || replay ? num_v_heads : num_k_heads;
    ggml_tensor* qk_packed = ggml_deltanet_pre_state(ctx,
        q_conv, k_conv, static_cast<int>(n_qk), rms_norm_eps);
    dn_set_name(gf, qk_packed, "dn_qk_packed", il);
    if (replay) put(replay_window, replay->conv, 0);             // which moves to the front

    q_conv = ggml_view_4d(ctx, qk_packed,
        head_k_dim, n_qk, n_seq_tokens, n_seqs,
        qk_packed->nb[1], qk_packed->nb[2], qk_packed->nb[3], 0);
    k_conv = ggml_view_4d(ctx, qk_packed,
        head_k_dim, n_qk, n_seq_tokens, n_seqs,
        qk_packed->nb[1], qk_packed->nb[2], qk_packed->nb[3],
        static_cast<size_t>(head_k_dim) * n_qk * ggml_element_size(qk_packed));

    // ── 6. Gated delta-net recurrence (fused op) ──────────────────────────────

    ggml_tensor* rec_all = dn_state->recurrent_tensor(dn_idx);
    const int64_t rec_slot_floats = static_cast<int64_t>(head_v_dim) * head_k_dim * num_v_heads;

    ggml_tensor* S = ggml_view_1d(ctx, rec_all,
        rec_slot_floats, static_cast<size_t>(slot_idx) * rec_all->nb[1]);
    S = ggml_reshape_4d(ctx, S, head_v_dim, head_k_dim, num_v_heads, n_seqs);
    dn_set_name(gf, S, "dn_state_in", il);

    if (stage) {
        // The first n_tokens of each staging tensor, strides kept.
        auto staged = [&](ggml_tensor* x, ggml_tensor* s) {
            ggml_tensor* dst = ggml_view_3d(ctx, s, s->ne[0], s->ne[1], n_seq_tokens, s->nb[1], s->nb[2],
                                            stage->row0 * s->nb[2]);
            ggml_tensor* src = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], 0);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, src, dst));
        };
        staged(k_conv, stage->k);
        staged(v_conv, stage->v);
        staged(decay_gate, stage->g);
        staged(beta, stage->beta);
    }

    // ggml_gated_delta_net_ext: fused gated-delta-rule forward pass.
    // Returns a tensor that packs both the per-token output AND the final state:
    //   output:    [head_v_dim, num_v_heads, n_seq_tokens, n_seqs]   (first part)
    //   new_state: [head_v_dim, head_k_dim,  num_v_heads,  n_seqs]  (second part)
    //
    // With `replay` the op runs the pending words first and new_state is the state
    // after THEM (keep), not after this pass; null arguments turn that off.
    ggml_tensor* result = ggml_gated_delta_net_ext(ctx,
        q_conv, k_conv, v_conv, decay_gate, beta, S,
        replay ? replay->k : nullptr, replay ? replay->v : nullptr, replay ? replay->gb : nullptr,
        replay ? replay->n_rep : nullptr, /*keep=*/replay != nullptr);
    dn_set_name(gf, result, "dn_gdn_result", il);

    // Extract per-token output view
    ggml_tensor* output = ggml_view_4d(ctx, result,
        head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
        ggml_row_size(result->type, head_v_dim),
        ggml_row_size(result->type, head_v_dim * num_v_heads),
        ggml_row_size(result->type, head_v_dim * num_v_heads * n_seq_tokens),
        0);
    dn_set_name(gf, output, "dn_delta_out", il);

    // Extract and write back the new recurrent state
    ggml_tensor* new_state = ggml_view_4d(ctx, result,
        head_v_dim, head_k_dim, num_v_heads, n_seqs,
        ggml_row_size(result->type, head_v_dim),
        ggml_row_size(result->type, head_v_dim * head_k_dim),
        ggml_row_size(result->type, head_v_dim * head_k_dim * num_v_heads),
        ggml_row_size(result->type,
            static_cast<int64_t>(head_v_dim) * num_v_heads * n_seq_tokens * n_seqs));

    ggml_tensor* rec_dst = ggml_view_1d(ctx, rec_all,
        rec_slot_floats, static_cast<size_t>(slot_idx) * rec_all->nb[1]);
    // The copy's source is the plain view of the gdn result (not a reshape of
    // it): that is the shape the Metal backend fuses into GATED_DELTA_NET, so
    // the kernel writes the cache directly and the scratch copy per layer is
    // gone. On other backends it is the same copy of the same floats.
    if (!stage) ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state, rec_dst));

    // ── 7. Gated RMSNorm ─────────────────────────────────────────────────────

    // output is [head_v_dim, num_v_heads, n_seq_tokens, n_seqs].
    // Normalize each head_v_dim vector independently (per-head, not d_inner-wide).
    // w_norm is [head_v_dim]; ggml broadcasts it over all heads and tokens.
    // PR 4.2.A: rms_norm + mul(w_norm) + silu(z) + mul fused into a single
    // dispatch via ggml_deltanet_post_state (qinf downstream patch). See
    // patches/0002 (CPU) and patches/0003 (Metal). The Metal supports_op
    // gate routes back to the CPU forward if any precondition fails.
    ggml_tensor* z_4d  = ggml_reshape_4d(ctx, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor* gated = nullptr;
    if (out_gate == DeltaNetOutGate::Silu) {
        gated = ggml_deltanet_post_state(ctx, output, z_4d, w_norm, rms_norm_eps);
    } else if (shape.fused_gates) {
        // Qwen4: the same norm with a sigmoid gate, as one op.
        gated = ggml_deltanet_post_state_sigmoid(ctx, output, z_4d, w_norm, rms_norm_eps);
    } else {
        // Qwen4 as plain ops: a pass that reads intermediates, or a test.
        ggml_tensor* normed = ggml_mul(ctx, ggml_rms_norm(ctx, output, rms_norm_eps), w_norm);
        gated = ggml_mul(ctx, normed, ggml_sigmoid(ctx, z_4d));
    }
    dn_set_name(gf, gated, "dn_gated", il);

    if (replay) {   // behind the recurrence that read the pending words, beside the norm
        put(k_conv, replay->k, 0);
        put(v_conv, replay->v, 0);
        put(decay_gate, replay->gb, 0);
    }

    // ── 8. Output projection ─────────────────────────────────────────────────

    ggml_tensor* flat = ggml_reshape_3d(ctx, gated,
        static_cast<int64_t>(head_v_dim) * num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor* out_proj = ggml_mul_mat(ctx, w_out, flat);
    dn_set_name(gf, out_proj, "dn_output", il);
    if (replay) put(beta, replay->gb, replay->max_tokens);
    out_proj = ggml_reshape_2d(ctx, out_proj, n_embd, n_seq_tokens * n_seqs);

    return out_proj;
}

// ── Commit of a deferred write ────────────────────────────────────────────────

// The state after the words in k / v / g / beta ([.., .., keep]).
static void commit_recurrence(ggml_context* ctx, ggml_cgraph* gf, DeltaNetState* dn_state, uint32_t dn_idx, uint32_t slot_idx,
                              ggml_tensor* k, ggml_tensor* v, ggml_tensor* g, ggml_tensor* beta)
{
    const int64_t head_v = v->ne[0], head_k = k->ne[0], n_v = v->ne[1], keep = v->ne[2];
    ggml_tensor* rec_all = dn_state->recurrent_tensor(dn_idx);
    const int64_t rec_floats = static_cast<int64_t>(dn_state->rec_slot_floats());
    ggml_tensor* rec_view = ggml_view_1d(ctx, rec_all, rec_floats, static_cast<size_t>(slot_idx) * rec_all->nb[1]);
    ggml_tensor* S = ggml_reshape_4d(ctx, rec_view, head_v, head_k, n_v, 1);

    // q only shapes the attention output, which is discarded; k has its shape.
    ggml_tensor* result = ggml_gated_delta_net_ext(ctx, k, k, v, g, beta, S,
                                                   nullptr, nullptr, nullptr, nullptr, /*keep=*/false);
    ggml_tensor* new_state = ggml_view_4d(ctx, result, head_v, head_k, n_v, 1,
        ggml_row_size(result->type, head_v),
        ggml_row_size(result->type, head_v * head_k),
        ggml_row_size(result->type, head_v * head_k * n_v),
        ggml_row_size(result->type, head_v * n_v * keep));
    ggml_tensor* rec_dst = ggml_view_1d(ctx, rec_all, rec_floats, static_cast<size_t>(slot_idx) * rec_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state, rec_dst));
}

void build_deltanet_commit(
    ggml_context* ctx, ggml_cgraph* gf, DeltaNetState* dn_state,
    uint32_t dn_idx, uint32_t slot_idx, uint32_t n_staged, uint32_t keep,
    uint32_t group, uint32_t row0)
{
    const DeltaNetStage st = dn_state->stage(dn_idx, group, row0);
    if (n_staged == 0 || n_staged > st.max_tokens || keep == 0 || keep > n_staged)
        throw std::runtime_error(
            "build_deltanet_commit: slot \"keep\" expected 1.." + std::to_string(n_staged) + " (staged, max " +
            std::to_string(st.max_tokens) + "), actual " + std::to_string(keep) +
            " (layer " + std::to_string(dn_idx) + ")");

    const int64_t hist   = static_cast<int64_t>(dn_state->conv_kernel()) - 1;
    const int64_t cc     = static_cast<int64_t>(dn_state->conv_slot_floats()) / hist;

    auto first = [&](ggml_tensor* t) {
        return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], keep, 1, t->nb[1], t->nb[2], t->nb[2] * keep,
                            static_cast<size_t>(st.row0) * t->nb[2]);
    };
    commit_recurrence(ctx, gf, dn_state, dn_idx, slot_idx, first(st.k), first(st.v), first(st.g), first(st.beta));

    // Conv window: columns [keep, keep + hist) of history ‖ new. Time is dim 0
    // and the verify pass wrote rows of hist + n_staged.
    ggml_tensor* conv_all = dn_state->conv_tensor(dn_idx);
    ggml_tensor* window = ggml_view_2d(ctx, st.conv, hist, cc,
        static_cast<size_t>(hist + n_staged) * ggml_element_size(st.conv),
        (st.conv0 + keep) * ggml_element_size(st.conv));
    ggml_tensor* conv_dst = ggml_view_2d(ctx, conv_all, hist, cc, hist * ggml_element_size(conv_all),
                                         static_cast<size_t>(slot_idx) * conv_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, window), conv_dst));
}

void build_deltanet_replay_commit(
    ggml_context* ctx, ggml_cgraph* gf, DeltaNetState* dn_state,
    uint32_t dn_idx, uint32_t slot_idx, uint32_t keep)
{
    const DeltaNetReplay r = dn_state->replay(dn_idx);
    if (keep == 0 || keep > r.max_tokens)
        throw std::runtime_error(
            "build_deltanet_replay_commit: slot \"keep\" expected 1.." + std::to_string(r.max_tokens) +
            ", actual " + std::to_string(keep) + " (layer " + std::to_string(dn_idx) + ")");
    auto rows = [&](ggml_tensor* t, int64_t from) {
        return ggml_view_4d(ctx, t, t->ne[0], t->ne[1], keep, 1, t->nb[1], t->nb[2], t->nb[2] * keep, from * t->nb[2]);
    };
    commit_recurrence(ctx, gf, dn_state, dn_idx, slot_idx, rows(r.k, 0), rows(r.v, 0), rows(r.gb, 0), rows(r.gb, r.max_tokens));

    // The state's conv row has time first, the replay columns have it last.
    const int64_t hist = static_cast<int64_t>(dn_state->conv_kernel()) - 1, cc = r.conv->ne[0];
    ggml_tensor* window = ggml_view_2d(ctx, r.conv, cc, hist, r.conv->nb[1], keep * r.conv->nb[1]);
    ggml_tensor* conv_all = dn_state->conv_tensor(dn_idx);
    ggml_tensor* conv_dst = ggml_view_2d(ctx, conv_all, hist, cc, hist * ggml_element_size(conv_all),
                                         static_cast<size_t>(slot_idx) * conv_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_cont(ctx, ggml_transpose(ctx, window)), conv_dst));
}

// ── DeltaNetLayer class ───────────────────────────────────────────────────────

DeltaNetLayer::DeltaNetLayer(
    ggml_tensor*   w_qkv,
    ggml_tensor*   w_gate,
    ggml_tensor*   w_beta,
    ggml_tensor*   w_a,
    ggml_tensor*   w_dt_bias,
    ggml_tensor*   w_a_log,
    ggml_tensor*   w_conv,
    ggml_tensor*   w_norm,
    ggml_tensor*   w_out,
    DeltaNetState* dn_state,
    const Hparams& hp,
    const DeltaNetShape& shape)
    : w_qkv_(w_qkv), w_gate_(w_gate), w_beta_(w_beta), w_a_(w_a)
    , w_dt_bias_(w_dt_bias), w_a_log_(w_a_log)
    , w_conv_(w_conv), w_norm_(w_norm), w_out_(w_out)
    , shape_(shape), dn_state_(dn_state), hp_(hp)
{}

ggml_tensor* DeltaNetLayer::build(
    ggml_context*      ctx,
    ggml_cgraph*       gf,
    ggml_tensor*       input,
    uint32_t           dn_idx,
    Phase              phase,
    const PrefillArgs& prefill_args,
    const DecodeArgs*  decode_args)
{
    if (phase == Phase::Prefill) {
        return build_prefill(ctx, gf, input, dn_idx, prefill_args);
    } else {
        if (!decode_args) {
            throw std::runtime_error(
                "DeltaNetLayer::build: decode_args must be non-null for Phase::Decode");
        }
        return build_decode(ctx, gf, input, dn_idx, *decode_args);
    }
}

ggml_tensor* DeltaNetLayer::build_prefill(
    ggml_context*      ctx,
    ggml_cgraph*       gf,
    ggml_tensor*       input,
    uint32_t           dn_idx,
    const PrefillArgs& args)
{
    // Derive n_embd from input shape
    const int n_embd = static_cast<int>(input->ne[0]);

    return build_deltanet_layer(
        ctx, gf, input, dn_state_, dn_idx, args.slot_idx, args.n_tokens,
        w_qkv_, w_gate_, w_beta_, w_a_, w_dt_bias_, w_a_log_,
        w_conv_, w_norm_, w_out_,
        n_embd, hp_.d_inner,
        hp_.head_k_dim, hp_.num_k_heads, hp_.num_v_heads, hp_.head_v_dim,
        hp_.conv_channels, hp_.conv_kernel, hp_.rms_norm_eps,
        static_cast<int>(dn_idx), hp_.out_gate, shape_);
}

ggml_tensor* DeltaNetLayer::build_decode(
    ggml_context*     ctx,
    ggml_cgraph*      gf,
    ggml_tensor*      input,
    uint32_t          dn_idx,
    const DecodeArgs& args)
{
    // Decode: batch of single tokens, one per slot.
    // We process each slot individually to keep state writes correct, then
    // concatenate the outputs. For n_batch == 1 this reduces to one prefill call.
    const int n_embd  = static_cast<int>(input->ne[0]);
    const int n_batch = static_cast<int>(args.slots.size());

    if (n_batch == 0) {
        throw std::runtime_error("DeltaNetLayer::build_decode: slots must be non-empty");
    }

    if (n_batch == 1) {
        PrefillArgs pa;
        pa.n_tokens = 1;
        pa.slot_idx = args.slots[0];
        return build_prefill(ctx, gf, input, dn_idx, pa);
    }

    // Multi-slot decode: slice the batch input per slot, process independently,
    // then concatenate. Correct, but O(n_slots) dispatches rather than one
    // batched op. Deliberately left alone: the two fused DeltaNet kernels we DID
    // ship (patches/, ~+7% tok/s) targeted the per-token small-op launches that
    // dominate this layer, and batching this concat was never shown to clear the
    // agreed measurement bar. Optimize it only behind two signals — per-step
    // timing AND end-to-end tok/s (docs/phase4-investigation.md).
    std::vector<ggml_tensor*> slot_outs;
    slot_outs.reserve(n_batch);

    for (int b = 0; b < n_batch; ++b) {
        // input[:, b] — one token for slot b
        ggml_tensor* token_in = ggml_view_2d(ctx, input,
            n_embd, 1,
            input->nb[1],
            static_cast<size_t>(b) * input->nb[1]);

        PrefillArgs pa;
        pa.n_tokens = 1;
        pa.slot_idx = args.slots[b];
        ggml_tensor* out_b = build_prefill(ctx, gf, token_in, dn_idx, pa);
        slot_outs.push_back(out_b);
    }

    // Concatenate along token dimension
    ggml_tensor* combined = slot_outs[0];
    for (int b = 1; b < n_batch; ++b) {
        combined = ggml_concat(ctx, combined, slot_outs[b], 1);
    }
    return combined;
}
