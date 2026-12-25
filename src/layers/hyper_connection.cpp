#include "hyper_connection.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

void name_hc(ggml_tensor* t, const char* base, int il) {
    char buf[64];
    if (il >= 0) snprintf(buf, sizeof(buf), "%s.%d", base, il);
    else         snprintf(buf, sizeof(buf), "%s.head", base);
    ggml_set_name(t, buf);
}

void require_shape(const char* slot, ggml_tensor* t, int64_t ne0, int64_t ne1, int il) {
    if (!t)
        throw std::runtime_error(std::string("build_hc_mix: slot \"") + slot +
                                 "\" expected a tensor, actual null (layer " + std::to_string(il) + ")");
    if (t->ne[0] != ne0 || t->ne[1] != ne1)
        throw std::runtime_error(std::string("build_hc_mix: slot \"") + slot + "\" expected [" +
                                 std::to_string(ne0) + ", " + std::to_string(ne1) + "], actual [" +
                                 std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) +
                                 "] (layer " + std::to_string(il) + ")");
}

}  // namespace

bool hc_one_trip_supported(ggml_backend_t backend, const HcWeights& w, int64_t n_embd, int64_t hc)
{
    if (!backend || !w.down_inject || !w.up || !w.norm) return false;
    constexpr int64_t kTokens = 2;
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, n_embd, hc, kTokens);
    ggml_tensor* norm = ggml_new_tensor_2d(ctx, w.norm->type, n_embd, hc);
    ggml_tensor* mix  = ggml_hc_mix(ctx, x, norm, w.down_inject, w.up, 1.0f, 0.0f);
    ggml_tensor* out  = ggml_dsv4_hc_post(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, kTokens), x,
                                          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, kTokens), nullptr);
    const bool ok = ggml_backend_supports_op(backend, mix) && ggml_backend_supports_op(backend, out);
    ggml_free(ctx);
    return ok;
}

HcMix build_hc_mix(ggml_context* ctx, ggml_tensor* x, const HcWeights& w,
                   float rms_eps, int il, bool one_trip)
{
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];
    const int64_t hc_dim = n_embd * hc;

    require_shape("norm", w.norm, n_embd, hc, il);
    require_shape("up", w.up, w.up ? w.up->ne[0] : 0, hc_dim, il);
    const int64_t lr = w.up->ne[0];

    if (one_trip) {
        require_shape("down_inject", w.down_inject, hc_dim, lr + hc, il);
        ggml_tensor* out = ggml_hc_mix(ctx, x, w.norm, w.down_inject, w.up, 1.0f / static_cast<float>(hc), rms_eps);
        ggml_tensor* mixed  = ggml_view_2d(ctx, out, n_embd, nt, ggml_row_size(out->type, n_embd), 0);
        ggml_tensor* inject = ggml_view_2d(ctx, out, hc, nt, ggml_row_size(out->type, hc), ggml_row_size(out->type, n_embd * nt));
        name_hc(mixed, "hc_mixed", il);
        name_hc(inject, "hc_inject", il);
        return HcMix{mixed, inject};
    }
    if (x->type != GGML_TYPE_F32)
        throw std::runtime_error(std::string("build_hc_mix: slot \"x\" expected f32 without one_trip, actual ") +
                                 ggml_type_name(x->type) + " (layer " + std::to_string(il) + ")");

    // Grouped RMSNorm: one reduction per stream, then the [n_embd, hc] gamma.
    ggml_tensor* xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, rms_eps), w.norm);
    ggml_tensor* xn_flat = ggml_reshape_2d(ctx, xn, hc_dim, nt);
    name_hc(xn_flat, "hc_norm", il);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    ggml_tensor* lo     = nullptr;
    ggml_tensor* inject = nullptr;
    if (w.down_inject) {
        require_shape("down_inject", w.down_inject, hc_dim, lr + hc, il);
        // One matmul for both: rows [0, lr) are W_down, rows [lr, lr+hc) W_inject.
        ggml_tensor* both = ggml_scale(ctx, ggml_mul_mat(ctx, w.down_inject, xn_flat), inv_hc);
        lo     = ggml_view_2d(ctx, both, lr, nt, both->nb[1], 0);
        inject = ggml_view_2d(ctx, both, hc, nt, both->nb[1], ggml_row_size(both->type, lr));
    } else {
        require_shape("down", w.down, hc_dim, lr, il);
        lo = ggml_scale(ctx, ggml_mul_mat(ctx, w.down, xn_flat), inv_hc);
        if (w.inject) {
            require_shape("inject", w.inject, hc_dim, hc, il);
            inject = ggml_scale(ctx, ggml_mul_mat(ctx, w.inject, xn_flat), inv_hc);
        }
    }
    lo = ggml_silu(ctx, lo);
    ggml_tensor* gate = ggml_mul_mat(ctx, w.up, lo);          // [hc_dim, T]
    name_hc(gate, "hc_gate", il);

    // mean over streams of xn * sigmoid(gate), fused.
    ggml_tensor* mixed = ggml_dsv4_hc_pre_gated(ctx,
        ggml_reshape_3d(ctx, xn_flat, n_embd, hc, nt),
        ggml_reshape_3d(ctx, gate,    n_embd, hc, nt), inv_hc);
    name_hc(mixed, "hc_mixed", il);
    if (inject) name_hc(inject, "hc_inject", il);

    return HcMix{mixed, inject};
}

ggml_tensor* build_hc_combine(ggml_context* ctx, ggml_tensor* residual,
                              ggml_tensor* block_out, ggml_tensor* inject, int il)
{
    if (!inject)
        throw std::runtime_error("build_hc_combine: slot \"inject\" expected a tensor, actual null "
                                 "(a head mixer has no scatter) (layer " + std::to_string(il) + ")");
    if (block_out->ne[0] != residual->ne[0] || inject->ne[0] != residual->ne[1])
        throw std::runtime_error("build_hc_combine: block_out/inject expected [" +
                                 std::to_string(residual->ne[0]) + ", T] / [" + std::to_string(residual->ne[1]) +
                                 ", T], actual [" + std::to_string(block_out->ne[0]) + ", T] / [" +
                                 std::to_string(inject->ne[0]) + ", T] (layer " + std::to_string(il) + ")");
    // 2·sigmoid centres the scatter weights on 1.
    ggml_tensor* post = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
    // comb == NULL: identity — every stream adds the same block output, scaled by its own weight.
    ggml_tensor* out = ggml_dsv4_hc_post(ctx, block_out, residual, post, nullptr);
    name_hc(out, "hc_combine", il);
    return out;
}

ggml_tensor* build_hc_expand(ggml_context* ctx, ggml_tensor* embd, int64_t hc)
{
    const int64_t n_embd = embd->ne[0];
    const int64_t nt     = embd->ne[1];
    ggml_tensor* out = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, embd, n_embd, 1, nt), n_embd, hc, nt, 1);
    ggml_set_name(out, "hc_init");
    return out;
}
