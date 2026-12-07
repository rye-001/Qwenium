#pragma once
// hyper_connection.h — hyper-connections: a residual stream of `hc` parallel
// copies, mixed down before each block and scattered back after it.
//
// Responsibility: the two graph pieces around a block (Qwen4 / qwen4exp, D2
//   2026-12-05). The residual is [n_embd, hc, T]. Before a block:
//
//     xn     = rms_norm_per_stream(x) * w_norm            [n_embd, hc, T]
//     lo     = silu(W_down · flat(xn) / hc)               [lr, T]
//     gate   = W_up · lo                                  [hc*n_embd, T]
//     mixed  = mean_streams(xn * sigmoid(gate))           [n_embd, T]   → the block
//     inject = W_inject · flat(xn) / hc                   [hc, T]
//
//   and after it: residual[:, s, t] += block_out[:, t] * 2·sigmoid(inject[s, t])
//   (2·sigmoid centres the weight on 1, so a zero injection is a plain add).
//   The pre-block mixer REPLACES the pre-norm; the final mixer (no inject)
//   replaces output_norm.
//
// Why a module of its own, not a knob on norm (CLAUDE.md "parameterize or
//   split"): it changes the residual's shape and signal flow — the block sees
//   a learned mix of four streams and writes back a learned split. No
//   existing module has a residual at all; the recipe owns it, and this is
//   what the recipe calls in place of `norm` + `add`.
//
// Weights: W_down and W_inject read the same input, so a converter may merge
//   them into one [hc*n_embd, lr + hc] matrix (`*_down_inject`): `down_inject`
//   set ⇒ one matmul whose first lr rows are W_down and last hc rows W_inject;
//   else `down` (+ `inject` when the mixer injects) are separate. The gammas
//   are stored folded to (1 + w) by the converter, so the norm is plain x·w.
//
// Reference: llama.cpp src/models/qwen4exp.cpp build_hc_mix / build_hc_combine
//   (b13015), which uses the same fused ops (ggml_dsv4_hc_pre_gated /
//   ggml_dsv4_hc_post, both with Metal kernels at our pin b12541).
// Unit test: tests/unit/test_hyper_connection.cpp

#include "ggml.h"

#include <cstdint>

struct HcWeights {
    ggml_tensor* norm        = nullptr;  // [n_embd, hc]          per-stream gamma (folded 1+w)
    ggml_tensor* down_inject = nullptr;  // [hc*n_embd, lr + hc]  merged, or null
    ggml_tensor* down        = nullptr;  // [hc*n_embd, lr]       when not merged
    ggml_tensor* inject      = nullptr;  // [hc*n_embd, hc]       when not merged; null for the head mixer
    ggml_tensor* up          = nullptr;  // [lr, hc*n_embd]
};

struct HcMix {
    ggml_tensor* mixed  = nullptr;  // [n_embd, T]  the block input
    ggml_tensor* inject = nullptr;  // [hc, T]      scatter logits; null when the mixer has none
};

// x: the residual [n_embd, hc, T]. `il` names nodes ("hc_mixed.<il>"); -1 = head.
// Fail-loud if the weights do not match x's shape.
HcMix build_hc_mix(ggml_context* ctx, ggml_tensor* x, const HcWeights& w,
                   float rms_eps, int il);

// residual [n_embd, hc, T] + block_out [n_embd, T] scattered by 2·sigmoid(inject [hc, T]).
ggml_tensor* build_hc_combine(ggml_context* ctx, ggml_tensor* residual,
                              ggml_tensor* block_out, ggml_tensor* inject, int il);

// The residual's start: hc identical copies of the embedding [n_embd, T].
ggml_tensor* build_hc_expand(ggml_context* ctx, ggml_tensor* embd, int64_t hc);
