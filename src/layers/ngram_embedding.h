#pragma once
// ngram_embedding.h — n-gram hash embedding injected into the residual
// (Qwen4 / qwen4exp layer 1, D4 2026-12-05).
//
// Responsibility: the graph half of Qwen4's n-gram memory. Each token's
//   current token and up to two predecessors are hashed (host side,
//   graph_inputs/ngram_rows_input) into 16 rows of a 160 M × 128 table; this
//   module gathers those rows and folds them into the hyper-connection
//   residual [n_embd, hc, T]:
//
//     emb    = concat_heads(table[rows])                       [16·128 = n_embd, T]
//     key    = norm_stream(W_key · emb) ; query = norm_stream(hidden)
//     s      = Σ_i key·query / sqrt(n_embd)                     [1, hc, T]
//     gated  = (W_value · emb) broadcast over streams · sigmoid(sign(s)·sqrt(|s|))
//     conv   = silu(depthwise_dilated_conv(norm_stream(gated)))  kernel 4, dilation 3
//     out    = hidden + gated + conv
//
//   llama.cpp calls this "PLE"; it is NOT Gemma's per-layer embedding
//   (layers/ple: one table row per token per layer, no hashing, no conv), so it
//   is a module of its own rather than a knob on that one.
//
// State: the conv is causal over (kernel−1)·dilation = 9 earlier tokens, so
//   each slot carries a [hc·n_embd, 9] history. The caller owns it (overwrite
//   semantics, like DeltaNet's conv row) and passes it in; the module returns
//   the new history for the caller to write back.
//
// The table is host-mapped (model_registry: register_host_mapped_tensors), so
//   the gather runs on the CPU and reads only the 16·T rows a step needs.
//
// Reference: llama.cpp src/models/qwen4exp.cpp build_inp_ple / build_ple (b13015).
// Unit test: tests/unit/test_ngram_embedding.cpp

#include "ggml.h"

#include <cstdint>

struct NgramWeights {
    ggml_tensor* table       = nullptr;  // [head_dim, n_rows]  per_layer_token_embd (host-mapped)
    float        table_scale = 0.0f;     // FP8 tables only; 0 = none
    ggml_tensor* key         = nullptr;  // [n_embd, hc·n_embd]  ple_key
    ggml_tensor* value       = nullptr;  // [n_embd, n_embd]     ple_value
    ggml_tensor* norm_key    = nullptr;  // [n_embd, hc]
    ggml_tensor* norm_query  = nullptr;  // [n_embd, hc]
    ggml_tensor* norm_conv   = nullptr;  // [n_embd, hc]
    ggml_tensor* conv        = nullptr;  // [kernel, 1, hc·n_embd]  depthwise conv weight
};

struct NgramShape {
    int64_t n_heads;      // hash heads per token (16)
    int64_t dilation;     // = ngram size (3)
    int64_t kernel;       // conv kernel (4)
    int64_t history() const { return (kernel - 1) * dilation; }
};

// rows: I32 [n_heads · T], head-major within each token (token t's heads are
// rows[t·n_heads .. t·n_heads + n_heads)). Returns [head_dim · n_heads, T].
ggml_tensor* build_ngram_gather(ggml_context* ctx, const NgramWeights& w,
                                ggml_tensor* rows, const NgramShape& sh, int64_t n_tokens);

// hidden: [n_embd, hc, T] with T = n_seq_tokens · n_seqs (sequence slowest).
// conv_state: [hc·n_embd, history, n_seqs], the previous tokens' normalised
// gated values. *new_state receives the [hc·n_embd, history, n_seqs] history
// after this step (a view of an intermediate; the caller copies it out).
// Returns the new residual [n_embd, hc, T].
ggml_tensor* build_ngram_inject(ggml_context* ctx, const NgramWeights& w,
                                ggml_tensor* emb, ggml_tensor* hidden,
                                ggml_tensor* conv_state, const NgramShape& sh,
                                int64_t n_seq_tokens, int64_t n_seqs,
                                float rms_eps, int il, ggml_tensor** new_state,
                                // Non-null: also receives the whole
                                // [hc·n_embd, history + n_seq_tokens, n_seqs]
                                // sequence the conv read (history, then the new
                                // columns) — a deferred write stores it.
                                ggml_tensor** history_and_new = nullptr);

// Commits a deferred n-gram history write: columns [keep, keep + history) of
// `staged` (the history_and_new of an n_staged-token, one-sequence pass, as
// F32 [hc·n_embd · (history + n_staged)] floats) into `dst` [hc·n_embd, history].
void build_ngram_history_commit(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* staged,
                                ggml_tensor* dst, const NgramShape& sh,
                                int64_t n_staged, int64_t keep);
