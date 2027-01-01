#pragma once
// attention.h — attention graph-building for one transformer layer.
//
// Responsibility: construct the KV-cache-backed attention subgraph for one
//   transformer layer.
// Public surface — the free functions, which are what every recipe actually
// calls. They sit at TWO DIFFERENT ALTITUDES, and the names hide it:
//
//   ATTENTION CORE — caller has already projected; pass Q/K/V in.
//     build_attn_mha          — Q@K^T → softmax → @V (GQA-aware)
//     build_attention         — prefill: cache write + full-history MHA
//     build_batched_attention — decode: per-slot scatter + gather MHA
//   WHOLE ATTENTION LAYER — caller passes the normed residual and the weights;
//   projections, Q/K norms, RoPE and the output projection happen inside.
//     build_gated_attention          — prefill (Qwen 3.5/3.6)
//     build_gated_batched_attention  — decode   (Qwen 3.5/3.6)
//
// So `build_attention` and `build_gated_attention` differ by far more than the
// adjective suggests: one is a kernel, the other is a layer. Resolving that is a
// deliberate redesign, not a rename — see architecture.md §12.
//
// There was also a `class AttentionLayer` here, described as "canonical going
// forward". It never became canonical: nothing outside its own unit test ever
// called it, and its project_qkv duplicated the projection logic recipes do
// inline, so the two could drift. Deleted 2026-08-29. The free functions above
// are the interface.
// State owned: none — KV cache and weight tensors are passed in by the caller.
// Invariants: all tensors are appended to the caller's ggml_cgraph;
//   no ggml_context is created inside this module.
// Reference: Qwen3ForwardPass::_build_attention_layer and
//   ForwardPassBase::build_attn_mha in src/models/forward_pass_base.cpp.
// Unit test: tests/unit/test_attention.cpp

#include "layer.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdint>
#include <vector>

class simple_kv_cache;
struct ggml_context;
struct ggml_cgraph;

// Logit soft-capping op (final logits of Gemma 4): cap * tanh(x / cap).
// When cap == 0 the caller should skip the call; this function never returns
// the input unchanged — it always applies the op regardless of cap value.
// Used on raw attention scores (before scaled softmax) and on final logits.
ggml_tensor* build_softcap(
    ggml_context* ctx,
    ggml_tensor*  x,
    float         cap);

// Pruned RoPE: rotate the first n_rot dims, optionally with frequency factors.
//
// Applies NEOX-style RoPE rotation to only the first n_rot dimensions of each
// head; the remaining (head_dim - n_rot) dimensions pass through unchanged.
// When n_rot == head_dim this is bit-identical to standard full-head RoPE.
//
// x:           [head_dim, n_head, n_tokens] (or [head_dim, n_kv, n_tokens])
// inp_pos:     [n_tokens] I32 token-position indices.
// n_rot:       number of leading head dimensions to rotate (1 ≤ n_rot ≤ head_dim).
// context_len: original training context length (RoPE extension parameter).
// freq_base:   RoPE frequency base.
//
// freq_factors: optional [n_rot / 2] F32 divisor per rotated pair (ggml's
//              rope freq_factors: theta_i = pos * base^(-2i/n_rot) / f_i).
//              Gemma 4's global layers carry it as "rope_freqs.weight": 1 for
//              the first 64 pairs, 1e30 (no rotation) for the rest. That is
//              proportional RoPE: the rotated pairs keep the frequencies of a
//              full 512-dim head. It is NOT n_rot = 128, which would pair and
//              space the dims differently. Null = all factors 1.
//
// The implementation delegates to ggml_rope_ext with NEOX type; the trailing
// (head_dim - n_rot) elements are left untouched by the kernel.
ggml_tensor* build_rope_pruned(
    ggml_context* ctx,
    ggml_tensor*  x,
    ggml_tensor*  inp_pos,
    int           n_rot,
    int           context_len,
    float         freq_base,
    ggml_tensor*  freq_factors = nullptr);

// Core MHA kernel: Q@K^T → [optional softcap] → softmax(scale, mask) → @V.
// Handles GQA, head permutation, stream splitting, and contiguous recombination.
// softcap: attention logit soft-capping value (0.0 = off — every recipe today,
//   produces bit-identical output). When > 0: cap * tanh(x/cap) is applied to
//   the raw QK product before the scaled softmax.
// Extracted from ForwardPassBase::build_attn_mha — identical logic.
ggml_tensor* build_attn_mha(
    ggml_context* ctx,
    ggml_cgraph* gf,
    ggml_tensor* q,
    ggml_tensor* k,
    ggml_tensor* v,
    ggml_tensor* kq_mask,
    ggml_tensor* sinks,
    float        kq_scale,
    uint32_t     pos,
    int          il,
    float        softcap = 0.0f,
    bool         use_flash = false);

// Prefill / single-slot attention.
// Writes K/V to the cache at the current slot position, reads the full
// cached sequence, builds a per-layer causal mask, then runs MHA.
//
// head_dim_k: K per-head dimension (used for both K-cache view dimensions).
// head_dim_v: V per-head dimension.  For almost all models head_dim_k ==
//   head_dim_v; they are kept separate to support future asymmetric cases.
// n_head_kv: number of KV heads (GQA).
// softcap: forwarded to build_attn_mha (0.0 = off).
//
// Extracted from Qwen3ForwardPass::_build_attention_layer — identical logic.
ggml_tensor* build_attention(
    ggml_context*     ctx,
    ggml_cgraph*      gf,
    simple_kv_cache*  kv_cache,
    ggml_tensor*      q,
    ggml_tensor*      k,
    ggml_tensor*      v,
    int               layer_idx,
    float             kq_scale,
    uint32_t          n_tokens,
    uint32_t          slot_idx,
    int               il,
    int               head_dim_k,
    int               head_dim_v,
    int               n_head_kv,
    float             softcap = 0.0f,
    bool              use_flash = false,
    // Optional recipe-owned mask, [pos + n_tokens, n_tokens], F32 — or F16
    // when use_flash. Null ⇒ this layer builds "kq_mask.{il}". Per-layer masks
    // are graph leafs, which the allocator keeps all live at once, so a recipe
    // shares one per distinct mask pattern (same as build_gated_attention).
    ggml_tensor*      shared_mask = nullptr);

// Prefill / single-slot attention by a rule instead of a mask (ggml_causal_attn, patches/0021): the
// token of row r reads the rows up to r, with a window only the last `window` of them. The numbers of
// build_attention with that mask, up to rounding, and no mask: at 64 K a chunk of 2,048 tokens has a
// gigabyte of them. Made for many query heads per K/V head, which read their rows together.
// q: [d, n_head, n_tokens]; k, v: [d, n_head_kv, n_tokens]. Result [d * n_head, n_tokens].
ggml_tensor* build_causal_attention(
    ggml_context*     ctx,
    ggml_cgraph*      gf,
    simple_kv_cache*  kv_cache,
    ggml_tensor*      q,
    ggml_tensor*      k,
    ggml_tensor*      v,
    float             kq_scale,
    uint32_t          window,      // 0 = sees everything before it
    int               layer_idx,   // the layer in kv_cache
    uint32_t          slot_idx,
    int               il,          // for names
    // Tokens that are alternatives to each other (patches/0024), null = a row: bit s of branches[t]
    // set = token t reads the row of token s of this pass, its own and its ancestors'. At most 16 tokens.
    const uint16_t*   branches = nullptr);

// Can `backend` run it? On Metal: GPUs with matrix units (M5 on), heads of 128, F16 rows, at least
// kCausalAttentionMinRows of them. A slot that holds fewer after the pass takes build_attention.
bool causal_attention_supported(ggml_backend_t backend, int head_dim, int n_head, int n_head_kv, ggml_type kv_type);
constexpr uint32_t kCausalAttentionMinRows = GGML_CAUSAL_ATTN_MIN_ROWS;

// Encoder attention: one pass over a whole sequence, no KV cache.
// Q/K/V come straight from this pass's projections. The mask is the CALLER's:
// [n_tokens, n_tokens], F32 — or F16 when use_flash (ggml_flash_attn_ext
// requires it; build_attn_mha refuses otherwise). A recipe builds one mask per
// distinct pattern and shares it across layers, rather than one per layer
// (24 identical [n, n] masks at 10K tokens would be ~9.6 GB). Same core as
// build_attention (build_attn_mha) minus the cache write and read. Added
// 2026-10-07 for EmbeddingGemma-2, the first recipe without a KV cache.
//
// k, v: [head_dim, n_head_kv, n_tokens] (the projections, reshaped).
ggml_tensor* build_uncached_attention(
    ggml_context* ctx,
    ggml_cgraph*  gf,
    ggml_tensor*  q,
    ggml_tensor*  k,
    ggml_tensor*  v,
    ggml_tensor*  kq_mask,
    float         kq_scale,
    int           il,
    float         softcap = 0.0f,
    bool          use_flash = false);

// Decode / batched multi-slot attention.
// Scatters K/V into each slot, gathers the full KV history via indices,
// applies a shared causal mask, then runs MHA.
// Reads n_embd_head and n_head_kv from k->ne[0]/ne[1].
// Extracted from Qwen3ForwardPass::_build_batched_attention_layer — identical logic.
//
// kv_write_indices (nullable): I64 [n_batch] graph input carrying the KV
//   write destination rows (slot * n_ctx_max + pos). Non-null ⇒ the K/V write
//   is one ggml_set_rows per cache (write position is a run-time VALUE — the
//   persistent-decode-graph write path, docs/plan-persistent-decode-graph.md
//   §2.1). Null ⇒ the legacy per-slot ggml_cpy at a build-time-baked offset,
//   byte-identical to the pre-P1 path.
ggml_tensor* build_batched_attention(
    ggml_context*                   ctx,
    ggml_cgraph*                    gf,
    simple_kv_cache*                kv_cache,
    ggml_tensor*                    q,
    ggml_tensor*                    k,
    ggml_tensor*                    v,
    int                             layer_idx,
    float                           kq_scale,
    const std::vector<uint32_t>&    slots,
    const std::vector<int32_t>&     positions,
    ggml_tensor*                    kq_mask,
    ggml_tensor*                    gather_indices,
    int                             il,
    float                           softcap = 0.0f,
    ggml_tensor*                    kv_write_indices = nullptr,
    // Opt-in flash attention (--flash-attn). Not byte-identical, and kq_soft
    // never exists on this path — see build_attn_mha.
    bool                            use_flash = false);

// ── M-RoPE section widths ────────────────────────────────────────────────────
// P2 of docs/plan-qwen35-vision-impl.md. `<arch>.rope.dimension_sections`
// splits the rotated dimensions into four sections, each reading its own
// position component. When active, RoPE is ggml_rope_multi instead of
// ggml_rope_ext and `inp_pos` carries 4 components per token (component-major
// — see MRopePositionsInput).
//
// This is a PARAMETER on RoPE, not a separate attention variant: the rotation
// layout is identical (ggml uses the same rotate_pairs(n_dims, n_dims/2) for
// MROPE as for NEOX), only the per-dimension theta source differs. With all
// four components equal — every text-only step — the two are numerically the
// same operation.
struct MRopeSections {
    // Widths summing to n_rot/2. Qwen 3.5-family GGUFs all declare
    // [11, 11, 10, 0] against rope.dimension_count 64.
    int32_t widths[4] = {0, 0, 0, 0};

    // False ⇒ the recipe uses plain NEOX RoPE and a 1-component inp_pos.
    // Absence of the GGUF key is a legitimate, well-defined state (a text-only
    // checkpoint), not a missing required input — so it is a flag, not a throw.
    bool active = false;

    // Which dimensions read which component: interleaved (ggml IMROPE — t h w
    // t h w … across the rotated pairs) or in contiguous blocks (MROPE — all t,
    // then all h, then all w). The GGUF does not say; the recipe does. The
    // Qwen 3.5 family is interleaved (llama.cpp: qwen35 / qwen35moe → IMROPE).
    // Text cannot tell the two apart (all components equal); an image can — in
    // blocks, the row and column positions rotate the wrong dimensions and the
    // model loses the page's layout while still seeing its content
    // (docs/note-verdict-img-ground.md).
    bool interleaved = false;

    // Build from a GGUF `rope.dimension_sections` array, validating what ggml
    // and the rotation maths actually require. Shared by every recipe that
    // reads the key so the checks cannot drift between them.
    //
    // Fail-loud on a PRESENT but malformed key — that is a real contradiction
    // in the file, unlike simple absence. `key` names the slot in the message,
    // `n_rot` is the recipe's effective rotated width.
    //   - exactly 4 widths
    //   - widths sum to n_rot/2 (each rotated pair belongs to exactly one
    //     section; a short sum makes ggml's `sector % sect_dims` wrap and
    //     silently rotate against the wrong component)
    //   - at least one of the first three is > 0 (ggml asserts this)
    static MRopeSections from_widths(const std::vector<int32_t>& widths,
                                     const char* key,
                                     int n_rot);
};

// The RoPE of the gated (Qwen 3.5-family) attention: NEOX, or M-RoPE
// (ggml_rope_multi) when `mrope` is active. Public so Qwen4's QSA indexer
// rotates its keys/queries exactly as the attention does (layers/qsa).
ggml_tensor* build_rope_gated(
    ggml_context*        ctx,
    ggml_tensor*         x,
    ggml_tensor*         inp_pos,
    int                  n_rot,
    int                  context_length,
    float                freq_base,
    const MRopeSections& mrope);

// ── Gated attention variants (Qwen3.5, Qwen3.6) ─────────────────────────────
// These models use a joint Q+Gate projection, Q/K RMS norms, partial RoPE, and
// sigmoid gating after the attention output. They differ structurally from the
// Qwen2/3 attention above, so they live as separate free functions.

// Prefill / single-slot gated attention.
// Takes raw normed input cur; performs Q/K/V projections, Q/K norms, partial
// RoPE, KV cache write + full-history MHA, then sigmoid gating + output proj.
ggml_tensor* build_gated_attention(
    ggml_context*    ctx,
    ggml_cgraph*     gf,
    simple_kv_cache* kv_cache,
    ggml_tensor*     cur,          // normed input [n_embd, n_tokens]
    ggml_tensor*     inp_pos,      // [n_tokens]
    int              kv_cache_layer,
    uint32_t         n_tokens,
    uint32_t         slot_idx,
    int              il,
    ggml_tensor*     w_q,          // attn_q_weight (joint Q+Gate)
    ggml_tensor*     w_q_norm,     // attn_q_norm_weight
    ggml_tensor*     w_k,          // attn_k_weight
    ggml_tensor*     w_k_norm,     // attn_k_norm_weight
    ggml_tensor*     w_v,          // attn_v_weight
    ggml_tensor*     w_out,        // attn_output_weight
    int              n_embd_head,
    int              n_head,
    int              n_head_kv,
    int              n_rot,
    float            freq_base,
    int              context_length,
    float            rms_norm_eps,
    // Default-inactive so existing call sites keep NEOX behaviour verbatim.
    const MRopeSections& mrope = MRopeSections{},
    bool                 use_flash = false,
    // One prefill mask shared by every attention layer of the graph,
    // [pos + n_tokens, n_tokens], owned and filled by the caller (F16 when
    // use_flash, else F32). Null (default) ⇒ this layer creates its own
    // "kq_mask.{il}". Per-layer masks are graph leafs, which the allocator
    // keeps live together: 4 bytes x n_kv x n_tokens x n_layers.
    ggml_tensor*         shared_mask = nullptr);

// Decode / batched multi-slot gated attention.
// Same gated projections/norms/gating as above, but operates on a batch of
// slots with pre-built kq_mask and gather_indices.
// kv_write_indices: same contract as build_batched_attention above (nullable;
//   non-null ⇒ set_rows write, null ⇒ legacy baked-offset cpy write).
ggml_tensor* build_gated_batched_attention(
    ggml_context*                   ctx,
    ggml_cgraph*                    gf,
    simple_kv_cache*                kv_cache,
    ggml_tensor*                    cur,           // normed input [n_embd, n_batch]
    ggml_tensor*                    inp_pos,       // [n_batch]
    ggml_tensor*                    kq_mask,       // [n_kv_len, 1, 1, n_batch]
    ggml_tensor*                    gather_indices,// [n_batch * n_kv_len]
    int                             kv_cache_layer,
    const std::vector<uint32_t>&    slots,
    const std::vector<int32_t>&     positions,
    int                             il,
    ggml_tensor*                    w_q,
    ggml_tensor*                    w_q_norm,
    ggml_tensor*                    w_k,
    ggml_tensor*                    w_k_norm,
    ggml_tensor*                    w_v,
    ggml_tensor*                    w_out,
    int                             n_embd_head,
    int                             n_head,
    int                             n_head_kv,
    int                             n_rot,
    float                           freq_base,
    int                             context_length,
    float                           rms_norm_eps,
    ggml_tensor*                    kv_write_indices = nullptr,
    const MRopeSections&            mrope = MRopeSections{},
    bool                            use_flash = false);
