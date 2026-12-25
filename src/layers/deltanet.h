#pragma once
// deltanet.h — Gated DeltaNet layer graph-building: free functions + DeltaNetLayer class.
//
// Responsibility: construct the recurrent-state-backed DeltaNet subgraph for
//   one hybrid-model layer. Implements the Gated Delta Rule recurrence:
//   S = S * decay + k * beta * (v - S*k), with 1D causal conv on Q/K/V.
// Public surface (free function):
//     build_deltanet_layer — full pipeline: projections → conv → L2-norm →
//         ggml_gated_delta_net_ext → state write-back → gated RMSNorm → out-proj.
// Public surface (class):
//     build_deltanet_commit — the second half of a deferred-write pass.
//     DeltaNetLayer::build() — unified entry point dispatching on Phase enum.
//       Prefill: processes n_tokens tokens from a single slot.
//       Decode:  processes one token per entry in the slots vector.
// State owned: none — DeltaNetState and weight tensors are passed by the caller.
// Invariants:
//   - All tensors are appended to the caller's ggml_cgraph; no ggml_context
//     is created inside this module.
//   - The recurrent state is written back to DeltaNetState inside the graph
//     via ggml_cpy into the state tensor view; the caller must execute the
//     graph before reading updated state.
//   - ggml_cont() is used only where Metal kernels require contiguity;
//     each use is documented in the implementation.
// Reference: Qwen35ForwardPass::build_ssm_layer in src/models/qwen35.cpp;
//   llama.cpp delta-net-base.cpp (https://github.com/ggml-org/llama.cpp).
// Unit test: tests/unit/test_deltanet.cpp

#include "layer.h"
#include "rotated_matrix.h"
#include "../state/deltanet_state.h"
#include "ggml.h"

#include <cstdint>
#include <vector>

struct ggml_context;
struct ggml_cgraph;

// Output gate on the gated RMSNorm: out = rms_norm(o) * w_norm * act(z).
//   Silu    — Qwen 3.5 / 3.6 (fused ggml_deltanet_post_state, patches 0002/0003).
//   Sigmoid — Qwen4 (qwen4exp): llama.cpp's "one numerical difference from
//             Qwen3.5's GDN". Plain ops, or ggml_deltanet_post_state_sigmoid
//             with DeltaNetShape::fused_gates.
enum class DeltaNetOutGate { Silu, Sigmoid };

// Merged projection tensors, present when the GGUF stores each pair as one
// tensor (Qwen4 does; the Qwen 3.5 / 3.6 / 3.8 GGUFs store four separate
// ones, and merging those would copy weights at load, so they leave both null).
//   w_qkvz — [n_embd, qkv + z]
//   w_ba   — [n_embd, beta + alpha]
// When set AND the pass has one token, qkv and z come from one matmul and beta
// and alpha from another, each split by views, instead of four matmuls. One
// token only: the views of a multi-token output are not contiguous and the
// reshapes downstream need contiguity, so prefill keeps the four-matmul graph.
// The per-row result of a matmul does not depend on how many rows it has, so
// the numbers are unchanged.
struct DeltaNetShape {
    ggml_tensor* w_qkvz = nullptr;
    ggml_tensor* w_ba   = nullptr;
    // Build the decay and beta gates as one op, and the Sigmoid output gate
    // with its norm as another (patches 0007/0008), to cut serial steps out of
    // a one-token pass. On Metal the numbers are those of the chain of plain
    // ops. A recipe leaves it off when the pass reads intermediate values, and
    // only Qwen4 sets it.
    bool         fused_gates = false;
    // qkv and z in whole numbers (layers/rotated_matrix), parts [qkv, z]: one product instead of two, for a
    // prompt chunk. Other rounding than w_qkv and w_gate. Null = off; only Qwen4 sets it.
    const RotatedMatrix* qkvz_rotated = nullptr;
};

// ── Free function (internal / legacy call sites) ──────────────────────────────

// Build the full GatedDeltaNet subgraph for one layer, single-slot prefill.
// Performs: QKV proj → Z-gate proj → beta/alpha proj → conv1d → L2-norm →
//   ggml_gated_delta_net_ext (fused) → state write-back → gated RMSNorm → out-proj.
// Returns output tensor [n_embd, n_tokens].
ggml_tensor* build_deltanet_layer(
    ggml_context*   ctx,
    ggml_cgraph*    gf,
    ggml_tensor*    cur,          // normed input [n_embd, n_tokens]
    DeltaNetState*  dn_state,
    uint32_t        dn_idx,       // DeltaNet layer index within dn_state
    uint32_t        slot_idx,     // sequence slot
    uint32_t        n_tokens,
    ggml_tensor*    w_qkv,        // [n_embd, conv_channels] — joint QKV projection
    ggml_tensor*    w_gate,       // [n_embd, d_inner]       — output gate (Z)
    ggml_tensor*    w_beta,       // [n_embd, num_v_heads]   — beta gate (scalar per head)
    ggml_tensor*    w_a,          // [n_embd, num_v_heads]   — alpha for decay gate
    ggml_tensor*    w_dt_bias,    // [num_v_heads]           — dt bias
    ggml_tensor*    w_a_log,      // [num_v_heads]            — A_log scalar (1D)
    ggml_tensor*    w_conv,       // [conv_channels, 1, conv_kernel] — depthwise conv
    ggml_tensor*    w_norm,       // [d_inner]               — RMSNorm gamma
    ggml_tensor*    w_out,        // [d_inner, n_embd]       — output projection
    int             n_embd,
    int             d_inner,
    int             head_k_dim,
    int             num_k_heads,
    int             num_v_heads,
    int             head_v_dim,
    int             conv_channels,
    int             conv_kernel,
    float           rms_norm_eps,
    int             il,           // physical layer index (for tensor naming)
    DeltaNetOutGate out_gate = DeltaNetOutGate::Silu,
    const DeltaNetShape& shape = DeltaNetShape{},
    // Non-null: deferred write. The pass computes its outputs as usual but
    // writes NEITHER state; the recurrence inputs and the conv history with the
    // new columns go to `stage` (n_tokens <= stage->max_tokens).
    const DeltaNetStage* stage = nullptr,
    // Non-null: replay (not with `stage`). The pass first runs the replay->n_rep
    // pending words of the check before it (state and conv window), writes the state
    // after THEM, computes the outputs of its own words from there, and leaves its own
    // words in the replay buffers for the next pass.
    const DeltaNetReplay* replay = nullptr);

// Commits a deferred write: the state becomes what a pass over the first
// `keep` of the `n_staged` staged tokens would have left. Runs the recurrence
// alone (no projections) from the unwritten state and moves the conv window.
void build_deltanet_commit(
    ggml_context* ctx, ggml_cgraph* gf, DeltaNetState* dn_state,
    uint32_t dn_idx, uint32_t slot_idx, uint32_t n_staged, uint32_t keep,
    uint32_t group = 0, uint32_t row0 = 0);   // the pass's slot number and first row

// The same for the words in the replay buffers, for a reader of the state that comes
// before the next replaying pass.
void build_deltanet_replay_commit(
    ggml_context* ctx, ggml_cgraph* gf, DeltaNetState* dn_state,
    uint32_t dn_idx, uint32_t slot_idx, uint32_t keep);

// ── DeltaNetLayer class (canonical Phase 3 interface) ────────────────────────

class DeltaNetLayer {
public:
    struct Hparams {
        int   n_embd;
        int   d_inner;
        int   head_k_dim;
        int   num_k_heads;
        int   num_v_heads;
        int   head_v_dim;
        int   conv_channels;
        int   conv_kernel;
        float rms_norm_eps;
        DeltaNetOutGate out_gate = DeltaNetOutGate::Silu;
    };

    // All weight tensors are borrowed references; DeltaNetLayer does not own them.
    DeltaNetLayer(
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
        const DeltaNetShape& shape = DeltaNetShape{});

    // Args for Phase::Prefill — single slot, multiple tokens.
    struct PrefillArgs {
        uint32_t n_tokens;
        uint32_t slot_idx;
    };

    // Args for Phase::Decode — one token per slot in the batch.
    struct DecodeArgs {
        std::vector<uint32_t> slots;  // sequence slot per batch element
    };

    // Unified build entry point. Returns output [n_embd, n_tokens/n_batch].
    ggml_tensor* build(
        ggml_context*      ctx,
        ggml_cgraph*       gf,
        ggml_tensor*       input,       // normed residual [n_embd, n_tokens/n_batch]
        uint32_t           dn_idx,      // DeltaNet layer index within dn_state
        Phase              phase,
        const PrefillArgs& prefill_args,
        const DecodeArgs*  decode_args  = nullptr);

private:
    ggml_tensor*   w_qkv_;
    ggml_tensor*   w_gate_;
    ggml_tensor*   w_beta_;
    ggml_tensor*   w_a_;
    ggml_tensor*   w_dt_bias_;
    ggml_tensor*   w_a_log_;
    ggml_tensor*   w_conv_;
    ggml_tensor*   w_norm_;
    ggml_tensor*   w_out_;
    DeltaNetShape  shape_;
    DeltaNetState* dn_state_;
    Hparams        hp_;

    ggml_tensor* build_prefill(ggml_context*, ggml_cgraph*, ggml_tensor* input,
                                uint32_t dn_idx, const PrefillArgs&);
    ggml_tensor* build_decode(ggml_context*, ggml_cgraph*, ggml_tensor* input,
                               uint32_t dn_idx, const DecodeArgs&);
};
