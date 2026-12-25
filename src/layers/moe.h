#pragma once
// moe.h — Mixture-of-Experts layer: top-k gating + expert SwiGLU dispatch.
//
// Responsibility: construct the MoE subgraph for one transformer layer.
//   Implements: gating network (top-k softmax over expert scores),
//   per-expert SwiGLU FFN dispatch via three batched ggml_mul_mat_id calls
//   (native Metal MUL_MAT_ID; launch count is O(1) in n_experts),
//   and optional sigmoid-gated shared expert blending.
//   Reading a prompt chunk (Hparams::one_visit): the three products, the
//   activation and the weighted sum are one ggml_moe_swiglu (patches/0014),
//   which opens an expert once for all its tokens. Same sum, other rounding.
// Public surface:
//     MoELayer::build() — unified entry point; Phase arg is accepted for
//       interface uniformity, the recipe decides about one_visit.
//     moe_one_visit_supported() — can a backend run ggml_moe_swiglu for these weights
// State owned: none — stateless, all expert weights are passed by the caller.
// Invariants:
//   - All tensors are appended to the caller's ggml_cgraph; no ggml_context
//     is created inside this module.
//   - The fallback dispatch uses ggml_mul_mat_id which keeps kernel dispatch
//     count at O(1) per layer (not O(top_k)).
//   - When has_shared_expert == true, the shared expert contribution is added
//     with sigmoid gating after the routed experts are summed.
//   - RoutingSource::Router (the default) is byte-identical to the behaviour
//     that predates routing replay. RoutingSource::Replay swaps ONE tensor:
//     the top-k index operand ggml_mul_mat_id already takes. Nothing
//     downstream changes or needs to know — the gating weights are still
//     gathered from the REAL router logits at the replayed indices, so only
//     the discrete choice is pinned, not the gate. See routing_trace.h.
//   - Expert weight tensors must be 3D: [in_dim, out_dim, n_experts].
// Reference: llama.cpp qwen35moe.cpp; Mixtral MoE pattern.
// Unit test: tests/unit/test_moe.cpp

#include "expert_banks.h"
#include "layer.h"
#include "rotated_matrix.h"
#include "routing_trace.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

struct ggml_context;
struct ggml_cgraph;

// The top-k index operand ggml_mul_mat_id takes, from whichever source the
// policy names. FREE FUNCTION on purpose: Qwen's MoELayer and Gemma 4's
// build_moe_geglu are structurally different layers (dual-FFN vs plain MoE,
// GeGLU vs SwiGLU, shared expert vs none) that nonetheless select experts with
// the identical three lines. Routing replay has to hold in both families
// (CLAUDE.md cross-family rule) and both models fail the drift gate today, so
// the selection lives in one place rather than being branched twice.
//
// Router  -> argsort the logits, view the top_k prefix, name it "moe_idx.<il>".
// Replay  -> an I32 graph input named "moe_routing.<il>", filled by
//            RoutingReplayInput before compute. The caller must still build
//            `logits`: the gating weights are gathered from the REAL router
//            output at the replayed indices, so replay pins the discrete
//            choice only, never the gate.
ggml_tensor* moe_build_expert_idx(ggml_context* ctx,
                                  ggml_cgraph*  gf,
                                  ggml_tensor*  logits,     // [n_experts, n_tokens]
                                  int           top_k,
                                  int64_t       n_tokens,
                                  RoutingSource routing,
                                  int           il);

// Expert banks (--expert-cache-gb, layers/expert_banks.h). Both MoE builders use
// these two free functions, for the same reason they share moe_build_expert_idx:
// the dependency the store needs is one thing, decided once.
//
// moe_build_slot_idx: without banks it is `expert_idx` itself and adds no node.
//   With banks it is "moe_slot.<il>", a real contiguous copy (ggml_cont) of the
//   router's ids. The store stops the graph after that node, reads the real ids
//   from it and OVERWRITES them with cache places; the router's own ids
//   (moe_idx.<il>) stay untouched because the gate weights are still gathered
//   with them. The copy must be a real node that ggml_mul_mat_id reads, so that
//   no scheduler reorder can run the experts before the load.
// moe_expert_operand: `w` itself without banks, else the bank's operand for a
//   pass routing `n_ids` ids. Fail-loud if banks are present but do not serve
//   layer `il` (the model's stub tensor has no data to read).
ggml_tensor* moe_build_slot_idx(ggml_context* ctx,
                                ggml_cgraph*  gf,
                                ggml_tensor*  expert_idx,
                                const qinf::layers::IExpertBanks* banks,
                                int           il);
ggml_tensor* moe_expert_operand(const qinf::layers::IExpertBanks* banks,
                                int           il,
                                ggml_tensor*  w,
                                int64_t       n_ids);

// Can `backend` run ggml_moe_swiglu (MoELayer::Hparams::one_visit) with expert
// weights of these types and shapes?
bool moe_one_visit_supported(ggml_backend_t     backend,
                             const ggml_tensor* w_exp_gate,
                             const ggml_tensor* w_exp_up,
                             const ggml_tensor* w_exp_down,
                             int                top_k);

class MoELayer {
public:
    struct Hparams {
        int  n_experts;           // total expert count
        int  top_k;               // routed experts per token
        int  ffn_dim;             // expert intermediate dimension
        bool has_shared_expert;   // whether a shared expert is added
        // Routed experts as one ggml_moe_swiglu. For prompt chunks, on a backend that
        // moe_one_visit_supported() accepts; not with expert banks. The graph then has
        // no moe_exp_* and moe_weighted tensors.
        bool one_visit = false;
    };

    // All weight tensors are borrowed references; MoELayer does not own them.
    // w_sh_* and w_sh_norm must be non-null iff hp.has_shared_expert == true.
    // Expert weight tensors are 3D: [in_dim, out_dim, n_experts].
    MoELayer(
        ggml_tensor* w_router,     // [n_embd, n_experts] — routing logits
        ggml_tensor* w_exp_gate,   // [n_embd, ffn_dim, n_experts]
        ggml_tensor* w_exp_up,     // [n_embd, ffn_dim, n_experts]
        ggml_tensor* w_exp_down,   // [ffn_dim, n_embd, n_experts]
        ggml_tensor* w_sh_gate,    // [n_embd, ffn_dim] shared (nullptr if no shared)
        ggml_tensor* w_sh_up,      // [n_embd, ffn_dim] shared
        ggml_tensor* w_sh_down,    // [ffn_dim, n_embd] shared
        ggml_tensor* w_sh_norm,    // [1] shared expert weight scalar
        const Hparams& hp,
        // Router = the layer chooses (default, byte-identical to before).
        // Replay = the top-k operand becomes a graph input named
        // "moe_routing.<il>", filled by RoutingReplayInput. The router matmul
        // still runs: its logits are what the gate weights are gathered from.
        RoutingSource routing = RoutingSource::Router,
        // Non-null = the expert tensors above are shape-only stubs and the
        // banks supply the operands (see moe_build_slot_idx). Null = today's graph.
        const qinf::layers::IExpertBanks* banks = nullptr,
        // The shared expert in whole numbers (layers/rotated_matrix): gate_up with parts
        // [gate, up], and down. Used in place of w_sh_*, for prompt chunks; other
        // rounding. Null = off, each on its own.
        const RotatedMatrix* sh_gate_up_rotated = nullptr,
        const RotatedMatrix* sh_down_rotated = nullptr);

    // Build the MoE subgraph. Phase is accepted for interface uniformity;
    // MoE has one graph shape (no prefill/decode distinction).
    // Returns output tensor [n_embd, n_tokens].
    ggml_tensor* build(
        ggml_context* ctx,
        ggml_cgraph*  gf,
        ggml_tensor*  input,   // [n_embd, n_tokens]
        Phase         phase,
        int           il);     // physical layer index (for tensor naming)

private:
    // The routed experts token by token: three ggml_mul_mat_id and the weighted sum.
    ggml_tensor* build_routed(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* input,
                              ggml_tensor* expert_idx, ggml_tensor* expert_weights, int il);

    ggml_tensor* w_router_;
    ggml_tensor* w_exp_gate_;
    ggml_tensor* w_exp_up_;
    ggml_tensor* w_exp_down_;
    ggml_tensor* w_sh_gate_;
    ggml_tensor* w_sh_up_;
    ggml_tensor* w_sh_down_;
    ggml_tensor*  w_sh_norm_;
    Hparams       hp_;
    RoutingSource routing_;
    const qinf::layers::IExpertBanks* banks_;
    const RotatedMatrix* sh_gate_up_rotated_;
    const RotatedMatrix* sh_down_rotated_;
};
