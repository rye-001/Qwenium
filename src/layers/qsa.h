#pragma once
// qsa.h — Qwen4's QSA sparse attention: gated GQA attention in which each
// query attends only to the KV rows a lightning indexer selects (E4, 2026-12-05).
//
// Per full-attention layer, one step:
//   1. q/gate, k, v projections, Q/K RMSNorm, (M-)RoPE — the Qwen 3.5-family
//      gated attention prologue;
//   2. K/V written into the slot rows of the F16 KV cache (set_rows by
//      absolute row, so one graph serves any mix of slots);
//   3. indexer: raw key k_raw = norm-free W_ik·x written per row; blocks this
//      step completes are pooled (mean → RMSNorm → RoPE at the first member)
//      into the last member's row, over its raw key. A raw key is only read to
//      complete its own block, and the last member always arrives in the step
//      that does so: one row per token holds both kinds, and a rewind into a
//      block still finds the raw keys in front of the cut;
//   4. every visible block scored by ggml_lightning_indexer
//      (Σ_heads relu(q_h·k) / sqrt(d)), top-k blocks taken, their member rows
//      plus the token's own tail form its row list (padding masked −inf);
//   5. ggml_flash_attn_ext_rows over the WHOLE cache with those rows;
//   6. sigmoid gate, output projection.
//
// Reading a prompt chunk (QsaAttnParams::shared_reading): step 5 is one
// ggml_qsa_attn (patches/0013) that takes the picked blocks and the tail as
// they are. The query heads of one K/V head and 4 neighbouring tokens read
// their rows together. Same rows per token, other rounding.
//
// Step 5 never forms the weights as a tensor. A pass that wants them
// (QsaAttnParams::write_weights) computes them a second time, beside it.
//
// Why its own module, not a mask parameter on attention: the selection is a
// row list fed to a different kernel (flash_attn_ext_rows), with its own
// state (the indexer cache) and an indexer sub-network — a different signal
// flow. The prologue (step 1) repeats build_gated_attention's ~25 lines; the
// seam to share it is noted in architecture.md §12.
//
// Cross-family: "each query attends its own row list" also expresses Gemma's
// sliding window (rows p−w … p); see docs/plan-qwen4-qsa.md.
//
// Reference: llama.cpp src/models/qwen4exp.cpp build_qsa_sel / build_attn_qsa (b13015).
// Unit test: tests/unit/test_qsa.cpp

#include "ggml.h"
#include "ggml-backend.h"
#include "attention.h"     // MRopeSections, build_rope_gated
#include "rotated_matrix.h"

#include <cstdint>

struct QsaPlanTensors;

struct QsaAttnWeights {
    ggml_tensor* q      = nullptr;  // [n_embd, 2·n_head·d]  joint Q + gate (interleaved per head)
    ggml_tensor* q_norm = nullptr;  // [d]
    ggml_tensor* k      = nullptr;  // [n_embd, n_head_kv·d]
    ggml_tensor* k_norm = nullptr;  // [d]
    ggml_tensor* v      = nullptr;  // [n_embd, n_head_kv·d]
    ggml_tensor* out    = nullptr;  // [n_head·d, n_embd]
    ggml_tensor* idx_q      = nullptr;  // [n_embd, idx_heads·idx_d]
    ggml_tensor* idx_k      = nullptr;  // [n_embd, idx_d]
    ggml_tensor* idx_q_norm = nullptr;  // [idx_d]
    ggml_tensor* idx_k_norm = nullptr;  // [idx_d]
    // q, k and v in whole numbers (layers/rotated_matrix), parts [q, k, v], used in their place. For
    // prompt chunks; other rounding. Null = off.
    const RotatedMatrix* qkv_rotated = nullptr;
};

struct QsaAttnParams {
    int   n_embd_head;
    int   n_head;
    int   n_head_kv;
    int   n_rot;
    int   idx_heads;
    int   idx_dim;
    float freq_base;
    int   context_length;
    float rms_eps;
    MRopeSections mrope;
    // Neighbouring tokens read their rows together (ggml_qsa_attn). For prompt
    // chunks, on a backend that qsa_shared_reading_supported() accepts.
    bool shared_reading = false;
    // Also write the attention weights down as `kq_soft.<il>` (a client's attention tap): F32
    // [n_kv, T, n_head], the softmax over exactly the rows a token read, 0 on every other row of
    // its slot. Computed beside step 5 from the same Q, K and picks; the result of the layer keeps
    // its bits. Needs a plan with open_rows (name_open_rows): a prompt pass of one slot.
    bool write_weights = false;
};

// Can `backend` run ggml_qsa_attn for these heads, K/V cells of kv_type and a
// context of up to n_ctx_max rows? On Metal: GPUs with matrix units (M5 on),
// F16 cells, heads of 256, 8 query heads per K/V head, blocks of 4 rows.
bool qsa_shared_reading_supported(ggml_backend_t backend, const QsaAttnParams& hp, ggml_type kv_type,
                                  uint32_t n_ctx_max, uint32_t kpool, uint32_t top_blocks);

// The per-step plan as graph tensors (shared by every QSA layer of the graph).
struct QsaPlanTensors {
    ggml_tensor* step_rows    = nullptr;  // I64 [T]
    ggml_tensor* new_members  = nullptr;  // I32 [kpool·n_new]      (null when n_new == 0)
    ggml_tensor* new_rep      = nullptr;  // I64 [n_new]
    ggml_tensor* new_pos      = nullptr;  // I32 [n_pos·n_new]
    ggml_tensor* pool_rep     = nullptr;  // I32 [n_pool]           (null when n_pool == 0 or pool_first >= 0)
    ggml_tensor* pool_members = nullptr;  // I32 [kpool, n_pool]
    ggml_tensor* pool_mask    = nullptr;  // F16 [n_pool, T]
    ggml_tensor* tail_rows    = nullptr;  // I32 [tail_len, T]  own-block rows + masked padding
    ggml_tensor* tail_mask    = nullptr;  // F32 [tail_len, T]
    ggml_tensor* open_rows    = nullptr;  // F32 [n_kv, T]          (null unless the plan names them)
    int64_t  slot_first = 0;              // with open_rows: the slot's first table row
    uint32_t n_kv = 0;                    // with open_rows: its rows once the step has run
    uint32_t kpool = 0, n_new = 0, n_pool = 0, n_top = 0, n_tokens = 0;
    int64_t  pool_first = -1;             // >= 0: the pooled keys are read in place (QsaStepPlan::pool_first)
};

// Declares the qsa_* input tensors for a plan of these sizes (names match
// QsaPlanInput). Call once per graph.
struct QsaStepPlan;
QsaPlanTensors build_qsa_plan_tensors(ggml_context* ctx, ggml_cgraph* gf, const QsaStepPlan& plan);

// x: the block input [n_embd, T]. kv_k / kv_v: this layer's KV cache tensors
// ([n_head_kv·d, n_ctx_max, n_slots], F16 or quantized). idx: this layer's
// indexer cache tensor ([idx_d, n_ctx_max, n_slots], F16; step 3 above).
// Returns the attention output [n_embd, T].
ggml_tensor* build_qsa_attention(ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* x,
                                 const QsaAttnWeights& w, const QsaAttnParams& hp,
                                 ggml_tensor* kv_k, ggml_tensor* kv_v,
                                 ggml_tensor* idx,
                                 const QsaPlanTensors& plan, ggml_tensor* inp_pos, int il);
