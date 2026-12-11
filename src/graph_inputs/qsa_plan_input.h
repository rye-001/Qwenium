#pragma once
// qsa_plan_input.h — the host-side tables Qwen4's QSA sparse attention needs
// each step (layers/qsa), and the GraphInput that uploads them.
//
// Model (llama.cpp qwen4exp, "by order" k-pool, b13015): a slot's KV rows are
// grouped in blocks of `kpool` consecutive rows. A token at row r
//   - sees the complete blocks b < (r+1)/kpool  ("visible pools"),
//   - always attends its own tail: rows r, r−1, …, r−((r+1)%kpool − 1).
// A block's pooled indexer key is stored in its LAST member's row and rotated
// to its FIRST member's position; a step re-pools only the blocks it completes.
//
// Rows are ABSOLUTE in the flattened cache: slot·n_ctx_max + kv_row. That is
// what lets one batched decode graph serve several slots with no gather: the
// attention reads the whole cache and each token names its own rows.
//
// Positions are text positions (rope position == kv row). Images (where the
// two diverge) are not supported by the Qwen4 recipe yet; it refuses them.
//
// Unit test: tests/unit/test_qsa_plan_input.cpp

#include "graph_input.h"

#include <cstdint>
#include <vector>

struct QsaStepPlan {
    uint32_t kpool    = 0;
    uint32_t n_tokens = 0;
    uint32_t n_new    = 0;   // blocks completed by this step (pooled now)
    uint32_t n_pool   = 0;   // complete blocks of this step's slots (scored)
    uint32_t n_top    = 0;   // min(n_pool, top_blocks)
    uint32_t n_pos    = 1;   // position components per token (4 under M-RoPE)
    // Tail slots per token: the kpool−1 own-block rows, then masked padding so
    // the whole row list (kpool·n_top + tail_len) is a multiple of kRowPad —
    // Metal's flash_attn_ext_rows walks it in 64-row chunks (llama.cpp pads 256).
    uint32_t tail_len = 0;
    static constexpr uint32_t kRowPad = 256;

    std::vector<int64_t>  step_rows;      // [T]              where each token's K/V go
    std::vector<int32_t>  new_members;    // [kpool · n_new]  member rows of new blocks
    std::vector<int64_t>  new_rep;        // [n_new]          last member row (pooled key slot)
    std::vector<int32_t>  new_pos;        // [n_pos · n_new]  first member position, component-major
    std::vector<int32_t>  pool_rep;       // [n_pool]
    std::vector<int32_t>  pool_members;   // [kpool · n_pool]
    std::vector<uint16_t> pool_mask;      // F16 [n_pool · T]  0 visible / −inf
    std::vector<int32_t>  tail_rows;      // [tail_len · T]   padding = the token's own row
    std::vector<float>    tail_mask;      // F32 [tail_len · T], 0 keep / -inf drop (F32: it is concatenated with the F32 pool mask in the graph)

    uint32_t n_sel() const { return n_top * kpool + tail_len; }
};

// slot_of[t], row_of[t]: each token's slot and KV row this step. Rows of one
// slot must be consecutive and ascending (a prefill run, or one decode token).
QsaStepPlan make_qsa_plan(const std::vector<uint32_t>& slot_of,
                          const std::vector<uint32_t>& row_of,
                          uint32_t n_ctx_max, uint32_t kpool,
                          uint32_t top_blocks, uint32_t n_pos);

// Uploads a plan into the "qsa_*" slots the graph declared. The plan is
// built when the graph is (its sizes are the graph's shapes), so this input
// carries it rather than recomputing from StepContext.
class QsaPlanInput : public GraphInput {
public:
    explicit QsaPlanInput(QsaStepPlan plan) : plan_(std::move(plan)) {}
    void set_input(const StepContext& step) override;
    const char* slot_name() const override { return "qsa_step_rows"; }
    const QsaStepPlan& plan() const { return plan_; }
private:
    QsaStepPlan plan_;
};
