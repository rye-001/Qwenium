#pragma once
// qsa_plan_input.h — the host-side tables Qwen4's QSA sparse attention needs
// each step (layers/qsa), and the GraphInput that uploads them.
//
// Model (llama.cpp qwen4exp, "by order" k-pool, b13015): a slot's KV rows are
// grouped in blocks of `kpool` consecutive rows. A token at row r
//   - sees the complete blocks b < (r+1)/kpool  ("visible pools"),
//   - always attends its own tail: rows r, r−1, …, r−((r+1)%kpool − 1).
// A block's pooled indexer key is stored in its LAST member's row, over that
// member's raw key (the other rows keep theirs, layers/qsa), and rotated
// to its FIRST member's position; a step re-pools only the blocks it completes.
//
// Rows are ABSOLUTE in the flattened cache: the slot's first row (state/slot_rows;
// slot·n_ctx_max while every slot has all its room) + kv_row. That is what lets one
// batched decode graph serve several slots with no gather: the attention reads the
// whole cache and each token names its own rows. It also means that a row number
// past a slot's room would hit another slot's rows or no memory at all, and no
// kernel looks: QsaPlanInput refuses to upload such a plan, whichever pass made it.
//
// Positions are text positions (rope position == kv row). Images (where the
// two diverge) are not supported by the Qwen4 recipe yet; it refuses them.
//
// Unit test: tests/unit/test_qsa_plan_input.cpp

#include "graph_input.h"
#include "../state/slot_rows.h"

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
    std::vector<int32_t>  pool_rep;       // [n_pool]         last member row of each scored block (pooled key slot)
    std::vector<int32_t>  pool_members;   // [kpool · n_pool]
    std::vector<uint16_t> pool_mask;      // F16 [n_pool · T]  0 visible / −inf
    std::vector<int32_t>  tail_rows;      // [tail_len · T]   padding = the token's own row
    std::vector<float>    tail_mask;      // F32 [tail_len · T], 0 keep / -inf drop (F32: it is concatenated with the F32 pool mask in the graph)

    // The first slot whose rows do not all fit its room, -1 = they do. A plan that only
    // sizes a graph (a reservation at the end of the context) may not fit.
    int32_t  misfit = -1;
    uint64_t rows_version = 0;   // SlotRows::version the row numbers were made with

    // The scored blocks' pooled keys are every kpool-th table row from this one on: one slot, and
    // the last of them (spare ones included) inside the table. The graph then reads the table in
    // place and has no pool_rep. A spare block is then whatever lies behind the slot's blocks; it
    // is masked either way. -1 = not so, pool_rep names the rows.
    int64_t  pool_first = -1;

    // Only for a graph that writes the attention weights out (name_open_rows; layers/qsa,
    // QsaAttnParams::write_weights): the table row where the slot begins, the slot's rows once
    // the step has run, and which of them belong to a token's own open block. Empty = not asked.
    int64_t  slot_first = 0;
    uint32_t n_kv       = 0;
    std::vector<float> open_rows;         // F32 [n_kv · T], 1 own open block / 0

    uint32_t n_sel() const { return n_top * kpool + tail_len; }
};

// Fills slot_first, n_kv and open_rows of the plan of a prompt pass: ONE slot, its first
// token at row `row0` of the slot. Fails loud on a plan of several slots.
void name_open_rows(QsaStepPlan& plan, uint32_t row0);

// The sizes of a plan — every quantity that fixes a QSA graph's topology and
// tensor shapes — without building its row lists. Same arguments as
// make_qsa_plan and the same answers (test_qsa_plan_input checks they agree);
// cheap enough to call every decode step as a graph shape key.
struct QsaPlanShape {
    uint32_t kpool = 0, n_tokens = 0, n_new = 0, n_pool = 0, n_top = 0, tail_len = 0, n_pos = 1;
    uint32_t n_sel() const { return n_top * kpool + tail_len; }
};
QsaPlanShape make_qsa_plan_shape(const std::vector<uint32_t>& slot_of,
                                 const std::vector<uint32_t>& row_of,
                                 uint32_t n_ctx_max, uint32_t kpool,
                                 uint32_t top_blocks, uint32_t n_pos,
                                 uint32_t spare_step = 0);

// slot_of[t], row_of[t]: each token's slot and KV row this step. Rows of one
// slot must be consecutive and ascending (a prefill run, or one decode token).
//
// spare_step > 0 gives the plan room to grow, so one graph fits many steps
// (models/kept_graphs): once the slots hold at least top_blocks complete blocks,
//  - n_pool is rounded up to a multiple of spare_step. A spare block is masked for
//    every token, so it is never chosen;
//  - n_new is the most blocks a step of this many rows can complete, wherever it
//    starts. A surplus one (at most one a slot) pools the first scored block's
//    rows into the last row of the slot's OPEN block: nobody sees that row before
//    the block is complete, and completing it writes the row anew.
// The sizes then depend on n_tokens per slot and the rounded n_pool alone, and the
// attention's result is the same bits as without spare room (test_qsa). Below
// top_blocks n_top still grows with the context, so the plan stays exact.
QsaStepPlan make_qsa_plan(const std::vector<uint32_t>& slot_of,
                          const std::vector<uint32_t>& row_of,
                          uint32_t n_ctx_max, uint32_t kpool,
                          uint32_t top_blocks, uint32_t n_pos,
                          uint32_t spare_step = 0);
QsaStepPlan make_qsa_plan(const std::vector<uint32_t>& slot_of,
                          const std::vector<uint32_t>& row_of,
                          const SlotRows& rows, uint32_t kpool,
                          uint32_t top_blocks, uint32_t n_pos,
                          uint32_t spare_step = 0);

// What make_qsa_plan needs besides the step itself.
struct QsaPlanParams {
    uint32_t n_ctx_max   = 0;
    const SlotRows* rows = nullptr;   // the recipe's live layout; null = slot·n_ctx_max
    uint32_t kpool       = 0;
    uint32_t top_blocks  = 0;
    uint32_t n_pos       = 1;
    uint32_t spare_step  = 0;   // room to grow (make_qsa_plan); 0 = exact sizes
    int64_t  pool_first  = -1;  // where the graph reads its pooled keys (QsaStepPlan::pool_first of the plan it was built from)
};

// Uploads a plan into the "qsa_*" slots the graph declared. Two modes:
//  - fixed plan (prefill): the plan is built when the graph is and carried
//    here; a prefill graph is never reused, so it never goes stale.
//  - recompute (decode): the plan is rebuilt from the StepContext (its slots
//    and KV rows) on every set_input, so a RETAINED graph (the persistent
//    decode graph) is refilled with this step's rows, not the build step's.
//    The recomputed plan must have the sizes the graph was built for; a
//    mismatch throws naming the slot, expected and actual bytes.
// Both modes refuse a plan with a row outside its slot's room, and, given the live
// layout, a graph built before that layout last changed (it names tables that are gone).
// Recompute refuses a step whose pooled keys lie elsewhere than the graph reads them.
class QsaPlanInput : public GraphInput {
public:
    explicit QsaPlanInput(QsaStepPlan plan, const SlotRows* live = nullptr)
        : plan_(std::move(plan)), built_version_(plan_.rows_version) { params_.rows = live; }
    explicit QsaPlanInput(QsaPlanParams params)
        : params_(params), recompute_(true), built_version_(params.rows ? params.rows->version : 0) {}
    void set_input(const StepContext& step) override;
    const char* slot_name() const override { return "qsa_step_rows"; }
    // The plan uploaded last (the build-time plan in fixed mode).
    const QsaStepPlan& plan() const { return plan_; }
    bool recomputes() const { return recompute_; }
private:
    QsaStepPlan   plan_;
    QsaPlanParams params_;
    bool          recompute_ = false;
    uint64_t      built_version_ = 0;
};
