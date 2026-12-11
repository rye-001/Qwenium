// test_qsa_plan_input.cpp — the per-step QSA tables (graph_inputs/qsa_plan_input)
// against hand-worked cases of llama.cpp's "by order" k-pool rule. No model file.
//
// kpool 4, n_ctx_max 100: slot s row r is absolute row 100·s + r.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "../../src/graph_inputs/qsa_plan_input.h"
#include "ggml.h"

namespace {

constexpr uint32_t kCtx = 100, kPool = 4;

bool kept(uint16_t h) { return ggml_fp16_to_fp32(h) == 0.0f; }
bool kept(float f) { return f == 0.0f; }

QsaStepPlan prefill(uint32_t slot, uint32_t row0, uint32_t n, uint32_t top_blocks = 512) {
    std::vector<uint32_t> s(n, slot), r(n);
    for (uint32_t t = 0; t < n; ++t) r[t] = row0 + t;
    return make_qsa_plan(s, r, kCtx, kPool, top_blocks, /*n_pos=*/4);
}

}  // namespace

// 10 tokens from row 0: blocks 0 (rows 0–3) and 1 (rows 4–7) complete, both new.
TEST(QsaPlan, PrefillPoolsTheBlocksItCompletes) {
    const QsaStepPlan p = prefill(0, 0, 10);
    EXPECT_EQ(p.n_new, 2u);
    EXPECT_EQ(p.n_pool, 2u);
    EXPECT_EQ(p.new_members, (std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(p.new_rep, (std::vector<int64_t>{3, 7}));          // pooled key lives in the LAST member
    // First-member positions, 4 components, component-major.
    EXPECT_EQ(p.new_pos, (std::vector<int32_t>{0, 4, 0, 4, 0, 4, 0, 4}));
    EXPECT_EQ(p.pool_rep, (std::vector<int32_t>{3, 7}));
}

// Token at row r sees blocks b < (r+1)/4 and its own tail rows r, r−1, …
TEST(QsaPlan, VisibilityAndTailFollowTheRow) {
    const QsaStepPlan p = prefill(0, 0, 10);
    auto vis = [&](uint32_t t, uint32_t b) { return kept(p.pool_mask[t * p.n_pool + b]); };
    EXPECT_FALSE(vis(2, 0));                 // row 2: block 0 not complete yet
    EXPECT_TRUE(vis(3, 0));  EXPECT_FALSE(vis(3, 1));   // row 3 completes block 0 — visible to itself
    EXPECT_TRUE(vis(9, 0));  EXPECT_TRUE(vis(9, 1));
    // Row 9: (9+1) % 4 = 2 tail rows: 9, 8; the rest masked.
    const uint32_t L = p.tail_len;
    EXPECT_EQ(p.tail_rows[9 * L + 0], 9); EXPECT_TRUE(kept(p.tail_mask[9 * L + 0]));
    EXPECT_EQ(p.tail_rows[9 * L + 1], 8); EXPECT_TRUE(kept(p.tail_mask[9 * L + 1]));
    EXPECT_FALSE(kept(p.tail_mask[9 * L + 2]));
    // Row 3: its block is complete, so no tail at all.
    for (uint32_t k = 0; k < L; ++k) EXPECT_FALSE(kept(p.tail_mask[3 * L + k]));
}

// The whole row list is padded to a multiple of 256 (Metal walks it in 64-row chunks).
TEST(QsaPlan, RowListIsPadded) {
    EXPECT_EQ(prefill(0, 0, 10).n_sel() % QsaStepPlan::kRowPad, 0u);
    EXPECT_EQ(prefill(0, 0, 90, /*top_blocks=*/8).n_sel() % QsaStepPlan::kRowPad, 0u);
    EXPECT_EQ(prefill(0, 0, 90, 8).n_top, 8u);                   // min(22 complete blocks, 8)
}

// A continuation re-pools only the block it completes; older blocks are scored, not re-pooled.
TEST(QsaPlan, ContinuationRepoolsOnlyNewBlocks) {
    const QsaStepPlan p = prefill(0, 10, 3);                     // rows 10–12: completes block 2 (8–11)
    EXPECT_EQ(p.n_new, 1u);
    EXPECT_EQ(p.new_members, (std::vector<int32_t>{8, 9, 10, 11}));
    EXPECT_EQ(p.n_pool, 3u);
}

// Batched decode: each slot's rows are absolute in its own region.
TEST(QsaPlan, DecodeAcrossSlotsUsesAbsoluteRows) {
    const QsaStepPlan p = make_qsa_plan({0, 2}, {7, 3}, kCtx, kPool, 512, 1);
    EXPECT_EQ(p.step_rows, (std::vector<int64_t>{7, 203}));
    EXPECT_EQ(p.n_new, 2u);                                      // row 7 completes slot 0's block 1; row 3 slot 2's block 0
    EXPECT_EQ(p.new_rep, (std::vector<int64_t>{7, 203}));
    EXPECT_EQ(p.n_pool, 3u);                                     // slot 0: blocks 0,1; slot 2: block 0
    // Slot 2's token must not see slot 0's blocks.
    EXPECT_FALSE(kept(p.pool_mask[1 * p.n_pool + 0]));
    EXPECT_FALSE(kept(p.pool_mask[1 * p.n_pool + 1]));
    EXPECT_TRUE(kept(p.pool_mask[1 * p.n_pool + 2]));
}

TEST(QsaPlan, RefusesBadInput) {
    EXPECT_THROW(make_qsa_plan({0, 0}, {5, 7}, kCtx, kPool, 512, 1), std::runtime_error);  // not consecutive
    EXPECT_THROW(make_qsa_plan({0}, {kCtx}, kCtx, kPool, 512, 1), std::runtime_error);     // past the slot
    EXPECT_THROW(make_qsa_plan({}, {}, kCtx, kPool, 512, 1), std::runtime_error);
}
