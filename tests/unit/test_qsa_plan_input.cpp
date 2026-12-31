// test_qsa_plan_input.cpp — the per-step QSA tables (graph_inputs/qsa_plan_input)
// against hand-worked cases of llama.cpp's "by order" k-pool rule. No model file.
//
// kpool 4, n_ctx_max 100: slot s row r is absolute row 100·s + r.

#include <gtest/gtest.h>

#include <algorithm>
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

// For a table of weights: rows counted from the slot's own first one, 1 on the token's open block.
TEST(QsaPlan, OpenRowsAreTheTokensOwnIncompleteBlock) {
    QsaStepPlan p = prefill(/*slot=*/1, /*row0=*/5, 4);   // rows 5..8 of slot 1
    EXPECT_TRUE(p.open_rows.empty());                      // nobody asked
    name_open_rows(p, 5);
    EXPECT_EQ(p.slot_first, 100);
    EXPECT_EQ(p.n_kv, 9u);
    EXPECT_EQ(p.open_rows, (std::vector<float>{0, 0, 0, 0, 1, 1, 0, 0, 0,     // row 5: rows 4, 5
                                               0, 0, 0, 0, 1, 1, 1, 0, 0,     // row 6
                                               0, 0, 0, 0, 0, 0, 0, 0, 0,     // row 7 completes its block
                                               0, 0, 0, 0, 0, 0, 0, 0, 1}));  // row 8 opens the next
}

TEST(QsaPlan, OpenRowsRefuseSeveralSlots) {
    QsaStepPlan p = make_qsa_plan({0, 1}, {5, 5}, kCtx, kPool, 512, 4);
    EXPECT_THROW(name_open_rows(p, 5), std::runtime_error);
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

// make_qsa_plan_shape is the decode graph's shape key: it must agree with the
// sizes of the real plan for every step the engine can take — prefill runs, one
// decode token, several slots in lock-step or out of phase, and the top-k cap.
TEST(QsaPlanShape, AgreesWithMakePlanOnEveryStep) {
    constexpr uint32_t kBig = 4096, kTop = 512;
    size_t checked = 0;
    for (uint32_t top : {kTop, 3u}) {
        // One slot, a decode token at every row 0..1100 (crosses n_top = top cap
        // and several 256-row padding steps of tail_len).
        for (uint32_t r = 0; r < 1100; ++r) {
            const std::vector<uint32_t> s{0u}, rows{r};
            const QsaStepPlan p = make_qsa_plan(s, rows, kBig, kPool, top, 1);
            const QsaPlanShape sh = make_qsa_plan_shape(s, rows, kBig, kPool, top, 1);
            ASSERT_EQ(sh.n_tokens, p.n_tokens); ASSERT_EQ(sh.n_new, p.n_new);
            ASSERT_EQ(sh.n_pool, p.n_pool);     ASSERT_EQ(sh.n_top, p.n_top);
            ASSERT_EQ(sh.tail_len, p.tail_len); ASSERT_EQ(sh.n_sel(), p.n_sel());
            ASSERT_EQ(sh.kpool, p.kpool);       ASSERT_EQ(sh.n_pos, p.n_pos);
            ++checked;
        }
        // Two slots at different phases and depths, one token each.
        for (uint32_t r0 = 0; r0 < 70; ++r0)
            for (uint32_t d : {0u, 1u, 2u, 5u, 300u}) {
                const std::vector<uint32_t> s{0u, 1u}, rows{r0, r0 + d};
                const QsaStepPlan p = make_qsa_plan(s, rows, kBig, kPool, top, 4);
                const QsaPlanShape sh = make_qsa_plan_shape(s, rows, kBig, kPool, top, 4);
                ASSERT_EQ(sh.n_new, p.n_new); ASSERT_EQ(sh.n_pool, p.n_pool);
                ASSERT_EQ(sh.n_top, p.n_top); ASSERT_EQ(sh.tail_len, p.tail_len);
                ++checked;
            }
        // Prefill runs of several lengths from several starts.
        for (uint32_t row0 : {0u, 3u, 8u, 301u})
            for (uint32_t n : {1u, 2u, 4u, 5u, 17u, 130u}) {
                std::vector<uint32_t> s(n, 1u), rows(n);
                for (uint32_t t = 0; t < n; ++t) rows[t] = row0 + t;
                const QsaStepPlan p = make_qsa_plan(s, rows, kBig, kPool, top, 1);
                const QsaPlanShape sh = make_qsa_plan_shape(s, rows, kBig, kPool, top, 1);
                ASSERT_EQ(sh.n_new, p.n_new); ASSERT_EQ(sh.n_pool, p.n_pool);
                ASSERT_EQ(sh.n_top, p.n_top); ASSERT_EQ(sh.tail_len, p.tail_len);
                ++checked;
            }
    }
    EXPECT_GT(checked, 2000u);
}

// A decode step's shape changes exactly when its graph must: n_new toggles and
// n_pool grows at a block completion; n_top and tail_len move only while the
// context is short. Documents the hit pattern the persistent graph can reach.
TEST(QsaPlanShape, DecodeShapeChangesOnlyAtBlockCompletion) {
    auto key = [](uint32_t r) {
        const QsaPlanShape s = make_qsa_plan_shape({0u}, {r}, 8192, kPool, 512, 1);
        return std::vector<uint32_t>{s.n_new, s.n_pool, s.n_top, s.tail_len};
    };
    // Long context (n_top capped): rows 4k+3 complete a block (n_new 1, n_pool +1);
    // 4k+4 differs again (n_new back to 0); 4k+5 and 4k+6 repeat 4k+4.
    for (uint32_t k = 600; k < 640; ++k) {
        EXPECT_NE(key(4 * k + 3), key(4 * k + 2));
        EXPECT_NE(key(4 * k + 4), key(4 * k + 3));
        EXPECT_EQ(key(4 * k + 5), key(4 * k + 4));
        EXPECT_EQ(key(4 * k + 6), key(4 * k + 5));
    }
}

// Recompute mode: the input rebuilds its plan from the StepContext, so a graph
// retained across steps is refilled with the CURRENT step's rows. Checked at the
// plan level (no graph): the plan() after set_input names this step's rows.
TEST(QsaPlanInputRecompute, UsesTheStepNotTheBuild) {
    QsaPlanParams pp; pp.n_ctx_max = kCtx; pp.kpool = kPool; pp.top_blocks = 512; pp.n_pos = 1;
    QsaPlanInput in(pp);
    EXPECT_TRUE(in.recomputes());
    // No graph: the plan is built, then the upload finds no tensors and throws —
    // after plan_ was replaced, which is what this test reads.
    for (uint32_t row : {7u, 11u}) {
        const std::vector<uint32_t> slots{1u};
        const std::vector<int32_t> tokens{5}, positions{static_cast<int32_t>(row)};
        StepContext step;
        step.tokens = &tokens; step.positions = &positions; step.slots = &slots;
        EXPECT_ANY_THROW(in.set_input(step));
        EXPECT_EQ(in.plan().step_rows, (std::vector<int64_t>{static_cast<int64_t>(kCtx) + row}));
        EXPECT_EQ(in.plan().n_new, 1u);   // rows 7 and 11 each complete a block
    }
}

// One slot's pooled keys lie at even distances, so the graph can read them where they are; several slots'
// do not, and neither do spare blocks that would reach past the table's end.
TEST(QsaPlan, PooledKeysOfOneSlotAreReadInPlace) {
    const auto plan = [](std::vector<uint32_t> s, std::vector<uint32_t> r, const SlotRows& rows, uint32_t spare) { return make_qsa_plan(s, r, rows, kPool, 512, 1, spare); };
    const SlotRows two = SlotRows::equal(2, 4096, 16384);
    for (uint32_t slot : {0u, 1u}) {
        const QsaStepPlan p = plan({slot, slot}, {2402, 2403}, two, 0);
        ASSERT_EQ(p.pool_first, slot * 4096 + 3);
        for (uint32_t b = 0; b < p.n_pool; ++b) ASSERT_EQ(p.pool_rep[b], p.pool_first + b * kPool);
    }
    EXPECT_EQ(plan({0, 1}, {2403, 2403}, two, 0).pool_first, -1);   // two slots
    EXPECT_EQ(plan({0}, {2}, two, 0).pool_first, -1);               // no complete block
    const SlotRows tight = SlotRows::equal(2, 2500, 16384);         // 601 blocks and spare ones up to 768 = 3072 rows
    EXPECT_EQ(plan({0}, {2403}, tight, 256).pool_first, 3);         // the spare ones lie in the next slot, masked
    EXPECT_EQ(plan({1}, {2403}, tight, 256).pool_first, -1);        // past the end of the table
    EXPECT_EQ(plan({1}, {2403}, tight, 0).pool_first, 2503);
}

// A graph that is run again must not read another slot's keys: the plan says where they are, the graph where it looks.
TEST(QsaPlanInputRecompute, RefusesKeysTheGraphDoesNotRead) {
    const auto refusal = [](uint32_t slot, int64_t built) -> std::string {
        QsaPlanParams pp; pp.n_ctx_max = kCtx; pp.kpool = kPool; pp.top_blocks = 512; pp.n_pos = 1; pp.pool_first = built;
        QsaPlanInput in(pp);
        const std::vector<uint32_t> slots{slot}; const std::vector<int32_t> tokens{5}, positions{7};
        StepContext step; step.tokens = &tokens; step.positions = &positions; step.slots = &slots;
        try { in.set_input(step); } catch (const std::exception& e) { return e.what(); }
        return "";
    };
    const std::string other = refusal(1, 3), listed = refusal(1, -1), right = refusal(1, kCtx + 3);
    EXPECT_NE(other.find("expected pooled keys from table row 3 on"), std::string::npos) << other;
    EXPECT_NE(other.find("actual " + std::to_string(kCtx + 3)), std::string::npos) << other;
    EXPECT_NE(listed.find("table row -1"), std::string::npos) << listed;
    EXPECT_EQ(right.find("pooled keys"), std::string::npos) << right;   // goes on to the upload, which has no graph here
}

// ── Room to grow (spare_step) ────────────────────────────────────────────────

namespace {

// n tokens of `slot` from row0, 512 top blocks unless said otherwise, 256 spare blocks a step.
QsaStepPlan roomy(uint32_t slot, uint32_t row0, uint32_t n, uint32_t spare = 256, uint32_t top = 512) {
    std::vector<uint32_t> s(n, slot), r(n);
    for (uint32_t t = 0; t < n; ++t) r[t] = row0 + t;
    return make_qsa_plan(s, r, 16384, kPool, top, 1, spare);
}

}  // namespace

// One graph per number of tokens: the sizes hold from one multiple of 256 blocks to the next.
TEST(QsaPlanRoom, OneShapePerTokenCountUntilTheRoomIsUsedUp) {
    for (uint32_t n = 1; n <= 16; ++n)
        for (uint32_t row0 = 4096; row0 + n < 5120; ++row0) {   // blocks 1024..1279
            const QsaStepPlan p = roomy(1, row0, n);
            const uint32_t blocks = (row0 + n) / kPool;
            ASSERT_EQ(p.n_pool, blocks <= 1024 ? 1024u : 1280u) << "row " << row0 << " n " << n;
            ASSERT_EQ(p.n_new, (n + 3) / 4);
            ASSERT_EQ(p.n_top, 512u);
        }
}

// The real part is the exact plan's; what is added is masked, names rows the slot has written, and
// pools into the last row of the slot's open block, which no one sees before the block is complete.
TEST(QsaPlanRoom, WhatIsAddedCannotBeSeen) {
    for (uint32_t n : {1u, 3u, 5u, 8u})
        for (uint32_t row0 = 4100; row0 < 4108; ++row0) {
            const QsaStepPlan e = roomy(1, row0, n, 0), p = roomy(1, row0, n);
            EXPECT_EQ(p.step_rows, e.step_rows); EXPECT_EQ(p.tail_rows, e.tail_rows); EXPECT_EQ(p.tail_len, e.tail_len);
            ASSERT_TRUE(std::equal(e.new_rep.begin(), e.new_rep.end(), p.new_rep.begin()));
            ASSERT_TRUE(std::equal(e.new_members.begin(), e.new_members.end(), p.new_members.begin()));
            ASSERT_TRUE(std::equal(e.pool_rep.begin(), e.pool_rep.end(), p.pool_rep.begin()));
            ASSERT_TRUE(std::equal(e.pool_members.begin(), e.pool_members.end(), p.pool_members.begin()));
            for (uint32_t t = 0; t < n; ++t)
                for (uint32_t b = 0; b < p.n_pool; ++b)
                    ASSERT_EQ(kept(p.pool_mask[t * p.n_pool + b]), b < e.n_pool && kept(e.pool_mask[t * e.n_pool + b]));
            EXPECT_LE(p.n_new - e.n_new, 1u);
            for (uint32_t i = e.n_new; i < p.n_new; ++i) {
                EXPECT_EQ(p.new_rep[i], 16384 + (row0 + n) / kPool * kPool + kPool - 1);
                EXPECT_GE(p.new_rep[i], 16384 + row0 + n);   // nothing the slot has written
                EXPECT_EQ(std::count(p.pool_rep.begin(), p.pool_rep.end(), static_cast<int32_t>(p.new_rep[i])), 0);
            }
            for (uint32_t i = 0; i < p.n_new; ++i) EXPECT_EQ(p.new_pos[i], p.new_members[i * kPool] % 16384);
            EXPECT_EQ(p.pool_rep.size(), p.n_pool); EXPECT_EQ(p.pool_members.size(), p.n_pool * kPool);
            for (int32_t r : p.pool_members) ASSERT_TRUE(r >= 16384 && r < static_cast<int32_t>(16384 + row0 + n));
        }
}

// The surplus key never leaves its slot: with two slots each has its own open block, and in a context
// that ends inside a block the row stays below the slot's end (that block never completes).
TEST(QsaPlanRoom, TheSurplusKeyStaysInItsSlot) {
    const QsaStepPlan two = make_qsa_plan({0, 0, 1}, {4001, 4002, 9000}, 16384, kPool, 512, 1, 256);
    ASSERT_EQ(two.n_new, 2u);
    EXPECT_EQ(two.new_rep, (std::vector<int64_t>{4003, 16384 + 9003}));
    const QsaStepPlan done = make_qsa_plan({0, 0, 1}, {4002, 4003, 9000}, 16384, kPool, 512, 1, 256);
    EXPECT_EQ(done.new_rep, (std::vector<int64_t>{4003, 16384 + 9003}));   // slot 0 completes its block, slot 1 has the surplus one
    const QsaStepPlan edge = make_qsa_plan({0}, {4097}, /*n_ctx_max=*/4098, kPool, 512, 1, 256);
    ASSERT_EQ(edge.n_new, 1u);
    EXPECT_EQ(edge.new_rep[0], 4097);
}

// Below top_blocks n_top still grows, so a plan with room is the exact one.
TEST(QsaPlanRoom, ShortContextsStayExact) {
    const QsaStepPlan e = roomy(0, 2040, 3, 0), p = roomy(0, 2040, 3);   // 510 blocks
    EXPECT_EQ(p.n_pool, e.n_pool); EXPECT_EQ(p.n_new, e.n_new);
    EXPECT_EQ(roomy(0, 2047, 1).n_pool, 512u);
    EXPECT_EQ(roomy(0, 2051, 1).n_pool, 768u);
}

TEST(QsaPlanRoom, TheShapeAgreesWithThePlan) {
    for (uint32_t n : {1u, 2u, 7u, 16u})
        for (uint32_t row0 : {0u, 2030u, 2045u, 4090u, 8191u}) {
            std::vector<uint32_t> s(n, 1), r(n);
            for (uint32_t t = 0; t < n; ++t) r[t] = row0 + t;
            const QsaStepPlan p = make_qsa_plan(s, r, 16384, kPool, 512, 1, 256);
            const QsaPlanShape sh = make_qsa_plan_shape(s, r, 16384, kPool, 512, 1, 256);
            EXPECT_EQ(sh.n_new, p.n_new); EXPECT_EQ(sh.n_pool, p.n_pool);
            EXPECT_EQ(sh.n_top, p.n_top); EXPECT_EQ(sh.tail_len, p.tail_len);
        }
    // Two slots: room for the most blocks each of them can complete.
    const QsaPlanShape two = make_qsa_plan_shape({0, 0, 0, 0, 0, 1}, {4000, 4001, 4002, 4003, 4004, 9000}, 16384, kPool, 512, 1, 256);
    const QsaStepPlan  pl  = make_qsa_plan({0, 0, 0, 0, 0, 1}, {4000, 4001, 4002, 4003, 4004, 9000}, 16384, kPool, 512, 1, 256);
    EXPECT_EQ(two.n_new, 3u); EXPECT_EQ(pl.n_new, 3u); EXPECT_EQ(two.n_pool, pl.n_pool);
}
