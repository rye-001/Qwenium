// test_slot_rows.cpp — slots with room of their own (state/slot_rows): the layout,
// the tables that move with it (simple_kv_cache::move_rows), the QSA plan over it and
// its guard, and the attention, which must not notice. No model file.

#include <gtest/gtest.h>

#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

#include "../../src/graph_inputs/qsa_plan_input.h"
#include "../../src/layers/qsa.h"
#include "../../src/session/snapshot_io.h"
#include "../../src/state/kv_cache_simple.h"
#include "../../src/state/slot_rows.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace {

std::vector<ggml_backend_t> backends() {
    std::vector<ggml_backend_t> b{ggml_backend_cpu_init()};
#ifdef GGML_USE_METAL
    if (ggml_backend_t m = ggml_backend_metal_init()) b.push_back(m);
#endif
    return b;
}

std::vector<uint8_t> noise(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<uint8_t> v(n);
    for (uint8_t& x : v) x = static_cast<uint8_t>(g());
    return v;
}

}  // namespace

TEST(SlotRows, SlotsLieOneAfterTheOther) {
    const SlotRows full = SlotRows::equal(3, 100, 100);
    EXPECT_EQ(full.first, (std::vector<int64_t>{0, 100, 200}));   // slot * n_ctx_max
    EXPECT_EQ(full.total(), 300);
    const SlotRows a = SlotRows::equal(3, 16, 100), b = a.with_room(1, 48);
    EXPECT_EQ(b.first, (std::vector<int64_t>{0, 16, 64}));
    EXPECT_EQ(b.total(), 80);
    EXPECT_EQ(b.version, a.version + 1);
    EXPECT_THROW(a.with_room(3, 16), std::runtime_error);
    EXPECT_THROW(a.with_room(0, 0), std::runtime_error);
    EXPECT_THROW(a.with_room(0, 101), std::runtime_error);
}

// Forty random changes of the room: every slot keeps the rows both layouts have, byte for byte, new rows
// are zero, and no slot sees another's. Tables large enough that the move runs on several threads.
TEST(MoveRows, EverySlotKeepsItsRows) {
    for (ggml_backend_t be : backends()) {
        constexpr uint32_t Slots = 3, Ctx = 4096, Step = 512;
        for (uint32_t v_dim : {512u, 0u}) {
            simple_kv_cache c(2, Ctx, Slots, 512, v_dim, GGML_TYPE_F16, GGML_TYPE_F16, be);
            const size_t row = c.row_bytes();
            SlotRows at = SlotRows::equal(Slots, Step, Ctx);
            c.move_rows(at, /*keep=*/false);
            EXPECT_EQ(c.memory_bytes(), row * Slots * Step);
            // What each slot should hold, row by row (a row range is laid out layer by layer: compare single rows).
            std::vector<std::map<uint32_t, std::vector<uint8_t>>> want(Slots);
            std::mt19937 g(7);
            for (int change = 0; change < 40; ++change) {
                const uint32_t w = g() % Slots, r = g() % at.room[w];
                want[w][r] = noise(row, static_cast<uint32_t>(g()));
                c.write_rows(w, r, r + 1, want[w][r].data());
                const uint32_t s = g() % Slots, room = Step * (1 + g() % (Ctx / Step));
                at = at.with_room(s, room);
                c.move_rows(at, /*keep=*/true);
                for (auto it = want[s].begin(); it != want[s].end();) it = it->first >= room ? want[s].erase(it) : std::next(it);
                ASSERT_EQ(c.memory_bytes(), row * static_cast<size_t>(at.total()));
                std::vector<uint8_t> got(row);
                const std::vector<uint8_t> zero(row, 0);
                for (uint32_t q = 0; q < Slots; ++q) {
                    for (const auto& [r2, bytes] : want[q]) {
                        c.read_rows(q, r2, r2 + 1, got.data());
                        ASSERT_EQ(got, bytes) << "slot " << q << " row " << r2 << " after change " << change;
                    }
                    const uint32_t last = at.room[q] - 1;
                    if (!want[q].count(last)) {
                        c.read_rows(q, last, last + 1, got.data());
                        ASSERT_EQ(got, zero) << "slot " << q << " row " << last;
                    }
                }
            }
        }
        ggml_backend_free(be);
    }
}

TEST(MoveRows, CopiesBetweenSlotsAndSnapshotsFollowTheLayout) {
    ggml_backend_t be = ggml_backend_cpu_init();
    simple_kv_cache c(2, 64, 2, 32, 16, GGML_TYPE_F16, GGML_TYPE_F16, be);
    c.move_rows(SlotRows::equal(2, 8, 64), false);
    c.move_rows(c.rows().with_room(0, 24), true);
    const size_t row = c.row_bytes();
    const std::vector<uint8_t> in = noise(row * 20, 3);
    c.write_rows(0, 0, 20, in.data());
    c.set_pos(20, 0);
    std::vector<uint8_t> got(row * 8), want(row * 8);
    c.clone_slot(0, 1, 8);
    c.read_rows(0, 0, 8, want.data());
    c.read_rows(1, 0, 8, got.data());
    EXPECT_EQ(got, want);
    EXPECT_THROW(c.clone_slot(0, 1, 9), std::runtime_error);        // slot 1 has room for 8
    EXPECT_THROW(c.read_rows(1, 0, 9, got.data()), std::runtime_error);
    EXPECT_THROW(c.write_rows(1, 8, 9, got.data()), std::runtime_error);
    qinf::session::SnapshotWriter w;
    c.serialize_slot(w, 0);
    qinf::session::SnapshotReader small(w.buffer().data(), w.buffer().size());
    EXPECT_THROW(c.deserialize_slot(small, 1), std::runtime_error);  // 20 rows into room for 8
    c.move_rows(c.rows().with_room(1, 24), true);
    qinf::session::SnapshotReader r(w.buffer().data(), w.buffer().size());
    c.deserialize_slot(r, 1);
    std::vector<uint8_t> all(row * 20), all1(row * 20);
    c.read_rows(0, 0, 20, all.data());
    c.read_rows(1, 0, 20, all1.data());
    EXPECT_EQ(all, all1);
    ggml_backend_free(be);
}

// The calls that compute slot * n_ctx_max themselves would read another slot's rows: they refuse.
TEST(MoveRows, CallsOfTheFirstLayoutRefuse) {
    ggml_backend_t be = ggml_backend_cpu_init();
    simple_kv_cache c(1, 64, 2, 16, 16, GGML_TYPE_F32, GGML_TYPE_F32, be);
    ggml_init_params p{16 * ggml_tensor_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);
    EXPECT_NO_THROW(c.get_k(ctx, 0, 4, 1));
    c.move_rows(SlotRows::equal(2, 8, 64), false);
    EXPECT_THROW(c.get_k(ctx, 0, 4, 1), std::runtime_error);
    EXPECT_THROW(c.get_v(ctx, 0, 4, 1), std::runtime_error);
    EXPECT_THROW(c.gather_k_single(ctx, 0, 1, 4), std::runtime_error);
    EXPECT_THROW(c.set_rows_k(ctx, nullptr, 0, nullptr), std::runtime_error);
    EXPECT_THROW(c.move_rows(SlotRows::equal(3, 8, 64), true), std::runtime_error);
    EXPECT_THROW(c.move_rows(SlotRows::equal(2, 8, 32), true), std::runtime_error);
    ggml_free(ctx);
    ggml_backend_free(be);
}

// A plan over a layout is the plan of full slots with every row number moved to where its slot begins.
TEST(SlotRowsPlan, OnlyTheRowNumbersMove) {
    const SlotRows at = SlotRows::equal(3, 16, 100).with_room(1, 48);
    const std::vector<uint32_t> slots{1, 1, 1, 2}, rows{38, 39, 40, 9};
    const QsaStepPlan a = make_qsa_plan(slots, rows, 100u, 4, 512, 1), b = make_qsa_plan(slots, rows, at, 4, 512, 1);
    const auto moved = [&](int64_t r) { return at.first[static_cast<size_t>(r / 100)] + r % 100; };
    ASSERT_EQ(a.step_rows.size(), b.step_rows.size());
    for (size_t i = 0; i < a.step_rows.size(); ++i) EXPECT_EQ(b.step_rows[i], moved(a.step_rows[i]));
    ASSERT_EQ(a.pool_members.size(), b.pool_members.size());
    for (size_t i = 0; i < a.pool_members.size(); ++i) EXPECT_EQ(b.pool_members[i], moved(a.pool_members[i]));
    for (size_t i = 0; i < a.new_rep.size(); ++i) EXPECT_EQ(b.new_rep[i], moved(a.new_rep[i]));
    for (size_t i = 0; i < a.tail_rows.size(); ++i) EXPECT_EQ(b.tail_rows[i], moved(a.tail_rows[i]));
    EXPECT_EQ(a.new_pos, b.new_pos);          // positions are the slot's own, wherever it lies
    EXPECT_EQ(a.pool_mask, b.pool_mask);
    EXPECT_EQ(a.tail_mask, b.tail_mask);
    EXPECT_EQ(b.misfit, -1);
    EXPECT_EQ(make_qsa_plan({0}, {15}, at, 4, 512, 1).misfit, -1);
    EXPECT_EQ(make_qsa_plan({0}, {16}, at, 4, 512, 1).misfit, 0);
    EXPECT_EQ(make_qsa_plan({0, 2}, {3, 16}, at, 4, 512, 1).misfit, 2);
}

// The last line of defence: whatever pass forgot to ask for room, nothing is uploaded, so nothing runs.
TEST(SlotRowsPlan, ARowPastItsSlotsRoomOrAnOldGraphIsNeverUploaded) {
    SlotRows live = SlotRows::equal(2, 16, 64);
    const auto upload = [&](const QsaStepPlan& shape, QsaPlanInput&& input) {
        ggml_backend_t be = ggml_backend_cpu_init();
        ggml_init_params p{64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* ctx = ggml_init(p);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        build_qsa_plan_tensors(ctx, gf, shape);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        StepContext step; step.gf = gf;
        std::string what;
        try { input.set_input(step); } catch (const std::exception& e) { what = e.what(); }
        ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be);
        return what;
    };
    const QsaStepPlan fits = make_qsa_plan({0}, {15}, live, 4, 512, 1), past = make_qsa_plan({0}, {16}, live, 4, 512, 1);
    EXPECT_EQ(upload(fits, QsaPlanInput(fits, &live)), "");
    EXPECT_NE(upload(past, QsaPlanInput(past, &live)).find("slot 0 writes past its end"), std::string::npos);
    EXPECT_NE(upload(past, QsaPlanInput(past)).find("slot 0 writes past its end"), std::string::npos);
    QsaPlanInput old(fits, &live);
    live = live.with_room(1, 32);              // the tables moved after the graph was built
    EXPECT_NE(upload(fits, std::move(old)).find("layout 1"), std::string::npos);
}

// Two conversations, one slot full from the start and one that grows and shrinks around them: every output
// bit is the same, on the CPU and on Metal. Steps of many widths, room asked for exactly when needed.
TEST(SlotRowsAttention, GrowingSlotsGiveTheBitsOfFullOnes) {
    constexpr int E = 64, D = 32, H = 4, Hkv = 2, Di = 128, Hi = 4, Pool = 4, Top = 6;
    constexpr uint32_t Ctx = 256, Step = 16;
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    const auto random = [&](int64_t n, float s) { std::vector<float> v(static_cast<size_t>(n)); for (float& x : v) x = s * normal(rng); return v; };
    const auto wq = random(E * 2 * H * D, .2f), wk = random(E * Hkv * D, .2f), wv = random(E * Hkv * D, .2f), wo = random(H * D * E, .1f),
               iq = random(E * Hi * Di, .2f), ik = random(E * Di, .2f), ones = std::vector<float>(Di, 1.f);
    for (ggml_backend_t be : backends()) {
        struct Tables { simple_kv_cache kv, ix; };
        const auto tables = [&] { return Tables{{1, Ctx, 2, Hkv * D, Hkv * D, GGML_TYPE_F16, GGML_TYPE_F16, be}, {1, Ctx, 2, Di, 0, GGML_TYPE_F16, GGML_TYPE_F16, be}}; };
        Tables full = tables(), grow = tables();
        SlotRows at = SlotRows::equal(2, Step, Ctx);
        grow.kv.move_rows(at, false);
        grow.ix.move_rows(at, false);
        const auto step = [&](Tables& t, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& rows, const std::vector<float>& xs) {
            const int T = static_cast<int>(slots.size());
            const SlotRows& layout = t.kv.rows();
            const QsaStepPlan plan = make_qsa_plan(slots, rows, layout, Pool, Top, 1);
            ggml_init_params p{2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
            ggml_context* ctx = ggml_init(p);
            const auto t2 = [&](int a, int b) { return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b); };
            const auto t1 = [&](int a) { return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a); };
            ggml_tensor* x = t2(E, T);
            QsaAttnWeights w{t2(E, 2 * H * D), t1(D), t2(E, Hkv * D), t1(D), t2(E, Hkv * D), t2(H * D, E), t2(E, Hi * Di), t2(E, Di), t1(Di), t1(Di)};
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            ggml_cgraph* gf = ggml_new_graph(ctx);
            const QsaPlanTensors pt = build_qsa_plan_tensors(ctx, gf, plan);
            const QsaAttnParams hp{D, H, Hkv, D, Hi, Di, 10000.0f, static_cast<int>(Ctx), 1e-6f, MRopeSections{}};
            ggml_tensor* out = build_qsa_attention(ctx, gf, x, w, hp, t.kv.get_k_cache_tensor(0), t.kv.get_v_cache_tensor(0), t.ix.get_k_cache_tensor(0), pt, pos, 0);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            const auto set = [](ggml_tensor* to, const std::vector<float>& v) { ggml_backend_tensor_set(to, v.data(), 0, ggml_nbytes(to)); };
            set(x, xs); set(w.q, wq); set(w.k, wk); set(w.v, wv); set(w.out, wo); set(w.idx_q, iq); set(w.idx_k, ik);
            set(w.q_norm, ones); set(w.k_norm, ones); set(w.idx_q_norm, ones); set(w.idx_k_norm, ones);
            const std::vector<int32_t> positions(rows.begin(), rows.end());
            ggml_backend_tensor_set(pos, positions.data(), 0, ggml_nbytes(pos));
            StepContext sc; sc.gf = gf;
            QsaPlanInput(plan, &layout).set_input(sc);
            EXPECT_EQ(ggml_backend_graph_compute(be, gf), GGML_STATUS_SUCCESS);
            std::vector<float> got(static_cast<size_t>(E * T));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return got;
        };
        uint32_t len[2] = {0, 0};
        int moves = 0;
        for (int i = 0; i < 60; ++i) {
            if (i == 35) {   // slot 0 starts a new, short conversation and gives its room back
                len[0] = 0;
                at = at.with_room(0, Step);
                grow.kv.move_rows(at, true); grow.ix.move_rows(at, true);
            }
            std::vector<uint32_t> slots, rows;
            const int which = i % 3;   // slot 0, slot 1, both
            for (uint32_t s = 0; s < 2; ++s) {
                if (which != 2 && which != static_cast<int>(s)) continue;
                const uint32_t n = 1 + rng() % (which == 2 ? 3 : 7);
                for (uint32_t k = 0; k < n; ++k) { slots.push_back(s); rows.push_back(len[s] + k); }
                len[s] += n;
                const uint32_t need = (len[s] + Step - 1) / Step * Step;
                if (need > at.room[s]) { at = at.with_room(s, need); grow.kv.move_rows(at, true); grow.ix.move_rows(at, true); ++moves; }
            }
            const std::vector<float> xs = random(E * static_cast<int64_t>(slots.size()), 1.f);
            const std::vector<float> a = step(full, slots, rows, xs), b = step(grow, slots, rows, xs);
            ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << ggml_backend_name(be) << " step " << i;
        }
        EXPECT_GE(moves, 8);
        ggml_backend_free(be);
    }
}
