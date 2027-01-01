// test_kv_cache_window.cpp — state/kv_cache_window against a model of it: row p of
// a chat holds a number made from (chat, p, layer), written as a pass writes it.
// After any walk the rows a token can see must be the chat's own. No model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/state/kv_cache_window.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

namespace {

constexpr uint32_t kLayers = 3, kWindow = 9, kPass = 6, kWide = 4;   // rows of a slot: 2 * 8 + 6 = 22

struct Desk {
    std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> cpu{ggml_backend_cpu_init(), ggml_backend_free};
    WindowKvCache kv;
    explicit Desk(uint32_t ctx = 500, uint32_t slots = 3)
        : kv(kLayers, kWindow, kPass, ctx, slots, kWide, kWide, GGML_TYPE_F32, cpu.get()) {}

    static float number(int chat, uint32_t p, uint32_t layer, bool value) {
        return static_cast<float>(chat * 100000 + static_cast<int>(p) * 10 + static_cast<int>(layer) * 2 + value);
    }
    // One pass: room, the rows of n tokens at the slot's position, then the advance.
    void feed(uint32_t slot, int chat, uint32_t n) {
        kv.make_room(slot, n);
        const uint32_t at = kv.pos(slot), local = at - kv.first_row(slot);
        ASSERT_LE(local + n, kv.rows_per_slot());
        for (uint32_t i = 0; i < n; ++i) set(slot, local + i, chat, at + i);
        kv.advance(n, slot);
    }
    void set(uint32_t slot, uint32_t local, int chat, uint32_t p) {
        for (uint32_t l = 0; l < kLayers; ++l)
            for (const bool value : {false, true}) {
                ggml_tensor* t = value ? kv.cache()->get_v_cache_tensor(l) : kv.cache()->get_k_cache_tensor(l);
                const std::vector<float> row(kWide, number(chat, p, l, value));
                ggml_backend_tensor_set(t, row.data(), slot * t->nb[2] + local * t->nb[1], t->nb[1]);
            }
    }
    // The next token of the slot sees the chat's rows, all the window allows.
    void expect_sees(uint32_t slot, int chat, uint32_t end, const std::string& where) {
        ASSERT_EQ(kv.pos(slot), end) << where;
        const uint32_t from = end > kWindow - 1 ? end - (kWindow - 1) : 0;
        ASSERT_LE(kv.first_row(slot), from) << where;
        for (uint32_t p = from; p < end; ++p)
            for (uint32_t l = 0; l < kLayers; ++l)
                for (const bool value : {false, true}) {
                    ggml_tensor* t = value ? kv.cache()->get_v_cache_tensor(l) : kv.cache()->get_k_cache_tensor(l);
                    float got = 0;
                    ggml_backend_tensor_get(t, &got, slot * t->nb[2] + (p - kv.first_row(slot)) * t->nb[1], sizeof(got));
                    ASSERT_EQ(got, number(chat, p, l, value)) << where << ", row " << p << " layer " << l;
                }
    }
};

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

}  // namespace

TEST(WindowKvCache, HoldsTheWindowOfAnyLength) {
    Desk d;
    EXPECT_EQ(d.kv.rows_per_slot(), 22u);
    std::mt19937 rng(3);
    for (uint32_t end = 0; end < 400;) {
        const uint32_t n = 1 + rng() % kPass;
        d.feed(1, 7, n);
        end += n;
        d.expect_sees(1, 7, end, "after " + std::to_string(end));
    }
}

TEST(WindowKvCache, AShortContextKeepsEveryRow) {
    Desk d(/*ctx=*/20);
    EXPECT_EQ(d.kv.rows_per_slot(), 20u);
    for (int i = 0; i < 20; ++i) d.feed(0, 1, 1);
    EXPECT_EQ(d.kv.first_row(0), 0u);
    d.kv.set_pos(3, 0);   // any rewind is free
    d.expect_sees(0, 1, 3, "rewound");
}

TEST(WindowKvCache, RewindsAsFarAsItsRowsReachAndRefusesFurther) {
    Desk d;
    for (int i = 0; i < 10; ++i) d.feed(0, 1, 6);   // 60 rows
    d.kv.make_room(0, 6);
    d.feed(0, 1, 6);
    const uint32_t first = d.kv.first_row(0);
    ASSERT_GT(first, 0u);
    d.kv.set_pos(first + kWindow - 1, 0);
    d.expect_sees(0, 1, first + kWindow - 1, "the furthest rewind");
    const std::string m = refusal([&] { d.kv.set_pos(first + kWindow - 2, 0); });
    EXPECT_NE(m.find("rewind to " + std::to_string(first + kWindow - 2)), std::string::npos) << m;
    EXPECT_NE(m.find("rows from " + std::to_string(first) + " on"), std::string::npos) << m;
    EXPECT_NE(refusal([&] { d.kv.set_pos(100, 0); }).find("position 100"), std::string::npos) << "forward";
    EXPECT_NE(refusal([&] { d.kv.make_room(0, 15); }).find("at most 14, actual 15"), std::string::npos) << "a pass too wide";
}

// A landed guess from a side branch: the rows of positions p, p + 2 become p, p + 1. Also when the chat is longer than the rows.
TEST(WindowKvCache, ACopiedRowTakesThePlaceOfAnother) {
    for (const uint32_t before : {4u, 120u}) {
        Desk d;
        for (uint32_t at = 0; at < before; at += 4) d.feed(1, 7, 4);
        d.kv.make_room(1, 3);
        const uint32_t at = d.kv.pos(1), local = at - d.kv.first_row(1);
        d.set(1, local, 7, at);
        d.set(1, local + 1, 9, at + 1);   // the option that was not drawn
        d.set(1, local + 2, 7, at + 1);   // the one that was
        d.kv.advance(3, 1);
        d.kv.copy_row(1, at + 2, at + 1);
        d.kv.set_pos(at + 2, 1);
        d.expect_sees(1, 7, at + 2, "after " + std::to_string(before));
        EXPECT_THROW(d.kv.copy_row(1, at + 2, at), std::runtime_error) << "a row that is gone";
        if (d.kv.first_row(1) > 0) EXPECT_THROW(d.kv.copy_row(1, at, d.kv.first_row(1) - 1), std::runtime_error);
    }
}

TEST(WindowKvCache, ACheckpointBringsTheRowsBackIntoAnySlot) {
    Desk d;
    for (int i = 0; i < 5; ++i) d.feed(0, 1, 6);
    const CheckpointId early = d.kv.checkpoint(0);   // at 30
    for (int i = 0; i < 20; ++i) d.feed(0, 1, 6);
    EXPECT_NE(refusal([&] { d.kv.set_pos(30, 0); }), "");
    d.kv.restore(early);
    d.kv.set_pos(30, 0);
    d.expect_sees(0, 1, 30, "back in its slot");
    for (int i = 0; i < 9; ++i) d.feed(2, 5, 4);
    d.kv.clone_slot(0, 2, 30);
    d.kv.restore_into(early, 2);
    d.expect_sees(2, 1, 30, "in another slot");
    d.feed(2, 1, 6);
    d.expect_sees(2, 1, 36, "and on");
    d.expect_sees(0, 1, 30, "the first slot is untouched");
    EXPECT_LE(d.kv.checkpoint_bytes(), size_t{2 * kLayers * kWide * 4 * (kWindow - 1)});
    d.kv.release(early);
    EXPECT_NE(refusal([&] { d.kv.release(early); }).find("released"), std::string::npos);
    EXPECT_NE(refusal([&] { d.kv.restore(early); }).find("released"), std::string::npos);
}

TEST(WindowKvCache, ACloneOfRowsGivenUpNeedsACheckpoint) {
    Desk d;
    for (int i = 0; i < 20; ++i) d.feed(0, 1, 6);
    d.kv.clone_slot(0, 1, 118);
    d.expect_sees(1, 1, 118, "rows still there");
    d.kv.clone_slot(0, 1, 40);
    EXPECT_NE(refusal([&] { d.kv.set_pos(40, 1); }).find("actual none"), std::string::npos);
    EXPECT_NE(refusal([&] { d.kv.checkpoint(1); }), "");
}

// Nodes of any size, loaded one after the other, leave the slot as if it had been fed.
TEST(WindowKvCache, AChainOfSpansIsTheFedSlot) {
    for (const std::vector<uint32_t>& ends : {std::vector<uint32_t>{5}, {50, 53, 60}, {8, 9, 10, 11, 90}, {30, 38, 39, 200, 203}}) {
        Desk from, to;
        to.feed(2, 9, 3);   // something else was there
        uint32_t begin = 0;
        for (const uint32_t end : ends) {
            while (from.kv.pos(0) < end) from.feed(0, 4, std::min(kPass, end - from.kv.pos(0)));
            std::vector<uint8_t> bytes(from.kv.span_bytes(begin, end));
            EXPECT_LE(bytes.size(), from.kv.checkpoint_bytes()) << "never more than the window";
            from.kv.read_rows(0, begin, end, bytes.data());
            to.kv.write_rows(2, begin, end, bytes.data());
            to.expect_sees(2, 4, end, "node [" + std::to_string(begin) + ", " + std::to_string(end) + ")");
            begin = end;
        }
        to.feed(2, 4, 6);
        to.expect_sees(2, 4, begin + 6, "and on");
        EXPECT_NE(refusal([&] { std::vector<uint8_t> b(from.kv.span_bytes(0, begin + 1)); from.kv.read_rows(0, 0, begin + 1, b.data()); }), "");
    }
}

// engine/worst_case_reserve steps over a whole context that no pass wrote.
TEST(WindowKvCache, AMemoryPlanStepsOverRowsNobodyWrote) {
    Desk d;
    d.kv.advance(499, 0);
    EXPECT_EQ(d.kv.pos(0), 499u);
    d.kv.make_room(0, 1);
    EXPECT_NE(refusal([&] { d.kv.checkpoint(0); }), "") << "nothing to save";
    d.kv.clear_slot(0);
    d.feed(0, 2, 5);
    d.expect_sees(0, 2, 5, "after the plan");
}
