// FeatureRing range logic: which positions of a slot's ring are right.
#include <gtest/gtest.h>

#include "state/feature_ring.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

constexpr uint32_t R = 16;

TEST(FeatureRingRange, AppendsGrowTheRange) {
    FeatureRingRange g;
    g.write(0, 5, R);
    g.write(5, 6, R);
    EXPECT_EQ(g.lo, 0u);
    EXPECT_EQ(g.hi, 6u);
}

TEST(FeatureRingRange, AGapStartsOver) {
    FeatureRingRange g;
    g.write(0, 4, R);
    g.write(10, 12, R);
    EXPECT_EQ(g.lo, 10u);
    EXPECT_EQ(g.hi, 12u);
}

TEST(FeatureRingRange, OldRowsFallOffAfterWrapping) {
    FeatureRingRange g;
    for (uint32_t a = 0; a < 40; a += 8) g.write(a, a + 8, R);
    EXPECT_EQ(g.lo, 40u - R);
    EXPECT_EQ(g.hi, 40u);
}

TEST(FeatureRingRange, ARewindDoesNotBringBackOverwrittenRows) {
    FeatureRingRange g;
    for (uint32_t a = 0; a < 40; a += 8) g.write(a, a + 8, R);
    g.rewind(30);
    EXPECT_EQ(g.hi, 30u);
    EXPECT_EQ(g.lo, 24u);
    g.write(30, 33, R);
    EXPECT_EQ(g.hi, 33u);
    EXPECT_EQ(g.lo, 24u);   // rows below 40 - R were overwritten by the rows up to 40
}

TEST(FeatureRingRange, AWriteBelowTheRangeStartsItThere) {
    FeatureRingRange g;
    for (uint32_t a = 0; a < 80; a += 8) g.write(a, a + 8, R);
    g.rewind(10);
    EXPECT_TRUE(g.empty());
    g.write(10, 12, R);
    EXPECT_EQ(g.lo, 10u);   // only the rows just written are right
    EXPECT_EQ(g.hi, 12u);
}

TEST(FeatureRingRange, TheConsumedMarkFollowsRewritesDown) {
    FeatureRingRange g;
    g.write(0, 10, R);
    g.consumed = 10;
    g.write(10, 12, R);
    EXPECT_EQ(g.consumed, 10u);
    g.rewind(7);
    EXPECT_EQ(g.consumed, 7u);
    g.write(7, 9, R);
    EXPECT_EQ(g.consumed, 7u);
}

TEST(FeatureRingRange, AWriteWiderThanTheRingIsRefused) {
    FeatureRingRange g;
    EXPECT_THROW(g.write(0, R + 1, R), std::runtime_error);
}

TEST(FeatureRingRange, ADeepRewindDoesNotStarveLaterWrites) {
    FeatureRingRange g;
    for (uint32_t a = 0; a < 200; a += 8) g.write(a, a + 8, R);
    g.rewind(50);   // far more than R back: every row below is overwritten
    for (uint32_t a = 50; a < 62; ++a) g.write(a, a + 1, R);
    EXPECT_EQ(g.lo, 50u);
    EXPECT_EQ(g.hi, 62u);
}

// Against a model that remembers which position every column holds. A gap or a
// clear forgets all of it; a rewind forgets the positions at and above it.
TEST(FeatureRingRange, MatchesABruteForceModelOfTheColumns) {
    std::mt19937 rng(7);
    auto pick = [&](uint32_t n) { return std::uniform_int_distribution<uint32_t>(0, n - 1)(rng); };
    for (int run = 0; run < 2000; ++run) {
        FeatureRingRange g;
        std::vector<int64_t> column(R, -1);
        uint32_t hi = 0;
        auto forget_from = [&](int64_t p) {
            for (int64_t& c : column)
                if (c >= p) c = -1;
        };
        for (int op = 0; op < 300; ++op) {
            const uint32_t kind = pick(20);
            if (kind == 0) {
                g.clear();
                forget_from(0);
                hi = 0;
            } else if (kind < 5) {
                const uint32_t back = pick(kind == 1 ? 4 * R : R);
                const uint32_t r = hi > back ? hi - back : 0;
                g.rewind(r);
                forget_from(r);
                hi = std::min(hi, r);
            } else {
                const uint32_t a = hi + (kind == 5 ? 1 + pick(2 * R) : 0);
                const uint32_t b = a + 1 + pick(R);
                if (a > hi) forget_from(0);
                g.write(a, b, R);
                for (uint32_t p = a; p < b; ++p) column[p % R] = p;
                hi = b;
            }
            uint32_t lo = hi;
            while (lo > 0 && column[(lo - 1) % R] == static_cast<int64_t>(lo - 1)) --lo;
            ASSERT_EQ(g.hi, hi) << "run " << run << " op " << op;
            if (lo == hi) ASSERT_TRUE(g.empty()) << "run " << run << " op " << op;
            else ASSERT_EQ(g.lo, lo) << "run " << run << " op " << op;
        }
    }
}

struct Cpu {
    ggml_backend_t b = ggml_backend_cpu_init();
    ~Cpu() { ggml_backend_free(b); }
};

TEST(FeatureRing, SlotsHaveTheirOwnColumnsAndRanges) {
    Cpu cpu;
    FeatureRing r(2, 4, R, 2, cpu.b);
    EXPECT_EQ(r.layer(1)->ne[0], 4);
    EXPECT_EQ(r.layer(1)->ne[1], 2 * R);
    EXPECT_EQ(r.column(0, R + 3), 3);
    EXPECT_EQ(r.column(1, 3), R + 3);
    r.write(0, 0, 5);
    EXPECT_EQ(r.range(0).hi, 5u);
    EXPECT_EQ(r.range(1).hi, 0u);
    r.clear(0);
    EXPECT_TRUE(r.range(0).empty());
}

TEST(FeatureRing, AWideWriteKeepsOnlyTheLastRows) {
    Cpu cpu;
    FeatureRing r(1, 4, R, 1, cpu.b);
    r.write(0, 0, 100);
    EXPECT_EQ(r.range(0).lo, 100u - R);
    EXPECT_EQ(r.range(0).hi, 100u);
}

TEST(FeatureRing, ACopiedRowMovesInEveryLayerOfItsSlotAlone) {
    Cpu cpu;
    FeatureRing r(2, 4, R, 2, cpu.b);
    const auto cell = [&](uint32_t layer, int64_t column) {
        ggml_fp16_t x[4];
        ggml_backend_tensor_get(r.layer(layer), x, static_cast<size_t>(column) * r.layer(layer)->nb[1], sizeof(x));
        return ggml_fp16_to_fp32(x[3]);
    };
    for (uint32_t layer = 0; layer < 2; ++layer)
        for (int64_t c = 0; c < 2 * R; ++c) {
            const std::vector<ggml_fp16_t> x(4, ggml_fp32_to_fp16(static_cast<float>(100 * layer + c)));
            ggml_backend_tensor_set(r.layer(layer), x.data(), static_cast<size_t>(c) * r.layer(layer)->nb[1], x.size() * sizeof(x[0]));
        }
    r.write(1, 0, R + 3);   // positions R + 1 and R + 2 lie in columns 1 and 2
    r.mark_consumed(1, R + 1);
    r.copy_row(1, R + 2, R + 1);
    for (uint32_t layer = 0; layer < 2; ++layer) {
        EXPECT_EQ(cell(layer, R + 1), 100.0f * static_cast<float>(layer) + R + 2);
        EXPECT_EQ(cell(layer, R + 2), 100.0f * static_cast<float>(layer) + R + 2);
        EXPECT_EQ(cell(layer, 1), 100.0f * static_cast<float>(layer) + 1) << "the other slot";
    }
    EXPECT_THROW(r.copy_row(1, R + 3, R + 1), std::runtime_error) << "not written";
    EXPECT_THROW(r.copy_row(1, R + 2, R), std::runtime_error) << "read already";
}

TEST(FeatureRing, ASlotOutOfRangeIsRefused) {
    Cpu cpu;
    FeatureRing r(1, 4, R, 2, cpu.b);
    EXPECT_THROW(r.write(2, 0, 1), std::runtime_error);
}

TEST(FeatureRing, TheElementTypeIsTheOneAskedFor) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    {
        FeatureRing f16(1, 64, 8, 2, cpu);
        FeatureRing f32(1, 64, 8, 2, cpu, GGML_TYPE_F32);
        EXPECT_EQ(f16.layer(0)->type, GGML_TYPE_F16);
        EXPECT_EQ(f32.layer(0)->type, GGML_TYPE_F32);
        EXPECT_EQ(f32.layer(0)->ne[1], 16);
        EXPECT_GT(f32.bytes(), f16.bytes());
    }
    ggml_backend_free(cpu);
}
