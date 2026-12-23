// test_kept_graphs.cpp — models/kept_graphs on the CPU backend. No model file.

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "../../src/models/kept_graphs.h"

#include "ggml-cpu.h"

namespace {

constexpr size_t kArena = 1024 * 1024 * 4;

// y = a·x + key, n numbers.
void build(KeptGraphs::Entry& e, int64_t n, float add) {
    e.arena.reset();
    ggml_context* ctx = e.arena.ctx();
    ggml_cgraph* gf = e.arena.new_graph();
    ggml_tensor* x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(x);
    ggml_set_name(x, "x");
    ggml_tensor* y = ggml_scale_bias(ctx, x, 2.0f, add);
    ggml_set_output(y);
    ggml_set_name(y, "y");
    ggml_build_forward_expand(gf, y);
    ggml_backend_sched_reset(e.sched);
    ASSERT_TRUE(ggml_backend_sched_alloc_graph(e.sched, gf));
    e.gf = gf;
}

std::vector<float> run(KeptGraphs::Entry& e, int64_t n, float x0) {
    const std::vector<float> x(static_cast<size_t>(n), x0);
    ggml_backend_tensor_set(ggml_graph_get_tensor(e.gf, "x"), x.data(), 0, x.size() * sizeof(float));
    EXPECT_EQ(ggml_backend_sched_graph_compute(e.sched, e.gf), GGML_STATUS_SUCCESS);
    std::vector<float> y(x.size());
    ggml_backend_tensor_get(ggml_graph_get_tensor(e.gf, "y"), y.data(), 0, y.size() * sizeof(float));
    return y;
}

struct Backend {
    ggml_backend_t be = ggml_backend_cpu_init();
    ~Backend() { ggml_backend_free(be); }
};

}  // namespace

// Three graphs of different sizes, run in turns: each keeps its own memory and results.
TEST(KeptGraphs, KeptGraphsRunAgainWithNewInputs) {
    Backend b;
    KeptGraphs kept({b.be}, 3, kArena);
    for (int round = 0; round < 4; ++round)
        for (int64_t n : {8, 64, 1000}) {
            KeptGraphs::Entry& e = kept.take(DecodeShapeKey{{n}});
            ASSERT_EQ(e.gf != nullptr, round > 0) << "round " << round << ", n " << n;
            if (!e.gf) build(e, n, static_cast<float>(n));
            for (float y : run(e, n, static_cast<float>(round))) ASSERT_EQ(y, 2.0f * round + n);
        }
    EXPECT_EQ(kept.misses(), 3u);
    EXPECT_EQ(kept.hits(), 9u);
    EXPECT_GT(kept.bytes(), 3 * kArena);
}

TEST(KeptGraphs, TheLeastRecentlyUsedOneMakesRoom) {
    Backend b;
    KeptGraphs kept({b.be}, 2, kArena);
    const auto use = [&](int64_t n) {
        KeptGraphs::Entry& e = kept.take(DecodeShapeKey{{n}});
        const bool hit = e.gf != nullptr;
        if (!hit) build(e, n, 0.0f);
        EXPECT_EQ(run(e, n, 3.0f).back(), 6.0f);
        return hit;
    };
    EXPECT_FALSE(use(1)); EXPECT_FALSE(use(2));
    EXPECT_TRUE(use(1));                          // 2 is the older one now
    EXPECT_FALSE(use(3));                         // takes 2's place
    EXPECT_TRUE(use(1)); EXPECT_FALSE(use(2)); EXPECT_FALSE(use(3));
}

// A build that never finished is not a hit the next time.
TEST(KeptGraphs, AnEntryWithoutAGraphIsBuiltAgain) {
    Backend b;
    KeptGraphs kept({b.be}, 2, kArena);
    EXPECT_EQ(kept.take(DecodeShapeKey{{5}}).gf, nullptr);
    EXPECT_EQ(kept.take(DecodeShapeKey{{5}}).gf, nullptr);
    EXPECT_EQ(kept.hits(), 0u);
}

TEST(KeptGraphs, RefusesNothingToKeep) {
    Backend b;
    EXPECT_THROW(KeptGraphs({b.be}, 0, kArena), std::runtime_error);
    EXPECT_THROW(KeptGraphs({}, 2, kArena), std::runtime_error);
}
