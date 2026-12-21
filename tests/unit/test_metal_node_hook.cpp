// test_metal_node_hook.cpp — ggml patch 0009, the Metal node hook (ggml-metal.h), on small synthetic
// graphs. No model file. Skips when there is no Metal backend.
//
// The hook adds a number to the data of every node whose name starts with "hook." when the node's
// result is readable, on the service thread. A graph's expected output is computed on the host.
// Checked: the result equals the plain result with the hook's effect applied; the hook runs once per
// matched node, on another thread, in graph order; a consumer through a view; two matches before a
// consumer; a match with no consumer (read back by get_tensor_async and by a plain get after
// synchronize); a 3 s hook (no failure, no deadlock); several graphs in a row without a synchronize;
// a long chain between the match and the consumer (command buffers cut every 256 nodes, an add chain
// fusion across the cut); hook removed = the old path; abort callback and spin/sleep make no
// difference to the result.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#ifdef GGML_USE_METAL
namespace {

constexpr int N = 4096;

struct HookState {
    std::atomic<int> runs{0};
    std::atomic<int> spin_calls{0};
    std::atomic<int> off_thread{0};
    std::atomic<int> sleep_ms{0};      // run() sleeps this long
    std::atomic<bool> spin{false};
    std::thread::id main_id = std::this_thread::get_id();
    std::vector<std::string> order;    // names, in the order run() saw them (service thread only)
};

float add_of(const char* name) {   // "hook.<k>": 1000 for k=0 or 1, 10 for 2, 100 for 3
    switch (name[5]) {
        case '2': return 10.0f;
        case '3': return 100.0f;
        default:  return 1000.0f;
    }
}

// A view of a node inherits its name ("hook.0 (view)"): not a node of its own.
bool hook_match(const ggml_tensor* t, void*) { return !t->view_src && std::strncmp(t->name, "hook.", 5) == 0; }
void hook_run(ggml_tensor* t, void* ud) {
    auto* s = static_cast<HookState*>(ud);
    if (std::this_thread::get_id() == s->main_id) s->off_thread.fetch_add(0); else s->off_thread.fetch_add(1);
    if (s->sleep_ms.load() > 0) std::this_thread::sleep_for(std::chrono::milliseconds(s->sleep_ms.load()));
    float* d = static_cast<float*>(t->data);
    const float a = add_of(t->name);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] += a;
    s->order.push_back(t->name);
    s->runs.fetch_add(1);
}
bool hook_spin(void* ud) {
    auto* s = static_cast<HookState*>(ud);
    s->spin_calls.fetch_add(1);
    return s->spin.load();
}

class NodeHook : public ::testing::Test {
protected:
    void SetUp() override {
        be_ = ggml_backend_metal_init();
        if (!be_) GTEST_SKIP() << "no Metal backend";
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be_));
        set_hook_ = reinterpret_cast<ggml_backend_metal_set_node_hook_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_set_node_hook"));
        ASSERT_NE(set_hook_, nullptr) << "ggml_backend_metal_set_node_hook is not exported: patch 0009 missing";
        install();
        for (int i = 0; i < N; ++i) { x_[i] = 0.25f * static_cast<float>(i % 97); y_[i] = 0.5f * static_cast<float>(i % 31); }
    }
    void TearDown() override {
        if (be_) {
            set_hook_(be_, nullptr);
            for (auto b : bufs_) ggml_backend_buffer_free(b);
            for (auto c : ctxs_) ggml_free(c);
            ggml_backend_free(be_);
        }
    }
    void install() {
        ggml_backend_metal_node_hook h{hook_match, hook_run, hook_spin, &st_};
        set_hook_(be_, &h);
    }

    struct G {
        ggml_context* ctx = nullptr;
        ggml_cgraph* gf = nullptr;
        ggml_tensor *x = nullptr, *y = nullptr;
        std::vector<ggml_tensor*> out;
    };
    // Build with `build`, allocate every tensor in one Metal buffer, fill x and y.
    template <class F> G make(F build) {
        ggml_init_params p{size_t(2048) * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false) + 4096, nullptr, true};
        G g;
        g.ctx = ggml_init(p);
        ctxs_.push_back(g.ctx);
        g.x = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N);
        g.y = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N);
        ggml_set_input(g.x); ggml_set_input(g.y);
        g.out = build(g.ctx, g.x, g.y);
        g.gf = ggml_new_graph_custom(g.ctx, 2048, false);
        for (auto* o : g.out) { ggml_set_output(o); ggml_build_forward_expand(g.gf, o); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx, be_);
        bufs_.push_back(buf);
        ggml_backend_tensor_set(g.x, x_, 0, sizeof(x_));
        ggml_backend_tensor_set(g.y, y_, 0, sizeof(y_));
        return g;
    }
    std::vector<float> get(const ggml_tensor* t) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        return v;
    }
    void run(const G& g) {
        ASSERT_EQ(ggml_backend_graph_compute_async(be_, g.gf), GGML_STATUS_SUCCESS);
    }
    void run_sync(const G& g) {
        run(g);
        ggml_backend_synchronize(be_);
    }
    static void expect_eq(const std::vector<float>& got, const std::vector<float>& want, const char* what) {
        ASSERT_EQ(got.size(), want.size()) << what;
        for (size_t i = 0; i < got.size(); ++i)
            if (std::memcmp(&got[i], &want[i], 4) != 0) { FAIL() << what << ": element " << i << " expected " << want[i] << ", actual " << got[i]; }
    }
    static ggml_tensor* named(ggml_tensor* t, const char* n) { ggml_set_name(t, n); return t; }

    ggml_backend_t be_ = nullptr;
    ggml_backend_metal_set_node_hook_t set_hook_ = nullptr;
    HookState st_;
    std::vector<ggml_context*> ctxs_;
    std::vector<ggml_backend_buffer_t> bufs_;
    float x_[N], y_[N];
};

// Tests ---------------------------------------------------------------------------------------------

TEST_F(NodeHook, ResultEqualsThePlainResultWithTheHooksEffect) {
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        return std::vector<ggml_tensor*>{ggml_add(c, a, y)};
    });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + y_[i];
    expect_eq(get(g.out[0]), want, "c = (2x + 1000) + y");
    EXPECT_EQ(st_.runs.load(), 1);
    EXPECT_EQ(st_.off_thread.load(), 1) << "run() must be called on the service thread";
    EXPECT_GE(st_.spin_calls.load(), 1);
}

TEST_F(NodeHook, ASliceOfTheNodeAndAReshapeOfItAreConsumers) {
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        ggml_tensor* v = ggml_view_1d(c, a, N / 2, (N / 2) * sizeof(float));   // second half
        ggml_tensor* o1 = ggml_scale(c, v, 3.0f);
        ggml_tensor* r = ggml_reshape_2d(c, a, 64, N / 64);
        ggml_tensor* y2 = ggml_reshape_2d(c, y, 64, N / 64);
        ggml_tensor* o2 = ggml_add(c, r, y2);
        return std::vector<ggml_tensor*>{o1, o2};
    });
    run_sync(g);
    std::vector<float> w1(N / 2), w2(N);
    for (int i = 0; i < N / 2; ++i) w1[i] = 3.0f * (2.0f * x_[N / 2 + i] + 1000.0f);
    for (int i = 0; i < N; ++i) w2[i] = (2.0f * x_[i] + 1000.0f) + y_[i];
    expect_eq(get(g.out[0]), w1, "scale of a view");
    expect_eq(get(g.out[1]), w2, "add of a reshape");
    EXPECT_EQ(st_.runs.load(), 1);
}

TEST_F(NodeHook, TwoMatchesBeforeAConsumerRunInOrder) {
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a1 = named(ggml_scale(c, x, 2.0f), "hook.1");
        ggml_tensor* a2 = named(ggml_scale(c, y, 3.0f), "hook.2");
        return std::vector<ggml_tensor*>{ggml_add(c, a1, a2)};
    });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + (3.0f * y_[i] + 10.0f);
    expect_eq(get(g.out[0]), want, "a1 + a2");
    ASSERT_EQ(st_.order.size(), 2u);
    EXPECT_EQ(st_.order[0], "hook.1");
    EXPECT_EQ(st_.order[1], "hook.2");
}

TEST_F(NodeHook, TheConsumerOfTheFirstComesAfterTheSecondMatch) {
    // c1 reads a1 only after a2 is computed: the wait for a1's reply still comes before a2.
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a1 = named(ggml_scale(c, x, 2.0f), "hook.1");
        ggml_tensor* a2 = named(ggml_scale(c, y, 3.0f), "hook.2");
        ggml_tensor* u = ggml_scale(c, a2, 1.0f);   // reads a2 first
        ggml_tensor* c1 = ggml_add(c, a1, u);        // a1 last
        return std::vector<ggml_tensor*>{c1};
    });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + (3.0f * y_[i] + 10.0f);
    expect_eq(get(g.out[0]), want, "a1 + 1*a2");
    EXPECT_EQ(st_.runs.load(), 2);
}

TEST_F(NodeHook, AMatchWithNoConsumerHasRunBeforeItsResultIsRead) {
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor*) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        ggml_tensor* o = ggml_scale(c, x, 5.0f);
        // the graph's outputs: both; `a` has no reader
        return std::vector<ggml_tensor*>{o, a};
    });
    // (1) read back through the async path, no synchronize in between
    run(g);
    std::vector<float> got(N);
    ggml_backend_tensor_get_async(be_, g.out[1], got.data(), 0, N * sizeof(float));
    ggml_backend_synchronize(be_);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = 2.0f * x_[i] + 1000.0f;
    expect_eq(got, want, "get_tensor_async of the match");
    EXPECT_EQ(st_.runs.load(), 1);
    // (2) a plain get after synchronize
    st_.runs = 0;
    ggml_backend_tensor_set(g.x, x_, 0, sizeof(x_));
    run_sync(g);
    expect_eq(get(g.out[1]), want, "get_tensor of the match");
    EXPECT_EQ(st_.runs.load(), 1);
}

TEST_F(NodeHook, ASlowHookIsNotAFailure) {
    for (const bool spin : {false, true}) {
        st_.spin = spin;
        st_.sleep_ms = 3000;
        st_.runs = 0;
        G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
            ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
            ggml_tensor* t = ggml_add(c, a, y);
            return std::vector<ggml_tensor*>{ggml_scale(c, t, 1.0f)};
        });
        const auto t0 = std::chrono::steady_clock::now();
        run_sync(g);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> want(N);
        for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + y_[i];
        expect_eq(get(g.out[0]), want, "after a 3 s hook");
        EXPECT_GE(s, 3.0);
        EXPECT_LT(s, 5.0);
        // the backend is not in the error state: another graph runs
        st_.sleep_ms = 0;
        G g2 = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor*) { return std::vector<ggml_tensor*>{ggml_scale(c, x, 4.0f)}; });
        EXPECT_EQ(ggml_backend_graph_compute(be_, g2.gf), GGML_STATUS_SUCCESS);
    }
}

TEST_F(NodeHook, SeveralGraphsInARowWithoutASynchronize) {
    for (int round = 0; round < 40; ++round) {
        st_.runs = 0;
        st_.order.clear();
        st_.spin = (round % 2) == 0;
        std::vector<G> gs;
        for (int k = 0; k < 3; ++k) {
            gs.push_back(make([&, k](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
                ggml_tensor* a = named(ggml_scale(c, x, 2.0f), k == 1 ? "hook.2" : "hook.1");
                ggml_tensor* b = named(ggml_scale(c, y, 3.0f), "hook.3");
                return std::vector<ggml_tensor*>{ggml_add(c, ggml_add(c, a, b), y)};
            }));
        }
        for (const G& g : gs) run(g);
        ggml_backend_synchronize(be_);
        for (int k = 0; k < 3; ++k) {
            std::vector<float> want(N);
            for (int i = 0; i < N; ++i) want[i] = ((2.0f * x_[i] + (k == 1 ? 10.0f : 1000.0f)) + (3.0f * y_[i] + 100.0f)) + y_[i];
            expect_eq(get(gs[k].out[0]), want, "graph in a row");
        }
        EXPECT_EQ(st_.runs.load(), 6) << "round " << round;
    }
}

TEST_F(NodeHook, ALongChainBetweenTheMatchAndItsConsumerAndAFusableAddChain) {
    // 600 nodes of an add chain (a fusion candidate) between the match and the node that reads it:
    // the buffers are cut at 256 nodes and at the match, and the chain is cut where it falls.
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        ggml_tensor* t = ggml_scale(c, y, 1.0f);
        for (int i = 0; i < 600; ++i) t = ggml_add(c, t, y);
        return std::vector<ggml_tensor*>{ggml_add(c, t, a)};
    });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) {
        float t = y_[i];
        for (int k = 0; k < 600; ++k) t += y_[i];
        want[i] = t + (2.0f * x_[i] + 1000.0f);
    }
    expect_eq(get(g.out[0]), want, "long chain");
    EXPECT_EQ(st_.runs.load(), 1);
}

TEST_F(NodeHook, TheMatchSitsInTheMiddleOfAnAddChain) {
    // a = x + y (matched) is the second add of a chain; the chain would fuse across it.
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* t = ggml_add(c, x, y);
        t = named(ggml_add(c, t, y), "hook.0");
        t = ggml_add(c, t, y);
        t = ggml_add(c, t, x);
        return std::vector<ggml_tensor*>{t};
    });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (((x_[i] + y_[i]) + y_[i] + 1000.0f) + y_[i]) + x_[i];
    expect_eq(get(g.out[0]), want, "chain through the match");
}

TEST_F(NodeHook, HookRemovedIsTheOldPath) {
    auto build = [&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        return std::vector<ggml_tensor*>{ggml_add(c, a, y)};
    };
    G g = make(build);
    set_hook_(be_, nullptr);
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i]) + y_[i];
    expect_eq(get(g.out[0]), want, "no hook");
    EXPECT_EQ(st_.runs.load(), 0);
    install();                                   // and on again
    ggml_backend_tensor_set(g.x, x_, 0, sizeof(x_));
    run_sync(g);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + y_[i];
    expect_eq(get(g.out[0]), want, "hook again");
    EXPECT_EQ(st_.runs.load(), 1);
}

TEST_F(NodeHook, AGraphWithoutAMatchIsUntouchedWhileTheHookIsRegistered) {
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) { return std::vector<ggml_tensor*>{ggml_add(c, x, y)}; });
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = x_[i] + y_[i];
    expect_eq(get(g.out[0]), want, "no match");
    EXPECT_EQ(st_.runs.load(), 0);
}

bool abort_always(void*) { return true; }

TEST_F(NodeHook, TheAbortCallbackDoesNotSkipAHook) {
    ggml_backend_metal_set_abort_callback(be_, abort_always, nullptr);
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
        return std::vector<ggml_tensor*>{ggml_add(c, a, y)};
    });
    run_sync(g);
    ggml_backend_metal_set_abort_callback(be_, nullptr, nullptr);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * x_[i] + 1000.0f) + y_[i];
    expect_eq(get(g.out[0]), want, "with an abort callback that says abort");
    EXPECT_EQ(st_.runs.load(), 1);
}

TEST_F(NodeHook, SpinAndSleepGiveTheSameBits) {
    std::vector<float> first;
    for (const bool spin : {false, true, false, true}) {
        st_.spin = spin;
        G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
            ggml_tensor* a = named(ggml_scale(c, x, 2.0f), "hook.0");
            return std::vector<ggml_tensor*>{ggml_add(c, a, y)};
        });
        run_sync(g);
        const std::vector<float> got = get(g.out[0]);
        if (first.empty()) first = got; else expect_eq(got, first, "spin vs sleep");
    }
}

TEST_F(NodeHook, ASpinOverALongGpuWaitFallsBackToSleeping) {
    // a hooked node behind ~100 ms of GPU work: the spin gives up after 50 ms and sleeps; same bits.
    st_.spin = true;
    G g = make([&](ggml_context* c, ggml_tensor* x, ggml_tensor* y) {
        ggml_tensor* w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4096, 4096);
        ggml_tensor* v = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4096, 64);
        ggml_set_input(w); ggml_set_input(v);
        ggml_tensor* h = v;
        for (int i = 0; i < 300; ++i) h = ggml_mul_mat(c, w, h);   // 4096x4096 weights x 64 columns, 300 times (~100 ms)
        ggml_tensor* a = named(ggml_scale(c, ggml_add(c, x, ggml_scale(c, ggml_sum(c, h), 0.0f)), 2.0f), "hook.0");
        return std::vector<ggml_tensor*>{ggml_add(c, a, y)};
    });
    // inputs w, v: small values so nothing overflows (the product is multiplied by 0 anyway)
    for (ggml_tensor* t = ggml_get_first_tensor(g.ctx); t; t = ggml_get_next_tensor(g.ctx, t))
        if ((t->flags & GGML_TENSOR_FLAG_INPUT) && t->ne[0] == 4096 && t->ne[1] >= 64) {
            std::vector<float> z(ggml_nelements(t), 0.0002f);   // 4096 * 0.0002 < 1: the product stays finite
            ggml_backend_tensor_set(t, z.data(), 0, z.size() * 4);
        }
    run_sync(g);
    std::vector<float> want(N);
    for (int i = 0; i < N; ++i) want[i] = (2.0f * (x_[i] + 0.0f) + 1000.0f) + y_[i];
    expect_eq(get(g.out[0]), want, "spin over a long wait");
    EXPECT_EQ(st_.runs.load(), 1);
}

}  // namespace
#endif   // GGML_USE_METAL

#ifndef GGML_USE_METAL
TEST(NodeHook, NeedsAMetalBuild) { GTEST_SKIP() << "built without GGML_USE_METAL"; }
#endif
