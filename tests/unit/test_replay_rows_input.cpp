// test_replay_rows_input.cpp — the graph inputs of a check pass that replays the words kept by the one before.
#include <gtest/gtest.h>

#include "../../src/graph_inputs/replay_rows_input.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <stdexcept>
#include <vector>

namespace {
struct Rig {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_context* ctx = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_backend_buffer_t buf = nullptr;
    explicit Rig(bool with_ngram = true) {
        add(ReplayRowsInput::n_, 1);
        add(ReplayRowsInput::dn_cols_, 3);
        if (with_ngram) add(ReplayRowsInput::ngram_cols_, 6);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    }
    ~Rig() { ggml_backend_buffer_free(buf); ggml_free(ctx); ggml_backend_free(be); }
    void add(const char* name, int64_t n) {
        ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_name(t, name);
        ggml_build_forward_expand(gf, ggml_view_1d(ctx, t, n, 0));
    }
    std::vector<int32_t> read(const char* name) {
        ggml_tensor* t = ggml_get_tensor(ctx, name);
        std::vector<int32_t> v(t->ne[0]);
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        return v;
    }
};
}  // namespace

TEST(ReplayRowsInput, ReadsTheCountAtEachStep) {
    Rig r;
    uint32_t keep = 0;
    ReplayRowsInput in(keep, 8);
    StepContext step;
    step.gf = r.gf;
    in.set_input(step);
    EXPECT_EQ(r.read("replay_n"), (std::vector<int32_t>{0}));
    EXPECT_EQ(r.read("replay_dn_cols"), (std::vector<int32_t>{0, 1, 2}));
    keep = 5;
    in.set_input(step);
    EXPECT_EQ(r.read("replay_n"), (std::vector<int32_t>{5}));
    EXPECT_EQ(r.read("replay_dn_cols"), (std::vector<int32_t>{5, 6, 7}));
    EXPECT_EQ(r.read("replay_ngram_cols"), (std::vector<int32_t>{5, 6, 7, 8, 9, 10}));
}

TEST(ReplayRowsInput, FailsLoud) {
    uint32_t keep = 9;
    ReplayRowsInput in(keep, 8);
    StepContext step;
    Rig whole, without(false);
    step.gf = whole.gf;
    EXPECT_THROW(in.set_input(step), std::runtime_error);   // more than the buffers hold
    keep = 2;
    step.gf = without.gf;
    EXPECT_THROW(in.set_input(step), std::runtime_error);   // a graph without the tensors
}
