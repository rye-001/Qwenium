// test_qwen4_fused_gates.cpp — when Qwen4 builds the fused DeltaNet gates.
//
// Two properties:
//   1. A pass that reads intermediate values (attention taps, MoE routing
//      capture, hidden output) builds the graph of plain ops; any other pass
//      builds the fused ops.
//   2. The two graphs give bitwise the same logits, so the choice never changes
//      a result.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/qwen4.h"

namespace {

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
#ifdef QINF_MODELS_DIR
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
#else
    return "./models/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
#endif
}

Model* g_model = nullptr;

// The Metal device asserts at process exit if buffers are still alive, so the
// model is freed before gtest returns.
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

struct FusedCount { int gates = 0; int post = 0; };

FusedCount count_fused(ggml_cgraph* gf) {
    FusedCount c;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_op op = ggml_graph_node(gf, i)->op;
        c.gates += op == GGML_OP_DELTANET_GATES;
        c.post  += op == GGML_OP_DELTANET_POST_STATE;
    }
    return c;
}

std::vector<float> decode(ForwardPassBase& fp, ggml_backend_sched_t sched, int32_t token, FusedCount* count) {
    const std::vector<uint32_t> slots{0};
    const std::vector<int32_t>  tokens{token};
    const std::vector<int32_t>  positions{static_cast<int32_t>(fp.get_cache_pos(0))};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    *count = count_fused(gf);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = fp.get_output_logits(gf);
    fp.advance_cache(1, 0);
    return logits;
}

TEST(Qwen4FusedGates, ReadingPassesBuildPlainOpsWithTheSameLogits) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();

    register_builtin_models();
    g_model = new Model();
    g_model->load_metadata(model_path());
    g_model->load_tensors();
    ggml_backend_sched_t sched = g_model->get_scheduler();

    auto plain = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), 1024, 1, GGML_TYPE_F16);
    auto fused = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), 1024, 1, GGML_TYPE_F16);

    std::vector<int32_t> prompt;
    for (int i = 0; i < 300; ++i) prompt.push_back(1000 + (i * 7919) % 50000);
    plain->run_prefill(prompt, 0, 0, sched);
    fused->run_prefill(prompt, 0, 0, sched);

    // Each way of reading intermediates, checked on the built graph.
    RoutingTrace trace;
    struct Arm { const char* name; std::function<void(Qwen4ForwardPass&, bool)> set; };
    const std::vector<Arm> arms = {
        {"routing capture", [&](Qwen4ForwardPass& fp, bool on) { fp.set_routing_capture(on ? &trace : nullptr); }},
        {"hidden output", [](Qwen4ForwardPass& fp, bool on) { fp.set_output_hidden(on); }},
    };
    EXPECT_FALSE(plain->reads_intermediates());
    for (const Arm& arm : arms) {
        arm.set(*plain, true);
        EXPECT_TRUE(plain->reads_intermediates()) << arm.name;
        ggml_backend_sched_reset(sched);
        const FusedCount c = count_fused(plain->build_decoding_graph({100}, {0}, {300}));
        EXPECT_EQ(c.gates, 0) << arm.name;
        EXPECT_EQ(c.post, 0) << arm.name;
        arm.set(*plain, false);
    }
    // An attention tap does not: its table is computed beside the layer (layers/qsa, write_weights),
    // so a tapped prompt pass has the steps, and the bits, of any other (test_qwen4_readout).
    plain->clear_slot(0);
    const std::vector<int32_t> chunk(prompt.begin(), prompt.begin() + 64);
    const FusedCount untapped = count_fused(plain->build_prefill_graph(chunk, 0, 0, false));
    plain->set_attention_taps({3});
    const FusedCount tapped = count_fused(plain->build_prefill_graph(chunk, 0, 0, false));
    plain->set_attention_taps({});
    EXPECT_GT(untapped.gates, 0);
    EXPECT_EQ(tapped.gates, untapped.gates);
    EXPECT_EQ(tapped.post, untapped.post);
    plain->run_prefill(prompt, 0, 0, sched);

    // Decode the two ways, step by step: `plain` with a routing capture armed
    // (never marked, so nothing extra is computed), `fused` as any caller.
    plain->set_routing_capture(&trace);
    for (int step = 0; step < 24; ++step) {
        const int32_t token = 2000 + step * 101;
        FusedCount cp, cf;
        const std::vector<float> want = decode(*plain, sched, token, &cp);
        const std::vector<float> got  = decode(*fused, sched, token, &cf);
        EXPECT_EQ(cp.gates + cp.post, 0);
        EXPECT_GT(cf.gates, 0);
        EXPECT_EQ(cf.gates, cf.post) << "one of each per DeltaNet layer";
        ASSERT_EQ(want.size(), got.size());
        ASSERT_EQ(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)), 0) << "step " << step;
    }
    plain->set_routing_capture(nullptr);
}

}  // namespace
