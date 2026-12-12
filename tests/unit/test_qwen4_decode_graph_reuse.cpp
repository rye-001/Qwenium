// test_qwen4_decode_graph_reuse.cpp — Qwen4's persistent decode graph at exact width.
//
// THE PROPERTY: a decode graph built and allocated once and then reused (only its
// input values refilled) produces BITWISE the same logits as the default path,
// which rebuilds and reallocates the graph every step. Qwen4's shape key holds the
// exact QSA plan sizes (no padding), so unlike the Qwen 3.5/3.6/Gemma 3 bucketed
// path the two must agree to the last bit — not "token-stable".
//
// Each case runs two forward passes over the same weights (one rebuilding every
// step on the main scheduler, one through DecodeGraphCache), prefilled and fed
// identically, for >= 240 decode steps — many QSA block completions. Cases:
// short context (< 2K: n_top and tail_len still move) and long (> 2K: n_top is
// capped), one slot and two slots out of phase, and an invalidation case in which
// a prefill and a slot-set change land between steps. The hit rate is reported.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "engine/decode_graph_cache.h"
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

bool file_exists(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

// Deterministic token ids away from the special range.
std::vector<int32_t> mk_tokens(uint32_t seed, size_t n) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v[i] = static_cast<int32_t>(1000 + (x >> 33) % 60000);
    }
    return v;
}

Model* g_model = nullptr;

Model& the_model() {
    if (!g_model) {
        register_builtin_models();
        g_model = new Model();
        g_model->load_metadata(model_path());
        g_model->load_tensors();
    }
    return *g_model;
}

// The Metal device asserts at process exit if buffers are still alive, so the
// model is freed before gtest returns.
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

constexpr uint32_t kCtx = 2560;   // per slot: 2100 prompt + 240 steps fit

std::unique_ptr<Qwen4ForwardPass> make_fp(Model& model, uint32_t n_slots) {
    return std::make_unique<Qwen4ForwardPass>(model, &model.get_metadata(), kCtx, n_slots, GGML_TYPE_F16);
}

// One rebuild-every-step decode on the main scheduler: the default path.
std::vector<float> decode_rebuild(ForwardPassBase& fp, ggml_backend_sched_t sched,
                                  const std::vector<int32_t>& tokens,
                                  const std::vector<uint32_t>& slots) {
    std::vector<int32_t> positions;
    for (uint32_t s : slots) positions.push_back(static_cast<int32_t>(fp.get_cache_pos(s)));
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = fp.get_output_logits(gf);
    for (uint32_t s : slots) fp.advance_cache(1, s);
    return logits;
}

std::vector<float> decode_cached(ForwardPassBase& fp, DecodeGraphCache& cache,
                                 const std::vector<int32_t>& tokens,
                                 const std::vector<uint32_t>& slots) {
    std::vector<int32_t> positions;
    for (uint32_t s : slots) positions.push_back(static_cast<int32_t>(fp.get_cache_pos(s)));
    ggml_cgraph* gf = cache.step(tokens, slots, positions);
    std::vector<float> logits = fp.get_output_logits(gf);
    for (uint32_t s : slots) fp.advance_cache(1, s);
    return logits;
}

// First differing float, or -1.
long first_mismatch(const std::vector<float>& a, const std::vector<float>& b, size_t* n_mism) {
    long first = -1; *n_mism = 0;
    if (a.size() != b.size()) { *n_mism = 1; return 0; }
    for (size_t j = 0; j < a.size(); ++j)
        if (std::memcmp(&a[j], &b[j], sizeof(float)) != 0) { if (first < 0) first = static_cast<long>(j); ++*n_mism; }
    return first;
}

struct Case {
    const char* name;
    std::vector<size_t> prompt_lens;   // one per slot (slots 0..n-1 decode together)
    size_t steps;
};

// Run the case; returns {rebuilds, reuses}.
std::pair<uint64_t, uint64_t> run_case(const Case& c) {
    Model& model = the_model();
    ggml_backend_sched_t main_sched = model.get_scheduler();
    const uint32_t n_slots = static_cast<uint32_t>(c.prompt_lens.size());

    auto ref  = make_fp(model, n_slots);
    auto cand = make_fp(model, n_slots);
    std::vector<uint32_t> slots;
    for (uint32_t s = 0; s < n_slots; ++s) {
        slots.push_back(s);
        const std::vector<int32_t> prompt = mk_tokens(100 + s, c.prompt_lens[s]);
        ref->run_prefill(prompt, 0, s, main_sched);
        cand->run_prefill(prompt, 0, s, main_sched);
    }
    EXPECT_TRUE(cand->supports_persistent_decode());
    enable_persistent_decode(cand.get());   // the CLI/server path; inert for Qwen4's exact key
    DecodeGraphCache cache(model, cand.get());

    for (size_t i = 0; i < c.steps; ++i) {
        std::vector<int32_t> tokens;
        for (uint32_t s = 0; s < n_slots; ++s) tokens.push_back(mk_tokens(7000 + s, c.steps)[i]);
        const std::vector<float> want = decode_rebuild(*ref, main_sched, tokens, slots);
        const std::vector<float> got  = decode_cached(*cand, cache, tokens, slots);
        size_t nm = 0;
        const long first = first_mismatch(want, got, &nm);
        EXPECT_EQ(nm, 0u) << c.name << " step " << i << ": reused graph differs from the per-step rebuild at "
                          << nm << "/" << want.size() << " logits (first index " << first << ")";
        if (nm) break;
    }
    const uint64_t rb = cache.rebuilds(), ru = cache.reuses();
    std::fprintf(stderr, "[qwen4-reuse] %-28s steps=%zu rebuilds=%llu reuses=%llu hit_rate=%.1f%% compute_buffer=%.1f MiB\n",
                 c.name, c.steps, (unsigned long long)rb, (unsigned long long)ru,
                 100.0 * ru / double(rb + ru), cache.compute_buffer_bytes() / (1024.0 * 1024.0));
    EXPECT_EQ(rb + ru, c.steps);
    return {rb, ru};
}

#define SKIP_IF_NO_MODEL() \
    if (!file_exists(model_path())) GTEST_SKIP() << "model absent: " << model_path()

}  // namespace

TEST(Qwen4DecodeGraphReuse, ShortContextOneSlot) {
    SKIP_IF_NO_MODEL();
    const auto [rb, ru] = run_case({"short ctx (1000), 1 slot", {1000}, 240});
    EXPECT_GT(ru, 60u) << "the cache must actually reuse, or the bitwise result is vacuous";
    EXPECT_GE(rb, 60u) << "240 steps cross >= 60 block completions";
}

TEST(Qwen4DecodeGraphReuse, LongContextOneSlot) {
    SKIP_IF_NO_MODEL();
    const auto [rb, ru] = run_case({"long ctx (2100), 1 slot", {2100}, 240});
    EXPECT_GT(ru, 60u);
    EXPECT_GE(rb, 60u);
}

TEST(Qwen4DecodeGraphReuse, ShortContextTwoSlotsOutOfPhase) {
    SKIP_IF_NO_MODEL();
    const auto [rb, ru] = run_case({"short ctx (1000/1001), 2 slots", {1000, 1001}, 240});
    EXPECT_GT(ru, 20u);
    EXPECT_GE(rb, 60u);
}

TEST(Qwen4DecodeGraphReuse, LongContextTwoSlots) {
    SKIP_IF_NO_MODEL();
    const auto [rb, ru] = run_case({"long ctx (2100/2103), 2 slots", {2100, 2103}, 240});
    EXPECT_GT(ru, 20u);
    EXPECT_GE(rb, 60u);
}

// Anything else that builds a graph on the forward pass (a prefill into another
// slot, a feed_tokens) leaves a retained graph dangling; a change of the active
// slot set changes the baked state rows. Both must rebuild, and stay bit-identical.
TEST(Qwen4DecodeGraphReuse, RebuildsAfterPrefillAndSlotSetChange) {
    SKIP_IF_NO_MODEL();
    Model& model = the_model();
    ggml_backend_sched_t main_sched = model.get_scheduler();
    auto ref  = make_fp(model, 3);
    auto cand = make_fp(model, 3);
    for (uint32_t s : {0u, 1u}) {
        const std::vector<int32_t> prompt = mk_tokens(100 + s, 600 + s);
        ref->run_prefill(prompt, 0, s, main_sched);
        cand->run_prefill(prompt, 0, s, main_sched);
    }
    enable_persistent_decode(cand.get());
    DecodeGraphCache cache(model, cand.get());

    auto step = [&](const std::vector<uint32_t>& slots, size_t i) {
        std::vector<int32_t> tokens;
        for (uint32_t s : slots) tokens.push_back(mk_tokens(7000 + s, 400)[i]);
        const std::vector<float> want = decode_rebuild(*ref, main_sched, tokens, slots);
        const std::vector<float> got  = decode_cached(*cand, cache, tokens, slots);
        size_t nm = 0;
        first_mismatch(want, got, &nm);
        EXPECT_EQ(nm, 0u) << "step " << i;
    };

    // Phase 1: slot 0 alone. Two hits in a row prove a retained graph exists.
    for (size_t i = 0; i < 12; ++i) step({0u}, i);
    const uint64_t rb1 = cache.rebuilds(), ru1 = cache.reuses();
    EXPECT_GT(ru1, 0u);

    // Phase 2: a prefill into slot 2 (the arena is reset) before the next step.
    // The step after it MUST rebuild even if its shape key equals the last one.
    // Find a step pair with equal keys: run until a hit, then prefill.
    size_t i = 12;
    uint64_t before;
    do { before = cache.reuses(); step({0u}, i++); } while (cache.reuses() == before && i < 40);
    ASSERT_GT(cache.reuses(), before) << "no hit found to invalidate";
    const std::vector<int32_t> side = mk_tokens(9, 17);
    ref->run_prefill(side, 0, 2, main_sched);
    cand->run_prefill(side, 0, 2, main_sched);
    const uint64_t rb2 = cache.rebuilds();
    step({0u}, i++);
    EXPECT_EQ(cache.rebuilds(), rb2 + 1) << "a graph built after the cached one must force a rebuild";

    // Phase 3: the active slot set changes {0} -> {0,1} -> {1} -> {0,1}: a rebuild
    // each time, bit-identical throughout.
    const uint64_t rb3 = cache.rebuilds();
    for (const std::vector<uint32_t>& set : {std::vector<uint32_t>{0u, 1u}, std::vector<uint32_t>{1u},
                                             std::vector<uint32_t>{0u, 1u}})
        step(set, i++);
    EXPECT_EQ(cache.rebuilds(), rb3 + 3);
    EXPECT_GT(cache.rebuilds(), rb1);
}
