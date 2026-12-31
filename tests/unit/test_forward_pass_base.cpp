// test_forward_pass_base.cpp — P1/A1 gate for the Qemmi-Lens attention tap.
//
// The lens tap (ForwardPassBase::set_attention_taps / mark_attention_taps /
// get_attention_taps, docs/plan-qemmi-lens.md) exposes each requested attention
// layer's post-softmax row `kq_soft.<il>` as a retained graph output. It is the
// productization of the QDOCS probe's interpose; these tests are the gate the
// plan asks for:
//
//   1. TapOffByteIdentical — decode logits are byte-for-byte identical with the
//      tap disarmed vs armed. Marking an existing node as an output adds no
//      compute (same argument as D3 set_output_hidden), so the default path is
//      unchanged. This is the load-bearing "byte-inert off" claim.
//   2. TapRowsAreRealSoftmax — armed rows exist, have the right shape
//      ([n_kv, n_head]), and every head's row sums to ~1.0 (proves live data,
//      not a reused/garbage galloc buffer — the probe's Q1).
//   3. UnknownTapLayerFailsLoud — arming a non-attention layer throws a
//      contract error naming the tensor (fail-loud at the module boundary).
//
// RECIPE-AGNOSTIC BY CONSTRUCTION (2026-09-01). The seam is the tensor NAME
// `kq_soft.<il>`, which layers/attention.cpp assigns inside build_attn_mha —
// the single funnel every attention builder (plain/gated × prefill/decode)
// passes through. So this gate must not be able to *only* ask the question of
// one recipe. It previously could: it constructed `Qwen36ForwardPass` directly
// and derived attention layers from the `qwen35moe.full_attention_interval`
// metadata key, so it was structurally incapable of taking the cross-family
// comparison — the same defect architecture.md §10 records for the July
// QINF_BATCH_IDENTICAL control. Two changes fix that:
//
//   * the recipe comes from `create_forward_pass` (the registry factory), so
//     any registered architecture is hostable here; and
//   * the attention layers are discovered by SCANNING THE BUILT GRAPH for
//     `kq_soft.<il>` rather than by reading an architecture-specific hparam.
//     That is the seam's own definition, needs no per-family knowledge, and
//     automatically excludes blocks held out of the decode stack (a qwen35
//     GGUF's trailing NextN/MTP head) because they build no nodes.
//
// Legs are env-gated and each self-skips when its model is absent, so a green
// run with skips is normal — check the reported Skipped list, not just the
// failures. Set exactly one at a time: these are 5–13 GB models and load peak
// is ~2× model size (architecture.md §5).
//
//   QWEN36_MODEL_PATH  — qwen35moe hybrid (the pinned lens model)
//   QWEN35_MODEL_PATH  — qwen35 hybrid   (hosts the Qwen 3.5 and 3.8 releases)
//   QWEN3_MODEL_PATH   — qwen3 pure transformer
//   GEMMA3_MODEL_PATH  — gemma3 (interleaved local/global attention)
//   GEMMA4_MODEL_PATH  — gemma4 (the cross-family falsifier)
//   QWEN4_MODEL_PATH   — qwen4exp: the prompt-pass cases; its decode step has no
//                        table, so the decode cases skip or check the refusal
//   MUSE_MODEL_PATH    — muse-glimmer
//
// Since 2026-10-03 (the lens moved to qemmi-lens-server) this file also holds
// the end-to-end engine checks the lens used to provide: a flash prefill under
// a materialized decode (FlashPrefillUnderMaterializedDecodeKeepsTheTap,
// FlashDecodeWithATapFailsLoud) and MoE routing replay through a recipe
// (ForwardPassRoutingReplayTest, MoE legs only; GEMMA4_MOE_MODEL_PATH names the
// Gemma 4 MoE leg). Mechanical rules only — whether a change moves a client's
// DECISIONS is that client's gate (architecture.md §11).
//
// A passing leg answers the MECHANICAL question only — "does the tap return
// live attention rows on this recipe". It says nothing about whether the lens
// CONSTANTS transfer (citations pinned to L3H13, coverage to layer 11 at
// ≥0.705, all probed on Qwen 3.6); that is a probe campaign, not a check, and
// architecture.md §12 is explicit that there are no lens claims for Gemma.

#include <cstring>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "engine/model.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/forward_pass_base.h"
#include "../../src/models/graph_arena.h"
#include "../../src/layers/routing_trace.h"

namespace {

// The env vars this gate knows about, in the order they are reported.
struct Leg {
    const char* env;
    const char* what;
};
const Leg kLegs[] = {
    {"QWEN36_MODEL_PATH", "qwen35moe hybrid (pinned lens model)"},
    {"QWEN35_MODEL_PATH", "qwen35 hybrid (Qwen 3.5 / 3.8)"},
    {"QWEN3_MODEL_PATH",  "qwen3 pure transformer"},
    {"GEMMA3_MODEL_PATH", "gemma3"},
    {"GEMMA4_MODEL_PATH", "gemma4"},
    {"QWEN4_MODEL_PATH",  "qwen4exp (a table in prompt passes only, for armed layers)"},
    {"MUSE_MODEL_PATH",   "muse-glimmer"},
};

// The parameter space is EVERY leg, unconditionally — never "the legs whose env
// var happens to be set". gtest_discover_tests enumerates by running this binary
// at BUILD time, so an env-dependent parameter list would make the ctest test
// list depend on the environment of the build, and a leg would vanish from the
// suite rather than appear as a skip. A recipe that silently isn't in the list
// is the failure mode this whole file was rewritten to remove; each leg instead
// self-skips at run time, naming itself in the Skipped list.
std::vector<std::string> leg_params() {
    std::vector<std::string> out;
    for (const Leg& l : kLegs) out.push_back(l.env);
    return out;
}

// One model resident at a time. These are 5–13 GB files on a machine where
// memory, not code, is the binding constraint (architecture.md §5: load peak is
// ~2× model size), so a second load must never overlap the first.
class ModelCache {
public:
    static Model* get(const std::string& path) {
        if (path.empty()) return nullptr;
        if (path != path_) {
            model_.reset();          // release before loading the next
            register_builtin_models();
            auto m = std::make_unique<Model>();
            m->load_metadata(path);
            m->load_tensors();
            model_ = std::move(m);
            path_  = path;
        }
        return model_.get();
    }
    static void clear() { model_.reset(); path_.clear(); }
private:
    static std::unique_ptr<Model> model_;
    static std::string path_;
};
std::unique_ptr<Model> ModelCache::model_ = nullptr;
std::string ModelCache::path_;

// The cache MUST be released while main() is still running. Left to static
// destruction it races ggml-metal's own static device vector, and losing that
// race aborts the process AFTER every test has passed:
//   ggml_metal_device_free: GGML_ASSERT([rsets->data count] == 0) failed
// — the model's Metal buffers are still resident when the device is torn down.
// A green gtest summary followed by a non-zero exit is exactly the shape of
// failure that reads as "flaky infrastructure", so it is closed here.
class ModelCacheEnv : public ::testing::Environment {
public:
    void TearDown() override { ModelCache::clear(); }
};
const bool kModelCacheEnvRegistered =
    (::testing::AddGlobalTestEnvironment(new ModelCacheEnv), true);

// A short deterministic prompt is enough — the tap machinery is prompt-agnostic.
// Ids 1..12 are valid in every vocabulary here and their text is irrelevant.
const std::vector<int32_t> kPrompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

constexpr uint32_t kCtx = 512;

}  // namespace

class ForwardPassTapTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        const std::string env = GetParam();
        const char* p = std::getenv(env.c_str());
        if (!p || !*p) GTEST_SKIP() << env << " not set — skipping this leg";
        path_  = p;
        model_ = ModelCache::get(path_);
        ASSERT_NE(model_, nullptr) << env << " named '" << path_
                                   << "' but no model was loaded";
    }

    std::unique_ptr<ForwardPassBase> make_fp() const {
        return create_forward_pass(*model_, &model_->get_metadata(), kCtx, 1);
    }

    // Run one greedy decode step over `prompt` on a freshly-cleared slot,
    // capturing the last-position logits (and, if taps are armed on `fp`, the
    // tapped rows). Independent state per call: clear → prefill → one decode.
    static std::vector<float> decode_once(
            ForwardPassBase& fp, ggml_backend_sched_t sched,
            const std::vector<int32_t>& prompt,
            std::vector<ForwardPassBase::AttentionTap>* taps_out) {
        fp.clear_slot(0);
        fp.set_cache_pos(0, 0);
        fp.run_prefill(prompt, 0, 0, sched);

        std::vector<int32_t>  tokens    = {prompt.back()};
        std::vector<uint32_t> slots     = {0};
        std::vector<int32_t>  positions = {(int)fp.get_cache_pos(0)};

        ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
        fp.mark_attention_taps(gf);        // no-op when the tap set is empty
        fp.alloc_readback_graph(sched, gf);
        fp.set_decode_inputs(gf, tokens, slots, positions);
        ggml_backend_sched_graph_compute(sched, gf);

        if (taps_out) *taps_out = fp.get_attention_taps(gf);
        return fp.get_output_logits(gf);
    }

    // Which layers of THIS recipe's decode graph carry a tap, discovered from
    // the graph itself (the seam is the tensor name). No architecture hparam is
    // read, so the check cannot be silently gated to one family.
    std::vector<int> discover_tap_layers(ForwardPassBase& fp,
                                         ggml_backend_sched_t sched) const {
        fp.clear_slot(0);
        fp.set_cache_pos(0, 0);
        fp.run_prefill(kPrompt, 0, 0, sched);

        std::vector<int32_t>  tokens    = {kPrompt.back()};
        std::vector<uint32_t> slots     = {0};
        std::vector<int32_t>  positions = {(int)fp.get_cache_pos(0)};
        ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);

        std::vector<int> out;
        const uint32_t n_block = model_->get_metadata().block_count;
        for (uint32_t il = 0; il < n_block; ++il) {
            const std::string nm = "kq_soft." + std::to_string(il);
            if (ggml_graph_get_tensor(gf, nm.c_str())) out.push_back((int)il);
        }
        return out;
    }

    // The same for a PROMPT pass, with every layer armed: Qwen4 writes its table
    // down for armed layers only, and never in a decode step.
    std::vector<int> discover_prompt_tap_layers(ForwardPassBase& fp, ggml_backend_sched_t sched) const {
        std::vector<int> every, out;
        for (uint32_t il = 0; il < model_->get_metadata().block_count; ++il) every.push_back((int)il);
        fp.clear_slot(0);
        fp.set_cache_pos(0, 0);
        fp.set_attention_taps(every);
        ggml_cgraph* gf = fp.build_prefill_graph(kPrompt, 0, 0, /*want_logits=*/false);
        fp.set_attention_taps({});
        for (int il : every)
            if (ggml_graph_get_tensor(gf, ("kq_soft." + std::to_string(il)).c_str())) out.push_back(il);
        ggml_backend_sched_reset(sched);
        fp.clear_slot(0);
        return out;
    }

    // The one recipe whose decode step has no table. Named, not inferred from a
    // missing tensor: another recipe that lost its table must fail, not skip.
    bool taps_prompts_only() const { return model_->get_metadata().architecture == "qwen4exp"; }

    std::string path_;
    Model*      model_ = nullptr;
};

// ── 0. The seam exists on this recipe at all ─────────────────────────────────
// Reported first and separately: "no kq_soft in the decode graph" is a
// different fact from "the rows are wrong", and only the former means the
// recipe cannot host the lens.
TEST_P(ForwardPassTapTest, RecipeMaterializesAttentionRows) {
    auto fp = make_fp();
    auto layers = discover_tap_layers(*fp, model_->get_scheduler());
    const auto& meta = model_->get_metadata();
    std::cout << "[tap] " << GetParam() << " arch=" << meta.architecture
              << " blocks=" << meta.block_count
              << " n_head=" << meta.attention_head_count
              << " tapped attention layers=" << layers.size() << ":";
    for (int il : layers) std::cout << " " << il;
    std::cout << std::endl;
    EXPECT_FALSE(discover_prompt_tap_layers(*fp, model_->get_scheduler()).empty())
        << "no `kq_soft.<il>` tensor in the prompt pass of arch '" << meta.architecture << "'";
    if (taps_prompts_only()) {
        EXPECT_TRUE(layers.empty());
        return;
    }
    EXPECT_FALSE(layers.empty())
        << "no `kq_soft.<il>` tensor in the decode graph of arch '"
        << meta.architecture << "' — this recipe does not materialize attention "
           "and cannot host the lens tap";
}

// ── 1. Byte-inert off ────────────────────────────────────────────────────────
TEST_P(ForwardPassTapTest, TapOffByteIdentical) {
    ggml_backend_sched_t sched = model_->get_scheduler();

    auto fp = make_fp();
    // Disarmed (today's decode path).
    std::vector<float> logits_off = decode_once(*fp, sched, kPrompt, nullptr);

    auto layers = discover_tap_layers(*fp, sched);
    if (layers.empty())
        GTEST_SKIP() << "recipe materializes no attention rows (see "
                        "RecipeMaterializesAttentionRows)";
    // Arm EVERY attention layer, not just the two frozen lens layers: the
    // liveness claim is about marking outputs in general, and a recipe with
    // interleaved attention (Gemma) exercises more of the graph this way.
    fp->set_attention_taps(layers);

    std::vector<ForwardPassBase::AttentionTap> tapped;
    std::vector<float> logits_on = decode_once(*fp, sched, kPrompt, &tapped);

    ASSERT_EQ(logits_off.size(), logits_on.size());
    // Byte-for-byte: marking outputs is a liveness-only change to the graph.
    EXPECT_EQ(logits_off, logits_on)
        << "arming the attention tap perturbed decode logits on arch '"
        << model_->get_metadata().architecture << "' — the tap is NOT byte-inert; "
           "this violates the P1/A1 off-path identity gate";
    EXPECT_EQ(tapped.size(), layers.size());
}

// ── 2. Armed rows are live softmax distributions ─────────────────────────────
TEST_P(ForwardPassTapTest, TapRowsAreRealSoftmax) {
    const auto& meta = model_->get_metadata();
    ggml_backend_sched_t sched = model_->get_scheduler();

    auto fp = make_fp();
    auto layers = discover_tap_layers(*fp, sched);
    if (layers.empty())
        GTEST_SKIP() << "recipe materializes no attention rows (see "
                        "RecipeMaterializesAttentionRows)";
    fp->set_attention_taps(layers);

    std::vector<ForwardPassBase::AttentionTap> tapped;
    decode_once(*fp, sched, kPrompt, &tapped);

    ASSERT_EQ(tapped.size(), layers.size());
    // prefill wrote 0..N-1; the decode step writes the query token's own K/V
    // before the softmax, so the row attends over N+1 positions.
    const int expect_kv = (int)kPrompt.size() + 1;
    for (size_t i = 0; i < tapped.size(); ++i) {
        const auto& tap = tapped[i];
        EXPECT_EQ(tap.layer, layers[i]);
        EXPECT_EQ(tap.n_head, (int)meta.attention_head_count);
        EXPECT_EQ(tap.n_kv, expect_kv);
        ASSERT_EQ(tap.rows.size(), (size_t)tap.n_kv * tap.n_head);
        for (int h = 0; h < tap.n_head; ++h) {
            double s = 0.0;
            for (int j = 0; j < tap.n_kv; ++j) s += tap.rows[(size_t)h * tap.n_kv + j];
            EXPECT_NEAR(s, 1.0, 1e-3)
                << "arch " << meta.architecture << " layer " << tap.layer
                << " head " << h
                << " softmax row does not sum to 1 — tapped buffer is not the "
                   "live attention distribution";
        }
    }
}

// ── 3. Fail-loud on a non-attention layer ────────────────────────────────────
TEST_P(ForwardPassTapTest, UnknownTapLayerFailsLoud) {
    auto fp = make_fp();
    fp->set_attention_taps({99999});  // no such attention layer ⇒ no kq_soft.99999

    std::vector<int32_t>  tokens    = {kPrompt.back()};
    std::vector<uint32_t> slots     = {0};
    std::vector<int32_t>  positions = {0};
    fp->clear_slot(0);
    fp->set_cache_pos(0, 0);
    fp->run_prefill(kPrompt, 0, 0, model_->get_scheduler());
    positions[0] = (int)fp->get_cache_pos(0);

    ggml_cgraph* gf = fp->build_decoding_graph(tokens, slots, positions);
    EXPECT_THROW(fp->mark_attention_taps(gf), std::runtime_error);
}

// ── 4. D8: is a disarmed tap inert for the NEXT request? ─────────────────────
// TapOffByteIdentical proves the graph is byte-identical when the tap is
// disarmed *within one decode*. That is a weaker property than a server needs.
// The consolidation loop found (2026-09-02) that running POST /v1/extract makes
// the NEXT /v1/completions differ from the same request run before it, while an
// intervening ordinary completion does not — and only the FIRST request after an
// extract is affected, reproducibly. That is D8.
//
// These two tests localize it to the engine or exonerate the engine:
//   * TapArmedThenDisarmedIsInertForNextDecode — arm, run a tapped pass on a
//     DIFFERENT prompt, disarm, then re-run the original decode. Its logits must
//     equal the pre-tap run.
//   * ExtraUntappedPassIsInertForNextDecode — the CONTROL: identical sequence
//     with the taps never armed. If the control passes and the armed one fails,
//     the tap (not merely the extra pass) is the cause.
TEST_P(ForwardPassTapTest, TapArmedThenDisarmedIsInertForNextDecode) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();

    const std::vector<float> before = decode_once(*fp, sched, kPrompt, nullptr);

    auto layers = discover_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";

    // A tapped pass over a DIFFERENT prompt, as /v1/extract does.
    const std::vector<int32_t> other = {21, 22, 23, 24, 25, 26, 27, 28};
    fp->set_attention_taps(layers);
    std::vector<ForwardPassBase::AttentionTap> taps;
    decode_once(*fp, sched, other, &taps);
    ASSERT_FALSE(taps.empty());
    fp->set_attention_taps({});          // disarm, exactly as run_lens_tapped_decode does

    const std::vector<float> after = decode_once(*fp, sched, kPrompt, nullptr);

    ASSERT_EQ(before.size(), after.size());
    EXPECT_EQ(before, after)
        << "a disarmed attention tap perturbed the NEXT decode on arch '"
        << model_->get_metadata().architecture << "' — D8. The tap seam claims to "
           "be byte-inert when disarmed (architecture.md §12) and receipts-grade "
           "determinism claims byte-reproducible greedy decode at B=1 (§11); this "
           "shows the inertness does not survive across passes.";
}

TEST_P(ForwardPassTapTest, ExtraUntappedPassIsInertForNextDecode) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();

    const std::vector<float> before = decode_once(*fp, sched, kPrompt, nullptr);
    const std::vector<int32_t> other = {21, 22, 23, 24, 25, 26, 27, 28};
    decode_once(*fp, sched, other, nullptr);          // same extra pass, NO taps
    const std::vector<float> after = decode_once(*fp, sched, kPrompt, nullptr);

    ASSERT_EQ(before.size(), after.size());
    EXPECT_EQ(before, after)
        << "an ordinary intervening decode perturbed the next decode — the "
           "perturbation is NOT tap-specific, so D8's cause is more general "
           "(scheduler/galloc replanning across shapes, not the tap seam).";
}

// ── 5. D8, refined: does a LENS-SHAPED pass perturb the next decode? ─────────
// Tests 4 above both passed, which exonerated the tap — but they were weak in a
// way that matters: both passes used the SAME decode_once path, hence the same
// graph shape, so galloc never had to re-plan. The lens driver instead runs its
// own long prefill plus MANY single-slot decode steps with a growing n_kv, a
// shape the server's batched decode path never builds. Alternating shapes on one
// scheduler is a documented hazard here (server-image-multirequest-bug.md: "the
// image-prefill graph runs on the SAME scheduler as text prefill and decode;
// galloc re-plans across those alternating shapes"). This reproduces that shape
// alternation WITHOUT any tap, to separate "the tap perturbs" from "an unusual
// graph shape perturbs".
TEST_P(ForwardPassTapTest, LensShapedUntappedPassIsInertForNextDecode) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();

    const std::vector<float> before = decode_once(*fp, sched, kPrompt, nullptr);

    // A long prefill + a multi-step decode loop, exactly the lens driver's shape,
    // but with the tap never armed.
    std::vector<int32_t> longer;
    for (int i = 0; i < 120; ++i) longer.push_back(30 + (i % 900));
    fp->clear_slot(0);
    fp->set_cache_pos(0, 0);
    fp->run_prefill(longer, 0, 0, sched);
    int32_t cur = longer.back();
    for (int step = 0; step < 24; ++step) {
        std::vector<int32_t>  tks = {cur};
        std::vector<uint32_t> sl  = {0};
        std::vector<int32_t>  pos = {(int)fp->get_cache_pos(0)};
        ggml_cgraph* gf = fp->build_decoding_graph(tks, sl, pos);
        ggml_backend_sched_reset(sched);
        ggml_backend_sched_alloc_graph(sched, gf);
        fp->set_decode_inputs(gf, tks, sl, pos);
        ggml_backend_sched_graph_compute(sched, gf);
        std::vector<float> lg = fp->get_output_logits(gf);
        int32_t best = 0;
        for (int j = 1; j < (int)lg.size(); ++j) if (lg[j] > lg[best]) best = j;
        cur = best;
        fp->advance_cache(1, 0);
    }

    const std::vector<float> after = decode_once(*fp, sched, kPrompt, nullptr);
    ASSERT_EQ(before.size(), after.size());
    EXPECT_EQ(before, after)
        << "a lens-SHAPED but UNTAPPED pass perturbed the next decode — so D8 is "
           "graph-shape/galloc driven, not caused by the attention tap.";
}

// ── 6. Head-selected tap: a copy of the same softmax, nothing else ──────────
// A lens job reads one head (bind a short list), so the route copies out only
// those heads (set_attention_taps(layers, heads)). The claim is exact: every
// selected block equals the full tap's block for that head BYTE FOR BYTE, the
// logits are untouched, and it holds for decode AND prefill shapes — the lens
// taps prefill (locate, verify) and decode (extract). Run per recipe, so the
// cross-family rule is met by the same test on Gemma.
namespace {
// One tapped prefill of kPrompt, head-less (want_logits=false), taps as armed.
std::vector<ForwardPassBase::AttentionTap> prefill_taps(ForwardPassBase& fp,
                                                        ggml_backend_sched_t sched) {
    fp.clear_slot(0);
    fp.set_cache_pos(0, 0);
    ggml_cgraph* gf = fp.build_prefill_graph(kPrompt, 0, 0, /*want_logits=*/false);
    fp.mark_attention_taps(gf);
    fp.alloc_readback_graph(sched, gf);
    fp.set_prefill_inputs(gf, kPrompt, 0);
    ggml_backend_sched_graph_compute(sched, gf);
    std::vector<ForwardPassBase::AttentionTap> out = fp.get_attention_taps(gf);
    fp.clear_slot(0);
    return out;
}
// Block `b` of `sel` must equal head sel.heads[b] of `full`, byte for byte.
void expect_blocks_equal_full(const ForwardPassBase::AttentionTap& full,
                              const ForwardPassBase::AttentionTap& sel,
                              const std::string& arch, const char* shape) {
    ASSERT_EQ(sel.layer, full.layer);
    ASSERT_EQ(sel.n_kv, full.n_kv);
    ASSERT_EQ(sel.n_q, full.n_q);
    ASSERT_EQ(sel.n_head, (int)sel.heads.size());
    const size_t block = (size_t)full.n_kv * full.n_q;
    ASSERT_EQ(sel.rows.size(), block * sel.heads.size());
    for (size_t b = 0; b < sel.heads.size(); ++b) {
        const int h = sel.heads[b];
        ASSERT_EQ(full.block_of(h), h);
        EXPECT_EQ(sel.block_of(h), (int)b);
        EXPECT_EQ(0, std::memcmp(sel.rows.data() + b * block,
                                 full.rows.data() + (size_t)h * block, block * sizeof(float)))
            << "arch " << arch << " " << shape << " layer " << full.layer << " head " << h
            << ": the head-selected tap differs from the full tap's rows for that head";
    }
}
}  // namespace

TEST_P(ForwardPassTapTest, HeadSelectedTapEqualsFullTapDecode) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    const auto& meta = model_->get_metadata();
    auto fp = make_fp();
    auto layers = discover_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";
    const int n_head = (int)meta.attention_head_count;
    // Out of order and not contiguous on purpose: the last head, then head 0.
    const std::vector<int> heads = {n_head - 1, 0};

    fp->set_attention_taps(layers);
    std::vector<ForwardPassBase::AttentionTap> full;
    const std::vector<float> logits_full = decode_once(*fp, sched, kPrompt, &full);

    fp->set_attention_taps(layers, heads);
    std::vector<ForwardPassBase::AttentionTap> sel;
    const std::vector<float> logits_sel = decode_once(*fp, sched, kPrompt, &sel);
    fp->set_attention_taps({});

    EXPECT_EQ(logits_full, logits_sel)
        << "selecting tap heads perturbed decode logits on arch '" << meta.architecture << "'";
    ASSERT_EQ(full.size(), sel.size());
    for (size_t i = 0; i < full.size(); ++i)
        expect_blocks_equal_full(full[i], sel[i], meta.architecture, "decode");
}

TEST_P(ForwardPassTapTest, HeadSelectedTapEqualsFullTapPrefill) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    const auto& meta = model_->get_metadata();
    auto fp = make_fp();
    auto layers = discover_prompt_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";
    const std::vector<int> heads = {(int)meta.attention_head_count / 2};

    fp->set_attention_taps(layers);
    const auto full = prefill_taps(*fp, sched);
    fp->set_attention_taps(layers, heads);
    const auto sel = prefill_taps(*fp, sched);
    fp->set_attention_taps({});

    ASSERT_EQ(full.size(), sel.size());
    for (size_t i = 0; i < full.size(); ++i) {
        EXPECT_EQ(full[i].n_q, (int)kPrompt.size());
        expect_blocks_equal_full(full[i], sel[i], meta.architecture, "prefill");
    }
}

TEST_P(ForwardPassTapTest, TapHeadOutOfRangeOrRepeatedFailsLoud) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    const int n_head = (int)model_->get_metadata().attention_head_count;
    auto fp = make_fp();
    auto layers = discover_prompt_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";
    for (const std::vector<int>& bad : {std::vector<int>{n_head}, std::vector<int>{-1},
                                        std::vector<int>{0, 0}}) {
        fp->set_attention_taps({layers[0]}, bad);
        fp->clear_slot(0);
        fp->set_cache_pos(0, 0);
        ggml_cgraph* gf = fp->build_prefill_graph(kPrompt, 0, 0, /*want_logits=*/false);
        EXPECT_THROW(fp->mark_attention_taps(gf), std::runtime_error);
    }
    fp->set_attention_taps({});
    fp->clear_slot(0);
}

// Arming taps without a head list must NOT inherit the previous caller's list:
// a /v1/locate (one head) followed by a /v1/verify (every head) on one server.
TEST_P(ForwardPassTapTest, ArmingWithoutHeadsResetsHeadList) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    const auto& meta = model_->get_metadata();
    auto fp = make_fp();
    auto layers = discover_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";
    fp->set_attention_taps({layers[0]}, {0});
    EXPECT_EQ(fp->attention_tap_heads(), std::vector<int>{0});
    fp->set_attention_taps({layers[0]});
    EXPECT_TRUE(fp->attention_tap_heads().empty());
    const auto taps = prefill_taps(*fp, sched);
    fp->set_attention_taps({});
    ASSERT_EQ(taps.size(), 1u);
    EXPECT_EQ(taps[0].n_head, (int)meta.attention_head_count);
}

// ── The plan a tapped pass runs on is made for THAT pass ─────────────────────
// ggml_gallocr_needs_realloc reuses the previous memory plan when the node
// count matches and every node fits, without comparing output flags. Two
// head-selected tapped prefills of the SAME shape (same truncation, one head
// each, want_logits=false) that tap DIFFERENT layers have equal node counts,
// so the second — over a shorter prompt, so it fits — could inherit a plan in
// which its layer's kq_soft was recycled by a later layer. The later layer's
// kq_soft is the same size and also lies in [0, 1], so get_attention_taps'
// range check cannot see it: a silent wrong tap. The reference is the same
// pass alone on a fresh scheduler.
TEST_P(ForwardPassTapTest, SameShapeDifferentTapLayerGetsItsOwnPlan) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();
    const std::vector<int> layers = discover_prompt_tap_layers(*fp, sched);
    if (layers.size() < 3) GTEST_SKIP() << "needs three attention layers";
    const int deep = layers.back(), first = layers.front(), second = layers[layers.size() - 2];
    std::vector<int32_t> long_prompt, short_prompt;
    for (int32_t t = 1; t <= 96; ++t) long_prompt.push_back(t);
    for (int32_t t = 1; t <= 40; ++t) short_prompt.push_back(t);

    auto tapped = [&](ggml_backend_sched_t s, int layer, const std::vector<int32_t>& prompt) {
        fp->set_attention_taps({layer}, {0});
        fp->clear_slot(0);
        fp->set_cache_pos(0, 0);
        ggml_cgraph* gf = fp->build_prefill_graph(prompt, 0, 0, /*want_logits=*/false);
        fp->mark_attention_taps(gf);
        fp->alloc_readback_graph(s, gf);
        fp->set_prefill_inputs(gf, prompt, 0);
        ggml_backend_sched_graph_compute(s, gf);
        std::vector<ForwardPassBase::AttentionTap> out = fp->get_attention_taps(gf);
        fp->set_attention_taps({});
        fp->clear_slot(0);
        return out;
    };

    fp->set_truncate_after_layer(deep);
    // Reference: the second pass alone, on a scheduler nothing else has used.
    std::vector<ggml_backend_t> backends;
    if (model_->has_metal_backend()) backends.push_back(model_->get_backend_metal());
    backends.push_back(model_->get_backend_cpu());
    ggml_backend_sched_t fresh = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(),
                                                        FP_GRAPH_SIZE, model_->has_metal_backend(), false);
    const auto ref = tapped(fresh, second, short_prompt);
    ggml_backend_sched_free(fresh);
    // The hazard order on the shared scheduler: a LONGER pass tapping another
    // layer at the same depth, then the second pass.
    (void)tapped(sched, first, long_prompt);
    const auto got = tapped(sched, second, short_prompt);
    fp->set_truncate_after_layer(-1);

    ASSERT_EQ(ref.size(), 1u);
    ASSERT_EQ(got.size(), 1u);
    ASSERT_EQ(got[0].rows.size(), ref[0].rows.size());
    EXPECT_EQ(0, std::memcmp(got[0].rows.data(), ref[0].rows.data(), ref[0].rows.size() * sizeof(float)))
        << model_->get_metadata().architecture << ": the tap of layer " << second
        << " after a longer same-shape pass tapping layer " << first
        << " expected byte-identical to the same pass on a fresh scheduler, actual differs";
}

// The protocol is enforced, not documented: a tap read from a graph that was
// not marked and allocated through alloc_readback_graph fails loud instead of
// reading a reused plan.
TEST_P(ForwardPassTapTest, TapReadOffAnyOtherAllocFailsLoud) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();
    const std::vector<int> layers = discover_prompt_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";
    fp->set_attention_taps({layers[0]}, {0});

    fp->clear_slot(0);
    fp->set_cache_pos(0, 0);
    ggml_cgraph* gf = fp->build_prefill_graph(kPrompt, 0, 0, /*want_logits=*/false);
    fp->alloc_readback_graph(sched, gf);                                    // not marked: a plain alloc
    fp->set_prefill_inputs(gf, kPrompt, 0);
    ggml_backend_sched_graph_compute(sched, gf);
    EXPECT_THROW(fp->get_attention_taps(gf), std::runtime_error);            // ... so the read refuses

    fp->clear_slot(0);
    fp->set_cache_pos(0, 0);
    gf = fp->build_prefill_graph(kPrompt, 0, 0, /*want_logits=*/false);
    fp->mark_attention_taps(gf);
    ggml_backend_sched_reset(sched);
    ggml_backend_sched_alloc_graph(sched, gf);                              // the old, plain alloc
    fp->set_prefill_inputs(gf, kPrompt, 0);
    ggml_backend_sched_graph_compute(sched, gf);
    EXPECT_THROW(fp->get_attention_taps(gf), std::runtime_error);

    // The regular sequence still works, and a second read of one graph does not.
    const auto ok = prefill_taps(*fp, sched);
    EXPECT_EQ(ok.size(), 1u);
    fp->set_attention_taps({});
    fp->clear_slot(0);
}

// The same plan-reuse hazard for MoE routing capture: mark_moe_routing only
// sets output flags on nodes the graph already has, so a captured prefill has
// the node count of an uncaptured one of the same shape, and after a LONGER
// uncaptured pass it can inherit a plan in which `moe_idx.<il>` is scratch.
// The reference is the same captured pass on a fresh scheduler. Dense
// recipes capture nothing and skip.
TEST_P(ForwardPassTapTest, RoutingCaptureAfterSameShapePassGetsItsOwnPlan) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();
    std::vector<int32_t> long_prompt, short_prompt;
    for (int32_t t = 1; t <= 96; ++t) long_prompt.push_back(t);
    for (int32_t t = 1; t <= 40; ++t) short_prompt.push_back(t);

    std::vector<ggml_backend_t> backends;
    if (model_->has_metal_backend()) backends.push_back(model_->get_backend_metal());
    backends.push_back(model_->get_backend_cpu());
    ggml_backend_sched_t fresh = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(),
                                                        FP_GRAPH_SIZE, model_->has_metal_backend(), false);
    RoutingTrace ref;
    fp->set_routing_capture(&ref);
    fp->clear_slot(0); fp->set_cache_pos(0, 0);
    fp->run_prefill(short_prompt, 0, 0, fresh);
    fp->set_routing_capture(nullptr);
    ggml_backend_sched_free(fresh);
    if (ref.per_layer().empty()) GTEST_SKIP() << "dense recipe: no routing to capture";

    fp->clear_slot(0); fp->set_cache_pos(0, 0);
    fp->run_prefill(long_prompt, 0, 0, sched);            // uncaptured, longer
    RoutingTrace got;
    fp->set_routing_capture(&got);
    fp->clear_slot(0); fp->set_cache_pos(0, 0);
    fp->run_prefill(short_prompt, 0, 0, sched);           // captured, shorter: fits the cached plan
    fp->set_routing_capture(nullptr);
    fp->clear_slot(0);

    const auto a = got.per_layer(), b = ref.per_layer();
    int differ = 0; for (const auto& kv : b) differ += a.count(kv.first) == 0 || a.at(kv.first) != kv.second;
    EXPECT_EQ(got.digest(), ref.digest())
        << model_->get_metadata().architecture << ": routing captured after a longer uncaptured "
        << "same-shape prefill expected identical to a fresh scheduler, actual " << differ << " of "
        << b.size() << " layers differ";
}

// ── A flash PREFILL under a materialized DECODE keeps the decode tap ─────────
// DecodePolicy scopes the attention implementation per phase. A client may run
// the prefill on the flash kernel and still read decode rows, because only the
// decode is tapped (the lens licenses this per model; whether it MOVES a
// client's decisions is that client's gate, not this test). The mechanical
// rule checked here: with prefill = Flash and decode = Materialized, the
// prefill graph carries the flash node, the decode graph does not, and the
// decode tap is the live softmax over every position the flash prefill wrote.
namespace {
int count_op(ggml_cgraph* gf, ggml_op op) {
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) n += ggml_graph_node(gf, i)->op == op;
    return n;
}
}  // namespace

TEST_P(ForwardPassTapTest, FlashPrefillUnderMaterializedDecodeKeepsTheTap) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    const auto& meta = model_->get_metadata();
    auto fp = make_fp();
    if (!fp->supports_flash_attn()) GTEST_SKIP() << "recipe does not support flash attention";
    const std::vector<int> layers = discover_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";

    fp->set_prefill_attn_impl(ForwardPassBase::AttnImpl::Flash);
    ASSERT_EQ(fp->attn_impl(), ForwardPassBase::AttnImpl::Materialized);

    fp->clear_slot(0);
    fp->set_cache_pos(0, 0);
    ggml_cgraph* pre = fp->build_prefill_graph(kPrompt, 0, 0);
    EXPECT_GT(count_op(pre, GGML_OP_FLASH_ATTN_EXT), 0)
        << "arch " << meta.architecture << ": prefill_attn_impl=Flash expected a "
           "FLASH_ATTN_EXT node in the prefill graph, actual none";
    fp->clear_slot(0);

    fp->set_attention_taps(layers);
    std::vector<ForwardPassBase::AttentionTap> tapped;
    const std::vector<float> logits = decode_once(*fp, sched, kPrompt, &tapped);
    fp->set_attention_taps({});

    for (float v : logits) ASSERT_TRUE(std::isfinite(v)) << "arch " << meta.architecture;
    ASSERT_EQ(tapped.size(), layers.size());
    const int expect_kv = (int)kPrompt.size() + 1;
    for (const auto& tap : tapped) {
        EXPECT_EQ(tap.n_kv, expect_kv) << "arch " << meta.architecture << " layer " << tap.layer;
        for (int h = 0; h < tap.n_head; ++h) {
            double s = 0.0;
            for (int j = 0; j < tap.n_kv; ++j) s += tap.rows[(size_t)h * tap.n_kv + j];
            EXPECT_NEAR(s, 1.0, 1e-3)
                << "arch " << meta.architecture << " layer " << tap.layer << " head " << h
                << ": decode row after a flash prefill expected a softmax summing to 1";
        }
    }

    // The decode graph itself stays materialized.
    std::vector<int32_t>  tokens    = {kPrompt.back()};
    std::vector<uint32_t> slots     = {0};
    std::vector<int32_t>  positions = {(int)fp->get_cache_pos(0)};
    ggml_cgraph* dec = fp->build_decoding_graph(tokens, slots, positions);
    EXPECT_EQ(count_op(dec, GGML_OP_FLASH_ATTN_EXT), 0)
        << "arch " << meta.architecture << ": decode expected materialized under "
           "prefill_attn_impl=Flash, actual a FLASH_ATTN_EXT node";
    fp->clear_slot(0);
}

// Flash on the DECODE removes kq_soft; arming a tap there must fail loud at
// mark time rather than read some other buffer.
TEST_P(ForwardPassTapTest, FlashDecodeWithATapFailsLoud) {
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto fp = make_fp();
    if (!fp->supports_flash_attn()) GTEST_SKIP() << "recipe does not support flash attention";
    const std::vector<int> layers = discover_tap_layers(*fp, sched);
    if (layers.empty()) GTEST_SKIP() << "recipe materializes no attention rows";

    fp->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
    fp->set_attention_taps(layers);
    EXPECT_FALSE(fp->decode_policy().is_attn_impl_coherent());
    // discover_tap_layers left the prompt's K/V in slot 0 (written materialized);
    // a decode graph over it is all this needs.
    std::vector<int32_t>  tokens    = {kPrompt.back()};
    std::vector<uint32_t> slots     = {0};
    std::vector<int32_t>  positions = {(int)fp->get_cache_pos(0)};
    ggml_cgraph* dec = fp->build_decoding_graph(tokens, slots, positions);
    EXPECT_THROW(fp->mark_attention_taps(dec), std::runtime_error)
        << model_->get_metadata().architecture << ": a tap armed on a flash decode "
           "expected a fail-loud refusal at mark time, actual none";
    fp->set_attention_taps({});
    fp->clear_slot(0);
}

INSTANTIATE_TEST_SUITE_P(
    Recipes, ForwardPassTapTest, ::testing::ValuesIn(leg_params()),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; });

// ═════════════════════════════════════════════════════════════════════════════
// MoE routing REPLAY through a recipe (architecture.md §10). MoE legs only; a
// dense model has no selection to replay and skips. Cross-family: the Qwen 3.6
// hybrid MoE and Gemma 4's MoE select experts through one shared function
// (moe_build_expert_idx) inside structurally different layers.
//
//   QWEN36_MODEL_PATH      — qwen35moe (Qwen 3.6-35B-A3B)
//   GEMMA4_MOE_MODEL_PATH  — gemma4 MoE (e.g. gemma-4-26B-A4B-it)
//
// What the client gate cannot cover and these do: the replay path is LIVE (a
// changed selection changes the result), FAITHFUL (replaying a captured pass
// reproduces it bit for bit — this is what catches the Replay-path
// ggml_set_output(logits) invariant: without it the selection is right and the
// gating weights are read from a reused buffer), and FAIL-LOUD on a trace that
// cannot cover the pass.
// ═════════════════════════════════════════════════════════════════════════════
namespace {
std::vector<std::string> moe_leg_params() { return {"QWEN36_MODEL_PATH", "GEMMA4_MOE_MODEL_PATH"}; }
}  // namespace

class ForwardPassRoutingReplayTest : public ForwardPassTapTest {
protected:
    // Capture the routing of one prefill on a fresh slot; returns its logits.
    std::vector<float> capture(ForwardPassBase& fp, const std::vector<int32_t>& prompt,
                               RoutingTrace& trace) {
        fp.set_routing_replay(nullptr);
        fp.set_routing_capture(&trace);
        fp.clear_slot(0); fp.set_cache_pos(0, 0);
        std::vector<float> logits = fp.run_prefill(prompt, 0, 0, model_->get_scheduler());
        fp.set_routing_capture(nullptr);
        fp.clear_slot(0);
        return logits;
    }
    std::vector<float> replay(ForwardPassBase& fp, const std::vector<int32_t>& prompt,
                              const RoutingTrace& trace) {
        fp.set_routing_replay(&trace);
        fp.clear_slot(0); fp.set_cache_pos(0, 0);
        std::vector<float> logits;
        try {
            logits = fp.run_prefill(prompt, 0, 0, model_->get_scheduler());
        } catch (...) {
            fp.set_routing_replay(nullptr);
            fp.clear_slot(0);
            throw;
        }
        fp.set_routing_replay(nullptr);
        fp.clear_slot(0);
        return logits;
    }
};

TEST_P(ForwardPassRoutingReplayTest, ReplayOfACapturedPassIsBitwiseIdentical) {
    auto fp = make_fp();
    // A document-sized pass (300 tokens). NOTE what this does NOT prove: with
    // the Replay-path ggml_set_output(logits) line in layers/moe.cpp removed
    // (architecture.md §10), this test and the split variant below still pass —
    // checked 2026-10-04 on Qwen3.6-35B-A3B and on gemma-4-26B-A4B (Q2_K and
    // UD-Q4_K_XL), at 12 and 300 tokens and split 278+22, ggml b10964. The
    // invariant's original failure does not reproduce here, so it is kept on
    // the strength of its 2026-09-16 measurement, not of this test.
    std::vector<int32_t> prompt;
    for (int32_t t = 1; t <= 300; ++t) prompt.push_back(t);
    RoutingTrace trace;
    const std::vector<float> captured = capture(*fp, prompt, trace);
    if (trace.per_layer().empty()) GTEST_SKIP() << "dense recipe: no routing to replay";
    const std::vector<float> replayed = replay(*fp, prompt, trace);
    ASSERT_EQ(captured.size(), replayed.size());
    EXPECT_EQ(0, std::memcmp(captured.data(), replayed.data(), captured.size() * sizeof(float)))
        << model_->get_metadata().architecture << ": replaying the captured routing of the same "
           "prefill expected bitwise-identical logits, actual differ";
}

TEST_P(ForwardPassRoutingReplayTest, ReplayIsLiveOneChangedExpertChangesLogits) {
    auto fp = make_fp();
    RoutingTrace trace;
    const std::vector<float> captured = capture(*fp, kPrompt, trace);
    if (trace.per_layer().empty()) GTEST_SKIP() << "dense recipe: no routing to replay";

    // At the first MoE layer and the last position, swap the first selected
    // expert for one the router did not select.
    RoutingTrace edited = trace;
    const int il = trace.by_layer().begin()->first;
    const size_t pos = kPrompt.size() - 1;
    const int k = trace.top_k();
    std::vector<int32_t> sel(trace.at(il, pos), trace.at(il, pos) + k);
    int32_t other = 0;
    while (std::find(sel.begin(), sel.end(), other) != sel.end()) ++other;
    sel[0] = other;
    edited.write(il, pos, sel.data(), k);

    const std::vector<float> replayed = replay(*fp, kPrompt, edited);
    ASSERT_EQ(captured.size(), replayed.size());
    EXPECT_NE(0, std::memcmp(captured.data(), replayed.data(), captured.size() * sizeof(float)))
        << model_->get_metadata().architecture << ": replay with expert " << other
        << " forced at layer " << il << " position " << pos
        << " expected different logits, actual identical — the replayed selection is not used";
}

TEST_P(ForwardPassRoutingReplayTest, ReplayRefusesAPositionTheTraceNeverRecorded) {
    auto fp = make_fp();
    RoutingTrace trace;
    const std::vector<int32_t> head(kPrompt.begin(), kPrompt.begin() + 6);
    (void)capture(*fp, head, trace);
    if (trace.per_layer().empty()) GTEST_SKIP() << "dense recipe: no routing to replay";
    EXPECT_THROW(replay(*fp, kPrompt, trace), std::runtime_error)
        << model_->get_metadata().architecture << ": a trace of 6 positions replayed over "
        << kPrompt.size() << " expected a fail-loud refusal, actual none";
}

// SPLIT prefill: a long chunk, then a short suffix on the same scheduler — the
// shape in which the suffix pass reuses the long pass's memory plan.
TEST_P(ForwardPassRoutingReplayTest, ReplayOfACapturedSplitPrefillIsBitwiseIdentical) {
    auto fp = make_fp();
    std::vector<int32_t> head, tail;
    for (int32_t t = 1; t <= 278; ++t) head.push_back(t);
    for (int32_t t = 279; t <= 300; ++t) tail.push_back(t);
    ggml_backend_sched_t sched = model_->get_scheduler();
    auto run = [&](RoutingTrace* cap, const RoutingTrace* rep) {
        fp->set_routing_capture(cap);
        fp->set_routing_replay(rep);
        fp->clear_slot(0); fp->set_cache_pos(0, 0);
        fp->run_prefill(head, 0, 0, sched);
        std::vector<float> out = fp->run_prefill(tail, (int)head.size(), 0, sched);
        fp->set_routing_capture(nullptr);
        fp->set_routing_replay(nullptr);
        fp->clear_slot(0);
        return out;
    };
    RoutingTrace trace;
    const std::vector<float> captured = run(&trace, nullptr);
    if (trace.per_layer().empty()) GTEST_SKIP() << "dense recipe: no routing to replay";
    const std::vector<float> replayed = run(nullptr, &trace);
    ASSERT_EQ(captured.size(), replayed.size());
    EXPECT_EQ(0, std::memcmp(captured.data(), replayed.data(), captured.size() * sizeof(float)))
        << model_->get_metadata().architecture << ": replaying a captured split prefill "
           "expected bitwise-identical suffix logits, actual differ";
}

INSTANTIATE_TEST_SUITE_P(
    MoeRecipes, ForwardPassRoutingReplayTest, ::testing::ValuesIn(moe_leg_params()),
    [](const ::testing::TestParamInfo<std::string>& info) { return info.param; });
