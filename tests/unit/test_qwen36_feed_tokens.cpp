// test_qwen36_feed_tokens.cpp — Phase 1 of docs/plan-feed-tokens.md.
//
// feed_tokens(span, slot) advances a slot's model state (attention KV-append
// AND DeltaNet conv + recurrent overwrite) over a span of already-known
// tokens WITHOUT building the LM head. qwen36 is the highest-risk recipe
// (hybrid DeltaNet + attention + MoE) and is gated FIRST.
//
// Tests:
//   1. HeadlessGraphHasNoLogits — the one-site head guard actually prunes the
//      "logits" node when want_logits=false, and keeps it when true.
//   2. MidDecodeDifferential (the spine / correctness contract) — feeding a
//      span onto a NON-EMPTY mid-decode cache must leave the slot in a state
//      that produces the SAME next-token logits as feeding those same tokens
//      as N sequential single-token decode steps from the same starting
//      state. A fresh-prefill-from-0 comparison would prove nothing; this
//      starts from a populated cache. The reproducibility decision fork is
//      resolved: token-stable, global (docs/plan-feed-tokens.md).
//
// Requires a qwen35moe GGUF; self-skips when absent.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "engine/model.h"
#include "../../src/loader/tokenizer.h"
#include "../../src/models/qwen36.h"
#include "../../src/models/model_registry.h"

static std::string get_model_path() {
    if (const char* e = std::getenv("QWEN36_MODEL_PATH"))
        if (e[0]) return std::string(e);
    return "./Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf";
}

#define SKIP_IF_NO_MODEL()                                                 \
    do {                                                                   \
        FILE* _f = std::fopen(get_model_path().c_str(), "rb");             \
        if (!_f) GTEST_SKIP() << "qwen35moe model not found — skipping";   \
        std::fclose(_f);                                                   \
    } while (0)

class Qwen36FeedTokensTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        FILE* f = std::fopen(get_model_path().c_str(), "rb");
        if (!f) return;
        std::fclose(f);
        register_builtin_models();
        model_ = std::make_unique<Model>();
        model_->load_metadata(get_model_path());
        model_->load_tensors();
    }
    static void TearDownTestSuite() { model_.reset(); }
    static std::unique_ptr<Model> model_;
};
std::unique_ptr<Model> Qwen36FeedTokensTest::model_ = nullptr;

// ── Test 1: head guard prunes the logits node ────────────────────────────────

TEST_F(Qwen36FeedTokensTest, HeadlessGraphHasNoLogits) {
    SKIP_IF_NO_MODEL();
    const auto& meta = model_->get_metadata();
    Qwen36ForwardPass fp(*model_, &meta, 512, 1);

    std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};

    ggml_cgraph* gf_full = fp.build_prefill_graph(tokens, 0, 0, /*want_logits=*/true);
    EXPECT_NE(ggml_graph_get_tensor(gf_full, "logits"), nullptr)
        << "want_logits=true must keep the LM head";

    ggml_cgraph* gf_headless = fp.build_prefill_graph(tokens, 0, 0, /*want_logits=*/false);
    EXPECT_EQ(ggml_graph_get_tensor(gf_headless, "logits"), nullptr)
        << "want_logits=false must prune the LM head (the single head-guard site)";

    // State-write roots survive head pruning: the head-less graph must still
    // have nodes (KV cpy + DeltaNet conv/recurrent cpy are independent roots).
    EXPECT_GT(ggml_graph_n_nodes(gf_headless), 0)
        << "head-less graph must still carry the state-write roots";

    EXPECT_TRUE(fp.feed_tokens_supported())
        << "qwen36 is Phase 1 — must report feed_tokens supported";
}

// ── The correctness contract (spine) ─────────────────────────────────────────
//
// Reproducibility decision: RESOLVED — token-stable, global
// (docs/plan-feed-tokens.md → "Resolved decision: token-stable, global").
//
// Measured on qwen36:
//   feed_tokens(6-token span) vs 6 sequential single-token steps onto a
//   non-empty mid-decode cache →
//     option (a) bitwise   : FAILS  (max_abs_diff ≈ 3.34e-6, ~79% of logits)
//     option (b) token-stable: HOLDS (greedy top-1 identical)
//
// The spine is split into two tests:
//
//   1. MidDecodeDifferentialTokenStable — RUNS. Regression guard for the
//      resolved token-stable contract.
//   2. DISABLED_MidDecodeDifferentialBitwise — noise-floor measurement of the
//      FP divergence, gtest-disabled (not red in CI). Carries the 3.34e-6
//      measurement; run with --gtest_also_run_disabled_tests on request.

// Gate design (owner decision, docs/plan-feed-tokens.md): token-stable +
// a COARSE universal ceiling — same constant across qwen36/qwen35/gemma.
// qwen36 measures ≈3.34e-6 here, but gemma4 (parallel dense+MoE) diverges
// ~0.126 (expert-selection flip) while staying token-stable, falsifying
// any tight ε. The contract that holds across all 6 recipes is
// token-stable; this ceiling is only a gross-regression sanity net.
static constexpr float kFeedTokensMaxAbsDiff = 1.0f;

// Shared driver: runs Path A (feed_tokens) and Path B (N single steps) from
// the same non-empty mid-decode starting state and reports the metrics both
// split tests judge. A fresh-prefill-from-0 comparison would prove nothing;
// this deliberately starts from a populated cache (the entire risk surface).
struct DiffResult {
    size_t mismatches    = 0;
    float  max_abs_diff  = 0.0f;
    size_t top1_A        = 0;
    size_t top1_B        = 0;
    bool   token_stable  = false;
    size_t n_logits      = 0;
};

static DiffResult run_mid_decode_diff(Model& model) {
    const auto& meta = model.get_metadata();
    const uint32_t vocab = meta.vocab_size;
    ggml_backend_sched_t sched = model.get_scheduler();

    // Deterministic token ids (no tokenizer variance), all in-vocab.
    auto mk = [&](int base, int n) {
        std::vector<int32_t> v;
        for (int i = 0; i < n; ++i)
            v.push_back(static_cast<int32_t>((base + i * 7 + 3) % 1000));
        return v;
    };
    const std::vector<int32_t> init  = mk(11, 12);  // establishes non-empty cache
    const std::vector<int32_t> span  = mk(97,  6);  // the fed run
    const std::vector<int32_t> probe = {123};       // next-token prediction

    const int span_pos  = static_cast<int>(init.size());
    const int probe_pos = static_cast<int>(init.size() + span.size());

    // Path A: prefill init → feed_tokens(span) [head-less] → predict probe.
    Qwen36ForwardPass fpA(model, &meta, 1024, 1);
    fpA.run_prefill(init, 0, 0, sched);
    fpA.feed_tokens(span, 0, sched);
    std::vector<float> logits_A = fpA.run_prefill(probe, probe_pos, 0, sched);

    // Path B: prefill init → N sequential single-token steps → predict probe.
    Qwen36ForwardPass fpB(model, &meta, 1024, 1);
    fpB.run_prefill(init, 0, 0, sched);
    for (size_t i = 0; i < span.size(); ++i)
        fpB.run_prefill({span[i]}, span_pos + static_cast<int>(i), 0, sched);
    std::vector<float> logits_B = fpB.run_prefill(probe, probe_pos, 0, sched);

    EXPECT_EQ(logits_A.size(), logits_B.size());
    EXPECT_EQ(logits_A.size(), static_cast<size_t>(vocab) * probe.size());

    DiffResult r;
    r.n_logits = logits_A.size();
    for (size_t i = 0; i < logits_A.size(); ++i) {
        if (std::memcmp(&logits_A[i], &logits_B[i], sizeof(float)) != 0) {
            ++r.mismatches;
            r.max_abs_diff = std::max(r.max_abs_diff,
                                      std::fabs(logits_A[i] - logits_B[i]));
        }
    }
    auto argmax = [](const std::vector<float>& v) {
        return static_cast<size_t>(
            std::distance(v.begin(), std::max_element(v.begin(), v.end())));
    };
    r.top1_A = argmax(logits_A);
    r.top1_B = argmax(logits_B);
    r.token_stable = (r.top1_A == r.top1_B);
    return r;
}

// (1) Runs by default. Regression guard for the resolved token-stable contract.
TEST_F(Qwen36FeedTokensTest, MidDecodeDifferentialTokenStable) {
    SKIP_IF_NO_MODEL();
    DiffResult r = run_mid_decode_diff(*model_);

    EXPECT_TRUE(r.token_stable)
        << "feed_tokens(span) flipped the greedily-sampled token vs "
        << "N×single-step decode (top1_A=" << r.top1_A
        << " top1_B=" << r.top1_B << "). Option (b) token-stable no longer "
        << "holds — this is a regression beyond the resolved token-stable "
        << "contract, not the documented 3.34e-6 low-bit divergence.";

    EXPECT_LT(r.max_abs_diff, kFeedTokensMaxAbsDiff)
        << "feed_tokens(span) diverged from N×single-step decode by "
        << "max_abs_diff=" << r.max_abs_diff << " — past the coarse "
        << "gross-regression ceiling (" << kFeedTokensMaxAbsDiff << "). Not "
        << "chunked-recurrence FP noise (≈3.34e-6); a state-advance "
        << "regression (e.g. wrong positions / corrupt state).";
}

// (2) Disabled by default: noise-floor measurement of the FP divergence.
//     NOT red in CI. Carries the recorded measurement; run with
//     --gtest_also_run_disabled_tests on request.
TEST_F(Qwen36FeedTokensTest, DISABLED_MidDecodeDifferentialBitwise) {
    SKIP_IF_NO_MODEL();
    DiffResult r = run_mid_decode_diff(*model_);

    EXPECT_EQ(r.mismatches, 0u)
        << "NOISE-FLOOR MEASUREMENT (docs/plan-feed-tokens.md): "
        << "feed_tokens(span) is NOT bitwise-reproducible vs N×single-step "
        << "decode on qwen36. mismatched logits=" << r.mismatches << "/"
        << r.n_logits << " max_abs_diff=" << r.max_abs_diff
        << " token_stable=" << (r.token_stable ? "true" : "false")
        << " (top1_A=" << r.top1_A << " top1_B=" << r.top1_B << "). "
        << "Recorded measurement ≈3.34e-6 (chunked DeltaNet recurrence FP "
        << "reduction order, not an adapter defect). The resolved contract "
        << "is token-stable, global — this strict bitwise variant is kept "
        << "as a diagnostic tool, not a shipping gate.";
}

// ── Chunked prefill (qwen36, after qwen35's 2026-12-07 change) ───────────────
//
// A prompt longer than kPrefillChunk runs as several graphs. The reference is
// the SAME recipe with the opt-in turned off, i.e. one graph over the whole
// prompt. Every greedy token equal, plus a coarse logit ceiling: the
// feed_tokens one (kFeedTokensMaxAbsDiff) materialized,
// kChunkedFlashMaxAbsDiff under flash. A chunk that lost the DeltaNet
// conv/recurrent state or the earlier KV rows should break the token rule.
//
// Flash ceiling 3.0 (owner decision, 2026-12-08). Flash on this MoE model is
// batch-shape sensitive on logits far below the top one. Measured on the 35B
// Q2_K_XL (M5 Pro), identical tokens throughout: chunked vs one-shot up to
// 2.24, while flash one-shot vs materialized one-shot, no chunking at all, is
// already up to 1.90.
static constexpr float kChunkedFlashMaxAbsDiff = 3.0f;

// Every attention layer of the graph reads one mask, not one each.
TEST_F(Qwen36FeedTokensTest, PrefillGraphHasOneSharedMask) {
    SKIP_IF_NO_MODEL();
    const auto& meta = model_->get_metadata();
    Qwen36ForwardPass fp(*model_, &meta, 512, 1);
    const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    for (bool flash : {false, true}) {
        fp.set_prefill_attn_impl(flash ? DecodePolicy::AttnImpl::Flash
                                       : DecodePolicy::AttnImpl::Materialized);
        ggml_cgraph* gf = fp.build_prefill_graph(tokens, 0, 0);
        const ggml_tensor* mask = ggml_graph_get_tensor(gf, "kq_mask");
        ASSERT_NE(mask, nullptr);
        EXPECT_EQ(mask->ne[0], 8);
        EXPECT_EQ(mask->ne[1], 8);
        EXPECT_EQ(ggml_graph_get_tensor(gf, "kq_mask_f16") != nullptr, flash);
        for (uint32_t il = 0; il < meta.block_count; ++il)
            EXPECT_EQ(ggml_graph_get_tensor(gf, ("kq_mask." + std::to_string(il)).c_str()),
                      nullptr) << "per-layer mask on layer " << il;
    }
}

namespace {

// Records the width of every prefill graph, so a test cannot pass with the
// chunked pass having quietly run one graph.
class RecordingQwen36 : public Qwen36ForwardPass {
public:
    using Qwen36ForwardPass::Qwen36ForwardPass;
    std::vector<size_t> widths;
    ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& tokens, int pos,
                                     uint32_t slot_idx, bool want_logits) override {
        widths.push_back(tokens.size());
        return Qwen36ForwardPass::build_prefill_graph(tokens, pos, slot_idx, want_logits);
    }
};

class OneShotQwen36 : public RecordingQwen36 {
public:
    using RecordingQwen36::RecordingQwen36;
    bool supports_chunked_prefill() const override { return false; }
};

// Order-ledger text ending in an unfinished lookup, cut to exactly n tokens.
std::vector<int32_t> ledger_prompt(Model& model, size_t n) {
    static const char* cities[] = {"Hamburg", "Lyon", "Porto", "Gdansk", "Turin"};
    std::string text;
    for (int i = 0; i < static_cast<int>(n) / 8; ++i)
        text += "Order " + std::to_string(1000 + i) + " shipped from " +
                cities[(i * 3) % 5] + " with " + std::to_string((i * 37) % 91 + 2) +
                " crates.\n";
    std::vector<int32_t> ids = model.get_tokenizer()->encode(text);
    const std::vector<int32_t> tail =
        model.get_tokenizer()->encode("\nOrder 1003 shipped from");
    if (ids.size() + tail.size() < n)
        throw std::runtime_error("ledger_prompt: expected >= " + std::to_string(n) +
                                 " tokens, actual " + std::to_string(ids.size()));
    ids.resize(n - tail.size());
    ids.insert(ids.end(), tail.begin(), tail.end());
    return ids;
}

size_t argmax_of(const std::vector<float>& v) {
    return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

struct ChunkCase {
    bool   flash         = false;
    size_t head          = 0;      // run first, so the long span starts at pos > 0
    size_t span          = 6500;   // the long span (3 chunk boundaries)
    size_t fed           = 0;      // of the span, feed_tokens first (server checkpoint)
    bool   output_hidden = false;  // the MTP-mode graph: "hidden_out" marked
    bool   image         = false;  // a 4x4 synthetic image span before everything
};

// Both passes run the same calls, then 16 greedy tokens in lockstep.
void expect_chunked_matches_one_shot(Model& model, const ChunkCase& c) {
    const auto& meta = model.get_metadata();
    ggml_backend_sched_t sched = model.get_scheduler();
    const std::vector<int32_t> all = ledger_prompt(model, c.head + c.span);
    const std::vector<int32_t> head(all.begin(), all.begin() + c.head);
    const std::vector<int32_t> prompt(all.begin() + c.head, all.end());

    constexpr uint32_t kImgSide = 4, kImgRows = kImgSide * kImgSide;
    const size_t rows = all.size() + (c.image ? kImgRows : 0);

    const ggml_type kv = c.flash ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const uint32_t ctx = static_cast<uint32_t>(rows) + 64;
    RecordingQwen36 chunked(model, &meta, ctx, 1, kv);
    OneShotQwen36   oneshot(model, &meta, ctx, 1, kv);
    ASSERT_TRUE(chunked.supports_chunked_prefill());
    ASSERT_GT(c.span - c.fed, ForwardPassBase::kPrefillChunk);

    auto run = [&](Qwen36ForwardPass& fp) {
        if (c.flash) fp.set_prefill_attn_impl(DecodePolicy::AttnImpl::Flash);
        fp.set_output_hidden(c.output_hidden);
        if (c.image) {
            // As drive_prefill_chunks does: arm, record rows vs positions, feed.
            std::vector<float> embd(kImgRows * meta.embedding_length);
            for (size_t i = 0; i < embd.size(); ++i)
                embd[i] = 0.01f * static_cast<float>(static_cast<int>(i % 7) - 3);
            fp.set_image_embeddings(std::move(embd), 0, kImgRows, kImgSide, kImgSide);
            fp.note_span_rows_vs_positions(
                0, kImgRows, fp.image_span_is_2d() ? kImgSide : kImgRows);
            fp.feed_tokens(std::vector<int32_t>(kImgRows, all[0]), 0, sched, 0);
        }
        if (!head.empty()) fp.run_prefill(head, fp.get_rope_pos(0), 0, sched);
        if (c.fed > 0)
            fp.feed_tokens({prompt.begin(), prompt.begin() + c.fed}, 0, sched,
                           fp.get_rope_pos(0));
        return fp.run_prefill({prompt.begin() + c.fed, prompt.end()},
                              fp.get_rope_pos(0), 0, sched);
    };
    std::vector<float> a = run(chunked);
    std::vector<float> b = run(oneshot);
    for (size_t w : chunked.widths) ASSERT_LE(w, ForwardPassBase::kPrefillChunk);
    ASSERT_GT(chunked.widths.size(), oneshot.widths.size());
    ASSERT_EQ(*std::max_element(oneshot.widths.begin(), oneshot.widths.end()),
              std::max(c.fed, c.span - c.fed));
    ASSERT_EQ(chunked.get_cache_pos(0), rows);
    ASSERT_EQ(oneshot.get_cache_pos(0), rows);
    ASSERT_EQ(chunked.get_rope_pos(0), oneshot.get_rope_pos(0));

    float first = 0.0f, worst = 0.0f;
    std::string text;
    for (int step = 0; step <= 16; ++step) {
        ASSERT_EQ(a.size(), b.size());
        float d = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
        if (step == 0) first = d;
        worst = std::max(worst, d);
        const size_t ta = argmax_of(a), tb = argmax_of(b);
        ASSERT_EQ(ta, tb) << "greedy token split at step " << step;
        ASSERT_LT(d, c.flash ? kChunkedFlashMaxAbsDiff : kFeedTokensMaxAbsDiff)
            << "step " << step;
        if (step == 16) break;
        const int32_t t = static_cast<int32_t>(ta);
        text += model.get_tokenizer()->decode(t);
        a = chunked.run_prefill({t}, chunked.get_rope_pos(0), 0, sched);
        b = oneshot.run_prefill({t}, oneshot.get_rope_pos(0), 0, sched);
    }
    std::printf("[chunked] flash=%d head=%zu span=%zu fed=%zu hidden=%d image=%d "
                "next-token max|diff|=%g worst-over-17=%g graphs=%zu/%zu text=\"%s\"\n",
                c.flash ? 1 : 0, c.head, c.span, c.fed, c.output_hidden ? 1 : 0,
                c.image ? 1 : 0, first, worst, chunked.widths.size(),
                oneshot.widths.size(), text.c_str());
}

}  // namespace

TEST_F(Qwen36FeedTokensTest, ChunkedPrefillMatchesOneShot) {
    SKIP_IF_NO_MODEL();
    expect_chunked_matches_one_shot(*model_, ChunkCase{});
}

TEST_F(Qwen36FeedTokensTest, ChunkedPrefillMatchesOneShotFlash) {
    SKIP_IF_NO_MODEL();
    ChunkCase c;
    c.flash = true;
    expect_chunked_matches_one_shot(*model_, c);
}

// A warm turn (long span at pos > 0) split by the server's prompt checkpoint:
// feed_tokens itself chunks, then run_prefill chunks the remainder.
TEST_F(Qwen36FeedTokensTest, ChunkedPrefillFromWarmSlotThroughCheckpoint) {
    SKIP_IF_NO_MODEL();
    ChunkCase c;
    c.flash = true;
    c.head  = 300;
    c.fed   = 4300;
    expect_chunked_matches_one_shot(*model_, c);
}

// --speculative mtp arms the hidden output for the whole session; the prompt
// prefill takes no hidden_out, so it still chunks.
TEST_F(Qwen36FeedTokensTest, ChunkedPrefillWithMtpHiddenOutputArmed) {
    SKIP_IF_NO_MODEL();
    ChunkCase c;
    c.flash         = true;
    c.output_hidden = true;
    expect_chunked_matches_one_shot(*model_, c);
}

// Long text after an image: KV rows and rope positions differ (M-RoPE), and
// every later chunk's mask must be built over rows.
TEST_F(Qwen36FeedTokensTest, ChunkedPrefillAfterImageSpan) {
    SKIP_IF_NO_MODEL();
    ChunkCase c;
    c.flash = true;
    c.image = true;
    expect_chunked_matches_one_shot(*model_, c);
}

TEST_F(Qwen36FeedTokensTest, ArmedImageDisablesChunking) {
    SKIP_IF_NO_MODEL();
    const auto& meta = model_->get_metadata();
    Qwen36ForwardPass fp(*model_, &meta, 512, 1);
    EXPECT_TRUE(fp.supports_chunked_prefill());
    fp.set_image_embeddings(std::vector<float>(4 * meta.embedding_length, 0.0f), 0, 4, 2, 2);
    EXPECT_FALSE(fp.supports_chunked_prefill())
        << "a chunk boundary inside an armed image span would split it";
}
