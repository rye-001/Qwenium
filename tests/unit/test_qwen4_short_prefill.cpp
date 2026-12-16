// test_qwen4_short_prefill.cpp — Qwen4 steps with no complete QSA block yet (a
// block is 4 rows): a prefill of 1..3 tokens from position 0 used to abort
// (qsa_tail_rows absent). Every short shape is checked against the same position
// inside one long prefill.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "loader/tokenizer.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/qwen4.h"

namespace {

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

constexpr int kText = 40;   // ten QSA blocks

struct Check {
    size_t vocab = 0;
    std::vector<float> reference;   // [kText][vocab], one long prefill
    double worst = 0, worst_kl = 0;
    int flips = 0, n = 0;

    void at(int pos, const std::vector<float>& logits, const char* what) {
        ASSERT_EQ(logits.size(), vocab) << what << " pos " << pos;
        const float* want = reference.data() + static_cast<size_t>(pos) * vocab;
        double d = 0;
        size_t a = 0, b = 0;
        for (size_t i = 0; i < vocab; ++i) {
            ASSERT_TRUE(std::isfinite(logits[i])) << what << " pos " << pos;
            d = std::max(d, static_cast<double>(std::fabs(logits[i] - want[i])));
            if (logits[i] > logits[a]) a = i;
            if (want[i] > want[b]) b = i;
        }
        double za = 0, zb = 0, kl = 0;
        for (size_t i = 0; i < vocab; ++i) { za += std::exp(logits[i] - logits[a]); zb += std::exp(want[i] - want[b]); }
        for (size_t i = 0; i < vocab; ++i) {
            const double lq = want[i] - want[b] - std::log(zb), lp = logits[i] - logits[a] - std::log(za);
            kl += std::exp(lq) * (lq - lp);
        }
        worst = std::max(worst, d);
        worst_kl = std::max(worst_kl, kl);
        flips += a != b;
        ++n;
        // Different batch sizes are not bit-identical on Metal.
        // Near-tied expert choices move single tail logits by units on some
        // positions whatever the batch size, so the bound is on the distribution.
        EXPECT_LT(kl, 0.1) << what << " pos " << pos << " (max |logit diff| " << d << ")";
        EXPECT_EQ(a, b) << what << " pos " << pos;
    }
};

std::vector<float> step(Qwen4ForwardPass& fp, ggml_backend_sched_t sched, int32_t token) {
    const std::vector<uint32_t> slots{0};
    const std::vector<int32_t>  tokens{token};
    const std::vector<int32_t>  positions{static_cast<int32_t>(fp.get_cache_pos(0))};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = fp.get_output_logits(gf);
    fp.advance_cache(1, 0);
    return logits;
}

}  // namespace

TEST(Qwen4ShortPrefill, MatchesTheSamePositionOfALongPrefill) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();

    register_builtin_models();
    auto model = std::make_unique<Model>();
    model->load_metadata(model_path());
    model->load_tensors();

    std::ifstream in(std::string(QINF_SOURCE_DIR) + "/tests/fixtures/copy_spec_prompt.md", std::ios::binary);
    ASSERT_TRUE(in);
    std::stringstream ss;
    ss << in.rdbuf();
    std::vector<int32_t> text = model->get_tokenizer()->encode(ss.str());
    ASSERT_GE(text.size(), static_cast<size_t>(kText));
    text.resize(kText);

    ggml_backend_sched_t sched = model->get_scheduler();
    auto fp = std::make_unique<Qwen4ForwardPass>(*model, &model->get_metadata(), 512, 1, GGML_TYPE_F16);
    auto reset = [&] { fp->clear_slot(0); fp->set_cache_pos(0, 0); };
    auto feed = [&](int from, int to) {
        return fp->run_prefill(std::vector<int32_t>(text.begin() + from, text.begin() + to), from, 0, sched);
    };

    Check c;
    reset();
    const bool slice = fp->slice_prefill_head();
    fp->set_slice_prefill_head(false);
    c.reference = feed(0, kText);
    fp->set_slice_prefill_head(slice);
    c.vocab = c.reference.size() / kText;

    // Control: ordinary batch sizes, no short step (the noise floor).
    for (int head : {8, 17, 24}) {
        reset();
        feed(0, head);
        c.at(kText - 1, feed(head, kText), "control");
    }
    // One token after a prefill of >= 1 block: the one-token path, no short step.
    for (int head : {10, 16, 22, 34}) {
        reset();
        feed(0, head);
        std::vector<float> lg = feed(head, head + 1);
        double d = 0;
        for (size_t i = 0; i < c.vocab; ++i)
            d = std::max(d, static_cast<double>(std::fabs(lg[i] - c.reference[head * c.vocab + i])));
        std::printf("  control one token at pos %d: |logit diff| %.3f\n", head, d);
        c.at(head, lg, "control one token");
    }
    reset();
    feed(0, 8);
    for (int pos = 8; pos + 8 <= kText; pos += 8) c.at(pos + 7, feed(pos, pos + 8), "control chunk 8");
    std::printf("  control: worst |logit diff| %.3f, worst KL %.2e\n", c.worst, c.worst_kl);
    c.worst = c.worst_kl = 0;

    // Every length from 1 to one block (and one past it), then decode on: the
    // first decode steps also have no complete block.
    for (int len = 1; len <= 5; ++len) {
        reset();
        c.at(len - 1, feed(0, len), "short prefill");
        for (int pos = len; pos < 12; ++pos) c.at(pos, step(*fp, sched, text[pos]), "decode after short prefill");
    }
    // One token per prefill, across several block boundaries (--chunk 1).
    reset();
    for (int pos = 0; pos < kText; ++pos) c.at(pos, feed(pos, pos + 1), "chunk 1");
    // A one-token last chunk after a longer prefill.
    for (int head : {3, 4, 7, 39}) {
        reset();
        feed(0, head);
        c.at(head, feed(head, head + 1), "one-token last chunk");
    }
    std::printf("  %d comparisons: worst |logit diff| %.3f, worst KL %.2e, top-1 flips %d\n", c.n, c.worst, c.worst_kl, c.flips);
}
