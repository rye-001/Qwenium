// test_qwen4_feature_taps.cpp — Qwen4 with the feature taps on: the output is
// the output with them off, bit for bit, on the persistent decode graph, on a
// two-slot decode and on verify_batch; and the ring rows of a two-slot run
// match those of a one-slot run as closely as batching allows.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/decode_graph_cache.h"
#include "engine/model.h"
#include "loader/tokenizer.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/qwen4.h"

namespace {

using Tokens = std::vector<int32_t>;

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

const std::vector<uint32_t> kLayers{20, 24, 28, 32, 36};
constexpr uint32_t kRing = 2304;
constexpr uint32_t kCtx = 4096;

Model* g_model = nullptr;
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

class Qwen4FeatureTaps : public ::testing::Test {
protected:
    void SetUp() override {
        if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
        else GTEST_SKIP() << "model absent: " << model_path();
        if (!g_model) {
            register_builtin_models();
            g_model = new Model();
            g_model->load_metadata(model_path());
            g_model->load_tensors();
        }
        std::ifstream in(std::string(QINF_SOURCE_DIR) + "/tests/fixtures/copy_spec_prompt.md", std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        text = g_model->get_tokenizer()->encode(ss.str());
        ASSERT_GT(text.size(), 8000u);
    }
    Tokens piece(size_t from, size_t n) const { return Tokens(text.begin() + from, text.begin() + from + n); }
    Tokens text;
};

std::unique_ptr<Qwen4ForwardPass> make(uint32_t slots, bool taps) {
    auto fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, slots, GGML_TYPE_F16);
    if (taps) fp->enable_feature_taps(FeatureTapKind::AttnInput, kLayers, kRing);
    return fp;
}

std::vector<float> decode(Qwen4ForwardPass& fp, const Tokens& tokens, const std::vector<uint32_t>& slots) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    Tokens positions;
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

// The ring rows of positions [first, end) of one slot: position, layer, width.
std::vector<float> rows(Qwen4ForwardPass& fp, uint32_t slot, uint32_t first, uint32_t end) {
    FeatureRing& ring = *fp.feature_ring();
    const uint32_t w = ring.width();
    std::vector<float> out(static_cast<size_t>(end - first) * ring.n_layers() * w);
    std::vector<ggml_fp16_t> raw(w);
    size_t at = 0;
    for (uint32_t p = first; p < end; ++p)
        for (uint32_t k = 0; k < ring.n_layers(); ++k, at += w) {
            ggml_tensor* t = ring.layer(k);
            ggml_backend_tensor_get(t, raw.data(), static_cast<size_t>(ring.column(slot, p)) * t->nb[1],
                                    w * sizeof(ggml_fp16_t));
            ggml_fp16_to_fp32_row(raw.data(), out.data() + at, w);
        }
    return out;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The largest relative L2 difference of any one row (one position of one layer).
double worst_row(const std::vector<float>& a, const std::vector<float>& b, uint32_t width) {
    EXPECT_EQ(a.size(), b.size());
    double worst = 0;
    for (size_t at = 0; at + width <= a.size(); at += width) {
        double d = 0, n = 0;
        for (uint32_t i = 0; i < width; ++i) {
            d += std::pow(static_cast<double>(a[at + i]) - b[at + i], 2);
            n += std::pow(static_cast<double>(b[at + i]), 2);
        }
        worst = std::max(worst, std::sqrt(d / std::max(n, 1e-30)));
    }
    return worst;
}

int32_t argmax_row(const std::vector<float>& l, size_t row) {
    const size_t V = g_model->get_metadata().vocab_size;
    const auto b = l.begin() + static_cast<std::ptrdiff_t>(row * V);
    return static_cast<int32_t>(std::max_element(b, b + static_cast<std::ptrdiff_t>(V)) - b);
}

TEST_F(Qwen4FeatureTaps, PersistentDecodeIsUnchangedAndWritesTheRows) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    const Tokens prompt = piece(0, 600);
    constexpr int kSteps = 80;

    // Persistent graph, taps off then on; the last is the rebuild path, taps on.
    std::vector<Tokens> out;
    std::vector<std::vector<float>> logits;
    std::vector<float> cached_rows, rebuilt_rows;
    for (int arm = 0; arm < 3; ++arm) {
        const bool taps = arm > 0, persistent = arm < 2;
        auto fp = make(1, taps);
        std::unique_ptr<DecodeGraphCache> cache;
        if (persistent) {
            enable_persistent_decode(fp.get());
            cache = std::make_unique<DecodeGraphCache>(*g_model, fp.get());
        }
        std::vector<float> l = fp->run_prefill(prompt, 0, 0, sched);
        int32_t t = argmax_row(l, l.size() / g_model->get_metadata().vocab_size - 1);
        Tokens got;
        std::vector<float> all;
        for (int i = 0; i < kSteps; ++i) {
            got.push_back(t);
            if (persistent) {
                const Tokens positions{static_cast<int32_t>(fp->get_cache_pos(0))};
                ggml_cgraph* gf = cache->step({t}, {0u}, positions);
                l = fp->get_output_logits(gf);
                fp->advance_cache(1, 0);
            } else {
                l = decode(*fp, {t}, {0u});
            }
            all.insert(all.end(), l.begin(), l.end());
            t = argmax_row(l, 0);
        }
        out.push_back(got);
        logits.push_back(std::move(all));
        if (taps) {
            EXPECT_EQ(fp->feature_ring()->range(0).hi, prompt.size() + kSteps);
            (persistent ? cached_rows : rebuilt_rows) = rows(*fp, 0, 0, prompt.size() + kSteps);
        }
    }
    EXPECT_EQ(out[0], out[1]) << "greedy tokens changed with the taps on (persistent graph)";
    EXPECT_TRUE(same_bits(logits[0], logits[1])) << "logits changed with the taps on (persistent graph)";
    EXPECT_TRUE(same_bits(cached_rows, rebuilt_rows)) << "persistent and rebuilt graphs wrote different rows";
}

TEST_F(Qwen4FeatureTaps, TwoSlotDecodeIsUnchangedAndRowsMatchOneSlotRuns) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    const Tokens prompts[2] = {piece(0, 500), piece(4000, 370)};
    constexpr uint32_t kSteps = 40;
    const Tokens cont[2] = {piece(500, kSteps), piece(4370, kSteps)};   // the same tokens in every arm

    std::vector<std::vector<float>> logits;
    std::vector<float> two[2];
    for (int taps = 0; taps < 2; ++taps) {
        auto fp = make(2, taps != 0);
        for (uint32_t s = 0; s < 2; ++s) fp->run_prefill(prompts[s], 0, s, sched);
        std::vector<float> all;
        for (uint32_t i = 0; i < kSteps; ++i) {
            const std::vector<float> l = decode(*fp, {cont[0][i], cont[1][i]}, {0u, 1u});
            all.insert(all.end(), l.begin(), l.end());
        }
        logits.push_back(std::move(all));
        if (taps)
            for (uint32_t s = 0; s < 2; ++s)
                two[s] = rows(*fp, s, prompts[s].size(), prompts[s].size() + kSteps);
    }
    EXPECT_TRUE(same_bits(logits[0], logits[1])) << "two-slot logits changed with the taps on";

    for (uint32_t s = 0; s < 2; ++s) {
        auto fp = make(1, true);
        fp->run_prefill(prompts[s], 0, 0, sched);
        for (uint32_t i = 0; i < kSteps; ++i) decode(*fp, {cont[s][i]}, {0u});
        const std::vector<float> one = rows(*fp, 0, prompts[s].size(), prompts[s].size() + kSteps);
        const uint32_t w = fp->feature_ring()->width();
        const double d = worst_row(two[s], one, w);
        // Control: the same rows one position off.
        const size_t row = static_cast<size_t>(w) * kLayers.size();
        const double off = worst_row(std::vector<float>(two[s].begin() + row, two[s].end()),
                                     std::vector<float>(one.begin(), one.end() - row), w);
        std::printf("  slot %u: worst row, two-slot vs one-slot %.2e; one position off %.2e\n", s, d, off);
        EXPECT_LT(d, 0.2);
        EXPECT_GT(off, 2 * d);
    }
}

TEST_F(Qwen4FeatureTaps, VerifyBatchIsUnchangedAndRowsFollowTheCommit) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    const Tokens prompts[2] = {piece(0, 500), piece(4000, 370)};
    const Tokens fed[2] = {piece(500, 5), piece(4370, 4)};
    const std::vector<uint32_t> keep{3, 4};

    std::vector<std::vector<float>> logits;
    std::vector<float> two[2];
    for (int taps = 0; taps < 2; ++taps) {
        auto fp = make(2, taps != 0);
        for (uint32_t s = 0; s < 2; ++s) fp->run_prefill(prompts[s], 0, s, sched);
        std::vector<float> all = fp->verify_batch({{0, fed[0]}, {1, fed[1]}}, sched);
        fp->commit_batch(keep, sched);
        const std::vector<float> next = decode(*fp, {text[900], text[901]}, {0u, 1u});
        all.insert(all.end(), next.begin(), next.end());
        logits.push_back(std::move(all));
        if (taps)
            for (uint32_t s = 0; s < 2; ++s) {
                const uint32_t end = prompts[s].size() + keep[s] + 1;
                EXPECT_EQ(fp->feature_ring()->range(s).hi, end) << "slot " << s;
                two[s] = rows(*fp, s, prompts[s].size(), end);
            }
    }
    EXPECT_TRUE(same_bits(logits[0], logits[1])) << "verify_batch logits changed with the taps on";

    for (uint32_t s = 0; s < 2; ++s) {
        auto fp = make(1, true);
        fp->run_prefill(prompts[s], 0, 0, sched);
        fp->verify_tokens(fed[s], 0, sched);
        fp->commit_verified(keep[s], 0, sched);
        decode(*fp, {text[900 + s]}, {0u});
        const std::vector<float> one = rows(*fp, 0, prompts[s].size(), prompts[s].size() + keep[s] + 1);
        const double d = worst_row(two[s], one, fp->feature_ring()->width());
        std::printf("  slot %u: worst row, verify_batch vs verify_tokens %.2e\n", s, d);
        EXPECT_LT(d, 0.2);
    }
}

}  // namespace
