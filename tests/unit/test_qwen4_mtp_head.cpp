// test_qwen4_mtp_head.cpp — Qwen4's MTP head as a drafter, on the real model:
//   - off is off: the trunk's output with the head enabled is the output without it;
//   - the head's cache after a mix of verify steps, rejections and head passes
//     equals a fresh catch-up over the same tokens (row by row);
//   - a rewind lowers the cursor and the head follows the new tokens;
//   - a forked slot drafts like its source;
//   - depth-1 acceptance on the model's own greedy continuation.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired. Does not assume a
// quant: any Qwen4 GGUF with the NextN block.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/decode_graph_cache.h"
#include "engine/model.h"
#include "loader/tokenizer.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/mtp_head_drafter.h"
#include "../../src/models/qwen4.h"
#include "session/slot_snapshot.h"

namespace {

using Tokens = std::vector<int32_t>;

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

constexpr uint32_t kRing = 2304;
constexpr uint32_t kCtx = 4096;

Model* g_model = nullptr;
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

class Qwen4MtpHead : public ::testing::Test {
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

std::unique_ptr<Qwen4ForwardPass> make(uint32_t slots, bool head) {
    auto fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, slots, GGML_TYPE_F16);
    if (head) fp->enable_mtp_head(kRing);
    return fp;
}

std::vector<float> decode(Qwen4ForwardPass& fp, const Tokens& tokens, const std::vector<uint32_t>& slots) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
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

// Prefill in chunks, the head caught up after each, as a server does.
void prefill(Qwen4ForwardPass& fp, const Tokens& tokens, uint32_t slot, bool head) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    constexpr size_t kChunk = 1024;
    for (size_t at = 0; at < tokens.size(); at += kChunk) {
        const Tokens chunk(tokens.begin() + at, tokens.begin() + std::min(tokens.size(), at + kChunk));
        fp.run_prefill(chunk, static_cast<int>(at), slot, sched);
        if (head) fp.mtp_catch_up(slot);
    }
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int32_t argmax(const std::vector<float>& l, size_t row = 0) {
    const size_t V = g_model->get_metadata().vocab_size;
    const auto b = l.begin() + static_cast<std::ptrdiff_t>(row * V);
    return static_cast<int32_t>(std::max_element(b, b + static_cast<std::ptrdiff_t>(V)) - b);
}

// Worst relative L2 difference over rows of `width`.
double worst_row(const std::vector<float>& a, const std::vector<float>& b, size_t width, size_t* at_row = nullptr) {
    EXPECT_EQ(a.size(), b.size());
    double worst = 0;
    for (size_t at = 0; at + width <= a.size(); at += width) {
        double d = 0, n = 0;
        for (size_t i = 0; i < width; ++i) {
            d += std::pow(static_cast<double>(a[at + i]) - b[at + i], 2);
            n += std::pow(static_cast<double>(b[at + i]), 2);
        }
        const double r = std::sqrt(d / std::max(n, 1e-30));
        if (r > worst) { worst = r; if (at_row) *at_row = at / width; }
    }
    return worst;
}

std::vector<double> row_diffs(const std::vector<float>& a, const std::vector<float>& b, size_t width) {
    std::vector<double> out;
    for (size_t at = 0; at + width <= a.size(); at += width) {
        double d = 0, n = 0;
        for (size_t i = 0; i < width; ++i) {
            d += std::pow(static_cast<double>(a[at + i]) - b[at + i], 2);
            n += std::pow(static_cast<double>(b[at + i]), 2);
        }
        out.push_back(std::sqrt(d / std::max(n, 1e-30)));
    }
    return out;
}

// Worst row difference over rows [1, end) of each cache array, between two dumps.
struct CacheCompare { double worst[4] = {0, 0, 0, 0}; size_t worst_row[4] = {0, 0, 0, 0}; };
CacheCompare compare_dumps(const std::vector<std::vector<float>>& da, const std::vector<std::vector<float>>& db,
                           uint32_t end) {
    CacheCompare out;
    for (size_t k = 0; k < da.size(); ++k) {
        const size_t width = da[k].size() / end;
        const std::vector<double> d = row_diffs(da[k], db[k], width);
        for (uint32_t r = 1; r < end; ++r)
            if (d[r] > out.worst[k]) { out.worst[k] = d[r]; out.worst_row[k] = r; }
    }
    return out;
}

// What the head holds after a run of passes, against the head recomputed from the
// same trunk residuals and tokens in one catch-up. The inputs are identical, so
// only the head's own bookkeeping (cursor, rewind, speculative rows) can differ.
// (A fresh trunk run is not the comparison: the trunk's own residuals move by a
// few percent between a verify pass and a prefill, whole blocks apart on near ties.)
CacheCompare against_redo(Qwen4ForwardPass& a, uint32_t end, const std::vector<std::vector<float>>& before) {
    a.mtp_discard(0);
    EXPECT_EQ(a.mtp_valid_rows(0), 0u);
    a.mtp_catch_up(0);
    EXPECT_EQ(a.mtp_valid_rows(0), end);
    return compare_dumps(before, a.mtp_dump(0, end), end);
}

double worst_of(const CacheCompare& c) { return *std::max_element(c.worst, c.worst + 4); }

}  // namespace

TEST_F(Qwen4MtpHead, OffIsOffAndOnLeavesTheTrunkUnchanged) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    const Tokens prompt = piece(0, 600);
    constexpr int kSteps = 60;
    std::vector<Tokens> out;
    std::vector<std::vector<float>> logits;
    for (int on = 0; on < 2; ++on) {
        auto fp = make(1, on != 0);
        EXPECT_EQ(fp->mtp_head_enabled(), on != 0);
        if (!on) {
            EXPECT_EQ(fp->mtp_head_bytes(), 0u);
            EXPECT_THROW(fp->mtp_first(0, 5, false), std::runtime_error);
        }
        enable_persistent_decode(fp.get());
        DecodeGraphCache cache(*g_model, fp.get());
        std::vector<float> l = fp->run_prefill(prompt, 0, 0, sched);
        int32_t t = argmax(l, l.size() / g_model->get_metadata().vocab_size - 1);
        Tokens got;
        std::vector<float> all;
        for (int i = 0; i < kSteps; ++i) {
            got.push_back(t);
            const std::vector<int32_t> positions{static_cast<int32_t>(fp->get_cache_pos(0))};
            ggml_cgraph* gf = cache.step({t}, {0u}, positions);
            l = fp->get_output_logits(gf);
            fp->advance_cache(1, 0);
            all.insert(all.end(), l.begin(), l.end());
            t = argmax(l);
        }
        out.push_back(got);
        logits.push_back(std::move(all));
    }
    EXPECT_EQ(out[0], out[1]) << "greedy tokens changed with the head on";
    EXPECT_TRUE(same_bits(logits[0], logits[1])) << "logits changed with the head on";
}

TEST_F(Qwen4MtpHead, RefusesAnythingButOnceWithARingBigEnough) {
    auto fp = make(1, false);
    EXPECT_THROW(fp->enable_mtp_head(16), std::runtime_error);
    fp->enable_mtp_head(kRing);
    EXPECT_THROW(fp->enable_mtp_head(kRing), std::runtime_error);
}

TEST_F(Qwen4MtpHead, CacheAfterVerifyRejectionsAndHeadPassesEqualsAFreshCatchUp) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    const Tokens prompt = piece(0, 700);
    const Tokens stream = piece(0, 1400);   // the tokens the run feeds, in order
    auto a = make(1, true);
    prefill(*a, prompt, 0, true);
    std::mt19937 rng(11);
    int head_calls = 0;
    while (a->get_cache_pos(0) + 8 < stream.size() - 1) {
        const uint32_t pos = a->get_cache_pos(0);
        const uint32_t k = 1 + rng() % 5;
        if (rng() % 2) {
            a->mtp_first(0, stream[pos], true);   // a head pass on this step's pending token
            if (rng() % 2) a->mtp_next(0, stream[pos + 1], std::vector<float>(a->mtp_hidden_width(), 0.1f), pos + 1);
            ++head_calls;
        }
        const Tokens fed(stream.begin() + pos, stream.begin() + pos + k);
        a->verify_tokens(fed, 0, sched);
        a->commit_verified(1 + rng() % k, 0, sched);   // rejections: any prefix of the draft stays
    }
    EXPECT_GT(head_calls, 10);
    const uint32_t end = a->get_cache_pos(0);
    a->mtp_catch_up(0);
    ASSERT_EQ(a->mtp_valid_rows(0), end);
    // Sensitivity: scribble one row with a wrong token and a junk residual; it shows.
    const auto clean = a->mtp_dump(0, end);
    const uint32_t victim = end / 2;
    a->mtp_next(0, stream[victim] == 7 ? 8 : 7, std::vector<float>(a->mtp_hidden_width(), 0.3f), victim);
    const CacheCompare scribbled = compare_dumps(clean, a->mtp_dump(0, end), end);
    std::printf("  control (row %u scribbled): worst row %.2e at row %zu\n", victim, scribbled.worst[0], scribbled.worst_row[0]);
    EXPECT_EQ(scribbled.worst_row[0], victim);
    EXPECT_GT(scribbled.worst[0], 0.1);

    // The scribble is repaired by a catch-up from the ring, and the rest of the
    // cache (built from verify steps, rejections and head passes) equals it.
    const CacheCompare cmp = against_redo(*a, end, clean);
    const double d = *std::max_element(cmp.worst, cmp.worst + 4);
    std::printf("  head cache vs recomputed from the same residuals, %u rows: worst row %.2e "
                "(K %.1e V %.1e indexer %.1e pooled %.1e)\n",
                end, d, cmp.worst[0], cmp.worst[1], cmp.worst[2], cmp.worst[3]);
    EXPECT_LT(d, 0.02);
}

TEST_F(Qwen4MtpHead, ARewindLowersTheCursorAndTheHeadFollowsTheNewTokens) {
    const Tokens first = piece(0, 800);
    auto a = make(1, true);
    prefill(*a, first, 0, true);
    ASSERT_EQ(a->mtp_valid_rows(0), 800u);
    a->set_cache_pos(500, 0);
    EXPECT_LE(a->mtp_valid_rows(0), 500u);
    EXPECT_EQ(a->mtp_lag(0), 500u - a->mtp_valid_rows(0));
    // Different tokens from row 500 on.
    Tokens second(first.begin(), first.begin() + 500);
    const Tokens other = piece(3000, 200);
    second.insert(second.end(), other.begin(), other.end());
    for (size_t i = 500; i < second.size(); ++i) decode(*a, {second[i]}, {0u});
    a->mtp_catch_up(0);
    ASSERT_EQ(a->mtp_valid_rows(0), 700u);
    const CacheCompare cmp = against_redo(*a, 700, a->mtp_dump(0, 700));
    const double d = *std::max_element(cmp.worst, cmp.worst + 4);
    std::printf("  head cache after a rewind vs recomputed from the same residuals: worst row %.2e\n", d);
    EXPECT_LT(d, 0.02);
}

TEST_F(Qwen4MtpHead, AForkedSlotDraftsLikeItsSource) {
    auto fp = make(2, true);
    prefill(*fp, piece(0, 900), 0, true);
    fp->clone_slot(0, 1, 900);
    fp->set_cache_pos(900, 1);
    EXPECT_EQ(fp->mtp_valid_rows(1), 900u);
    const int32_t pending = text[900];
    const MtpRow x = fp->mtp_first(0, pending, false);
    const MtpRow y = fp->mtp_first(1, pending, false);
    EXPECT_EQ(argmax(x.logits), argmax(y.logits));
    EXPECT_LT(worst_row(x.logits, y.logits, x.logits.size()), 1e-2);
}

TEST_F(Qwen4MtpHead, DepthOneAcceptanceOnTheModelsOwnGreedyContinuation) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    auto fp = make(1, true);
    const Tokens prompt = piece(0, 3000);
    prefill(*fp, prompt, 0, true);
    std::vector<float> l = fp->run_prefill(piece(3000, 1), 3000, 0, sched);
    MtpHeadDrafter drafter(*fp, {});
    int32_t t = argmax(l, l.size() / g_model->get_metadata().vocab_size - 1);
    int hits = 0;
    constexpr int kSteps = 150;
    std::vector<double> ms;
    for (int i = 0; i < kSteps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const DraftGuess g = drafter.draft(0, t);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        ASSERT_EQ(g.tokens.size(), 1u);
        l = decode(*fp, {t}, {0u});
        t = argmax(l);
        hits += g.tokens[0] == t;
    }
    std::sort(ms.begin(), ms.end());
    std::printf("  one head step (catch up one row, logits, top 20): median %.2f ms, p90 %.2f ms\n",
                ms[ms.size() / 2], ms[ms.size() * 9 / 10]);
    const double rate = static_cast<double>(hits) / kSteps;
    std::printf("  head depth-1 acceptance on a greedy continuation: %.3f (gate: 0.81 on real sets)\n", rate);
    EXPECT_GT(rate, 0.5);
}

TEST_F(Qwen4MtpHead, AStoredNodeBringsTheHeadBackAndTheHeaderTellsHeadFromNoHead) {
    auto fp = make(2, true);
    const Tokens prompt = piece(0, 900);
    prefill(*fp, prompt, 0, true);
    fp->mtp_catch_up(0);
    const uint32_t pos = fp->get_cache_pos(0);
    ASSERT_EQ(pos, 900u);
    // A node: the rows of every cache (the head's two included) and the recurrent state;
    // the server appends the trunk's last residual, kept here by hand.
    const qinf::snapshot::SlotSpan span = qinf::snapshot::capture_span(*fp, 0, /*bos_id=*/-1, 0, pos);
    const std::vector<float> residual = fp->mtp_residual(0, pos - 1);
    ASSERT_EQ(residual.size(), fp->mtp_hidden_width());
    qinf::snapshot::load_span(*fp, 1, -1, 0, prompt, span.rows, &span.state);
    fp->mtp_set_residual(1, pos - 1, residual);
    EXPECT_EQ(fp->mtp_valid_rows(1), pos);
    const int32_t pending = text[pos];
    const MtpRow x = fp->mtp_first(0, pending, false), y = fp->mtp_first(1, pending, false);
    EXPECT_EQ(argmax(x.logits), argmax(y.logits));
    EXPECT_LT(worst_row(x.logits, y.logits, x.logits.size()), 1e-2);

    // Never mistaken for a node of a server without the head.
    auto plain = make(1, false);
    const auto with = qinf::snapshot::make_snapshot_header(g_model->get_metadata(), fp->snapshot_kv_caches());
    const auto without = qinf::snapshot::make_snapshot_header(g_model->get_metadata(), plain->snapshot_kv_caches());
    EXPECT_NE(with.build_path_tag, without.build_path_tag);
    EXPECT_EQ(plain->snapshot_kv_caches().size(), 2u);
    EXPECT_EQ(fp->snapshot_kv_caches().size(), 4u);
}

TEST_F(Qwen4MtpHead, AKeptResidualLetsARewindGoOnWithoutAGap) {
    auto fp = make(1, true);
    prefill(*fp, piece(0, 800), 0, true);
    const std::vector<float> kept = fp->mtp_residual(0, 499);
    ASSERT_FALSE(kept.empty());
    // Run on, rewind to 500, and put the kept residual back (the ring still has it here: harmless).
    for (size_t i = 800; i < 800 + 40; ++i) decode(*fp, {text[i]}, {0u});
    fp->set_cache_pos(500, 0);
    EXPECT_LE(fp->mtp_valid_rows(0), 500u);
    fp->mtp_set_residual(0, 499, kept);
    EXPECT_EQ(fp->mtp_residual(0, 499), kept);
    const MtpRow row = fp->mtp_first(0, text[500], false);
    EXPECT_EQ(fp->mtp_valid_rows(0), 501u);
    EXPECT_EQ(row.logits.size(), g_model->get_metadata().vocab_size);
}

TEST_F(Qwen4MtpHead, ARestoreOntoASlotUsedBeforeKeepsTheLoadedRows) {
    auto fp = make(2, true);
    const Tokens prompt = piece(0, 900);
    prefill(*fp, prompt, 0, true);
    const uint32_t pos = fp->get_cache_pos(0);
    const qinf::snapshot::SlotSpan span = qinf::snapshot::capture_span(*fp, 0, -1, 0, pos);
    const std::vector<float> residual = fp->mtp_residual(0, pos - 1);
    // Slot 1 was used before, longer than the node: its head rows are valid past it.
    prefill(*fp, piece(3000, 1200), 1, true);
    ASSERT_EQ(fp->mtp_valid_rows(1), 1200u);
    qinf::snapshot::load_span(*fp, 1, -1, 0, prompt, span.rows, &span.state);
    fp->mtp_set_residual(1, pos - 1, residual);
    EXPECT_EQ(fp->mtp_valid_rows(1), pos) << "the loaded rows were thrown away";
    const int32_t pending = text[pos];
    const MtpRow x = fp->mtp_first(0, pending, false), y = fp->mtp_first(1, pending, false);
    EXPECT_EQ(argmax(x.logits), argmax(y.logits));
    EXPECT_LT(worst_row(x.logits, y.logits, x.logits.size()), 1e-2);
}
