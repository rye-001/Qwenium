// test_qwen4_slot_room.cpp — Qwen4 slots that take memory as they fill
// (models/qwen4_rows) against slots with all their room from the start: the same
// passes in the same order must give the same bits, whatever the room does around
// them. Prompt chunks, decode steps on the retained graph, checks on kept graphs,
// checks of two slots at once, a fork, a rewind, a restore from saved rows, a new
// short conversation in a long one's slot, and the MTP head.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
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
#include "session/slot_snapshot.h"

namespace {

using Tokens = std::vector<int32_t>;
constexpr uint32_t kCtx = 8192, kStep = 512;

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

Model* g_model = nullptr;
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

class Qwen4SlotRoom : public ::testing::Test {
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
        ASSERT_GT(text.size(), 12000u);
    }
    Tokens piece(size_t from, size_t n) const { return Tokens(text.begin() + static_cast<long>(from), text.begin() + static_cast<long>(from + n)); }
    Tokens text;
};

// One forward pass with what a server keeps beside it. `step` 0: full slots.
struct Engine {
    std::unique_ptr<Qwen4ForwardPass> fp;
    std::unique_ptr<DecodeGraphCache> cache;
    explicit Engine(uint32_t step, bool head = false) {
        fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), kCtx, 2, GGML_TYPE_F16);
        if (head) fp->enable_mtp_head(2304);
        enable_persistent_decode(fp.get());
        cache = std::make_unique<DecodeGraphCache>(*g_model, fp.get());
        fp->reserve_verify_staging();   // the kept check graphs, at the end of the context
        if (step > 0) EXPECT_TRUE(fp->grow_slots_by(step));
    }
    uint32_t room(uint32_t s) const { return fp->slot_rows().room[s]; }
    std::vector<float> prefill(uint32_t slot, const Tokens& t) {
        return fp->run_prefill(t, static_cast<int>(fp->get_cache_pos(slot)), slot, g_model->get_scheduler());
    }
    std::vector<float> decode(const std::vector<uint32_t>& slots, const Tokens& t) {
        std::vector<int32_t> pos;
        for (uint32_t s : slots) pos.push_back(static_cast<int32_t>(fp->get_cache_pos(s)));
        std::vector<float> l = fp->get_output_logits(cache->step(t, slots, pos));
        for (uint32_t s : slots) fp->advance_cache(1, s);
        return l;
    }
    std::vector<float> check(uint32_t slot, const Tokens& t, uint32_t keep) {
        std::vector<float> l = fp->verify_tokens(t, slot, g_model->get_scheduler());
        fp->commit_verified(keep, slot, g_model->get_scheduler());
        return l;
    }
};

}  // namespace

TEST_F(Qwen4SlotRoom, TheSameBitsAsFullSlotsThroughAWholeDay) {
    Engine full(0), grow(kStep);
    EXPECT_EQ(grow.room(0), kStep);
    int compared = 0;
    // Runs one thing in both and compares every bit of what it returns.
    const auto both = [&](const char* what, const std::function<std::vector<float>(Engine&)>& run) {
        const std::vector<float> a = run(full), b = run(grow);
        ASSERT_FALSE(a.empty()) << what;
        ASSERT_EQ(a.size(), b.size()) << what;
        ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << what << " (comparison " << compared << ")";
        ++compared;
    };
    // A prompt of two chunks into slot 0, one chunk into slot 1.
    both("long prompt", [&](Engine& e) { return e.prefill(0, piece(0, 2500)); });
    EXPECT_EQ(grow.room(0), 2560u);
    both("short prompt", [&](Engine& e) { return e.prefill(1, piece(6000, 480)); });
    EXPECT_EQ(grow.room(1), kStep);
    // Decode steps on the retained graph, alone and together, slot 1 over its first border.
    for (int i = 0; i < 40; ++i) both("decode", [&](Engine& e) { return e.decode({1}, {text[6480 + i]}); });
    EXPECT_EQ(grow.room(1), 2 * kStep);
    for (int i = 0; i < 6; ++i) both("decode of both", [&](Engine& e) { return e.decode({0, 1}, {text[2500 + i], text[6520 + i]}); });
    // Checks on kept graphs, slot 0 over 2,560 and 3,072 rows.
    size_t at = 2506;
    for (int i = 0; at < 3200; ++i) {
        const uint32_t n = 2 + static_cast<uint32_t>(i) % 7, keep = 1 + static_cast<uint32_t>(i * 5) % n;
        both("check", [&](Engine& e) { return e.check(0, piece(at, n), keep); });
        at += keep;
    }
    EXPECT_EQ(grow.room(0), 7 * kStep);
    EXPECT_GT(grow.fp->kept_verify_stats().hits, 50u);
    // Checks of both slots in one pass, slot 1 over 1,024.
    size_t at1 = 6526;
    while (grow.fp->get_cache_pos(1) < 1040) {
        both("check of both", [&](Engine& e) {
            std::vector<float> l = e.fp->verify_batch({{0, piece(at, 4)}, {1, piece(at1, 8)}}, g_model->get_scheduler());
            e.fp->commit_batch({3, 8}, g_model->get_scheduler());
            return l;
        });
        at += 3; at1 += 8;
    }
    EXPECT_EQ(grow.room(1), 3 * kStep);
    // Saved, then a fork of slot 0 into slot 1: the short conversation goes, the slot grows.
    const uint32_t rows = grow.fp->get_cache_pos(0);
    const auto saved_a = qinf::snapshot::capture_span(*full.fp, 0, -1, 0, rows), saved_b = qinf::snapshot::capture_span(*grow.fp, 0, -1, 0, rows);
    EXPECT_EQ(saved_a.rows, saved_b.rows);
    EXPECT_EQ(saved_a.state, saved_b.state);
    for (Engine* e : {&full, &grow}) e->fp->clone_slot(0, 1, rows);
    for (int i = 0; i < 4; ++i) both("decode after the fork", [&](Engine& e) { return e.decode({1}, {text[at + i]}); });
    // A new, short conversation in slot 0: it gives room back, slot 1 must not notice.
    for (Engine* e : {&full, &grow}) e->fp->clear_slot(0);
    both("new conversation", [&](Engine& e) { return e.prefill(0, piece(9000, 300)); });
    EXPECT_EQ(grow.room(0), kStep);
    for (int i = 0; i < 4; ++i) both("the neighbour", [&](Engine& e) { return e.decode({1}, {text[at + 4 + i]}); });
    // The saved conversation back into slot 0, announced as the server does, and on from there.
    for (Engine* e : {&full, &grow}) {
        e->fp->clear_slot(0);
        e->fp->make_room(0, 5000);
        Tokens said = piece(0, 2506);   // the ids of the rows (the n-gram layer reads the last few)
        const Tokens rest = piece(2506, rows - 2506);
        said.insert(said.end(), rest.begin(), rest.end());
        const auto& s = e == &full ? saved_a : saved_b;
        qinf::snapshot::load_span(*e->fp, 0, -1, 0, said, s.rows, &s.state);
    }
    EXPECT_EQ(grow.room(0), 10 * kStep);
    both("after the restore", [&](Engine& e) { return e.check(0, piece(at, 8), 8); });
    both("the rest of the prompt", [&](Engine& e) { return e.prefill(0, piece(at + 8, 2100)); });
    both("the neighbour at the end", [&](Engine& e) { return e.decode({1}, {text[at + 8]}); });
    std::printf("  %d results compared, room at the end %u and %u of %u\n", compared, grow.room(0), grow.room(1), kCtx);
}

// The head's own tables move with the trunk's.
TEST_F(Qwen4SlotRoom, TheMtpHeadGrowsAlong) {
    Engine full(0, true), grow(kStep, true);
    for (Engine* e : {&full, &grow}) e->prefill(0, piece(0, 500));
    EXPECT_EQ(grow.room(0), kStep);
    for (int i = 0; i < 24; ++i) {
        const MtpRow a = full.fp->mtp_first(0, text[500 + i], true), b = grow.fp->mtp_first(0, text[500 + i], true);
        ASSERT_EQ(std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)), 0) << "row " << 500 + i;
        const std::vector<float> x = full.decode({0}, {text[500 + i]}), y = grow.decode({0}, {text[500 + i]});
        ASSERT_EQ(std::memcmp(x.data(), y.data(), x.size() * sizeof(float)), 0) << "row " << 500 + i;
    }
    EXPECT_EQ(grow.room(0), 2 * kStep);
    EXPECT_EQ(full.fp->mtp_dump(0, 520), grow.fp->mtp_dump(0, 520));
}

TEST_F(Qwen4SlotRoom, WhatItRefuses) {
    Engine e(0);
    EXPECT_THROW(e.fp->grow_slots_by(510), std::runtime_error);   // not whole blocks of 4
    e.prefill(0, piece(0, 20));
    EXPECT_THROW(e.fp->grow_slots_by(kStep), std::runtime_error);  // a slot is in use
    e.fp->clear_slot(0);
    EXPECT_FALSE(e.fp->grow_slots_by(kCtx));                       // nothing to save
    EXPECT_TRUE(e.fp->grow_slots_by(kStep));
    EXPECT_THROW(e.fp->grow_slots_by(kStep), std::runtime_error);  // twice
    EXPECT_THROW(e.fp->enable_mtp_head(2304), std::runtime_error);
}

// Without a model: growing asks for its bytes and a gigabyte to spare.
TEST(SlotRoomRefusal, NamesTheSlotAndTheNumbers) {
    constexpr uint64_t G = uint64_t(1) << 30;
    EXPECT_EQ(Qwen4ForwardPass::slot_room_refusal(1, 16384, 32768, G, 2 * G), "");
    const std::string no = Qwen4ForwardPass::slot_room_refusal(1, 16384, 32768, G, 2 * G - 1);
    EXPECT_NE(no.find("slot 1"), std::string::npos);
    EXPECT_NE(no.find("32768 tokens expected 2048 MiB"), std::string::npos) << no;
    EXPECT_NE(no.find("actual 2047 MiB"), std::string::npos) << no;
}

// A server that slept: macOS counts the mapped model as available, though the next pass takes all of it back.
TEST(SlotRoomRefusal, ASleepingModelIsNotAvailableMemory) {
    constexpr uint64_t G = uint64_t(1) << 30;
    EXPECT_EQ(Qwen4ForwardPass::available_beside_weights(9 * G, 25 * G, 18 * G), 9 * G);    // awake: held, so not in the 9
    EXPECT_EQ(Qwen4ForwardPass::available_beside_weights(27 * G, 4 * G, 18 * G), 9 * G);    // asleep
    EXPECT_EQ(Qwen4ForwardPass::available_beside_weights(10 * G, 4 * G, 18 * G), 0u);       // asleep, another program took the memory
    EXPECT_EQ(Qwen4ForwardPass::available_beside_weights(10 * G, 4 * G, 0), 10 * G);        // a copy is never counted as available
}
