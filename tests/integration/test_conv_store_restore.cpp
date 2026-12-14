// test_conv_store_restore.cpp — the conversation store's restore gate (Qwen4).
//
// THE PROPERTY: a slot restored from disk is BITWISE the slot that wrote the
// nodes: the same logits for whatever is fed next. And, when the node ends on
// the chunk grid of a cold prefill, bitwise that cold prefill too.
//
// The bytes move through the server's own code (session/slot_snapshot
// capture_span / load_span) and through a real ConvStore on disk. The writer is
// slot 0, the reader slot 1, filled with another stream first so nothing
// survives by accident. Cases:
//   1. store points on the 2048 grid: restored == writer == cold uncut prefill;
//   2. a node from a warm turn (a cut off the grid): restored == writer; the
//      difference to a cold uncut prefill is reported, not asserted;
//   3. a reply node (rows written by decode steps): restored == writer;
//   4. negative controls: one flipped state byte, one flipped row byte.
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired. ctx 32K, 2 slots.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "models/model_registry.h"
#include "models/qwen4.h"
#include "session/conv_store.h"
#include "session/slot_snapshot.h"

namespace {

using qinf::session::ConvStore;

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

std::vector<int32_t> mk_tokens(uint32_t seed, size_t n) {
    std::vector<int32_t> v(n);
    uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v[i] = static_cast<int32_t>(1000 + (x >> 33) % 60000);
    }
    return v;
}

constexpr uint32_t kCtx = 32768;
constexpr size_t kChunk = ForwardPassBase::kPrefillChunk;

struct Env {
    Model model;
    std::unique_ptr<Qwen4ForwardPass> fp;
    ggml_backend_sched_t sched = nullptr;
    qinf::session::CompatHeader header;
    int32_t bos = -1;
    std::string dir;
};
Env* g_env = nullptr;

Env& env() {
    if (!g_env) {
        register_builtin_models();
        g_env = new Env();
        g_env->model.load_metadata(model_path());
        g_env->model.load_tensors();
        g_env->fp = std::make_unique<Qwen4ForwardPass>(g_env->model, &g_env->model.get_metadata(),
                                                       kCtx, 2, GGML_TYPE_F16);
        g_env->sched = g_env->model.get_scheduler();
        const auto& md = g_env->model.get_metadata();
        g_env->header = qinf::snapshot::make_snapshot_header(md, g_env->fp->snapshot_kv_caches());
        g_env->bos = md.add_bos_token ? md.bos_token_id : -1;
        g_env->dir = testing::TempDir() + "conv_gate_" + std::to_string(::getpid());
    }
    return *g_env;
}

class FreeEnv : public ::testing::Environment {
public:
    void TearDown() override {
        if (g_env) std::filesystem::remove_all(g_env->dir);
        delete g_env;
        g_env = nullptr;
    }
};
const ::testing::Environment* const kFree = ::testing::AddGlobalTestEnvironment(new FreeEnv());

// Head-less prefill of t[from, to) on `slot` (feed_tokens chunks from `from`).
void feed(const std::vector<int32_t>& t, size_t from, size_t to, uint32_t slot) {
    Env& e = env();
    e.fp->feed_tokens(std::vector<int32_t>(t.begin() + from, t.begin() + to), slot, e.sched,
                      static_cast<int>(from));
}

// The logits of the last token of t after prefilling t[from, end).
std::vector<float> head(const std::vector<int32_t>& t, size_t from, uint32_t slot) {
    Env& e = env();
    std::vector<float> l = e.fp->run_prefill(std::vector<int32_t>(t.begin() + from, t.end()),
                                             static_cast<int>(from), slot, e.sched);
    const size_t vocab = e.model.get_metadata().vocab_size;
    return std::vector<float>(l.end() - static_cast<long>(vocab), l.end());
}

std::vector<float> decode_one(int32_t token, uint32_t slot) {
    Env& e = env();
    std::vector<uint32_t> slots{slot};
    std::vector<int32_t> tokens{token};
    std::vector<int32_t> positions{static_cast<int32_t>(e.fp->get_cache_pos(slot))};
    ggml_backend_sched_reset(e.sched);
    ggml_cgraph* gf = e.fp->build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(e.sched, gf));
    e.fp->set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(e.sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = e.fp->get_output_logits(gf);
    e.fp->advance_cache(1, slot);
    return logits;
}

size_t n_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
    return n;
}

size_t argmax(const std::vector<float>& a) {
    size_t best = 0;
    for (size_t i = 1; i < a.size(); ++i)
        if (a[i] > a[best]) best = i;
    return best;
}

// Capture [begin, end) of slot 0 and queue it, as the server does.
void save_node(ConvStore& store, const std::vector<int32_t>& t, size_t end) {
    Env& e = env();
    bool exists = false;
    const size_t begin = store.parent_end(t, end, exists);
    ASSERT_FALSE(exists);
    const auto t0 = std::chrono::steady_clock::now();
    auto span = qinf::snapshot::capture_span(*e.fp, 0, e.bos, begin, end);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[conv-gate] capture [%zu, %zu): rows %.1f MB, state %.1f MB, %.1f ms\n", begin, end,
                 span.rows.size() / 1e6, span.state.size() / 1e6, ms);
    ASSERT_TRUE(store.save(t, begin, end, std::move(span.rows), std::move(span.state)));
}

// Fill slot 1 with another stream, clear it, and load the chain for `t`.
size_t restore_into_slot1(ConvStore& store, const std::vector<int32_t>& t, int flip_state = 0,
                          int flip_rows = 0) {
    Env& e = env();
    e.fp->clear_slot(1);
    feed(mk_tokens(99, 3000), 0, 3000, 1);
    e.fp->clear_slot(1);
    const auto chain = store.lookup(t);
    EXPECT_FALSE(chain.empty());
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t bytes = 0;
    for (size_t i = 0; i < chain.size(); ++i) {
        const bool last = i + 1 == chain.size();
        auto data = store.load(chain[i], last);
        bytes += chain[i].bytes;
        if (flip_state && last) data.state[data.state.size() / 2] ^= 0x40;
        if (flip_rows && i == 0) data.rows[data.rows.size() / 3] ^= 0x40;
        qinf::snapshot::load_span(*e.fp, 1, e.bos, chain[i].begin, data.tokens, data.rows,
                                  last ? &data.state : nullptr);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[conv-gate] restore %llu tokens: %zu nodes, %.0f MB in %.0f ms\n",
                 static_cast<unsigned long long>(chain.back().key.end), chain.size(), bytes / 1e6, ms);
    store.unpin(chain);
    return chain.back().key.end;
}

ConvStore::Options store_options(const char* name) {
    ConvStore::Options o;
    o.dir = env().dir + "/" + name;
    o.identity = env().header;
    return o;
}

#define SKIP_IF_NO_MODEL() \
    if (!file_exists(model_path())) GTEST_SKIP() << "model absent: " << model_path()

}  // namespace

TEST(ConvStoreRestore, StorePointsOnTheChunkGridEqualTheWriterAndTheColdPrefill) {
    SKIP_IF_NO_MODEL();
    Env& e = env();
    const std::vector<int32_t> t = mk_tokens(1, 6 * kChunk + 300);
    const size_t at = 6 * kChunk;   // 12288

    ConvStore store(store_options("grid"));
    e.fp->clear_slot(0);
    for (size_t p = 2 * kChunk; p <= at; p += 2 * kChunk) {   // every 4096
        feed(t, p - 2 * kChunk, p, 0);
        save_node(store, t, p);
    }
    store.drain();
    const std::vector<float> writer = head(t, at, 0);

    ASSERT_EQ(restore_into_slot1(store, t), at);
    EXPECT_EQ(e.fp->get_cache_pos(1), at + (e.bos >= 0 ? 1 : 0));
    const std::vector<float> restored = head(t, at, 1);
    EXPECT_EQ(n_diff(restored, writer), 0u) << "restored differs from the writer";

    e.fp->clear_slot(0);
    const std::vector<float> cold = head(t, 0, 0);   // one call, chunked inside
    EXPECT_EQ(n_diff(restored, cold), 0u) << "restored differs from an uncut cold prefill on the same grid";

    // Negative controls: the comparison must be able to fail.
    ASSERT_EQ(restore_into_slot1(store, t, /*flip_state=*/1), at);
    EXPECT_GT(n_diff(head(t, at, 1), writer), 0u) << "a flipped state byte went unnoticed";
    ASSERT_EQ(restore_into_slot1(store, t, 0, /*flip_rows=*/1), at);
    EXPECT_GT(n_diff(head(t, at, 1), writer), 0u) << "a flipped row byte went unnoticed";
}

TEST(ConvStoreRestore, AWarmTurnNodeEqualsTheWriter) {
    SKIP_IF_NO_MODEL();
    Env& e = env();
    const std::vector<int32_t> t = mk_tokens(2, 9000);
    ConvStore store(store_options("warm"));
    e.fp->clear_slot(0);
    feed(t, 0, 3000, 0);          // turn 1 ends off the grid
    save_node(store, t, 3000);
    feed(t, 3000, 7777, 0);       // turn 2: chunks counted from 3000
    save_node(store, t, 7777);
    store.drain();
    const std::vector<float> writer = head(t, 7777, 0);

    ASSERT_EQ(restore_into_slot1(store, t), 7777u);
    const std::vector<float> restored = head(t, 7777, 1);
    EXPECT_EQ(n_diff(restored, writer), 0u);

    e.fp->clear_slot(0);
    const std::vector<float> cold = head(t, 0, 0);
    std::fprintf(stderr, "[conv-gate] warm-turn node vs an uncut cold prefill (different chunk offsets): "
                 "%zu of %zu logits differ, argmax %s\n", n_diff(restored, cold), cold.size(),
                 argmax(restored) == argmax(cold) ? "same" : "differs");
    // The same cuts cold: equal again.
    e.fp->clear_slot(0);
    feed(t, 0, 3000, 0);
    feed(t, 3000, 7777, 0);
    EXPECT_EQ(n_diff(restored, head(t, 7777, 0)), 0u) << "restored differs from a cold prefill with the same cuts";
}

TEST(ConvStoreRestore, AReplyNodeWithDecodeRowsEqualsTheWriter) {
    SKIP_IF_NO_MODEL();
    Env& e = env();
    std::vector<int32_t> t = mk_tokens(3, 4500);
    ConvStore store(store_options("reply"));
    e.fp->clear_slot(0);
    head(t, 0, 0);
    const std::vector<int32_t> reply = mk_tokens(4, 40);
    for (int32_t tok : reply) {
        decode_one(tok, 0);
        t.push_back(tok);
    }
    save_node(store, t, t.size());
    store.drain();
    // lookup leaves a token over: ask for one more.
    std::vector<int32_t> next = t;
    next.push_back(5000);
    ASSERT_EQ(restore_into_slot1(store, next), t.size());

    // Both decode the same further tokens; the writer first, each alone.
    for (int i = 0; i < 6; ++i) {
        const int32_t tok = 5000 + i * 17;
        const std::vector<float> a = decode_one(tok, 0);
        const std::vector<float> b = decode_one(tok, 1);
        ASSERT_EQ(n_diff(a, b), 0u) << "step " << i;
    }
}
