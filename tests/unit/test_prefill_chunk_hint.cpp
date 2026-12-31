// test_prefill_chunk_hint.cpp — ForwardPassBase's chunk loops announce the next
// chunk (announce_next_chunk) right before they read the one in front of it, and
// nothing else changes: same chunks, same positions. Model-free: a stub recipe
// that builds a one-node graph and keeps a log.

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include "engine/model.h"
#include "../../src/models/forward_pass_base.h"

namespace {

struct Event {
    std::string what;        // "next" (announced) or "read"
    size_t      n = 0;       // tokens
    int         pos = 0;
    int32_t     first = -1;  // first token: the test's token at position p is p % 1000
    bool operator==(const Event& o) const { return what == o.what && n == o.n && pos == o.pos && first == o.first; }
};
std::ostream& operator<<(std::ostream& os, const Event& e) {
    return os << e.what << " " << e.n << " at " << e.pos << " (first " << e.first << ")";
}

// Everything a chunk loop needs, and no model behind it. `listens` false: the base's own no-op hint, as every
// recipe but Qwen4 has it.
class ChunkLogRecipe : public ForwardPassBase {
public:
    ChunkLogRecipe(const Model& m, const ModelMetadata* md, bool chunks, bool listens, size_t width = kPrefillChunk)
        : ForwardPassBase(m, md), chunks_(chunks), listens_(listens), width_(width) {
        ggml_init_params p = {1u << 20, nullptr, true};
        ctx_ = ggml_init(p);
    }
    ~ChunkLogRecipe() override { ggml_free(ctx_); }

    std::vector<Event> log;

    bool supports_chunked_prefill() const override { return chunks_; }
    size_t prefill_chunk() const override { return width_; }
    bool feed_tokens_supported() const override { return true; }
    void announce_next_chunk(const std::vector<int32_t>& t, uint32_t slot, int pos) override {
        if (!listens_) { ForwardPassBase::announce_next_chunk(t, slot, pos); return; }
        log.push_back({"next", t.size(), pos, t.empty() ? -1 : t[0]});
    }
    ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& t, int pos, uint32_t, bool want_logits) override {
        log.push_back({"read", t.size(), pos, t[0]});
        if (want_logits) throw std::logic_error("ChunkLogRecipe has no head");   // the last call of run_prefill
        ggml_reset(ctx_);
        ggml_cgraph* gf = ggml_new_graph(ctx_);
        ggml_tensor* x = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, 1);
        ggml_set_input(x);
        ggml_build_forward_expand(gf, ggml_dup(ctx_, x));
        return gf;
    }
    void advance_cache(uint32_t n, uint32_t) override { rows_ += n; }
    void clear_slot(uint32_t) override { rows_ = 0; }
    void set_cache_pos(uint32_t pos, uint32_t) override { rows_ = pos; }
    uint32_t get_cache_pos(uint32_t) const override { return rows_; }
    void clone_slot(uint32_t, uint32_t, uint32_t) override { throw std::logic_error("not used"); }
    ggml_cgraph* build_decoding_graph(const std::vector<int32_t>&, const std::vector<uint32_t>&,
                                      const std::vector<int32_t>&) override { throw std::logic_error("not used"); }

private:
    bool chunks_, listens_;
    size_t width_;
    ggml_context* ctx_ = nullptr;
    uint32_t rows_ = 0;
};

struct Cpu {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&backend, nullptr, 1, 64, false, false);
    ~Cpu() { ggml_backend_sched_free(sched); ggml_backend_free(backend); }
};

constexpr int K = static_cast<int>(ForwardPassBase::kPrefillChunk);

std::vector<int32_t> tokens_from(int pos, size_t n) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = (pos + static_cast<int>(i)) % 1000;
    return t;
}
Event next(size_t n, int pos) { return {"next", n, pos, pos % 1000}; }
Event read(size_t n, int pos) { return {"read", n, pos, pos % 1000}; }

struct ChunkHint : ::testing::Test {
    Model model;
    ModelMetadata md;
    Cpu cpu;
};

}  // namespace

TEST_F(ChunkHint, FeedAnnouncesEachChunkBehindTheOneItReads) {
    ChunkLogRecipe fp(model, &md, /*chunks=*/true, /*listens=*/true);
    fp.feed_tokens(tokens_from(100, 2 * K + 5), 0, cpu.sched, 100);
    EXPECT_EQ(fp.log, (std::vector<Event>{next(K, 100 + K), read(K, 100), next(5, 100 + 2 * K), read(K, 100 + K),
                                          read(5, 100 + 2 * K)}));
}

TEST_F(ChunkHint, PrefillAnnouncesTheChunkWithTheHeadToo) {
    ChunkLogRecipe fp(model, &md, true, true);
    EXPECT_THROW(fp.run_prefill(tokens_from(0, 2 * K), 0, 0, cpu.sched), std::logic_error);
    EXPECT_EQ(fp.log, (std::vector<Event>{next(K, K), read(K, 0), read(K, K)}));
}

TEST_F(ChunkHint, NothingToAnnounceForOneChunkOrWithoutChunking) {
    ChunkLogRecipe one(model, &md, true, true);
    one.feed_tokens(tokens_from(0, K), 0, cpu.sched, 0);
    EXPECT_EQ(one.log, (std::vector<Event>{read(K, 0)}));
    ChunkLogRecipe whole(model, &md, /*chunks=*/false, true);
    whole.feed_tokens(tokens_from(0, 3 * K), 0, cpu.sched, 0);
    EXPECT_EQ(whole.log, (std::vector<Event>{read(3 * K, 0)}));
}

// A recipe's own width counts everywhere: both loops, the hint, and what the server's plan asks for.
TEST_F(ChunkHint, ARecipeMayReadWiderChunks) {
    constexpr int W = 2 * K;
    ChunkLogRecipe feed(model, &md, true, true, W);
    EXPECT_EQ(feed.feed_chunk_size(), static_cast<size_t>(W));
    EXPECT_EQ(feed.head_chunk_size(), static_cast<size_t>(W));
    feed.feed_tokens(tokens_from(0, W + 7), 0, cpu.sched, 0);
    EXPECT_EQ(feed.log, (std::vector<Event>{next(7, W), read(W, 0), read(7, W)}));
    ChunkLogRecipe head(model, &md, true, true, W);
    EXPECT_THROW(head.run_prefill(tokens_from(0, W + K), 0, 0, cpu.sched), std::logic_error);
    EXPECT_EQ(head.log, (std::vector<Event>{next(K, W), read(W, 0), read(K, W)}));
    ChunkLogRecipe usual(model, &md, true, true);
    EXPECT_EQ(usual.feed_chunk_size(), static_cast<size_t>(K));
}

// A recipe that keeps the default hint reads the same chunks.
TEST_F(ChunkHint, TheDefaultHintDoesNothing) {
    ChunkLogRecipe fp(model, &md, true, /*listens=*/false);
    fp.feed_tokens(tokens_from(0, K + 1), 0, cpu.sched, 0);
    EXPECT_EQ(fp.log, (std::vector<Event>{read(K, 0), read(1, K)}));
}
