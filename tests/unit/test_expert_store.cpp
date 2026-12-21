// test_expert_store.cpp — expert streaming (engine/expert_store.h, layers/expert_banks.h).
//
// The core test runs a REAL MoELayer twice, once with resident expert weights and
// once with banks (a store over a file holding the same bytes), on the CPU
// backend, and demands bit-identical output: through the cache path (decode-like
// passes with evictions) and the whole-layer path (a pass with more ids than
// places). Controls: remapping one id to a wrong place changes the output;
// a truncated file and an unreadable file stop with a named error from
// require_compute_success. Plus the pure parts: planning, limits, refusals,
// discovery. No GPU, no model file.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../../src/engine/expert_store.h"
#include "../../src/engine/expert_read_latch.h"
#include "../../src/engine/graph_compute.h"
#include "../../src/engine/model.h"
#include "../../src/layers/moe.h"

using namespace qinf::engine;

namespace {

constexpr int N_EMBD = 8, FFN = 6, N_EXP = 32, TOP_K = 2, N_LAYERS = 4;

std::vector<float> random_floats(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

// The weights of one layer, resident, plus a file holding them.
struct Layer {
    std::vector<float> gate, up, down, router, sh;
};

class StoreTest : public ::testing::Test {
protected:
    void SetUp() override {
        backend_ = ggml_backend_cpu_init();
        ASSERT_NE(backend_, nullptr);
        reset_expert_read_latch_for_test();
        path_ = std::string(::testing::TempDir()) + "expert_store_" + std::to_string(::getpid()) + ".bin";
        for (int l = 0; l < N_LAYERS; ++l) {
            Layer L;
            L.gate   = random_floats(size_t(N_EMBD) * FFN * N_EXP, 100 + l);
            L.up     = random_floats(size_t(N_EMBD) * FFN * N_EXP, 200 + l);
            L.down   = random_floats(size_t(FFN) * N_EMBD * N_EXP, 300 + l);
            L.router = random_floats(size_t(N_EMBD) * N_EXP, 400 + l);
            layers_.push_back(std::move(L));
        }
        // File: 128 bytes of header (the backend's tensor alignment divides it), then per
        // layer gate, up, down: 6144 bytes each, so the tensors sit at every offset
        // modulo the 16 KiB page the whole-layer reads align to, and the last one ends
        // inside the file's last page.
        std::ofstream f(path_, std::ios::binary);
        std::vector<char> header(128, 'h');
        f.write(header.data(), 128);
        for (const Layer& L : layers_)
            for (const auto* v : {&L.gate, &L.up, &L.down})
                f.write(reinterpret_cast<const char*>(v->data()), static_cast<std::streamsize>(v->size() * 4));
        f.close();
        ggml_init_params sp{2048 * ggml_tensor_overhead(), nullptr, true};
        stub_ctx_ = ggml_init(sp);
    }
    void TearDown() override {
        if (stub_ctx_) ggml_free(stub_ctx_);
        std::remove(path_.c_str());
        if (backend_) ggml_backend_free(backend_);
        reset_expert_read_latch_for_test();
    }

    // Layer geometry for the store, with stubs.
    std::vector<ExpertLayerInfo> infos(const std::string& file) {
        std::vector<ExpertLayerInfo> out;
        uint64_t off = 128;
        for (int l = 0; l < N_LAYERS; ++l) {
            ExpertLayerInfo L;
            L.il = l;
            L.n_experts = N_EXP;
            const char* names[3] = {"gate", "up", "down"};
            for (int k = 0; k < 3; ++k) {
                ExpertTensorInfo t;
                t.name = std::string("blk.") + std::to_string(l) + ".ffn_" + names[k] + "_exps.weight";
                t.type = GGML_TYPE_F32;
                t.ne0 = k == 2 ? FFN : N_EMBD;
                t.ne1 = k == 2 ? N_EMBD : FFN;
                t.n_experts = N_EXP;
                t.expert_bytes = size_t(t.ne0) * t.ne1 * 4;
                t.file = file;
                t.file_offset = off;
                off += t.total_bytes();
                ggml_tensor* s = ggml_new_tensor_3d(stub_ctx_, GGML_TYPE_F32, t.ne0, t.ne1, N_EXP);
                ggml_set_name(s, t.name.c_str());
                t.stub = s;
                L.tensors.push_back(std::move(t));
            }
            out.push_back(std::move(L));
        }
        return out;
    }

    // Run one layer's MoE on `x` ([N_EMBD, n_tokens]); banks==nullptr -> resident weights.
    // `wrap`, if set, replaces the callback (to mutate ids after the store served them).
    std::vector<float> run_moe(int layer, const std::vector<float>& x, ExpertStore* store,
                               ggml_status* status_out = nullptr,
                               ggml_backend_sched_eval_callback wrap = nullptr) {
        return run_chain({layer}, x, store, status_out, wrap);
    }

    // Several layers in ONE graph, each fed by the one before (so the store sees a
    // pass with a stop per layer, as the engine's graphs have).
    std::vector<float> run_chain(const std::vector<int>& chain, const std::vector<float>& x, ExpertStore* store,
                                 ggml_status* status_out = nullptr,
                                 ggml_backend_sched_eval_callback wrap = nullptr) {
        const int n_tokens = static_cast<int>(x.size() / N_EMBD);
        ggml_init_params wp{size_t(64 * chain.size()) * ggml_tensor_overhead(), nullptr, true};
        ggml_context* w_ctx = ggml_init(wp);
        auto mk = [&](int a, int b, int c, const std::vector<float>& d) {
            ggml_tensor* t = c ? ggml_new_tensor_3d(w_ctx, GGML_TYPE_F32, a, b, c) : ggml_new_tensor_2d(w_ctx, GGML_TYPE_F32, a, b);
            tensors_.push_back({t, &d});
            return t;
        };
        tensors_.clear();
        struct Weights { ggml_tensor *router, *gate, *up, *down; };
        std::vector<Weights> ws;
        for (const int layer : chain) {
            const Layer& W = layers_[layer];
            Weights w{};
            w.router = mk(N_EMBD, N_EXP, 0, W.router);
            if (!store) {
                w.gate = mk(N_EMBD, FFN, N_EXP, W.gate);
                w.up   = mk(N_EMBD, FFN, N_EXP, W.up);
                w.down = mk(FFN, N_EMBD, N_EXP, W.down);
            } else {
                const auto& ex = layer_stubs_[layer];
                w.gate = ex[0]; w.up = ex[1]; w.down = ex[2];
            }
            ws.push_back(w);
        }
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(w_ctx, backend_);
        for (auto& [t, d] : tensors_) ggml_backend_tensor_set(t, d->data(), 0, d->size() * 4);

        ggml_init_params gp{4096 * ggml_tensor_overhead() + (4 << 20), nullptr, true};
        ggml_context* g_ctx = ggml_init(gp);
        ggml_cgraph* gf = ggml_new_graph_custom(g_ctx, 2048, false);
        ggml_tensor* in = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, N_EMBD, n_tokens);
        ggml_set_input(in);
        MoELayer::Hparams hp{N_EXP, TOP_K, FFN, false};
        ggml_tensor* out = in;
        for (size_t k = 0; k < chain.size(); ++k) {
            MoELayer moe(ws[k].router, ws[k].gate, ws[k].up, ws[k].down, nullptr, nullptr, nullptr, nullptr, hp,
                         RoutingSource::Router, store);
            out = moe.build(g_ctx, gf, out, Phase::Decode, chain[k]);
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_t sched = ggml_backend_sched_new(&backend_, nullptr, 1, 2048, false, false);
        if (store) {
            if (wrap) ggml_backend_sched_set_eval_callback(sched, wrap, store);
            else store->attach(sched);
        }
        EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
        ggml_backend_tensor_set(in, x.data(), 0, x.size() * 4);
        const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
        if (status_out) *status_out = st;
        std::vector<float> res(size_t(N_EMBD) * n_tokens);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * 4);
        ggml_backend_sched_free(sched);
        ggml_free(g_ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(w_ctx);
        return res;
    }

    std::unique_ptr<ExpertStore> make_store(int places, const std::string& file) {
        auto li = infos(file);
        layer_stubs_.clear();
        for (const auto& L : li) {
            std::vector<ggml_tensor*> v;
            for (const auto& t : L.tensors) v.push_back(const_cast<ggml_tensor*>(t.stub));
            layer_stubs_.push_back(v);
        }
        const ExpertPlan plan = plan_expert_memory(li, expert_budget_for_places(li, places));
        EXPECT_EQ(plan.places, places);
        return std::make_unique<ExpertStore>(backend_, std::move(li), plan, 3);
    }

    ggml_backend_t backend_ = nullptr;
    std::string path_;
    std::vector<Layer> layers_;
    ggml_context* stub_ctx_ = nullptr;
    std::vector<std::vector<ggml_tensor*>> layer_stubs_;
    std::vector<std::pair<ggml_tensor*, const std::vector<float>*>> tensors_;
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

}  // namespace

// ── bit-identical to the resident run ────────────────────────────────────────

TEST_F(StoreTest, CachePathIsBitIdenticalToResidentAcrossManyStepsWithEvictions) {
    auto store = make_store(16, path_);   // 16 of 32 places: evictions
    ASSERT_EQ(store->cache_places(0), 16);
    for (int step = 0; step < 30; ++step) {
        const int layer = step % N_LAYERS;
        const int n_tokens = 1 + step % 8;                    // 2..16 ids: cache path (<= 16)
        const std::vector<float> x = random_floats(size_t(N_EMBD) * n_tokens, 1000 + step);
        const auto ref = run_moe(layer, x, nullptr);
        const auto got = run_moe(layer, x, store.get());
        ASSERT_TRUE(same(ref, got)) << "step " << step << " layer " << layer;
    }
    EXPECT_GT(store->stats().misses, 16u);          // it really loaded and evicted
    EXPECT_EQ(store->stats().layer_loads, 0u);
    EXPECT_EQ(store->stats().short_stops, 0u);
}

TEST_F(StoreTest, LayerBufferPathIsBitIdenticalWhenThePassRoutesMoreIdsThanPlaces) {
    auto store = make_store(16, path_);
    store->set_short_pass_tokens(0);   // the long path: the whole layer is read
    for (int step = 0; step < 6; ++step) {
        const int layer = step % N_LAYERS;
        const std::vector<float> x = random_floats(size_t(N_EMBD) * 10, 2000 + step);   // 20 ids > 16 places
        const auto ref = run_moe(layer, x, nullptr);
        const auto got = run_moe(layer, x, store.get());
        ASSERT_TRUE(same(ref, got)) << "step " << step;
    }
    EXPECT_GE(store->stats().layer_loads, 2u);   // both layers were read (a buffer already holding a layer is reused)
    EXPECT_EQ(store->stats().misses, 0u);
    EXPECT_EQ(store->stats().short_stops, 0u);
}

TEST_F(StoreTest, MixedPathsOnOneStoreStayIdentical) {
    auto store = make_store(16, path_);
    for (int step = 0; step < 12; ++step) {
        const int n_tokens = (step % 3 == 2) ? 10 : 1;          // layer path every third step
        const std::vector<float> x = random_floats(size_t(N_EMBD) * n_tokens, 3000 + step);
        const auto ref = run_moe(0, x, nullptr);
        const auto got = run_moe(0, x, store.get());
        ASSERT_TRUE(same(ref, got)) << "step " << step;
    }
}

TEST_F(StoreTest, MemoryMeasuredAtTheEndEqualsWhatWasAllocatedAtTheStart) {
    auto store = make_store(16, path_);
    const size_t at_start = store->allocated_bytes();
    EXPECT_GT(at_start, 0u);
    EXPECT_EQ(store->measure_bytes(), at_start);
    for (int step = 0; step < 10; ++step)
        run_moe(step % N_LAYERS, random_floats(size_t(N_EMBD) * (1 + step % 10), 4000 + step), store.get());
    EXPECT_EQ(store->measure_bytes(), at_start);
}

// ── the check can fail ───────────────────────────────────────────────────────

namespace {
bool g_swap_places = false;
bool wrapped_callback(ggml_tensor* t, bool ask, void* ud) {
    const bool r = ExpertStore::eval_callback(t, ask, ud);
    if (!ask && g_swap_places) {
        int32_t* ids = static_cast<int32_t*>(t->data);
        const int n = static_cast<int>(ggml_nelements(t));
        if (n <= 16) ids[0] = (ids[0] + 1) % 16;      // one id to a wrong place
    }
    return r;
}
}  // namespace

TEST_F(StoreTest, MappingOneIdToAWrongPlaceChangesTheOutput) {
    auto store = make_store(16, path_);
    const std::vector<float> x = random_floats(N_EMBD, 5000);
    const auto ref = run_moe(0, x, nullptr);
    g_swap_places = false;
    ASSERT_TRUE(same(ref, run_moe(0, x, store.get(), nullptr, wrapped_callback)));
    g_swap_places = true;
    const auto bad = run_moe(0, x, store.get(), nullptr, wrapped_callback);
    g_swap_places = false;
    EXPECT_FALSE(same(ref, bad)) << "the check cannot fail: a wrong place left the output unchanged";
}

// ── read errors stop the run, named ──────────────────────────────────────────

TEST_F(StoreTest, ATruncatedFileStopsWithANamedErrorOnTheCachePath) {
    const std::string cut = path_ + ".cut";
    {
        std::ifstream in(path_, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream o(cut, std::ios::binary);
        o.write(all.data(), static_cast<std::streamsize>(all.size() / 3));   // a third of it
    }
    auto store = make_store(16, cut);
    ggml_status st = GGML_STATUS_SUCCESS;
    run_moe(1, random_floats(N_EMBD, 6000), store.get(), &st);
    EXPECT_EQ(st, GGML_STATUS_SUCCESS) << "ggml reports success for a callback that gave up";
    ASSERT_TRUE(expert_read_error().has_value());
    try {
        require_compute_success(st, "unit");
        FAIL() << "expected the latched read error to throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("layer 1"), std::string::npos) << m;
        EXPECT_NE(m.find(cut), std::string::npos) << m;
        EXPECT_NE(m.find("expected"), std::string::npos) << m;
        EXPECT_NE(m.find("actual"), std::string::npos) << m;
        EXPECT_NE(m.find("truncated"), std::string::npos) << m;
    }
    // Sticky: every later compute throws too.
    EXPECT_THROW(require_compute_success(GGML_STATUS_SUCCESS, "later"), std::runtime_error);
    std::remove(cut.c_str());
}

TEST_F(StoreTest, ATruncatedFileStopsOnTheLayerBufferPathToo) {
    const std::string cut = path_ + ".cut2";
    {
        std::ifstream in(path_, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream o(cut, std::ios::binary);
        o.write(all.data(), static_cast<std::streamsize>(all.size() / 2));
    }
    auto store = make_store(16, cut);
    ggml_status st = GGML_STATUS_SUCCESS;
    run_moe(1, random_floats(size_t(N_EMBD) * 10, 6100), store.get(), &st);
    EXPECT_THROW(require_compute_success(st, "unit"), std::runtime_error);
    std::remove(cut.c_str());
}

TEST_F(StoreTest, AForcedReadErrorStopsWithANamedErrorAndKeepsIdsInRange) {
    // A directory opens but cannot be read: pread() fails with EISDIR.
    auto store = make_store(16, ::testing::TempDir());
    ggml_status st = GGML_STATUS_SUCCESS;
    const auto out = run_moe(0, random_floats(N_EMBD, 7000), store.get(), &st);   // must not crash or read out of range
    EXPECT_EQ(out.size(), size_t(N_EMBD));
    try {
        require_compute_success(st, "unit");
        FAIL() << "expected the latched read error to throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("layer 0"), std::string::npos) << m;
        EXPECT_NE(m.find("pread() failed"), std::string::npos) << m;
        EXPECT_NE(m.find("expected"), std::string::npos) << m;
    }
}

// ── stage 2: page-aligned reads, read-ahead, short path, fill ────────────────

namespace {
std::vector<ExpertLayerInfo> real_like_layers() {
    // Offsets and sizes of a real file (Qwen4 IQ4_XS layer 0: gate and up back to back, down far away).
    ExpertLayerInfo L;
    L.il = 0;
    L.n_experts = 256;
    const uint64_t offs[3] = {359859296, 502465632, 3100000032};
    const size_t   ebs[3] = {557056, 557056, 589824};
    for (int k = 0; k < 3; ++k) {
        ExpertTensorInfo t;
        t.name = "t" + std::to_string(k);
        t.n_experts = 256;
        t.expert_bytes = ebs[k];
        t.file_offset = offs[k];
        L.tensors.push_back(t);
    }
    return {L};
}
}  // namespace

TEST(ExpertLayout, ReadsStartOnAPageAndEveryTensorKeepsItsOffsetModuloThePage) {
    const auto layers = real_like_layers();
    const ExpertLayerInfo& L = layers[0];
    const auto places = expert_layer_places(L);
    ASSERT_EQ(places.size(), 3u);
    size_t end_of_previous = 0;
    for (size_t k = 0; k < 3; ++k) {
        const ExpertTensorInfo& t = L.tensors[k];
        const ExpertTensorPlace& p = places[k];
        EXPECT_EQ(p.read_start % kExpertPage, 0u) << k;
        EXPECT_EQ(p.buf_offset % kExpertPage, 0u) << k;
        EXPECT_EQ(p.read_bytes % kExpertPage, 0u) << k;
        EXPECT_EQ(p.data_offset % kExpertPage, t.file_offset % kExpertPage) << k;      // same offset in the page
        EXPECT_EQ(p.data_offset - p.buf_offset, t.file_offset - p.read_start) << k;   // same distance from the read's start
        EXPECT_LE(p.read_start, t.file_offset);
        EXPECT_GE(p.read_start + p.read_bytes, t.file_offset + t.total_bytes());      // covers the tensor...
        EXPECT_LT(p.read_start + p.read_bytes, t.file_offset + t.total_bytes() + kExpertPage);   // ...by less than a page
        EXPECT_GE(p.buf_offset, end_of_previous) << "regions must not overlap";
        end_of_previous = p.buf_offset + p.read_bytes;
    }
    // The slack is counted: the buffer holds the rounded reads and one page for the base.
    EXPECT_EQ(expert_layer_buffer_bytes(layers), end_of_previous + kExpertPage);
    size_t tensors = 0;
    for (const auto& t : L.tensors) tensors += t.total_bytes();
    EXPECT_GT(expert_layer_buffer_bytes(layers), tensors + kExpertPage);   // more than the tensors alone
}

TEST_F(StoreTest, TensorsSitInTheLayerBufferAtTheirFileOffsetModuloThePage) {
    auto store = make_store(16, path_);
    uint64_t off = 128;
    for (int l = 0; l < N_LAYERS; ++l)
        for (const ggml_tensor* w : store->layer_buffer_tensors(l)) {
            EXPECT_EQ(reinterpret_cast<uintptr_t>(w->data) % kExpertPage, off % kExpertPage) << "layer " << l;
            off += ggml_nbytes(w);
        }
}

TEST_F(StoreTest, LayersUseTheBufferOfTheirPositionAndBothBuffersArePaidFor) {
    auto store = make_store(16, path_);
    const auto li = infos(path_);
    const ExpertPlan plan = plan_expert_memory(li, expert_budget_for_places(li, 16));
    EXPECT_EQ(store->allocated_bytes(), expert_cache_bytes(li, 16) + 2 * expert_layer_buffer_bytes(li));
    EXPECT_LE(store->allocated_bytes(), plan.total_bytes());
    // Layers 0 and 2 share a buffer, 1 and 3 the other: the first tensors of 0/2 and of 1/3 never overlap in memory.
    const char* a = static_cast<const char*>(store->layer_buffer_tensors(0)[0]->data);
    const char* b = static_cast<const char*>(store->layer_buffer_tensors(1)[0]->data);
    const char* c = static_cast<const char*>(store->layer_buffer_tensors(2)[0]->data);
    EXPECT_NE(a, b);
    EXPECT_NE(std::abs(a - b), 0);
    EXPECT_LT(std::abs(a - c), kExpertPage * 2) << "same buffer: the same place";
}

TEST_F(StoreTest, ALayerEndingInTheFilesLastPageIsReadWithoutRunningPastTheFile) {
    auto store = make_store(16, path_);
    store->set_short_pass_tokens(0);
    const std::vector<float> x = random_floats(size_t(N_EMBD) * 10, 8000);
    const auto ref = run_moe(3, x, nullptr);
    const auto got = run_moe(3, x, store.get());
    EXPECT_TRUE(same(ref, got));
    EXPECT_FALSE(expert_read_error().has_value());
    // Layer 3's tensors end at the file's end (73856), in the middle of a page. The three reads are cut
    // there: 49152..65536, 49152..73856, 65536..73856.
    store->drain();
    EXPECT_EQ(store->stats().bytes_read, size_t(16384 + 24704 + 8320));
}

TEST_F(StoreTest, ReadAheadChainIsBitIdenticalAndEveryLayerIsReadOnce) {
    auto store = make_store(16, path_);
    store->set_short_pass_tokens(0);
    for (int round = 0; round < 3; ++round) {
        const std::vector<float> x = random_floats(size_t(N_EMBD) * (10 + round), 9000 + round);
        const auto ref = run_chain({0, 1, 2, 3}, x, nullptr);
        const auto got = run_chain({0, 1, 2, 3}, x, store.get());
        ASSERT_TRUE(same(ref, got)) << "round " << round;
    }
    store->drain();
    EXPECT_FALSE(expert_read_error().has_value());
    // Round 1: four loads (the first waited for, three read ahead). The buffers end holding layers 2 and 3,
    // so the next pass reads 0 and 1 again, and 2 and 3 are read again after them: 4 per pass.
    EXPECT_EQ(store->stats().layer_loads, 12u);
    EXPECT_EQ(store->layer_held_by_buffer(0), 2);
    EXPECT_EQ(store->layer_held_by_buffer(1), 3);
}

TEST_F(StoreTest, AReadAheadAbandonedWithThePassIsSettledBeforeADifferentPassUsesTheBuffer) {
    auto store = make_store(16, path_);
    store->set_short_pass_tokens(0);
    const std::vector<float> x = random_floats(size_t(N_EMBD) * 10, 9100);
    // A pass of one layer: its stop starts the read-ahead of layer 1 into buffer 1, and the pass ends.
    EXPECT_TRUE(same(run_moe(0, x, nullptr), run_moe(0, x, store.get())));
    // A different pass wants layers 2 and 3. Layer 3 uses buffer 1, which the abandoned read-ahead filled with
    // layer 1: the tag must say so, and the data must be layer 3's.
    EXPECT_TRUE(same(run_chain({2, 3}, x, nullptr), run_chain({2, 3}, x, store.get())));
    store->drain();
    EXPECT_EQ(store->layer_held_by_buffer(0), 2);
    EXPECT_EQ(store->layer_held_by_buffer(1), 3);
    // Abandon again (layer 1's stop reads ahead layer 2 into buffer 0), then a pass of the cache path,
    // then the abandoned layer itself: reused from its buffer when the tag still matches, else read again.
    EXPECT_TRUE(same(run_moe(1, x, nullptr), run_moe(1, x, store.get())));
    const std::vector<float> one = random_floats(N_EMBD, 9101);
    EXPECT_TRUE(same(run_chain({0, 1}, one, nullptr), run_chain({0, 1}, one, store.get())));
    EXPECT_TRUE(same(run_chain({1, 2}, x, nullptr), run_chain({1, 2}, x, store.get())));
    EXPECT_FALSE(expert_read_error().has_value());
}

TEST_F(StoreTest, TheStoreCanBeDestroyedRightAfterAnAbandonedPass) {
    for (int round = 0; round < 20; ++round) {
        auto store = make_store(16, path_);
        store->set_short_pass_tokens(0);
        run_moe(0, random_floats(size_t(N_EMBD) * 10, 9200 + round), store.get());   // read-ahead of layer 1 and fill copies in flight
    }   // ~ExpertStore must wait for them before it frees the buffers
    EXPECT_FALSE(expert_read_error().has_value());
}

TEST_F(StoreTest, AFailedBackgroundReadSurfacesInThePassThatWouldUseItNamingItsLayer) {
    const std::string cut = path_ + ".cut3";
    {
        std::ifstream in(path_, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream o(cut, std::ios::binary);
        o.write(all.data(), 128 + 18432 + 3000);   // layer 0 whole, layer 1 cut inside its first tensor
    }
    auto store = make_store(16, cut);
    store->set_short_pass_tokens(0);
    // A pass of layer 0 alone: its read-ahead of layer 1 fails in the background, nobody uses it:
    // nothing is latched, and the buffer is not claimed to hold layer 1.
    ggml_status st = GGML_STATUS_SUCCESS;
    run_moe(0, random_floats(size_t(N_EMBD) * 10, 9300), store.get(), &st);
    store->drain();
    EXPECT_FALSE(expert_read_error().has_value());
    EXPECT_EQ(store->layer_held_by_buffer(1), -1);
    EXPECT_NO_THROW(require_compute_success(st, "unit"));
    // A pass through layers 0 and 1: the read-ahead failure is the pass's own.
    run_chain({0, 1}, random_floats(size_t(N_EMBD) * 10, 9301), store.get(), &st);
    ASSERT_TRUE(expert_read_error().has_value());
    try {
        require_compute_success(st, "unit");
        FAIL() << "expected the latched read error to throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("layer 1"), std::string::npos) << m;
        EXPECT_NE(m.find("read-ahead"), std::string::npos) << m;
        EXPECT_NE(m.find(cut), std::string::npos) << m;
        EXPECT_NE(m.find("expected"), std::string::npos) << m;
        EXPECT_NE(m.find("actual"), std::string::npos) << m;
        EXPECT_NE(m.find("truncated"), std::string::npos) << m;
    }
    std::remove(cut.c_str());
}

TEST_F(StoreTest, TheLongPathStopsWithANamedErrorOnATruncatedFileToo) {
    const std::string cut = path_ + ".cut4";
    {
        std::ifstream in(path_, std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream o(cut, std::ios::binary);
        o.write(all.data(), static_cast<std::streamsize>(all.size() / 2));
    }
    auto store = make_store(16, cut);
    store->set_short_pass_tokens(0);
    ggml_status st = GGML_STATUS_SUCCESS;
    run_moe(3, random_floats(size_t(N_EMBD) * 10, 6100), store.get(), &st);
    EXPECT_THROW(require_compute_success(st, "unit"), std::runtime_error);
    std::remove(cut.c_str());
}

TEST_F(StoreTest, ShortPassLoadsOnlyWhatItRoutesToMixingCachedAndMissingExperts) {
    auto store = make_store(16, path_);
    // Warm layer 0's cache with decode-sized passes (each routes 2 ids).
    for (int step = 0; step < 6; ++step) {
        const auto x = random_floats(N_EMBD, 9400 + step);
        ASSERT_TRUE(same(run_moe(0, x, nullptr), run_moe(0, x, store.get())));
    }
    const uint64_t read_before = store->stats().bytes_read;
    store->set_fill_from_passes(false);   // keep the cache as it is for the count below
    const std::vector<float> x = random_floats(size_t(N_EMBD) * 10, 9410);   // 20 ids > 16 places, 10 tokens <= 512
    ASSERT_TRUE(same(run_moe(0, x, nullptr), run_moe(0, x, store.get())));
    const auto& st = store->stats();
    EXPECT_EQ(st.short_stops, 1u);
    EXPECT_EQ(st.layer_loads, 0u);                                 // not a whole layer
    EXPECT_GT(st.short_cached, 0u);                                // some came from the cache...
    EXPECT_GT(st.short_read, 0u);                                  // ...some from the file
    EXPECT_LT(st.short_cached + st.short_read, 21u);               // at most the distinct ids of the pass
    const uint64_t one_expert = 3 * N_EMBD * FFN * 4;
    EXPECT_EQ(st.bytes_read - read_before, st.short_read * one_expert);
    // The buffer holds only part of layer 0 now: a long pass over layer 0 must read it again, not trust it.
    EXPECT_EQ(store->layer_held_by_buffer(0), -1);
    store->set_short_pass_tokens(0);
    ASSERT_TRUE(same(run_moe(0, x, nullptr), run_moe(0, x, store.get())));
    store->drain();
    EXPECT_EQ(store->stats().layer_loads, 2u);          // layer 0, and the read-ahead of layer 1
    EXPECT_EQ(store->layer_held_by_buffer(0), 0);       // and now it really holds it
}

TEST_F(StoreTest, TheShortPathEndsExactlyAtTheLimitInTokensAndNeverDependsOnTheRouting) {
    auto store = make_store(16, path_);
    store->set_short_pass_tokens(10);
    ASSERT_EQ(store->short_pass_tokens(), 10);
    const std::vector<float> at = random_floats(size_t(N_EMBD) * 10, 9450);       // 10 tokens, 20 ids > 16 places
    const std::vector<float> over = random_floats(size_t(N_EMBD) * 11, 9451);     // 11 tokens
    EXPECT_TRUE(same(run_moe(0, at, nullptr), run_moe(0, at, store.get())));
    EXPECT_EQ(store->stats().short_stops, 1u);
    EXPECT_EQ(store->stats().layer_loads, 0u);
    EXPECT_TRUE(same(run_moe(0, over, nullptr), run_moe(0, over, store.get())));
    EXPECT_EQ(store->stats().short_stops, 1u);          // unchanged: the 11-token pass was long
    EXPECT_GE(store->stats().layer_loads, 1u);
    // The cache path is decided first, by the number of ids against the places, whatever the limit.
    const std::vector<float> one = random_floats(size_t(N_EMBD) * 8, 9452);       // 8 tokens = 16 ids = 16 places
    EXPECT_TRUE(same(run_moe(0, one, nullptr), run_moe(0, one, store.get())));
    EXPECT_EQ(store->stats().short_stops, 1u);
    EXPECT_GT(store->stats().ids, 0u);
}

namespace {
std::vector<int32_t> g_recorded_ids;
bool recording_callback(ggml_tensor* t, bool ask, void* ud) {
    if (!ask && std::strcmp(t->name, "moe_slot.0") == 0 && ggml_nelements(t) > 16) {
        const int32_t* ids = static_cast<const int32_t*>(t->data);
        g_recorded_ids.assign(ids, ids + ggml_nelements(t));
    }
    return ExpertStore::eval_callback(t, ask, ud);
}
}  // namespace

TEST_F(StoreTest, AfterAPassTheCacheHoldsTheExpertsTheLastTokensUsedWithTheirBytes) {
    for (const int short_tokens : {0, 512}) {   // the long path and the short path both fill
        auto store = make_store(16, path_);
        store->set_short_pass_tokens(short_tokens);
        const std::vector<float> x = random_floats(size_t(N_EMBD) * 40, 9500 + short_tokens);   // 80 ids over 32 experts
        run_moe(0, x, store.get(), nullptr, recording_callback);
        store->drain();
        ASSERT_EQ(g_recorded_ids.size(), 80u);
        // The 16 distinct experts used last.
        std::vector<int32_t> expect_set;
        for (size_t i = g_recorded_ids.size(); i-- > 0 && expect_set.size() < 16;)
            if (std::find(expect_set.begin(), expect_set.end(), g_recorded_ids[i]) == expect_set.end())
                expect_set.push_back(g_recorded_ids[i]);
        ASSERT_EQ(expect_set.size(), 16u);
        const ExpertLru& lru = store->lru(0);
        std::vector<float> got(size_t(N_EMBD) * FFN);
        for (const int32_t e : expect_set) {
            const int32_t p = lru.place_of(e);
            ASSERT_GE(p, 0) << "expert " << e << " (short_tokens " << short_tokens << ")";
            const std::vector<float>* src[3] = {&layers_[0].gate, &layers_[0].up, &layers_[0].down};
            for (size_t ti = 0; ti < 3; ++ti) {   // the cache's bytes are the file's bytes for that expert
                const ggml_tensor* c = store->cache_tensors(0)[ti];
                const size_t eb = size_t(N_EMBD) * FFN * 4;
                std::vector<char> bytes(eb);
                ggml_backend_tensor_get(c, bytes.data(), static_cast<size_t>(p) * eb, eb);
                ASSERT_EQ(std::memcmp(bytes.data(), src[ti]->data() + size_t(e) * N_EMBD * FFN, eb), 0)
                    << "expert " << e << " tensor " << ti;
            }
        }
        for (int e = 0; e < N_EXP; ++e)
            if (std::find(expect_set.begin(), expect_set.end(), e) == expect_set.end())
                EXPECT_EQ(lru.place_of(e), -1) << "expert " << e << " should not be cached";
        EXPECT_EQ(store->stats().fill_copies, 16u);
        // And a decode-sized pass right after reads from that cache and stays exact.
        const auto one = random_floats(N_EMBD, 9510);
        EXPECT_TRUE(same(run_moe(0, one, nullptr), run_moe(0, one, store.get())));
    }
}

TEST_F(StoreTest, WithFillOffAPassLeavesTheCacheAlone) {
    auto store = make_store(16, path_);
    store->set_fill_from_passes(false);
    run_moe(0, random_floats(size_t(N_EMBD) * 40, 9600), store.get());
    store->drain();
    EXPECT_EQ(store->stats().fill_copies, 0u);
    for (int e = 0; e < N_EXP; ++e) EXPECT_EQ(store->lru(0).place_of(e), -1);
}

// ── the pure parts ───────────────────────────────────────────────────────────

namespace {
// Layers shaped like Qwen4 IQ4_XS: 3 tensors of 557056/557056/589824 bytes per expert.
std::vector<ExpertLayerInfo> qwen4_like(int n_layers) {
    std::vector<ExpertLayerInfo> v;
    for (int l = 0; l < n_layers; ++l) {
        ExpertLayerInfo L;
        L.il = l;
        L.n_experts = 256;
        for (size_t eb : {557056u, 557056u, 589824u}) {
            ExpertTensorInfo t;
            t.name = "t";
            t.n_experts = 256;
            t.expert_bytes = eb;
            L.tensors.push_back(t);
        }
        v.push_back(L);
    }
    return v;
}
}  // namespace

TEST(ExpertPlan, PlacesGrowWithTheBudgetAndRoundTrip) {
    const auto layers = qwen4_like(40);
    for (int places : {16, 51, 102, 200, 256}) {
        const size_t budget = expert_budget_for_places(layers, places);
        const ExpertPlan p = plan_expert_memory(layers, budget);
        EXPECT_EQ(p.places, places);
        EXPECT_LE(p.total_bytes(), budget);
        EXPECT_LE(p.layer_buffer_bytes, size_t(436) << 20 | ((size_t(1) << 20) - 1));   // one whole layer, ~436 MB
    }
    // A layer buffer is ONE layer, not 40, plus the page slack: every tensor's read is
    // rounded out to the 16 KiB pages (up to two pages more than the tensor, here the
    // fixture's offsets are 0) and one page more lets the base shift to a page boundary.
    const double layer = 256.0 * (557056 * 2 + 589824);
    EXPECT_GE(double(expert_layer_buffer_bytes(layers)), layer + kExpertPage);
    EXPECT_LE(double(expert_layer_buffer_bytes(layers)), layer + kExpertPage * 4.0);
    // The plan counts BOTH buffers.
    const ExpertPlan p = plan_expert_memory(layers, expert_budget_for_places(layers, 51));
    EXPECT_EQ(p.total_bytes(), p.cache_bytes + 2 * p.layer_buffer_bytes);
}

TEST(ExpertPlan, TooSmallABudgetIsRefusedWithTheNumbers) {
    const auto layers = qwen4_like(40);
    const size_t floor_bytes = expert_budget_for_places(layers, kMinCachePlaces);
    EXPECT_NO_THROW(plan_expert_memory(layers, floor_bytes));
    // The floor is both buffers and 16 experts a layer: stage 1's floor (ONE buffer) no longer fits.
    const size_t one_buffer_floor = expert_layer_buffer_bytes(layers) + expert_cache_bytes(layers, kMinCachePlaces);
    EXPECT_LT(one_buffer_floor, floor_bytes);
    EXPECT_NEAR(double(floor_bytes - one_buffer_floor), double(expert_layer_buffer_bytes(layers)), 1024.0);   // one more buffer
    EXPECT_THROW(plan_expert_memory(layers, one_buffer_floor), std::runtime_error);
    try {
        plan_expert_memory(layers, floor_bytes - 4096);
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("--expert-cache-gb"), std::string::npos) << m;
        EXPECT_NE(m.find("expected at least"), std::string::npos) << m;
        EXPECT_NE(m.find("2 whole-layer buffers"), std::string::npos) << m;
        EXPECT_NE(m.find("16 experts"), std::string::npos) << m;
        EXPECT_NE(m.find("actual"), std::string::npos) << m;
    }
}

TEST(ExpertMemory, CapAtSixtyFiveCentOfRamIsRefusedWithTheNumbers) {
    ExpertMemoryLimits lim;
    lim.ram_bytes = 48 * kExpertGiB;
    lim.available_bytes = 40 * kExpertGiB;
    ExpertMemoryInputs in;
    in.weights_bytes = 10 * kExpertGiB;
    in.kv_bytes = 2 * kExpertGiB;
    in.state_bytes = kExpertGiB / 2;
    in.expert_bytes = 10 * kExpertGiB;
    EXPECT_NO_THROW(check_expert_memory(in, lim, "before the weights load"));   // 22.5 GB < 31.2
    in.expert_bytes = 19 * kExpertGiB;                                          // 31.5 GB > 31.2
    try {
        check_expert_memory(in, lim, "before the weights load");
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("65% of RAM"), std::string::npos) << m;
        EXPECT_NE(m.find("31.20 GB of 48.00 GB"), std::string::npos) << m;
        EXPECT_NE(m.find("weights 10.00 GB"), std::string::npos) << m;
        EXPECT_NE(m.find("before the weights load"), std::string::npos) << m;
    }
}

TEST(ExpertMemory, AvailableMemoryLessSixGBIsRefusedWithTheNumbers) {
    ExpertMemoryLimits lim;
    lim.ram_bytes = 48 * kExpertGiB;
    lim.available_bytes = 20 * kExpertGiB;      // 14 GB usable
    ExpertMemoryInputs in;
    in.weights_bytes = 10 * kExpertGiB;
    in.expert_bytes = 5 * kExpertGiB;           // 15 GB: under the RAM cap, over what is free
    try {
        check_expert_memory(in, lim, "before the weights load");
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        const std::string m = e.what();
        EXPECT_NE(m.find("available memory less 6.00 GB"), std::string::npos) << m;
        EXPECT_NE(m.find("14.00 GB of 20.00 GB"), std::string::npos) << m;
    }
    in.expert_bytes = 3 * kExpertGiB;
    EXPECT_NO_THROW(check_expert_memory(in, lim, "x"));
}

TEST(ExpertMemory, TheCapIsCheckedAgainAfterReservationOnTheRealTotal) {
    ExpertMemoryLimits lim;
    lim.ram_bytes = 32 * kExpertGiB;            // cap 20.8 GB
    lim.available_bytes = 32 * kExpertGiB;
    ExpertMemoryInputs in;
    in.weights_bytes = 10 * kExpertGiB;
    in.expert_bytes = 8 * kExpertGiB;
    EXPECT_NO_THROW(check_expert_memory(in, lim, "after the graph reservation"));
    in.other_bytes = 3 * kExpertGiB;            // compute buffers pushed it over
    try {
        check_expert_memory(in, lim, "after the graph reservation");
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("after the graph reservation"), std::string::npos) << e.what();
    }
}

TEST(ExpertRefusal, EveryRefusalNamesTheFlag) {
    ExpertCacheRequest ok;
    ok.model_is_moe = true;
    EXPECT_EQ(expert_cache_refusal(ok), "");

    ExpertCacheRequest dense = ok;  dense.model_is_moe = false;
    EXPECT_NE(expert_cache_refusal(dense).find("dense model"), std::string::npos);

    ExpertCacheRequest mmap = ok;   mmap.mmap_weights = true;
    EXPECT_NE(expert_cache_refusal(mmap).find("--mmap-weights"), std::string::npos);

    ExpertCacheRequest mtp = ok;    mtp.speculative = true; mtp.speculative_mode = "mtp";
    EXPECT_NE(expert_cache_refusal(mtp).find("--speculative mtp"), std::string::npos);
    // The server (drafters_supported) runs MTP on a model whose recipe has a head, and nothing else.
    mtp.drafters_supported = true;
    EXPECT_NE(expert_cache_refusal(mtp).find("qwen4exp"), std::string::npos);
    mtp.arch_has_mtp_head = true;
    EXPECT_EQ(expert_cache_refusal(mtp), "");

    ExpertCacheRequest dfl = ok;    dfl.speculative = true; dfl.speculative_mode = "dflash";
    EXPECT_NE(expert_cache_refusal(dfl).find("--speculative dflash"), std::string::npos);
    dfl.drafters_supported = true;
    EXPECT_EQ(expert_cache_refusal(dfl), "");

    ExpertCacheRequest drafter = ok; drafter.draft_model = true;
    EXPECT_NE(expert_cache_refusal(drafter).find("DFlash2"), std::string::npos);
    drafter.drafters_supported = true;
    EXPECT_EQ(expert_cache_refusal(drafter), "");

    ExpertCacheRequest img = ok;    img.images = true;
    EXPECT_NE(expert_cache_refusal(img).find("--image"), std::string::npos);

    // Copy drafting (suffix) and PLD are allowed.
    ExpertCacheRequest sfx = ok;    sfx.speculative = true; sfx.speculative_mode = "suffix";
    EXPECT_EQ(expert_cache_refusal(sfx), "");
}

TEST(ExpertDiscovery, ServedLayersAreTheMainStackAndTheMtpBlockIsOnlyAStub) {
    ModelMetadata m;
    m.architecture = "qwen4exp";
    m.block_count = 3;                              // blocks 0,1 main; block 2 is the MTP head
    m.raw_kv.set("qwen4exp.nextn_predict_layers", uint32_t(1));
    auto add = [&](const std::string& n, ggml_type t, std::vector<uint64_t> shape) {
        TensorMetadata tm;
        tm.name = n; tm.type = t; tm.shape = std::move(shape);
        m.tensor_inventory[n] = tm;
    };
    for (int b = 0; b < 3; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        add(p + "ffn_gate_exps.weight", GGML_TYPE_F32, {8, 6, 16});
        add(p + "ffn_up_exps.weight",   GGML_TYPE_F32, {8, 6, 16});
        add(p + "ffn_down_exps.weight", GGML_TYPE_F32, {6, 8, 16});
        add(p + "ffn_down_exps.scale",  GGML_TYPE_F32, {16});            // a companion, resident
        add(p + "ffn_gate_inp.weight",  GGML_TYPE_F32, {8, 16});
    }
    const ExpertDiscovery d = discover_expert_tensors(m);
    EXPECT_EQ(d.stub_names.size(), 9u);             // 3 per block, MTP block included
    ASSERT_EQ(d.layers.size(), 2u);
    EXPECT_EQ(d.layers[0].il, 0);
    EXPECT_EQ(d.layers[1].il, 1);
    EXPECT_EQ(d.layers[0].tensors.size(), 3u);
    EXPECT_EQ(d.layers[0].n_experts, 16);
    EXPECT_EQ(d.layers[0].tensors[0].expert_bytes, size_t(8 * 6 * 4));
    for (const auto& n : d.stub_names) EXPECT_EQ(n.find(".scale"), std::string::npos);

    // --speculative mtp: the MTP block's experts are ordinary resident weights, no stubs; same served layers.
    const ExpertDiscovery r = discover_expert_tensors(m, /*nextn_resident=*/true);
    EXPECT_EQ(r.stub_names.size(), 6u);
    for (const auto& n : r.stub_names) EXPECT_EQ(n.find("blk.2."), std::string::npos);
    EXPECT_EQ(r.layers.size(), 2u);
}

TEST(ExpertDiscovery, ADenseModelHasNoServedLayers) {
    ModelMetadata m;
    m.architecture = "qwen3";
    m.block_count = 2;
    TensorMetadata tm;
    tm.name = "blk.0.ffn_gate.weight"; tm.type = GGML_TYPE_F32; tm.shape = {8, 16};
    m.tensor_inventory[tm.name] = tm;
    const ExpertDiscovery d = discover_expert_tensors(m);
    EXPECT_TRUE(d.layers.empty());
    EXPECT_TRUE(d.stub_names.empty());
}

TEST(ExpertKv, EstimateCountsOnlyAttentionLayersOfAHybrid) {
    ModelMetadata m;
    m.architecture = "qwen4exp";
    m.block_count = 41;
    m.raw_kv.set("qwen4exp.nextn_predict_layers", uint32_t(1));
    m.raw_kv.set("qwen4exp.full_attention_interval", uint32_t(4));
    m.attention_head_count_kv = 2;
    m.attention_key_length = 256;
    m.attention_value_length = 256;
    // 10 attention layers x 1000 positions x 2 heads x 512 x 4 bytes
    EXPECT_EQ(estimate_kv_bytes(m, 1000, GGML_TYPE_F32), uint64_t(10) * 1000 * 2 * 512 * 4);
    EXPECT_EQ(estimate_kv_bytes(m, 1000, GGML_TYPE_F16), uint64_t(10) * 1000 * 2 * 512 * 2);
}

// ── banks without a store: the builder contract ──────────────────────────────

TEST(ExpertBanks, WithoutBanksTheBuilderAddsNoNodeAndTheOperandIsTheTensorItself) {
    ggml_init_params p{256 * ggml_tensor_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_tensor* idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);
    ggml_tensor* w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 8);
    const int before = ggml_graph_n_nodes(gf);
    EXPECT_EQ(moe_build_slot_idx(ctx, gf, idx, nullptr, 0), idx);
    EXPECT_EQ(moe_expert_operand(nullptr, 0, w, 6), w);
    EXPECT_EQ(ggml_graph_n_nodes(gf), before);
    ggml_free(ctx);
}

TEST_F(StoreTest, AnUnservedLayerOrUnknownTensorIsRefusedByName) {
    auto store = make_store(16, path_);
    ggml_init_params p{256 * ggml_tensor_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(p);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_tensor* idx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
    ggml_tensor* stranger = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 8);
    ggml_set_name(stranger, "blk.99.ffn_gate_exps.weight");
    try {
        moe_expert_operand(store.get(), 99, stranger, 2);
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("layer 99"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("blk.99.ffn_gate_exps.weight"), std::string::npos) << e.what();
    }
    EXPECT_THROW(store->operand(0, stranger, 2), std::runtime_error);
    (void)gf; (void)idx;
    ggml_free(ctx);
}

// A front end asks the store whether every scheduler that can run a MoE graph is attached
// (the server refuses to serve otherwise), and a scheduler freed by its owner is forgotten.
TEST_F(StoreTest, EverySchedulerThatRunsAMoeGraphCanBeAskedWhetherItIsAttached) {
    auto store = make_store(16, path_);
    ggml_backend_sched_t a = ggml_backend_sched_new(&backend_, nullptr, 1, 2048, false, false);
    ggml_backend_sched_t b = ggml_backend_sched_new(&backend_, nullptr, 1, 2048, false, false);
    ASSERT_TRUE(a && b);
    EXPECT_FALSE(store->is_attached(a));
    store->attach(a);
    EXPECT_TRUE(store->is_attached(a));
    EXPECT_FALSE(store->is_attached(b));        // the one that was forgotten
    store->attach(a);                           // twice is once
    store->detach(a);
    EXPECT_FALSE(store->is_attached(a));
    EXPECT_THROW(store->attach(nullptr), std::runtime_error);
    ggml_backend_sched_free(a);
    ggml_backend_sched_free(b);
}

TEST(ExpertMemory, KvOfEverySlotCountsAgainstTheCap) {
    ExpertMemoryInputs in;
    in.weights_bytes = uint64_t(3) << 30;
    in.expert_bytes = uint64_t(6) << 30;
    ExpertMemoryLimits lim;
    lim.ram_bytes = uint64_t(48) << 30;           // cap 31.2 GB
    lim.available_bytes = uint64_t(48) << 30;
    in.kv_bytes = (uint64_t(5) << 30) * 2;         // two slots: 19 GB in all
    EXPECT_NO_THROW(check_expert_memory(in, lim, "before the weights load"));
    in.kv_bytes = (uint64_t(5) << 30) * 10;        // ten slots of the same context: 59 GB
    try {
        check_expert_memory(in, lim, "before the weights load");
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("65% of RAM"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("KV"), std::string::npos) << e.what();
    }
}

// ── "available" memory ───────────────────────────────────────────────────────

TEST(ExpertMemory, AvailableCountsFreePurgeableAndFileBackedPagesNotInactiveAnonymous) {
    const uint64_t page = 16384, GiB = uint64_t(1) << 30;
    const uint64_t ram = 48 * GiB;
    auto pages = [&](double gb) { return static_cast<uint64_t>(gb * GiB / page); };
    // 5 GB free, 1 GB purgeable, 28 GB file-backed (including ACTIVE file pages) = 34 GB.
    // The inactive-anonymous 12 GB the old rule counted is not an input at all.
    const uint64_t avail = expert_available_from_pages(pages(5), pages(1), pages(28), page, ram);
    EXPECT_EQ(avail, (pages(5) + pages(1) + pages(28)) * page);
    EXPECT_NEAR(double(avail) / GiB, 34.0, 0.01);
    // More file-backed pages (e.g. active ones) raise it; nothing else does.
    EXPECT_GT(expert_available_from_pages(pages(5), pages(1), pages(30), page, ram), avail);
    // Capped at RAM.
    EXPECT_EQ(expert_available_from_pages(pages(40), pages(10), pages(40), page, ram), ram);
    EXPECT_EQ(expert_available_from_pages(0, 0, 0, page, ram), 0u);
}

// ── the stop method (stage 5a) ───────────────────────────────────────────────

TEST_F(StoreTest, OnACpuBackendTheStopIsPlainEveryStopIsCountedAndNothingIsHooked) {
    auto store = make_store(16, path_);
    EXPECT_EQ(store->stop_mode(), ExpertStopMode::Plain);   // Signal was asked for by default; a CPU backend has no hook
    EXPECT_FALSE(store->hooked());
    run_moe(0, random_floats(size_t(N_EMBD) * 1, 7000), store.get());
    run_moe(1, random_floats(size_t(N_EMBD) * 1, 7001), store.get());
    EXPECT_GT(store->stats().stops, 0u);
    EXPECT_EQ(store->stats().plain_stops, store->stats().stops);
    EXPECT_EQ(store->stats().signalled_stops, 0u);
    EXPECT_EQ(store->stats().spin_stops, 0u);
    EXPECT_EQ(store->unserved_report(), "");
}

TEST_F(StoreTest, AHookModeAskedForOnACpuBackendIsRefusedByName) {
    auto store = make_store(16, path_);
    for (const ExpertStopMode m : {ExpertStopMode::Sleep, ExpertStopMode::Spin}) {
        try {
            store->set_stop_mode(m);
            FAIL() << "expected a throw";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("expected a Metal backend"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find(expert_stop_mode_name(m)), std::string::npos) << e.what();
        }
    }
    EXPECT_NO_THROW(store->set_stop_mode(ExpertStopMode::Plain));
}

TEST_F(StoreTest, TheAfterServeSeamSeesEveryMoeSlotNodeOnce) {
    auto store = make_store(16, path_);
    std::vector<std::string> seen;
    store->set_after_serve_for_test([&](ggml_tensor* t) { seen.push_back(t->name); });
    run_chain({0, 1, 2}, random_floats(size_t(N_EMBD) * 1, 7002), store.get());
    ASSERT_EQ(seen.size(), 3u);
    EXPECT_EQ(seen[0], "moe_slot.0");
    EXPECT_EQ(seen[2], "moe_slot.2");
}

TEST_F(StoreTest, AfterPlainStopsNothingIsUnservedAndNoErrorIsLatched) {
    // (The fail-loud case, a node announced to the scheduler as hook-served and never served, needs a
    // Metal backend: it is exercised by the live gates, see docs/plan-expert-streaming.md stage 5.)
    auto store = make_store(16, path_);
    run_chain({0, 1}, random_floats(size_t(N_EMBD) * 2, 7003), store.get());
    EXPECT_EQ(store->unserved_report(), "");
    EXPECT_FALSE(expert_read_error().has_value());
}
