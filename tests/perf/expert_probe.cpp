// expert_probe.cpp — which experts a MoE model uses, and what stopping the GPU
// once per layer costs. Step 1 of docs/plan-expert-streaming.md (measurement
// only; nothing in src/ changes). Needs the GGUF.
//
//   expert-probe layout <gguf shard>                 per-layer expert tensors: type, offset, bytes
//   expert-probe check  <model> <session.txt>        is the captured routing what the pass used?
//   expert-probe record <model> <session.txt> <out>  run the session, store tokens + routing
//   expert-probe stops  <model> <session.txt>        decode ms/token with 0 and 1 GPU stop per layer
//
// Session file: blocks "=== USER max=<n> think=<0|1>" followed by the user text.
// Each block is one turn: the turn is prefilled in chunks (routing captured), then
// up to <n> tokens are decoded greedily one at a time (routing captured).
//
// Record format (little endian): "QXR1", i32 n_layers, i32 top_k, i32 n_experts,
// i32 n_tokens, then n_tokens x {i32 token, i32 graph id, i32 kind(0 prefill,
// 1 decode), i32 turn}, then per layer i32 il + n_tokens x top_k u16 expert ids.

#include "engine/decode_graph_cache.h"
#include "engine/model.h"
#include "engine/readout.h"
#include "engine/worst_case_reserve.h"
#include "layers/routing_trace.h"
#include "loader/tokenizer.h"
#include "models/model_registry.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <atomic>
#include <condition_variable>
#include <dlfcn.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;
namespace ro = qinf::engine::readout;

static const uint32_t kCtx = std::getenv("EP_CTX") ? (uint32_t)std::atoi(std::getenv("EP_CTX")) : 32768;
static constexpr size_t kChunk = 2048;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static int32_t argmax(const std::vector<float>& l) {
    return static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin());
}

struct Turn { std::string text; int max_new = 400; bool think = false; };

static std::vector<Turn> read_session(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("expert-probe: slot 'session': expected a readable file, actual " + path);
    std::vector<Turn> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("=== USER", 0) == 0) {
            Turn t;
            const size_t m = line.find("max="), k = line.find("think=");
            if (m != std::string::npos) t.max_new = std::stoi(line.substr(m + 4));
            if (k != std::string::npos) t.think = line[k + 6] == '1';
            out.push_back(t);
        } else if (!out.empty()) {
            out.back().text += line + "\n";
        }
    }
    if (out.empty()) throw std::runtime_error("expert-probe: slot 'session': expected at least one === USER block, actual none");
    return out;
}

struct Engine {
    Model model;
    std::unique_ptr<ForwardPassBase> fp;
    ggml_backend_sched_t sched = nullptr;
    Tokenizer* tok = nullptr;
    bool qwen = true;

    void load(const std::string& path) {
        register_builtin_models();
        model.load_metadata(path);
        model.load_tensors();
        sched = model.get_scheduler();
        tok = model.get_tokenizer();
        fp = create_forward_pass(model, &model.get_metadata(), kCtx, 1);
        qwen = model.get_metadata().architecture.rfind("gemma", 0) != 0;
        qinf::engine::reserve_worst_case(*fp, sched, 1, kCtx);
        fp->clear_slot(0);
    }
    Tokens turn_tokens(const Turn& t, bool first) const {
        std::string s;
        if (qwen) {
            if (first) s += std::string("<|im_start|>system\nReasoning effort is set to ") + (t.think ? "high" : "off") + ".<|im_end|>\n";
            else       s += "\n";
            s += "<|im_start|>user\n" + t.text + "<|im_end|>\n<|im_start|>assistant\n" + (t.think ? "<think>" : "<think></think>");
        } else {
            if (first) s += "<bos>"; else s += "\n";
            s += "<|turn>user\n" + t.text + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
        }
        return tok->encode(s);
    }
    int32_t end_token() const { return tok->get_special_token_id(qwen ? "<|im_end|>" : "<turn|>"); }

    // Prefill in chunks, as the engine does; logits of the last position.
    std::vector<float> prefill(const Tokens& ids, int pos, RoutingTrace* cap, const RoutingTrace* rep) {
        std::vector<float> logits;
        for (size_t off = 0; off < ids.size(); off += kChunk) {
            const size_t end = std::min(ids.size(), off + kChunk);
            ro::Spec spec;
            spec.logits = end == ids.size();
            spec.capture = cap;
            spec.replay = rep;
            logits = ro::prefill(*fp, sched, 0, pos + static_cast<int>(off),
                                 Tokens(ids.begin() + off, ids.begin() + end), spec).logits;
        }
        return logits;
    }
    std::vector<float> decode(int32_t token, int pos, RoutingTrace* cap, const RoutingTrace* rep) {
        ro::Spec spec;
        spec.logits = true;
        spec.capture = cap;
        spec.replay = rep;
        return ro::decode(*fp, sched, 0, pos, token, spec).logits;
    }
};

// ── layout ──────────────────────────────────────────────────────────────────
static int layout(const std::string& path) {
    gguf_init_params ip{/*no_alloc=*/true, /*ctx=*/nullptr};
    ggml_context* ctx = nullptr;
    ip.ctx = &ctx;
    gguf_context* g = gguf_init_from_file(path.c_str(), ip);
    if (!g) throw std::runtime_error("expert-probe: slot 'gguf': expected a readable GGUF, actual " + path);
    const size_t base = gguf_get_data_offset(g);
    size_t exps = 0, other = 0;
    printf("name\ttype\toffset\tbytes\tn_experts\tbytes_per_expert\n");
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const std::string n = gguf_get_tensor_name(g, i);
        ggml_tensor* t = ggml_get_tensor(ctx, n.c_str());
        if (n.find("_exps.") == std::string::npos) { other += ggml_nbytes(t); continue; }
        exps += ggml_nbytes(t);
        printf("%s\t%s\t%zu\t%zu\t%lld\t%zu\n", n.c_str(), ggml_type_name(t->type),
               base + gguf_get_tensor_offset(g, i), ggml_nbytes(t), (long long)t->ne[2], t->nb[2]);
    }
    fprintf(stderr, "experts %.3f GB, other %.3f GB\n", exps / 1e9, other / 1e9);
    return 0;
}

// ── check ───────────────────────────────────────────────────────────────────
// Replaying the captured choice must give the same logits bit for bit, and
// replaying a different choice must not. A wrong capture fails the first; a
// replay that is ignored fails the second.
static double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double)std::abs(a[i] - b[i]));
    return m;
}
static int check(Engine& e, const std::string& session) {
    Tokens ids = e.turn_tokens(read_session(session)[0], true);
    if (ids.size() > 700) ids.resize(700);
    const int n_dec = 12;
    struct Out { std::vector<float> pre; std::vector<std::vector<float>> dec; Tokens toks; };
    auto run = [&](RoutingTrace* cap, const RoutingTrace* rep, const Tokens* force) {
        e.fp->clear_slot(0);
        Out o;
        o.pre = e.prefill(ids, 0, cap, rep);
        int32_t t = argmax(o.pre);
        for (int i = 0; i < n_dec; ++i) {
            if (force) t = (*force)[i];
            o.toks.push_back(t);
            o.dec.push_back(e.decode(t, (int)ids.size() + i, cap, rep));
            t = argmax(o.dec.back());
        }
        return o;
    };
    Out plain = run(nullptr, nullptr, nullptr);
    Out plain2 = run(nullptr, nullptr, &plain.toks);
    RoutingTrace trace;
    Out cap = run(&trace, nullptr, &plain.toks);
    Out rep = run(nullptr, &trace, &plain.toks);
    // Control: one expert of one decode row of one middle layer swapped for an unused one.
    RoutingTrace bad = trace;
    const size_t p = ids.size() + 3;
    auto layer = std::next(trace.by_layer().begin(), trace.by_layer().size() / 2)->first;
    std::vector<int32_t> row(trace.at(layer, p), trace.at(layer, p) + trace.top_k());
    int32_t other = 0;
    while (std::find(row.begin(), row.end(), other) != row.end()) ++other;
    row[0] = other;
    bad.write(layer, p, row.data(), trace.top_k());
    Out ctl = run(nullptr, &bad, &plain.toks);

    auto show = [&](const char* name, const Out& o) {
        double d = 0;
        for (int i = 0; i < n_dec; ++i) d = std::max(d, max_diff(plain.dec[i], o.dec[i]));
        printf("%-34s prefill max|d| %.3e   decode max|d| %.3e\n", name, max_diff(plain.pre, o.pre), d);
    };
    size_t n_bad = 0;
    for (const auto& kv : trace.by_layer())
        for (size_t q = 0; q < trace.n_positions(kv.first); ++q) {
            const int32_t* r = trace.at(kv.first, q);
            n_bad += std::set<int32_t>(r, r + trace.top_k()).size() != (size_t)trace.top_k();
        }
    printf("layers %zu top_k %d positions %zu (expected %zu), rows with a repeated expert %zu\n", trace.n_layers(),
           trace.top_k(), trace.n_positions(trace.by_layer().begin()->first), ids.size() + n_dec, n_bad);
    show("same run again", plain2);
    show("while capturing", cap);
    show("replaying the capture", rep);
    show("replaying with 1 expert changed", ctl);
    return 0;
}

// ── record ──────────────────────────────────────────────────────────────────
static int record(Engine& e, const std::string& session, const std::string& out) {
    const std::vector<Turn> turns = read_session(session);
    const int32_t end = e.end_token();
    RoutingTrace trace;
    struct Row { int32_t tok, graph, kind, turn; };
    std::vector<Row> rows;
    int graph = 0;
    for (size_t ti = 0; ti < turns.size(); ++ti) {
        const Tokens ids = e.turn_tokens(turns[ti], ti == 0);
        if (rows.size() + ids.size() + turns[ti].max_new + 8 > kCtx) {
            fprintf(stderr, "turn %zu: %zu + %zu tokens does not fit %u, stopping\n", ti, rows.size(), ids.size(), kCtx);
            break;
        }
        const size_t p0 = rows.size();
        auto t0 = Clock::now();
        std::vector<float> logits = e.prefill(ids, (int)p0, &trace, nullptr);
        const double pre_ms = ms_since(t0);
        for (size_t i = 0; i < ids.size(); ++i) rows.push_back({ids[i], graph + (int)(i / kChunk), 0, (int)ti});
        graph += (int)((ids.size() + kChunk - 1) / kChunk);
        t0 = Clock::now();
        int n = 0;
        std::string text;
        for (; n < turns[ti].max_new; ++n) {
            const int32_t t = argmax(logits);
            logits = e.decode(t, (int)rows.size(), &trace, nullptr);
            rows.push_back({t, graph++, 1, (int)ti});
            if (t == end) { ++n; break; }
            text += e.tok->decode(t);
        }
        const double dec_ms = ms_since(t0);
        fprintf(stderr, "turn %zu: prefill %zu tokens %.0f tok/s, decoded %d at %.1f tok/s (capturing)\n", ti, ids.size(),
                ids.size() * 1e3 / pre_ms, n, n * 1e3 / dec_ms);
        std::ofstream(out + ".turn" + std::to_string(ti) + ".txt") << text;
    }
    FILE* f = fopen(out.c_str(), "wb");
    if (!f) throw std::runtime_error("expert-probe: slot 'out': expected a writable path, actual " + out);
    const int32_t h[4] = {(int32_t)trace.n_layers(), trace.top_k(), (int32_t)e.model.get_metadata().raw_kv.get_uint32(
                              e.model.get_metadata().architecture + ".expert_count"), (int32_t)rows.size()};
    fwrite("QXR1", 1, 4, f);
    fwrite(h, 4, 4, f);
    fwrite(rows.data(), sizeof(Row), rows.size(), f);
    for (const auto& kv : trace.by_layer()) {
        const int32_t il = kv.first;
        if (trace.n_positions(il) != rows.size())
            throw std::runtime_error("expert-probe: layer " + std::to_string(il) + ": expected " + std::to_string(rows.size()) +
                                     " captured positions, actual " + std::to_string(trace.n_positions(il)));
        std::vector<uint16_t> r(kv.second.begin(), kv.second.end());
        fwrite(&il, 4, 1, f);
        fwrite(r.data(), 2, r.size(), f);
    }
    fclose(f);
    fprintf(stderr, "wrote %s: %zu tokens, %zu layers\n", out.c_str(), rows.size(), trace.n_layers());
    return 0;
}

// ── stops ───────────────────────────────────────────────────────────────────
// The scheduler's per-node callback ends the GPU work after a chosen node, waits,
// and calls back. Asking for moe_idx.<il> is exactly "stop once per layer so the
// CPU can see which experts are needed".
// The event arms need the ggml prototype (shared event in ggml-metal-context.m); found by
// name, so the probe also links against the unpatched library.
struct Proto {
    int* mode = (int*)dlsym(RTLD_DEFAULT, "g_qinf_ev_mode");
    int* block = (int*)dlsym(RTLD_DEFAULT, "g_qinf_ev_block");
    void (**hook)(ggml_tensor*, void*) = (void (**)(ggml_tensor*, void*))dlsym(RTLD_DEFAULT, "g_qinf_ev_hook");
    void** ud = (void**)dlsym(RTLD_DEFAULT, "g_qinf_ev_ud");
    bool ok() const { return mode && block && hook && ud; }
};
struct HookCtx { int stops = 0; double delay_us = 0; volatile int64_t sink = 0; };
static void ev_hook(ggml_tensor* t, void* ud) {
    auto* h = static_cast<HookCtx*>(ud);
    ++h->stops;
    h->sink = h->sink + static_cast<const int32_t*>(t->data)[0];
    if (h->delay_us > 0) { const auto t0 = Clock::now(); while (ms_since(t0) * 1e3 < h->delay_us) {} }
}
static bool on_node_hook(ggml_tensor* t, bool ask, void* ud) {
    if (strncmp(t->name, "moe_idx.", 8) != 0) return false;
    if (!ask) ev_hook(t, ud);
    return true;
}
static int stops(Engine& e, const std::string& session) {
    Tokens ids = e.turn_tokens(read_session(session)[0], true);
    if (ids.size() > 1500) ids.resize(1500);
    Proto proto;
    enable_persistent_decode(e.fp.get());
    DecodeGraphCache cache(e.model, e.fp.get());
    qinf::engine::reserve_decode_headroom(*e.fp, cache.scheduler(), 1, kCtx);
    cache.invalidate();
    // kind: 0 none, 1 scheduler callback, 3 event (the GPU waits before the experts), 4 late commit
    struct Arm { const char* name; int kind; bool block; double delay; std::vector<double> ms; int stops = 0, steps = 0; };
    std::vector<Arm> arms = {{"no stops", 0, false, 0, {}}, {"callback: queue drained per layer", 1, false, 0, {}}};
    if (proto.ok())
        for (int us : {0, 50, 100, 200, 300, 500}) {
            static std::vector<std::string> keep;
            keep.reserve(64);
            for (int k : {3, 4}) { keep.push_back(std::string(k == 3 ? "event" : "late commit") + " +" + std::to_string(us) + "us work"); arms.push_back({keep.back().c_str(), k, false, (double)us, {}}); }
        }
    arms.push_back({"callback +300us work", 1, false, 300, {}});
    HookCtx hc;
    auto arm_on = [&](const Arm& a) {
        hc.delay_us = a.delay;
        ggml_backend_sched_set_eval_callback(cache.scheduler(), a.kind == 1 ? on_node_hook : nullptr, &hc);
        if (proto.ok()) { *proto.hook = ev_hook; *proto.ud = &hc; *proto.block = a.block; *proto.mode = a.kind >= 2 ? a.kind - 1 : 0; }
    };
    const Arm off{"", 0, false, 0, {}};
    auto step = [&](int32_t t, int pos) {
        ggml_cgraph* gf = cache.step({t}, {0}, {pos});
        e.fp->advance_cache(1, 0);
        return e.fp->get_output_logits(gf);
    };
    // Same tokens through every arm from the same start: are the logits the same bits?
    Tokens forced;
    std::vector<std::vector<float>> ref;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        arm_on(off);
        e.fp->clear_slot(0);
        std::vector<float> logits = e.prefill(ids, 0, nullptr, nullptr);
        arm_on(arms[ai]);
        double worst = 0;
        for (int i = 0; i < 24; ++i) {
            if (ai == 0) forced.push_back(argmax(logits));
            logits = step(forced[i], (int)ids.size() + i);
            if (ai == 0) ref.push_back(logits); else worst = std::max(worst, max_diff(ref[i], logits));
        }
        if (ai) printf("bits  %-42s max|d| vs no stops %.3e\n", arms[ai].name, worst);
    }
    arm_on(off);
    e.fp->clear_slot(0);
    std::vector<float> logits = e.prefill(ids, 0, nullptr, nullptr);
    int32_t t = argmax(logits);
    int pos = (int)ids.size();
    const int kBlock = 24, kWarm = 4, kRounds = 9;
    for (int r = 0; r < kRounds; ++r)
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            Arm& a = arms[(ai + r) % arms.size()];
            arm_on(a);
            hc.stops = 0;
            for (int i = 0; i < kBlock; ++i) {
                const auto t0 = Clock::now();
                logits = step(t, pos++);
                if (i >= kWarm) a.ms.push_back(ms_since(t0));
                t = argmax(logits);
                ++a.steps;
            }
            a.stops += hc.stops;
        }
    arm_on(off);
    std::sort(arms[0].ms.begin(), arms[0].ms.end());
    const double base = arms[0].ms[arms[0].ms.size() / 2];
    for (Arm& a : arms) {
        std::sort(a.ms.begin(), a.ms.end());
        const double m = a.ms[a.ms.size() / 2], n = std::max(1.0, (double)a.stops / a.steps);
        printf("time  %-42s median %.2f ms  p10 %.2f  p90 %.2f  (%.1f tok/s)  stops/step %.1f  added per stop %.0f us\n", a.name, m,
               a.ms[a.ms.size() / 10], a.ms[a.ms.size() * 9 / 10], 1e3 / m, (double)a.stops / a.steps, a.stops ? (m - base) * 1e3 / n : 0.0);
    }
    return 0;
}

// ── live ────────────────────────────────────────────────────────────────────
// Decode with the weights resident, but do the bookkeeping of an expert cache in the
// hook and really read every missing expert from the SSD before the GPU goes on. The
// reads come from another file of the same size (the model's own pages may sit in the
// page cache after loading) and land in a scratch area, so this is the time a cache of
// S slots would take, not its memory.
struct Job { off_t off; size_t n; char* dst; };
class ReadPool {
public:
    ReadPool(int n, const std::string& path) {
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("expert-probe: slot 'read file': expected readable, actual " + path);
        fcntl(fd_, F_NOCACHE, 1);
        fcntl(fd_, F_RDAHEAD, 0);
        size_ = (size_t)lseek(fd_, 0, SEEK_END);
        for (int i = 0; i < n; ++i) th_.emplace_back([this] {
            uint64_t seen = 0;
            for (;;) {
                { std::unique_lock<std::mutex> l(m_); cv_.wait(l, [&] { return stop_ || gen_ != seen; }); if (stop_) return; seen = gen_; }
                for (;;) {
                    Job j;
                    { std::lock_guard<std::mutex> l(m_); if (next_ >= jobs_.size()) break; j = jobs_[next_++]; }
                    size_t got = 0;
                    while (got < j.n) { const ssize_t r = pread(fd_, j.dst + got, j.n - got, j.off + (off_t)got); if (r <= 0) { bad_ = true; break; } got += (size_t)r; }
                    left_.fetch_sub(1);
                }
            }
        });
    }
    ~ReadPool() { { std::lock_guard<std::mutex> l(m_); stop_ = true; } cv_.notify_all(); for (auto& t : th_) t.join(); close(fd_); }
    void start(std::vector<Job> j) { { std::lock_guard<std::mutex> l(m_); left_ = (int)j.size(); jobs_ = std::move(j); next_ = 0; ++gen_; } cv_.notify_all(); }
    void wait() { while (left_.load() > 0) std::this_thread::yield(); if (bad_) { fprintf(stderr, "expert-probe: read failed\n"); std::abort(); } }
    size_t size() const { return size_; }
private:
    std::vector<std::thread> th_; std::mutex m_; std::condition_variable cv_; std::vector<Job> jobs_;
    size_t next_ = 0; std::atomic<int> left_{0}; uint64_t gen_ = 0; bool stop_ = false; std::atomic<bool> bad_{false}; int fd_ = -1; size_t size_ = 0;
};
static constexpr size_t kGate = 557056, kDown = 589824, kExpert = 2 * kGate + kDown, kPage = 16384;
struct Live {
    ReadPool* io = nullptr; char* scratch = nullptr; std::mt19937_64 rng{11};
    int slots = 0, E = 0; std::vector<std::vector<uint64_t>> last; std::vector<int> used; uint64_t clock = 1;
    long misses = 0, miss_layers = 0; double wait_ms = 0;
    void reset(int s, int layers, int e) { slots = s; E = e; last.assign(layers, std::vector<uint64_t>(e, 0)); used.assign(layers, 0); clock = 1; misses = miss_layers = 0; wait_ms = 0; }
    off_t place(size_t n) { const size_t lo = 1ull << 30; return (off_t)((lo + rng() % (io->size() - lo - n - kPage)) / 32 * 32); }
    // last[l][e] = 0: not cached; else the step of its last use (LRU).
    int touch(int l, const int32_t* ids, int k) {
        int miss = 0; ++clock;
        auto& a = last[l];
        for (int i = 0; i < k; ++i) { if (!a[ids[i]]) { ++miss; ++used[l]; } a[ids[i]] = clock; }
        while (used[l] > slots) { int v = -1; for (int e = 0; e < E; ++e) if (a[e] && a[e] != clock && (v < 0 || a[e] < a[v])) v = e; a[v] = 0; --used[l]; }
        return miss;
    }
};
static void live_hook(ggml_tensor* t, void* ud) {
    auto* L = static_cast<Live*>(ud);
    const int m = L->touch(atoi(t->name + 8), static_cast<const int32_t*>(t->data), (int)t->ne[0]);
    if (!m) return;
    const auto t0 = Clock::now();
    std::vector<Job> j;
    for (int i = 0; i < m; ++i) { char* q = L->scratch + (size_t)i * (kExpert + 4 * kPage) + 32; for (size_t n : {kGate, kGate, kDown}) { j.push_back({L->place(n), n, q}); q += n + 32; } }
    L->io->start(std::move(j)); L->io->wait();
    L->misses += m; ++L->miss_layers; L->wait_ms += ms_since(t0);
}
static bool on_node_live(ggml_tensor* t, bool ask, void* ud) {
    if (strncmp(t->name, "moe_idx.", 8) != 0) return false;
    if (!ask) live_hook(t, ud);
    return true;
}
static int live(Engine& e, const std::string& session, const std::string& file) {
    Proto proto;
    if (!proto.ok()) throw std::runtime_error("expert-probe live: expected the ggml prototype library, actual the plain one");
    ReadPool io(16, file);
    Live L; L.io = &io;
    if (posix_memalign((void**)&L.scratch, kPage, 64ull << 20)) throw std::runtime_error("expert-probe: scratch");
    memset(L.scratch, 1, 64ull << 20);
    const Tokens ids = e.turn_tokens(read_session(session)[0], true);
    const int N = 160, n_exp = 256;
    enable_persistent_decode(e.fp.get());
    DecodeGraphCache cache(e.model, e.fp.get());
    qinf::engine::reserve_decode_headroom(*e.fp, cache.scheduler(), 1, kCtx);
    cache.invalidate();
    e.fp->clear_slot(0);
    RoutingTrace prompt;
    std::vector<float> lg = e.prefill(ids, 0, &prompt, nullptr);
    auto arm_on = [&](int kind) {
        ggml_backend_sched_set_eval_callback(cache.scheduler(), kind == 1 ? on_node_live : nullptr, &L);
        *proto.hook = live_hook; *proto.ud = &L; *proto.block = 0; *proto.mode = kind >= 2 ? kind : 0;
    };
    const char* names[] = {"none", "callback", "event", "late commit"};
    Tokens forced; std::vector<std::vector<float>> ref;
    std::map<std::pair<int, int>, std::vector<double>> times; std::map<std::pair<int, int>, std::string> info;
    auto run = [&](int kind, int slots, bool first) {
        arm_on(0);
        e.fp->clear_slot(0);
        std::vector<float> l = e.prefill(ids, 0, nullptr, nullptr);
        L.reset(slots, 40, n_exp);
        for (size_t p = ids.size() > 2048 ? ids.size() - 2048 : 0; p < ids.size(); ++p) for (int il = 0; il < 40; ++il) L.touch(il, prompt.at(il, p), 8);
        arm_on(kind);
        double worst = 0, sum = 0;
        for (int i = 0; i < N; ++i) {
            if (first) forced.push_back(argmax(l));
            const auto t0 = Clock::now();
            ggml_cgraph* gf = cache.step({forced[i]}, {0}, {(int)ids.size() + i});
            e.fp->advance_cache(1, 0);
            l = e.fp->get_output_logits(gf);
            if (i >= 8) { sum += ms_since(t0); }
            if (first) ref.push_back(l); else worst = std::max(worst, max_diff(ref[i], l));
        }
        arm_on(0);
        times[{kind, slots}].push_back(sum / (N - 8));
        char b[160]; snprintf(b, sizeof b, "misses/token %.1f  layers with a miss %.1f  read wait %.2f ms/token  max|d| %.1e", (double)L.misses / N, (double)L.miss_layers / N, L.wait_ms / N, worst);
        info[{kind, slots}] = b;
    };
    run(0, 256, true);
    std::vector<std::pair<int, int>> plan;
    for (int s : {51, 77, 102, 128, 170, 218, 256}) for (int k : {1, 2, 3}) plan.push_back({k, s});
    for (int r = 0; r < 3; ++r) {
        run(0, 256, false);
        for (size_t i = 0; i < plan.size(); ++i) { auto a = plan[r % 2 ? plan.size() - 1 - i : i]; run(a.first, a.second, false); }
        run(0, 256, false);
    }
    for (auto& kv : times) {
        auto v = kv.second; std::sort(v.begin(), v.end());
        printf("live  %-11s slots %3d  %.2f ms/token [%.2f..%.2f]  %.1f tok/s  %s\n", names[kv.first.first], kv.first.second, v[v.size() / 2], v.front(), v.back(), 1e3 / v[v.size() / 2], info[kv.first].c_str());
    }
    free(L.scratch);
    return 0;
}

// ── prefill ─────────────────────────────────────────────────────────────────
// Real prefill chunks while every layer's whole expert set is read from the SSD.
// Two buffers: layer l+1 loads while layer l computes. One buffer: load, then compute.
struct PreCtx { int kind = 0; ReadPool* io = nullptr; char* buf[2] = {}; std::mt19937_64 rng{5}; double wait_ms = 0; int nbuf = 2; };
static void load_layer(PreCtx* c, int b) {
    std::vector<Job> j;
    const size_t piece = 4ull << 20;
    size_t at = 0;
    // Three tensors, each contiguous in the file. Page aligned: a large unaligned read
    // leaves its pages in the page cache, and a later read of them would time RAM.
    for (size_t span : {256 * kGate, 256 * kGate, 256 * kDown}) {
        const size_t lo = 1ull << 30;
        const off_t o = (off_t)((lo + c->rng() % (c->io->size() - lo - span - kPage)) / kPage * kPage);
        for (size_t p = 0; p < span; p += piece) j.push_back({o + (off_t)p, std::min(piece, span - p), c->buf[b] + at + p});
        at += span;
    }
    c->io->start(std::move(j));
}
static bool on_node_pre(ggml_tensor* t, bool ask, void* ud) {
    if (strncmp(t->name, "moe_idx.", 8) != 0) return false;
    if (ask) return true;
    auto* c = static_cast<PreCtx*>(ud);
    if (c->kind == 1) return true;                       // stop only
    const int il = atoi(t->name + 8);
    const auto t0 = Clock::now();
    if (c->kind == 3 || il == 0) load_layer(c, 0);       // one buffer, or the first layer of a chunk
    c->io->wait();
    c->wait_ms += ms_since(t0);
    if (c->kind == 2 && il + 1 < 40) load_layer(c, (il + 1) % 2);
    return true;
}
static int prefill_live(Engine& e, const std::string& session, const std::string& file) {
    Tokens ids = e.turn_tokens(read_session(session)[0], true);
    if (ids.size() < 4096) throw std::runtime_error("expert-probe prefill: expected a prompt of 4096 tokens or more, actual " + std::to_string(ids.size()));
    ids.resize(4096);
    for (int threads : {8, 16}) {
        ReadPool io(threads, file);
        PreCtx c; c.io = &io;
        for (char*& b : c.buf) { if (posix_memalign((void**)&b, kPage, 256 * kExpert + kPage)) return 1; memset(b, 1, 256 * kExpert); }
        const char* nm[] = {"resident", "resident, 1 stop per layer", "streamed, 2 buffers", "streamed, 1 buffer"};
        std::vector<double> t[4]; std::vector<float> ref; double wait[4] = {}, worst = 0;
        for (int r = 0; r < 3; ++r) for (int q = 0; q < 4; ++q) {
            const int k = (q + r) % 4;
            e.fp->clear_slot(0);
            c.kind = k; c.wait_ms = 0;
            ggml_backend_sched_set_eval_callback(e.sched, k ? on_node_pre : nullptr, &c);
            const auto t0 = Clock::now();
            const std::vector<float> l = e.prefill(ids, 0, nullptr, nullptr);
            t[k].push_back(ms_since(t0)); wait[k] = c.wait_ms;
            ggml_backend_sched_set_eval_callback(e.sched, nullptr, nullptr);
            if (ref.empty()) ref = l; else worst = std::max(worst, max_diff(ref, l));
        }
        for (int k = 0; k < 4; ++k) { std::sort(t[k].begin(), t[k].end()); printf("prefill %2d threads  %-28s %.0f ms [%.0f..%.0f] for 4096 tokens  %.0f tok/s  waited for reads %.0f ms\n", threads, nm[k], t[k][1], t[k][0], t[k][2], 4096e3 / t[k][1], wait[k]); }
        printf("prefill max|d| between arms %.1e\n", worst);
        for (char* b : c.buf) free(b);
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "layout" && argc == 3) return layout(argv[2]);
        if (argc < 4) { fprintf(stderr, "usage: expert-probe layout|check|record|stops ...\n"); return 2; }
        Engine e;
        e.load(argv[2]);
        if (mode == "check") return check(e, argv[3]);
        if (mode == "stops") return stops(e, argv[3]);
        if (mode == "live" && argc == 5) return live(e, argv[3], argv[4]);
        if (mode == "prefill" && argc == 5) return prefill_live(e, argv[3], argv[4]);
        if (mode == "record" && argc >= 5) {
            for (int i = 3; i + 1 < argc; i += 2) { e.fp->clear_slot(0); record(e, argv[i], argv[i + 1]); }
            return 0;
        }
        fprintf(stderr, "expert-probe: unknown mode %s\n", mode.c_str());
        return 2;
    } catch (const std::exception& ex) {
        fprintf(stderr, "expert-probe: %s\n", ex.what());
        return 1;
    }
}
