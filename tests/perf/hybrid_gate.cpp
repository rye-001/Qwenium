// hybrid_gate.cpp — --speculative dflash (copy first, drafter when copy is poor)
// against copy alone, run as the server runs them: copy_step, the persistent
// decode graph for plain steps, the worst-case reserve. Needs the GGUFs.
//
// Prints and stores counts and times only, never a token id or a text. The
// conversation store is read with open(O_RDONLY) and never written.
//
//   hybrid-gate chains <target> <drafter>
//       chain count and lengths
//   hybrid-gate run <target> <drafter> <out.jsonl> <arm>...
//       arms: copy | h<theta> (hybrid) | calib<theta> (hybrid that always drafts
//       7 and records, for the acceptance table)
//       Summarize the jsonl with tests/perf/hybrid_gate_sum.py.
//
// Env: HG_SETS (subset of "ABC"), HG_PROMPTS_A, HG_PROMPTS_B (blocks
// "=== name|think|temp"; temp = 1 blocks only), HG_STORE (store folder),
// HG_PICK (set C as chain lengths, comma-separated), HG_SEEDS ("1,2"),
// HG_MAX (600), HG_COST (drafter pass in plain steps), HG_TABLE (file of
// 3 × 7 acceptance values; default: the built-in table), HG_CALIB (output).

#include "engine/decode_graph_cache.h"
#include "engine/model.h"
#include "engine/worst_case_reserve.h"
#include "loader/tokenizer.h"
#include "models/dflash2_drafter.h"
#include "models/model_registry.h"
#include "models/qwen4.h"
#include "sampling/draft_config.h"
#include "sampling/hybrid_draft.h"
#include "sampling/sampling.h"
#include "sampling/speculative.h"
#include "state/deltanet_state.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;
namespace dv = qinf::draft_value;

static constexpr uint32_t kCtx = 32768;
// The part of the prompt fed again before every run, from a checkpoint: more
// than the feature ring holds, so every arm and seed starts from the same state.
static constexpr size_t kTail = 2560;

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static std::string env(const char* k, const char* d) { const char* v = std::getenv(k); return v ? v : d; }
static std::vector<double> numbers(const std::string& s) {
    std::vector<double> r;
    std::stringstream ss(s);
    std::string a;
    while (std::getline(ss, a, ',')) r.push_back(std::stod(a));
    return r;
}

// ── Prompts ─────────────────────────────────────────────────────────────────
struct Prompt { std::string set, name; Tokens ids; };

static void read_prompts(Tokenizer& tok, const std::string& set, const std::string& path, std::vector<Prompt>& out) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("hybrid-gate: parameter 'prompts' expected a readable file, actual " + path);
    struct Raw { std::string name, body; bool think; double temp; };
    std::vector<Raw> raw;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("=== ", 0) == 0) {
            std::stringstream ss(line.substr(4));
            std::string a, b, c;
            std::getline(ss, a, '|'); std::getline(ss, b, '|'); std::getline(ss, c, '|');
            raw.push_back({a, "", std::stoi(b) != 0, std::stod(c)});
        } else if (!raw.empty()) {
            raw.back().body += line + "\n";
        }
    }
    for (const Raw& r : raw) {
        if (r.temp != 1.0) continue;
        std::string full = "<|im_start|>user\n" + r.body + "<|im_end|>\n<|im_start|>assistant\n" +
                           (r.think ? "<think>\n" : "<think>\n\n</think>\n\n");
        const size_t tc = full.find("@@PREFILL@@");
        if (tc != std::string::npos) {
            const size_t end_user = full.find("<|im_end|>", tc);
            const std::string tail = full.substr(tc + 11, end_user - tc - 11);
            full = full.substr(0, tc) + full.substr(end_user) + tail;
        }
        out.push_back({set, r.name, tok.encode(full)});
    }
}

// ── Conversation store, strictly read-only ──────────────────────────────────
// Every leaf chain, cut at its last assistant-turn start at <= 28000 tokens.
static bool pread_all(int fd, void* p, size_t n, off_t off) { return ::pread(fd, p, n, off) == static_cast<ssize_t>(n); }

static std::vector<Tokens> read_chains(Tokenizer& tok, const std::string& dir) {
    struct Node { uint64_t end, phash, pend, begin, bytes, off; std::string path; time_t mtime; };
    std::map<std::pair<uint64_t, uint64_t>, Node> nodes;
    DIR* d = ::opendir(dir.c_str());
    if (!d) throw std::runtime_error("hybrid-gate: store folder expected readable, actual " + dir);
    while (dirent* de = ::readdir(d)) {
        const std::string name = de->d_name;
        if (name.size() < 5 || name.substr(name.size() - 5) != ".node") continue;
        Node n;
        n.path = dir + "/" + name;
        const int fd = ::open(n.path.c_str(), O_RDONLY);
        if (fd < 0) continue;
        uint32_t lead[2];
        std::vector<uint8_t> raw;
        struct stat st{};
        if (pread_all(fd, lead, 8, 0) && lead[1] >= 88 && lead[1] <= 4096) {
            raw.resize(lead[1]);
            if (pread_all(fd, raw.data(), raw.size(), 8) && ::fstat(fd, &st) == 0) {
                uint64_t v[11];
                std::memcpy(v, raw.data() + raw.size() - 88, 88);
                n.end = v[1]; n.phash = v[2]; n.pend = v[3]; n.begin = v[4]; n.bytes = v[5];
                n.off = 8 + raw.size() + 8;
                n.mtime = st.st_mtime;
                if (n.begin < n.end && n.bytes == (n.end - n.begin) * 4) nodes[{v[0], n.end}] = n;
            }
        }
        ::close(fd);
    }
    ::closedir(d);

    std::map<std::pair<uint64_t, uint64_t>, int> children;
    for (auto& [k, n] : nodes)
        if (n.pend) children[{n.phash, n.pend}]++;
    const Tokens head = tok.encode("<|im_start|>assistant\n");
    const Tokens think = tok.encode("<think>\n");
    std::vector<Tokens> out;
    for (auto& [k, leaf] : nodes) {
        if (children.count(k)) continue;
        std::vector<const Node*> path{&leaf};
        bool ok = true;
        while (path.back()->pend) {
            auto it = nodes.find({path.back()->phash, path.back()->pend});
            if (it == nodes.end()) { ok = false; break; }
            path.push_back(&it->second);
        }
        if (!ok) continue;
        Tokens t(leaf.end);
        for (const Node* n : path) {
            const int fd = ::open(n->path.c_str(), O_RDONLY);
            if (fd < 0 || n->end > t.size() || !pread_all(fd, t.data() + n->begin, n->bytes, n->off)) ok = false;
            if (fd >= 0) ::close(fd);
        }
        if (!ok) continue;
        size_t cut = 0;
        for (size_t i = 0; i + head.size() <= t.size(); ++i) {
            if (!std::equal(head.begin(), head.end(), t.begin() + i)) continue;
            size_t end = i + head.size();
            if (end + think.size() <= t.size() && std::equal(think.begin(), think.end(), t.begin() + end))
                end += think.size();
            if (end <= 28000) cut = end;
        }
        if (cut < 8000) continue;
        t.resize(cut);
        out.push_back(std::move(t));
    }
    return out;
}

// ── Engine: one pass with the taps off (copy) and one with them on ──────────
struct Lane {
    std::unique_ptr<ForwardPassBase> base;
    Qwen4ForwardPass* fp = nullptr;
    std::unique_ptr<DecodeGraphCache> cache;
};

struct Engine {
    Model model;
    std::unique_ptr<Dflash2Drafter> drafter;
    Lane off, on;
    ggml_backend_sched_t sched = nullptr;

    void load(const std::string& target, const std::string& draft) {
        register_builtin_models();
        model.load_metadata(target);
        model.load_tensors();
        drafter = std::make_unique<Dflash2Drafter>(draft, model, 1);
        sched = model.get_scheduler();
        for (Lane* l : {&on, &off}) {
            l->base = create_forward_pass(model, &model.get_metadata(), kCtx, 1);
            l->fp = dynamic_cast<Qwen4ForwardPass*>(l->base.get());
            if (!l->fp) throw std::runtime_error("hybrid-gate: target expected qwen4exp");
            // Taps before the reserve: the reserved graphs include their nodes.
            if (l == &on)
                l->fp->enable_feature_taps(drafter->config().tap, drafter->config().target_layers, drafter->ring_rows());
            qinf::engine::reserve_worst_case(*l->fp, sched, 1, kCtx);
            enable_persistent_decode(l->fp);
            l->cache = std::make_unique<DecodeGraphCache>(model, l->fp);
            qinf::engine::reserve_decode_headroom(*l->fp, l->cache->scheduler(), 1, kCtx);
            l->cache->invalidate();
            l->fp->clear_slot(0);
        }
    }
};

// A prompt prepared on one lane: its head fed once and checkpointed, the tail
// fed again before every run.
struct Start {
    Lane* lane = nullptr;
    size_t head = 0;
    std::vector<CheckpointId> ids;

    void prepare(Engine& e, Lane& l, const Tokens& prompt) {
        lane = &l;
        head = prompt.size() > kTail ? prompt.size() - kTail : 0;
        l.fp->clear_slot(0);
        if (head == 0) return;
        l.fp->feed_tokens(Tokens(prompt.begin(), prompt.begin() + head), 0, e.sched, 0);
        for (auto* st : l.fp->recurrent_states()) ids.push_back(st->checkpoint(0));
    }
    std::vector<float> run_up(Engine& e, const Tokens& prompt) {
        if (head == 0) {
            lane->fp->clear_slot(0);
        } else {
            lane->fp->set_cache_pos(static_cast<uint32_t>(head), 0);
            auto st = lane->fp->recurrent_states();
            for (size_t i = 0; i < st.size(); ++i) st[i]->restore(ids[i]);
        }
        std::vector<float> l = lane->fp->run_prefill(Tokens(prompt.begin() + head, prompt.end()),
                                                     static_cast<int>(head), 0, e.sched);
        const size_t V = e.model.get_metadata().vocab_size;
        return std::vector<float>(l.end() - V, l.end());
    }
    void release() {
        if (!lane || ids.empty()) return;
        auto st = lane->fp->recurrent_states();
        for (size_t i = 0; i < st.size(); ++i) st[i]->release(ids[i]);
        ids.clear();
    }
};

// ── Calibration: the hybrid's choice to call the drafter, always 7 guesses ──
struct CalibSource : qinf::IDraftSource {
    std::unique_ptr<qinf::SuffixPathDraft> copy;
    std::function<qinf::DrafterGuess(int32_t)> drafter;
    double theta = 1.3;
    std::vector<float> probs;   // of the last drafter draft; empty = not the drafter

    std::vector<int32_t> propose(const qinf::DraftContext& ctx) override {
        probs.clear();
        auto cv = copy->propose_valued(ctx);
        int len = 0;
        double value = 1.0, expected = 0.0;
        for (size_t j = 0; j < cv.accept.size(); ++j) {
            expected += cv.accept[j];
            const double v = (1.0 + expected) / dv::verify_cost(static_cast<int>(j) + 2);
            if (v > value) { value = v; len = static_cast<int>(j) + 1; }
        }
        if (len > 0 && value >= theta) {
            cv.tokens.resize(len);
            return cv.tokens;
        }
        qinf::DrafterGuess g = drafter(ctx.generated_tokens.back());
        probs = g.probs;
        return g.tokens;
    }
    bool needs_hidden_state() const override { return false; }
};

struct Result {
    long tokens = 0, steps = 0, drafter_calls = 0, drafter_steps = 0, drafter_drafted = 0, drafter_accepted = 0,
         copy_steps = 0, copy_drafted = 0, copy_accepted = 0;
    double total_ms = 0;
    long reg_tokens[3] = {0, 0, 0};
    double reg_ms[3] = {0, 0, 0};
};

struct Calib {
    long n[qinf::DrafterAcceptTable::kDepths][qinf::DrafterAcceptTable::kProbs] = {};
    long hit[qinf::DrafterAcceptTable::kDepths][qinf::DrafterAcceptTable::kProbs] = {};
};

static Result generate(Engine& e, Start& start, const Tokens& prompt, const std::string& arm, uint32_t seed,
                       int max_tokens, const qinf::DrafterAcceptTable& table, double cost, Calib& calib) {
    Lane& lane = *start.lane;
    Qwen4ForwardPass& fp = *lane.fp;
    const ModelMetadata& meta = e.model.get_metadata();
    std::vector<float> first = start.run_up(e, prompt);
    lane.cache->invalidate();

    qinf::SuffixPathConfig cfg = qinf::suffix_path_config_from_flags(
        -1, -1, -1, SIZE_MAX, fp.max_verify_tokens() - 1, meta.stop_token_ids);
    qinf::set_suffix_length(cfg, "", meta.id_to_token);
    const auto markers = cfg.markers;

    const auto guess = [&](int32_t pending) {
        DraftGuess g = e.drafter->draft(0, pending, fp.get_cache_pos(0), *fp.feature_ring());
        return qinf::DrafterGuess{std::move(g.tokens), std::move(g.probs)};
    };
    qinf::HybridDraft* hybrid = nullptr;
    CalibSource* calibrator = nullptr;
    std::unique_ptr<qinf::IDraftSource> source;
    if (arm == "copy") {
        source = std::make_unique<qinf::SuffixPathDraft>(cfg);
    } else if (arm.rfind("calib", 0) == 0) {
        auto c = std::make_unique<CalibSource>();
        c->copy = std::make_unique<qinf::SuffixPathDraft>(cfg);
        c->drafter = guess;
        c->theta = std::stod(arm.substr(5));
        calibrator = c.get();
        source = std::move(c);
    } else if (arm.rfind("h", 0) == 0) {
        qinf::HybridDraftConfig hc;
        hc.theta = std::stod(arm.substr(1));
        hc.drafter_cost = cost;
        hc.table = &table;
        auto h = std::make_unique<qinf::HybridDraft>(
            std::make_unique<qinf::SuffixPathDraft>(cfg),
            [guess](uint32_t, int32_t pending) { return guess(pending); }, hc);
        hybrid = h.get();
        source = std::move(h);
    } else {
        throw std::runtime_error("hybrid-gate: parameter 'arm' expected copy, h<theta> or calib<theta>, actual " + arm);
    }
    qinf::SpeculativeDecoder spec(std::move(source), static_cast<int>(meta.vocab_size));

    qinf::TemperatureSampler sampler(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    sampler.seed(seed);
    const std::vector<std::string> none;
    Result r;
    Tokens gen;
    bool stopped = false;
    const auto sample = [&](std::vector<float>& row) {
        const int32_t id = sampler.sample(row, {}, none);
        sampler.accept_token(id);
        return id;
    };
    const auto emit = [&](int32_t t) {
        gen.push_back(t);
        const auto& v = meta.stop_token_ids;
        stopped = std::find(v.begin(), v.end(), t) != v.end();
        return !stopped && static_cast<int>(gen.size()) < max_tokens;
    };
    emit(sample(first));

    const auto t0 = Clock::now();
    while (!stopped && static_cast<int>(gen.size()) < max_tokens && prompt.size() + gen.size() + 20 < kCtx) {
        const auto ts = Clock::now();
        const size_t before = gen.size();
        const int region = static_cast<int>(dv::region_of(prompt, gen, markers));
        const uint32_t rows = fp.get_cache_pos(0);
        const long calls = hybrid ? hybrid->drafter_calls() : 0;
        const bool done = spec.copy_step(
            prompt, gen, std::min(fp.max_verify_tokens(), kCtx - rows) - 1,
            [&](const Tokens& tokens) { return fp.verify_tokens(tokens, 0, e.sched); },
            [&](uint32_t keep) { fp.commit_verified(keep, 0, e.sched); },
            sample, emit, 0);
        if (!done) {
            ggml_cgraph* gf = lane.cache->step({gen.back()}, {0u}, {static_cast<int32_t>(rows)});
            std::vector<float> logits = fp.get_output_logits_for_slot(gf, 0);
            fp.advance_cache(1, 0);
            emit(sample(logits));
        }
        const size_t got = gen.size() - before;
        const auto ld = done ? spec.last_draft(0) : qinf::SpeculativeDecoder::SlotDraft{};
        const bool from_drafter = (hybrid && done && hybrid->last_source(0) == qinf::HybridDraft::Source::Drafter) ||
                                  (calibrator && done && !calibrator->probs.empty());
        r.steps++;
        if (hybrid) r.drafter_calls += hybrid->drafter_calls() - calls;
        if (from_drafter) {
            r.drafter_steps++; r.drafter_drafted += ld.drafted; r.drafter_accepted += ld.accepted;
        } else if (done) {
            r.copy_steps++; r.copy_drafted += ld.drafted; r.copy_accepted += ld.accepted;
        }
        // Every guess reached: the ones before it were accepted. A walk cut by
        // the end of the reply says nothing about the next one.
        if (calibrator && from_drafter && !stopped && static_cast<int>(gen.size()) < max_tokens)
            for (size_t j = 0; j < ld.drafted && j <= ld.accepted; ++j) {
                const int a = qinf::DrafterAcceptTable::depth_bucket(j);
                const int b = qinf::DrafterAcceptTable::prob_bucket(calibrator->probs[j]);
                calib.n[a][b]++;
                calib.hit[a][b] += j < ld.accepted;
            }
        r.reg_tokens[region] += got;
        r.reg_ms[region] += ms_since(ts);
    }
    r.total_ms = ms_since(t0);
    r.tokens = static_cast<long>(gen.size()) - 1;   // the first came from the prefill
    return r;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: hybrid-gate chains|run <target> <drafter> [out.jsonl arm...]\n");
        return 2;
    }
    const std::string mode = argv[1];
    try {
        Engine e;
        e.load(argv[2], argv[3]);
        Tokenizer& tok = *e.model.get_tokenizer();
        if (mode == "chains") {
            const auto chains = read_chains(tok, env("HG_STORE", ""));
            std::printf("chains %zu lengths", chains.size());
            for (const Tokens& c : chains) std::printf(" %zu", c.size());
            std::printf("\n");
            return 0;
        }
        if (mode != "run" || argc < 6) throw std::runtime_error("hybrid-gate: expected 'run <target> <drafter> <out> <arm>...'");
        const std::string sets = env("HG_SETS", "AB");
        std::vector<Prompt> prompts;
        if (sets.find('A') != std::string::npos) read_prompts(tok, "A", env("HG_PROMPTS_A", ""), prompts);
        if (sets.find('B') != std::string::npos) read_prompts(tok, "B", env("HG_PROMPTS_B", ""), prompts);
        if (sets.find('C') != std::string::npos) {
            // Picked by length, so a store that grew since keeps the same chains.
            std::vector<Tokens> chains = read_chains(tok, env("HG_STORE", ""));
            for (double want : numbers(env("HG_PICK", ""))) {
                const auto it = std::find_if(chains.begin(), chains.end(),
                    [&](const Tokens& c) { return c.size() == static_cast<size_t>(want); });
                if (it == chains.end()) {
                    std::printf("set C: chain of %zu tokens not in the store\n", static_cast<size_t>(want));
                    continue;
                }
                prompts.push_back({"C", "c" + std::to_string(static_cast<size_t>(want)), *it});
                chains.erase(it);
            }
        }

        qinf::DrafterAcceptTable table{};
        const std::string table_path = env("HG_TABLE", "");
        if (!table_path.empty()) {
            std::ifstream f(table_path);
            for (auto& row : table.p)
                for (float& v : row)
                    if (!(f >> v)) throw std::runtime_error("hybrid-gate: HG_TABLE expected 21 values, actual fewer");
        } else {
            table = qinf::kQwen4Dflash2Accept;
        }
        const double cost = std::stod(env("HG_COST", "0.3"));
        const int max_tokens = std::stoi(env("HG_MAX", "600"));
        const std::vector<double> seeds = numbers(env("HG_SEEDS", "1,2"));
        const std::vector<std::string> arms(argv + 5, argv + argc);
        std::ofstream out(argv[4], std::ios::app);
        Calib calib;
        size_t turn = 0;
        for (const Prompt& pr : prompts) {
            Start off, on;
            off.prepare(e, e.off, pr.ids);
            on.prepare(e, e.on, pr.ids);
            for (double seed : seeds) {
                for (size_t a = 0; a < arms.size(); ++a) {   // rotated, so order favours no arm
                    const std::string& arm = arms[(a + turn) % arms.size()];
                    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                    Start& s = arm == "copy" ? off : on;
                    const Result r = generate(e, s, pr.ids, arm, static_cast<uint32_t>(seed), max_tokens, table, cost, calib);
                    out << "{\"set\":\"" << pr.set << "\",\"name\":\"" << pr.name << "\",\"plen\":" << pr.ids.size()
                        << ",\"arm\":\"" << arm << "\",\"seed\":" << seed << ",\"n\":" << r.tokens
                        << ",\"ms\":" << r.total_ms << ",\"steps\":" << r.steps << ",\"calls\":" << r.drafter_calls
                        << ",\"dsteps\":" << r.drafter_steps << ",\"ddrafted\":" << r.drafter_drafted
                        << ",\"daccepted\":" << r.drafter_accepted << ",\"csteps\":" << r.copy_steps
                        << ",\"cdrafted\":" << r.copy_drafted << ",\"caccepted\":" << r.copy_accepted
                        << ",\"reg_tokens\":[" << r.reg_tokens[0] << "," << r.reg_tokens[1] << "," << r.reg_tokens[2]
                        << "],\"reg_ms\":[" << r.reg_ms[0] << "," << r.reg_ms[1] << "," << r.reg_ms[2] << "]}\n";
                    out.flush();
                    std::printf("%s %s %s seed %d: %ld tok %.1f tok/s, tok/step %.2f, drafter steps %ld of %ld\n",
                                pr.set.c_str(), pr.name.c_str(), arm.c_str(), static_cast<int>(seed), r.tokens,
                                r.tokens / r.total_ms * 1e3, static_cast<double>(r.tokens) / r.steps,
                                r.drafter_steps, r.steps);
                    std::fflush(stdout);
                }
                ++turn;
            }
            off.release();
            on.release();
        }
        const std::string calib_path = env("HG_CALIB", "");
        if (!calib_path.empty()) {
            std::ofstream f(calib_path);
            for (int a = 0; a < qinf::DrafterAcceptTable::kDepths; ++a)
                for (int b = 0; b < qinf::DrafterAcceptTable::kProbs; ++b)
                    f << a << " " << b << " " << calib.hit[a][b] << " " << calib.n[a][b] << "\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
