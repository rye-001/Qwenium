// hybrid_gate.cpp — copy speculation against copy plus a drafter (DFlash2 or the
// MTP head), each with the match rule or with sampled guesses, run as the server
// runs them: copy_step, the persistent decode graph for plain steps, the
// worst-case reserve. Needs the GGUFs.
//
// Prints and stores counts and times only, never a token id or a text. The
// conversation store is read with open(O_RDONLY) and never written.
//
//   hybrid-gate [--expert-cache-gb N] chains <target> <drafter>
//       chain count and lengths
//   hybrid-gate dump <target> <drafter> <dir>
//       pick set C as the DFlash2 gate's bench.py does (newest first, common
//       prefix under 35%, 12 of them) and copy their token ids into <dir> (c<k>.ids,
//       int32), so a changing store cannot change the set
//   hybrid-gate run <target> <drafter> <out.jsonl> <arm>...
//       arm = name[,key=value...]
//         copy
//         dflash.match | dflash.sampled | mtp.match | mtp.sampled
//         calib.<drafter>.<rule>   always drafts (mtp: depth 2 whatever the first
//                                  guess's confidence) and records acceptance by
//                                  the chooser's key: probs for match, plan for sampled
//       keys: theta (copy draft used as it is from this value), cost (drafter pass in
//       plain steps), depth (mtp guesses), deepen (mtp: first confidence for a second
//       pass), table (shipped, or a file of 21 values)
//       Summarize with tests/perf/hybrid_gate_sum.py.
//   hybrid-gate [--expert-cache-gb N] cost <target> <drafter>
//       what one step costs: a plain step, a drafter pass (DFlash2, MTP depth 1 and 2) and a verify pass
//       of each width, in ms and in plain steps, on the first prompt of HG_SETS' first set
//
// --expert-cache-gb N (before the mode): the target's experts stream from the SSD through the store
// with N GB of cache, set up with engine/expert_streaming.h as the server does (prepare before the
// weights load, check_total once both lanes are reserved). Without it the experts are resident.
//
// Lanes: "off" has neither drafter's writes (arm copy); "on" has the DFlash2
// taps and the MTP head's residual ring, so the four drafter arms pay the same
// writes. Set C is read from HG_CDIR.
//
// Env: HG_SETS (subset of "ABC"), HG_PROMPTS_A, HG_PROMPTS_B (blocks
// "=== name|think|temp"; temp = 1 blocks only), HG_STORE (store folder, for
// chains and dump), HG_CDIR (set C ids), HG_SEEDS ("1,2"), HG_MAX (600),
// HG_CALIB (output prefix), HG_LIMIT (prompts per set, for a smoke).

#include "engine/decode_graph_cache.h"
#include "engine/expert_streaming.h"
#include "engine/model.h"
#include "engine/worst_case_reserve.h"
#include "loader/tokenizer.h"
#include "models/dflash2_drafter.h"
#include "models/mtp_head_drafter.h"
#include "models/model_registry.h"
#include "models/qwen4.h"
#include "sampling/draft_config.h"
#include "sampling/hybrid_draft.h"
#include "sampling/sampling.h"
#include "sampling/speculative.h"
#include "state/deltanet_state.h"

#include <algorithm>
#include <chrono>
#include <random>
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

struct Chain { time_t mtime = 0; Tokens ids; };

static std::vector<Chain> read_chains(Tokenizer& tok, const std::string& dir) {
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
    std::vector<Chain> out;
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
        out.push_back({leaf.mtime, std::move(t)});
    }
    // Newest first, equal ones once (ties by content, so the order is stable).
    std::sort(out.begin(), out.end(), [](const Chain& a, const Chain& b) {
        return a.mtime != b.mtime ? a.mtime > b.mtime : a.ids < b.ids;
    });
    std::vector<Chain> uniq;
    for (auto& c : out)
        if (uniq.empty() || std::none_of(uniq.begin(), uniq.end(), [&](const Chain& u) { return u.ids == c.ids; }))
            uniq.push_back(std::move(c));
    return uniq;
}

static size_t common_prefix(const Tokens& a, const Tokens& b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}

// ── Engine: a lane with neither drafter's writes, one with both ──────────────
struct Lane {
    std::unique_ptr<ForwardPassBase> base;
    Qwen4ForwardPass* fp = nullptr;
    std::unique_ptr<DecodeGraphCache> cache;
    bool head = false;
};

static constexpr uint32_t kHeadRing = 4096;
static constexpr size_t kFeedChunk = 1024;

struct Engine {
    Model model;
    std::unique_ptr<Dflash2Drafter> drafter;
    Lane off, on;
    ggml_backend_sched_t sched = nullptr;

    void load(const std::string& target, const std::string& draft, double expert_gb) {
        register_builtin_models();
        model.load_metadata(target);
        if (expert_gb > 0.0) {
            qinf::engine::ExpertStreamingRequest req;
            req.gb = expert_gb;
            req.ctx_per_slot = kCtx;
            req.slots = 2;                      // the two lanes
            req.kv_type = stored_kv_type(model.get_metadata().architecture, GGML_TYPE_F32);   // the lanes' forward passes use the default
            req.flags.speculative = true;       // both drafters, as the server with --speculative mtp --draft-model
            req.flags.speculative_mode = "mtp";
            req.flags.draft_model = true;
            req.flags.drafters_supported = true;
            if (const std::string r = qinf::engine::expert_streaming_prepare(model, req); !r.empty())
                throw std::runtime_error(r);
        }
        model.load_tensors();
        drafter = std::make_unique<Dflash2Drafter>(draft, model, 1);
        sched = model.get_scheduler();
        for (Lane* l : {&on, &off}) {
            l->base = create_forward_pass(model, &model.get_metadata(), kCtx, 1);
            l->fp = dynamic_cast<Qwen4ForwardPass*>(l->base.get());
            if (!l->fp) throw std::runtime_error("hybrid-gate: target expected qwen4exp");
            // Taps and head before the reserve: the reserved graphs include their nodes.
            if (l == &on) {
                l->fp->enable_feature_taps(drafter->config().tap, drafter->config().target_layers, drafter->ring_rows());
                l->fp->enable_mtp_head(kHeadRing);
                l->head = true;
            }
            qinf::engine::reserve_worst_case(*l->fp, sched, 1, kCtx);
            enable_persistent_decode(l->fp);
            l->cache = std::make_unique<DecodeGraphCache>(model, l->fp);
            qinf::engine::reserve_decode_headroom(*l->fp, l->cache->scheduler(), 1, kCtx);
            l->cache->invalidate();
            l->fp->clear_slot(0);
        }
        if (expert_gb > 0.0) {
            qinf::engine::ExpertStreamingTotals t;
            t.ctx_per_slot = kCtx;
            t.slots = 2;
            t.kv_type = stored_kv_type(model.get_metadata().architecture, GGML_TYPE_F32);
            t.schedulers = {sched, off.cache->scheduler(), on.cache->scheduler()};
            t.extra_bytes = drafter->weight_bytes() + drafter->kv_bytes() + drafter->compute_bytes() +
                            (on.fp->feature_ring() ? on.fp->feature_ring()->bytes() : 0) +
                            on.fp->mtp_head_bytes() + on.fp->mtp_compute_bytes();
            if (const std::string over = qinf::engine::expert_streaming_check_total(model, t); !over.empty())
                throw std::runtime_error(over);
            std::printf("%s\n", qinf::engine::expert_streaming_start_line(model).c_str());
        }
    }
};

// A prompt prepared on one lane: its head fed once and checkpointed, the tail
// fed again before every run. Chunks of kFeedChunk, the head caught up after
// each (the "on" lane), timed apart so the head's extra prefill is known.
struct Start {
    Lane* lane = nullptr;
    size_t head = 0;
    std::vector<CheckpointId> ids;
    double prepare_ms = 0, prepare_catchup_ms = 0;   // feeding the head part, and the head's share of it
    double runup_ms = 0, runup_catchup_ms = 0;       // the last run's tail

    void catch_up(double& into) {
        if (!lane->head) return;
        const auto t = Clock::now();
        lane->fp->mtp_catch_up(0);
        into += ms_since(t);
    }
    void prepare(Engine& e, Lane& l, const Tokens& prompt) {
        lane = &l;
        head = prompt.size() > kTail ? prompt.size() - kTail : 0;
        l.fp->clear_slot(0);
        prepare_ms = prepare_catchup_ms = 0;
        if (head == 0) return;
        const auto t0 = Clock::now();
        for (size_t at = 0; at < head; at += kFeedChunk) {
            const size_t n = std::min(kFeedChunk, head - at);
            l.fp->feed_tokens(Tokens(prompt.begin() + at, prompt.begin() + at + n), 0, e.sched, static_cast<int>(at));
            catch_up(prepare_catchup_ms);
        }
        prepare_ms = ms_since(t0);
        for (auto* st : l.fp->recurrent_states()) ids.push_back(st->checkpoint(0));
    }
    std::vector<float> run_up(Engine& e, const Tokens& prompt) {
        const auto t0 = Clock::now();
        runup_catchup_ms = 0;
        if (head == 0) {
            lane->fp->clear_slot(0);
        } else {
            lane->fp->set_cache_pos(static_cast<uint32_t>(head), 0);
            auto st = lane->fp->recurrent_states();
            for (size_t i = 0; i < st.size(); ++i) st[i]->restore(ids[i]);
        }
        std::vector<float> l;
        for (size_t at = head; at < prompt.size(); at += kFeedChunk) {
            const size_t n = std::min(kFeedChunk, prompt.size() - at);
            const Tokens chunk(prompt.begin() + at, prompt.begin() + at + n);
            if (at + n < prompt.size()) lane->fp->feed_tokens(chunk, 0, e.sched, static_cast<int>(at));
            else l = lane->fp->run_prefill(chunk, static_cast<int>(at), 0, e.sched);
            catch_up(runup_catchup_ms);
        }
        runup_ms = ms_since(t0);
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

// ── Arms ────────────────────────────────────────────────────────────────────
struct ArmSpec {
    std::string label, drafter;   // drafter: copy | dflash | mtp
    bool sampled = false, calib = false;
    double theta = -1, cost = -1;
    int depth = 1;
    double deepen = 0.85;
    std::string table = "shipped";
};

static ArmSpec parse_arm(const std::string& text) {
    ArmSpec a;
    a.label = text;
    std::stringstream ss(text);
    std::string name, kv;
    std::getline(ss, name, ',');
    if (name == "copy") { a.drafter = "copy"; return a; }
    if (name.rfind("calib.", 0) == 0) { a.calib = true; name = name.substr(6); }
    const size_t dot = name.find('.');
    if (dot == std::string::npos) throw std::runtime_error("hybrid-gate: parameter 'arm' expected <drafter>.<rule>, actual " + text);
    a.drafter = name.substr(0, dot);
    const std::string rule = name.substr(dot + 1);
    if ((a.drafter != "dflash" && a.drafter != "mtp") || (rule != "match" && rule != "sampled"))
        throw std::runtime_error("hybrid-gate: parameter 'arm' expected copy, dflash|mtp . match|sampled, actual " + text);
    a.sampled = rule == "sampled";
    while (std::getline(ss, kv, ',')) {
        const size_t eq = kv.find('=');
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        if (k == "theta") a.theta = std::stod(v);
        else if (k == "cost") a.cost = std::stod(v);
        else if (k == "depth") a.depth = std::stoi(v);
        else if (k == "deepen") a.deepen = std::stod(v);
        else if (k == "table") a.table = v;
        else throw std::runtime_error("hybrid-gate: arm key expected theta|cost|depth|deepen|table, actual " + k);
    }
    if (a.theta < 0) a.theta = a.drafter == "mtp" ? 1.3 : 1.6;
    if (a.cost < 0) a.cost = a.drafter == "mtp" ? 0.127 : 0.3;
    return a;
}

static qinf::DrafterAcceptTable load_table(const ArmSpec& a) {
    if (a.table == "shipped") return a.drafter == "mtp" ? qinf::kQwen4MtpAccept : qinf::kQwen4Dflash2Accept;
    qinf::DrafterAcceptTable t{};
    std::ifstream f(a.table);
    for (auto& row : t.p)
        for (float& v : row)
            if (!(f >> v)) throw std::runtime_error("hybrid-gate: table file expected 21 values, actual fewer: " + a.table);
    return t;
}

// ── Calibration: copy first as the chooser does, then the drafter always ────
struct Calib {
    long n[qinf::DrafterAcceptTable::kDepths][qinf::DrafterAcceptTable::kProbs] = {};
    long hit[qinf::DrafterAcceptTable::kDepths][qinf::DrafterAcceptTable::kProbs] = {};
};

struct CalibSource : qinf::IDraftSource {
    std::unique_ptr<qinf::SuffixPathDraft> copy;
    std::function<qinf::DrafterGuess(int32_t)> drafter;
    std::function<qinf::DrafterGuess(int32_t, float)> sampled;   // set for a sampled arm
    double theta = 1.3;
    std::vector<float> keys;   // of the last drafter draft: what the chooser reads; empty = not the drafter

    bool copy_is_enough(const qinf::DraftContext& ctx, std::vector<int32_t>& out) {
        keys.clear();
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
            out = cv.tokens;
            return true;
        }
        return false;
    }
    std::vector<int32_t> propose(const qinf::DraftContext& ctx) override {
        std::vector<int32_t> out;
        if (copy_is_enough(ctx, out)) return out;
        qinf::DrafterGuess g = drafter(ctx.generated_tokens.back());
        keys = g.probs;
        return g.tokens;
    }
    DrawnDraft propose_drawn(const qinf::DraftContext& ctx) override {
        if (!sampled || !(ctx.temperature > 0.0f)) return {propose(ctx), {}};
        std::vector<int32_t> out;
        if (copy_is_enough(ctx, out)) return {out, {}};
        qinf::DrafterGuess g = sampled(ctx.generated_tokens.back(), ctx.temperature);
        keys = g.plan;
        return {std::move(g.tokens), std::move(g.spread)};
    }
    bool needs_hidden_state() const override { return false; }
};

struct Result {
    long tokens = 0, steps = 0, drafter_calls = 0, drafter_steps = 0, drafter_drafted = 0, drafter_accepted = 0,
         copy_steps = 0, copy_drafted = 0, copy_accepted = 0;
    double total_ms = 0, runup_ms = 0, runup_catchup_ms = 0;
    long reg_tokens[3] = {0, 0, 0}, reg_steps[3] = {0, 0, 0}, reg_drafted[3] = {0, 0, 0}, reg_accepted[3] = {0, 0, 0},
         reg_ddrafted[3] = {0, 0, 0}, reg_daccepted[3] = {0, 0, 0};
    double reg_ms[3] = {0, 0, 0};
};

static qinf::DrafterGuess to_chooser(DraftGuess g) {
    qinf::DrafterGuess out;
    out.tokens = std::move(g.tokens);
    out.probs = std::move(g.probs);
    out.spread = std::move(g.spread);
    out.plan = std::move(g.plan);
    return out;
}

static Result generate(Engine& e, Start& start, const Tokens& prompt, const ArmSpec& arm, uint32_t seed,
                       int max_tokens, Calib& calib) {
    Lane& lane = *start.lane;
    Qwen4ForwardPass& fp = *lane.fp;
    const ModelMetadata& meta = e.model.get_metadata();
    std::vector<float> first = start.run_up(e, prompt);
    lane.cache->invalidate();

    qinf::SuffixPathConfig cfg = qinf::suffix_path_config_from_flags(
        -1, -1, -1, SIZE_MAX, fp.max_verify_tokens() - 1, meta.stop_token_ids);
    qinf::set_suffix_length(cfg, "", meta.id_to_token);
    const auto markers = cfg.markers;

    qinf::TemperatureSampler sampler(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    sampler.seed(seed);

    // The drafters, as functions of the pending token.
    std::mt19937_64 draw_rng(seed * 7919ull + 1);   // the calibration's own; HybridDraft has its own too
    MtpDrafterConfig mc;
    mc.max_depth = static_cast<uint32_t>(arm.depth);
    mc.deepen_prob = arm.calib ? 1e-6f : static_cast<float>(arm.deepen);
    std::unique_ptr<MtpHeadDrafter> mtp;
    if (arm.drafter == "mtp") mtp = std::make_unique<MtpHeadDrafter>(fp, mc);
    const auto match_guess = [&](int32_t pending) {
        if (arm.drafter == "mtp") return to_chooser(mtp->draft(0, pending));
        return to_chooser(e.drafter->draft(0, pending, fp.get_cache_pos(0), *fp.feature_ring()));
    };
    const auto drawn_guess = [&](int32_t pending, float temperature, std::mt19937_64& rng) {
        const SelectorDraw draw{&rng, temperature};
        if (arm.drafter == "mtp") return to_chooser(mtp->draft(0, pending, &draw));
        return to_chooser(e.drafter->draft(0, pending, fp.get_cache_pos(0), *fp.feature_ring(), &draw));
    };

    qinf::HybridDraft* hybrid = nullptr;
    CalibSource* calibrator = nullptr;
    qinf::DrafterAcceptTable table{};
    std::unique_ptr<qinf::IDraftSource> source;
    if (arm.drafter == "copy") {
        source = std::make_unique<qinf::SuffixPathDraft>(cfg);
    } else if (arm.calib) {
        auto c = std::make_unique<CalibSource>();
        c->copy = std::make_unique<qinf::SuffixPathDraft>(cfg);
        c->drafter = match_guess;
        if (arm.sampled) c->sampled = [&](int32_t pending, float temperature) { return drawn_guess(pending, temperature, draw_rng); };
        c->theta = arm.theta;
        calibrator = c.get();
        source = std::move(c);
    } else {
        table = load_table(arm);
        qinf::HybridDraftConfig hc;
        hc.theta = arm.theta;
        hc.drafter_cost = arm.cost;
        hc.table = &table;
        auto h = std::make_unique<qinf::HybridDraft>(
            std::make_unique<qinf::SuffixPathDraft>(cfg),
            [&](uint32_t, int32_t pending) { return match_guess(pending); }, hc);
        if (arm.sampled)
            h->enable_sampled_guesses(
                [&](uint32_t, int32_t pending, float temperature, std::mt19937_64& rng) {
                    return drawn_guess(pending, temperature, rng);
                }, seed * 104729ull + 7);
        hybrid = h.get();
        source = std::move(h);
    }
    qinf::SpeculativeDecoder spec(std::move(source), static_cast<int>(meta.vocab_size));

    const std::vector<std::string> none;
    Result r;
    r.runup_ms = start.runup_ms;
    r.runup_catchup_ms = start.runup_catchup_ms;
    Tokens gen;
    bool stopped = false;
    const auto sample = [&](std::vector<float>& row) {
        const int32_t id = sampler.sample(row, {}, none);
        sampler.accept_token(id);
        return id;
    };
    qinf::SpeculativeDecoder::SampledVerify sv;
    sv.temperature = 1.0f;
    sv.dist = [&](std::vector<float>& row) { return sampler.final_distribution(row, {}, none); };
    sv.uniform = [&] { return sampler.uniform01(); };
    sv.accept = [&](int32_t t) { sampler.accept_token(t); };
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
            sample, emit, 0, arm.sampled ? &sv : nullptr);
        if (!done) {
            ggml_cgraph* gf = lane.cache->step({gen.back()}, {0u}, {static_cast<int32_t>(rows)});
            std::vector<float> logits = fp.get_output_logits_for_slot(gf, 0);
            fp.advance_cache(1, 0);
            emit(sample(logits));
        }
        const size_t got = gen.size() - before;
        const auto ld = done ? spec.last_draft(0) : qinf::SpeculativeDecoder::SlotDraft{};
        const bool from_drafter = (hybrid && done && hybrid->last_source(0) == qinf::HybridDraft::Source::Drafter) ||
                                  (calibrator && done && !calibrator->keys.empty());
        r.steps++;
        if (hybrid) r.drafter_calls += hybrid->drafter_calls() - calls;
        if (from_drafter) {
            r.drafter_steps++; r.drafter_drafted += ld.drafted; r.drafter_accepted += ld.accepted;
            r.reg_ddrafted[region] += ld.drafted; r.reg_daccepted[region] += ld.accepted;
        } else if (done) {
            r.copy_steps++; r.copy_drafted += ld.drafted; r.copy_accepted += ld.accepted;
        }
        r.reg_steps[region]++;
        r.reg_drafted[region] += ld.drafted;
        r.reg_accepted[region] += ld.accepted;
        // Every guess reached: the ones before it were accepted. A walk cut by
        // the end of the reply says nothing about the next one.
        if (calibrator && from_drafter && !stopped && static_cast<int>(gen.size()) < max_tokens)
            for (size_t j = 0; j < ld.drafted && j <= ld.accepted; ++j) {
                const int a = qinf::DrafterAcceptTable::depth_bucket(j);
                const int b = qinf::DrafterAcceptTable::prob_bucket(calibrator->keys[j]);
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


// ── Cost of one step, in plain steps ─────────────────────────────────────────
// Pass 1 is greedy plain steps (it also records the tokens); then each width k runs the same
// tokens as verify passes, all accepted, from the same start. Real tokens, so a streamed run
// routes as it does in use. The first kWarm tokens of every pass are left out.
static int32_t argmax(const std::vector<float>& v) { return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin()); }

static int run_cost(Engine& e, const Prompt& pr) {
    constexpr int kN = 200, kWarm = 40;
    Lane& lane = e.on;
    Qwen4ForwardPass& fp = *lane.fp;
    Start st;
    st.prepare(e, lane, pr.ids);
    Tokens T;
    const auto restore = [&] {
        std::vector<float> first = st.run_up(e, pr.ids);
        lane.cache->invalidate();
        return first;
    };
    const auto plain_pass = [&](bool record, double& ms, int& n) {
        std::vector<float> first = restore();
        if (record) T = {argmax(first)};
        ms = 0; n = 0;
        int32_t cur = T[0];
        for (int i = 0; i < kN; ++i) {
            const uint32_t rows = fp.get_cache_pos(0);
            const auto t = Clock::now();
            ggml_cgraph* gf = lane.cache->step({cur}, {0u}, {static_cast<int32_t>(rows)});
            std::vector<float> logits = fp.get_output_logits_for_slot(gf, 0);
            fp.advance_cache(1, 0);
            const double d = ms_since(t);
            if (i >= kWarm) { ms += d; ++n; }
            if (record) T.push_back(argmax(logits));
            cur = T[i + 1];
        }
    };
    double pms, pms2, d1 = 0, d2 = 0, dm1 = 0, dm2 = 0;
    int pn, pn2, dn = 0;
    plain_pass(true, pms, pn);
    const double plain = pms / pn;
    std::printf("cost: prompt %s %zu tokens; plain step %.2f ms (%d steps)\n", pr.name.c_str(), pr.ids.size(), plain, pn);

    // Drafter passes: the pending token at each position of the recorded run, at the state before it.
    {
        restore();
        MtpDrafterConfig m1; m1.max_depth = 1; m1.deepen_prob = 0.85f;
        MtpDrafterConfig m2; m2.max_depth = 2; m2.deepen_prob = 1e-6f;
        MtpHeadDrafter mtp1(fp, m1), mtp2(fp, m2);
        for (int i = 0; i < kN; ++i) {
            const uint32_t rows = fp.get_cache_pos(0);
            ggml_cgraph* gf = lane.cache->step({T[i]}, {0u}, {static_cast<int32_t>(rows)});
            fp.get_output_logits_for_slot(gf, 0);
            fp.advance_cache(1, 0);
            if (i < kWarm || i % 2) continue;
            auto t = Clock::now();
            e.drafter->draft(0, T[i + 1], fp.get_cache_pos(0), *fp.feature_ring());
            d1 += ms_since(t);
            t = Clock::now(); mtp1.draft(0, T[i + 1]); dm1 += ms_since(t);
            t = Clock::now(); mtp2.draft(0, T[i + 1]); dm2 += ms_since(t);
            ++dn;
        }
        d2 = 0;
    }
    std::printf("cost: drafter pass  dflash2 %.2f ms = %.3f plain   mtp depth1 %.2f ms = %.3f   mtp depth2 %.2f ms = %.3f  (%d calls)\n",
                d1 / dn, d1 / dn / plain, dm1 / dn, dm1 / dn / plain, dm2 / dn, dm2 / dn / plain, dn);

    for (int k : {2, 3, 4, 6, 8, 12, 16}) {
        restore();
        double ms = 0;
        int n = 0, steps = 0;
        const uint32_t base = fp.get_cache_pos(0);
        for (int i = 0; i + k <= kN; i += k) {
            Tokens tk(T.begin() + i, T.begin() + i + k);
            const auto t = Clock::now();
            fp.verify_tokens(tk, 0, e.sched);
            fp.commit_verified(static_cast<uint32_t>(k), 0, e.sched);
            const double d = ms_since(t);
            if (i >= kWarm) { ms += d; ++steps; }
        }
        (void)base; (void)n;
        std::printf("cost: verify k=%2d  %.2f ms = %.3f plain   (shipped %.2f)  (%d passes)\n", k, ms / steps, ms / steps / plain,
                    dv::verify_cost(k), steps);
        std::fflush(stdout);
    }
    plain_pass(false, pms2, pn2);
    std::printf("cost: plain step again %.2f ms (drift %.1f%%)\n", pms2 / pn2, 100.0 * (pms2 / pn2 / plain - 1.0));
    st.release();
    return 0;
}

static void jlist(std::ostream& o, const char* k, const long* v) { o << ",\"" << k << "\":[" << v[0] << "," << v[1] << "," << v[2] << "]"; }

int main(int argc, char** argv) {
    double expert_gb = 0.0;
    if (argc >= 3 && std::string(argv[1]) == "--expert-cache-gb") {
        expert_gb = std::stod(argv[2]);
        argv += 2;
        argc -= 2;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: hybrid-gate [--expert-cache-gb N] chains|dump|run|cost <target> <drafter> [dir | out.jsonl arm...]\n");
        return 2;
    }
    const std::string mode = argv[1];
    try {
        Engine e;
        e.load(argv[2], argv[3], expert_gb);
        Tokenizer& tok = *e.model.get_tokenizer();
        if (mode == "chains") {
            const auto chains = read_chains(tok, env("HG_STORE", ""));
            std::printf("chains %zu lengths", chains.size());
            for (const Chain& c : chains) std::printf(" %zu", c.ids.size());
            std::printf("\n");
            return 0;
        }
        if (mode == "dump") {
            if (argc < 5) throw std::runtime_error("hybrid-gate: expected 'dump <target> <drafter> <dir>'");
            const auto chains = read_chains(tok, env("HG_STORE", ""));
            std::vector<size_t> pick;
            for (size_t i = 0; i < chains.size() && pick.size() < 12; ++i)
                if (std::all_of(pick.begin(), pick.end(), [&](size_t j) {
                        return common_prefix(chains[i].ids, chains[j].ids) < chains[i].ids.size() * 0.35; }))
                    pick.push_back(i);
            std::printf("chains %zu, picked", chains.size());
            for (size_t k = 0; k < pick.size(); ++k) {
                const Tokens& t = chains[pick[k]].ids;
                std::ofstream f(std::string(argv[4]) + "/c" + std::to_string(k) + ".ids", std::ios::binary);
                f.write(reinterpret_cast<const char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(int32_t)));
                std::printf(" %zu", t.size());
            }
            std::printf("\n");
            return 0;
        }
        if (mode != "cost" && (mode != "run" || argc < 6)) throw std::runtime_error("hybrid-gate: expected 'run <target> <drafter> <out> <arm>...'");
        const std::string sets = env("HG_SETS", "AB");
        const size_t limit = static_cast<size_t>(std::stoul(env("HG_LIMIT", "1000")));
        std::vector<Prompt> prompts;
        const auto limited = [&](const std::string& set) {
            size_t n = 0;
            std::vector<Prompt> keep;
            for (Prompt& p : prompts) if (p.set != set || n++ < limit) keep.push_back(std::move(p));
            prompts = std::move(keep);
        };
        if (sets.find('A') != std::string::npos) { read_prompts(tok, "A", env("HG_PROMPTS_A", ""), prompts); limited("A"); }
        if (sets.find('B') != std::string::npos) { read_prompts(tok, "B", env("HG_PROMPTS_B", ""), prompts); limited("B"); }
        if (sets.find('C') != std::string::npos) {
            for (size_t k = 0; k < limit && k < 12; ++k) {
                std::ifstream f(env("HG_CDIR", "") + "/c" + std::to_string(k) + ".ids", std::ios::binary | std::ios::ate);
                if (!f) throw std::runtime_error("hybrid-gate: set C file expected readable, actual c" + std::to_string(k) + ".ids in HG_CDIR");
                Tokens t(static_cast<size_t>(f.tellg()) / sizeof(int32_t));
                f.seekg(0);
                f.read(reinterpret_cast<char*>(t.data()), static_cast<std::streamsize>(t.size() * sizeof(int32_t)));
                prompts.push_back({"C", "c" + std::to_string(k), std::move(t)});
            }
        }

        if (mode == "cost") return run_cost(e, prompts.at(0));
        const int max_tokens = std::stoi(env("HG_MAX", "600"));
        const std::vector<double> seeds = numbers(env("HG_SEEDS", "1,2"));
        std::vector<ArmSpec> arms;
        for (int i = 5; i < argc; ++i) arms.push_back(parse_arm(argv[i]));
        std::ofstream out(argv[4], std::ios::app);
        std::map<std::string, Calib> calibs;
        size_t turn = 0;
        for (const Prompt& pr : prompts) {
            Start off, on;
            off.prepare(e, e.off, pr.ids);
            on.prepare(e, e.on, pr.ids);
            out << "{\"kind\":\"prepare\",\"set\":\"" << pr.set << "\",\"name\":\"" << pr.name << "\",\"plen\":" << pr.ids.size()
                << ",\"head\":" << off.head << ",\"off_ms\":" << off.prepare_ms << ",\"on_ms\":" << on.prepare_ms
                << ",\"on_catchup_ms\":" << on.prepare_catchup_ms << "}\n";
            out.flush();
            for (double seed : seeds) {
                for (size_t a = 0; a < arms.size(); ++a) {   // rotated, so order favours no arm
                    const ArmSpec& arm = arms[(a + turn) % arms.size()];
                    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                    Start& s = arm.drafter == "copy" ? off : on;
                    const Result r = generate(e, s, pr.ids, arm, static_cast<uint32_t>(seed), max_tokens, calibs[arm.label]);
                    out << "{\"kind\":\"run\",\"set\":\"" << pr.set << "\",\"name\":\"" << pr.name << "\",\"plen\":" << pr.ids.size()
                        << ",\"arm\":\"" << arm.label << "\",\"seed\":" << seed << ",\"n\":" << r.tokens
                        << ",\"ms\":" << r.total_ms << ",\"steps\":" << r.steps << ",\"calls\":" << r.drafter_calls
                        << ",\"dsteps\":" << r.drafter_steps << ",\"ddrafted\":" << r.drafter_drafted
                        << ",\"daccepted\":" << r.drafter_accepted << ",\"csteps\":" << r.copy_steps
                        << ",\"cdrafted\":" << r.copy_drafted << ",\"caccepted\":" << r.copy_accepted
                        << ",\"runup_ms\":" << r.runup_ms << ",\"runup_catchup_ms\":" << r.runup_catchup_ms;
                    jlist(out, "reg_tokens", r.reg_tokens); jlist(out, "reg_steps", r.reg_steps);
                    jlist(out, "reg_drafted", r.reg_drafted); jlist(out, "reg_accepted", r.reg_accepted);
                    jlist(out, "reg_ddrafted", r.reg_ddrafted); jlist(out, "reg_daccepted", r.reg_daccepted);
                    out << ",\"reg_ms\":[" << r.reg_ms[0] << "," << r.reg_ms[1] << "," << r.reg_ms[2] << "]}\n";
                    out.flush();
                    std::printf("%s %s %s seed %d: %ld tok %.1f tok/s, tok/step %.2f, drafter steps %ld of %ld\n",
                                pr.set.c_str(), pr.name.c_str(), arm.label.c_str(), static_cast<int>(seed), r.tokens,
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
        if (!calib_path.empty())
            for (const auto& [label, calib] : calibs) {
                if (label.rfind("calib.", 0) != 0) continue;
                std::ofstream f(calib_path + "." + label);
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
