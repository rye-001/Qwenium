// drafter_gate.cpp — DFlash2 drafter gates on Qwen4 (needs the GGUFs).
//
// Prints counts and times only, never a token id or a text.
//
//   drafter-gate drafter <target.gguf> <drafter.gguf> <prompts.txt> <temp> <guesses> [seeds]
//       the drafter alone, verified through verify_tokens/commit_verified
//   drafter-gate check <target.gguf> <drafter.gguf> <prompts.txt> <steps>
//       incremental K/V against a second drafter that reprojects every step
//       (verify with rejections rewinds the ring)
//
// prompts.txt: blocks "=== name|think|temp" followed by the user text; only
// temp = 1 blocks are used (the gate's sets A and B).

#include "engine/model.h"
#include "models/dflash2_drafter.h"
#include "models/model_registry.h"
#include "models/qwen4.h"
#include "loader/tokenizer.h"
#include "sampling/sampling.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

struct Prompt { std::string name; Tokens ids; };

static std::vector<Prompt> read_prompts(Tokenizer& tok, const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("drafter-gate: parameter 'prompts' expected a readable file, actual " + path);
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
    std::vector<Prompt> out;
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
        out.push_back({r.name, tok.encode(full)});
    }
    return out;
}

static constexpr uint32_t kCtx = 32768;
static constexpr int kMaxTokens = 600;

struct Engine {
    Model model;
    std::unique_ptr<ForwardPassBase> base;
    Qwen4ForwardPass* fp = nullptr;

    std::unique_ptr<ForwardPassBase> make(Qwen4ForwardPass** out) {
        auto p = create_forward_pass(model, &model.get_metadata(), kCtx, 1);
        *out = dynamic_cast<Qwen4ForwardPass*>(p.get());
        if (!*out) throw std::runtime_error("drafter-gate: target expected qwen4exp");
        return p;
    }
    void load(const std::string& path) {
        register_builtin_models();
        model.load_metadata(path);
        model.load_tensors();
        base = make(&fp);
    }
    void taps(Qwen4ForwardPass& p, const Dflash2Drafter& d) {
        p.enable_feature_taps(d.config().tap, d.config().target_layers, d.ring_rows());
    }
};

static int run_drafter(Engine& e, Dflash2Drafter& d, const std::vector<Prompt>& prompts,
                       float temp, int guesses, int seeds) {
    ggml_backend_sched_t sched = e.model.get_scheduler();
    const auto& stops = e.model.get_metadata().stop_token_ids;
    long total = 0, accepted = 0, steps = 0;
    double total_ms = 0;
    std::vector<double> block_ms, project_ms_row;
    for (const Prompt& pr : prompts) {
        for (int seed = 1; seed <= seeds; ++seed) {
            qinf::TemperatureSampler sampler(temp > 0 ? temp : 1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
            sampler.seed(seed);
            const std::vector<std::string> none;
            auto sample = [&](std::vector<float>& row) -> int32_t {
                if (temp <= 0) return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
                const int32_t id = sampler.sample(row, {}, none);
                sampler.accept_token(id);
                return id;
            };
            e.fp->clear_slot(0);
            std::vector<float> logits = e.fp->run_prefill(pr.ids, 0, 0, sched);
            std::vector<float> row(logits.end() - e.model.get_metadata().vocab_size, logits.end());
            int32_t pending = sample(row);
            int n = 1, acc = 0;
            bool stopped = std::find(stops.begin(), stops.end(), pending) != stops.end();
            // The first projection is part of the prefill's cost, not of decode.
            d.draft(0, pending, e.fp->get_cache_pos(0), *e.fp->feature_ring());
            const auto t0 = Clock::now();
            while (!stopped && n < kMaxTokens) {
                const uint32_t pos = e.fp->get_cache_pos(0);
                const DraftGuess g = d.draft(0, pending, pos, *e.fp->feature_ring());
                const auto tm = d.last_timing();
                block_ms.push_back(tm.block_s * 1e3);
                if (tm.rows) project_ms_row.push_back(tm.project_s * 1e3);
                Tokens fed{pending};
                for (int i = 0; i < guesses && i < static_cast<int>(g.tokens.size()); ++i) fed.push_back(g.tokens[i]);
                const std::vector<float> out = e.fp->verify_tokens(fed, 0, sched);
                const size_t V = e.model.get_metadata().vocab_size;
                uint32_t keep = 0;
                for (size_t i = 0;; ++i) {
                    row.assign(out.begin() + i * V, out.begin() + (i + 1) * V);
                    const int32_t t = sample(row);
                    const bool hit = i + 1 < fed.size() && t == fed[i + 1];
                    pending = t;
                    ++n;
                    keep = static_cast<uint32_t>(i + 1);
                    if (hit) ++acc;
                    stopped = std::find(stops.begin(), stops.end(), t) != stops.end();
                    if (!hit || stopped || n >= kMaxTokens) break;
                }
                e.fp->commit_verified(keep, 0, sched);
                ++steps;
            }
            const double ms = ms_since(t0);
            total += n; accepted += acc; total_ms += ms;
            std::printf("%s seed %d plen %zu n %d acc %d tok/step %.2f tok/s %.1f\n", pr.name.c_str(), seed,
                        pr.ids.size(), n, acc, static_cast<double>(n) / (n - acc), n / ms * 1e3);
            std::fflush(stdout);
        }
    }
    std::printf("TOTAL temp %.1f guesses %d prompts %zu tokens %ld accepted %ld tok/step %.2f tok/s %.1f\n",
                temp, guesses, prompts.size(), total, accepted,
                static_cast<double>(total) / (total - accepted), total / total_ms * 1e3);
    std::printf("drafter block pass median %.2f ms (n=%zu), projection of newly fed rows median %.2f ms\n",
                median(block_ms), block_ms.size(), median(project_ms_row));
    std::printf("memory MB: drafter weights %.0f, drafter K/V %.1f, drafter compute %.0f, feature ring %.0f\n",
                d.weight_bytes() / 1048576.0, d.kv_bytes() / 1048576.0, d.compute_bytes() / 1048576.0,
                e.fp->feature_ring()->bytes() / 1048576.0);
    return 0;
}

static int run_check(Engine& e, Dflash2Drafter& d, const std::string& drafter_path,
                     const std::vector<Prompt>& prompts, int max_steps) {
    ggml_backend_sched_t sched = e.model.get_scheduler();
    Dflash2Drafter fresh(drafter_path, e.model, 1);
    const size_t V = e.model.get_metadata().vocab_size;
    long steps = 0, same = 0, rewinds = 0;
    double max_dp = 0.0;
    std::vector<Prompt> cases = prompts;
    Prompt all{"all_prompts", {}};   // longer than the ring: chunked prefill and wrap
    for (const Prompt& pr : prompts) all.ids.insert(all.ids.end(), pr.ids.begin(), pr.ids.end());
    cases.push_back(all);
    for (const Prompt& pr : cases) {
        std::printf("check: %s plen %zu\n", pr.name.c_str(), pr.ids.size());
        qinf::TemperatureSampler sampler(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
        sampler.seed(1);
        const std::vector<std::string> none;
        e.fp->clear_slot(0);
        std::vector<float> logits = e.fp->run_prefill(pr.ids, 0, 0, sched);
        std::vector<float> row(logits.end() - V, logits.end());
        int32_t pending = sampler.sample(row, {}, none);
        for (int s = 0; s < max_steps; ++s) {
            FeatureRing& ring = *e.fp->feature_ring();
            const uint32_t pos = e.fp->get_cache_pos(0);
            const DraftGuess a = d.draft(0, pending, pos, ring);
            ring.reset_consumed(0);
            const DraftGuess b = fresh.draft(0, pending, pos, ring);
            ++steps;
            same += a.tokens == b.tokens;
            for (size_t i = 0; i < a.probs.size(); ++i) {   // up to the first different guess
                const double dp = std::abs(a.probs[i] - b.probs[i]);
                if (a.tokens[i] != b.tokens[i]) {
                    std::printf("check: differ at step %d pos %u guess %zu prob %.4f vs %.4f, rows projected %u vs %u\n",
                                s, pos, i, a.probs[i], b.probs[i], d.last_timing().rows, fresh.last_timing().rows);
                    break;
                }
                max_dp = std::max(max_dp, dp);
            }
            Tokens fed{pending};
            fed.insert(fed.end(), a.tokens.begin(), a.tokens.end());
            const std::vector<float> out = e.fp->verify_tokens(fed, 0, sched);
            uint32_t keep = 0;
            for (size_t i = 0;; ++i) {
                row.assign(out.begin() + i * V, out.begin() + (i + 1) * V);
                pending = sampler.sample(row, {}, none);
                sampler.accept_token(pending);
                keep = static_cast<uint32_t>(i + 1);
                if (i + 1 >= fed.size() || pending != fed[i + 1]) break;
            }
            rewinds += keep < fed.size();
            e.fp->commit_verified(keep, 0, sched);
        }
    }
    std::printf("check: steps %ld, same guesses %ld, with a rewind %ld, largest probability difference on equal guesses %.4f\n",
                steps, same, rewinds, max_dp);
    return same == steps ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: drafter-gate drafter|check <target> <drafter> <prompts> ...\n");
        return 2;
    }
    const std::string mode = argv[1];
    try {
        Engine e;
        e.load(argv[2]);
        Dflash2Drafter d(argv[3], e.model, 1);
        e.taps(*e.fp, d);
        const std::vector<Prompt> prompts = read_prompts(*e.model.get_tokenizer(), argv[4]);
        std::printf("prompts %zu\n", prompts.size());
        if (mode == "drafter" && argc >= 7)
            return run_drafter(e, d, prompts, std::stof(argv[5]), std::stoi(argv[6]), argc > 7 ? std::stoi(argv[7]) : 1);
        if (mode == "check") return run_check(e, d, argv[3], prompts, std::stoi(argv[5]));
        std::fprintf(stderr, "drafter-gate: unknown mode or missing arguments\n");
        return 2;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
}
