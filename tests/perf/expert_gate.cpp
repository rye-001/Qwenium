// expert_gate.cpp — the gate of docs/plan-expert-streaming.md (stages 1 and 2).
//
//   expert-gate <model.gguf> [options]
//
//   --prompt FILE        synthetic text (default: the first N tokens of FILE); required
//   --prefill N          prompt tokens (default 2600: two chunks of 2048 on Qwen)
//   --steps N            teacher-forced decode steps (default 80)
//   --ctx N              context size (default 4096)
//   --ref-out FILE       write the logits (last prefill row + every decode row) and the teacher tokens
//   --ref-in FILE        read the teacher tokens, run, and compare the logits bit for bit
//   --dump FILE          write the prefill and decode graphs, node for node (no compute for the dump)
//   --persistent         decode through DecodeGraphCache (--persistent-graph)
//   --places S           (store builds only) expert streaming with S experts cached per layer
//   --break-place        (control, store builds only) after the store has served layer 20's decode ids,
//                        send one id to a wrong place: the logits MUST then differ (works with every
//                        --stop, and with --persistent: it hooks the store's after-serve seam)
//   --stop MODE          (store builds only) how the cache path stops: plain (the scheduler's stop),
//                        signal (the node hook, spin or sleep by the rule: the default on Metal),
//                        sleep, spin (the node hook, forced)
//   --second N           after the decode steps, a second prefill of N more prompt tokens on the same
//                        slot (a second turn), then 8 more teacher-forced steps; all of it is compared
//   --bench              timing: prefill seconds and tok/s, then the first 64 decode steps (tok/s and the
//                        store's hit rate over them); the logits are still compared when --ref-in is given
//   --warm N             before the timed prefill, prefill N other prompt tokens and clear the slot, so the
//                        store's caches start filled (the way a conversation in progress leaves them)
//   --no-fill            (stage-2 store builds) do not fill the cache from the pass
//   --short-tokens T     (stage-2 store builds) the short path's limit in tokens (0 = never)
//   --scenario NAME      (stage 3) what a server does with several slots, teacher-forced, every row of
//                        logits compared bit for bit with a resident run of the SAME calls:
//                          batched2  prefill slots 0,1 (different prompts), 12 batched decode steps
//                          multi     batched2, then slot 2 and 12 steps of 3 slots; verify_tokens of
//                                    4, 8, 12 and 16 tokens with partial accepts (commit_verified);
//                                    verify_batch over slots 1+2 and 0+1; a checkpoint, 6 steps, a
//                                    rewind to it and 6 steps; a fork (clone_slot + restore_into) and
//                                    8 batched steps over the source and the copy
//                        --scenario-out FILE writes the tokens used and the rows; --scenario-in FILE
//                        replays those tokens and compares (--break-place: the control, must differ)
//
// The same file builds against the baseline engine (commit 1fc8cee) without the
// store: EXPERT_GATE_HAS_STORE is defined only for this tree. The gate is
// "flag off: same graph and same logits as the baseline; flag on: logits equal
// the resident run's, exactly". Two runs are two processes; the reference logits
// travel in a file, never in memory.

#include "engine/decode_graph_cache.h"
#include "engine/model.h"
#include "engine/readout.h"
#include "engine/worst_case_reserve.h"
#include "loader/tokenizer.h"
#include "models/model_registry.h"

#ifdef EXPERT_GATE_HAS_STORE
#include "engine/expert_store.h"
#endif

#include <chrono>

#include "ggml.h"
#include "engine/graph_compute.h"
#include "state/deltanet_state.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ro = qinf::engine::readout;
using Tokens = std::vector<int32_t>;

static int32_t argmax(const std::vector<float>& l) {
    return static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin());
}

static std::string read_all(const std::string& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("expert-gate: slot 'file': expected readable, actual " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// One line per node: index, op, name, type, shape, strides, flags and where each
// source comes from (a node index, or the leaf's own name/type/shape).
static void dump_graph(FILE* out, const char* title, ggml_cgraph* gf) {
    std::unordered_map<const ggml_tensor*, int> idx;
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) idx[ggml_graph_node(gf, i)] = i;
    fprintf(out, "== %s: %d nodes\n", title, n);
    for (int i = 0; i < n; ++i) {
        const ggml_tensor* t = ggml_graph_node(gf, i);
        fprintf(out, "%d %s '%s' %s [%lld %lld %lld %lld] nb[%zu %zu %zu %zu] flags=%d view_offs=%zu srcs:",
                i, ggml_op_name(t->op), t->name, ggml_type_name(t->type),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                t->nb[0], t->nb[1], t->nb[2], t->nb[3], t->flags, t->view_offs);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor* src = t->src[s];
            if (!src) continue;
            auto it = idx.find(src);
            if (it != idx.end()) fprintf(out, " #%d", it->second);
            else fprintf(out, " leaf('%s',%s,[%lld %lld %lld %lld])", src->name, ggml_type_name(src->type),
                         (long long)src->ne[0], (long long)src->ne[1], (long long)src->ne[2], (long long)src->ne[3]);
        }
        int32_t params[GGML_MAX_OP_PARAMS / 4];
        std::memcpy(params, t->op_params, sizeof(params));
        fprintf(out, " params:");
        for (int p = 0; p < 8; ++p) fprintf(out, " %d", params[p]);
        fprintf(out, "\n");
    }
}

#ifdef EXPERT_GATE_HAS_STORE
static bool g_break = false;
// The control: called by the store after it has served a moe_slot node, on whichever thread served it.
static void break_one_place(ggml_tensor* t) {
    if (g_break && std::strcmp(t->name, "moe_slot.20") == 0 && ggml_nelements(t) <= 16) {
        int32_t* ids = static_cast<int32_t*>(t->data);
        ids[0] = (ids[0] + 1) % 16;   // one id to another place
    }
}
#endif

// ── stage 3: the scenarios a server runs (several slots, verify, rewind, fork) ──────────────────

// The tokens of a scenario: recorded in the reference run, replayed in the other. Every choice that
// depends on logits goes through here, so a run never diverges from the reference for any reason but
// its own arithmetic.
struct Tape {
    bool replay = false;
    std::vector<int32_t> tokens;
    size_t at = 0;
    int32_t pick(int32_t proposed) {
        if (!replay) { tokens.push_back(proposed); return proposed; }
        if (at >= tokens.size()) throw std::runtime_error("expert-gate: scenario tape expected another token, actual end of tape");
        return tokens[at++];
    }
};

struct ScenarioRows {
    std::vector<float> rows;     // row-major, V floats each
    std::vector<std::pair<std::string, size_t>> marks;   // segment name, rows so far
    void add(const std::vector<float>& r, size_t V) {
        if (r.size() % V != 0) throw std::runtime_error("expert-gate: scenario rows expected a multiple of the vocabulary, actual " + std::to_string(r.size()));
        rows.insert(rows.end(), r.begin(), r.end());
    }
    void mark(const std::string& name, size_t V) { marks.emplace_back(name, rows.size() / V); }
};

static int32_t last_argmax(const std::vector<float>& l, size_t V, size_t row) {
    return argmax(std::vector<float>(l.begin() + static_cast<long>(row * V), l.begin() + static_cast<long>((row + 1) * V)));
}

static void run_scenario(const std::string& name, ForwardPassBase& fp, ggml_backend_sched_t sched, DecodeGraphCache* cache,
                         const Tokens& ids, size_t V, Tape& tape, ScenarioRows& out, bool qwen, bool is_store, bool brk,
                         bool* break_flag) {
    const bool multi = name == "multi";
    if (!multi && name != "batched2") throw std::runtime_error("expert-gate: --scenario expected batched2 or multi, actual " + name);
    if (multi && !qwen) throw std::runtime_error("expert-gate: --scenario multi expected Qwen4 (verify and checkpoints), actual Gemma");
    (void)is_store;
    // Different prompts per slot: other places in the synthetic text.
    const size_t off[3] = {0, 1000, 2000}, len[3] = {300, 420, 360};
    if (ids.size() < off[2] + len[2] + 40)
        throw std::runtime_error("expert-gate: --scenario expected a prompt of " + std::to_string(off[2] + len[2] + 40) + " tokens, actual " + std::to_string(ids.size()));
    int32_t pending[3] = {0, 0, 0};
    auto prefill = [&](uint32_t s) {
        ro::Spec spec; spec.logits = true;
        const std::vector<float> l = ro::prefill(fp, sched, s, 0, Tokens(ids.begin() + off[s], ids.begin() + off[s] + len[s]), spec).logits;
        out.add(std::vector<float>(l.end() - static_cast<long>(V), l.end()), V);
        pending[s] = tape.pick(last_argmax(l, V, l.size() / V - 1));
    };
    auto batched = [&](const std::vector<uint32_t>& slots, int steps) {
        for (int i = 0; i < steps; ++i) {
            Tokens toks; std::vector<int32_t> pos;
            for (uint32_t s : slots) { toks.push_back(pending[s]); pos.push_back(fp.get_rope_pos(s)); }
            ggml_cgraph* gf = nullptr;
            if (cache) gf = cache->step(toks, slots, pos);
            else {
                ggml_backend_sched_reset(sched);
                gf = fp.build_decoding_graph(toks, slots, pos);
                ggml_backend_sched_alloc_graph(sched, gf);
                fp.set_decode_inputs(gf, toks, slots, pos);
                qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(sched, gf), "expert_gate_batched");
            }
            for (size_t k = 0; k < slots.size(); ++k) {
                const std::vector<float> row = fp.get_output_logits_for_slot(gf, k);
                out.add(row, V);
                fp.advance_cache(1, slots[k]);
                pending[slots[k]] = tape.pick(argmax(row));
            }
        }
    };
    auto drafts = [&](size_t from, size_t n) { return Tokens(ids.begin() + static_cast<long>(from), ids.begin() + static_cast<long>(from + n)); };

    if (break_flag) *break_flag = false;
    prefill(0); prefill(1);
    out.mark("prefill slots 0,1", V);
    if (break_flag) *break_flag = brk;
    batched({0, 1}, 12);
    out.mark("batched decode, 2 slots, 12 steps", V);
    if (!multi) return;

    prefill(2);
    batched({0, 1, 2}, 12);
    out.mark("slot 2 prefill + batched decode, 3 slots, 12 steps", V);

    // verify_tokens on slot 0: the pending token and n-1 other tokens; keep = a partial accept.
    const size_t widths[4] = {4, 8, 12, 16}, keeps[4] = {2, 5, 12, 9};
    for (int w = 0; w < 4; ++w) {
        Tokens t = drafts(2500 + 40 * static_cast<size_t>(w), widths[w]);
        t[0] = pending[0];
        const std::vector<float> l = fp.verify_tokens(t, 0, sched);
        out.add(l, V);
        fp.commit_verified(static_cast<uint32_t>(keeps[w]), 0, sched);
        pending[0] = tape.pick(last_argmax(l, V, keeps[w] - 1));
        out.mark("verify_tokens " + std::to_string(widths[w]) + " keep " + std::to_string(keeps[w]), V);
    }
    // verify_batch over two slots, then another pair with the widest total (16).
    struct Case { uint32_t a, b; size_t na, nb; uint32_t ka, kb; };
    const Case cases[2] = {{1, 2, 5, 4, 3, 4}, {0, 1, 9, 7, 6, 7}};
    for (const Case& c : cases) {
        Tokens ta = drafts(2700, c.na), tb = drafts(2740, c.nb);
        ta[0] = pending[c.a]; tb[0] = pending[c.b];
        const std::vector<float> l = fp.verify_batch({{c.a, ta}, {c.b, tb}}, sched);
        out.add(l, V);
        fp.commit_batch({c.ka, c.kb}, sched);
        pending[c.a] = tape.pick(last_argmax(l, V, c.ka - 1));
        pending[c.b] = tape.pick(last_argmax(l, V, c.na + c.kb - 1));
        out.mark("verify_batch slots " + std::to_string(c.a) + "+" + std::to_string(c.b) + " (" + std::to_string(c.na + c.nb) + " rows)", V);
    }

    // A checkpoint, 6 steps, a rewind to it, 6 steps (the prompt-end rewind of the server).
    {
        const uint32_t s = 2;
        const uint32_t rows = fp.get_cache_pos(s);
        const int32_t keep_pending = pending[s];
        std::vector<CheckpointId> cp;
        const std::vector<DeltaNetState*> states = fp.recurrent_states();
        for (DeltaNetState* st : states) cp.push_back(st->checkpoint(static_cast<int>(s)));
        batched({s}, 6);
        for (size_t i = 0; i < states.size(); ++i) states[i]->restore(cp[i]);
        fp.set_cache_pos(rows, s);
        pending[s] = keep_pending;
        batched({s}, 6);
        for (size_t i = 0; i < states.size(); ++i) states[i]->release(cp[i]);
        out.mark("checkpoint, 6 steps, rewind, 6 steps (slot 2)", V);
    }
    // A fork: slot 2 takes slot 1's rows and its checkpointed recurrent state, then both decode.
    {
        const uint32_t src = 1, dst = 2;
        const uint32_t rows = fp.get_cache_pos(src);
        std::vector<CheckpointId> cp;
        const std::vector<DeltaNetState*> states = fp.recurrent_states();
        for (DeltaNetState* st : states) cp.push_back(st->checkpoint(static_cast<int>(src)));
        fp.clear_slot(dst);
        fp.clone_slot(src, dst, rows);
        for (size_t i = 0; i < states.size(); ++i) states[i]->restore_into(cp[i], dst);
        fp.set_cache_pos(rows, dst);
        fp.reset_rope_pos(dst);
        pending[dst] = pending[src];
        for (size_t i = 0; i < states.size(); ++i) states[i]->release(cp[i]);
        batched({src, dst}, 8);
        out.mark("fork slot 1 -> 2, 8 batched steps (2 slots)", V);
    }
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) { fprintf(stderr, "usage: expert-gate <model.gguf> --prompt FILE [options]\n"); return 2; }
        const std::string path = argv[1];
        std::string prompt_file, ref_out, ref_in, dump_file;
        std::string scenario, scenario_out, scenario_in;
        int n_prefill = 2600, n_steps = 80, ctx = 4096, places = 0, second = 0, short_tokens = -1, warm = 0;
        bool persistent = false, brk = false, bench = false, no_fill = false;
        std::string stop_name;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("expert-gate: " + a + " expected a value");
                return argv[++i];
            };
            if (a == "--prompt") prompt_file = val();
            else if (a == "--prefill") n_prefill = std::stoi(val());
            else if (a == "--steps") n_steps = std::stoi(val());
            else if (a == "--ctx") ctx = std::stoi(val());
            else if (a == "--ref-out") ref_out = val();
            else if (a == "--ref-in") ref_in = val();
            else if (a == "--dump") dump_file = val();
            else if (a == "--persistent") persistent = true;
            else if (a == "--places") places = std::stoi(val());
            else if (a == "--break-place") brk = true;
            else if (a == "--second") second = std::stoi(val());
            else if (a == "--bench") bench = true;
            else if (a == "--warm") warm = std::stoi(val());
            else if (a == "--no-fill") no_fill = true;
            else if (a == "--scenario") scenario = val();
            else if (a == "--scenario-out") scenario_out = val();
            else if (a == "--scenario-in") scenario_in = val();
            else if (a == "--short-tokens") short_tokens = std::stoi(val());
            else if (a == "--stop") stop_name = val();
            else throw std::runtime_error("expert-gate: unknown argument " + a);
        }
        if (prompt_file.empty()) throw std::runtime_error("expert-gate: --prompt expected a file");
#ifndef EXPERT_GATE_HAS_STORE
        if (places > 0 || brk) throw std::runtime_error("expert-gate: --places/--break-place expected a store build, actual the baseline");
#endif

        ggml_backend_load_all();
        register_builtin_models();
        Model model;
        model.load_metadata(path);
#ifdef EXPERT_GATE_HAS_STORE
        if (places > 0) {
            const auto d = model.discover_experts();
            model.set_expert_cache_bytes(qinf::engine::expert_budget_for_places(d.layers, places));
        }
#endif
        model.load_tensors();
#if defined(EXPERT_GATE_HAS_STORE) && defined(EXPERT_GATE_STAGE2)
        if (auto* st = model.expert_store()) {
            if (!stop_name.empty()) {
                using qinf::engine::ExpertStopMode;
                if (stop_name == "plain") st->set_stop_mode(ExpertStopMode::Plain);
                else if (stop_name == "signal") st->set_stop_mode(ExpertStopMode::Signal);
                else if (stop_name == "sleep") st->set_stop_mode(ExpertStopMode::Sleep);
                else if (stop_name == "spin") st->set_stop_mode(ExpertStopMode::Spin);
                else throw std::runtime_error("expert-gate: --stop expected plain, signal, sleep or spin, actual " + stop_name);
            }
            if (no_fill) st->set_fill_from_passes(false);
            if (short_tokens >= 0) st->set_short_pass_tokens(short_tokens);
        }
#else
        (void)no_fill; (void)short_tokens;
#endif
        ggml_backend_sched_t sched = model.get_scheduler();
        Tokenizer* tok = model.get_tokenizer();
        const ModelMetadata& meta = model.get_metadata();
        const bool qwen = meta.architecture.rfind("gemma", 0) != 0;

        const int n_slots = scenario.empty() ? 1 : 3;
        std::unique_ptr<ForwardPassBase> fp = create_forward_pass(model, &meta, ctx, n_slots);
        DecodeGraphCache* cache_raw = nullptr;
        std::unique_ptr<DecodeGraphCache> cache;
        if (persistent) {
            enable_persistent_decode(fp.get());
            cache = std::make_unique<DecodeGraphCache>(model, fp.get());
            cache_raw = cache.get();
        }
#ifdef EXPERT_GATE_HAS_STORE
        if (brk) {
            if (!model.expert_store()) throw std::runtime_error("expert-gate: --break-place expected --places, actual none");
            model.expert_store()->set_after_serve_for_test(break_one_place);
            g_break = false;   // armed only for the decode steps below
        }
#endif
        qinf::engine::reserve_worst_case(*fp, sched, n_slots, ctx);
        for (int s = 0; s < n_slots; ++s) fp->clear_slot(static_cast<uint32_t>(s));

        // Synthetic prompt: the first n_prefill tokens of the file, framed like a user turn.
        const std::string text = read_all(prompt_file);
        Tokens ids = tok->encode(qwen ? "<|im_start|>user\n" + text : "<bos><|turn>user\n" + text);
        const size_t need = static_cast<size_t>(n_prefill + second + warm);
        if (ids.size() < need)
            throw std::runtime_error("expert-gate: --prefill + --second expected <= " + std::to_string(ids.size()) + " tokens, actual " + std::to_string(need));
        Tokens ids2(ids.begin() + n_prefill, ids.begin() + n_prefill + second);   // the second turn's tokens
        Tokens ids_warm(ids.begin() + n_prefill + second, ids.begin() + static_cast<long>(need));
        ids.resize(static_cast<size_t>(n_prefill));

        if (!scenario.empty()) {
            const size_t V = meta.vocab_size;
            Tokens all = tok->encode(qwen ? "<|im_start|>user\n" + text : "<bos><|turn>user\n" + text);
            std::vector<float> sc_ref;
            Tape tape;
            ScenarioRows out;
            if (!scenario_in.empty()) {
                std::ifstream f(scenario_in, std::ios::binary);
                int32_t hdr[4];
                f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
                if (!f || hdr[0] != 0x4e435353 || hdr[1] != static_cast<int32_t>(V))
                    throw std::runtime_error("expert-gate: --scenario-in expected a scenario file for vocabulary " + std::to_string(V) + ", actual " + scenario_in);
                tape.tokens.resize(static_cast<size_t>(hdr[2]));
                f.read(reinterpret_cast<char*>(tape.tokens.data()), static_cast<std::streamsize>(tape.tokens.size() * 4));
                sc_ref.resize(static_cast<size_t>(hdr[3]) * V);
                f.read(reinterpret_cast<char*>(sc_ref.data()), static_cast<std::streamsize>(sc_ref.size() * 4));
                if (!f) throw std::runtime_error("expert-gate: --scenario-in expected a complete file, actual truncated");
                tape.replay = true;
            }
            bool* brk_flag =
#ifdef EXPERT_GATE_HAS_STORE
                &g_break;
#else
                nullptr;
#endif
            run_scenario(scenario, *fp, sched, cache_raw, all, V, tape, out, qwen, places > 0, brk, brk_flag);
            for (size_t m = 0, prev = 0; m < out.marks.size(); ++m) {
                printf("segment %-62s rows %zu..%zu\n", out.marks[m].first.c_str(), prev, out.marks[m].second);
                prev = out.marks[m].second;
            }
            int rc = 0;
            if (!scenario_out.empty()) {
                std::ofstream f(scenario_out, std::ios::binary);
                const int32_t hdr[4] = {0x4e435353, static_cast<int32_t>(V), static_cast<int32_t>(tape.tokens.size()), static_cast<int32_t>(out.rows.size() / V)};
                f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                f.write(reinterpret_cast<const char*>(tape.tokens.data()), static_cast<std::streamsize>(tape.tokens.size() * 4));
                f.write(reinterpret_cast<const char*>(out.rows.data()), static_cast<std::streamsize>(out.rows.size() * 4));
                fprintf(stderr, "expert-gate: scenario reference written to %s (%zu rows)\n", scenario_out.c_str(), out.rows.size() / V);
            }
            if (!scenario_in.empty()) {
                if (out.rows.size() != sc_ref.size())
                    throw std::runtime_error("expert-gate: --scenario-in expected " + std::to_string(sc_ref.size() / V) + " rows, actual " + std::to_string(out.rows.size() / V));
                double maxd = 0;
                size_t bad = 0;
                const size_t n_rows = out.rows.size() / V;
                for (size_t r = 0; r < n_rows; ++r) {
                    if (std::memcmp(&out.rows[r * V], &sc_ref[r * V], V * 4) != 0) ++bad;
                    for (size_t k = 0; k < V; ++k) maxd = std::max(maxd, std::fabs(static_cast<double>(out.rows[r * V + k]) - static_cast<double>(sc_ref[r * V + k])));
                }
                printf("GATE %s: scenario=%s rows=%zu bitwise_different_rows=%zu max|logit diff|=%.9g\n", bad == 0 ? "PASS" : "DIFFERENT", scenario.c_str(), n_rows, bad, maxd);
                rc = (bad == 0) == !brk ? 0 : 1;
                if (brk) printf("CONTROL (--break-place): %s\n", bad ? "logits changed, as they must" : "logits did NOT change: the check cannot fail");
            }
#ifdef EXPERT_GATE_HAS_STORE
            if (auto* s = model.expert_store()) {
                const auto& st = s->stats();
                printf("store: stops=%llu ids=%llu experts_read=%llu layer_loads=%llu short_stops=%llu short_cached=%llu short_read=%llu fill_copies=%llu MB_read=%llu  expert memory start=%zu end=%zu\n",
                       (unsigned long long)st.stops, (unsigned long long)st.ids, (unsigned long long)st.misses, (unsigned long long)st.layer_loads,
                       (unsigned long long)st.short_stops, (unsigned long long)st.short_cached, (unsigned long long)st.short_read, (unsigned long long)st.fill_copies,
                       (unsigned long long)st.bytes_read / (1024 * 1024), s->allocated_bytes(), s->measure_bytes());
                printf("stops: mode=%s hooked=%d signalled=%llu plain=%llu spin=%llu unserved=[%s]\n", qinf::engine::expert_stop_mode_name(s->stop_mode()), s->hooked() ? 1 : 0,
                       (unsigned long long)st.signalled_stops, (unsigned long long)st.plain_stops, (unsigned long long)st.spin_stops, s->unserved_report().c_str());
                if (s->allocated_bytes() != s->measure_bytes() || !s->unserved_report().empty()) rc = 1;
            }
#endif
            return rc;
        }

        if (!dump_file.empty()) {
            FILE* f = std::fopen(dump_file.c_str(), "w");
            if (!f) throw std::runtime_error("expert-gate: --dump expected a writable file, actual " + dump_file);
            ggml_backend_sched_reset(sched);
            dump_graph(f, "prefill 64 tokens", fp->build_prefill_graph(Tokens(ids.begin(), ids.begin() + 64), 0, 0));
            ggml_backend_sched_reset(sched);
            dump_graph(f, "prefill 2048 tokens", fp->build_prefill_graph(Tokens(ids.begin(), ids.begin() + 2048), 0, 0));
            fp->advance_cache(2559, 0);
            ggml_backend_sched_reset(sched);
            dump_graph(f, "decode at depth 2559", fp->build_decoding_graph({ids[0]}, {0}, {2559}));
            std::fclose(f);
            fp->clear_slot(0);
            fprintf(stderr, "expert-gate: graphs dumped to %s\n", dump_file.c_str());
        }

        // Reference tokens (teacher) from a previous run, if any.
        const size_t V = meta.vocab_size;
        const int extra_steps = second > 0 ? 8 : 0;
        const int total_steps = n_steps + extra_steps;
        Tokens teacher(static_cast<size_t>(total_steps));
        std::vector<float> ref_logits;
        if (!ref_in.empty()) {
            std::ifstream f(ref_in, std::ios::binary);
            if (!f) throw std::runtime_error("expert-gate: --ref-in expected a readable file, actual " + ref_in);
            int32_t hdr[6];
            f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
            if (hdr[0] != 0x32475845 || hdr[1] != static_cast<int32_t>(V) || hdr[2] != n_steps || hdr[3] != n_prefill || hdr[4] != second)
                throw std::runtime_error("expert-gate: --ref-in header expected vocab " + std::to_string(V) + " steps " + std::to_string(n_steps) +
                                         " prefill " + std::to_string(n_prefill) + " second " + std::to_string(second) + ", actual " + std::to_string(hdr[1]) + "/" +
                                         std::to_string(hdr[2]) + "/" + std::to_string(hdr[3]) + "/" + std::to_string(hdr[4]));
            f.read(reinterpret_cast<char*>(teacher.data()), static_cast<std::streamsize>(teacher.size() * 4));
            ref_logits.resize(static_cast<size_t>(total_steps + 1 + (second > 0 ? 1 : 0)) * V);
            f.read(reinterpret_cast<char*>(ref_logits.data()), static_cast<std::streamsize>(ref_logits.size() * 4));
            if (!f) throw std::runtime_error("expert-gate: --ref-in expected a complete file, actual truncated");
        }

        std::vector<float> got;   // (n_steps + 1) rows
        got.reserve(static_cast<size_t>(total_steps + 2) * V);

        // Prefill in the engine's chunks (Qwen: 2048; Gemma builds one graph for the prompt).
        const size_t chunk = qwen ? 2048 : ids.size();
        std::vector<float> logits;
        using Clock = std::chrono::steady_clock;
        if (warm > 0) {
            for (size_t off = 0; off < ids_warm.size(); off += chunk) {
                const size_t end = std::min(ids_warm.size(), off + chunk);
                ro::Spec spec;
                spec.logits = end == ids_warm.size();
                ro::prefill(*fp, sched, 0, static_cast<int>(off), Tokens(ids_warm.begin() + off, ids_warm.begin() + end), spec);
            }
            fp->clear_slot(0);
        }
        const auto t_prefill = Clock::now();
        for (size_t off = 0; off < ids.size(); off += chunk) {
            const size_t end = std::min(ids.size(), off + chunk);
            ro::Spec spec;
            spec.logits = end == ids.size();
            logits = ro::prefill(*fp, sched, 0, static_cast<int>(off), Tokens(ids.begin() + off, ids.begin() + end), spec).logits;
        }
        const double prefill_s = std::chrono::duration<double>(Clock::now() - t_prefill).count();
        got.insert(got.end(), logits.end() - static_cast<long>(V), logits.end());
        int32_t next = argmax(got);
#ifdef EXPERT_GATE_HAS_STORE
        const auto stats_before = model.expert_store() ? model.expert_store()->stats() : qinf::engine::ExpertStore::Stats{};
#endif
        const auto t_decode = Clock::now();
        double decode_s_64 = 0;
        uint64_t ids_64 = 0, miss_64 = 0;

#ifdef EXPERT_GATE_HAS_STORE
        g_break = brk;
#endif
        for (int i = 0; i < total_steps; ++i) {
            if (i == n_steps) {   // a second turn on the same slot: prefill more tokens after the decoded ones
                const int pos2 = n_prefill + n_steps;
                std::vector<float> l2;
                for (size_t off = 0; off < ids2.size(); off += chunk) {
                    const size_t end = std::min(ids2.size(), off + chunk);
                    ro::Spec spec;
                    spec.logits = end == ids2.size();
                    l2 = ro::prefill(*fp, sched, 0, pos2 + static_cast<int>(off), Tokens(ids2.begin() + off, ids2.begin() + end), spec).logits;
                }
                got.insert(got.end(), l2.end() - static_cast<long>(V), l2.end());
                next = argmax(std::vector<float>(l2.end() - static_cast<long>(V), l2.end()));
            }
            const int pos_base = i < n_steps ? n_prefill : n_prefill + second;
            const int32_t tokin = ref_in.empty() ? next : teacher[static_cast<size_t>(i)];
            teacher[static_cast<size_t>(i)] = tokin;
            std::vector<float> row;
            if (cache_raw) {
                const int32_t pos = fp->get_rope_pos(0);
                ggml_cgraph* gf = cache_raw->step({tokin}, {0}, {pos});
                fp->advance_cache(1, 0);
                row = fp->get_output_logits(gf);
            } else {
                ro::Spec spec;
                spec.logits = true;
                row = ro::decode(*fp, sched, 0, pos_base + i, tokin, spec).logits;
            }
            if (row.size() != V) throw std::runtime_error("expert-gate: decode row expected " + std::to_string(V) + " logits, actual " + std::to_string(row.size()));
            got.insert(got.end(), row.begin(), row.end());
            next = argmax(row);
            if (i + 1 == 64) {   // the benchmark's window: the first 64 decode steps
                decode_s_64 = std::chrono::duration<double>(Clock::now() - t_decode).count();
#ifdef EXPERT_GATE_HAS_STORE
                if (auto* s = model.expert_store()) { ids_64 = s->stats().ids - stats_before.ids; miss_64 = s->stats().misses - stats_before.misses; }
#endif
            }
        }
        if (bench) {
            const int bench_steps = std::min(64, total_steps);
            printf("BENCH prefill_tokens=%zu prefill_s=%.3f prefill_tok_s=%.1f decode_steps=%d decode_tok_s=%.2f", ids.size(), prefill_s,
                   static_cast<double>(ids.size()) / prefill_s, bench_steps, decode_s_64 > 0 ? bench_steps / decode_s_64 : 0.0);
            if (ids_64) printf(" hit_rate=%.4f misses=%llu ids=%llu", 1.0 - static_cast<double>(miss_64) / static_cast<double>(ids_64),
                               (unsigned long long)miss_64, (unsigned long long)ids_64);
            printf("\n");
        }

        if (!ref_out.empty()) {
            std::ofstream f(ref_out, std::ios::binary);
            const int32_t hdr[6] = {0x32475845, static_cast<int32_t>(V), n_steps, n_prefill, second, 0};
            f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            f.write(reinterpret_cast<const char*>(teacher.data()), static_cast<std::streamsize>(teacher.size() * 4));
            f.write(reinterpret_cast<const char*>(got.data()), static_cast<std::streamsize>(got.size() * 4));
            fprintf(stderr, "expert-gate: reference written to %s (%zu rows of %zu)\n", ref_out.c_str(), got.size() / V, V);
        }

        int rc = 0;
        if (!ref_in.empty()) {
            double maxd = 0;
            size_t rows_bad = 0;
            if (got.size() != ref_logits.size())
                throw std::runtime_error("expert-gate: --ref-in expected " + std::to_string(ref_logits.size() / V) + " rows, actual " + std::to_string(got.size() / V));
            const int n_rows = static_cast<int>(got.size() / V);
            for (int r = 0; r < n_rows; ++r) {
                const float* a = &got[static_cast<size_t>(r) * V];
                const float* b = &ref_logits[static_cast<size_t>(r) * V];
                if (std::memcmp(a, b, V * 4) != 0) ++rows_bad;
                for (size_t k = 0; k < V; ++k) maxd = std::max(maxd, std::fabs(static_cast<double>(a[k]) - static_cast<double>(b[k])));
            }
            printf("GATE %s: rows=%d bitwise_different_rows=%zu max|logit diff|=%.9g\n",
                   rows_bad == 0 ? "PASS" : "DIFFERENT", n_rows, rows_bad, maxd);
            rc = (rows_bad == 0) == !brk ? 0 : 1;   // --break-place is a control: it must differ
            if (brk) printf("CONTROL (--break-place): %s\n", rows_bad ? "logits changed, as they must" : "logits did NOT change: the check cannot fail");
        }
#ifdef EXPERT_GATE_HAS_STORE
        if (auto* s = model.expert_store()) {
            const auto& st = s->stats();
            printf("store: stops=%llu ids=%llu experts_read=%llu layer_loads=%llu MB_read=%llu  expert memory start=%zu end=%zu\n",
                   (unsigned long long)st.stops, (unsigned long long)st.ids, (unsigned long long)st.misses,
                   (unsigned long long)st.layer_loads, (unsigned long long)st.bytes_read / (1024 * 1024),
                   s->allocated_bytes(), s->measure_bytes());
#ifdef EXPERT_GATE_STAGE2
            printf("store2: short_stops=%llu short_cached=%llu short_read=%llu fill_copies=%llu wait_s=%.3f\n",
                   (unsigned long long)st.short_stops, (unsigned long long)st.short_cached, (unsigned long long)st.short_read,
                   (unsigned long long)st.fill_copies, st.wait_seconds);
#endif
            printf("stops: mode=%s hooked=%d signalled=%llu plain=%llu spin=%llu unserved=[%s]\n", qinf::engine::expert_stop_mode_name(s->stop_mode()), s->hooked() ? 1 : 0,
                   (unsigned long long)st.signalled_stops, (unsigned long long)st.plain_stops, (unsigned long long)st.spin_stops, s->unserved_report().c_str());
            if (s->allocated_bytes() != s->measure_bytes() || !s->unserved_report().empty()) rc = 1;
            printf("footprint: %llu MB\n", (unsigned long long)qinf::engine::process_footprint_bytes() / (1024 * 1024));
        }
#endif
        return rc;
    } catch (const std::exception& e) {
        fprintf(stderr, "expert-gate: %s\n", e.what());
        return 1;
    }
}
