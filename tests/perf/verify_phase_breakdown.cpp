// Verify-pass breakdown — which op class makes a K-token verify rise with K, and
// how much do the K tokens' expert routes overlap?
//
// verify_cost_curve.cpp answers "how much"; this answers "on what". Differences
// from that harness, all deliberate:
//   - the head slice is OFF, as in a real verify (speculative_bridge.h);
//   - tokens are the model's own greedy output at their real position, not a
//     synthetic pattern on an empty cache, because routing depends on content;
//   - K values and op classes are interleaved within one round, so thermal drift
//     and other GPU clients land on all of them alike.
//
// Two attributions were tried and rejected before this one, both on Qwen3.6:
//   - an eval callback that syncs after each stage: ~0.4 ms per sync (240 ms a
//     verify) buries the stages, and it charged the head +4.7 ms at K=2 where the
//     direct slice on/off comparison measures none;
//   - truncating the real graph at each stage and differencing: about 3 ms of
//     noise per cut, so stage sums over 40 layers came out negative.
//
// So each op class runs ALONE: the MUL_MAT and MUL_MAT_ID nodes of the real verify
// graph, found by their weight's name, are rebuilt into a graph of just that class
// with the same weights, shapes and (for experts) the real captured routes. The
// remainder against the plain verify is everything else: the DeltaNet recurrence,
// attention dot products, norms, residuals. Classes run alone lose the parallelism
// they would share in the full graph, so the sum is an estimate, and the remainder
// inherits that.
//
//   QWEN36_MODEL_PATH=models/Qwen3.6-35B-A3B-MTP-UD-Q2_K_XL.gguf \
//     ./bin/verify-phase-breakdown
//
// Env: VP_PROMPT (text), VP_ROUNDS (default 40), VP_KS (default 1,2,3,4,8),
// VP_SLICE=1 (head on the last row only, plain runs only).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/forward_pass_base.h"
#include "../../src/loader/tokenizer.h"
#include "../../src/state/deltanet_state.h"

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static double med(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ── Route capture ─────────────────────────────────────────────────────────────

using Routes = std::map<int, std::vector<int32_t>>;  // layer -> [top_k * n_tok] expert ids
static Routes g_routes;
static int    g_top_k = 0;

static bool capture_routes_cb(ggml_tensor* t, bool ask, void*) {
    const char* name = ggml_get_name(t);
    if (std::strncmp(name, "moe_idx.", 8) != 0) return ask ? false : true;
    if (ask) return true;
    const int il = std::atoi(name + 8);
    g_top_k = (int)t->ne[0];
    // moe_idx is a top-k VIEW of the full argsort, so its rows are strided:
    // ggml_nbytes spans the whole stride, and each row must be read alone.
    const size_t top_k = (size_t)t->ne[0], n_tok = (size_t)t->ne[1];
    std::vector<int32_t>& r = g_routes[il];
    r.resize(top_k * n_tok);
    for (size_t row = 0; row < n_tok; ++row)
        ggml_backend_tensor_get(t, r.data() + row * top_k, row * t->nb[1], top_k * sizeof(int32_t));
    return true;
}

// ── Op classes ────────────────────────────────────────────────────────────────

// "blk.17.ffn_gate_exp.weight" -> {17, "ffn_gate_exp"}; "output.weight" -> {-1, "output"}.
static std::pair<int, std::string> parse_weight(const char* name) {
    std::string s(name);
    int il = -1;
    if (s.rfind("blk.", 0) == 0) {
        il = std::atoi(s.c_str() + 4);
        s = s.substr(s.find('.', 4) + 1);
    }
    const size_t dot = s.find('.');
    return {il, dot == std::string::npos ? s : s.substr(0, dot)};
}

struct OpRecord {
    ggml_op      op;
    ggml_tensor* weight;
    int64_t      ne1[4];  // shape of the op's input
    int          il;
    std::string  cls;
};

// Every weight matmul of a verify graph of K tokens.
static std::vector<OpRecord> weight_ops(ggml_cgraph* gf) {
    std::vector<OpRecord> out;
    for (int n = 0; n < ggml_graph_n_nodes(gf); ++n) {
        ggml_tensor* t = ggml_graph_node(gf, n);
        if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) continue;
        // Only a model-owned tensor outlives this graph. A view of a weight lives in
        // the pass's arena, which the next build overwrites, so keep its root, and
        // skip it if the view is a real reshape (reported, never silently dropped).
        ggml_tensor* w = t->src[0];
        while (w->view_src) w = w->view_src;
        if (!w->buffer || std::strstr(w->name, "weight") == nullptr) continue;
        if (!ggml_are_same_shape(w, t->src[0])) {
            std::fprintf(stderr, "weight_ops: skipped reshaped view of %s\n", w->name);
            continue;
        }
        const auto parsed = parse_weight(w->name);
        OpRecord r{t->op, w, {t->src[1]->ne[0], t->src[1]->ne[1], t->src[1]->ne[2], t->src[1]->ne[3]},
                   parsed.first, parsed.second};
        out.push_back(r);
    }
    return out;
}

// A graph of one op class. Its inputs are real Metal tensors allocated once, so a
// run carries no upload; only the ops themselves are timed.
struct ClassGraph {
    std::vector<uint8_t> meta;
    ggml_context*        ctx_in = nullptr;
    ggml_context*        ctx    = nullptr;
    ggml_cgraph*         gf     = nullptr;
    ggml_backend_buffer_t buf   = nullptr;
    std::map<int, ggml_tensor*> idx;  // layer -> route tensor
};

static ClassGraph build_class_graph(const std::vector<OpRecord>& ops, int top_k, int n_tok) {
    ClassGraph g;
    g.meta.resize(32 * 1024 * 1024);
    ggml_init_params ip_in{4 * 1024 * 1024, nullptr, true};
    g.ctx_in = ggml_init(ip_in);
    ggml_init_params ip{g.meta.size(), g.meta.data(), true};
    g.ctx = ggml_init(ip);
    g.gf  = ggml_new_graph_custom(g.ctx, 16384, false);

    std::map<std::vector<int64_t>, ggml_tensor*> inputs;
    for (const OpRecord& r : ops) {
        const std::vector<int64_t> key(r.ne1, r.ne1 + 4);
        ggml_tensor*& x = inputs[key];
        if (!x) x = ggml_new_tensor_4d(g.ctx_in, GGML_TYPE_F32, r.ne1[0], r.ne1[1], r.ne1[2], r.ne1[3]);
        if (r.op == GGML_OP_MUL_MAT_ID && !g.idx.count(r.il))
            g.idx[r.il] = ggml_new_tensor_2d(g.ctx_in, GGML_TYPE_I32, top_k, n_tok);
    }
    g.buf = ggml_backend_alloc_ctx_tensors_from_buft(
        g.ctx_in, ggml_backend_buffer_get_type(ops.front().weight->buffer));
    if (!g.buf) {
        std::fprintf(stderr, "verify-phase-breakdown: class input buffer: expected an allocation, got null\n");
        std::exit(1);
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& kv : inputs) {
        std::vector<float> data((size_t)ggml_nelements(kv.second));
        for (float& f : data) f = nd(rng);
        ggml_backend_tensor_set(kv.second, data.data(), 0, ggml_nbytes(kv.second));
    }
    for (const OpRecord& r : ops) {
        const std::vector<int64_t> key(r.ne1, r.ne1 + 4);
        ggml_tensor* out = r.op == GGML_OP_MUL_MAT
            ? ggml_mul_mat(g.ctx, r.weight, inputs[key])
            : ggml_mul_mat_id(g.ctx, r.weight, inputs[key], g.idx[r.il]);
        ggml_build_forward_expand(g.gf, out);
    }
    return g;
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    const char* env = std::getenv("QWEN36_MODEL_PATH");
    const std::string path = env ? env : "models/Qwen3.6-35B-A3B-MTP-UD-Q2_K_XL.gguf";
    const int rounds = std::getenv("VP_ROUNDS") ? std::atoi(std::getenv("VP_ROUNDS")) : 40;
    const bool slice_head = std::getenv("VP_SLICE") != nullptr;
    std::vector<int> ks = {1, 2, 3, 4, 8};
    if (const char* e = std::getenv("VP_KS")) {
        ks.clear();
        for (const char* c = e; *c; c = std::strchr(c, ',') ? std::strchr(c, ',') + 1 : "")
            ks.push_back(std::atoi(c));
    }
    const int max_k = *std::max_element(ks.begin(), ks.end());
    const int n_positions = 16;
    const int position_stride = 6;
    const int n_gen = n_positions * position_stride + max_k;
    const uint32_t CTX = 2048;

    register_builtin_models();
    Model model;
    model.load_metadata(path);
    model.load_tensors();
    const auto& meta = model.get_metadata();
    auto fp = create_forward_pass(model, &meta, CTX, 1);
    ggml_backend_sched_t sched = model.get_scheduler();
    Tokenizer* tok = model.get_tokenizer();
    const size_t vocab = meta.vocab_size;

    const std::string user = std::getenv("VP_PROMPT") ? std::getenv("VP_PROMPT")
        : "Write a detailed story about a lighthouse keeper who finds a message in a bottle.";
    const std::vector<int32_t> prompt = tok->encode(
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");

    DeltaNetState* dn = fp->snapshot_recurrent();
    if (!dn) {
        std::fprintf(stderr, "verify-phase-breakdown: expected a hybrid recipe with recurrent "
                             "state, actual: snapshot_recurrent() is null (%s)\n", path.c_str());
        return 1;
    }

    auto argmax = [&](const std::vector<float>& logits) {
        const auto b = logits.end() - (long)vocab;
        return (int32_t)(std::max_element(b, logits.end()) - b);
    };

    // The model's own greedy continuation: the tokens a verify would actually see.
    int32_t next = argmax(fp->run_prefill(prompt, 0, 0, sched));
    std::vector<int32_t> gen;
    struct Position { int pos; CheckpointId cp; int gen_i; };
    std::vector<Position> positions;
    for (int i = 0; i < n_gen; ++i) {
        if (i % position_stride == 0 && (int)positions.size() < n_positions)
            positions.push_back({(int)fp->get_cache_pos(0), dn->checkpoint(0), i});
        gen.push_back(next);
        next = argmax(fp->run_prefill({next}, (int)fp->get_cache_pos(0), 0, sched));
    }
    std::fprintf(stderr, "prompt %zu tokens; text: %s\n", prompt.size(),
                 tok->decode(std::vector<int32_t>(gen.begin(), gen.begin() + 40)).c_str());

    auto rewind = [&](const Position& p) {
        dn->restore(p.cp);
        fp->set_cache_pos((uint32_t)p.pos, 0);
    };
    auto window_at = [&](const Position& p, int K) {
        return std::vector<int32_t>(gen.begin() + p.gen_i, gen.begin() + p.gen_i + K);
    };

    // Real routes at each position, and their overlap. A window's first K rows are
    // causal, so the max_k capture also holds every shorter window's routes.
    fp->set_slice_prefill_head(false);
    std::vector<Routes> routes_at;
    for (const Position& p : positions) {
        rewind(p);
        g_routes.clear();
        ggml_backend_sched_set_eval_callback(sched, capture_routes_cb, nullptr);
        fp->run_prefill(window_at(p, max_k), p.pos, 0, sched);
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        routes_at.push_back(g_routes);
    }
    const int top_k = g_top_k;

    // Graphs of each op class at each K.
    std::map<int, std::map<std::string, std::vector<OpRecord>>> class_ops;
    std::map<std::string, size_t> class_bytes;
    for (int K : ks) {
        const Position& p = positions[0];
        ggml_backend_sched_reset(sched);
        ggml_cgraph* gf = fp->build_prefill_graph(window_at(p, K), p.pos, 0);
        for (const OpRecord& r : weight_ops(gf)) {
            class_ops[K][r.cls].push_back(r);
            if (K == ks.front()) class_bytes[r.cls] += ggml_nbytes(r.weight);
        }
    }
    std::map<int, std::map<std::string, ClassGraph>> graphs;
    for (auto& byk : class_ops)
        for (auto& c : byk.second)
            graphs[byk.first][c.first] = build_class_graph(c.second, top_k, byk.first);

    auto set_routes = [&](ClassGraph& g, const Routes& routes, int K, bool same) {
        for (auto& kv : g.idx) {
            const std::vector<int32_t>& all = routes.at(kv.first);
            std::vector<int32_t> rows((size_t)top_k * K);
            for (int row = 0; row < K; ++row)
                for (int e = 0; e < top_k; ++e)
                    rows[(size_t)row * top_k + e] = all[(size_t)(same ? 0 : row) * top_k + e];
            ggml_backend_tensor_set(kv.second, rows.data(), 0, rows.size() * sizeof(int32_t));
        }
    };
    auto run_class = [&](ClassGraph& g) {
        ggml_backend_sched_reset(sched);
        // These graphs are reused across shapes, and the scheduler may have freed the
        // buffer the last run placed their outputs in: a stale pointer would crash it.
        for (int n = 0; n < ggml_graph_n_nodes(g.gf); ++n) {
            ggml_tensor* t = ggml_graph_node(g.gf, n);
            t->buffer = nullptr;
            t->data   = nullptr;
        }
        if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
            std::fprintf(stderr, "verify-phase-breakdown: class graph alloc: expected success, got failure\n");
            std::exit(1);
        }
        const auto t0 = Clock::now();
        ggml_backend_sched_graph_compute(sched, g.gf);
        ggml_backend_sched_synchronize(sched);
        return ms_since(t0);
    };

    std::map<int, std::vector<double>> plain;
    std::map<int, std::map<std::string, std::vector<double>>> times, times_same;
    for (int round = 0; round < rounds + 2; ++round) {
        const Position& p = positions[(size_t)round % positions.size()];
        const Routes& routes = routes_at[(size_t)round % positions.size()];
        for (size_t r = 0; r < ks.size(); ++r) {
            const int K = ks[(r + (size_t)round) % ks.size()];

            fp->set_slice_prefill_head(slice_head);
            rewind(p);
            ggml_backend_sched_reset(sched);
            ggml_cgraph* gf = fp->build_prefill_graph(window_at(p, K), p.pos, 0);
            ggml_backend_sched_alloc_graph(sched, gf);
            fp->set_prefill_inputs(gf, window_at(p, K), p.pos);
            const auto t0 = Clock::now();
            ggml_backend_sched_graph_compute(sched, gf);
            ggml_backend_sched_synchronize(sched);
            if (round >= 2) plain[K].push_back(ms_since(t0));

            for (auto& c : graphs[K]) {
                set_routes(c.second, routes, K, false);
                const double d = run_class(c.second);
                if (round >= 2) times[K][c.first].push_back(d);
                if (c.second.idx.empty() || K == 1) continue;
                set_routes(c.second, routes, K, true);
                const double s = run_class(c.second);
                if (round >= 2) times_same[K][c.first].push_back(s);
            }
        }
    }

    std::printf("\nmodel %s, %d rounds over %d positions from pos %d\n", path.c_str(), rounds,
                n_positions, positions[0].pos);

    std::printf("\nclass alone, median ms per verify (weights MiB, all layers)\n%-20s %8s", "class", "MiB");
    for (int K : ks) std::printf(" %8s", ("K=" + std::to_string(K)).c_str());
    std::printf("\n");
    std::map<int, double> sum;
    for (const auto& cb : class_bytes) {
        std::printf("%-20s %8.0f", cb.first.c_str(), cb.second / (1024.0 * 1024.0));
        for (int K : ks) {
            const double m = med(times[K][cb.first]);
            sum[K] += m;
            std::printf(" %8.2f", m);
        }
        std::printf("\n");
    }
    std::printf("%-20s %8s", "sum of classes", "");
    for (int K : ks) std::printf(" %8.2f", sum[K]);
    std::printf("\n%-20s %8s", "plain verify", "");
    for (int K : ks) std::printf(" %8.2f", med(plain[K]));
    std::printf("\n%-20s %8s", "remainder", "");
    for (int K : ks) std::printf(" %8.2f", med(plain[K]) - sum[K]);
    std::printf("\n");

    std::printf("\nexperts with every token on token 0's routes (a ceiling for sharing reads)\n");
    for (const auto& byk : times_same)
        for (const auto& c : byk.second)
            std::printf("K=%d %-18s real %7.2f  same-routes %7.2f\n", byk.first, c.first.c_str(),
                        med(times[byk.first][c.first]), med(c.second));

    std::printf("\nexpert reads per verify, all layers (real routes)\n");
    std::printf("K  reads  distinct  shared\n");
    for (int K : ks) {
        double reads = 0, distinct = 0;
        for (const Routes& routes : routes_at)
            for (const auto& kv : routes) {
                const std::set<int32_t> uniq(kv.second.begin(), kv.second.begin() + top_k * K);
                reads += top_k * K;
                distinct += (double)uniq.size();
            }
        const double n = (double)routes_at.size();
        std::printf("%d  %5.0f  %8.1f  %5.1f%%\n", K, reads / n, distinct / n,
                    100.0 * (1.0 - distinct / reads));
    }

    // The class graphs hold Metal buffers the scheduler has seen; nothing here is
    // needed after the report, so skip a teardown ordering that has nothing to prove.
    std::fflush(stdout);
    std::_Exit(0);
}
