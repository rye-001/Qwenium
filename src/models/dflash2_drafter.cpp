#include "dflash2_drafter.h"
#include <optional>

#include "../engine/graph_compute.h"
#include "../engine/ready_scales.h"
#include "../layers/attention.h"
#include "../layers/ffn.h"
#include "../loader/gguf_loader.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace {

constexpr uint32_t kBlockRows = 8;   // rows of a pass; a drafter trained on longer blocks runs on the first 8
constexpr size_t   kGraphNodes = 4096;

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("dflash2: " + what + " expected " + expected + ", actual " + actual);
}
void expect_eq(const std::string& what, uint64_t expected, uint64_t actual) {
    if (expected != actual) refuse(what, std::to_string(expected), std::to_string(actual));
}

std::string shape_str(const std::vector<uint64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
}

std::vector<uint32_t> read_layers(const ModelMetadata& meta) {
    const std::string key = "dflash.target_layers";
    if (!meta.raw_kv.contains(key)) refuse("key '" + key + "'", "a layer list", "absent");
    try {
        return meta.raw_kv.get_uint32_array(key);
    } catch (const std::runtime_error&) {
        std::vector<uint32_t> out;
        for (int32_t v : meta.raw_kv.get_int32_array(key)) {
            if (v < 0) refuse("key '" + key + "'", "non-negative entries", std::to_string(v));
            out.push_back(static_cast<uint32_t>(v));
        }
        return out;
    }
}

// The drafter's scheduler is not attached to the expert store and its weights are dense: a
// "moe_slot" node would stop at nobody and read past a cache (--expert-cache-gb, stage 5b).
void refuse_streamed_nodes(const ggml_cgraph* gf) {
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph*>(gf)); ++i)
        if (std::strncmp(ggml_graph_node(const_cast<ggml_cgraph*>(gf), i)->name, "moe_slot", 8) == 0)
            refuse("the drafter's graph", "no moe_slot node (it has no experts)",
                   std::string("node ") + ggml_graph_node(const_cast<ggml_cgraph*>(gf), i)->name);
}

}  // namespace

Dflash2Config check_dflash2(const ModelMetadata& meta, const DraftTargetShape& target) {
    if (meta.architecture != "dflash")
        refuse("general.architecture", "'dflash'", "'" + meta.architecture + "'");
    const auto& kv = meta.raw_kv;
    auto u32 = [&](const std::string& k) {
        if (!kv.contains("dflash." + k)) refuse("key 'dflash." + k + "'", "present", "absent");
        return kv.get_uint32("dflash." + k);
    };
    auto f32 = [&](const std::string& k) {
        if (!kv.contains("dflash." + k)) refuse("key 'dflash." + k + "'", "present", "absent");
        return kv.get_float("dflash." + k);
    };
    if (!meta.tensor_inventory.count("selector_hidden.weight"))
        refuse("tensor 'selector_hidden.weight' (the DFlash2 selector)", "present", "absent");

    // What the format means by an absent key: the layer input, a block that sees itself whole, a head turned whole.
    const std::string tap = kv.get_string_opt("dflash.target_feature_tap").value_or("layer_input");
    if (tap != "layer_input" && tap != "attn_input")
        refuse("key 'dflash.target_feature_tap'", "'layer_input' or 'attn_input'", "'" + tap + "'");

    Dflash2Config c;
    c.tap       = tap == "attn_input" ? FeatureTapKind::AttnInput : FeatureTapKind::LayerInput;
    c.causal    = kv.get_bool_opt("dflash.attention.causal").value_or(false);
    c.n_layers  = u32("block_count");
    c.n_embd    = u32("embedding_length");
    c.n_ff      = u32("feed_forward_length");
    c.n_head    = u32("attention.head_count");
    c.n_head_kv = u32("attention.head_count_kv");
    c.head_dim  = u32("attention.key_length");
    c.block     = kBlockRows;
    c.window    = u32("attention.sliding_window");
    c.kernel    = u32("conv_kernel_size");
    c.group     = u32("conv_group_size");
    c.rank      = u32("selector_rank");
    c.top_k     = u32("selector_top_k");
    c.ctx_train = u32("context_length");
    c.freq_base = f32("rope.freq_base");
    c.eps       = f32("attention.layer_norm_rms_epsilon");
    if (!kv.contains("tokenizer.ggml.mask_token_id"))
        refuse("key 'tokenizer.ggml.mask_token_id'", "present", "absent");
    c.mask_token = static_cast<int32_t>(kv.get_uint32("tokenizer.ggml.mask_token_id"));

    if (u32("block_size") < kBlockRows)
        refuse("key 'dflash.block_size'", std::to_string(kBlockRows) + " or more", std::to_string(u32("block_size")));
    expect_eq("key 'dflash.attention.value_length'", c.head_dim, u32("attention.value_length"));
    if (kv.contains("dflash.rope.dimension_count"))
        expect_eq("key 'dflash.rope.dimension_count'", c.head_dim, u32("rope.dimension_count"));
    if (kv.contains("dflash.logit_scale") && kv.get_float("dflash.logit_scale") != 1.0f)
        refuse("key 'dflash.logit_scale'", "1", std::to_string(kv.get_float("dflash.logit_scale")));
    if (c.kernel == 0 || c.group == 0 || c.n_embd % c.group != 0)
        refuse("key 'dflash.conv_group_size'", "a divisor of the hidden size", std::to_string(c.group));

    expect_eq("hidden size (dflash.embedding_length vs the target's)", target.n_embd, c.n_embd);
    if (target.vocab == 0) refuse("target vocabulary size", "> 0", "0");
    c.target_layers = read_layers(meta);
    if (c.target_layers.empty()) refuse("key 'dflash.target_layers'", "a non-empty list", "empty");
    for (uint32_t l : c.target_layers)
        if (l >= target.n_layers)
            refuse("key 'dflash.target_layers'", "layers < " + std::to_string(target.n_layers), std::to_string(l));

    const uint64_t H = c.n_embd, V = target.vocab, D = c.head_dim;
    const uint64_t kvd = D * c.n_head_kv, qd = D * c.n_head, proj = 2 * c.kernel * (H / c.group);
    auto need = [&](const std::string& name, std::vector<uint64_t> shape) {
        auto it = meta.tensor_inventory.find(name);
        if (it == meta.tensor_inventory.end()) refuse("tensor '" + name + "'", shape_str(shape), "absent");
        std::vector<uint64_t> got = it->second.shape;
        while (got.size() > shape.size() && got.back() == 1) got.pop_back();
        if (got != shape) refuse("tensor '" + name + "' shape", shape_str(shape), shape_str(got));
    };
    need("fc.weight", {H * c.target_layers.size(), H});
    need("enc.output_norm.weight", {H});
    need("output_norm.weight", {H});
    need("selector_hidden.weight", {H, c.rank});
    need("selector_predecessor.weight", {c.rank, V});
    need("selector_successor.weight", {c.rank, V});
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        need(b + "attn_norm.weight", {H});
        need(b + "attn_q.weight", {H, qd});
        need(b + "attn_k.weight", {H, kvd});
        need(b + "attn_v.weight", {H, kvd});
        need(b + "attn_output.weight", {qd, H});
        need(b + "attn_q_norm.weight", {D});
        need(b + "attn_k_norm.weight", {D});
        need(b + "attn_conv_base", {H, c.kernel, 2});
        need(b + "attn_conv_proj.weight", {H, proj});
        need(b + "ffn_conv_base", {H, c.kernel, 2});
        need(b + "ffn_conv_proj.weight", {H, proj});
        need(b + "ffn_norm.weight", {H});
        need(b + "ffn_gate.weight", {H, c.n_ff});
        need(b + "ffn_up.weight", {H, c.n_ff});
        need(b + "ffn_down.weight", {c.n_ff, H});
    }
    return c;
}

static DraftTargetShape draft_target_shape(const ModelMetadata& m) {
    return {m.embedding_length, m.vocab_size, m.block_count - m.nextn_predict_layers()};
}

Dflash2Config probe_dflash2(const std::string& path, const ModelMetadata& target) {
    if (!std::ifstream(path, std::ios::binary))
        refuse("drafter file '" + path + "'", "a readable file", "absent or unreadable");
    try {
        GGUFLoader loader;
        loader.load_model(path, /*validate_as_text_model=*/false);
        ModelMetadata meta;
        loader.extract_metadata(meta);
        return check_dflash2(meta, draft_target_shape(target));
    } catch (const std::exception& e) {
        throw std::runtime_error("drafter file '" + path + "': " + e.what());
    }
}

uint64_t estimate_dflash2_bytes(const std::string& path, const ModelMetadata& target, uint32_t n_slots) {
    try {
        GGUFLoader loader;
        loader.load_model(path, /*validate_as_text_model=*/false);
        ModelMetadata meta;
        loader.extract_metadata(meta);
        const Dflash2Config c = check_dflash2(meta, draft_target_shape(target));
        uint64_t weights = 0;
        for (const auto& [name, tm] : meta.tensor_inventory) {
            uint64_t elems = 1;
            for (uint64_t d : tm.shape) elems *= d;
            const uint64_t row = tm.shape.empty() ? 1 : tm.shape[0];
            weights += ggml_row_size(tm.type, static_cast<int64_t>(row)) * (elems / row);
        }
        const uint64_t ring_rows = c.window + 256;                       // Dflash2Drafter::ring_rows()
        const uint64_t kv_rows = ring_rows + c.block;
        const uint64_t kv = 2ull * c.n_layers * static_cast<uint64_t>(c.head_dim) * c.n_head_kv * kv_rows * n_slots * 2;  // F16 K and V
        const ShortHead head = ShortHead::of(target.vocab_size);
        const uint64_t head_ids = head.whole() ? 0 : head.rows() * sizeof(int32_t);
        const uint64_t features = static_cast<uint64_t>(c.target_layers.size()) * target.embedding_length * ring_rows * n_slots * 2;  // F16
        return weights + kv + head_ids + features;
    } catch (const std::exception& e) {
        throw std::runtime_error("drafter file '" + path + "': " + e.what());
    }
}

DraftGuess walk_selector(const std::vector<int32_t>& cand, const std::vector<float>& scores,
                         uint32_t top_k, uint32_t n_pos, const SelectorDraw* draw) {
    if (top_k == 0 || cand.size() != static_cast<size_t>(top_k) * n_pos ||
        scores.size() != static_cast<size_t>(top_k) * top_k * n_pos)
        refuse("selector sizes (cand, scores)",
               std::to_string(top_k * n_pos) + ", " + std::to_string(top_k * top_k * n_pos),
               std::to_string(cand.size()) + ", " + std::to_string(scores.size()));
    if (draw && (!draw->rng || !(draw->temperature > 0.0f)))
        refuse("selector draw (generator, temperature)", "a generator and temperature > 0",
               std::string(draw->rng ? "a generator" : "no generator") + ", temperature " + std::to_string(draw->temperature));
    DraftGuess g;
    uint32_t prev = 0;        // the predecessor the best path chose
    uint32_t prev_drawn = 0;  // the predecessor the drawn path chose
    for (uint32_t i = 0; i < n_pos; ++i) {
        const float* row = scores.data() + static_cast<size_t>(i) * top_k * top_k + static_cast<size_t>(prev) * top_k;
        const uint32_t best = static_cast<uint32_t>(std::max_element(row, row + top_k) - row);
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) sum += std::exp(row[k] - row[best]);
        const int32_t* ids = cand.data() + static_cast<size_t>(i) * top_k;
        if (!draw) {
            g.tokens.push_back(ids[best]);
            g.probs.push_back(1.0f / sum);
            prev = best;
            continue;
        }
        g.plan.push_back(1.0f / sum);
        prev = best;
        const float* drow = scores.data() + static_cast<size_t>(i) * top_k * top_k + static_cast<size_t>(prev_drawn) * top_k;
        qinf::TokenDist q = qinf::softmax_dist(ids, drow, top_k, draw->temperature);
        const int32_t token = qinf::dist_draw(q, qinf::uniform01(*draw->rng));
        g.tokens.push_back(token);
        g.probs.push_back(static_cast<float>(qinf::dist_prob(q, token)));
        for (uint32_t k = 0; k < top_k; ++k)
            if (ids[k] == token) { prev_drawn = k; break; }
        g.spread.push_back(std::move(q));
    }
    return g;
}

// ── The part of the output head a guess scores ───────────────────────────────

ShortHead ShortHead::of(uint32_t vocab) {
    if (vocab <= kFirst + kLast) return {vocab, vocab, 0};
    return {vocab, kFirst, kLast};
}

bool ShortHead::covers(int32_t token) const {
    if (token < 0 || static_cast<uint32_t>(token) >= vocab) return false;
    return static_cast<uint32_t>(token) < first || static_cast<uint32_t>(token) >= vocab - last;
}

GuessWords build_guess_words(ggml_context* ctx, ggml_tensor* output, ggml_tensor* guess, const ShortHead& head,
                             ggml_tensor* head_ids, bool whole_head, uint32_t top_k, const ShortListHead& list) {
    const int64_t K = top_k, P = guess->ne[1];
    const auto rows_of = [&](ggml_tensor* t, uint32_t from, uint32_t count) {
        return ggml_view_2d(ctx, t, t->ne[0], count, t->nb[1], from * t->nb[1]);
    };
    const auto score_rows = [&](uint32_t from, uint32_t count) { return ggml_mul_mat(ctx, rows_of(output, from, count), guess); };
    ggml_tensor* scores = nullptr;      // [rows scored, P]
    ggml_tensor* listed = nullptr;      // the token id of each, per blank; null: the row says it
    if (list) {
        const uint32_t from_list = whole_head ? head.vocab : head.first;
        ShortListHead part = list;
        part.rough = rows_of(list.rough, 0, from_list);
        const ShortListScores s = build_short_list_head(ctx, part, rows_of(output, 0, from_list), guess);
        scores = s.scores;
        listed = s.ids;
        if (from_list < head.vocab) {   // the special tokens at the end are few: no list
            ggml_tensor* ids = ggml_view_1d(ctx, head_ids, head.last, head.first * head_ids->nb[1]);
            scores = ggml_concat(ctx, scores, score_rows(head.vocab - head.last, head.last), 0);
            listed = ggml_concat(ctx, listed, ggml_repeat_4d(ctx, ids, head.last, P, 1, 1), 0);
        }
    } else {
        scores = whole_head ? ggml_mul_mat(ctx, output, guess)
            : ggml_concat(ctx, score_rows(0, head.first), score_rows(head.vocab - head.last, head.last), 0);
    }
    const int64_t V = scores->ne[0];
    GuessWords best;
    best.ids = ggml_top_k(ctx, scores, static_cast<int>(K));                        // rows of `scores`
    best.scores = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, scores, 1, V, P), best.ids), K, P);
    if (listed)
        best.ids = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, listed, 1, V, P), best.ids), K, P);
    else if (!whole_head)
        best.ids = ggml_reshape_2d(ctx, ggml_get_rows(ctx, head_ids, ggml_reshape_1d(ctx, best.ids, K * P)), K, P);
    return best;
}

// ── Construction ─────────────────────────────────────────────────────────────

Dflash2Drafter::Dflash2Drafter(const std::string& path, const Model& target, uint32_t n_slots)
    : target_(&target), n_slots_(n_slots) {
    if (n_slots == 0) refuse("parameter 'n_slots'", "> 0", "0");
    load(path, target);

    ring_rows_ = ring_rows();
    kv_rows_ = ring_rows_ + cfg_.block;
    ggml_backend_t main = target.has_metal_backend() ? target.get_backend_metal() : target.get_backend_cpu();
    const int64_t kvd = static_cast<int64_t>(cfg_.head_dim) * cfg_.n_head_kv;
    ggml_init_params ip{ggml_tensor_overhead() * (2 * cfg_.n_layers + 1), nullptr, true};
    kv_ctx_ = ggml_init(ip);
    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        kv_k_.push_back(ggml_new_tensor_2d(kv_ctx_, GGML_TYPE_F16, kvd, static_cast<int64_t>(kv_rows_) * n_slots));
        kv_v_.push_back(ggml_new_tensor_2d(kv_ctx_, GGML_TYPE_F16, kvd, static_cast<int64_t>(kv_rows_) * n_slots));
    }
    kv_buf_ = ggml_backend_alloc_ctx_tensors(kv_ctx_, main);
    if (!kv_buf_) refuse("K/V buffer", "allocated", "null");
    ggml_backend_buffer_clear(kv_buf_, 0);
    kv_lo_.assign(n_slots, UINT32_MAX);
    whole_left_.assign(n_slots, 0);

    if (target.has_metal_backend()) {
        ggml_backend_t backends[] = {target.get_backend_metal(), target.get_backend_cpu()};
        sched_ = ggml_backend_sched_new(backends, nullptr, 2, kGraphNodes, true, false);
    } else {
        ggml_backend_t backends[] = {target.get_backend_cpu()};
        sched_ = ggml_backend_sched_new(backends, nullptr, 1, kGraphNodes, false, false);
    }
    if (!sched_) refuse("scheduler", "created", "null");
    graph_mem_.resize(ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false));
}

Dflash2Drafter::~Dflash2Drafter() {
    if (sched_) ggml_backend_sched_free(sched_);
    if (kv_buf_) ggml_backend_buffer_free(kv_buf_);
    if (kv_ctx_) ggml_free(kv_ctx_);
    if (weights_buf_) ggml_backend_buffer_free(weights_buf_);
    if (weights_ctx_) ggml_free(weights_ctx_);
}

void Dflash2Drafter::load(const std::string& path, const Model& target) {
    GGUFLoader loader;
    loader.load_model(path, /*validate_as_text_model=*/false);
    ModelMetadata meta;
    loader.extract_metadata(meta);

    const DraftTargetShape shape = draft_target_shape(target.get_metadata());
    cfg_ = check_dflash2(meta, shape);
    if (!target.get_token_embedding_weight() || !target.get_output_weight())
        refuse("target token embedding and output head", "loaded", "absent");
    if (target.get_output_weight()->ne[1] != static_cast<int64_t>(shape.vocab))
        refuse("target output head rows", std::to_string(shape.vocab),
               std::to_string(target.get_output_weight()->ne[1]));

    ggml_init_params ip{ggml_tensor_overhead() * (meta.tensor_inventory.size() + 2), nullptr, true};
    weights_ctx_ = ggml_init(ip);
    if (!weights_ctx_) refuse("weights context", "created", "null");
    std::unordered_map<std::string, ggml_tensor*> tensors;
    loader.load_tensor_metadata(weights_ctx_, tensors);
    // Its matrices meet as few tokens at once as a check does.
    std::unordered_set<std::string> written_out;
    if (target.ready_scales())
        for (auto& [name, t] : tensors)
            if (qinf::engine::takes_ready_scales(t)) {
                qinf::engine::retype_for_ready_scales(t);
                written_out.insert(name);
            }
    // With the weights, not with the K/V: reserve() clears that buffer.
    head_ = ShortHead::of(shape.vocab);
    if (!head_.whole()) head_ids_ = ggml_new_tensor_2d(weights_ctx_, GGML_TYPE_I32, 1, head_.rows());
    ggml_backend_t backend = target.has_metal_backend() ? target.get_backend_metal() : target.get_backend_cpu();
    weights_buf_ = ggml_backend_alloc_ctx_tensors(weights_ctx_, backend);
    if (!weights_buf_) refuse("weights buffer", "allocated", "null");
    for (auto& [name, t] : tensors) {
        if (written_out.count(name)) qinf::engine::set_with_ready_scales(t, loader.get_tensor_data(name));
        else                         ggml_backend_tensor_set(t, loader.get_tensor_data(name), 0, ggml_nbytes(t));
    }
    if (head_ids_) {
        std::vector<int32_t> ids(head_.rows());
        for (uint32_t row = 0; row < head_.rows(); ++row) ids[row] = head_.token_at(row);
        ggml_backend_tensor_set(head_ids_, ids.data(), 0, ids.size() * sizeof(int32_t));
    }

    auto req = [&](const std::string& n) {
        auto it = tensors.find(n);
        if (it == tensors.end()) refuse("tensor '" + n + "'", "loaded", "absent");
        return it->second;
    };
    fc_ = req("fc.weight");
    enc_norm_ = req("enc.output_norm.weight");
    out_norm_ = req("output_norm.weight");
    sel_hidden_ = req("selector_hidden.weight");
    sel_prev_ = req("selector_predecessor.weight");
    sel_next_ = req("selector_successor.weight");
    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        layers_.push_back(Layer{
            req(b + "attn_norm.weight"), req(b + "attn_q.weight"), req(b + "attn_k.weight"),
            req(b + "attn_v.weight"), req(b + "attn_output.weight"), req(b + "attn_q_norm.weight"),
            req(b + "attn_k_norm.weight"), req(b + "attn_conv_base"), req(b + "attn_conv_proj.weight"),
            req(b + "ffn_conv_base"), req(b + "ffn_conv_proj.weight"), req(b + "ffn_norm.weight"),
            req(b + "ffn_gate.weight"), req(b + "ffn_up.weight"), req(b + "ffn_down.weight")});
    }
}

size_t Dflash2Drafter::weight_bytes() const { return ggml_backend_buffer_get_size(weights_buf_); }
size_t Dflash2Drafter::kv_bytes() const { return ggml_backend_buffer_get_size(kv_buf_); }
size_t Dflash2Drafter::compute_bytes() const {
    size_t n = 0;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched_); ++i)
        n += ggml_backend_sched_get_buffer_size(sched_, ggml_backend_sched_get_backend(sched_, i));
    return n;
}

// ── Projection: feature rows → this drafter's K/V ────────────────────────────

namespace {

ggml_tensor* new_input(ggml_context* ctx, ggml_cgraph* gf, ggml_type type, int64_t n0, int64_t n1 = 1) {
    ggml_tensor* t = ggml_new_tensor_2d(ctx, type, n0, n1);
    ggml_set_input(t);
    ggml_build_forward_expand(gf, t);
    return t;
}

struct Graph {
    ggml_context* ctx;
    ggml_cgraph*  gf;
    Graph(std::vector<uint8_t>& mem) {
        ggml_init_params ip{mem.size(), mem.data(), true};
        ctx = ggml_init(ip);
        if (!ctx) refuse("graph context", "created", "null");
        gf = ggml_new_graph_custom(ctx, kGraphNodes, false);
    }
    ~Graph() { ggml_free(ctx); }
    ggml_tensor* input(ggml_type type, int64_t n0, int64_t n1 = 1) { return new_input(ctx, gf, type, n0, n1); }
};

void compute(ggml_backend_sched_t sched, ggml_cgraph* gf, const char* what) {
    qinf::engine::require_compute_success(ggml_backend_sched_graph_compute(sched, gf), what);
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// The projection nodes for feature rows [first, end) of `slot`: K and V rows written into this drafter's
// K/V by `set_rows`. The host arrays for the three inputs are filled by upload_project, after the graph is allocated.
Dflash2Drafter::ProjectNodes Dflash2Drafter::build_project(ggml_context* ctx, ggml_cgraph* gf, uint32_t slot,
                                                          uint32_t first, uint32_t end, const FeatureRing& features) {
    const int64_t m = end - first;
    const int64_t D = cfg_.head_dim, Hkv = cfg_.n_head_kv;
    ProjectNodes pn;
    pn.src = new_input(ctx, gf, GGML_TYPE_I32, m);   // feature ring columns (get_rows)
    pn.dst = new_input(ctx, gf, GGML_TYPE_I64, m);   // this K/V ring's columns
    pn.pos = new_input(ctx, gf, GGML_TYPE_I32, m);

    ggml_tensor* cat = nullptr;
    for (uint32_t k = 0; k < features.n_layers(); ++k) {
        ggml_tensor* rows = ggml_get_rows(ctx, features.layer(k), pn.src);   // F32
        cat = cat ? ggml_concat(ctx, cat, rows, 0) : rows;
    }
    ggml_tensor* enc = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, fc_, cat), cfg_.eps), enc_norm_);

    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        const Layer& L = layers_[i];
        ggml_tensor* K = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, enc), D, Hkv, m);
        K = ggml_mul(ctx, ggml_rms_norm(ctx, K, cfg_.eps), L.k_norm);
        K = ggml_rope_ext(ctx, K, pn.pos, nullptr, static_cast<int>(D), GGML_ROPE_TYPE_NEOX,
                          static_cast<int>(cfg_.ctx_train), cfg_.freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor* kw = ggml_set_rows(ctx, kv_k_[i], ggml_reshape_2d(ctx, K, D * Hkv, m), pn.dst);
        ggml_tensor* vw = ggml_set_rows(ctx, kv_v_[i], ggml_mul_mat(ctx, L.v, enc), pn.dst);
        ggml_build_forward_expand(gf, kw);
        ggml_build_forward_expand(gf, vw);
        pn.k_written.push_back(kw);
        pn.v_written.push_back(vw);
    }

    pn.d.resize(m); pn.s.resize(m); pn.p.resize(m);
    for (int64_t r = 0; r < m; ++r) {
        const uint32_t at = first + static_cast<uint32_t>(r);
        pn.s[r] = static_cast<int32_t>(features.column(slot, at));
        pn.d[r] = static_cast<int64_t>(slot) * kv_rows_ + at % ring_rows_;
        pn.p[r] = static_cast<int32_t>(at);
    }
    return pn;
}

void Dflash2Drafter::upload_project(const ProjectNodes& pn) {
    const int64_t m = static_cast<int64_t>(pn.s.size());
    ggml_backend_tensor_set(pn.src, pn.s.data(), 0, m * sizeof(int32_t));
    ggml_backend_tensor_set(pn.dst, pn.d.data(), 0, m * sizeof(int64_t));
    ggml_backend_tensor_set(pn.pos, pn.p.data(), 0, m * sizeof(int32_t));
}

void Dflash2Drafter::project(uint32_t slot, uint32_t first, uint32_t end, const FeatureRing& features) {
    Graph g(graph_mem_);
    const ProjectNodes pn = build_project(g.ctx, g.gf, slot, first, end, features);
    refuse_streamed_nodes(g.gf);
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, g.gf)) refuse("projection graph allocation", "ok", "failed");
    upload_project(pn);
    compute(sched_, g.gf, "dflash2 projection");
}

void Dflash2Drafter::set_short_list(const ShortListHead& head) {
    if (!head.down || !head.rough) refuse("short list 'head'", "its tensors", "null");
    if (compute_bytes() != 0) refuse("short list", "before reserve()", "after");
    if (head.rough->ne[1] != static_cast<int64_t>(head_.vocab))
        refuse("short list words", std::to_string(head_.vocab), std::to_string(head.rough->ne[1]));
    if (!target_->has_metal_backend() || !short_list_supported(target_->get_backend_metal(), target_->get_output_weight()))
        refuse("short list output head", "a type the backend scores by listed rows (q6_K on Metal)",
               ggml_type_name(target_->get_output_weight()->type));
    short_list_ = head;
    short_list_.margin = nullptr;
    short_list_.n_list = std::min<int32_t>(kListWords, static_cast<int32_t>(head_.first));
}

void Dflash2Drafter::reserve(FeatureRing& features) {
    project(0, 0, kProjectRows, features);   // a full projection alone (a long prompt's window)
    // The largest merged pass (a full projection ahead of the block pass), then the block pass alone.
    // Each with the whole head and, where there is one, the short head.
    for (const bool whole_head : {true, head_.whole()}) {
        run_block(0, 0, 0, 0, 0, features, nullptr, /*merge=*/true, 0, kProjectRows, whole_head);
        run_block(0, 0, 0, 0, 0, features, nullptr, /*merge=*/false, 0, 0, whole_head);
    }
    ggml_backend_buffer_clear(kv_buf_, 0);
    timing_ = Timing{};
}

// ── The block pass and the selector ──────────────────────────────────────────

// Each row of x is mixed with the rows before it in the block, by weights that
// come from the row itself (`dynamic`) plus a learned base: one two-tap filter
// per group of hidden channels.
ggml_tensor* Dflash2Drafter::convolve(ggml_context* ctx, ggml_tensor* x, ggml_tensor* dynamic,
                                      ggml_tensor* base, uint32_t side) const {
    const int64_t H = cfg_.n_embd, n = x->ne[1], groups = H / cfg_.group;
    ggml_tensor* out = nullptr;
    for (uint32_t tap = 0; tap < cfg_.kernel && tap < n; ++tap) {
        ggml_tensor* coeff = ggml_cont(ctx, ggml_view_2d(ctx, dynamic, groups, n, dynamic->nb[1],
                                  (side * cfg_.kernel + tap) * groups * ggml_element_size(dynamic)));
        coeff = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, coeff, 1, groups, n), cfg_.group, groups, n, 1);
        ggml_tensor* weight = ggml_add(ctx, ggml_reshape_2d(ctx, coeff, H, n),
            ggml_view_1d(ctx, base, H, (tap + side * cfg_.kernel) * H * ggml_element_size(base)));
        ggml_tensor* values = x;
        if (tap > 0)
            values = ggml_pad_ext(ctx, ggml_view_2d(ctx, x, H, n - tap, x->nb[1], 0), 0, 0, tap, 0, 0, 0, 0, 0);
        ggml_tensor* term = ggml_mul(ctx, weight, values);
        out = out ? ggml_add(ctx, out, term) : term;
    }
    return out;
}

DraftGuess Dflash2Drafter::draft(uint32_t slot, int32_t pending, uint32_t pos, FeatureRing& features,
                                 const SelectorDraw* draw) {
    if (slot >= n_slots_ || slot >= features.n_slots())
        refuse("parameter 'slot'", "< " + std::to_string(n_slots_), std::to_string(slot));
    if (features.n_layers() != cfg_.target_layers.size())
        refuse("feature ring layers", std::to_string(cfg_.target_layers.size()), std::to_string(features.n_layers()));
    if (features.width() != cfg_.n_embd)
        refuse("feature ring width", std::to_string(cfg_.n_embd), std::to_string(features.width()));
    if (features.rows() != ring_rows_)
        refuse("feature ring rows", std::to_string(ring_rows_), std::to_string(features.rows()));
    timing_ = Timing{};

    // Positions with right features: [lo, hi), below the pending token and in
    // the attention window.
    const FeatureRingRange range = features.range(slot);
    const uint32_t hi = std::min(range.hi, pos);
    uint32_t lo = std::max(range.lo, pos > cfg_.window ? pos + 1 - cfg_.window : 0u);
    const uint32_t first = std::max(lo, range.consumed);
    bool merge = false;
    uint32_t merge_first = 0;
    if (first < hi) {
        // Skipping past rows never projected (or changed) leaves a hole below.
        kv_lo_[slot] = first > range.consumed ? first : std::min(kv_lo_[slot], first);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t at = first;
        for (; hi - at > kProjectRows; at += kProjectRows) project(slot, at, at + kProjectRows, features);
        timing_.project_s = seconds_since(t0);   // the separate passes; the last one runs inside the block pass
        merge = true;
        merge_first = at;
        features.mark_consumed(slot, hi);
        timing_.rows = hi - first;
    }
    lo = std::max(lo, kv_lo_[slot]);
    if (!head_.covers(pending)) whole_left_[slot] = ShortHead::kWholeGuesses;
    const bool whole_head = head_.whole() || whole_left_[slot] > 0;
    if (whole_left_[slot] > 0) --whole_left_[slot];
    return run_block(slot, pending, pos, lo, hi, features, draw, merge, merge_first, hi, whole_head);
}

DraftGuess Dflash2Drafter::run_block(uint32_t slot, int32_t pending, uint32_t pos, uint32_t lo, uint32_t hi,
                                     const FeatureRing& features, const SelectorDraw* draw, bool merge,
                                     uint32_t merge_first, uint32_t merge_end, bool whole_head) {

    const auto t0 = std::chrono::steady_clock::now();
    const int64_t H = cfg_.n_embd, D = cfg_.head_dim, Hq = cfg_.n_head, Hkv = cfg_.n_head_kv;
    const int64_t n = cfg_.block, R = kv_rows_, K = cfg_.top_k, P = n - 1, rank = cfg_.rank;
    Graph g(graph_mem_);
    ggml_context* ctx = g.ctx;
    // Merged: the block's K/V writes take the projection's writes as their destination, so the graph
    // orders them (and the attention that reads them) after the projection.
    ProjectNodes pn;
    if (merge) pn = build_project(ctx, g.gf, slot, merge_first, merge_end, features);
    ggml_tensor* tokens = g.input(GGML_TYPE_I32, n);
    ggml_tensor* anchor = g.input(GGML_TYPE_I32, 1);
    ggml_tensor* ids_pos = g.input(GGML_TYPE_I32, n);
    ggml_tensor* block_cols = g.input(GGML_TYPE_I64, n);
    ggml_tensor* mask = g.input(GGML_TYPE_F16, R, n);

    ggml_tensor* cur = ggml_get_rows(ctx, target_->get_token_embedding_weight(), tokens);
    for (uint32_t i = 0; i < cfg_.n_layers; ++i) {
        const Layer& L = layers_[i];
        ggml_tensor* x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, cfg_.eps), L.attn_norm);
        ggml_tensor* dyn = ggml_mul_mat(ctx, L.attn_conv_proj, x);
        x = convolve(ctx, x, dyn, L.attn_conv_base, 0);

        ggml_tensor* q  = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.q, x), D, Hq, n);
        ggml_tensor* kb = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, L.k, x), D, Hkv, n);
        q  = ggml_mul(ctx, ggml_rms_norm(ctx, q, cfg_.eps), L.q_norm);
        kb = ggml_mul(ctx, ggml_rms_norm(ctx, kb, cfg_.eps), L.k_norm);
        q  = ggml_rope_ext(ctx, q, ids_pos, nullptr, static_cast<int>(D), GGML_ROPE_TYPE_NEOX,
                           static_cast<int>(cfg_.ctx_train), cfg_.freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        kb = ggml_rope_ext(ctx, kb, ids_pos, nullptr, static_cast<int>(D), GGML_ROPE_TYPE_NEOX,
                           static_cast<int>(cfg_.ctx_train), cfg_.freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        // The block's own K/V go after the ring's context rows.
        ggml_tensor* k_all = ggml_set_rows(ctx, merge ? pn.k_written[i] : kv_k_[i], ggml_reshape_2d(ctx, kb, D * Hkv, n), block_cols);
        ggml_tensor* v_all = ggml_set_rows(ctx, merge ? pn.v_written[i] : kv_v_[i], ggml_mul_mat(ctx, L.v, x), block_cols);
        auto slot_view = [&](ggml_tensor* all) {
            return ggml_view_3d(ctx, all, D, Hkv, R, D * ggml_element_size(all), all->nb[1],
                                static_cast<size_t>(slot) * R * all->nb[1]);
        };
        ggml_tensor* att = build_attn_mha(ctx, g.gf, q, slot_view(k_all), slot_view(v_all), mask, nullptr,
                                          1.0f / std::sqrt(static_cast<float>(D)), 0, static_cast<int>(i),
                                          0.0f, /*use_flash=*/true);
        ggml_tensor* out = convolve(ctx, ggml_mul_mat(ctx, L.out, att), dyn, L.attn_conv_base, 1);
        ggml_tensor* ffn_in = ggml_add(ctx, out, cur);

        ggml_tensor* f = ggml_mul(ctx, ggml_rms_norm(ctx, ffn_in, cfg_.eps), L.ffn_norm);
        ggml_tensor* fdyn = ggml_mul_mat(ctx, L.ffn_conv_proj, f);
        f = convolve(ctx, f, fdyn, L.ffn_conv_base, 0);
        f = build_ffn_swiglu(ctx, g.gf, f, L.gate, L.up, L.down, static_cast<int>(i), Phase::Prefill);
        f = convolve(ctx, f, fdyn, L.ffn_conv_base, 1);
        cur = ggml_add(ctx, f, ffn_in);
    }
    cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, cfg_.eps), out_norm_);

    // Rows 1.. of the block guess the tokens after the pending one.
    ggml_tensor* guess = ggml_view_2d(ctx, cur, H, P, cur->nb[1], cur->nb[1]);
    const GuessWords words = build_guess_words(ctx, target_->get_output_weight(), guess, head_, head_ids_, whole_head,
                                               cfg_.top_k, short_list_);
    ggml_tensor* cand  = words.ids;                                                 // I32 [K, P]
    ggml_tensor* unary = words.scores;                                              // [K, P]
    ggml_tensor* gate = ggml_mul_mat(ctx, sel_hidden_, guess);                      // [rank, P]

    // Predecessor embeddings per position: the pending token for the first,
    // the previous position's candidates for the rest.
    ggml_tensor* p0 = ggml_repeat_4d(ctx, ggml_get_rows(ctx, sel_prev_, anchor), rank, K, 1, 1);
    ggml_tensor* rest = ggml_get_rows(ctx, sel_prev_,
        ggml_cont(ctx, ggml_view_1d(ctx, cand, K * (P - 1), 0)));
    ggml_tensor* pred = ggml_reshape_3d(ctx, ggml_concat(ctx, p0, rest, 1), rank, K, P);
    ggml_tensor* cond = ggml_mul(ctx, pred,
        ggml_repeat(ctx, ggml_reshape_3d(ctx, gate, rank, 1, P), pred));
    ggml_tensor* succ = ggml_reshape_3d(ctx,
        ggml_get_rows(ctx, sel_next_, ggml_reshape_1d(ctx, cand, K * P)), rank, K, P);
    ggml_tensor* score = ggml_mul_mat(ctx, succ, cond);                             // [K, K, P]
    score = ggml_add(ctx, score, ggml_repeat(ctx, ggml_reshape_3d(ctx, unary, K, 1, P), score));

    ggml_set_output(cand);
    ggml_set_output(score);
    ggml_build_forward_expand(g.gf, cand);
    ggml_build_forward_expand(g.gf, score);

    std::vector<int32_t> in_tokens(n, cfg_.mask_token), in_pos(n);
    in_tokens[0] = pending;
    std::vector<int64_t> cols(n);
    for (int64_t i = 0; i < n; ++i) {
        in_pos[i] = static_cast<int32_t>(pos + i);
        cols[i] = static_cast<int64_t>(slot) * R + ring_rows_ + i;
    }
    // Windowed: query i sees ring rows holding positions in (pos + i - window, pos), and
    // the block's rows: up to itself in a causal drafter, else all of them.
    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    std::vector<ggml_fp16_t> m(static_cast<size_t>(R * n), drop);
    for (uint32_t p = lo; p < hi; ++p)
        for (int64_t i = 0; i < n; ++i)
            if (pos + i < static_cast<int64_t>(p) + cfg_.window)
                m[static_cast<size_t>(i * R + p % ring_rows_)] = keep;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t b = 0; b < (cfg_.causal ? i + 1 : n); ++b) m[static_cast<size_t>(i * R + ring_rows_ + b)] = keep;

    refuse_streamed_nodes(g.gf);
    ggml_backend_sched_reset(sched_);
    if (!ggml_backend_sched_alloc_graph(sched_, g.gf)) refuse("block graph allocation", "ok", "failed");
    if (merge) upload_project(pn);
    ggml_backend_tensor_set(tokens, in_tokens.data(), 0, n * sizeof(int32_t));
    ggml_backend_tensor_set(anchor, &pending, 0, sizeof(int32_t));
    ggml_backend_tensor_set(ids_pos, in_pos.data(), 0, n * sizeof(int32_t));
    ggml_backend_tensor_set(block_cols, cols.data(), 0, n * sizeof(int64_t));
    ggml_backend_tensor_set(mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
    compute(sched_, g.gf, "dflash2 block");

    std::vector<int32_t> c(static_cast<size_t>(K * P));
    std::vector<float> s(static_cast<size_t>(K * K * P));
    ggml_backend_tensor_get(cand, c.data(), 0, c.size() * sizeof(int32_t));
    ggml_backend_tensor_get(score, s.data(), 0, s.size() * sizeof(float));
    DraftGuess out = walk_selector(c, s, static_cast<uint32_t>(K), static_cast<uint32_t>(P), draw);
    if (!draw) out.lattice = {static_cast<uint32_t>(K), std::move(c), std::move(s)};
    timing_.block_s = seconds_since(t0);
    return out;
}
