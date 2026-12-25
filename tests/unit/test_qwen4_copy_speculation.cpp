// test_qwen4_copy_speculation.cpp — Qwen4's deferred commit (verify_tokens /
// commit_verified): after committing `keep` tokens, the recurrent states and the
// following decode steps match plain decode of exactly those tokens.
//
// Three references per trial, from the same base state:
//   prefill  — a plain prefill of the first `keep` tokens (same batched kernels
//              as the verify pass; bitwise when keep == K);
//   steps    — `keep` one-token decode steps (the plain decode path);
//   plus the verify logits against a plain prefill of all K tokens (bitwise).
//
// Needs the Qwen4 GGUF (QWEN4_MODEL_PATH, default under ./models); self-skips if
// absent. One model, one at a time: Metal memory is wired.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "engine/model.h"
#include "loader/tokenizer.h"
#include "state/deltanet_state.h"
#include "../../src/models/model_registry.h"
#include "../../src/models/qwen4.h"

namespace {

// The prompt text of both gates: a frozen copy of docs/architecture.md as of
// c9eebed, so doc edits do not change the test input (QINF_TEST_TEXT overrides).
std::string text_path() {
    if (const char* e = std::getenv("QINF_TEST_TEXT"))
        if (e[0]) return e;
    return std::string(QINF_SOURCE_DIR) + "/tests/fixtures/copy_spec_prompt.md";
}

std::string model_path() {
    if (const char* e = std::getenv("QWEN4_MODEL_PATH"))
        if (e[0]) return e;
    return std::string(QINF_MODELS_DIR) +
           "/Qwen4-35B-A3B/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf";
}

Model* g_model = nullptr;
class FreeModel : public ::testing::Environment {
public:
    void TearDown() override { delete g_model; g_model = nullptr; }
};
const ::testing::Environment* const kFreeModel =
    ::testing::AddGlobalTestEnvironment(new FreeModel());

// l0: DeltaNet layer 0 alone (also the head of dn). It runs before any expert
// routing, so no batch-width fork can move it: a commit that kept the wrong
// tokens shows there by units, and nothing else does.
struct State { std::vector<float> dn, ng, l0; };

State capture(Qwen4ForwardPass& fp) {
    const auto states = fp.recurrent_states();
    State s;
    auto read = [](DeltaNetState* d, std::vector<float>& out) {
        std::vector<float> rec(d->rec_slot_floats()), conv(d->conv_slot_floats());
        for (uint32_t i = 0; i < d->n_dn_layers(); ++i) {
            d->get_recurrent(i, 0, rec.data());
            d->get_conv(i, 0, conv.data());
            out.insert(out.end(), rec.begin(), rec.end());
            out.insert(out.end(), conv.begin(), conv.end());
        }
    };
    read(states[0], s.dn);
    read(states[1], s.ng);
    s.l0.assign(s.dn.begin(), s.dn.begin() + static_cast<std::ptrdiff_t>(states[0]->rec_slot_floats() +
                                                                        states[0]->conv_slot_floats()));
    return s;
}

struct Diff { double max_abs = 0, max_ref = 0; size_t n_diff = 0; };

// State tolerances (max |difference|). One wrong kept token moves a state by
// 20-41; layer 0 cannot fork, so it is held to the plain float noise.
constexpr double kLayer0Bound = 1e-3;
constexpr double kForkBound   = 2.0;
Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    Diff d;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double x = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) d.n_diff++;
        d.max_abs = std::max(d.max_abs, x);
        d.max_ref = std::max(d.max_ref, std::fabs(static_cast<double>(b[i])));
    }
    return d;
}

int argmax(const std::vector<float>& v) {
    return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

std::vector<float> step(Qwen4ForwardPass& fp, ggml_backend_sched_t sched, int32_t token) {
    const std::vector<uint32_t> slots{0};
    const std::vector<int32_t>  tokens{token};
    const std::vector<int32_t>  positions{static_cast<int32_t>(fp.get_cache_pos(0))};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = fp.get_output_logits(gf);
    fp.advance_cache(1, 0);
    return logits;
}

// The logits of `n` further plain steps over the real continuation.
std::vector<std::vector<float>> follow(Qwen4ForwardPass& fp, ggml_backend_sched_t sched,
                                       const std::vector<int32_t>& text, size_t from, int n) {
    std::vector<std::vector<float>> out;
    for (int i = 0; i < n; ++i) out.push_back(step(fp, sched, text[from + i]));
    return out;
}

struct Worst {
    double state_abs = 0, logit_abs = 0;
    int top1_flips = 0, steps = 0;
    void add(const Diff& s, const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
        state_abs = std::max(state_abs, s.max_abs);
        for (size_t i = 0; i < a.size(); ++i) {
            logit_abs = std::max(logit_abs, diff(a[i], b[i]).max_abs);
            top1_flips += argmax(a[i]) != argmax(b[i]);
            steps++;
        }
    }
};

void run_context(uint32_t ctx_len, size_t base_len, const std::vector<int32_t>& text) {
    ggml_backend_sched_t sched = g_model->get_scheduler();
    auto fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), ctx_len, 1, GGML_TYPE_F16);

    const std::vector<int32_t> prompt(text.begin(), text.begin() + base_len);
    fp->run_prefill(prompt, 0, 0, sched);
    const auto states = fp->recurrent_states();
    const CheckpointId c0 = states[0]->checkpoint(0), c1 = states[1]->checkpoint(0);
    auto rewind = [&]() {
        states[0]->restore(c0);
        states[1]->restore(c1);
        fp->set_cache_pos(static_cast<uint32_t>(base_len), 0);
    };

    Worst vs_prefill, vs_steps;
    double plain_logit_abs = 0;   // the two plain references against each other
    double plain_state_abs = 0, nearest_abs = 0, layer0_abs = 0;
    int plain_flips = 0;
    int full = 0, partial = 0;
    // K (tokens verified) and keep cover every residue of the QSA block of 4,
    // blocks completed by rejected tokens, and keep == K.
    const int ks[] = {2, 4, 6, 9, 16};
    for (int k : ks) {
        for (int keep : {1, 2, 3, 4, 5, 8, k - 1, k}) {
            if (keep < 1 || keep > k) continue;
            // The verify tokens: the real continuation up to `keep`, wrong after it.
            std::vector<int32_t> fed(text.begin() + base_len, text.begin() + base_len + k);
            for (int i = keep; i < k; ++i) fed[i] = 1000 + i * 977;
            const std::vector<int32_t> kept(fed.begin(), fed.begin() + keep);
            const size_t after = base_len + keep;

            rewind();
            const bool slice = fp->slice_prefill_head();
            fp->set_slice_prefill_head(false);
            const std::vector<float> plain_k = fp->run_prefill(fed, static_cast<int>(base_len), 0, sched);
            fp->set_slice_prefill_head(slice);

            rewind();
            const State before = capture(*fp);
            const std::vector<float> verify = fp->verify_tokens(fed, 0, sched);
            ASSERT_EQ(diff(verify, plain_k).n_diff, 0u) << "verify logits differ from a plain prefill, k=" << k;
            const State held = capture(*fp);
            ASSERT_EQ(diff(held.dn, before.dn).n_diff, 0u) << "verify wrote the DeltaNet state, k=" << k;
            ASSERT_EQ(diff(held.ng, before.ng).n_diff, 0u) << "verify wrote the n-gram history, k=" << k;
            fp->commit_verified(static_cast<uint32_t>(keep), 0, sched);
            ASSERT_EQ(fp->get_cache_pos(0), after);
            const State spec = capture(*fp);
            const auto spec_next = follow(*fp, sched, text, after, 6);

            rewind();
            fp->run_prefill(kept, static_cast<int>(base_len), 0, sched);
            const State pre = capture(*fp);
            const auto pre_next = follow(*fp, sched, text, after, 6);

            rewind();
            for (int i = 0; i < keep; ++i) step(*fp, sched, kept[i]);
            const State one = capture(*fp);
            const auto one_next = follow(*fp, sched, text, after, 6);

            const Diff sp = diff(spec.dn, pre.dn), so = diff(spec.dn, one.dn);
            layer0_abs = std::max({layer0_abs, diff(spec.l0, pre.l0).max_abs, diff(spec.l0, one.l0).max_abs});
            const Diff np = diff(spec.ng, pre.ng), no = diff(spec.ng, one.ng);
            vs_prefill.add(sp, spec_next, pre_next);
            vs_steps.add(so, spec_next, one_next);
            vs_prefill.state_abs = std::max(vs_prefill.state_abs, np.max_abs);
            vs_steps.state_abs = std::max(vs_steps.state_abs, no.max_abs);
            const double refs = std::max(diff(pre.dn, one.dn).max_abs, diff(pre.ng, one.ng).max_abs);
            const double to_pre = std::max(sp.max_abs, np.max_abs), to_one = std::max(so.max_abs, no.max_abs);
            plain_state_abs = std::max(plain_state_abs, refs);
            nearest_abs = std::max(nearest_abs, std::min(to_pre, to_one));
            // Every layer: far under what one wrong token does (the control).
            EXPECT_LT(std::min(to_pre, to_one), kForkBound) << "K=" << k << " keep=" << keep;
            if (keep == k) {
                full++;
                EXPECT_EQ(sp.n_diff, 0u) << "keep == K: DeltaNet state differs from plain prefill, k=" << k;
                EXPECT_EQ(np.n_diff, 0u) << "keep == K: n-gram history differs, k=" << k;
                EXPECT_EQ(diff(spec_next[0], pre_next[0]).n_diff, 0u) << "keep == K: next logits, k=" << k;
            } else {
                partial++;
            }
            std::printf("  ctx=%zu K=%2d keep=%2d  vs prefill: state max|d|=%.2e logits=%.2e   vs steps: state=%.2e logits=%.2e\n",
                        base_len, k, keep, std::max(sp.max_abs, np.max_abs), diff(spec_next[0], pre_next[0]).max_abs,
                        std::max(so.max_abs, no.max_abs), diff(spec_next[0], one_next[0]).max_abs);
            for (size_t i = 0; i < spec_next.size(); ++i) {
                plain_logit_abs = std::max(plain_logit_abs, diff(pre_next[i], one_next[i]).max_abs);
                plain_flips += argmax(pre_next[i]) != argmax(one_next[i]);
            }
        }
    }
    std::printf("  ctx=%zu worst vs prefill: state %.2e logits %.2e top1 flips %d/%d;  vs steps: state %.2e logits %.2e top1 flips %d/%d  (%d full, %d partial)\n",
                base_len, vs_prefill.state_abs, vs_prefill.logit_abs, vs_prefill.top1_flips, vs_prefill.steps,
                vs_steps.state_abs, vs_steps.logit_abs, vs_steps.top1_flips, vs_steps.steps, full, partial);
    std::printf("  ctx=%zu the two PLAIN references against each other: state %.2e logits %.2e;  committed state to the NEARER "
                "reference, worst trial: %.2e\n", base_len, plain_state_abs, plain_logit_abs, nearest_abs);

    // Negative control: what keeping one token too many looks like.
    rewind();
    fp->run_prefill(std::vector<int32_t>(text.begin() + base_len, text.begin() + base_len + 3),
                    static_cast<int>(base_len), 0, sched);
    const State three = capture(*fp);
    rewind();
    fp->verify_tokens(std::vector<int32_t>(text.begin() + base_len, text.begin() + base_len + 6), 0, sched);
    fp->commit_verified(4, 0, sched);
    const State four = capture(*fp);
    const double wrong = diff(four.dn, three.dn).max_abs, wrong0 = diff(four.l0, three.l0).max_abs;
    std::printf("  ctx=%zu negative control (commit 4 vs prefill 3): state max|d|=%.2e, layer 0 %.2e;  "
                "every trial, layer 0 against both plain references: %.2e\n", base_len, wrong, wrong0, layer0_abs);
    EXPECT_GT(wrong, kForkBound);
    EXPECT_GT(wrong0, 100 * kLayer0Bound);
    EXPECT_LT(layer0_abs, kLayer0Bound);

    // A near-tied expert choice can put two correct paths tenths apart in the
    // layers after it (measured up to 0.83), and move single logits and, on a
    // tied pair, the top-1 of a following step. So the strict criterion is layer
    // 0; all layers only have to stay far under a wrong commit. Top-1 flips are
    // held to what the two plain references show between themselves.
    EXPECT_LE(vs_prefill.top1_flips, plain_flips);
    EXPECT_LE(vs_steps.top1_flips, plain_flips);
    states[0]->release(c0);
    states[1]->release(c1);
}

TEST(Qwen4CopySpeculation, CommitEqualsPlainDecodeOfTheKeptTokens) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();

    register_builtin_models();
    g_model = new Model();
    g_model->load_metadata(model_path());
    g_model->load_tensors();

    std::ifstream in(text_path(), std::ios::binary);
    ASSERT_TRUE(in) << "prompt text not found: " << text_path();
    std::stringstream ss;
    ss << in.rdbuf();
    const std::vector<int32_t> text = g_model->get_tokenizer()->encode(ss.str());
    ASSERT_GT(text.size(), 33000u);

    run_context(2048, 1001, text);     // 1K, base inside a QSA block
    run_context(32768, 30002, text);   // 30K
}

std::vector<float> step_slot(Qwen4ForwardPass& fp, ggml_backend_sched_t sched, uint32_t slot, int32_t token) {
    const std::vector<uint32_t> slots{slot};
    const std::vector<int32_t>  tokens{token};
    const std::vector<int32_t>  positions{static_cast<int32_t>(fp.get_cache_pos(slot))};
    ggml_backend_sched_reset(sched);
    ggml_cgraph* gf = fp.build_decoding_graph(tokens, slots, positions);
    EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, gf));
    fp.set_decode_inputs(gf, tokens, slots, positions);
    EXPECT_EQ(ggml_backend_sched_graph_compute(sched, gf), GGML_STATUS_SUCCESS);
    std::vector<float> logits = fp.get_output_logits(gf);
    fp.advance_cache(1, slot);
    return logits;
}

State capture_slot(Qwen4ForwardPass& fp, uint32_t slot) {
    const auto states = fp.recurrent_states();
    State s;
    auto read = [slot](DeltaNetState* d, std::vector<float>& out) {
        std::vector<float> rec(d->rec_slot_floats()), conv(d->conv_slot_floats());
        for (uint32_t i = 0; i < d->n_dn_layers(); ++i) {
            d->get_recurrent(i, slot, rec.data());
            d->get_conv(i, slot, conv.data());
            out.insert(out.end(), rec.begin(), rec.end());
            out.insert(out.end(), conv.begin(), conv.end());
        }
    };
    read(states[0], s.dn);
    read(states[1], s.ng);
    s.l0.assign(s.dn.begin(), s.dn.begin() + static_cast<std::ptrdiff_t>(states[0]->rec_slot_floats() +
                                                                        states[0]->conv_slot_floats()));
    return s;
}

// ── Kept check graphs ───────────────────────────────────────────────────────

// Rounds of every width over two slots in turns, with partial commits, rewinds, a prefill and a decode step in
// between, across the length where the room is used up (blocks 768 and 1024): every verify gives the bits of a verify
// whose graph is built anew at exact sizes, and most run on a graph that was there already. So does a third way, where
// the commits ride along in the next check; both slots' states, read now and then and at the end, are the same bits too.
TEST(Qwen4CopySpeculation, KeptGraphsGiveTheBitsOfNewOnes) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();
    if (!g_model) {
        register_builtin_models();
        g_model = new Model();
        g_model->load_metadata(model_path());
        g_model->load_tensors();
    }
    std::ifstream in(text_path(), std::ios::binary);
    ASSERT_TRUE(in) << "prompt text not found: " << text_path();
    std::stringstream ss;
    ss << in.rdbuf();
    const std::vector<int32_t> text = g_model->get_tokenizer()->encode(ss.str());
    ASSERT_GT(text.size(), 5000u);
    ggml_backend_sched_t sched = g_model->get_scheduler();

    constexpr int kNew = 0, kKept = 1, kReplay = 2;
    std::vector<std::vector<float>> seen[3];
    ForwardPassBase::KeptVerifyStats stats;
    for (const int way : {kNew, kKept, kReplay}) {
        auto fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), 8192, 2, GGML_TYPE_F16);
        fp->set_keep_verify_graphs(way != kNew);
        fp->set_replay_commits(way == kReplay);
        const auto see_states = [&] {
            for (const uint32_t slot : {0u, 1u}) {
                const State s = capture_slot(*fp, slot);
                seen[way].push_back(s.dn);
                seen[way].push_back(s.ng);
            }
        };
        fp->reserve_verify_staging();
        for (uint32_t slot : {0u, 1u}) {
            const size_t len = slot == 0 ? 2990 : 4050;
            fp->run_prefill(std::vector<int32_t>(text.begin(), text.begin() + len), 0, slot, sched);
        }
        const size_t bytes = fp->kept_verify_stats().bytes;
        std::mt19937 rng(5);
        for (int round = 0; round < 60; ++round) {
            const uint32_t slot = round % 5 == 4 ? 1 : 0;       // mostly one slot, as a server has it
            const uint32_t pos = fp->get_cache_pos(slot);
            const uint32_t k = round % 20 == 19 ? 16 : 2 + rng() % 5, take = 1 + rng() % k;
            std::vector<int32_t> fed(text.begin() + pos, text.begin() + pos + k);
            for (uint32_t i = take; i < k; ++i) fed[i] = 1000 + static_cast<int32_t>(i) * 977;
            seen[way].push_back(fp->verify_tokens(fed, slot, sched));
            ASSERT_EQ(fp->get_cache_pos(slot), pos + k);
            fp->commit_verified(take, slot, sched);
            if (round == 8 || round == 9 || round == 47) see_states();   // the last check kept some words, of either slot
            if (round == 20) seen[way].push_back(step_slot(*fp, sched, 0, text[fp->get_cache_pos(0)]));
            if (round == 30) {                                   // a longer prompt part, past the room of the kept graphs
                const uint32_t p = fp->get_cache_pos(0);
                fp->run_prefill(std::vector<int32_t>(text.begin() + p, text.begin() + p + 700), static_cast<int>(p), 0, sched);
            }
        }
        see_states();
        stats = fp->kept_verify_stats();
        if (way != kNew) { EXPECT_EQ(stats.bytes, bytes) << "a kept graph grew its memory after the reserve"; }
        else { EXPECT_EQ(stats.kept, 0u); }
    }
    for (const int way : {kKept, kReplay}) {
        ASSERT_EQ(seen[kNew].size(), seen[way].size());
        for (size_t i = 0; i < seen[kNew].size(); ++i)
            EXPECT_EQ(diff(seen[way][i], seen[kNew][i]).n_diff, 0u)
                << "way " << way << ", result " << i << ", largest difference " << diff(seen[way][i], seen[kNew][i]).max_abs;
    }
    std::printf("  kept check graphs: %u, %.0f MiB, %llu hits, %llu misses\n", stats.kept, stats.bytes / 1048576.0,
                (unsigned long long) stats.hits, (unsigned long long) stats.misses);
    EXPECT_GT(stats.hits, stats.misses);
}

// ── Listed checks (IShortList) ─────────────────────────────────────────────
//
// The same rounds with every word scored and with a short list. The small copy here is a poor one (the first
// 64 numbers of each word), so which words it picks means nothing; their scores must be the whole matrix's,
// whole_scores must give every word's, and the states must be the same bits.
TEST(Qwen4CopySpeculation, ListedChecksScoreTheirWordsAsTheWholeMatrixDoes) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();
    if (!g_model) {
        register_builtin_models();
        g_model = new Model();
        g_model->load_metadata(model_path());
        g_model->load_tensors();
    }
    if (!short_list_supported(g_model->get_backend_metal(), g_model->get_output_weight()))
        GTEST_SKIP() << "output matrix of type " << ggml_type_name(g_model->get_output_weight()->type) << " has no kernel for listed rows";
    std::ifstream in(text_path(), std::ios::binary);
    ASSERT_TRUE(in) << "prompt text not found: " << text_path();
    std::stringstream ss;
    ss << in.rdbuf();
    const std::vector<int32_t> text = g_model->get_tokenizer()->encode(ss.str());
    ASSERT_GT(text.size(), 4000u);
    ggml_backend_sched_t sched = g_model->get_scheduler();

    const ggml_tensor* output = g_model->get_output_weight();
    const int64_t n = output->ne[0], words = output->ne[1], k = 64;
    ggml_context* ctx = ggml_init({3 * ggml_tensor_overhead(), nullptr, true});
    ShortListHead head;
    head.down   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, k);
    head.rough  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, words);
    head.margin = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, words);
    head.n_list = 1000;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_model->get_backend_metal());
    {
        std::vector<float> down(n * k), rough(k * words), margin(words), row(n);
        for (int64_t i = 0; i < k; ++i) down[i * n + i] = 1.0f;
        std::vector<uint8_t> raw(ggml_nbytes(output));
        ggml_backend_tensor_get(output, raw.data(), 0, raw.size());
        for (int64_t r = 0; r < words; ++r) {
            ggml_get_type_traits(output->type)->to_float(raw.data() + r * output->nb[1], row.data(), n);
            std::copy_n(row.begin(), k, rough.begin() + r * k);
        }
        ggml_backend_tensor_set(head.down, down.data(), 0, ggml_nbytes(head.down));
        ggml_backend_tensor_set(head.rough, rough.data(), 0, ggml_nbytes(head.rough));
        ggml_backend_tensor_set(head.margin, margin.data(), 0, ggml_nbytes(head.margin));
    }

    std::vector<std::vector<float>> logits;
    State states[2];
    for (const bool listed : {false, true}) {
        Qwen4ForwardPass fp(*g_model, &g_model->get_metadata(), 8192, 2, GGML_TYPE_F16);
        if (listed) {
            EXPECT_FALSE(fp.can_verify_listed(0, 4));
            EXPECT_THROW(fp.verify_tokens_listed({1, 2}, 0, sched), std::runtime_error);
            fp.set_short_list(head);
        }
        fp.reserve_verify_staging();
        if (listed) {
            EXPECT_THROW(fp.set_short_list(head), std::runtime_error) << "the kept graphs have their form";
            EXPECT_FALSE(fp.can_verify_listed(0, 4)) << "too short a context for a kept graph";
        }
        fp.run_prefill(std::vector<int32_t>(text.begin(), text.begin() + 2990), 0, 0, sched);
        const size_t bytes = fp.kept_verify_stats().bytes;
        for (int round = 0; round < 12; ++round) {
            const uint32_t pos = fp.get_cache_pos(0), rows = 2 + round % 5;
            const std::vector<int32_t> fed(text.begin() + pos, text.begin() + pos + rows);
            if (!listed || round % 4 == 3) {   // both forms of a check in one conversation
                const std::vector<float> all = fp.verify_tokens(fed, 0, sched);
                if (!listed) logits.push_back(all);
                else EXPECT_EQ(diff(all, logits[round]).n_diff, 0u) << "round " << round;
            } else {
                ASSERT_TRUE(fp.can_verify_listed(0, rows));
                const IShortList::Listed l = fp.verify_tokens_listed(fed, 0, sched);
                ASSERT_EQ(l.ids.size(), rows * 1000u);
                ASSERT_EQ(l.scores.size(), l.ids.size());
                ASSERT_EQ(l.rough.size(), l.ids.size());
                for (size_t i = 0; i < l.ids.size(); ++i)
                    ASSERT_NEAR(l.scores[i], logits[round][i / 1000 * words + l.ids[i]], 1e-3) << "round " << round << ", place " << i;
                if (round % 4 == 1) {
                    EXPECT_LT(diff(fp.whole_scores(sched), logits[round]).max_abs, 1e-3) << "round " << round;
                    EXPECT_THROW(fp.whole_scores(sched), std::runtime_error) << "once per listed verify";
                }
            }
            fp.commit_verified(1 + round % rows, 0, sched);
        }
        states[listed] = capture_slot(fp, 0);
        if (listed) { EXPECT_EQ(fp.kept_verify_stats().bytes, bytes) << "a kept graph grew its memory after the reserve"; }
    }
    EXPECT_EQ(diff(states[1].dn, states[0].dn).n_diff, 0u);
    EXPECT_EQ(diff(states[1].ng, states[0].ng).n_diff, 0u);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ── Several slots in one pass (verify_batch / commit_batch) ────────────────

double state_diff(const State& a, const State& b) {
    return std::max(diff(a.dn, b.dn).max_abs, diff(a.ng, b.ng).max_abs);
}

TEST(Qwen4CopySpeculation, EachSlotOfASharedPassCommitsAsIfAlone) {
    if (FILE* f = std::fopen(model_path().c_str(), "rb")) std::fclose(f);
    else GTEST_SKIP() << "model absent: " << model_path();
    if (!g_model) {
        register_builtin_models();
        g_model = new Model();
        g_model->load_metadata(model_path());
        g_model->load_tensors();
    }
    std::ifstream in(text_path(), std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::vector<int32_t> text = g_model->get_tokenizer()->encode(ss.str());
    ASSERT_GT(text.size(), 30000u);
    ggml_backend_sched_t sched = g_model->get_scheduler();
    auto fp = std::make_unique<Qwen4ForwardPass>(*g_model, &g_model->get_metadata(), 16384, 3, GGML_TYPE_F16);
    const size_t V = g_model->get_metadata().vocab_size;

    // Slot s: rows [at, at + len) of the text; it goes on from at + len.
    const size_t at[3] = {0, 3000, 8000}, len[3] = {1001, 3002, 12003};
    for (uint32_t s = 0; s < 3; ++s)
        fp->run_prefill(std::vector<int32_t>(text.begin() + at[s], text.begin() + at[s] + len[s]), 0, s, sched);
    const auto states = fp->recurrent_states();
    std::vector<CheckpointId> c0, c1;
    std::vector<uint32_t> base;
    for (uint32_t s = 0; s < 3; ++s) {
        c0.push_back(states[0]->checkpoint(s));
        c1.push_back(states[1]->checkpoint(s));
        base.push_back(fp->get_cache_pos(s));
    }
    auto rewind = [&](uint32_t s) {
        states[0]->restore(c0[s]);
        states[1]->restore(c1[s]);
        fp->set_cache_pos(base[s], s);
    };
    auto next = [&](uint32_t s, size_t i) { return text[at[s] + len[s] + i]; };

    struct Trial { std::vector<int> k, keep; };
    const std::vector<Trial> trials = {
        {{2, 2}, {1, 2}},          {{8, 8}, {3, 8}},        {{15, 1}, {5, 1}},
        {{6, 4, 2}, {6, 1, 2}},    {{4, 1, 9}, {2, 1, 4}},  {{5, 5, 5}, {5, 4, 1}},
        {{14, 1, 1}, {9, 1, 1}},   {{3, 9}, {1, 9}},
    };
    double worst_nearest = 0, worst_logit_verify = 0, worst_layer0 = 0;
    int verify_flips = 0, verify_rows = 0, follow_flips = 0, follows = 0;
    for (size_t t = 0; t < trials.size(); ++t) {
        const Trial& tr = trials[t];
        const uint32_t n = static_cast<uint32_t>(tr.k.size());
        std::vector<ForwardPassBase::VerifyRequest> rq(n);
        std::vector<std::vector<int32_t>> kept(n);
        for (uint32_t s = 0; s < n; ++s) {
            rq[s].slot = s;
            for (int i = 0; i < tr.k[s]; ++i)   // real continuation up to keep, wrong after it
                rq[s].tokens.push_back(i < tr.keep[s] ? next(s, i) : 1000 + 977 * (i + s));
            kept[s].assign(rq[s].tokens.begin(), rq[s].tokens.begin() + tr.keep[s]);
        }
        for (uint32_t s = 0; s < n; ++s) rewind(s);
        const std::vector<float> logits = fp->verify_batch(rq, sched);
        std::vector<uint32_t> keep(tr.keep.begin(), tr.keep.end());
        fp->commit_batch(keep, sched);
        std::vector<State> spec(n);
        std::vector<std::vector<std::vector<float>>> spec_next(n);
        for (uint32_t s = 0; s < n; ++s) {
            ASSERT_EQ(fp->get_cache_pos(s), base[s] + tr.keep[s]);
            spec[s] = capture_slot(*fp, s);
        }
        for (uint32_t s = 0; s < n; ++s)
            for (int i = 0; i < 3; ++i) spec_next[s].push_back(step_slot(*fp, sched, s, next(s, tr.keep[s] + i)));

        size_t row = 0;
        for (uint32_t s = 0; s < n; ++s) {
            // The shared pass's logits against this slot verifying alone.
            rewind(s);
            const std::vector<float> alone = fp->verify_tokens(rq[s].tokens, s, sched);
            fp->commit_verified(1, s, sched);
            for (int r = 0; r < tr.k[s]; ++r, ++row) {
                const std::vector<float> a(logits.begin() + row * V, logits.begin() + (row + 1) * V);
                const std::vector<float> b(alone.begin() + r * V, alone.begin() + (r + 1) * V);
                worst_logit_verify = std::max(worst_logit_verify, diff(a, b).max_abs);
                verify_flips += argmax(a) != argmax(b);
                ++verify_rows;
            }
            // The committed state against plain decode of the kept tokens.
            rewind(s);
            fp->run_prefill(kept[s], static_cast<int>(base[s]), s, sched);
            const State pre = capture_slot(*fp, s);
            rewind(s);
            for (int32_t tok : kept[s]) step_slot(*fp, sched, s, tok);
            const State one = capture_slot(*fp, s);
            const double refs = state_diff(pre, one), to_pre = state_diff(spec[s], pre), to_one = state_diff(spec[s], one);
            worst_nearest = std::max(worst_nearest, std::min(to_pre, to_one));
            EXPECT_LT(std::min(to_pre, to_one), kForkBound) << "trial " << t << " slot " << s;
            const double l0 = std::max(diff(spec[s].l0, pre.l0).max_abs, diff(spec[s].l0, one.l0).max_abs);
            worst_layer0 = std::max(worst_layer0, l0);
            EXPECT_LT(l0, kLayer0Bound) << "trial " << t << " slot " << s;
            for (int i = 0; i < 3; ++i) {
                const std::vector<float> ref = step_slot(*fp, sched, s, next(s, tr.keep[s] + i));
                follow_flips += argmax(spec_next[s][i]) != argmax(ref);
                ++follows;
            }
        }
    }
    std::printf("  shared pass: committed state to the nearer plain reference, worst %.2e (layer 0: %.2e); verify logits "
                "vs the slot alone, max|d| %.3f, top1 flips %d/%d; following steps top1 flips %d/%d\n",
                worst_nearest, worst_layer0, worst_logit_verify, verify_flips, verify_rows, follow_flips, follows);
    EXPECT_EQ(verify_flips, 0);
    EXPECT_EQ(follow_flips, 0);

    // Slots finishing and joining between shared passes: a run of passes over
    // {0,1}, then {0,1,2}, then (slot 0 cleared) {1,2}, against the same tokens
    // fed to each slot alone.
    for (uint32_t s = 0; s < 3; ++s) rewind(s);
    size_t fed[3] = {0, 0, 0};
    auto pass = [&](const std::vector<std::pair<uint32_t, int>>& who) {
        std::vector<ForwardPassBase::VerifyRequest> rq;
        std::vector<uint32_t> keep;
        for (const auto& [s, k] : who) {
            ForwardPassBase::VerifyRequest r{s, {}};
            for (int i = 0; i < k; ++i) r.tokens.push_back(next(s, fed[s] + i));
            rq.push_back(r);
            keep.push_back(static_cast<uint32_t>((k + 1) / 2));
        }
        fp->verify_batch(rq, sched);
        fp->commit_batch(keep, sched);
        for (size_t i = 0; i < who.size(); ++i) fed[who[i].first] += keep[i];
    };
    pass({{0, 5}, {1, 3}});
    pass({{0, 1}, {1, 7}});
    pass({{2, 4}, {0, 6}, {1, 2}});   // slot 2 joins, request order shuffled
    // Slot 0 against the same tokens alone, BEFORE it is cleared (a clear also
    // forgets its token history).
    auto check = [&](uint32_t s, const State& got) {
        const size_t n = fed[s];
        rewind(s);
        for (size_t i = 0; i < n; ++i) step_slot(*fp, sched, s, next(s, i));
        const State want = capture_slot(*fp, s);
        const double l0 = diff(got.l0, want.l0).max_abs;
        std::printf("  join/leave slot %u: %zu tokens, state max|d| vs one-token steps %.2e (layer 0: %.2e)\n",
                    s, n, state_diff(got, want), l0);
        EXPECT_LT(state_diff(got, want), kForkBound) << "slot " << s;
        EXPECT_LT(l0, kLayer0Bound) << "slot " << s;
    };
    check(0, capture_slot(*fp, 0));
    fp->clear_slot(0);                // slot 0 finishes
    pass({{1, 9}, {2, 5}});
    pass({{2, 8}, {1, 1}});
    check(1, capture_slot(*fp, 1));
    check(2, capture_slot(*fp, 2));
    for (uint32_t s = 0; s < 3; ++s) { states[0]->release(c0[s]); states[1]->release(c1[s]); }
}

}  // namespace
