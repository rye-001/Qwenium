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

struct State { std::vector<float> dn, ng; };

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
    return s;
}

struct Diff { double max_abs = 0, max_ref = 0; size_t n_diff = 0; };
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
    double plain_state_abs = 0, nearest_abs = 0;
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
            const Diff np = diff(spec.ng, pre.ng), no = diff(spec.ng, one.ng);
            vs_prefill.add(sp, spec_next, pre_next);
            vs_steps.add(so, spec_next, one_next);
            vs_prefill.state_abs = std::max(vs_prefill.state_abs, np.max_abs);
            vs_steps.state_abs = std::max(vs_steps.state_abs, no.max_abs);
            // The criterion, per trial. Two PLAIN paths to the same state can
            // themselves differ (batch-width kernel forks, an expert flip on a
            // near tie), so the committed state must be no farther from either
            // than they are from each other, plus the noise floor.
            const double refs = std::max(diff(pre.dn, one.dn).max_abs, diff(pre.ng, one.ng).max_abs);
            const double to_pre = std::max(sp.max_abs, np.max_abs), to_one = std::max(so.max_abs, no.max_abs);
            plain_state_abs = std::max(plain_state_abs, refs);
            nearest_abs = std::max(nearest_abs, std::min(to_pre, to_one));
            EXPECT_LT(std::min(to_pre, to_one), 1e-2) << "K=" << k << " keep=" << keep;
            EXPECT_LE(std::max(to_pre, to_one), refs + 1e-2) << "K=" << k << " keep=" << keep;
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
            for (size_t i = 0; i < spec_next.size(); ++i)
                plain_logit_abs = std::max(plain_logit_abs, diff(pre_next[i], one_next[i]).max_abs);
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
    const double wrong = diff(capture(*fp).dn, three.dn).max_abs;
    std::printf("  ctx=%zu negative control (commit 4 vs prefill 3): state max|d|=%.2e\n", base_len, wrong);
    EXPECT_GT(wrong, 0.5);

    // The state criterion is per trial, above; a rollback that left a rejected
    // token behind moves the state by units (the control). The logits of the
    // following steps must keep the same top-1; their maxima are printed, not
    // asserted: a near-tied expert flip moves single logits by tenths between
    // any two of these paths.
    EXPECT_EQ(vs_prefill.top1_flips, 0);
    EXPECT_EQ(vs_steps.top1_flips, 0);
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

    std::ifstream in(std::string(QINF_SOURCE_DIR) + "/docs/architecture.md", std::ios::binary);
    ASSERT_TRUE(in) << "docs/architecture.md not found";
    std::stringstream ss;
    ss << in.rdbuf();
    const std::vector<int32_t> text = g_model->get_tokenizer()->encode(ss.str());
    ASSERT_GT(text.size(), 33000u);

    run_context(2048, 1001, text);     // 1K, base inside a QSA block
    run_context(32768, 30002, text);   // 30K
}

}  // namespace
