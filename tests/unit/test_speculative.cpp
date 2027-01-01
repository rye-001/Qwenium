// This harness checks with assert(), so it must stay on in Release builds.
#undef NDEBUG
#include <iostream>
#include <vector>
#include <cassert>
#include <cstring>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>

#include "prompt_lookup.h"
#include "speculative.h"
#include "sampling.h"

using namespace qinf;

// ============================================================================
// Test helpers
// ============================================================================

static int tests_passed = 0;
static int tests_total = 0;

#define TEST(name) \
    do { \
        tests_total++; \
        std::cout << "  " << name << "... " << std::flush; \
    } while(0)

#define PASS() \
    do { \
        tests_passed++; \
        std::cout << "PASS" << std::endl; \
    } while(0)

#define FAIL(msg) \
    do { \
        std::cout << "FAIL: " << msg << std::endl; \
    } while(0)

// ============================================================================
// PromptLookup tests
// ============================================================================

void test_lookup_basic_match() {
    TEST("Basic n-gram match");

    PromptLookup lookup({.ngram_size = 3, .max_draft = 5});

    // Prompt: ... 10 20 30 40 50 60 ...
    std::vector<int32_t> prompt = {1, 2, 3, 10, 20, 30, 40, 50, 60, 7, 8, 9};

    // Generated ends with: ... 10 20 30  (matches prompt[3..5])
    std::vector<int32_t> generated = {99, 88, 10, 20, 30};

    auto draft = lookup.find_draft(prompt, generated);

    // Should propose: 40, 50, 60, 7, 8 (next 5 after match)
    assert(draft.size() == 5);
    assert(draft[0] == 40);
    assert(draft[1] == 50);
    assert(draft[2] == 60);
    assert(draft[3] == 7);
    assert(draft[4] == 8);
    PASS();
}

void test_lookup_no_match() {
    TEST("No n-gram match");

    PromptLookup lookup({.ngram_size = 3, .max_draft = 5});

    std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    std::vector<int32_t> generated = {99, 88, 77};

    auto draft = lookup.find_draft(prompt, generated);
    assert(draft.empty());
    PASS();
}

void test_lookup_match_at_end() {
    TEST("Match near end of prompt (short draft)");

    PromptLookup lookup({.ngram_size = 2, .max_draft = 10});

    // Match at position 3, only 1 token after
    std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    std::vector<int32_t> generated = {99, 3, 4};

    auto draft = lookup.find_draft(prompt, generated);
    assert(draft.size() == 1);
    assert(draft[0] == 5);
    PASS();
}

void test_lookup_match_at_very_end() {
    TEST("Match at very end of prompt (no tokens after)");

    PromptLookup lookup({.ngram_size = 2, .max_draft = 5, .min_draft = 1});

    std::vector<int32_t> prompt = {1, 2, 3, 4};
    std::vector<int32_t> generated = {99, 3, 4};

    auto draft = lookup.find_draft(prompt, generated);
    assert(draft.empty());  // No tokens after the match
    PASS();
}

void test_lookup_too_few_generated() {
    TEST("Too few generated tokens for n-gram");

    PromptLookup lookup({.ngram_size = 3, .max_draft = 5});

    std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    std::vector<int32_t> generated = {1, 2};  // Only 2, need 3

    auto draft = lookup.find_draft(prompt, generated);
    assert(draft.empty());
    PASS();
}

void test_lookup_multiple_matches_takes_last() {
    TEST("Multiple matches — takes last (most recent)");

    PromptLookup lookup({.ngram_size = 2, .max_draft = 3});

    // Pattern "10 20" appears twice, at positions 1 and 5
    std::vector<int32_t> prompt = {1, 10, 20, 30, 40, 10, 20, 50, 60};
    std::vector<int32_t> generated = {99, 10, 20};

    auto draft = lookup.find_draft(prompt, generated);
    // Should match the LATER occurrence (position 5) → draft = [50, 60]
    assert(draft.size() == 2);
    assert(draft[0] == 50);
    assert(draft[1] == 60);
    PASS();
}

// ============================================================================
// SpeculativeDecoder tests (with mock forward pass)
// ============================================================================

void test_speculative_all_accepted() {
    TEST("Speculative: all draft tokens accepted");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 3}, VOCAB);

    // Prompt: ... 10 20 30 40 50 ...
    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, 40, 50, 60};
    // Generated ends with: 10 20 → should draft [30, 40, 50]
    std::vector<int32_t> generated = {99, 10, 20};

    int rewind_called_with = -1;

    // Mock verify: return logits where argmax matches draft[i+1]
    // draft = [30, 40, 50]
    // logits[0] should predict 40 (draft[1])
    // logits[1] should predict 50 (draft[2])
    // logits[2] should predict 77 (bonus token after draft)
    auto verify = [&](int slot_id, const std::vector<int32_t>& draft, int pos) {
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        // Position 0 → predict 40
        logits[0 * VOCAB + 40] = 10.0f;
        // Position 1 → predict 50
        logits[1 * VOCAB + 50] = 10.0f;
        // Position 2 → predict 77 (bonus)
        logits[2 * VOCAB + 77] = 10.0f;
        return logits;
    };

    auto rewind = [&](int slot_id, int pos) {
        rewind_called_with = pos;
    };

    auto result = spec.try_speculative_step(
        prompt, generated, /*slot_id=*/0, /*current_pos=*/3,
        verify, rewind, /*eos=*/-1);

    assert(result.attempted());
    assert(result.draft_length == 3);
    assert(result.accepted_tokens.size() == 3);
    assert(result.accepted_tokens[0] == 30);
    assert(result.accepted_tokens[1] == 40);
    assert(result.accepted_tokens[2] == 50);
    assert(result.has_bonus);
    assert(result.bonus_token == 77);
    assert(result.total_tokens() == 4);
    // All accepted + bonus = K+1 tokens kept, no rewind needed
    assert(rewind_called_with == -1);
    PASS();
}

void test_speculative_partial_accept() {
    TEST("Speculative: partial acceptance (reject at position 1)");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 3}, VOCAB);

    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, 40, 50, 60};
    std::vector<int32_t> generated = {99, 10, 20};
    // Draft will be [30, 40, 50]

    int rewind_pos = -1;

    auto verify = [&](int slot_id, const std::vector<int32_t>& draft, int pos) {
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        // Position 0 → predict 40 (correct, matches draft[1])
        logits[0 * VOCAB + 40] = 10.0f;
        // Position 1 → predict 99 (WRONG, draft[2] is 50)
        logits[1 * VOCAB + 99] = 10.0f;
        // Position 2 → doesn't matter, won't be checked
        logits[2 * VOCAB + 60] = 10.0f;
        return logits;
    };

    auto rewind = [&](int slot_id, int pos) {
        rewind_pos = pos;
    };

    auto result = spec.try_speculative_step(
        prompt, generated, 0, /*current_pos=*/3,
        verify, rewind, -1);

    assert(result.attempted());
    assert(result.accepted_tokens.size() == 2);  // draft[0]=30 and draft[1]=40
    assert(result.accepted_tokens[0] == 30);
    assert(result.accepted_tokens[1] == 40);
    assert(result.has_bonus);
    assert(result.bonus_token == 99);  // The correct token at rejection point
    assert(result.total_tokens() == 3);
    // keep = accepted = 2 < K = 3 → rewind to current_pos + 2. The bonus has
    // no KV entry (it was never fed); the caller feeds it next step at
    // current_pos+2, its true stream position. Draft[2]'s rejected entry is
    // dropped — retaining it (the old keep=accepted+bonus arithmetic) left a
    // junk K/V standing in for the bonus and shifted every later position.
    assert(rewind_pos == 3 + 2);
    PASS();
}

void test_speculative_reject_first() {
    TEST("Speculative: reject at first position");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 3}, VOCAB);

    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, 40, 50, 60};
    std::vector<int32_t> generated = {99, 10, 20};
    // Draft = [30, 40, 50]

    int rewind_pos = -1;

    auto verify = [&](int slot_id, const std::vector<int32_t>& draft, int pos) {
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        // Position 0 → predict 88 (WRONG, draft[1] is 40)
        logits[0 * VOCAB + 88] = 10.0f;
        logits[1 * VOCAB + 50] = 10.0f;
        logits[2 * VOCAB + 60] = 10.0f;
        return logits;
    };

    auto rewind = [&](int slot_id, int pos) {
        rewind_pos = pos;
    };

    auto result = spec.try_speculative_step(
        prompt, generated, 0, 3, verify, rewind, -1);

    assert(result.attempted());
    assert(result.accepted_tokens.size() == 1);  // Only draft[0]=30
    assert(result.accepted_tokens[0] == 30);
    assert(result.has_bonus);
    assert(result.bonus_token == 88);
    assert(result.total_tokens() == 2);
    // keep = accepted = 1, K = 3 → rewind to current_pos + 1 (bonus has no
    // KV entry; it is fed next step at current_pos+1)
    assert(rewind_pos == 3 + 1);
    PASS();
}

void test_speculative_no_draft_found() {
    TEST("Speculative: no n-gram match");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 3, .max_draft = 5}, VOCAB);

    std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    std::vector<int32_t> generated = {99, 88, 77};

    bool verify_called = false;
    auto verify = [&](int, const std::vector<int32_t>&, int) {
        verify_called = true;
        return std::vector<float>();
    };
    auto rewind = [](int, int) {};

    auto result = spec.try_speculative_step(
        prompt, generated, 0, 3, verify, rewind, -1);

    assert(!result.attempted());
    assert(result.accepted_tokens.empty());
    assert(!result.has_bonus);
    assert(!verify_called);  // Should not call forward pass
    PASS();
}

void test_speculative_eos_in_draft() {
    TEST("Speculative: EOS in draft stops acceptance");

    const int VOCAB = 100;
    const int EOS = 42;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 4}, VOCAB);

    // Prompt has EOS token in the middle
    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, EOS, 50, 60};
    std::vector<int32_t> generated = {99, 10, 20};
    // Draft = [30, 42(EOS), 50, 60]

    int rewind_pos = -1;

    auto verify = [&](int slot_id, const std::vector<int32_t>& draft, int pos) {
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        // Position 0 → predict EOS (correct, matches draft[1])
        logits[0 * VOCAB + EOS] = 10.0f;
        logits[1 * VOCAB + 50] = 10.0f;
        logits[2 * VOCAB + 60] = 10.0f;
        logits[3 * VOCAB + 70] = 10.0f;
        return logits;
    };

    auto rewind = [&](int slot_id, int pos) {
        rewind_pos = pos;
    };

    auto result = spec.try_speculative_step(
        prompt, generated, 0, 3, verify, rewind, EOS);

    assert(result.attempted());
    assert(result.accepted_tokens.size() == 1);  // Only 30 accepted, then EOS stops
    assert(result.accepted_tokens[0] == 30);
    assert(!result.has_bonus);  // EOS is not a bonus
    assert(result.bonus_token == EOS);
    // keep = 1 + 0 = 1, K = 4, rewind
    assert(rewind_pos == 3 + 1);
    PASS();
}

void test_speculative_first_token_guard() {
    TEST("Speculative: first-token guard rejects contradicting draft");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 3}, VOCAB);

    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, 40, 50, 60};
    std::vector<int32_t> generated = {99, 10, 20};
    // PLD will propose [30, 40, 50]; draft[0]=30.

    bool verify_called = false;
    auto verify = [&](int, const std::vector<int32_t>& draft, int) {
        verify_called = true;
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        logits[0 * VOCAB + 40] = 10.0f;
        logits[1 * VOCAB + 50] = 10.0f;
        logits[2 * VOCAB + 77] = 10.0f;
        return logits;
    };
    auto rewind = [](int, int) {};

    // Caller sampled 55 for draft[0]'s position — the draft (30) contradicts
    // it, so no verify runs and the caller falls back to the normal step.
    auto r1 = spec.try_speculative_step(prompt, generated, 0, 3, verify,
                                        rewind, -1, {}, /*expected_first=*/55);
    assert(!r1.attempted());
    assert(!verify_called);

    // Caller sampled 30 — matches draft[0], speculation proceeds as usual.
    auto r2 = spec.try_speculative_step(prompt, generated, 0, 3, verify,
                                        rewind, -1, {}, /*expected_first=*/30);
    assert(verify_called);
    assert(r2.attempted());
    assert(r2.accepted_tokens.size() == 3);
    assert(r2.has_bonus && r2.bonus_token == 77);
    PASS();
}

void test_speculative_stats() {
    TEST("Speculative: stats tracking");

    const int VOCAB = 100;
    SpeculativeDecoder spec({.ngram_size = 2, .max_draft = 3}, VOCAB);

    std::vector<int32_t> prompt = {1, 2, 10, 20, 30, 40, 50};
    std::vector<int32_t> generated = {99, 10, 20};

    auto verify = [&](int, const std::vector<int32_t>& draft, int) {
        std::vector<float> logits(draft.size() * VOCAB, 0.0f);
        logits[0 * VOCAB + 40] = 10.0f;
        logits[1 * VOCAB + 50] = 10.0f;
        logits[2 * VOCAB + 77] = 10.0f;
        return logits;
    };
    auto rewind = [](int, int) {};

    spec.try_speculative_step(prompt, generated, 0, 3, verify, rewind, -1);

    auto& s = spec.stats();
    assert(s.drafts_attempted == 1);
    assert(s.drafts_found == 1);
    assert(s.tokens_drafted == 3);
    assert(s.tokens_accepted == 3);
    assert(s.bonus_tokens == 1);
    assert(s.acceptance_rate() == 1.0);
    PASS();
}

// ============================================================================
// Main
// ============================================================================

// ============================================================================
// copy_step (single pass, verify/commit). A toy first-order Markov model: the
// logits after a stream are a function of its last token only, so "state" is the
// list of fed tokens and the exact next-token law is known.
// ============================================================================

static constexpr int kV = 4;
static const float kP[kV][kV] = {
    {0.60f, 0.25f, 0.10f, 0.05f},
    {0.10f, 0.55f, 0.30f, 0.05f},
    {0.05f, 0.10f, 0.45f, 0.40f},
    {0.70f, 0.10f, 0.10f, 0.10f},
};

static std::vector<float> toy_row(int32_t last) {
    std::vector<float> r(kV);
    for (int i = 0; i < kV; ++i) r[i] = std::log(kP[last][i]);
    return r;
}

// Proposes a random draft of random length, good or bad; where the pass can check second options,
// a random tree, the same word in several branches included.
static std::vector<int32_t> random_parents(std::mt19937& rng, size_t n) {
    std::vector<int32_t> p;
    for (size_t j = 0; j < n; ++j) p.push_back(static_cast<int32_t>(rng() % (j + 1)) - 1);
    return p;
}
struct RandomDraft : IDraftSource {
    std::mt19937 rng{7};
    DrawnDraft propose_drawn(const DraftContext& ctx) override {
        DrawnDraft d{propose(ctx), {}};
        if (ctx.options) d.parent = random_parents(rng, d.tokens.size());
        return d;
    }
    std::vector<int32_t> propose(const DraftContext&) override {
        std::vector<int32_t> d(rng() % 6);
        for (int32_t& t : d) t = static_cast<int32_t>(rng() % kV);
        return d;
    }
    bool needs_hidden_state() const override { return false; }
};

struct ToyRun {
    std::vector<int32_t> out;    // every emitted token, the first one included
    std::vector<int32_t> fed;    // what the model has ingested
    int draft_steps = 0;
    int moved = 0;               // steps whose branch did not lie side by side
};

static ToyRun toy_generate(Sampler& sampler, int n, bool copy, bool options = false) {
    ToyRun r;
    SpeculativeDecoder dec(std::make_unique<RandomDraft>(), kV);
    r.out = {0};
    auto emit = [&](int32_t t) { r.out.push_back(t); return (int)r.out.size() <= n; };
    auto sample = [&](const std::vector<float>& row) {
        std::vector<float> l = row;
        return (int32_t)sampler.sample(l, {}, {});
    };
    std::vector<int32_t> prompt;
    while ((int)r.out.size() <= n) {
        std::vector<int32_t> pending;
        auto verify = [&](const std::vector<int32_t>& toks) {
            pending = toks;
            std::vector<float> logits;
            for (int32_t t : toks) { auto row = toy_row(t); logits.insert(logits.end(), row.begin(), row.end()); }
            return logits;
        };
        auto commit = [&](uint32_t keep) {
            assert(keep >= 1 && keep <= pending.size());
            r.fed.insert(r.fed.end(), pending.begin(), pending.begin() + keep);
        };
        const SpeculativeDecoder::BranchPass branches{
            [&](const std::vector<int32_t>& toks, const std::vector<int32_t>& parent) {
                assert(parent.size() == toks.size() && parent[0] == -1);
                for (size_t i = 1; i < parent.size(); ++i) assert(parent[i] >= 0 && parent[i] < (int32_t)i);
                return ScoreRows(verify(toks));
            },
            [&](const std::vector<uint32_t>& path) {
                assert(!path.empty() && path[0] == 0);
                for (uint32_t i : path) r.fed.push_back(pending.at(i));
                r.moved += path.back() + 1 != path.size();
            }};
        if (copy && dec.copy_step(prompt, r.out, 16, verify, commit, sample, emit, 0, nullptr, {}, options ? &branches : nullptr)) {
            r.draft_steps++;
            continue;
        }
        const int32_t last = r.out.back();
        r.fed.push_back(last);
        if (!emit(sample(toy_row(last)))) break;
    }
    return r;
}

void test_copy_step_same_stream_as_plain() {
    TEST("copy_step: greedy and T=1 output identical to plain decode, fed rows too");
    for (float temp : {0.0f, 1.0f}) {
        auto make = [&]() -> std::unique_ptr<Sampler> {
            if (temp == 0.0f) return std::make_unique<GreedySampler>();
            auto s = std::make_unique<TemperatureSampler>(temp, /*rep_penalty=*/1.0f, 64, /*top_k=*/0, /*top_p=*/1.0f);
            s->seed(1234);
            return s;
        };
        auto a = make(), b = make();
        const ToyRun plain = toy_generate(*a, 4000, false);
        const ToyRun spec  = toy_generate(*b, 4000, true);
        assert(spec.draft_steps > 100);
        assert(plain.out == spec.out);
        // Fed = every emitted token but the last (as plain decode leaves it).
        assert(spec.fed == plain.fed);
        assert(std::vector<int32_t>(spec.out.begin(), spec.out.end() - 1) == spec.fed);
        // The same with second options.
        auto c = make();
        const ToyRun tree = toy_generate(*c, 4000, true, true);
        assert(tree.draft_steps > 100 && tree.moved > 50);
        assert(plain.out == tree.out);
        assert(plain.fed == tree.fed);
    }
    PASS();
}

void test_copy_step_sampling_law() {
    TEST("copy_step: T=1 transition frequencies match the model (chi-square)");
    auto s = std::make_unique<TemperatureSampler>(1.0f, /*rep_penalty=*/1.0f, 64, /*top_k=*/0, /*top_p=*/1.0f);
    s->seed(99);
    const ToyRun r = toy_generate(*s, 200000, true, /*options=*/true);
    assert(r.draft_steps > 10000);
    double count[kV][kV] = {}, total[kV] = {};
    for (size_t i = 1; i < r.out.size(); ++i) { count[r.out[i - 1]][r.out[i]]++; total[r.out[i - 1]]++; }
    double chi2 = 0;
    for (int a = 0; a < kV; ++a)
        for (int b = 0; b < kV; ++b) {
            const double e = total[a] * kP[a][b];
            chi2 += (count[a][b] - e) * (count[a][b] - e) / e;
        }
    // 12 degrees of freedom; 32.9 is the 0.001 critical value.
    std::cout << "chi2=" << chi2 << " ";
    assert(chi2 < 32.9);
    PASS();
}

void test_copy_step_stop_inside_draft() {
    TEST("copy_step: a stop inside the draft commits up to, not including, it");
    struct Fixed : IDraftSource {
        std::vector<int32_t> propose(const DraftContext&) override { return {1, 2, 3}; }
        bool needs_hidden_state() const override { return false; }
    };
    SpeculativeDecoder dec(std::make_unique<Fixed>(), 4);
    uint32_t keep = 0;
    std::vector<int32_t> emitted, generated{0};
    auto verify = [](const std::vector<int32_t>& t) {
        std::vector<float> l(t.size() * 4, 0.0f);
        for (size_t i = 0; i < t.size(); ++i) l[i * 4 + (i + 1) % 4] = 10.0f;   // predicts 1,2,3,0
        return l;
    };
    auto sample = [](const std::vector<float>& row) {
        return (int32_t)(std::max_element(row.begin(), row.end()) - row.begin());
    };
    const bool did = dec.copy_step({}, generated, 16, verify, [&](uint32_t k) { keep = k; }, sample,
                                   [&](int32_t t) { emitted.push_back(t); return t != 2; });
    assert(did);
    assert((emitted == std::vector<int32_t>{1, 2}));
    assert(keep == 2);   // the unfed token and draft[0]; the stop token 2 is not fed
    PASS();
}

// ── copy_step_batch: several slots in one pass, the same toy model ──────────
// A source that values random drafts with random probabilities, per slot.
struct RandomValuedDraft : IDraftSource {
    std::mt19937 rng{11};
    std::vector<int32_t> propose(const DraftContext&) override { return {}; }
    bool needs_hidden_state() const override { return false; }
    bool values_drafts() const override { return true; }
    ValuedDraft propose_valued(const DraftContext& ctx) override {
        ValuedDraft d;
        const size_t n = rng() % 7;
        double p = 1.0;
        for (size_t i = 0; i < n; ++i) {
            d.tokens.push_back(static_cast<int32_t>(rng() % kV));
            p *= (rng() % 4 == 0) ? 0.2 : 0.97;
            d.accept.push_back(p);
        }
        if (ctx.options) d.parent = random_parents(rng, n);
        return d;
    }
};

struct ToyBatch {
    std::vector<ToyRun> slots;
    int passes = 0, branched = 0;
};

// Every slot generates n tokens; each step tries one shared pass and otherwise
// decodes each slot alone. Slot s's sampler is seeded with seed + s.
static ToyBatch toy_batch(int n_slots, float temp, uint32_t seed, int n, bool copy, bool options = false) {
    ToyBatch r;
    r.slots.resize(n_slots);
    SpeculativeDecoder dec(std::make_unique<RandomValuedDraft>(), kV);
    std::vector<std::unique_ptr<Sampler>> samplers;
    for (int s = 0; s < n_slots; ++s) {
        if (temp == 0.0f) samplers.push_back(std::make_unique<GreedySampler>());
        else {
            auto t = std::make_unique<TemperatureSampler>(temp, /*rep_penalty=*/1.0f, 64, /*top_k=*/0, /*top_p=*/1.0f);
            t->seed(seed + s);
            samplers.push_back(std::move(t));
        }
        r.slots[s].out = {static_cast<int32_t>(s % kV)};
    }
    const std::vector<int32_t> prompt;
    auto live = [&](int s) { return (int)r.slots[s].out.size() <= n; };
    for (;;) {
        std::vector<int> ids;
        for (int s = 0; s < n_slots; ++s) if (live(s)) ids.push_back(s);
        if (ids.empty()) break;
        std::vector<SpeculativeDecoder::BatchSlot> batch;
        for (int s : ids) {
            SpeculativeDecoder::BatchSlot b;
            b.slot = s;
            b.prompt = &prompt;
            b.generated = &r.slots[s].out;
            b.max_draft = 15;
            b.sample = [&, s](std::vector<float>& row) { return (int32_t)samplers[s]->sample(row, {}, {}); };
            b.emit = [&, s](int32_t t) { r.slots[s].out.push_back(t); return live(s); };
            batch.push_back(std::move(b));
        }
        // The vectors `generated` points to grow inside emit: copy them first.
        std::vector<std::vector<int32_t>> gen;
        for (int s : ids) gen.push_back(r.slots[s].out);
        for (size_t i = 0; i < batch.size(); ++i) batch[i].generated = &gen[i];
        std::vector<SpeculativeDecoder::Rows> pending;
        auto verify = [&](const std::vector<SpeculativeDecoder::Rows>& rows) {
            pending = rows;
            size_t total = 0;
            std::vector<float> logits;
            for (const auto& [slot, toks, parent] : rows) {
                assert(parent.empty() || (options && parent.size() == toks.size()));
                total += toks.size();
                for (int32_t t : toks) { auto row = toy_row(t); logits.insert(logits.end(), row.begin(), row.end()); }
            }
            assert(total <= 16);
            return logits;
        };
        auto commit = [&](const std::vector<uint32_t>& keep) {
            assert(keep.size() == pending.size());
            for (size_t i = 0; i < keep.size(); ++i) {
                assert(keep[i] >= 1 && keep[i] <= pending[i].tokens.size());
                auto& fed = r.slots[pending[i].slot].fed;
                fed.insert(fed.end(), pending[i].tokens.begin(), pending[i].tokens.begin() + keep[i]);
            }
        };
        SpeculativeDecoder::CommitPathsFunc commit_paths;
        if (options) commit_paths = [&](const std::vector<std::vector<uint32_t>>& paths) {
            assert(paths.size() == pending.size());
            r.branched++;
            for (size_t i = 0; i < paths.size(); ++i)
                for (uint32_t k : paths[i]) r.slots[pending[i].slot].fed.push_back(pending[i].tokens.at(k));
        };
        if (copy && batch.size() >= 2 && dec.copy_step_batch(batch, 16, verify, commit, draft_value::kQwen4Prices, commit_paths)) { r.passes++; continue; }
        for (int s : ids) {
            const int32_t last = r.slots[s].out.back();
            r.slots[s].fed.push_back(last);
            auto row = toy_row(last);
            r.slots[s].out.push_back((int32_t)samplers[s]->sample(row, {}, {}));
        }
    }
    return r;
}

void test_copy_batch_same_streams_as_plain() {
    TEST("copy_step_batch: every slot's stream and fed rows equal plain decode (2 and 3 slots)");
    for (int n_slots : {2, 3})
        for (float temp : {0.0f, 1.0f}) {
            const ToyBatch plain = toy_batch(n_slots, temp, 5, 3000, false);
            const ToyBatch spec  = toy_batch(n_slots, temp, 5, 3000, true);
            assert(spec.passes > 100);
            for (int s = 0; s < n_slots; ++s) {
                assert(plain.slots[s].out == spec.slots[s].out);
                assert(plain.slots[s].fed == spec.slots[s].fed);
            }
            const ToyBatch tree = toy_batch(n_slots, temp, 5, 3000, true, /*options=*/true);
            assert(tree.branched > 50);
            for (int s = 0; s < n_slots; ++s) {
                assert(plain.slots[s].out == tree.slots[s].out);
                assert(plain.slots[s].fed == tree.slots[s].fed);
            }
        }
    PASS();
}

void test_copy_batch_sampling_law() {
    TEST("copy_step_batch: T=1 transition frequencies per slot (chi-square)");
    const ToyBatch r = toy_batch(2, 1.0f, 77, 150000, true);
    assert(r.passes > 5000);
    for (const ToyRun& run : r.slots) {
        double count[kV][kV] = {}, total[kV] = {};
        for (size_t i = 1; i < run.out.size(); ++i) { count[run.out[i - 1]][run.out[i]]++; total[run.out[i - 1]]++; }
        double chi2 = 0;
        for (int a = 0; a < kV; ++a)
            for (int b = 0; b < kV; ++b) {
                const double e = total[a] * kP[a][b];
                chi2 += (count[a][b] - e) * (count[a][b] - e) / e;
            }
        std::cout << "chi2=" << chi2 << " ";
        assert(chi2 < 32.9);   // 12 dof, 0.001
    }
    PASS();
}

void test_copy_batch_stop_and_finish() {
    TEST("copy_step_batch: one slot stops inside its draft, the other keeps its own rows");
    struct Fixed : IDraftSource {
        std::vector<int32_t> propose(const DraftContext&) override { return {}; }
        bool needs_hidden_state() const override { return false; }
        bool values_drafts() const override { return true; }
        ValuedDraft propose_valued(const DraftContext&) override { return {{1, 2, 3}, {0.99, 0.98, 0.97}}; }
    };
    SpeculativeDecoder dec(std::make_unique<Fixed>(), 4);
    const std::vector<int32_t> prompt, gen{0};
    std::vector<int32_t> a, b;
    std::vector<uint32_t> keep;
    auto sample = [](std::vector<float>& row) {
        return (int32_t)(std::max_element(row.begin(), row.end()) - row.begin());
    };
    std::vector<SpeculativeDecoder::BatchSlot> slots(2);
    slots[0] = {0, &prompt, &gen, 15, sample, [&](int32_t t) { a.push_back(t); return t != 2; }};
    slots[1] = {1, &prompt, &gen, 15, sample, [&](int32_t t) { b.push_back(t); return true; }};
    const bool did = dec.copy_step_batch(slots, 16,
        [](const std::vector<SpeculativeDecoder::Rows>& rows) {
            std::vector<float> l;
            for (const auto& [slot, t, parent] : rows)
                for (size_t i = 0; i < t.size(); ++i) {
                    std::vector<float> row(4, 0.0f);
                    row[(i + 1) % 4] = 10.0f;   // predicts 1,2,3,0
                    l.insert(l.end(), row.begin(), row.end());
                }
            return l;
        },
        [&](const std::vector<uint32_t>& k) { keep = k; });
    assert(did);
    assert((a == std::vector<int32_t>{1, 2}));
    assert((b == std::vector<int32_t>{1, 2, 3, 0}));
    assert((keep == std::vector<uint32_t>{2, 4}));
    // Both drafted all three; slot 0 stopped after two hits.
    assert(dec.last_draft(0).drafted == 3 && dec.last_draft(0).accepted == 2);
    assert(dec.last_draft(1).drafted == 3 && dec.last_draft(1).accepted == 3);
    assert(dec.last_draft(7).drafted == 0);
    PASS();
}

void test_copy_batch_declines_without_a_draft() {
    TEST("copy_step_batch: no draft worth it, nothing is run");
    struct None : IDraftSource {
        std::vector<int32_t> propose(const DraftContext&) override { return {}; }
        bool needs_hidden_state() const override { return false; }
        bool values_drafts() const override { return true; }
    };
    SpeculativeDecoder dec(std::make_unique<None>(), 4);
    const std::vector<int32_t> prompt, gen{0};
    std::vector<SpeculativeDecoder::BatchSlot> slots(2);
    for (auto& s : slots) s = {0, &prompt, &gen, 15, nullptr, nullptr};
    const bool did = dec.copy_step_batch(slots, 16,
        [](const std::vector<SpeculativeDecoder::Rows>&) -> std::vector<float> { assert(false); return {}; },
        [](const std::vector<uint32_t>&) { assert(false); });
    assert(!did);
    PASS();
}

static int32_t sample_plain(TemperatureSampler& sampler, int32_t last) {
    std::vector<float> l = toy_row(last);
    return (int32_t)sampler.sample(l, {}, {});
}

// ============================================================================
// Sampled guesses: a drafter DRAWS its guess x from a spread q, copy_step keeps
// it with probability min(1, p/q) and otherwise draws from max(0, p - q). The
// emitted stream must follow the toy model's law (as filtered by the request's
// sampler) whatever q is and however long the drafts are, as long as a draft's
// length depends only on spreads and earlier draws.
// ============================================================================

enum class QKind { Close, Far, Disjoint };
// Fixed: always 3 guesses. Causal: guess j+1 is drafted only if the spread it
// would be drawn from (given the guess before it) is peaked: a rule that reads
// earlier draws and the spread, and is exact. DropUnlikely: a drawn guess is
// dropped, and the draft ends, when q gave it under 0.3: the trap; biased.
enum class LenRule { Fixed, Causal, DropUnlikely };

static TokenDist toy_spread(QKind kind, int32_t prev, int p_top_k) {
    std::vector<float> w(kV);
    for (int i = 0; i < kV; ++i) {
        switch (kind) {
            case QKind::Close: w[i] = 0.85f * kP[prev][i] + 0.15f * 0.25f; break;
            case QKind::Far: w[i] = kP[prev][kV - 1 - i]; break;
            case QKind::Disjoint: w[i] = 0.0f; break;
        }
    }
    if (kind == QKind::Disjoint) {
        // Mass only on tokens the request's top_k leaves out.
        std::vector<int> order(kV);
        for (int i = 0; i < kV; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return kP[prev][a] > kP[prev][b]; });
        for (int r = p_top_k; r < kV; ++r) w[order[r]] = 1.0f + static_cast<float>(r);
    }
    float sum = 0;
    for (float x : w) sum += x;
    TokenDist d;
    for (int i = 0; i < kV; ++i)
        if (w[i] > 0) { d.ids.push_back(i); d.probs.push_back(w[i] / sum); }
    return d;
}

struct DrawingDrafter : IDraftSource {
    QKind kind; LenRule rule; int p_top_k; int n_max;
    std::mt19937_64 rng{2024};
    int drawn_calls = 0, plain_calls = 0;
    DrawingDrafter(QKind k, LenRule r, int top_k, int n = 5) : kind(k), rule(r), p_top_k(top_k), n_max(n) {}
    std::vector<int32_t> propose(const DraftContext&) override { plain_calls++; return {}; }
    DrawnDraft propose_drawn(const DraftContext& ctx) override {
        drawn_calls++;
        DrawnDraft out;
        int32_t prev = ctx.generated_tokens.back();
        for (int j = 0; j < n_max; ++j) {
            TokenDist q = toy_spread(kind, prev, p_top_k);
            if (rule == LenRule::Causal && j > 0 &&
                *std::max_element(q.probs.begin(), q.probs.end()) < 0.45f) break;   // before drawing j
            if (rule == LenRule::Fixed && j == 3) break;
            const int32_t x = dist_draw(q, uniform01(rng));
            if (rule == LenRule::DropUnlikely && dist_prob(q, x) < 0.3) break;       // after drawing j
            out.tokens.push_back(x);
            out.spread.push_back(std::move(q));
            prev = x;
        }
        return out;
    }
    bool needs_hidden_state() const override { return false; }
};

struct SampledRun {
    std::vector<int32_t> out;
    int draft_steps = 0;
    int64_t drafted = 0, accepted = 0;
};

static SampledRun toy_generate_sampled(TemperatureSampler& sampler, int n, IDraftSource* src, uint32_t cap,
                                       float verify_temperature = 1.0f) {
    SampledRun r;
    SpeculativeDecoder dec(std::unique_ptr<IDraftSource>(src), kV);
    r.out = {0};
    auto emit = [&](int32_t t) { r.out.push_back(t); return (int)r.out.size() <= n; };
    auto sample = [&](std::vector<float>& row) { return (int32_t)sampler.sample(row, {}, {}); };
    SpeculativeDecoder::SampledVerify sv;
    sv.temperature = verify_temperature;
    sv.dist = [&](std::vector<float>& row) { return sampler.final_distribution(row, {}, {}); };
    sv.uniform = [&] { return sampler.uniform01(); };
    std::vector<int32_t> prompt;
    while ((int)r.out.size() <= n) {
        auto verify = [&](const std::vector<int32_t>& toks) {
            std::vector<float> logits;
            for (int32_t t : toks) { auto row = toy_row(t); logits.insert(logits.end(), row.begin(), row.end()); }
            return logits;
        };
        if (dec.copy_step(prompt, r.out, cap, verify, [](uint32_t) {}, sample, emit, 0, &sv)) { r.draft_steps++; continue; }
        if (!emit(sample_plain(sampler, r.out.back()))) break;
    }
    r.drafted = dec.stats().tokens_drafted;
    r.accepted = dec.stats().tokens_accepted;
    return r;
}

// Chi-square of the transitions against the law the request's sampler defines.
static double transition_chi2(const SampledRun& r, int top_k, bool* off_support) {
    TemperatureSampler ref(1.0f, 1.0f, 64, top_k, 1.0f);
    double count[kV][kV] = {}, total[kV] = {};
    for (size_t i = 1; i < r.out.size(); ++i) { count[r.out[i - 1]][r.out[i]]++; total[r.out[i - 1]]++; }
    double chi2 = 0;
    *off_support = false;
    for (int a = 0; a < kV; ++a) {
        std::vector<float> row = toy_row(a);
        const TokenDist law = ref.final_distribution(row, {}, {});
        for (int b = 0; b < kV; ++b) {
            const double e = total[a] * dist_prob(law, b);
            if (e <= 0) { if (count[a][b] > 0) *off_support = true; continue; }
            chi2 += (count[a][b] - e) * (count[a][b] - e) / e;
        }
    }
    return chi2;
}

static SampledRun run_case(QKind kind, LenRule rule, int top_k, uint32_t cap, int n = 200000) {
    TemperatureSampler s(1.0f, 1.0f, 64, top_k, 1.0f);
    s.seed(31337);
    return toy_generate_sampled(s, n, new DrawingDrafter(kind, rule, top_k), cap);
}

void test_sampled_law_exact() {
    TEST("sampled guesses: stream follows the request's law (q close, far, disjoint; fixed and causal lengths)");
    struct C { const char* name; QKind k; int top_k; };
    const C cases[] = {{"close", QKind::Close, 0}, {"far", QKind::Far, 0}, {"disjoint(top_k=2)", QKind::Disjoint, 2},
                       {"far(top_k=3)", QKind::Far, 3}};
    for (const C& c : cases)
        for (LenRule rule : {LenRule::Fixed, LenRule::Causal}) {
            const SampledRun r = run_case(c.k, rule, c.top_k, 16);
            bool off = false;
            const double chi2 = transition_chi2(r, c.top_k, &off);
            std::cout << c.name << (rule == LenRule::Fixed ? "/fixed" : "/causal") << " chi2=" << chi2
                      << " accept=" << (double)r.accepted / std::max<int64_t>(1, r.drafted) << "; ";
            assert(r.draft_steps > 10000);
            assert(!off);
            assert(chi2 < 32.9);   // 12 degrees of freedom, 0.001 critical value
        }
    PASS();
}

void test_sampled_control_drop_unlikely_fails() {
    TEST("sampled guesses: negative control (dropping an unlikely draw) fails the same test");
    double worst_pass = 0, best_fail = 1e18;
    for (auto [k, top_k] : {std::pair<QKind, int>{QKind::Close, 0}, {QKind::Far, 0}, {QKind::Far, 3}}) {
        const SampledRun good = run_case(k, LenRule::Causal, top_k, 16);
        const SampledRun bad = run_case(k, LenRule::DropUnlikely, top_k, 16);
        bool off = false;
        worst_pass = std::max(worst_pass, transition_chi2(good, top_k, &off));
        const double c = transition_chi2(bad, top_k, &off);
        best_fail = std::min(best_fail, off ? 1e9 : c);
    }
    std::cout << "exact max chi2=" << worst_pass << " biased min chi2=" << best_fail << " ";
    assert(worst_pass < 32.9);
    assert(best_fail > 10 * 32.9);
    PASS();
}

void test_sampled_length_cap() {
    TEST("sampled guesses: a length cap shortens spreads with the draft and keeps the law");
    const SampledRun r = run_case(QKind::Far, LenRule::Fixed, 0, 2, 100000);
    bool off = false;
    const double chi2 = transition_chi2(r, 0, &off);
    assert(!off && chi2 < 32.9);
    assert(r.drafted <= (int64_t)r.draft_steps * 2);   // never more than the cap per step
    PASS();
}

void test_sampled_off_paths() {
    TEST("sampled guesses: temperature 0, no spread, and a null request leave today's paths alone");
    // Temperature 0 in the request: the drawing source is never asked.
    {
        auto* src = new DrawingDrafter(QKind::Close, LenRule::Fixed, 0);
        TemperatureSampler s(1.0f, 1.0f, 64, 0, 1.0f);
        SpeculativeDecoder dec(std::unique_ptr<IDraftSource>(src), kV);
        SpeculativeDecoder::SampledVerify sv;
        sv.temperature = 0.0f;
        sv.dist = [](std::vector<float>&) -> TokenDist { assert(false); return {}; };
        sv.uniform = []() -> double { assert(false); return 0; };
        std::vector<int32_t> gen{0};
        const bool did = dec.copy_step({}, gen, 16, [](auto&) { return std::vector<float>(); }, [](uint32_t) {},
                                       [](std::vector<float>&) { return 0; }, [](int32_t) { return true; }, 0, &sv);
        assert(!did);   // plain propose() gave nothing
        assert(src->plain_calls == 1 && src->drawn_calls == 0);
    }
    // A draft with no spread (a copy draft) is checked by the match rule: sample() runs, dist() never.
    {
        struct CertainDraft : IDraftSource {
            std::vector<int32_t> propose(const DraftContext&) override { return {1, 2}; }
            DrawnDraft propose_drawn(const DraftContext&) override { return {{1, 2}, {}}; }
            bool needs_hidden_state() const override { return false; }
        };
        SpeculativeDecoder dec(std::make_unique<CertainDraft>(), 4);
        SpeculativeDecoder::SampledVerify sv;
        sv.temperature = 1.0f;
        sv.dist = [](std::vector<float>&) -> TokenDist { assert(false); return {}; };
        sv.uniform = []() -> double { assert(false); return 0; };
        int sampled = 0;
        std::vector<int32_t> gen{0}, emitted;
        auto verify = [](const std::vector<int32_t>& t) { return std::vector<float>(t.size() * 4, 0.0f); };
        const bool did = dec.copy_step({}, gen, 16, verify, [](uint32_t) {},
                                       [&](std::vector<float>&) { return (int32_t)(sampled++ == 0 ? 1 : 3); },
                                       [&](int32_t t) { emitted.push_back(t); return true; }, 0, &sv);
        assert(did && sampled == 2);
        assert((emitted == std::vector<int32_t>{1, 3}));
    }
    PASS();
}

void test_sampled_request_with_all_mass_on_one_token() {
    TEST("sampled guesses: a p that is all on one token emits it (forced token)");
    struct One : IDraftSource {
        std::vector<int32_t> propose(const DraftContext&) override { return {}; }
        DrawnDraft propose_drawn(const DraftContext&) override {
            return {{2, 2}, {TokenDist{{2, 3}, {0.5f, 0.5f}}, TokenDist{{2, 3}, {0.5f, 0.5f}}}};
        }
        bool needs_hidden_state() const override { return false; }
    };
    SpeculativeDecoder dec(std::make_unique<One>(), 4);
    TemperatureSampler s(1.0f, 1.0f, 64, 0, 1.0f);
    s.seed(4);
    SpeculativeDecoder::SampledVerify sv;
    sv.temperature = 1.0f;
    sv.dist = [](std::vector<float>&) { return TokenDist{{1}, {1.0f}}; };   // forced: always token 1
    sv.uniform = [&] { return s.uniform01(); };
    std::vector<int32_t> gen{0}, emitted;
    uint32_t keep = 0;
    auto verify = [](const std::vector<int32_t>& t) { return std::vector<float>(t.size() * 4, 0.0f); };
    const bool did = dec.copy_step({}, gen, 16, verify, [&](uint32_t k) { keep = k; },
                                   [](std::vector<float>&) { return 0; },
                                   [&](int32_t t) { emitted.push_back(t); return true; }, 0, &sv);
    assert(did);
    assert((emitted == std::vector<int32_t>{1}));   // guess 2 has p = 0: replaced, the rest is dropped
    assert(keep == 1);
    PASS();
}

int main() {
    std::cout << "\n=== PromptLookup Tests ===\n" << std::endl;
    test_lookup_basic_match();
    test_lookup_no_match();
    test_lookup_match_at_end();
    test_lookup_match_at_very_end();
    test_lookup_too_few_generated();
    test_lookup_multiple_matches_takes_last();

    std::cout << "\n=== SpeculativeDecoder Tests ===\n" << std::endl;
    test_speculative_all_accepted();
    test_speculative_partial_accept();
    test_speculative_reject_first();
    test_speculative_no_draft_found();
    test_speculative_eos_in_draft();
    test_speculative_first_token_guard();
    test_speculative_stats();

    std::cout << "\n=== copy_step Tests ===\n" << std::endl;
    test_copy_step_same_stream_as_plain();
    test_copy_step_sampling_law();
    test_copy_step_stop_inside_draft();
    test_copy_batch_same_streams_as_plain();
    test_copy_batch_sampling_law();
    test_copy_batch_stop_and_finish();
    test_copy_batch_declines_without_a_draft();

    std::cout << "\n=== sampled guesses ===\n" << std::endl;
    test_sampled_law_exact();
    test_sampled_control_drop_unlikely_fails();
    test_sampled_length_cap();
    test_sampled_off_paths();
    test_sampled_request_with_all_mass_on_one_token();

    std::cout << "\n=== Results: " << tests_passed << "/" << tests_total
              << " passed ===" << std::endl;

    return (tests_passed == tests_total) ? 0 : 1;
}