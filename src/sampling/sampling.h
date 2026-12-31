#pragma once

#include "grammar_vocab.h"
#include "token_dist.h"
#include "token_trie.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>
#include <string>

namespace qinf::session {
class SnapshotWriter;
class SnapshotReader;
}  // namespace qinf::session

namespace qinf {

class Sampler {
public:
    virtual ~Sampler() = default;

    // --- L1 session snapshot: stochastic (RNG) state ---
    // A sampler's only non-derivable control state is its PRNG. Greedy sampling
    // is deterministic, so the base is a no-op; TemperatureSampler overrides to
    // serialize its std::mt19937 engine state exactly (bitwise-restorable).
    // last_tokens is NOT sampler state — it is a window over the caller's token
    // vector (see TokenSequenceSection), passed into sample() per call.
    // Co-located section: src/sampling/sampling_snapshot.{h,cpp}.
    virtual bool has_rng_state() const { return false; }
    virtual void write_rng_state(qinf::session::SnapshotWriter&) const {}
    virtual void read_rng_state(qinf::session::SnapshotReader&) {}

    // Sample a token ID from full-vocab logits.
    // last_tokens: recent token history for repetition penalty.
    // token_strs:  vocab[i] = decoded string of token i (for grammar constraints).
    virtual int sample(std::vector<float>& logits,
                       const std::vector<int32_t>& last_tokens,
                       const std::vector<std::string>& token_strs) = 0;

    // The distribution sample() draws from for the same arguments: after bans,
    // grammar, penalties, temperature, top_k, top_p and min_p, best first.
    // Temperature 0 gives all mass on the argmax. Consumes no random numbers.
    // Speculative sampling reads it; the dense path only.
    virtual TokenDist final_distribution(std::vector<float>& logits,
                                         const std::vector<int32_t>& last_tokens,
                                         const std::vector<std::string>& token_strs);

    // A uniform draw in [0, 1) from the sampler's own generator, so a verifier
    // that draws on its behalf keeps the request's seed meaningful. Throws for
    // a sampler without one (greedy).
    virtual double uniform01();

    // The request's temperature; 0 for a sampler that takes the argmax.
    virtual float temperature() const { return 0.0f; }

    // Sample from sparse logits produced by the sparse LM head.
    // sparse_logits[j] is the logit for token valid_ids[j].
    // Grammar and pruning are already encoded in valid_ids (caller ran
    // peek_valid_set); this method only applies repetition penalty and
    // the subclass's own sampling strategy.
    // Returns the selected token ID (not the index into sparse_logits).
    virtual int32_t sample_sparse(std::vector<float>& sparse_logits,
                                  const std::vector<int32_t>& valid_ids,
                                  const std::vector<int32_t>& last_tokens) = 0;

    // final_distribution() for the scores of a few words: scores[j] belongs to
    // word ids[j]. The distribution sample_sparse() draws from.
    virtual TokenDist final_distribution_sparse(std::vector<float>& scores,
                                                const std::vector<int32_t>& ids,
                                                const std::vector<int32_t>& last_tokens);

    // Can this sampler draw from a list of the best words instead of all of them?
    // False when it may read any word's score: a grammar, pruned or banned words, a
    // repetition penalty, no small top_k.
    virtual bool takes_lists() const { return false; }
    // For a sampler that does: no word below this score can be drawn, given the
    // listed scores (which hold the best words).
    virtual float lowest_drawable(const std::vector<float>& scores) const;

    // Attach a grammar constraint (vocab-scan, Option B).
    void set_grammar(GrammarVocab* grammar) { grammar_ = grammar; }

    // Attach a vocab pruning set (optional).
    void set_pruned_vocab(const std::unordered_set<int32_t>* pruned_vocab) {
        pruned_vocab_ = pruned_vocab;
    }

    // Tokens this sampler must never return (optional; empty = none). Their
    // logits are set to -inf on every path, dense and sparse, before any other
    // constraint. The server bans a tool format's call opener for
    // tool_choice "none" (docs/plan-tool-calling.md).
    void set_banned_tokens(std::vector<int32_t> ids) { banned_tokens_ = std::move(ids); }
    const std::vector<int32_t>& banned_tokens() const { return banned_tokens_; }

    // Reasoning gate for the grammar (optional): the grammar does not apply
    // inside the model's reasoning block, which a single opener token and a
    // single closer token delimit (<think>…</think>, <|channel>…<channel|>).
    //   start_inside=false: the first token may be the opener (then reasoning
    //     runs unconstrained) or any grammar-valid token (then the grammar is
    //     active from there on).
    //   start_inside=true: the prompt already opened the block, so sampling is
    //     unconstrained until the closer.
    // After the closer the grammar is active; the opener and closer are never
    // fed to the grammar. Used by tool_choice "required" / a named function
    // (docs/plan-tool-calling.md P4): the thought is free and costs no grammar
    // scan, the call is constrained.
    void set_grammar_gate(int32_t opener, int32_t closer, bool start_inside) {
        gate_opener_ = opener;
        gate_closer_ = closer;
        gate_ = start_inside ? Gate::AwaitCloser : Gate::AwaitFirst;
    }
    // True when the grammar (if any) constrains the next token.
    bool grammar_active() const { return grammar_ && gate_ != Gate::AwaitCloser; }

    // Register a stop token ID. Call once per stop token at init;
    // duplicates are silently ignored.
    void add_eos_token_id(int32_t id) {
        if (id >= 0 && std::find(eos_token_ids_.begin(), eos_token_ids_.end(), id) == eos_token_ids_.end())
            eos_token_ids_.push_back(id);
    }

    // What a grammar needs beside the logits: the decoded vocabulary (so peek_valid_set
    // takes no per-step parameter) and its TokenTrie, both immutable. build: this
    // sampler's own, from a copy. share: one pair for the samplers of all slots.
    void build_token_trie(const std::vector<std::string>& vocab);
    void share_token_trie(std::shared_ptr<const std::vector<std::string>> vocab, std::shared_ptr<const TokenTrie> trie);

    // Return the set of valid token IDs under the current grammar + pruning
    // constraints, without consuming any grammar state or touching logits.
    // Returns an empty vector when no constraints are active — caller treats
    // that as "use dense path."  Call this BEFORE the forward pass so the
    // result can drive sparse-head selection.
    // The result is cached: the next call to apply_grammar_constraints will
    // consume it instead of recomputing, eliminating the double-call on the
    // dense path.
    std::vector<int32_t> peek_valid_set();

    // Registered stop token IDs (for forced-run termination in decode_step).
    const std::vector<int32_t>& eos_token_ids() const { return eos_token_ids_; }

    // Advance grammar state after a token is committed.
    // No-op when no grammar is attached.
    void accept_token(int32_t token_id) {
        if (gate_ == Gate::AwaitCloser) {
            if (token_id == gate_closer_) gate_ = Gate::Active;
            return;
        }
        if (gate_ == Gate::AwaitFirst) {
            if (token_id == gate_opener_) { gate_ = Gate::AwaitCloser; return; }
            gate_ = Gate::Active;
        }
        if (grammar_) grammar_->accept_token(token_id, *vocab_);
    }

protected:
    void apply_vocab_pruning(std::vector<float>& logits);   // and the banned tokens
    void apply_bans_sparse(std::vector<float>& sparse_logits, const std::vector<int32_t>& valid_ids) const;
    void apply_grammar_constraints(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                                   const std::vector<std::string>& token_strs);
    static void apply_repetition_penalty_sparse(std::vector<float>& sparse_logits,
                                                const std::vector<int32_t>& valid_ids,
                                                const std::vector<int32_t>& last_tokens,
                                                float penalty, int lookback);

    GrammarVocab* grammar_     = nullptr;
    const std::unordered_set<int32_t>* pruned_vocab_ = nullptr;
    std::vector<int32_t> banned_tokens_;
    enum class Gate { Active, AwaitFirst, AwaitCloser };
    Gate    gate_        = Gate::Active;   // Active: no gate (the default)
    int32_t gate_opener_ = -1;
    int32_t gate_closer_ = -1;
    std::vector<int32_t> eos_token_ids_;
    std::shared_ptr<const TokenTrie> token_trie_;
    std::shared_ptr<const std::vector<std::string>> vocab_ = std::make_shared<std::vector<std::string>>();   // never null

    // Cache populated by peek_valid_set(); consumed (and cleared) by
    // apply_grammar_constraints() to avoid a redundant get_valid_tokens call
    // on the dense decode path.
    //
    // cached_valid_ids_version_ is stamped from GrammarVocab::state_version()
    // at write time. apply_grammar_constraints asserts the grammar's current
    // version matches before consuming — a mismatch means accept_token was
    // called between peek and apply and the cache is stale.
    std::vector<int32_t> cached_valid_ids_;
    bool                 cached_valid_ids_valid_   = false;
    uint64_t             cached_valid_ids_version_ = 0;
};

// Argmax over the (optionally grammar-masked) logits.
//
// The default is a TRUE argmax: repetition_penalty 1.0, i.e. no penalty. This
// is what "greedy" means everywhere else, and it is what §1's byte-reproducible
// greedy-decode claim rests on. It used to default to 1.2, which silently
// steered every temperature-0 generation away from the model's actual argmax
// and made us look like we diverged from other engines when we did not --
// see docs/engine-divergence-probe-results.md.
//
// A caller that wants penalized argmax must now ask for it explicitly at the
// construction site, where it is visible, rather than inheriting it from a
// default.
class GreedySampler : public Sampler {
public:
    explicit GreedySampler(float repetition_penalty = 1.0f,
                           int   repetition_lookback = 32)
        : repetition_penalty_(repetition_penalty),
          repetition_lookback_(repetition_lookback) {}

    int sample(std::vector<float>& logits,
               const std::vector<int32_t>& last_tokens,
               const std::vector<std::string>& token_strs = {}) override;

    TokenDist final_distribution(std::vector<float>& logits,
                                 const std::vector<int32_t>& last_tokens,
                                 const std::vector<std::string>& token_strs) override;

    int32_t sample_sparse(std::vector<float>& sparse_logits,
                          const std::vector<int32_t>& valid_ids,
                          const std::vector<int32_t>& last_tokens) override;

private:
    // Bans, grammar and penalty; the argmax of what is left.
    int constrained_argmax(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                           const std::vector<std::string>& token_strs);
    void apply_repetition_penalty(std::vector<float>& logits,
                                  const std::vector<int32_t>& last_tokens);
    float repetition_penalty_;
    int   repetition_lookback_;
};

// The k highest logits as (token id, logit), best first: logit descending, token
// id ascending on exact ties. Needs 0 < k <= logits.size() and no NaN.
std::vector<std::pair<int, float>> top_k_by_logit(const std::vector<float>& logits, size_t k);

class TemperatureSampler : public Sampler {
public:
    explicit TemperatureSampler(float temperature        = 0.7f,
                                float repetition_penalty = 1.1f,
                                int   repetition_lookback = 64,
                                int   top_k              = 40,
                                float top_p              = 0.95f,
                                float min_p              = 0.0f);

    int sample(std::vector<float>& logits,
               const std::vector<int32_t>& last_tokens,
               const std::vector<std::string>& token_strs) override;

    TokenDist final_distribution(std::vector<float>& logits,
                                 const std::vector<int32_t>& last_tokens,
                                 const std::vector<std::string>& token_strs) override;
    double uniform01() override { return qinf::uniform01(gen_); }
    float temperature() const override { return temperature_; }

    int32_t sample_sparse(std::vector<float>& sparse_logits,
                          const std::vector<int32_t>& valid_ids,
                          const std::vector<int32_t>& last_tokens) override;

    TokenDist final_distribution_sparse(std::vector<float>& scores,
                                        const std::vector<int32_t>& ids,
                                        const std::vector<int32_t>& last_tokens) override;
    bool takes_lists() const override;
    float lowest_drawable(const std::vector<float>& scores) const override;

    // Deterministic reproducibility: reseed the engine to a caller-chosen value
    // (e.g. an OpenAI `seed`). Omit to keep the random_device seeding the ctor
    // applies (non-deterministic — the default).
    void seed(uint32_t value) { gen_.seed(value); }

    // L1 snapshot: serialize/restore the mt19937 engine state exactly.
    bool has_rng_state() const override { return true; }
    void write_rng_state(qinf::session::SnapshotWriter&) const override;
    void read_rng_state(qinf::session::SnapshotReader&) override;

private:
    // Bans, grammar and penalty (the steps before temperature).
    void constrain(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                   const std::vector<std::string>& token_strs);
    // Temperature, top_k, top_p, min_p, softmax: candidates best first. The one
    // implementation all of them use, for whole rows (ids null: a score's place is
    // its word) and for listed ones.
    TokenDist shape(std::vector<float>& logits, const std::vector<int32_t>* ids = nullptr) const;
    void apply_repetition_penalty(std::vector<float>& logits,
                                  const std::vector<int32_t>& last_tokens);

    float temperature_;
    float repetition_penalty_;
    int   repetition_lookback_;
    int   top_k_;
    float top_p_;
    // Keep only tokens with p >= min_p * p_max, applied after top_k/top_p and
    // before the draw. 0 = off.
    float min_p_;
    std::mt19937 gen_;
};

} // namespace qinf