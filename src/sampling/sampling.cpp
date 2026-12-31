#include "sampling.h"
#include "snapshot_io.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <numeric>
#include <vector>
#include <iostream>
#include <sstream>

namespace qinf {

void Sampler::apply_vocab_pruning(std::vector<float>& logits) {
    for (int32_t id : banned_tokens_)
        if (id >= 0 && static_cast<size_t>(id) < logits.size())
            logits[id] = -std::numeric_limits<float>::infinity();
    if (!pruned_vocab_) return;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (pruned_vocab_->find(static_cast<int32_t>(i)) == pruned_vocab_->end())
            logits[i] = -std::numeric_limits<float>::infinity();
    }
}

void Sampler::apply_bans_sparse(std::vector<float>& sparse_logits,
                                const std::vector<int32_t>& valid_ids) const {
    if (banned_tokens_.empty()) return;
    for (size_t j = 0; j < valid_ids.size() && j < sparse_logits.size(); ++j)
        if (std::find(banned_tokens_.begin(), banned_tokens_.end(), valid_ids[j]) != banned_tokens_.end())
            sparse_logits[j] = -std::numeric_limits<float>::infinity();
}

TokenDist Sampler::final_distribution(std::vector<float>&, const std::vector<int32_t>&,
                                      const std::vector<std::string>&) {
    throw std::runtime_error("Sampler::final_distribution: sampler expected one that exposes its distribution, actual one that does not");
}

TokenDist Sampler::final_distribution_sparse(std::vector<float>&, const std::vector<int32_t>&,
                                             const std::vector<int32_t>&) {
    throw std::runtime_error("Sampler::final_distribution_sparse: sampler expected one that exposes its distribution, actual one that does not");
}

float Sampler::lowest_drawable(const std::vector<float>&) const {
    throw std::runtime_error("Sampler::lowest_drawable: takes_lists() expected=true actual=false");
}

double Sampler::uniform01() {
    throw std::runtime_error("Sampler::uniform01: sampler expected one with a random generator, actual one without");
}

std::vector<int32_t> Sampler::peek_valid_set() {
    if (!grammar_active() || vocab_->empty()) {   // no grammar, or inside the gated reasoning
        cached_valid_ids_valid_ = false;
        return {};
    }

    std::vector<int32_t> valid = grammar_->get_valid_tokens(*vocab_);
    if (gate_ == Gate::AwaitFirst && gate_opener_ >= 0) valid.push_back(gate_opener_);

    // If the grammar is in an accepting state, ensure all registered stop
    // tokens are included in the valid set.
    if (grammar_->is_accepting_state()) {
        for (int32_t id : eos_token_ids_)
            valid.push_back(id);
    }

    if (pruned_vocab_) {
        valid.erase(
            std::remove_if(valid.begin(), valid.end(),
                [this](int32_t id) { return pruned_vocab_->count(id) == 0; }),
            valid.end());
    }

    // Cache the result so apply_grammar_constraints can consume it on the
    // dense path without calling get_valid_tokens a second time. Stamp the
    // grammar's state_version so apply can fail loud on a stale read.
    cached_valid_ids_         = valid;
    cached_valid_ids_valid_   = true;
    cached_valid_ids_version_ = grammar_->state_version();

    return valid;
}

void Sampler::build_token_trie(const std::vector<std::string>& vocab) {
    auto trie = std::make_shared<TokenTrie>();
    trie->build(vocab);
    share_token_trie(std::make_shared<const std::vector<std::string>>(vocab), std::move(trie));
}

void Sampler::share_token_trie(std::shared_ptr<const std::vector<std::string>> vocab, std::shared_ptr<const TokenTrie> trie) {
    if (!vocab || !trie)
        throw std::runtime_error(std::string("Sampler::share_token_trie: parameter '") + (vocab ? "trie" : "vocab") +
                                 "': expected one, actual: null");
    vocab_ = std::move(vocab);
    token_trie_ = std::move(trie);
}

void Sampler::apply_grammar_constraints(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                                        const std::vector<std::string>& token_strs) {
    if (!grammar_active()) return;   // no grammar, or inside the gated reasoning

    // Lazily build the trie on first grammar use if not yet built.
    if (!token_trie_ && !token_strs.empty()) {
        build_token_trie(token_strs);
    }
    // Attach trie to grammar for accelerated lookups.
    if (token_trie_) {
        grammar_->set_token_trie(token_trie_.get());
    }

    // Use the result cached by peek_valid_set() when available — avoids a
    // redundant get_valid_tokens call on the dense decode path. The cache
    // is stamped with the grammar's state_version at write time; assert it
    // still matches before consuming, else the cache is stale (caller ran
    // accept_token between peek and apply).
    std::vector<int32_t> valid_tokens;
    if (cached_valid_ids_valid_) {
        const uint64_t current_version = grammar_->state_version();
        if (current_version != cached_valid_ids_version_) {
            throw std::runtime_error(
                "Sampler::apply_grammar_constraints: stale cached_valid_ids_; "
                "expected: grammar->state_version() == cached_valid_ids_version_ ("
                + std::to_string(cached_valid_ids_version_) + "), "
                "actual: " + std::to_string(current_version));
        }
        valid_tokens            = std::move(cached_valid_ids_);
        cached_valid_ids_valid_ = false;
    } else {
        valid_tokens = grammar_->get_valid_tokens(token_strs);
        // (peek_valid_set already added the opener to a cached set.)
        if (gate_ == Gate::AwaitFirst && gate_opener_ >= 0) valid_tokens.push_back(gate_opener_);
    }

    if (valid_tokens.empty()) {
        std::cerr << "[GrammarVocab] ERROR: Grammar is stuck! No valid tokens found in vocabulary.\n";
        std::cerr << "  Context (last 5 tokens):\n";
        int start = std::max(0, (int)last_tokens.size() - 5);
        for (size_t i = start; i < last_tokens.size(); ++i) {
            std::cerr << "'" << token_strs[last_tokens[i]] << "' ";
        }
        std::cerr << "\n";
        grammar_->dump_expected();
        std::cerr << "  Action: Forcing EOS to prevent crash.\n" << std::endl;

        for (size_t i = 0; i < logits.size(); ++i)
            logits[i] = -std::numeric_limits<float>::infinity();
        for (int32_t id : eos_token_ids_) {
            if (id >= 0 && static_cast<size_t>(id) < logits.size())
                logits[id] = 0.0f;
        }
        return;
    }

    const size_t vocab_size = logits.size();
    std::vector<bool> valid_mask(vocab_size, false);
    for (int32_t id : valid_tokens) valid_mask[id] = true;

    if (grammar_->is_accepting_state()) {
        for (int32_t id : eos_token_ids_) {
            if (static_cast<size_t>(id) < vocab_size)
                valid_mask[id] = true;
        }
    }

    for (size_t i = 0; i < vocab_size; ++i) {
        if (!valid_mask[i])
            logits[i] = -std::numeric_limits<float>::infinity();
    }
}

// ---- GreedySampler ----

void GreedySampler::apply_repetition_penalty(std::vector<float>& logits,
                                              const std::vector<int32_t>& last_tokens) {
    if (repetition_penalty_ == 1.0f || last_tokens.empty()) return;
    const size_t lookback = std::min(static_cast<size_t>(repetition_lookback_), last_tokens.size());
    std::unordered_set<int32_t> recent(last_tokens.end() - lookback, last_tokens.end());
    for (int32_t id : recent) {
        if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
            logits[id] = logits[id] < 0 ? logits[id] * repetition_penalty_
                                        : logits[id] / repetition_penalty_;
        }
    }
}

void Sampler::apply_repetition_penalty_sparse(std::vector<float>& sparse_logits,
                                               const std::vector<int32_t>& valid_ids,
                                               const std::vector<int32_t>& last_tokens,
                                               float penalty, int lookback) {
    if (penalty == 1.0f || last_tokens.empty()) return;
    const size_t window = std::min(static_cast<size_t>(lookback), last_tokens.size());
    std::unordered_set<int32_t> recent(last_tokens.end() - window, last_tokens.end());
    for (size_t j = 0; j < valid_ids.size(); ++j) {
        if (recent.count(valid_ids[j])) {
            sparse_logits[j] = sparse_logits[j] < 0 ? sparse_logits[j] * penalty
                                                     : sparse_logits[j] / penalty;
        }
    }
}

int GreedySampler::constrained_argmax(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                                      const std::vector<std::string>& token_strs) {
    if (logits.empty()) throw std::runtime_error("Cannot sample from empty logits");
    apply_vocab_pruning(logits);
    if (grammar_ && !token_strs.empty())
        apply_grammar_constraints(logits, last_tokens, token_strs);
    apply_repetition_penalty(logits, last_tokens);
    auto max_it = std::max_element(logits.begin(), logits.end());
    return static_cast<int>(std::distance(logits.begin(), max_it));
}

int GreedySampler::sample(std::vector<float>& logits,
                          const std::vector<int32_t>& last_tokens,
                          const std::vector<std::string>& token_strs) {
    return constrained_argmax(logits, last_tokens, token_strs);
}

TokenDist GreedySampler::final_distribution(std::vector<float>& logits,
                                            const std::vector<int32_t>& last_tokens,
                                            const std::vector<std::string>& token_strs) {
    return {{constrained_argmax(logits, last_tokens, token_strs)}, {1.0f}};
}

int32_t GreedySampler::sample_sparse(std::vector<float>& sparse_logits,
                                      const std::vector<int32_t>& valid_ids,
                                      const std::vector<int32_t>& last_tokens) {
    if (sparse_logits.empty())
        throw std::runtime_error("sample_sparse: empty logits; expected: non-empty, actual: 0");
    if (sparse_logits.size() != valid_ids.size())
        throw std::runtime_error("sample_sparse: sparse_logits.size() != valid_ids.size(); expected: equal, actual: "
                                 + std::to_string(sparse_logits.size()) + " vs "
                                 + std::to_string(valid_ids.size()));
    apply_bans_sparse(sparse_logits, valid_ids);
    Sampler::apply_repetition_penalty_sparse(sparse_logits, valid_ids, last_tokens,
                                              repetition_penalty_, repetition_lookback_);
    const size_t j = static_cast<size_t>(
        std::distance(sparse_logits.begin(),
                      std::max_element(sparse_logits.begin(), sparse_logits.end())));
    if (j >= valid_ids.size())
        throw std::runtime_error("sample_sparse: argmax index out of range; expected: < "
                                 + std::to_string(valid_ids.size()) + ", actual: "
                                 + std::to_string(j));
    const int32_t id = valid_ids[j];
    if (id < 0)
        throw std::runtime_error("sample_sparse: returned id from valid_ids is negative; expected: >= 0, actual: "
                                 + std::to_string(id));
    return id;
}

// ---- Top-k selection ----

std::vector<std::pair<int, float>> top_k_by_logit(const std::vector<float>& logits, size_t k) {
    const size_t n = logits.size();
    if (k == 0 || k > n)
        throw std::runtime_error("top_k_by_logit: k; expected: in [1, " + std::to_string(n)
                                 + "], actual: " + std::to_string(k));
    // Total order. The tie break is explicit because the sampler supports a
    // caller-chosen seed (OpenAI `seed`) and a reproducible draw stream needs a
    // reproducible candidate list.
    const auto better = [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    };
    std::vector<std::pair<int, float>> best;
    best.reserve(k);
    for (size_t i = 0; i < k; ++i) best.emplace_back(static_cast<int>(i), logits[i]);

    // `best` is a heap with its worst entry in front. Ids are scanned in ascending
    // order, so an equal logit loses the tie and only a strictly higher one enters.
    // Almost no block holds one: the inner test vectorizes and skips the rest. This
    // runs per token while the GPU waits; copying the vocabulary into pairs for
    // nth_element took about 1 ms at 248 320 tokens (M5 Pro, 2026-12-16).
    if (k < n) {
        constexpr size_t kBlock = 64;
        std::make_heap(best.begin(), best.end(), better);
        for (size_t i = k; i < n; i += kBlock) {
            const size_t end = std::min(i + kBlock, n);
            const float worst = best.front().second;
            unsigned any = 0;
            for (size_t j = i; j < end; ++j) any |= static_cast<unsigned>(logits[j] > worst);
            if (!any) continue;
            for (size_t j = i; j < end; ++j) {
                if (!(logits[j] > best.front().second)) continue;
                std::pop_heap(best.begin(), best.end(), better);
                best.back() = {static_cast<int>(j), logits[j]};
                std::push_heap(best.begin(), best.end(), better);
            }
        }
    }
    std::sort(best.begin(), best.end(), better);
    return best;
}

// ---- TemperatureSampler ----

TemperatureSampler::TemperatureSampler(float temperature, float repetition_penalty,
                                       int repetition_lookback, int top_k, float top_p,
                                       float min_p)
    : temperature_(temperature),
      repetition_penalty_(repetition_penalty),
      repetition_lookback_(repetition_lookback),
      top_k_(top_k),
      top_p_(top_p),
      min_p_(min_p)
{
    std::random_device rd;
    gen_ = std::mt19937(rd());
}

void TemperatureSampler::apply_repetition_penalty(std::vector<float>& logits,
                                                   const std::vector<int32_t>& last_tokens) {
    if (repetition_penalty_ == 1.0f || last_tokens.empty()) return;
    const size_t lookback = std::min(static_cast<size_t>(repetition_lookback_), last_tokens.size());
    std::unordered_set<int32_t> recent(last_tokens.end() - lookback, last_tokens.end());
    for (int32_t id : recent) {
        if (id >= 0 && static_cast<size_t>(id) < logits.size()) {
            logits[id] = logits[id] < 0 ? logits[id] * repetition_penalty_
                                        : logits[id] / repetition_penalty_;
        }
    }
}

void TemperatureSampler::constrain(std::vector<float>& logits, const std::vector<int32_t>& last_tokens,
                                   const std::vector<std::string>& token_strs) {
    if (logits.empty()) throw std::runtime_error("Cannot sample from empty logits");

    apply_vocab_pruning(logits);

    if (grammar_ && !token_strs.empty())
        apply_grammar_constraints(logits, last_tokens, token_strs);

    apply_repetition_penalty(logits, last_tokens);
}

TokenDist TemperatureSampler::shape(std::vector<float>& logits, const std::vector<int32_t>* ids) const {
    const size_t vocab_size = logits.size();
    for (size_t i = 0; i < vocab_size; ++i)
        logits[i] /= temperature_;

    // Only the top-k candidates can survive, so rank only that many (0 = all).
    const bool limited = top_k_ > 0 && top_k_ < static_cast<int>(vocab_size);
    std::vector<std::pair<int, float>> sorted =
        top_k_by_logit(logits, limited ? static_cast<size_t>(top_k_) : vocab_size);

    if (top_p_ > 0.0f && top_p_ < 1.0f) {
        const float max_l = sorted[0].second;
        float sum_exp = 0.0f;
        for (const auto& p : sorted) sum_exp += expf(p.second - max_l);
        float cum = 0.0f;
        size_t cutoff = sorted.size();
        for (size_t i = 0; i < sorted.size(); ++i) {
            cum += expf(sorted[i].second - max_l) / sum_exp;
            if (cum >= top_p_) { cutoff = i + 1; break; }
        }
        sorted.resize(cutoff);
    }

    if (min_p_ > 0.0f) {
        // p >= min_p * p_max  <=>  logit >= logit_max + ln(min_p); `sorted` is
        // descending, so the survivors are a prefix (sorted[0] always stays).
        const float floor_l = sorted[0].second + logf(min_p_);
        size_t cutoff = sorted.size();
        for (size_t i = 1; i < sorted.size(); ++i)
            if (sorted[i].second < floor_l) { cutoff = i; break; }
        sorted.resize(cutoff);
    }

    const float max_l = sorted[0].second;
    float sum_exp = 0.0f;
    TokenDist d;
    d.ids.reserve(sorted.size());
    d.probs.reserve(sorted.size());
    for (const auto& p : sorted) {
        float e = expf(p.second - max_l);
        d.ids.push_back(ids ? (*ids)[static_cast<size_t>(p.first)] : p.first);
        d.probs.push_back(e);
        sum_exp += e;
    }
    for (float& p : d.probs) p /= sum_exp;
    return d;
}

int TemperatureSampler::sample(std::vector<float>& logits,
                               const std::vector<int32_t>& last_tokens,
                               const std::vector<std::string>& token_strs) {
    constrain(logits, last_tokens, token_strs);

    if (temperature_ <= 0.0f) {
        auto max_it = std::max_element(logits.begin(), logits.end());
        return static_cast<int>(std::distance(logits.begin(), max_it));
    }

    const TokenDist d = shape(logits);
    std::discrete_distribution<> dist(d.probs.begin(), d.probs.end());
    return d.ids[dist(gen_)];
}

TokenDist TemperatureSampler::final_distribution(std::vector<float>& logits,
                                                 const std::vector<int32_t>& last_tokens,
                                                 const std::vector<std::string>& token_strs) {
    constrain(logits, last_tokens, token_strs);

    if (temperature_ <= 0.0f) {
        auto max_it = std::max_element(logits.begin(), logits.end());
        return {{static_cast<int32_t>(std::distance(logits.begin(), max_it))}, {1.0f}};
    }
    return shape(logits);
}

TokenDist TemperatureSampler::final_distribution_sparse(std::vector<float>& scores,
                                                         const std::vector<int32_t>& ids,
                                                         const std::vector<int32_t>& last_tokens) {
    if (scores.empty())
        throw std::runtime_error("sample_sparse: empty logits; expected: non-empty, actual: 0");
    if (scores.size() != ids.size())
        throw std::runtime_error("sample_sparse: sparse_logits.size() != valid_ids.size(); expected: equal, actual: "
                                 + std::to_string(scores.size()) + " vs "
                                 + std::to_string(ids.size()));

    apply_bans_sparse(scores, ids);
    Sampler::apply_repetition_penalty_sparse(scores, ids, last_tokens, repetition_penalty_, repetition_lookback_);

    TokenDist d;
    if (temperature_ <= 0.0f) {
        const auto best = std::max_element(scores.begin(), scores.end());
        d = {{ids[static_cast<size_t>(best - scores.begin())]}, {1.0f}};
    } else {
        d = shape(scores, &ids);
    }
    for (const int32_t id : d.ids)
        if (id < 0)
            throw std::runtime_error("sample_sparse: returned id from valid_ids is negative; expected: >= 0, actual: "
                                     + std::to_string(id));
    return d;
}

int32_t TemperatureSampler::sample_sparse(std::vector<float>& sparse_logits,
                                           const std::vector<int32_t>& valid_ids,
                                           const std::vector<int32_t>& last_tokens) {
    const TokenDist d = final_distribution_sparse(sparse_logits, valid_ids, last_tokens);
    if (temperature_ <= 0.0f) return d.ids[0];
    std::discrete_distribution<> dist(d.probs.begin(), d.probs.end());
    return d.ids[static_cast<size_t>(dist(gen_))];
}

// A list holds a few thousand words; ranking more than this many of them is no draw it was made for.
static constexpr int kMaxListTopK = 128;

bool TemperatureSampler::takes_lists() const {
    return !grammar_ && !pruned_vocab_ && banned_tokens().empty() && repetition_penalty_ == 1.0f &&
           (temperature_ <= 0.0f || (top_k_ > 0 && top_k_ <= kMaxListTopK));
}

float TemperatureSampler::lowest_drawable(const std::vector<float>& scores) const {
    if (temperature_ <= 0.0f) return *std::max_element(scores.begin(), scores.end());
    const auto best = top_k_by_logit(scores, std::min(static_cast<size_t>(top_k_), scores.size()));
    const float last = best.back().second;                             // top_k
    return min_p_ > 0.0f ? std::max(last, best[0].second + temperature_ * logf(min_p_)) : last;
}

// --- L1 snapshot: mt19937 engine state ---
// std::mt19937 exposes no "draw counter"; its operator<< / operator>> serialize
// the full internal state (the 624-word array + position) as space-separated
// decimal text. That round-trips exactly and portably, so a restored sampler
// produces a bit-identical draw sequence. We carry it as a length-prefixed
// string in the snapshot stream.
void TemperatureSampler::write_rng_state(qinf::session::SnapshotWriter& w) const {
    std::ostringstream oss;
    oss << gen_;
    w.put_string(oss.str());
}

void TemperatureSampler::read_rng_state(qinf::session::SnapshotReader& r) {
    std::string state = r.get_string();
    std::istringstream iss(state);
    iss >> gen_;
    if (iss.fail()) {
        throw std::runtime_error(
            "sampler_rng: field \"mt19937_state\" expected a valid serialized "
            "std::mt19937 state, got an unparseable string of length " +
            std::to_string(state.size()));
    }
}

} // namespace qinf