#pragma once
// hybrid_draft.h — copy drafting first, a drafter model when copy has nothing
// worth verifying (--speculative dflash).
//
// Per step: take the copy draft by value (draft_value.h). If it is worth at
//   least theta, use it. Otherwise run the drafter, turn its probabilities into
//   acceptance through a measured table, and take the most valuable of copy,
//   drafter and nothing. The drafter pass is spent by then, so every choice is
//   valued with it in the cost.
// Guesses only: copy_step accepts a token when the request's own sampler draws
//   it, so the output distribution does not change.
// Several decoding slots (propose_valued) use the copy source alone.
// Layering: sampling/ does not depend on models/, so the drafter is reached
//   through a std::function (the MtpDraft pattern).
// Unit test: tests/unit/test_hybrid_draft.cpp

#include "draft_source.h"
#include "draft_value.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qinf {

// What the drafter guesses after the pending token.
struct DrafterGuess {
    std::vector<int32_t> tokens;
    std::vector<float>   probs;   // its own probability of each, given the ones before
};

// P(guess j is accepted | all before it were), by depth and by the drafter's
// own probability for it.
struct DrafterAcceptTable {
    static constexpr int kDepths = 3;   // j = 0, 1, 2 and deeper
    static constexpr int kProbs = 7;    // below 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, and above
    float p[kDepths][kProbs];

    static int depth_bucket(std::size_t j) { return j < 2 ? static_cast<int>(j) : 2; }
    static int prob_bucket(double prob) {
        constexpr double edge[kProbs - 1] = {0.3, 0.5, 0.7, 0.85, 0.95, 0.99};
        int b = 0;
        while (b < kProbs - 1 && prob >= edge[b]) ++b;
        return b;
    }
};

// Measured 2026-12-17 on the gate's sets A and B (16 Qwen4 prompts, T = 1, two
// seeds): of the drafter guesses reached, how many the sampler drew. Rows: guess
// 1, 2, 3 and later; columns: the drafter's own probability below 0.3, 0.5,
// 0.7, 0.85, 0.95, 0.99, and above. 218 to 1130 guesses per cell. Re-measure
// with tests/perf/hybrid_gate (arm calib<theta>) for another drafter.
inline constexpr DrafterAcceptTable kQwen4Dflash2Accept = {{
    {0.186f, 0.346f, 0.494f, 0.642f, 0.840f, 0.950f, 0.995f},
    {0.151f, 0.326f, 0.516f, 0.671f, 0.850f, 0.968f, 0.987f},
    {0.175f, 0.297f, 0.510f, 0.680f, 0.838f, 0.931f, 0.988f},
}};

struct HybridDraftConfig {
    double theta = 1.6;           // a copy draft worth this much is used as it is (sets A and B)
    double drafter_cost = 0.3;    // one drafter pass, in plain decode steps
    const DrafterAcceptTable* table = nullptr;   // required
};

class HybridDraft : public IDraftSource {
public:
    // (slot, pending token) -> guesses for the tokens after it. Empty = none.
    using DrafterFn = std::function<DrafterGuess(uint32_t, int32_t)>;
    enum class Source { None = 0, Copy = 1, Drafter = 2 };

    HybridDraft(std::unique_ptr<IDraftSource> copy, DrafterFn drafter, HybridDraftConfig config)
        : copy_(std::move(copy)), drafter_(std::move(drafter)), config_(config) {
        if (!copy_ || !copy_->values_drafts())
            throw std::runtime_error("HybridDraft: parameter 'copy' expected a source that values its drafts "
                                     "(suffix with --suffix-length value), actual one that does not");
        if (!drafter_)
            throw std::runtime_error("HybridDraft: parameter 'drafter' expected callable, actual empty");
        if (!config_.table)
            throw std::runtime_error("HybridDraft: parameter 'table' expected an acceptance table, actual null");
        if (!(config_.drafter_cost >= 0.0))
            throw std::runtime_error("HybridDraft: parameter 'drafter_cost' expected >= 0, actual " +
                                     std::to_string(config_.drafter_cost));
    }

    std::vector<int32_t> propose(const DraftContext& ctx) override {
        if (ctx.slot >= last_.size()) last_.resize(ctx.slot + 1, Source::None);
        last_[ctx.slot] = Source::None;
        ValuedDraft copy = copy_->propose_valued(ctx);
        const Choice plain_copy = best(copy.accept, 0.0);
        if (plain_copy.length > 0 && plain_copy.value >= config_.theta)
            return take(ctx.slot, Source::Copy, std::move(copy.tokens), plain_copy.length);
        if (ctx.generated_tokens.empty()) return {};

        ++drafter_calls_;
        DrafterGuess g = drafter_(ctx.slot, ctx.generated_tokens.back());
        if (g.tokens.size() != g.probs.size())
            throw std::runtime_error("HybridDraft: drafter 'probs' expected one per token (" +
                                     std::to_string(g.tokens.size()) + "), actual " +
                                     std::to_string(g.probs.size()));
        const Choice c = best(copy.accept, config_.drafter_cost);
        const Choice d = best(accept_of(g.probs), config_.drafter_cost);
        if (d.length > 0 && d.value > c.value)
            return take(ctx.slot, Source::Drafter, std::move(g.tokens), d.length);
        if (c.length > 0) return take(ctx.slot, Source::Copy, std::move(copy.tokens), c.length);
        return {};
    }

    bool values_drafts() const override { return true; }
    ValuedDraft propose_valued(const DraftContext& ctx) override { return copy_->propose_valued(ctx); }
    bool needs_hidden_state() const override { return false; }

    // Where the last propose() for `slot` took its draft from.
    Source last_source(uint32_t slot) const { return slot < last_.size() ? last_[slot] : Source::None; }
    long drafter_calls() const { return drafter_calls_; }

    // Cumulative acceptance of the drafter's guesses.
    std::vector<double> accept_of(const std::vector<float>& probs) const {
        std::vector<double> out;
        out.reserve(probs.size());
        double all = 1.0;
        for (std::size_t j = 0; j < probs.size(); ++j) {
            all *= config_.table->p[DrafterAcceptTable::depth_bucket(j)][DrafterAcceptTable::prob_bucket(probs[j])];
            out.push_back(all);
        }
        return out;
    }

private:
    struct Choice {
        int    length = 0;
        double value = 0.0;
    };
    // The most valuable prefix: tokens per plain step, `spent` already paid.
    // Length 0 (a plain step) is worth 1 / (spent + 1).
    static Choice best(const std::vector<double>& accept, double spent) {
        Choice out{0, 1.0 / (spent + 1.0)};
        double expected = 0.0;
        for (std::size_t j = 0; j < accept.size(); ++j) {
            expected += accept[j];
            const double v = (1.0 + expected) / (spent + draft_value::verify_cost(static_cast<int>(j) + 2));
            if (v > out.value) out = {static_cast<int>(j) + 1, v};
        }
        return out;
    }
    std::vector<int32_t> take(uint32_t slot, Source from, std::vector<int32_t> tokens, int length) {
        tokens.resize(static_cast<std::size_t>(length));
        last_[slot] = from;
        return tokens;
    }

    std::unique_ptr<IDraftSource> copy_;
    DrafterFn                     drafter_;
    HybridDraftConfig             config_;
    std::vector<Source>           last_;
    long                          drafter_calls_ = 0;
};

}  // namespace qinf
