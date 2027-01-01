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
// Sampled guesses (enable_sampled_guesses, off by default): the drafter DRAWS
//   its guesses from its spread, and copy_step keeps each with probability
//   min(1, p/q). That stays exact only if no choice below depends on a drawn
//   token that is then dropped. So the source and the length are valued on the
//   drafter's most likely path (DrafterGuess::plan), which the model state
//   alone decides; the draws never enter. The price: past the first position
//   where a draw leaves that path, the value is an estimate for another path.
// Several decoding slots (propose_valued) use the copy source alone, or with
//   HybridDraftConfig::shared the same choice slot by slot; the lengths are then
//   chosen over all slots (draft_value::allocate).
// Second options (HybridDraftConfig::options, guess_tree.h): where the pass can check
//   alternatives, the drafter's guesses are a tree, best first, valued and cut like a row.
//   Not for drawn guesses.
// Layering: sampling/ does not depend on models/, so the drafter is reached
//   through a std::function (the MtpDraft pattern).
// Unit test: tests/unit/test_hybrid_draft.cpp

#include "draft_source.h"
#include "draft_value.h"
#include "guess_tree.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qinf {

// What the drafter guesses after the pending token.
struct DrafterGuess {
    std::vector<int32_t> tokens;
    std::vector<float>   probs;   // its own probability of each, given the ones before

    // Drawn guesses only (all three the same length, or all empty):
    // spread[j] is what tokens[j] was drawn from; probs[j] is its probability
    // there (for logs: it depends on the draw). plan[j] is the probability of the
    // most likely token at position j along the most likely path, the number a
    // match-rule guess would carry as probs[j]. It does not depend on any draw.
    std::vector<TokenDist> spread;
    std::vector<float>     plan;

    GuessLattice lattice;   // all it had to offer; empty = a drafter that has no second options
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

// Tables measured with tests/perf/hybrid_gate (calib arms) on Qwen4-35B-A3B
// UD-IQ4_XS, M5 Pro, 2026-12-19, T = 1, top_k 20, top_p 0.95, min_p 0.05, the 16
// synthetic prompts of sets A and B, 2 seeds, 600 tokens. Cells under 40 guesses
// took the neighbouring cell's value. Row = guess 1, 2, 3 and later; column =
// the key below the chooser reads: the guess's own probability (match rule) or the
// first position's top probability (`plan`, sampled guesses). Guesses reached per
// row: DFlash2 match 4521 / 3109 / 5892, DFlash2 sampled 4573 / 3299 / 5847,
// MTP match 5530 / 4112, MTP sampled 5084 / 4075 (MTP rows 2 and 3 share one).
// Re-measure for another drafter file, quant or workload.
//
// The shipped DFlash2 match table above stays the default: the re-measured one did
// not beat it on the same sets (1.22x against 1.27x over copy), so it is not used.
inline constexpr DrafterAcceptTable kQwen4Dflash2SampledAccept = {{
    {0.309f, 0.439f, 0.549f, 0.701f, 0.816f, 0.910f, 0.993f},
    {0.340f, 0.416f, 0.522f, 0.622f, 0.743f, 0.901f, 0.973f},
    {0.272f, 0.398f, 0.471f, 0.628f, 0.756f, 0.905f, 0.964f},
}};

// The MTP head's guesses, depth 2 (the second row is the second guess's).
inline constexpr DrafterAcceptTable kQwen4MtpAccept = {{
    {0.265f, 0.362f, 0.523f, 0.643f, 0.803f, 0.922f, 0.991f},
    {0.186f, 0.299f, 0.479f, 0.622f, 0.736f, 0.875f, 0.978f},
    {0.186f, 0.299f, 0.479f, 0.622f, 0.736f, 0.875f, 0.978f},   // not measured: the second guess's row again
}};
inline constexpr DrafterAcceptTable kQwen4MtpSampledAccept = {{
    {0.420f, 0.574f, 0.658f, 0.708f, 0.801f, 0.923f, 0.989f},
    {0.621f, 0.688f, 0.706f, 0.717f, 0.717f, 0.753f, 0.831f},
    {0.621f, 0.688f, 0.706f, 0.717f, 0.717f, 0.753f, 0.831f},   // not measured: the second guess's row again
}};

struct HybridDraftConfig {
    double theta = 1.6;           // a copy draft worth this much is used as it is (sets A and B)
    double drafter_cost = 0.3;    // one drafter pass, in plain decode steps
    const DrafterAcceptTable* table = nullptr;   // required
    const draft_value::PriceList* prices = &draft_value::kQwen4Prices;   // of this setup; both outlive the source
    bool shared = false;          // the drafter also guesses when several slots share a pass
    // Second options: their odds, null = the drafter's best row only. Seven guesses: on a warm machine the
    // tokens of a check from the ninth on cost about three times as much as on a cool one, and 11 guesses then
    // bring no more than 7 (Muse Glimmer, M5 Pro, 6,791 words of two tasks, 2027-01-01: -7.2 and -7.1 % time).
    const OptionOdds* options = nullptr;
    uint32_t tree_guesses = 7, tree_options = 4;

    // The MTP head as the drafter. A pass is 2.3 ms of about 17.6 ms (0.13 plain
    // steps); depth 2 costs a second pass when it runs, so 0.2 is counted. Copy is
    // taken as it is from 1.3 (A and B, 2026-12-19). `sampled` picks the table.
    static HybridDraftConfig for_mtp_head(bool sampled) {
        HybridDraftConfig c;
        c.theta = 1.3;
        c.drafter_cost = 0.2;
        c.table = sampled ? &kQwen4MtpSampledAccept : &kQwen4MtpAccept;
        return c;
    }
    // DFlash2. Match rule: a pass is 3.2 ms of 16.3 (0.2), and copy is taken as it is
    // from 2.2 (2026-12-25, eight of our own task chats replayed word by word with the
    // cost table of draft_value.h: 1.6 / 1.8 / 2.0 / 2.2 / 2.5 give +1.7 / 2.0 / 2.1 /
    // 2.2 / 2.2 %; chosen on half of the chats, +2.1 % on the other half). Sampled
    // guesses keep the numbers tuned with them (1.3 / 1.6 / 2.0 on A and B: 1.6).
    static HybridDraftConfig for_dflash(bool sampled) {
        HybridDraftConfig c;
        c.table = sampled ? &kQwen4Dflash2SampledAccept : &kQwen4Dflash2Accept;
        if (!sampled) { c.theta = 2.2; c.drafter_cost = 0.2; }
        return c;
    }
};

class HybridDraft : public IDraftSource {
public:
    // (slot, pending token) -> guesses for the tokens after it. Empty = none.
    using DrafterFn = std::function<DrafterGuess(uint32_t, int32_t)>;
    // The same, drawing the guesses at `temperature` with the given generator.
    using SampledDrafterFn = std::function<DrafterGuess(uint32_t, int32_t, float, std::mt19937_64&)>;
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
        if (!config_.prices)
            throw std::runtime_error("HybridDraft: parameter 'prices' expected a price list, actual null");
        if (!(config_.drafter_cost >= 0.0))
            throw std::runtime_error("HybridDraft: parameter 'drafter_cost' expected >= 0, actual " +
                                     std::to_string(config_.drafter_cost));
    }

    // Turns on drawn guesses for requests with temperature > 0. Each slot has a
    // generator of its own for them, never the request's; `seed` starts them all
    // (slot k at seed + k) until seed_slot sets one.
    void enable_sampled_guesses(SampledDrafterFn drafter, uint64_t seed) {
        if (!drafter)
            throw std::runtime_error("HybridDraft: parameter 'sampled drafter' expected callable, actual empty");
        sampled_drafter_ = std::move(drafter);
        base_seed_ = seed;
        rngs_.clear();
    }
    // Restart one slot's drawing generator, at the start of a request: the same seed
    // gives the same draws.
    void seed_slot(uint32_t slot, uint64_t seed) {
        if (slot >= rngs_.size()) rngs_.resize(slot + 1);
        rngs_[slot].seed(seed);
        seeded_.resize(rngs_.size(), false);
        seeded_[slot] = true;
    }

    // A row: who asks this way cannot be told what follows what.
    std::vector<int32_t> propose(const DraftContext& ctx) override {
        DraftContext row = ctx;
        row.options = false;
        DrawnDraft d = choose(row, false);
        return std::move(d.tokens);
    }

    DrawnDraft propose_drawn(const DraftContext& ctx) override {
        return choose(ctx, sampled_drafter_ && ctx.temperature > 0.0f);
    }

    bool values_drafts() const override { return true; }
    // One slot's part of a pass over several. The drafter's pass is spent either way, so it
    // enters both sides of the comparison, as in choose().
    ValuedDraft propose_valued(const DraftContext& ctx) override {
        ValuedDraft copy = copy_->propose_valued(ctx);
        if (!config_.shared) return copy;
        if (ctx.slot >= last_.size()) last_.resize(ctx.slot + 1, Source::None);
        last_[ctx.slot] = Source::Copy;
        const Choice plain_copy = best(copy.accept, 0.0);
        if ((plain_copy.length > 0 && plain_copy.value >= config_.theta) || ctx.generated_tokens.empty()) return copy;
        ++drafter_calls_;
        DrafterGuess g = drafter_(ctx.slot, ctx.generated_tokens.back());
        require_probs(g);
        ValuedDraft d;
        if (grows(ctx, g)) d = tree_of(g);
        else               d = {std::move(g.tokens), accept_of(g.probs)};
        if (best(d.accept, config_.drafter_cost).value <= best(copy.accept, config_.drafter_cost).value) return copy;
        last_[ctx.slot] = Source::Drafter;
        return d;
    }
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
    // The step's draft. `drawn`: ask the drafter for guesses drawn from its spread.
    // Copy-or-drafter and the length are read from draw-free numbers only.
    DrawnDraft choose(const DraftContext& ctx, bool drawn) {
        if (ctx.slot >= last_.size()) last_.resize(ctx.slot + 1, Source::None);
        last_[ctx.slot] = Source::None;
        ValuedDraft copy = copy_->propose_valued(ctx);
        const Choice plain_copy = best(copy.accept, 0.0);
        if (plain_copy.length > 0 && plain_copy.value >= config_.theta)
            return take(ctx.slot, Source::Copy, std::move(copy.tokens), {}, plain_copy.length);
        if (ctx.generated_tokens.empty()) return {};

        ++drafter_calls_;
        DrafterGuess g = drawn ? sampled_drafter_(ctx.slot, ctx.generated_tokens.back(), ctx.temperature, rng_of(ctx.slot))
                               : drafter_(ctx.slot, ctx.generated_tokens.back());
        require_probs(g);
        if (drawn && (g.spread.size() != g.tokens.size() || g.plan.size() != g.tokens.size()))
            throw std::runtime_error("HybridDraft: drafter 'spread' and 'plan' expected one per token (" +
                                     std::to_string(g.tokens.size()) + "), actual " +
                                     std::to_string(g.spread.size()) + " and " + std::to_string(g.plan.size()));
        if (!drawn) { g.spread.clear(); g.plan.clear(); }
        // A drawn guess is valued by its plan, never by probs (the draw's own probability).
        const Choice c = best(copy.accept, config_.drafter_cost);
        if (!drawn && grows(ctx, g)) {
            ValuedDraft tree = tree_of(g);
            const Choice d = best(tree.accept, config_.drafter_cost);
            if (d.length > 0 && d.value > c.value)
                return take(ctx.slot, Source::Drafter, std::move(tree.tokens), {}, d.length, std::move(tree.parent));
            if (c.length > 0) return take(ctx.slot, Source::Copy, std::move(copy.tokens), {}, c.length);
            return {};
        }
        const Choice d = best(accept_of(drawn ? g.plan : g.probs), config_.drafter_cost);
        if (d.length > 0 && d.value > c.value)
            return take(ctx.slot, Source::Drafter, std::move(g.tokens), std::move(g.spread), d.length);
        if (c.length > 0) return take(ctx.slot, Source::Copy, std::move(copy.tokens), {}, c.length);
        return {};
    }

    bool grows(const DraftContext& ctx, const DrafterGuess& g) const { return ctx.options && config_.options && !g.lattice.empty(); }
    ValuedDraft tree_of(const DrafterGuess& g) const {
        GuessTree t = grow_guess_tree(g.lattice, *config_.options, config_.tree_guesses, config_.tree_options);
        return {std::move(t.tokens), std::move(t.accept), std::move(t.parent)};
    }

    static void require_probs(const DrafterGuess& g) {
        if (g.tokens.size() != g.probs.size())
            throw std::runtime_error("HybridDraft: drafter 'probs' expected one per token (" +
                                     std::to_string(g.tokens.size()) + "), actual " +
                                     std::to_string(g.probs.size()));
    }

    struct Choice {
        int    length = 0;
        double value = 0.0;
    };
    // The most valuable prefix: tokens per plain step, `spent` already paid.
    // Length 0 (a plain step) is worth 1 / (spent + 1).
    Choice best(const std::vector<double>& accept, double spent) const {
        Choice out{0, 1.0 / (spent + 1.0)};
        double expected = 0.0;
        for (std::size_t j = 0; j < accept.size(); ++j) {
            expected += accept[j];
            const double v = (1.0 + expected) / (spent + config_.prices->check_cost(static_cast<int>(j) + 2));
            if (v > out.value) out = {static_cast<int>(j) + 1, v};
        }
        return out;
    }
    DrawnDraft take(uint32_t slot, Source from, std::vector<int32_t> tokens, std::vector<TokenDist> spread,
                    int length, std::vector<int32_t> parent = {}) {
        tokens.resize(static_cast<std::size_t>(length));
        if (!spread.empty()) spread.resize(static_cast<std::size_t>(length));
        if (!parent.empty()) parent.resize(static_cast<std::size_t>(length));
        last_[slot] = from;
        return {std::move(tokens), std::move(spread), std::move(parent)};
    }

    std::unique_ptr<IDraftSource> copy_;
    DrafterFn                     drafter_;
    SampledDrafterFn              sampled_drafter_;
    std::mt19937_64& rng_of(uint32_t slot) {
        if (slot >= rngs_.size()) rngs_.resize(slot + 1);
        seeded_.resize(rngs_.size(), false);
        if (!seeded_[slot]) { rngs_[slot].seed(base_seed_ + slot); seeded_[slot] = true; }
        return rngs_[slot];
    }
    std::vector<std::mt19937_64>  rngs_;
    std::vector<bool>             seeded_;
    uint64_t                      base_seed_ = 0;
    HybridDraftConfig             config_;
    std::vector<Source>           last_;
    long                          drafter_calls_ = 0;
};

}  // namespace qinf
