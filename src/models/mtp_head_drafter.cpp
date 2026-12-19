#include "mtp_head_drafter.h"

#include "../sampling/sampling.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace {
[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("mtp head drafter: " + what + " expected " + expected + ", actual " + actual);
}

struct Top {
    std::vector<int32_t> ids;
    std::vector<float>   logits;   // best first
    float                p_top = 0.0f;   // top candidate's probability among these, at T = 1
};

Top top_of(const std::vector<float>& logits, uint32_t k) {
    const auto best = qinf::top_k_by_logit(logits, std::min<size_t>(k, logits.size()));
    Top t;
    double sum = 0.0;
    for (const auto& [id, l] : best) {
        t.ids.push_back(id);
        t.logits.push_back(l);
        sum += std::exp(static_cast<double>(l) - best[0].second);
    }
    t.p_top = static_cast<float>(1.0 / sum);
    return t;
}
}  // namespace

MtpHeadDrafter::MtpHeadDrafter(IMtpHead& head, MtpDrafterConfig config) : head_(head), cfg_(config) {
    if (!head_.mtp_head_enabled()) refuse("head", "enabled", "off");
    if (cfg_.max_depth < 1) refuse("'max_depth'", ">= 1", std::to_string(cfg_.max_depth));
    if (cfg_.top_k < 2) refuse("'top_k'", ">= 2", std::to_string(cfg_.top_k));
    if (!(cfg_.deepen_prob > 0.0f && cfg_.deepen_prob <= 1.0f))
        refuse("'deepen_prob'", "in (0, 1]", std::to_string(cfg_.deepen_prob));
}

DraftGuess MtpHeadDrafter::draft(uint32_t slot, int32_t pending, const SelectorDraw* draw) {
    if (draw && (!draw->rng || !(draw->temperature > 0.0f)))
        refuse("draw (generator, temperature)", "a generator and temperature > 0",
               std::string(draw->rng ? "a generator" : "no generator") + ", temperature " +
               std::to_string(draw->temperature));
    const bool deeper = cfg_.max_depth > 1;
    DraftGuess g;
    MtpRow row = head_.mtp_first(slot, pending, deeper);
    float first_p = 0.0f;
    for (uint32_t depth = 0;; ++depth) {
        const Top top = top_of(row.logits, cfg_.top_k);
        if (depth == 0) first_p = top.p_top;
        if (!draw) {
            g.tokens.push_back(top.ids[0]);
            g.probs.push_back(top.p_top);
        } else {
            qinf::TokenDist q = qinf::softmax_dist(top.ids.data(), top.logits.data(), top.ids.size(), draw->temperature);
            const int32_t x = qinf::dist_draw(q, qinf::uniform01(*draw->rng));
            g.tokens.push_back(x);
            g.probs.push_back(static_cast<float>(qinf::dist_prob(q, x)));
            g.plan.push_back(first_p);   // draw-free: see the header
            g.spread.push_back(std::move(q));
        }
        if (depth + 1 >= cfg_.max_depth) break;
        // Another pass only on a draw-free gate: the first position's confidence
        // for drawn guesses, the position's own for the match rule.
        const float gate = draw ? first_p : top.p_top;
        if (gate < cfg_.deepen_prob) break;
        // The next row follows the rows the head holds: the first call ended
        // with `pending`'s row valid.
        const uint32_t next_row = head_.mtp_valid_rows(slot) + depth;
        if (next_row >= head_.mtp_row_limit()) break;   // a nearly full slot: draft what fits
        row = head_.mtp_next(slot, g.tokens.back(), row.hidden, next_row);
    }
    return g;
}
