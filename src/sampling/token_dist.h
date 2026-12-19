#pragma once
// token_dist.h — a probability distribution over a few tokens, and the
// speculative-sampling step that keeps a drawn guess or replaces it.
//
// Two users share the type: the request's final distribution p (what the
//   Sampler draws from) and a drafter's spread q at one position (what it drew
//   its guess from). Header-only and model-free so sampling/ and models/ can
//   both include it.
// The step (verify_drawn_guess): a guess x drawn from q is kept with
//   probability min(1, p(x)/q(x)); otherwise the token is drawn from
//   max(0, p - q), normalised. Either way the token is distributed as p, for
//   any q with q(x) > 0 wherever x can be drawn.
// Unit test: tests/unit/test_token_dist.cpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace qinf {

struct TokenDist {
    std::vector<int32_t> ids;     // distinct
    std::vector<float>   probs;   // one per id, summing to 1
};

// A uniform draw in [0, 1) from any standard generator.
template <class Gen>
double uniform01(Gen& gen) {
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(gen);
    return u < 1.0 ? u : std::nextafter(1.0, 0.0);
}

// d(id), 0 for a token the distribution does not list.
inline double dist_prob(const TokenDist& d, int32_t id) {
    for (std::size_t i = 0; i < d.ids.size(); ++i)
        if (d.ids[i] == id) return d.probs[i];
    return 0.0;
}

inline void check_dist(const TokenDist& d, const char* what) {
    if (d.ids.empty() || d.ids.size() != d.probs.size())
        throw std::runtime_error(std::string("token_dist: ") + what + " expected non-empty ids with one prob each, actual " +
                                 std::to_string(d.ids.size()) + " ids, " + std::to_string(d.probs.size()) + " probs");
}

// The id at cumulative position u (in [0, 1)) of the listed weights, which
// need not sum to 1. A weight of 0 is never returned.
inline int32_t draw_weighted(const std::vector<int32_t>& ids, const std::vector<double>& w, double u) {
    double total = 0.0;
    for (double x : w) total += x;
    if (!(total > 0.0))
        throw std::runtime_error("token_dist: weights expected a positive sum, actual " + std::to_string(total));
    const double target = u * total;
    double cum = 0.0;
    std::size_t last = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!(w[i] > 0.0)) continue;
        cum += w[i];
        last = i;
        if (target < cum) return ids[i];
    }
    return ids[last];   // rounding at the top end
}

inline int32_t dist_draw(const TokenDist& d, double u) {
    check_dist(d, "distribution");
    std::vector<double> w(d.probs.begin(), d.probs.end());
    return draw_weighted(d.ids, w, u);
}

// Softmax of `logits / temperature` over the listed candidates. Needs
// temperature > 0.
inline TokenDist softmax_dist(const int32_t* ids, const float* logits, std::size_t n, float temperature) {
    if (n == 0 || !(temperature > 0.0f))
        throw std::runtime_error("softmax_dist: expected n > 0 and temperature > 0, actual n " + std::to_string(n) +
                                 ", temperature " + std::to_string(temperature));
    float top = logits[0];
    for (std::size_t i = 1; i < n; ++i) top = std::max(top, logits[i]);
    TokenDist d;
    d.ids.assign(ids, ids + n);
    d.probs.resize(n);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = std::exp((static_cast<double>(logits[i]) - top) / temperature);
        d.probs[i] = static_cast<float>(e);
        sum += e;
    }
    for (float& p : d.probs) p = static_cast<float>(p / sum);
    return d;
}

struct GuessVerdict {
    bool    kept = false;   // the guess stands
    int32_t token = -1;     // what is emitted: the guess, or the replacement
};

// `x` was drawn from q. `uniform` gives fresh uniform draws from the request's
// own generator: one is used for the keep test, one more only on a rejection.
template <class Uniform>
GuessVerdict verify_drawn_guess(const TokenDist& p, const TokenDist& q, int32_t x, Uniform&& uniform) {
    check_dist(p, "p");
    check_dist(q, "q");
    const double qx = dist_prob(q, x);
    if (!(qx > 0.0))
        throw std::runtime_error("verify_drawn_guess: guess " + std::to_string(x) +
                                 " expected a positive q, actual " + std::to_string(qx) +
                                 " (a guess must be drawn from the spread it is checked against)");
    const double px = dist_prob(p, x);
    if (uniform() * qx < px) return {true, x};   // u < min(1, p/q); p/q >= 1 always passes

    // Rejected: draw from max(0, p - q), normalised. It is only listed ids of
    // p that can carry weight, since p = 0 elsewhere.
    std::unordered_map<int32_t, double> at;
    at.reserve(q.ids.size() * 2);
    for (std::size_t i = 0; i < q.ids.size(); ++i) at[q.ids[i]] = q.probs[i];
    std::vector<double> w(p.ids.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        const auto it = at.find(p.ids[i]);
        w[i] = std::max(0.0, static_cast<double>(p.probs[i]) - (it == at.end() ? 0.0 : it->second));
        sum += w[i];
    }
    const double u = uniform();
    if (!(sum > 0.0)) {
        // Only rounding gets here: a rejection means p(x) < q(x), so p has
        // surplus somewhere. p itself is the nearest valid answer.
        w.assign(p.probs.begin(), p.probs.end());
    }
    return {false, draw_weighted(p.ids, w, u)};
}

}  // namespace qinf
