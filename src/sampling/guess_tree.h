#pragma once
// guess_tree.h — guesses with second options: where a drafter is unsure, two or more of its words
// for the same place, instead of guessing further ahead.
//
// Input: a drafter's lattice, its candidates at every place and a score for each pair of
//   neighbours, and how often a candidate turned out right by its rank and sureness (OptionOdds,
//   measured per model and drafter: part of a guess profile).
// Output: the guesses most likely to be reached AND right, best first. A guess stands behind the
//   one it follows, so every prefix is a tree of its own: the chooser cuts it at the length that
//   pays, like a row (hybrid_draft.h, draft_value::allocate).
// Only where a pass can check alternatives (DraftContext::options). The step loop goes on along
//   the branch the request's own sampler draws, so the output distribution does not change.
// Unit test: tests/unit/test_guess_tree.cpp

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qinf {

// What a drafter pass leaves: `top_k` candidates a place.
struct GuessLattice {
    uint32_t             top_k = 0;
    std::vector<int32_t> tokens;   // [top_k, places]
    std::vector<float>   scores;   // [top_k (this), top_k (the one before), places], logits; the first place reads row 0
    bool   empty() const { return tokens.empty(); }
    size_t places() const { return top_k ? tokens.size() / top_k : 0; }
};

// P(the candidate is the word drawn | the ones before it were), by place, rank among the
// candidates and the drafter's own probability for it.
struct OptionOdds {
    static constexpr int kPlaces = 3;   // the first, the second, later ones
    static constexpr int kRanks  = 4;   // the first choice, the second, the third, later ones
    static constexpr int kProbs  = 11;  // below 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, and above
    float p[kPlaces][kRanks][kProbs];

    static int prob_bucket(double prob) {
        constexpr double edge[kProbs - 1] = {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99};
        int b = 0;
        while (b < kProbs - 1 && prob >= edge[b]) ++b;
        return b;
    }
    float of(size_t place, size_t rank, double prob) const {
        return p[std::min<size_t>(place, kPlaces - 1)][std::min<size_t>(rank, kRanks - 1)][prob_bucket(prob)];
    }
};

struct GuessTree {
    std::vector<int32_t> tokens;
    std::vector<int32_t> parent;   // index in tokens of the guess it follows; -1 = the pending token
    std::vector<double>  accept;   // P(it and every guess before it on its branch are right); falls
};

// The candidates of one place behind candidate `before` of the place ahead of it, best first, with
// the drafter's probability of each.
inline std::vector<std::pair<double, uint32_t>> lattice_options(const GuessLattice& l, size_t place, uint32_t before, uint32_t options) {
    const float* row = l.scores.data() + (place * l.top_k + before) * l.top_k;
    const float  top = *std::max_element(row, row + l.top_k);
    double sum = 0.0;
    std::vector<std::pair<double, uint32_t>> out(l.top_k);
    for (uint32_t k = 0; k < l.top_k; ++k) {
        out[k] = {std::exp(static_cast<double>(row[k]) - top), k};
        sum += out[k].first;
    }
    options = std::min(options, l.top_k);
    std::partial_sort(out.begin(), out.begin() + options, out.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    out.resize(options);
    for (auto& o : out) o.first /= sum;
    return out;
}

// At most `most` guesses, at most `options` of them behind one and the same guess.
inline GuessTree grow_guess_tree(const GuessLattice& l, const OptionOdds& odds, uint32_t most, uint32_t options) {
    if (l.top_k == 0 || l.tokens.size() % l.top_k != 0 || l.scores.size() != l.tokens.size() * l.top_k)
        throw std::runtime_error("grow_guess_tree: lattice sizes (tokens, scores) expected places * top_k and places * top_k * top_k with top_k " +
                                 std::to_string(l.top_k) + ", actual " + std::to_string(l.tokens.size()) + ", " + std::to_string(l.scores.size()));
    struct Node {
        double   accept;
        uint32_t order;      // earlier first where the odds are equal
        int32_t  parent;
        size_t   place;
        uint32_t candidate;
        bool operator<(const Node& o) const { return accept < o.accept || (accept == o.accept && order > o.order); }
    };
    std::priority_queue<Node> open;
    uint32_t order = 0;
    const auto offer = [&](int32_t parent, size_t place, uint32_t before, double reached) {
        if (place >= l.places()) return;
        const auto next = lattice_options(l, place, before, options);
        for (size_t rank = 0; rank < next.size(); ++rank)
            open.push({reached * odds.of(place, rank, next[rank].first), order++, parent, place, next[rank].second});
    };
    GuessTree t;
    offer(-1, 0, 0, 1.0);
    while (!open.empty() && t.tokens.size() < most) {
        const Node n = open.top();
        open.pop();
        t.tokens.push_back(l.tokens[n.place * l.top_k + n.candidate]);
        t.parent.push_back(n.parent);
        t.accept.push_back(n.accept);
        offer(static_cast<int32_t>(t.tokens.size()) - 1, n.place + 1, n.candidate, n.accept);
    }
    return t;
}

// Is every guess the follower of the one before it?
inline bool is_row(const std::vector<int32_t>& parent) {
    for (size_t j = 0; j < parent.size(); ++j)
        if (parent[j] != static_cast<int32_t>(j) - 1) return false;
    return true;
}

}  // namespace qinf
