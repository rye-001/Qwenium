// guess_tree.h without a model: the tree holds the guesses most likely to be reached and right, best first,
// against a brute-force list of every path of the lattice.
#include <gtest/gtest.h>

#include "sampling/guess_tree.h"

#include <algorithm>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace qinf;

namespace {

GuessLattice lattice(uint32_t top_k, uint32_t places, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0f, 2.0f);
    GuessLattice l;
    l.top_k = top_k;
    for (uint32_t i = 0; i < top_k * places; ++i) l.tokens.push_back(static_cast<int32_t>(100 + i));
    for (uint32_t i = 0; i < top_k * top_k * places; ++i) l.scores.push_back(n(rng));
    return l;
}

// Odds that rise with the drafter's probability and fall with the rank.
OptionOdds odds() {
    OptionOdds o{};
    for (int a = 0; a < OptionOdds::kPlaces; ++a)
        for (int r = 0; r < OptionOdds::kRanks; ++r)
            for (int b = 0; b < OptionOdds::kProbs; ++b)
                o.p[a][r][b] = 0.02f + 0.08f * static_cast<float>(b) / static_cast<float>(1 + r) + 0.01f * static_cast<float>(a);
    return o;
}

// Every path's chance, by walking all of them.
void every_path(const GuessLattice& l, const OptionOdds& o, uint32_t options, size_t place, uint32_t before, double reached, std::vector<double>& out) {
    if (place == l.places()) return;
    const auto next = lattice_options(l, place, before, options);
    for (size_t r = 0; r < next.size(); ++r) {
        const double p = reached * o.of(place, r, next[r].first);
        out.push_back(p);
        every_path(l, o, options, place + 1, next[r].second, p, out);
    }
}

}  // namespace

TEST(GuessTree, HoldsTheMostLikelyPathsBestFirst) {
    const OptionOdds o = odds();
    for (uint32_t seed = 1; seed <= 20; ++seed) {
        const GuessLattice l = lattice(5, 4, seed);
        std::vector<double> all;
        every_path(l, o, 3, 0, 0, 1.0, all);
        std::sort(all.rbegin(), all.rend());
        const GuessTree t = grow_guess_tree(l, o, 12, 3);
        ASSERT_EQ(t.tokens.size(), 12u);
        for (size_t j = 0; j < t.tokens.size(); ++j) EXPECT_DOUBLE_EQ(t.accept[j], all[j]) << "seed " << seed << ", guess " << j;
    }
}

TEST(GuessTree, EveryPrefixIsATreeAndAlternativesDiffer) {
    const GuessLattice l = lattice(6, 7, 3);
    const GuessTree t = grow_guess_tree(l, odds(), 15, 4);
    std::set<std::pair<int32_t, int32_t>> seen;
    std::vector<int> followers(16, 0);
    for (size_t j = 0; j < t.tokens.size(); ++j) {
        EXPECT_LT(t.parent[j], static_cast<int32_t>(j));
        EXPECT_GE(t.parent[j], -1);
        EXPECT_TRUE(seen.insert({t.parent[j], t.tokens[j]}).second) << "the same word twice behind one guess";
        EXPECT_LE(++followers[static_cast<size_t>(t.parent[j] + 1)], 4);
        if (j) EXPECT_LE(t.accept[j], t.accept[j - 1]);
        const int place = (t.tokens[j] - 100) / 6;   // one place behind the guess it follows
        EXPECT_EQ(place, t.parent[j] < 0 ? 0 : (t.tokens[static_cast<size_t>(t.parent[j])] - 100) / 6 + 1);
    }
}

TEST(GuessTree, OneOptionIsTheDraftersRow) {
    const GuessLattice l = lattice(4, 5, 9);
    const GuessTree t = grow_guess_tree(l, odds(), 15, 1);
    EXPECT_EQ(t.tokens.size(), 5u) << "no further than the lattice reaches";
    EXPECT_TRUE(is_row(t.parent));
    uint32_t before = 0;
    for (uint32_t i = 0; i < 5; ++i) {
        const float* row = l.scores.data() + (i * 4 + before) * 4;
        before = static_cast<uint32_t>(std::max_element(row, row + 4) - row);
        EXPECT_EQ(t.tokens[i], l.tokens[i * 4 + before]);
    }
}

TEST(GuessTree, WhatIsARow) {
    EXPECT_TRUE(is_row({}));
    EXPECT_TRUE(is_row({-1, 0, 1}));
    EXPECT_FALSE(is_row({-1, -1}));
    EXPECT_FALSE(is_row({-1, 0, 0}));
}

TEST(GuessTree, BucketsAndRefusal) {
    EXPECT_EQ(OptionOdds::prob_bucket(0.0), 0);
    EXPECT_EQ(OptionOdds::prob_bucket(0.02), 1);
    EXPECT_EQ(OptionOdds::prob_bucket(0.499), 5);
    EXPECT_EQ(OptionOdds::prob_bucket(0.999), 10);
    GuessLattice l = lattice(4, 5, 1);
    l.scores.pop_back();
    EXPECT_THROW(grow_guess_tree(l, odds(), 7, 4), std::runtime_error);
    EXPECT_THROW(grow_guess_tree(GuessLattice{}, odds(), 7, 4), std::runtime_error);
}
