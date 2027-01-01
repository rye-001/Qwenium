#pragma once
// draft_guess.h — what a model-backed drafter hands to the draft chooser
// (sampling/hybrid_draft.h), and how it is asked to draw.
//
// Shared by the DFlash2 drafter and the MTP head drafter so neither includes
// the other. The chooser has its own copy of the guess type (sampling/ does not
// depend on models/); the server converts, field for field.

#include "../sampling/guess_tree.h"
#include "../sampling/token_dist.h"

#include <cstdint>
#include <random>
#include <vector>

struct DraftGuess {
    std::vector<int32_t> tokens;
    std::vector<float>   probs;   // the drafter's probability of each, given the ones before

    // Drawn guesses only (see SelectorDraw), else empty: the spread each token
    // was drawn from, and `plan`, a confidence per position that no draw
    // touches (a match-rule guess would carry it as `probs`). `probs` is then
    // the drawn token's own probability in its spread.
    std::vector<qinf::TokenDist> spread;
    std::vector<float>           plan;

    // Every candidate of the pass, for second options; the DFlash2 drafter's match-rule guesses only.
    qinf::GuessLattice           lattice = {};
};

// Ask for guesses drawn from the drafter's spread instead of its best path,
// at the request's temperature, with the drafter's own generator.
struct SelectorDraw {
    std::mt19937_64* rng = nullptr;
    float            temperature = 1.0f;
};
