#pragma once
// mtp_head_drafter.h — guesses from a recipe's own MTP head (IMtpHead), in the
// shape the draft chooser takes (sampling/hybrid_draft.h).
//
// Responsibility: turn the head's logits into a guess of 1..max_depth tokens.
//   Match rule: the top candidate each time, its probability among the top
//   candidates as `probs` (the chooser's acceptance table reads it). Drawn
//   (SelectorDraw given): each token is drawn from softmax(top candidates /
//   temperature) with the drafter's own generator, the spread is kept for the
//   verifier, and `plan` carries a confidence no draw touches.
// The plan rule (why drawn guesses are exact): whether a deeper position is
//   drafted, and the value of the draft, may depend only on the first
//   position's spread, which is known before any draw. So the second and later
//   head passes run iff the first spread's top probability is high, and every
//   position's plan is that probability. A deeper spread conditioned on the
//   drawn token never reaches a decision. (A causal rule that reads the
//   deeper spread would cost a second pass before the length is known; this
//   one costs nothing and is what the chooser can value.)
// Nothing here assumes a quant or a recipe: only IMtpHead.
// Unit test: tests/unit/test_mtp_head_drafter.cpp

#include "draft_guess.h"
#include "i_mtp_head.h"

#include <cstdint>

struct MtpDrafterConfig {
    uint32_t max_depth = 1;        // tokens guessed per call; deeper only past `deepen_prob`
    float    deepen_prob = 0.85f;  // first position's top probability needed for a deeper pass
    uint32_t top_k = 20;           // candidates a probability or a spread is taken over
};

class MtpHeadDrafter {
public:
    // `head` must outlive this and be enabled.
    MtpHeadDrafter(IMtpHead& head, MtpDrafterConfig config);

    // Guesses for the tokens after `pending`, the sampled token the trunk has not fed.
    DraftGuess draft(uint32_t slot, int32_t pending, const SelectorDraw* draw = nullptr);

    const MtpDrafterConfig& config() const { return cfg_; }

private:
    IMtpHead&        head_;
    MtpDrafterConfig cfg_;
};
