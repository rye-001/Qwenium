#pragma once
// sampled_verify.h — the request-side half of sampled guesses: how a slot's
// sampler gives the verifier its distribution p, its uniform draws, and what it
// advances for each emitted token.
//
// Responsibility: build the SpeculativeDecoder::SampledVerify of one slot. It
//   must do for a drawn guess what pick_token does for a sampled token, or the
//   slot would diverge from plain decode:
//   - p is the sampler's final distribution, except while a SnapshotOpener is
//     writing its opening: then p is all on the token it forces, so the guess is
//     kept if it is that token and replaced by it otherwise;
//   - each emitted token advances the opener once and then the sampler (grammar
//     gate), in that order, as pick_token does.
// Why a header of its own: http_server.cpp has no unit test; this is the part
//   that must hold for the opening tag, with a rejected guess right at it.
// Unit test: tests/unit/test_sampled_verify.cpp

#include "fast_compaction.h"
#include "sampling/sampling.h"
#include "sampling/speculative.h"

#include <functional>
#include <string>
#include <vector>

namespace qinf {

// `opener` may be null. `vocab` is what pick_token passes the sampler as token_strs.
// `on_opened` runs when the opener has just written its opening (for the log).
inline SpeculativeDecoder::SampledVerify make_sampled_verify(
    Sampler& sampler, compaction::SnapshotOpener* opener, const std::vector<std::string>& vocab,
    std::function<void(const compaction::SnapshotOpener&)> on_opened = {}) {
    SpeculativeDecoder::SampledVerify sv;
    sv.temperature = sampler.temperature();
    const auto forced = [opener]() -> int32_t { return opener ? opener->forced_next() : -1; };
    sv.dist = [&sampler, forced, &vocab](std::vector<float>& row) {
        if (const int32_t t = forced(); t >= 0) return TokenDist{{t}, {1.0f}};
        return sampler.final_distribution(row, {}, vocab);
    };
    sv.dist_listed = [&sampler, forced](std::vector<float>& scores, const std::vector<int32_t>& ids) {
        if (const int32_t t = forced(); t >= 0) return TokenDist{{t}, {1.0f}};
        return sampler.final_distribution_sparse(scores, ids, {});
    };
    sv.uniform = [&sampler] { return sampler.uniform01(); };
    sv.accept = [&sampler, opener, on_opened](int32_t token) {
        // The emitted token is what the opener would return: it forces it or leaves it.
        if (opener) opener->next(token);
        sampler.accept_token(token);
        if (opener && opener->opened() && on_opened) on_opened(*opener);
    };
    return sv;
}

}  // namespace qinf
