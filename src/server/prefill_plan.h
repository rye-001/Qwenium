// prefill_plan.h — the list of engine calls one text prefill makes, as data.
// Pure and model-free; unit-tested in tests/unit/test_prefill_plan.cpp.
//
// Why. With --chat-prefix-cache the server prefills a prompt as: for each
// checkpoint cut, head-less `feed_tokens` over the span up to it, then save the
// recurrent state; then `run_prefill` (with the LM head) over the rest. Each of
// those engine calls splits a span longer than one chunk (ForwardPassBase::
// prefill_chunk(), usually 2048) into chunks counted from the span's own start. Prefill
// interleaved with decode (2026-12-11) runs ONE of those chunks per scheduler
// turn, so the chunk list must be exactly the one the monolithic call makes, or
// the numerics change. This header is that list, written once and tested
// against a reference that spells out the engine's own recursion.
//
// Coordinates are indices into `seq`: the prompt as the engine sees it, a
// leading BOS included (the integration prepends it at position 0).
#pragma once

#include <cstddef>
#include <vector>

namespace qinf {
namespace prefill_plan {

enum class Kind {
    Feed,    // head-less feed_tokens over seq[begin, end)
    Final,   // run_prefill (LM head) over seq[begin, end): the last action
    Save,    // save the recurrent checkpoint at BOS-free position `pos`
};

struct Action {
    Kind kind = Kind::Feed;
    size_t begin = 0;   // Feed / Final: seq range
    size_t end = 0;
    size_t pos = 0;     // Save: BOS-free position (the server's checkpoint key)
};

struct Inputs {
    size_t n = 0;                    // seq.size(), BOS included
    size_t base = 0;                 // BOS-free position of the first prompt token in `seq`
    size_t shift = 0;                // leading BOS tokens in seq (0 or 1)
    std::vector<size_t> cuts;        // ascending BOS-free positions to save at, each in [base, base + n - shift)
    size_t feed_chunk = 0;           // chunk width of a Feed span (0 = one call)
    size_t head_chunk = 0;           // chunk width of the Final span (0 = one call)
    bool feed_supported = true;      // false: the recipe cannot split the prefill
};

// One head-less span in chunks of `chunk` counted from `a`; one call when the
// span fits or chunking is off. Mirrors ForwardPassBase::feed_tokens.
inline void push_feed(std::vector<Action>& out, size_t a, size_t b, size_t chunk) {
    if (chunk > 0 && b - a > chunk) {
        for (size_t off = a; off < b; off += chunk)
            out.push_back({Kind::Feed, off, off + chunk < b ? off + chunk : b, 0});
    } else {
        out.push_back({Kind::Feed, a, b, 0});
    }
}

// The last span: head-less chunks while more than `chunk` remains, then one
// call with the head over the rest (1..chunk tokens). Mirrors
// ForwardPassBase::run_prefill.
inline void push_final(std::vector<Action>& out, size_t a, size_t b, size_t chunk) {
    size_t off = a;
    if (chunk > 0 && b - a > chunk)
        for (; b - off > chunk; off += chunk) out.push_back({Kind::Feed, off, off + chunk, 0});
    out.push_back({Kind::Final, off, b, 0});
}

// The next action after plan[i] that reads tokens (Feed or Final; saves are
// skipped), or nullptr: what the engine is told to get ready for while plan[i]
// runs (ForwardPassBase::announce_next_chunk).
inline const Action* next_read(const std::vector<Action>& plan, size_t i) {
    for (size_t k = i + 1; k < plan.size(); ++k)
        if (plan[k].kind != Kind::Save) return &plan[k];
    return nullptr;
}

inline std::vector<Action> make_plan(const Inputs& in) {
    std::vector<Action> out;
    if (!in.feed_supported) {
        // The old fallback: no split, one checkpoint at the very end.
        push_final(out, 0, in.n, in.head_chunk);
        if (!in.cuts.empty()) out.push_back({Kind::Save, 0, 0, in.base + in.n - in.shift});
        return out;
    }
    size_t fed = 0;
    for (size_t pos : in.cuts) {
        const size_t cut = pos - in.base + in.shift;
        if (cut > fed) push_feed(out, fed, cut, in.feed_chunk);
        fed = cut;
        out.push_back({Kind::Save, 0, 0, pos});
    }
    push_final(out, fed, in.n, in.head_chunk);
    return out;
}

}  // namespace prefill_plan
}  // namespace qinf
