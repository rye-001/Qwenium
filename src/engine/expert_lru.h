#pragma once
// expert_lru.h — which expert of one layer sits in which cache place.
//
// Responsibility: the bookkeeping of ONE layer's expert cache, nothing else.
//   Given the expert ids a pass is about to use, it answers "which place holds
//   each of them" and "which (expert, place) pairs must be loaded first".
//   Pure: no ggml, no files, no memory — so it is unit-tested without a model
//   (tests/unit/test_expert_lru.cpp). ExpertStore (expert_store.h) owns the
//   GPU memory the places stand for and does the loading.
// Invariants:
//   - The ids of the CURRENT step are pinned: a miss never takes a place that
//     an id of the same step already holds or was just given. A step that
//     asks for more distinct experts than there are places is refused
//     fail-loud (the caller picks the whole-layer path for such a pass, so
//     this is a logic error, not a runtime condition).
//   - Eviction is least-recently-used by step order. A hit refreshes the
//     place; places never used are taken first, lowest index first, so the
//     result is deterministic.
//   - A place that is promised but whose load failed is forget()-ed by the
//     caller, so the cache never claims bytes it does not hold.
//   - fill() is the other way to change the cache: after a pass that ran from a
//     layer buffer it makes the cache hold the experts the pass used most
//     recently, in token order, with the LRU order that matches.

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qinf::engine {

class ExpertLru {
public:
    struct Miss {
        int32_t expert;   // expert id to load
        int32_t place;    // cache place to load it into
    };

    ExpertLru(int32_t n_experts, int32_t n_places)
        : n_experts_(n_experts),
          n_places_(n_places),
          place_of_(static_cast<size_t>(n_experts > 0 ? n_experts : 0), -1),
          expert_at_(static_cast<size_t>(n_places > 0 ? n_places : 0), -1),
          last_use_(static_cast<size_t>(n_places > 0 ? n_places : 0), 0),
          pinned_step_(static_cast<size_t>(n_places > 0 ? n_places : 0), 0),
          seen_step_(static_cast<size_t>(n_experts > 0 ? n_experts : 0), 0) {
        if (n_experts <= 0 || n_places <= 0 || n_places > n_experts)
            throw std::runtime_error(
                "ExpertLru: parameters 'n_experts' and 'n_places' expected 0 < n_places <= n_experts, actual n_experts=" +
                std::to_string(n_experts) + " n_places=" + std::to_string(n_places));
    }

    int32_t n_experts() const { return n_experts_; }
    int32_t n_places() const { return n_places_; }

    // Place of `expert`, or -1 when it is not cached.
    int32_t place_of(int32_t expert) const {
        return (expert >= 0 && expert < n_experts_) ? place_of_[static_cast<size_t>(expert)] : -1;
    }
    int32_t expert_at(int32_t place) const { return expert_at_.at(static_cast<size_t>(place)); }

    // One step: `ids` are the experts the pass will use (repeats allowed).
    // `places[i]` receives the place of ids[i]; `misses` the loads to do, in
    // first-use order, each expert once. The step counter advances here.
    void assign(const int32_t* ids, size_t n, std::vector<int32_t>& places, std::vector<Miss>& misses) {
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= n_experts_)
                throw std::runtime_error(
                    "ExpertLru: slot 'expert id' expected 0.." + std::to_string(n_experts_ - 1) +
                    ", actual " + std::to_string(ids[i]) + " at position " + std::to_string(i));
        }
        ++step_;
        places.assign(n, -1);
        misses.clear();

        // Pass 1: hits are pinned and refreshed first, so that no miss of this
        // step can evict an expert the same step still needs.
        for (size_t i = 0; i < n; ++i) {
            const int32_t p = place_of_[static_cast<size_t>(ids[i])];
            if (p < 0) continue;
            pinned_step_[static_cast<size_t>(p)] = step_;
            last_use_[static_cast<size_t>(p)] = ++clock_;
            places[i] = p;
        }
        // Pass 2: each missing expert takes the least recently used place that
        // this step has not pinned.
        for (size_t i = 0; i < n; ++i) {
            if (places[i] >= 0) continue;
            const int32_t e = ids[i];
            int32_t p = place_of_[static_cast<size_t>(e)];   // may have been placed earlier in this pass
            if (p < 0) {
                p = victim();
                if (p < 0)
                    throw std::runtime_error(
                        "ExpertLru: slot 'distinct experts of one step' expected <= " + std::to_string(n_places_) +
                        " (the places), actual more (expert " + std::to_string(e) + " has no place left)");
                const int32_t old = expert_at_[static_cast<size_t>(p)];
                if (old >= 0) place_of_[static_cast<size_t>(old)] = -1;
                expert_at_[static_cast<size_t>(p)] = e;
                place_of_[static_cast<size_t>(e)] = p;
                misses.push_back({e, p});
            }
            pinned_step_[static_cast<size_t>(p)] = step_;
            last_use_[static_cast<size_t>(p)] = ++clock_;
            places[i] = p;
        }
    }

    // After a pass that ran from a layer buffer: `ids` are the pass's expert ids in
    // token order (repeats allowed). The cache is made to hold the n_places
    // DISTINCT experts used last (fewer if the pass used fewer; the rest of the
    // cache stays, older). Those already cached keep their place; the others take
    // the least recently used places that are not among them, and `copies` lists
    // them (expert, place) so the caller can copy the bytes from the layer
    // buffer. Afterwards the LRU order is the pass's order: the expert used last
    // is the most recent.
    void fill(const int32_t* ids, size_t n, std::vector<Miss>& copies) {
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= n_experts_)
                throw std::runtime_error(
                    "ExpertLru: slot 'expert id' expected 0.." + std::to_string(n_experts_ - 1) +
                    ", actual " + std::to_string(ids[i]) + " at position " + std::to_string(i));
        }
        ++step_;
        copies.clear();
        recent_.clear();                                  // newest first
        for (size_t i = n; i-- > 0 && recent_.size() < static_cast<size_t>(n_places_);) {
            const size_t e = static_cast<size_t>(ids[i]);
            if (seen_step_[e] == step_) continue;
            seen_step_[e] = step_;
            recent_.push_back(ids[i]);
        }
        for (const int32_t e : recent_) {                 // pin what is already there
            const int32_t p = place_of_[static_cast<size_t>(e)];
            if (p >= 0) pinned_step_[static_cast<size_t>(p)] = step_;
        }
        for (size_t k = recent_.size(); k-- > 0;) {       // oldest of them first
            const int32_t e = recent_[k];
            int32_t p = place_of_[static_cast<size_t>(e)];
            if (p < 0) {
                p = victim();
                if (p < 0)
                    throw std::runtime_error("ExpertLru::fill: slot 'victim place' expected one, actual none (logic error)");
                const int32_t old = expert_at_[static_cast<size_t>(p)];
                if (old >= 0) place_of_[static_cast<size_t>(old)] = -1;
                expert_at_[static_cast<size_t>(p)] = e;
                place_of_[static_cast<size_t>(e)] = p;
                pinned_step_[static_cast<size_t>(p)] = step_;
                copies.push_back({e, p});
            }
            last_use_[static_cast<size_t>(p)] = ++clock_;
        }
    }

    // Drop what a place claims to hold (its load failed).
    void forget(int32_t place) {
        const int32_t e = expert_at_.at(static_cast<size_t>(place));
        if (e >= 0) place_of_[static_cast<size_t>(e)] = -1;
        expert_at_[static_cast<size_t>(place)] = -1;
        last_use_[static_cast<size_t>(place)] = 0;
    }

private:
    int32_t victim() const {
        int32_t best = -1;
        uint64_t best_use = 0;
        for (int32_t p = 0; p < n_places_; ++p) {
            if (pinned_step_[static_cast<size_t>(p)] == step_) continue;
            const uint64_t u = last_use_[static_cast<size_t>(p)];
            if (best < 0 || u < best_use) { best = p; best_use = u; }
        }
        return best;
    }

    int32_t n_experts_;
    int32_t n_places_;
    std::vector<int32_t> place_of_;      // expert -> place or -1
    std::vector<int32_t> expert_at_;     // place -> expert or -1
    std::vector<uint64_t> last_use_;     // 0 = never used
    std::vector<uint64_t> pinned_step_;  // step that last pinned the place
    std::vector<uint64_t> seen_step_;    // expert -> step that last listed it in fill()
    std::vector<int32_t> recent_;        // fill() scratch
    uint64_t step_ = 0;
    uint64_t clock_ = 0;
};

}  // namespace qinf::engine
