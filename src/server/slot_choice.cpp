// slot_choice.cpp — see slot_choice.h.

#include "slot_choice.h"

#include <algorithm>

#include "slot_checkpoints.h"

namespace qinf::slot_choice {

WarmPick warm_prefix_pick(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<char>& active,
        const std::vector<int32_t>& tokens,
        const std::vector<size_t>& checkpoints,
        const std::vector<uint64_t>& keep_score) {
    std::vector<std::vector<size_t>> sets(checkpoints.size());
    for (size_t i = 0; i < checkpoints.size(); ++i)
        if (checkpoints[i] > 0) sets[i].push_back(checkpoints[i]);
    return warm_prefix_pick_set(residents, active, tokens, sets, checkpoints, keep_score);
}

WarmPick warm_prefix_pick_set(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<char>& active,
        const std::vector<int32_t>& tokens,
        const std::vector<std::vector<size_t>>& sets,
        const std::vector<size_t>& prompt_ends,
        const std::vector<uint64_t>& keep_score,
        const std::vector<double>& idle_s) {
    // Each option is scored by what it gains now minus what it destroys, in
    // tokens, the loss weighted by how likely the destroyed stream is to
    // come back. In the 2026-12-11..15 traces, 102 streams of 8 K or more
    // were overwritten: of those idle up to 30 s 13 of 34 returned within
    // 4 h, up to 120 s 3 of 13, longer 0 of 55. So a stream idle up to
    // kLiveWithinS weighs kLossLive/kLossScale (1/3) and an older one
    // kLossDead/kLossScale (1/20, the rule-of-three bound on 0 of 55).
    // Scores are multiplied by kLossScale to stay in integers:
    //   whole-stream hit  S*R                  (nothing destroyed)
    //   rewind to c       S*c - w_i*(R - c)    (the stream past c is gone)
    //   cold into slot j  -w_j*R_j             (a superseded near-copy: 0)
    // A request matching only the system head used to rewind a slot holding
    // a 30 K conversation while another slot was empty or dead (2026-12-15).
    // Reuse wins only if it scores at least the cold option; a tie keeps
    // the reuse. `idle_s[i]` = seconds since slot i was released; empty =
    // unknown, every stream counts as live and the cold slot is
    // cold_slot_pick's.
    auto weight = [&](size_t i) -> long long {
        return (i < idle_s.size() && idle_s[i] > kLiveWithinS) ? kLossDead : kLossLive;
    };
    int best = -1;
    size_t best_lcp = 0;
    bool best_rewind = false;
    long long best_score = 0;
    for (size_t i = 0; i < residents.size(); ++i) {
        if (active[i]) continue;
        const auto& res = residents[i];
        if (res.empty() || tokens.empty()) continue;
        const size_t n = std::min(res.size(), tokens.size());
        size_t l = 0;
        while (l < n && res[l] == tokens[l]) ++l;
        const long long r = static_cast<long long>(res.size());
        if (l == res.size() && res.size() < tokens.size() && kLossScale * r > best_score) {
            best = static_cast<int>(i);
            best_lcp = res.size();
            best_rewind = false;
            best_score = kLossScale * r;
        }
        if (i < sets.size() && !sets[i].empty()) {
            // at most l, below the request's length and below the stream's own
            const size_t limit = std::min({l, tokens.size() - 1, res.size() - 1});
            const size_t c = slot_ckpt::deepest_at_or_below(sets[i], limit);
            const long long cc = static_cast<long long>(c);
            const long long score = kLossScale * cc - weight(i) * (r - cc);
            if (c > 0 && (best < 0 || score > best_score)) {
                best = static_cast<int>(i);
                best_lcp = c;
                best_rewind = true;
                best_score = score;
            }
        }
    }
    const int stale = superseded_slot_pick(residents, active, tokens, prompt_ends);
    int cold = stale;
    long long cold_score = 0;
    if (cold < 0) {
        if (idle_s.empty()) {
            cold = cold_slot_pick(residents, active, keep_score);
            if (cold >= 0)
                cold_score = -weight(static_cast<size_t>(cold)) *
                             static_cast<long long>(residents[static_cast<size_t>(cold)].size());
        } else {
            // The cheapest to lose: empty first, else the least expected loss,
            // ties to the lower keep score, then the lower index.
            long long cheapest = 0;
            for (size_t i = 0; i < residents.size(); ++i) {
                if (active[i]) continue;
                const long long loss = weight(i) * static_cast<long long>(residents[i].size());
                const bool better = cold < 0 || loss < cheapest ||
                    (loss == cheapest && i < keep_score.size() &&
                     keep_score[i] < keep_score[static_cast<size_t>(cold)]);
                if (better) { cold = static_cast<int>(i); cheapest = loss; }
            }
            cold_score = -cheapest;
        }
    }
    if (best >= 0 && best_score >= cold_score) return {best, best_lcp, best_rewind};
    if (stale >= 0) return {stale, 0, false, true};
    return {cold, 0, false};
}

int prefill_pick(const std::vector<PrefillCandidate>& c) {
    int best = -1;
    for (size_t i = 0; i < c.size(); ++i)
        if (best < 0 || c[i].remaining < c[best].remaining ||
            (c[i].remaining == c[best].remaining && c[i].order < c[best].order))
            best = static_cast<int>(i);
    return best < 0 ? -1 : c[best].slot_id;
}

ForkPick slot_fork_pick(const std::vector<ForkSource>& sources, int dst,
                               const std::vector<int32_t>& tokens, bool kv_only,
                               size_t min_tokens) {
    ForkPick best;
    if (dst < 0 || tokens.size() < 2) return best;
    for (size_t i = 0; i < sources.size(); ++i) {
        const ForkSource& src = sources[i];
        if (!src.stream || static_cast<int>(i) == dst) continue;
        const auto& res = *src.stream;
        const size_t n = std::min({res.size(), src.len, tokens.size()});
        size_t m = 0;
        while (m < n && res[m] == tokens[m]) ++m;
        const size_t cap = std::min(m, tokens.size() - 1);  // a suffix must remain
        size_t at = 0;
        ForkFrom from = ForkFrom::KvOnly;
        if (kv_only) {
            at = cap;
        } else {
            if (src.reuse_boundary > 0 && src.reuse_boundary <= cap) {
                at = src.reuse_boundary;
                from = ForkFrom::ReuseBoundary;
            }
            if (src.prompt_end > at && src.prompt_end <= cap) {
                at = src.prompt_end;
                from = ForkFrom::PromptEnd;
            }
            for (size_t c : src.checkpoints) {
                if (c > at && c <= cap) {
                    at = c;
                    from = ForkFrom::Checkpoint;
                }
            }
        }
        if (at == 0 || at < min_tokens || at <= best.at) continue;
        best = {static_cast<int>(i), at, m, from};
    }
    return best;
}

int superseded_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                                const std::vector<char>& active,
                                const std::vector<int32_t>& tokens,
                                const std::vector<size_t>& checkpoints) {
    int pick = -1;
    size_t pick_shared = 0;
    for (size_t i = 0; i < residents.size(); ++i) {
        if (active[i]) continue;
        const auto& res = residents[i];
        const size_t n = std::min(res.size(), tokens.size());
        size_t m = 0;
        while (m < n && res[m] == tokens[m]) ++m;
        const size_t c = i < checkpoints.size() ? checkpoints[i] : 0;
        const size_t old_prompt = (c > 0 && c <= res.size()) ? c : res.size();
        if (m > 0 && 2 * m >= tokens.size() && 2 * m >= old_prompt &&
            m > pick_shared) {
            pick = static_cast<int>(i);
            pick_shared = m;
        }
    }
    return pick;
}

int cold_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                          const std::vector<char>& active,
                          const std::vector<uint64_t>& keep_score) {
    int pick = -1;
    for (size_t i = 0; i < residents.size(); ++i) {
        if (active[i]) continue;
        if (residents[i].empty()) return static_cast<int>(i);
        if (pick < 0 || (i < keep_score.size() &&
                         keep_score[i] < keep_score[static_cast<size_t>(pick)]))
            pick = static_cast<int>(i);
    }
    return pick;
}

PrefixMatch closest_resident_prefix(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<int32_t>& tokens) {
    PrefixMatch best{-1, 0};
    for (size_t i = 0; i < residents.size(); ++i) {
        const auto& res = residents[i];
        const size_t n = std::min(res.size(), tokens.size());
        size_t m = 0;
        while (m < n && res[m] == tokens[m]) ++m;
        if (m > best.matched) best = {static_cast<int>(i), m};
    }
    return best;
}

Placement place(const PlacementInput& in) {
    Placement p;
    if (in.warm_text) {
        const WarmPick pick = warm_prefix_pick_set(*in.residents, in.active, *in.tokens,
                                                   in.checkpoint_sets, in.prompt_ends,
                                                   *in.keep_score, in.idle_s);
        p.slot_id = pick.slot_id;
        p.lcp = pick.lcp;
        p.superseded = pick.superseded;
        if (pick.lcp == 0) {
            if (!in.fork_sources.empty())
                p.fork = slot_fork_pick(in.fork_sources, pick.slot_id, *in.tokens,
                                        in.fork_kv_only, in.fork_min_tokens);
            // Before the cold slot's stream is cleared: logged on the MISS.
            p.closest = closest_resident_prefix(*in.residents, *in.tokens);
            if (p.closest.slot_id >= 0 && static_cast<size_t>(p.closest.slot_id) < in.prompt_ends.size())
                p.closest_checkpoint = in.prompt_ends[static_cast<size_t>(p.closest.slot_id)];
        }
        p.route = p.fork.src >= 0 ? Route::Fork
                  : p.lcp == 0    ? Route::Cold
                  : pick.rewind   ? Route::WarmRewind
                                  : Route::WarmHit;
    } else if (in.cache_on) {
        // Idle slots hold warm prefixes: take the cheapest one to lose.
        p.slot_id = cold_slot_pick(*in.residents, in.active, *in.keep_score);
    } else {
        for (size_t i = 0; i < in.active.size() && p.slot_id < 0; ++i)
            if (!in.active[i]) p.slot_id = static_cast<int>(i);
    }
    // These two own their prefill, whatever the slot choice above.
    if (in.image) p.route = Route::Image;
    else if (in.cached_text) p.route = Route::CachedText;
    return p;
}

Placement held_placement(int slot_id, size_t lcp, bool rewind) {
    Placement p;
    p.slot_id = slot_id;
    p.lcp = lcp;
    p.route = lcp == 0 ? Route::Cold : rewind ? Route::WarmRewind : Route::WarmHit;
    return p;
}

}  // namespace qinf::slot_choice
