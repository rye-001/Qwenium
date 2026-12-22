// slot_checkpoints.h — the per-slot set of recurrent-state checkpoints
// (--chat-prefix-cache, --tune slot-checkpoints=N). Pure bookkeeping: positions and
// roles only. The state itself lives in the integration (http_server.cpp),
// keyed by the same positions. Unit-tested model-free in
// tests/unit/test_slot_checkpoints.cpp.
//
// Why a set. A hybrid recipe (DeltaNet, Qwen 3.5/3.6/4) can rewind a slot only
// to a position whose recurrent state was saved: KV rows can be cut anywhere,
// the overwrite-semantics state cannot. Until 2026-12-11 a slot kept two saved
// states: the end of its last prompt (prompt-end, P5) and the point its last
// request reused up to (reuse-boundary, for a fork). A request that diverged
// anywhere else re-prefilled cold (a 53 K retry that matched 53,245 tokens of a
// slot whose checkpoint sat at 53,247 paid 58 s). llama.cpp keeps up to 32.
//
// Positions are BOS-free token counts: a checkpoint at p holds the state after
// tokens[0, p). Roles:
//   SystemEnd  just after the first message-end stop token that is at least
//              system_min tokens in (the system prompt; a short leading message,
//              e.g. the 11-token one Qwen4's template puts first on a request
//              without tools, is skipped). Every request of one client starts
//              with it.
//   Periodic   a multiple of `period` (16384).
//   PromptEnd  kCheckpointTail tokens before a prompt's end (P5).
//   Boundary   where a warm request started its suffix prefill (the fork seam).
//   OpeningEnd the end of the message after the system end (a client's first user
//              message: the environment / context message). New conversations and
//              subagents of one client share their head up to here (2026-12-15).
//   LastMsg    the start of the prompt's last message, i.e. just after the stop
//              token before the last one. A request that repeats the conversation
//              but replaces its last message (a side request, a retry) rewinds here.
// OpeningEnd and LastMsg are placed only when the cap leaves room for them
// (Policy::extended(), cap >= 6); with a smaller cap the set is as before.
// One entry can carry several roles (two things placed at the same position
// are one saved state).
//
// Legacy mode (cap <= 2, i.e. --tune slot-checkpoints 1 or 2) is exactly the old
// pair: each prefill keeps only the Boundary entry at its start and adds its
// PromptEnd; no SystemEnd, no Periodic.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qinf {
namespace slot_ckpt {

enum Role : unsigned {
    kSystemEnd = 1,
    kPeriodic = 2,
    kPromptEnd = 4,
    kBoundary = 8,
    kOpeningEnd = 16,
    kLastMsg = 32,
};

struct Entry {
    size_t pos = 0;       // BOS-free tokens the saved state follows
    unsigned roles = 0;   // Role bits
};

struct Policy {
    size_t cap = 8;             // --tune slot-checkpoints
    size_t system_min = 1024;   // a system end earlier than this is not worth a copy
    size_t period = 16384;
    size_t tail = 4;            // InferenceServer::kCheckpointTail
    size_t opening_max = 16384; // an opening end past this is the client's task, not a shared head
    size_t opening_min_gain = 256;   // an opening end closer than this to the system end adds nothing
    size_t last_msg_min_gain = 256;  // a LastMsg closer than this to the prefill start saves nothing

    static constexpr size_t kMaxCap = 64;
    // The set needs room for the three entries eviction never takes (system
    // end, newest prompt-end, newest boundary) plus one to give up.
    static constexpr size_t kMinSetCap = 3;

    // Protected now: system end, opening end, newest prompt-end, boundary, last-msg.
    static constexpr size_t kExtendedCap = 6;

    bool legacy() const { return cap < kMinSetCap; }
    bool extended() const { return cap >= kExtendedCap; }
};

// Position of the system-prompt end: just after the first stop token that is at
// least system_min tokens in, or 0 when there is none. `stops` = indices of the
// stop tokens in the prompt, ascending.
inline size_t system_end_from_stops(const std::vector<size_t>& stops, size_t system_min) {
    for (size_t s : stops)
        if (s + 1 >= system_min) return s + 1;
    return 0;
}

// Where a prompt's structure puts its checkpoints. 0 = none. Built from the
// ascending indices of the prompt's stop tokens (message ends).
struct Marks {
    size_t system_end = 0;
    size_t opening_end = 0;
    size_t last_msg = 0;
};

inline Marks marks_from_stops(const std::vector<size_t>& stops, const Policy& pol) {
    Marks m;
    if (pol.legacy()) return m;
    size_t sys_idx = stops.size();
    for (size_t i = 0; i < stops.size(); ++i)
        if (stops[i] + 1 >= pol.system_min) { m.system_end = stops[i] + 1; sys_idx = i; break; }
    if (!pol.extended()) return m;
    // A message shorter than opening_min_gain after the system end adds nothing the
    // system end does not give.
    if (sys_idx + 1 < stops.size() && stops[sys_idx + 1] + 1 <= pol.opening_max &&
        stops[sys_idx + 1] + 1 >= m.system_end + pol.opening_min_gain)
        m.opening_end = stops[sys_idx + 1] + 1;
    if (stops.size() >= 2) m.last_msg = stops[stops.size() - 2] + 1;
    return m;
}

// What a role set is called in logs.
inline const char* role_name(unsigned roles) {
    if (roles & kSystemEnd) return "system-end";
    if (roles & kOpeningEnd) return "opening-end";
    if (roles & kPromptEnd) return "prompt-end";
    if (roles & kBoundary) return "reuse-boundary";
    if (roles & kLastMsg) return "last-message";
    return "periodic";
}

inline bool has_entry(const std::vector<Entry>& v, size_t pos) {
    for (const Entry& e : v)
        if (e.pos == pos) return true;
    return false;
}

// Add `roles` at `pos`, merging into an existing entry. Keeps `v` ascending.
// Returns true when the position is new (a state must be saved for it).
inline bool add_role(std::vector<Entry>& v, size_t pos, unsigned roles) {
    auto it = std::lower_bound(v.begin(), v.end(), pos,
                               [](const Entry& e, size_t p) { return e.pos < p; });
    if (it != v.end() && it->pos == pos) {
        it->roles |= roles;
        return false;
    }
    v.insert(it, Entry{pos, roles});
    return true;
}

// The positions eviction may never take: the system end, the opening end, the
// newest prompt-end, the newest boundary, the newest last-message.
inline bool is_protected(const std::vector<Entry>& v, const Entry& e) {
    if (e.roles & (kSystemEnd | kOpeningEnd)) return true;
    size_t newest_pe = 0, newest_bd = 0, newest_lm = 0;
    bool has_pe = false, has_bd = false, has_lm = false;
    for (const Entry& x : v) {
        if ((x.roles & kPromptEnd) && (!has_pe || x.pos > newest_pe)) { newest_pe = x.pos; has_pe = true; }
        if ((x.roles & kBoundary) && (!has_bd || x.pos > newest_bd)) { newest_bd = x.pos; has_bd = true; }
        if ((x.roles & kLastMsg) && (!has_lm || x.pos > newest_lm)) { newest_lm = x.pos; has_lm = true; }
    }
    return ((e.roles & kPromptEnd) && e.pos == newest_pe) ||
           ((e.roles & kBoundary) && e.pos == newest_bd) ||
           ((e.roles & kLastMsg) && e.pos == newest_lm);
}

// Drop entries until at most `cap` remain. Never takes a protected entry (see
// is_protected). The victim is the one whose loss costs the fewest tokens: a
// request that lands between entry i and i+1 falls back to entry i-1, so
// dropping i re-prefills pos[i] - pos[i-1] more tokens (pos[-1] = 0). Ties go
// to the lowest position (the oldest). Returns the dropped positions.
inline std::vector<size_t> evict(std::vector<Entry>& v, size_t cap) {
    std::vector<size_t> dropped;
    while (v.size() > cap) {
        size_t best = v.size();
        size_t best_gap = 0;
        size_t prev = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            const size_t gap = v[i].pos - prev;
            prev = v[i].pos;
            if (is_protected(v, v[i])) continue;
            if (best == v.size() || gap < best_gap) { best = i; best_gap = gap; }
        }
        if (best == v.size()) break;   // everything left is protected
        dropped.push_back(v[best].pos);
        v.erase(v.begin() + static_cast<long>(best));
    }
    return dropped;
}

// Remove every entry past `limit` (the KV beyond it is about to be rewritten,
// so a state saved there describes a stream that no longer exists).
inline std::vector<size_t> trim_above(std::vector<Entry>& v, size_t limit) {
    std::vector<size_t> dropped;
    for (const Entry& e : v)
        if (e.pos > limit) dropped.push_back(e.pos);
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) { return e.pos > limit; }),
            v.end());
    return dropped;
}

// The deepest position <= limit among `positions` (ascending or not); 0 = none.
inline size_t deepest_at_or_below(const std::vector<size_t>& positions, size_t limit) {
    size_t best = 0;
    for (size_t p : positions)
        if (p <= limit && p > best) best = p;
    return best;
}

inline std::vector<size_t> positions_of(const std::vector<Entry>& v) {
    std::vector<size_t> out;
    out.reserve(v.size());
    for (const Entry& e : v) out.push_back(e.pos);
    return out;
}

// The positions of the entries a warm-hit pick may restore. Legacy mode only
// ever restored the prompt-end; the set restores any entry.
inline std::vector<size_t> restorable_positions(const std::vector<Entry>& v, const Policy& p) {
    std::vector<size_t> out;
    for (const Entry& e : v)
        if (!p.legacy() || (e.roles & kPromptEnd)) out.push_back(e.pos);
    return out;
}

// The newest (deepest) position carrying `role`; 0 = none.
inline size_t newest_with_role(const std::vector<Entry>& v, unsigned role) {
    size_t best = 0;
    for (const Entry& e : v)
        if ((e.roles & role) && e.pos > best) best = e.pos;
    return best;
}

// What one prefill does to a slot's set. A prefill of tokens [start, plen)
// starts with the entries already in `existing` (all at positions <= start;
// the caller trimmed the rest) and takes new states at `save`, in ascending
// order, each a position in [start, plen). `drop` lists existing entries it
// gives up. `entries` is the set afterwards.
struct Plan {
    std::vector<Entry> entries;
    std::vector<size_t> drop;
    std::vector<size_t> save;
};

// plen <= tail: no checkpoint at all (the old rule); the set is unchanged.
inline Plan plan_prefill(const std::vector<Entry>& existing, size_t start, size_t plen,
                         size_t system_end, const Policy& pol,
                         size_t opening_end = 0, size_t last_msg = 0) {
    Plan plan;
    plan.entries = existing;
    if (plen <= pol.tail) return plan;
    const size_t prompt_end = std::max(plen - pol.tail, start);

    if (pol.legacy()) {
        // Keep only the boundary at `start`, give up the rest, add the prompt end.
        std::vector<Entry> kept;
        for (const Entry& e : existing) {
            if ((e.roles & kBoundary) && e.pos == start) kept.push_back(Entry{e.pos, kBoundary});
            else plan.drop.push_back(e.pos);
        }
        plan.entries = kept;
    } else {
        if (system_end > start && system_end < prompt_end)
            if (add_role(plan.entries, system_end, kSystemEnd)) plan.save.push_back(system_end);
        if (pol.extended()) {
            if (opening_end > start && opening_end < prompt_end)
                if (add_role(plan.entries, opening_end, kOpeningEnd)) plan.save.push_back(opening_end);
            // Not within last_msg_min_gain of the start: the boundary there serves as well.
            if (last_msg >= start + pol.last_msg_min_gain && last_msg < prompt_end)
                if (add_role(plan.entries, last_msg, kLastMsg)) plan.save.push_back(last_msg);
        }
        for (size_t k = (start / pol.period + 1) * pol.period; k < prompt_end; k += pol.period)
            if (add_role(plan.entries, k, kPeriodic)) plan.save.push_back(k);
    }
    if (add_role(plan.entries, prompt_end, kPromptEnd)) plan.save.push_back(prompt_end);

    if (!pol.legacy()) {
        for (size_t p : evict(plan.entries, pol.cap)) {
            auto s = std::find(plan.save.begin(), plan.save.end(), p);
            if (s != plan.save.end()) plan.save.erase(s);   // never saved
            else plan.drop.push_back(p);
        }
    } else {
        // An entry kept only to be given up (position reused by prompt_end):
        // a dropped position that the new set still has is not dropped.
        plan.drop.erase(std::remove_if(plan.drop.begin(), plan.drop.end(), [&](size_t p) {
            return has_entry(plan.entries, p);
        }), plan.drop.end());
    }
    std::sort(plan.save.begin(), plan.save.end());
    return plan;
}

// Boundary at `at` (a warm request starting its suffix there). Adds the role,
// evicting if the set is full. Returns whether a state must be saved at `at`;
// `drop` gets the positions given up. Legacy mode keeps only this boundary:
// the old one goes, the prompt-end is replaced later by plan_prefill.
inline bool plan_boundary(std::vector<Entry>& entries, size_t at, const Policy& pol,
                          std::vector<size_t>& drop) {
    if (pol.legacy()) {
        // The old boundary role goes; a PromptEnd entry stays until its own prefill.
        for (Entry& e : entries)
            if (e.pos != at) e.roles &= ~static_cast<unsigned>(kBoundary);
        std::vector<Entry> kept;
        for (const Entry& e : entries)
            if (e.roles != 0) kept.push_back(e); else drop.push_back(e.pos);
        entries = kept;
    }
    const bool is_new = add_role(entries, at, kBoundary);
    if (!pol.legacy())
        for (size_t p : evict(entries, pol.cap)) drop.push_back(p);
    return is_new;
}

}  // namespace slot_ckpt
}  // namespace qinf
