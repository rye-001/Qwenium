#pragma once
// slot_choice.h — which slot a request takes, which it copies from, which
// prefill runs next. Pure functions over token streams: no engine, no server
// state, unit-tested in tests/unit/test_slot_choice.cpp.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qinf::slot_choice {

// Slot fork (--chat-prefix-cache, on unless --tune no-slot-fork).
// Which saved state a fork restores into the destination slot.
//   KvOnly        the recipe keeps no recurrent state (every Gemma): the KV
//                 rows [0, rows) are the whole state, any `rows` will do.
//   PromptEnd     the source's prompt-end checkpoint (save in prefill).
//   ReuseBoundary the source's reuse-boundary checkpoint: the state before
//                 the suffix its current request prefilled (save_boundary).
//   Checkpoint    any other entry of the source's set (system end, periodic,
//                 an older prompt end or boundary).
enum class ForkFrom { KvOnly, PromptEnd, ReuseBoundary, Checkpoint };

// Result of warm slot selection: the chosen slot and how many of its
// retained tokens are reused (lcp). lcp > 0 ⇒ warm hit (append the suffix);
// lcp == 0 ⇒ cold (prefill the whole prompt). slot_id == -1 ⇒ no free slot.
// rewind ⇒ the hit is the slot's prompt-end checkpoint, not its whole
// retained stream: restore it and cut the KV back to lcp before appending.
struct WarmPick { int slot_id; size_t lcp; bool rewind = false; bool superseded = false; };

// Loss weights of warm_prefix_pick_set, out of kLossScale.
inline constexpr long long kLossScale = 60, kLossLive = 20, kLossDead = 3;

inline constexpr double kLiveWithinS = 120.0;

// Prefix-aware slot routing (pure; unit-tested in test_slot_choice.cpp).
// Among the FREE slots (active[i] == 0), pick the one whose retained token
// stream is the LONGEST strict prefix of `tokens` (resident non-empty,
// shorter than tokens, and a byte-prefix of it). That slot's KV is reused as
// a warm prefix. If none qualifies, the request goes cold to the free slot
// holding its near-copy (superseded_slot_pick), else to the one
// cold_slot_pick chooses (`keep_score` as there). Strict-prefix-append ONLY: a shorter common prefix (divergence) is
// never reused by a blind rewind — that would corrupt overwrite-semantics
// recurrent state on hybrid recipes (CLAUDE.md KV-vs-recurrent invariant).
//
// The one rewind allowed (P5, 2026-12-06): back to a recorded checkpoint.
// checkpoints[i] (BOS-free length, 0 = none) marks where slot i's recurrent
// state was saved — the end of its last prompt. If residents[i][0, c) is a
// strict prefix of `tokens`, the slot is reusable up to c with rewind set.
// This is the hit a thinking model actually produces: a re-sent reply never
// re-tokenizes to the ids the slot generated, but the prompt that preceded
// it is still a prefix of the next turn. A whole-stream hit wins a tie (no
// restore needed). Empty `checkpoints` ⇒ append-only, as before.
WarmPick warm_prefix_pick(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<char>& active,
        const std::vector<int32_t>& tokens,
        const std::vector<size_t>& checkpoints = {},
        const std::vector<uint64_t>& keep_score = {});

// The same pick over a SET of checkpoints per slot (--tune slot-checkpoints):
// `sets[i]` holds every BOS-free position slot i can restore (empty = none),
// `prompt_ends[i]` where its last prompt ended (the near-copy test of
// superseded_slot_pick). A request whose longest common prefix with slot i's
// retained stream is L restores the DEEPEST checkpoint at or below L (and
// below the request's own length: a suffix must remain); a whole-stream
// hit still wins when the whole stream is the prefix. The first slot wins a tie.
WarmPick warm_prefix_pick_set(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<char>& active,
        const std::vector<int32_t>& tokens,
        const std::vector<std::vector<size_t>>& sets,
        const std::vector<size_t>& prompt_ends = {},
        const std::vector<uint64_t>& keep_score = {},
        const std::vector<double>& idle_s = {});

// Which prefilling slot runs the next chunk (pure; unit-tested): the one with
// the fewest prompt tokens left to prefill, the one assigned earlier on a
// tie. A short request is never stuck behind a long prefill, and a short
// prefill ends sooner than it would sharing turns. The price is starvation:
// a long prefill waits while shorter ones keep arriving. That is bounded in
// practice by the slot count (at most max_slots - 1 others can be ahead of it
// at once, and each ends within its own few chunks); a stream of short
// requests can still delay it by their sum. The wait is not charged to the
// request timeout, so such a delay never cuts it.
struct PrefillCandidate { int slot_id; size_t remaining; uint64_t order; };

int prefill_pick(const std::vector<PrefillCandidate>& c);

// ── Slot fork (pure; unit-tested) ────────────────────────────────────────
// What a fork can start from. `sources` holds, per slot, the prompt its KV
// holds right now and the lengths its checkpoints were taken at; a slot
// that cannot be forked (idle, an image request, a conversation) has a null
// stream. `dst` is the free slot the request would take (warm_prefix_pick's
// cold choice; -1 = no free slot, so no fork). `tokens` is the request.
//
// The source's KV rows [0, c) never change while it decodes past c, so the
// KV can be cloned at any c. Recurrent state (DeltaNet, Qwen4's n-gram
// conv) is overwritten every token and exists only at the source's saved
// checkpoints, so a hybrid recipe forks only at one of them (the two named
// here, or any other entry of its set — ForkSource::checkpoints):
//   prompt_end      where its prompt's checkpoint was taken (P5);
//   reuse_boundary  where its current request started its suffix prefill
//                   — the end of the previous turn, which is exactly where
//                   a forked conversation diverges (Qwen Code, 2026-12-10:
//                   shared 51,299 of 53,251 tokens; prompt end was 51,800).
// The fork point `at` is the longest usable boundary that the source and the
// request share and that leaves at least one token of suffix to prefill; a
// KV-only recipe (kv_only) forks at the whole shared length. Below
// min_tokens the copy is not worth it: no fork. The source with the longest
// `at` wins (lowest slot on a tie).
struct ForkSource {
    const std::vector<int32_t>* stream = nullptr;  // prompt in its KV; null = not forkable
    size_t len = 0;              // how many leading tokens of *stream are its prompt
    size_t prompt_end = 0;       // BOS-free length of its prompt-end checkpoint (0 = none)
    size_t reuse_boundary = 0;   // ... of its reuse-boundary checkpoint (0 = none)
    std::vector<size_t> checkpoints;  // every other position it can fork at (--tune slot-checkpoints)
};

struct ForkPick {
    int src = -1;                // -1 = no fork
    size_t at = 0;               // tokens reused (BOS-free)
    size_t matched = 0;          // tokens the request shares with src's prompt
    ForkFrom from = ForkFrom::KvOnly;
};

ForkPick slot_fork_pick(const std::vector<ForkSource>& sources, int dst,
                               const std::vector<int32_t>& tokens, bool kv_only,
                               size_t min_tokens);

// A cold request that is a near-copy of a free slot's stream — the shared
// prefix is at least half of the request AND at least half of that slot's
// last prompt (its checkpoint; the whole stream if none) — goes to THAT
// slot (pure; unit-tested). That stream is the request's earlier version, edited
// before its checkpoint: an agent re-sends a side request with its tail
// changed, or rewrites an older message of its conversation. Overwriting
// the superseded version costs nothing; taking the least-recently-released
// slot instead evicted the user's live conversation (Qwen Code on Qwen4,
// 2026-12-08: a 16,587-token side request matching 15,281 tokens of slot 2
// went to slot 1 and the 25 K conversation's next turn prefilled cold).
// The longest share wins. Both halves are needed: a 20 K side request
// shares a 10.8 K system-and-tools header with a 37 K conversation — half
// of the request, but under a third of the conversation, which is not its
// earlier version and must not be evicted (live, 2026-12-08). A share under
// either half leaves the choice to cold_slot_pick. -1 = no free near-copy.
int superseded_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                                const std::vector<char>& active,
                                const std::vector<int32_t>& tokens,
                                const std::vector<size_t>& checkpoints = {});

// The free slot a request that reuses nothing takes (pure; unit-tested):
// an empty one first, else the one with the lowest keep score (empty
// `keep_score` = the first free). The server keeps the scores GreedyDual-
// Size style (release_slot_kv, note_cold_eviction): a slot's score is the
// eviction clock at its last release plus its rebuild cost — the tokens it
// retains — and the clock rises to the score of each slot a cold request
// evicts. A cheap slot goes before an expensive one, and an expensive one
// nobody returns to still ages out as the clock passes it.
//
// History: the first free slot evicted the conversation for any side
// request (2026-12-06); least-recently-released then let a 912-token side
// request evict an 80.7 K conversation whose last turn happened to end
// before two side requests did (Qwen4, 2026-12-08: its next turn prefilled
// 81,530 tokens cold). -1 = no free slot.
int cold_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                          const std::vector<char>& active,
                          const std::vector<uint64_t>& keep_score = {});

// The longest token prefix `tokens` shares with any slot's retained stream,
// busy slots included (pure; unit-tested). Diagnostic only, for the MISS
// log line: it tells "the client edited its history at token N" apart from
// "nothing cached matches". Never used for routing — reuse stays
// strict-prefix-append or checkpoint (warm_prefix_pick). slot -1 = no
// retained stream shares even its first token.
struct PrefixMatch { int slot_id; size_t matched; };

PrefixMatch closest_resident_prefix(
        const std::vector<std::vector<int32_t>>& residents,
        const std::vector<int32_t>& tokens);

// ── Where a request goes ──────────────────────────────────────────────────
enum class Route {
    Image,        // the integration's image prefill
    CachedText,   // --prefix-cache: the system prefix from disk
    Stateless,    // full prefill at 0
    Cold,         // --chat-prefix-cache, nothing reusable
    WarmHit,      // the slot's whole retained stream is a prefix: append
    WarmRewind,   // cut the slot back to a checkpoint, then append
    Fork,         // copy a decoding slot's prefix into a free slot
    DiskRestore,  // --conv-store holds more than memory does (the server decides)
};

struct PlacementInput {
    bool image = false, cached_text = false;
    bool warm_text = false;   // --chat-prefix-cache serves it; the fields below `active` then matter
    bool cache_on = false;    // idle slots hold warm prefixes
    const std::vector<std::vector<int32_t>>* residents = nullptr;   // per slot, retained stream
    std::vector<char> active;                                       // per slot, busy
    const std::vector<uint64_t>* keep_score = nullptr;
    const std::vector<int32_t>* tokens = nullptr;                   // the prompt (warm_text)
    std::vector<std::vector<size_t>> checkpoint_sets;
    std::vector<size_t> prompt_ends;
    std::vector<double> idle_s;
    std::vector<ForkSource> fork_sources;   // empty = no fork
    bool fork_kv_only = false;
    size_t fork_min_tokens = 0;
};

struct Placement {
    Route route = Route::Stateless;
    int slot_id = -1;                 // -1 = no free slot
    size_t lcp = 0;                   // retained tokens of the slot that are reused
    bool superseded = false;          // cold into the slot holding a near-copy
    ForkPick fork;                    // src >= 0: route Fork
    PrefixMatch closest{-1, 0};       // on a miss: the closest retained stream, for the log
    size_t closest_checkpoint = 0;    // that slot's prompt end (0 = none)
};

Placement place(const PlacementInput& in);

// --fast-compaction: the slot that holds the request's history, already chosen.
Placement held_placement(int slot_id, size_t lcp, bool rewind);

}  // namespace qinf::slot_choice
