#pragma once

#include <vector>
#include <cstdint>
#include <functional>
#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <string>

#include "prompt_lookup.h"
#include "score_rows.h"
#include "draft_source.h"
#include "guess_tree.h"
#include "draft_value.h"
#include "token_dist.h"

namespace qinf {

// ============================================================================
// SpeculativeResult: What the caller gets back
// ============================================================================

struct SpeculativeResult {
    // Draft tokens that were verified correct (may be empty)
    std::vector<int32_t> accepted_tokens;

    // The correct token at the first mismatch position.
    // If all K draft tokens accepted, this is the token AFTER the last draft.
    // Always valid when draft was attempted (even if 0 accepted).
    int32_t bonus_token = -1;
    bool has_bonus = false;

    // How many tokens were proposed (for stats/logging)
    int draft_length = 0;

    // Total tokens produced this step: accepted.size() + (has_bonus ? 1 : 0)
    int total_tokens() const {
        return (int)accepted_tokens.size() + (has_bonus ? 1 : 0);
    }

    // Was a draft even attempted?
    bool attempted() const { return draft_length > 0; }
};

// ============================================================================
// SpeculativeStats: Running counters for monitoring
// ============================================================================

struct SpeculativeStats {
    int64_t drafts_attempted  = 0;
    int64_t drafts_found      = 0;   // n-gram match found
    int64_t tokens_drafted    = 0;   // total draft tokens proposed
    int64_t tokens_accepted   = 0;   // total draft tokens verified correct
    int64_t bonus_tokens      = 0;   // total bonus tokens from verification
    int64_t normal_decodes    = 0;   // steps where no draft was found

    double acceptance_rate() const {
        return tokens_drafted > 0 ? (double)tokens_accepted / tokens_drafted : 0.0;
    }

    // Average tokens per step (higher = better, 1.0 = no speedup)
    double tokens_per_step() const {
        int64_t total_steps = drafts_found + normal_decodes;
        int64_t total_tokens = tokens_accepted + bonus_tokens + normal_decodes;
        return total_steps > 0 ? (double)total_tokens / total_steps : 1.0;
    }

    void reset() { *this = SpeculativeStats{}; }
};

// ============================================================================
// SpeculativeDecoder: Orchestrates draft → verify → accept
//
// Usage (caller provides two lambdas):
//
//   VerifyFunc: runs K draft tokens through the FULL model for a slot.
//     - Input:  slot_id, draft tokens, start position
//     - Output: logits for ALL K positions [K * vocab_size]
//     - Side effect: KV cache advances by K positions
//
//   RewindCacheFunc: resets a slot's KV cache position.
//     - Input:  slot_id, new position
//     - Side effect: KV cache position set to given value
//
// Both main.cpp and inference_server.h can wrap their forward pass into these.
// ============================================================================

class SpeculativeDecoder {
public:
    // Run K draft tokens through model, return logits [K * vocab_size]
    using VerifyFunc = std::function<std::vector<float>(
        int slot_id,
        const std::vector<int32_t>& draft_tokens,
        int start_pos
    )>;

    // Set a slot's KV cache position (for rewind after partial acceptance)
    using RewindCacheFunc = std::function<void(int slot_id, int new_pos)>;

    // Back-compat ctor: PLD is the default draft source, built from the same
    // PromptLookupConfig callers passed before the seam existed.
    explicit SpeculativeDecoder(
        PromptLookupConfig config = {},
        int vocab_size = 0)
        : draft_source_(std::make_unique<PromptLookupDraft>(config))
        , vocab_size_(vocab_size)
    {}

    // Injection ctor: any draft source (PLD through the seam, MTP in Phase 4).
    explicit SpeculativeDecoder(
        std::unique_ptr<IDraftSource> draft_source,
        int vocab_size = 0)
        : draft_source_(std::move(draft_source))
        , vocab_size_(vocab_size)
    {}

    void set_vocab_size(int vs) { vocab_size_ = vs; }

    // Does the active draft source require the last hidden state to be fed in?
    // (Drives D3's opt-in hidden-state output in the decode loop.)
    bool needs_hidden_state() const { return draft_source_->needs_hidden_state(); }

    // ========================================================================
    // try_speculative_step: The main entry point
    //
    // Call this after each normal decode step. It will:
    //   1. Search for an n-gram match in the prompt
    //   2. If found, verify draft tokens with a single forward pass
    //   3. Return accepted tokens + bonus token
    //
    // The caller is responsible for:
    //   - Delivering accepted_tokens + bonus_token to output
    //   - NOT running another normal decode for the bonus token
    //     (it's already verified)
    //
    // Parameters:
    //   prompt_tokens:    original prompt (for n-gram search)
    //   generated_tokens: all tokens generated so far (including latest)
    //   slot_id:          which KV cache slot
    //   current_pos:      rope position of the next token (after latest token)
    //   current_rows:     KV ROW count for the same point, used only by rewind.
    //                     -1 (default) means "same as current_pos", which was
    //                     true for every caller until M-RoPE: one token, one
    //                     row, one position. An image span breaks that — it
    //                     writes nx*ny rows but advances the position by only
    //                     max(nx, ny) — so a caller that has prefilled across an
    //                     image must pass both. verify() takes a POSITION
    //                     (it feeds run_prefill), rewind() takes a ROW COUNT
    //                     (it feeds set_cache_pos); conflating them rewinds the
    //                     KV to the wrong place.
    //   verify:           forward pass callable
    //   rewind:           cache rewind callable
    //   eos_token:        stop if draft/bonus is EOS
    //
    // Returns: SpeculativeResult (may be empty if no draft found)
    // ========================================================================
    SpeculativeResult try_speculative_step(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& generated_tokens,
        int slot_id,
        int current_pos,
        VerifyFunc verify,
        RewindCacheFunc rewind,
        int eos_token = -1,
        const std::vector<float>& last_hidden = {},
        int32_t expected_first = -1,
        int current_rows = -1)
    {
        assert(vocab_size_ > 0 && "Must set vocab_size before calling");

        SpeculativeResult result;
        stats_.drafts_attempted++;

        // 1. Ask the draft source for a continuation. PLD reads the token
        //    vectors and ignores last_hidden; a model-backed source (MTP) reads
        //    last_hidden. Verification below is identical regardless of source.
        DraftContext ctx{prompt_tokens, generated_tokens, last_hidden,
                         (uint32_t)slot_id, current_pos, expected_first};
        std::vector<int32_t> draft = draft_source_->propose(ctx);

        if (draft.empty()) {
            stats_.normal_decodes++;
            return result;  // No draft found, caller does normal decode
        }

        // First-token guard: draft[0] occupies the position the caller already
        // sampled for (from the normal decode's logits). Verification below
        // checks draft[i+1] against logits[i] but never draft[0] itself — so
        // unless draft[0] equals the sampled token, accepting it would emit a
        // token the model never chose. Guard active only when the caller
        // supplies expected_first (the CLI does; legacy callers/tests that
        // pass -1 keep the old unguarded semantics).
        if (expected_first >= 0 && draft[0] != expected_first) {
            stats_.normal_decodes++;
            return result;  // draft contradicts the sampled token — fall back
        }

        stats_.drafts_found++;
        result.draft_length = (int)draft.size();
        stats_.tokens_drafted += draft.size();

        // 2. Run all draft tokens through full model in one forward pass
        //    This is equivalent to a prefill — causal attention, all positions
        //    KV cache advances by draft.size()
        std::vector<float> all_logits = verify(slot_id, draft, current_pos);

        // Shape contract: [K * vocab_size] logits, one row per draft position.
        // Fail loud — a silent fallback here masked a broken verify path (the
        // prefill head slice) for months by quietly rejecting every draft.
        int K = (int)draft.size();
        if ((int)all_logits.size() != K * vocab_size_) {
            throw std::runtime_error(
                "try_speculative_step: verify logits size expected " +
                std::to_string((size_t)K * vocab_size_) + " (K=" +
                std::to_string(K) + " * vocab=" + std::to_string(vocab_size_) +
                "), actual " + std::to_string(all_logits.size()) +
                " — verify must return logits for ALL draft positions "
                "(is the prefill head slice still on?)");
        }

        // 3. Greedy verification: check argmax(logits[i]) == draft[i]
        //
        // Position 0 logits verify draft[0]: these are the logits from
        // running draft[0] at current_pos, predicting what comes next.
        //
        // Wait — careful! The logits at position i predict the NEXT token.
        // So logits[0] (from seeing draft[0]) predicts draft[1].
        // We need to verify: argmax(logits[i]) == draft[i+1] for i in 0..K-2
        // And the logits from the token BEFORE draft[0] already predicted draft[0]
        // (that was the normal decode step).
        //
        // Actually: the verify function runs draft[0..K-1] as a prefill.
        // - logits[0] = model output after seeing everything up to draft[0]
        //             → predicts what should come at position draft[1]
        // - logits[K-1] = model output after seeing everything up to draft[K-1]
        //               → predicts the token AFTER the draft
        //
        // So we verify: argmax(logits[i]) == draft[i+1] for i in 0..K-2
        // And bonus_token = argmax(logits[K-1])

        int accepted = 0;
        for (int i = 0; i < K - 1; ++i) {
            const float* logits_i = all_logits.data() + i * vocab_size_;
            int predicted = argmax(logits_i, vocab_size_);

            if (predicted != draft[i + 1]) {
                // Mismatch: draft[i+1] is wrong
                // accepted = i + 1 tokens (draft[0] through draft[i] are valid)
                // bonus = predicted (the correct token at position i+1)
                accepted = i + 1;
                result.bonus_token = predicted;
                result.has_bonus = (predicted != eos_token);
                break;
            }

            // Check EOS in accepted draft
            if (draft[i + 1] == eos_token) {
                accepted = i + 1;
                result.bonus_token = eos_token;
                result.has_bonus = false;
                break;
            }

            if (i == K - 2) {
                // All K-1 checks passed → all K draft tokens accepted
                accepted = K;
                // Bonus = what the model predicts after the entire draft
                const float* logits_last = all_logits.data() + (K - 1) * vocab_size_;
                result.bonus_token = argmax(logits_last, vocab_size_);
                result.has_bonus = (result.bonus_token != eos_token);
            }
        }

        // Handle K=1 case (single draft token, just get the bonus)
        if (K == 1) {
            accepted = 1;  // draft[0] was already verified by normal decode
            const float* logits_0 = all_logits.data();
            result.bonus_token = argmax(logits_0, vocab_size_);
            result.has_bonus = (result.bonus_token != eos_token);
        }

        // 4. Rewind KV cache to discard unverified positions.
        //    Verify wrote exactly K entries: entry i = draft[i] at position
        //    current_pos+i. Keep only the ACCEPTED entries. The bonus token has
        //    no KV entry here — it was never fed; the caller feeds it on the
        //    next loop iteration at current_pos+accepted, which is exactly its
        //    stream position. (Counting the bonus in `keep`, as this code once
        //    did, retained the REJECTED draft[accepted]'s K/V as a silent
        //    stand-in for the bonus and shifted every later position by one.)
        int keep = accepted;
        if (keep < K) {
            // ROWS, not the rope position — rewind feeds set_cache_pos.
            const int rows_base = current_rows < 0 ? current_pos : current_rows;
            rewind(slot_id, rows_base + keep);
        }

        // 5. Build result
        result.accepted_tokens.assign(draft.begin(), draft.begin() + accepted);
        stats_.tokens_accepted += accepted;
        if (result.has_bonus) stats_.bonus_tokens++;

        return result;
    }

    // ========================================================================
    // copy_step: one forward pass per step (recipes with verify/commit)
    //
    // The caller has a token it sampled but has not fed: generated.back().
    // The draft source proposes what follows prompt ++ generated; the pass
    // runs [that token, draft...] and row i predicts the token after the first
    // i+1 of them. Each row is SAMPLED by the request's own sampler; the draft
    // token after it is accepted iff the sample equals it, and the sample is
    // emitted either way. A draft token is therefore accepted with probability
    // p(x), and a rejection is distributed as p without x — the speculative
    // sampling rule for a point-mass draft, at any temperature, with the same
    // random stream plain decode consumes. commit(keep) then settles the
    // recipe's state on the tokens fed up to the last emitted one.
    // ========================================================================
    // The scores of every fed position: whole rows, or listed ones (score_rows.h).
    using VerifyAllFunc = std::function<ScoreRows(const std::vector<int32_t>& tokens)>;
    using CommitFunc    = std::function<void(uint32_t keep)>;
    // The sampler may modify the row (it is a scratch copy).
    using SampleFunc    = std::function<int32_t(std::vector<float>& row)>;
    // The same for a listed row: scores[i] belongs to word ids[i].
    using SampleListedFunc = std::function<int32_t(std::vector<float>& scores, const std::vector<int32_t>& ids)>;
    // Takes one emitted token; false = it ends the generation (it is not fed,
    // and nothing after it is emitted).
    using EmitFunc      = std::function<bool(int32_t token)>;

    // Sampled verification (optional, temperature > 0 only). A drafter that DRAWS
    // its guesses from a spread q hands the spread along; row i is then checked
    // against the request's final distribution p instead of being sampled: the
    // guess x is kept with probability min(1, p(x)/q(x)), otherwise the token is
    // drawn from max(0, p - q), normalised; after a full accept the bonus token is
    // drawn from p. The emitted tokens are distributed as plain decode's. Copy
    // drafts carry no spread and keep the match rule above.
    struct SampledVerify {
        float temperature = 0.0f;                             // > 0 asks the source for drawn guesses
        // p for one logit row (a scratch copy). Called once per emitted token,
        // after the token before it was emitted.
        std::function<TokenDist(std::vector<float>& row)> dist;
        // The same for a listed row; needed only if verify returns such rows.
        std::function<TokenDist(std::vector<float>& scores, const std::vector<int32_t>& ids)> dist_listed;
        // Uniform [0, 1) draws from the request's own generator.
        std::function<double()> uniform;
        // Optional: each token chosen here, before it is emitted (where the
        // caller advances what sample() would have advanced).
        std::function<void(int32_t token)> accept;
    };

    // A pass that can check second options (optional, guess_tree.h): the fed tokens with the index
    // of the one each follows (-1 for the first), and the settling of the branch that was drawn:
    // the fed tokens that stay, from token 0 on. A row goes through verify and commit as ever.
    struct BranchPass {
        std::function<ScoreRows(const std::vector<int32_t>& tokens, const std::vector<int32_t>& parent)> verify;
        std::function<void(const std::vector<uint32_t>& path)> commit;
    };

    // Returns false, having touched nothing, when there is no draft: the
    // caller runs its ordinary decode step. max_draft caps the draft to what
    // the recipe's verify and the KV cache can take. `sampled` (optional) turns
    // on drawn guesses for temperature > 0; null = today's behaviour exactly.
    // `sample_listed` is needed only if verify returns listed rows.
    bool copy_step(const std::vector<int32_t>& prompt_tokens,
                   const std::vector<int32_t>& generated_tokens,
                   uint32_t max_draft,
                   const VerifyAllFunc& verify, const CommitFunc& commit,
                   const SampleFunc& sample, const EmitFunc& emit, uint32_t slot = 0,
                   const SampledVerify* sampled = nullptr, const SampleListedFunc& sample_listed = {},
                   const BranchPass* branches = nullptr)
    {
        assert(vocab_size_ > 0 && "Must set vocab_size before calling");
        if (generated_tokens.empty())
            throw std::runtime_error("copy_step: slot 'generated_tokens' expected the unfed token, actual empty");

        stats_.drafts_attempted++;
        static const std::vector<float> no_hidden;
        DraftContext ctx{prompt_tokens, generated_tokens, no_hidden, slot, 0, -1};
        const bool drawn_ok = sampled && sampled->temperature > 0.0f;
        if (drawn_ok) {
            if (!sampled->dist || !sampled->uniform)
                throw std::runtime_error("copy_step: sampled verification expected 'dist' and 'uniform', actual one empty");
            ctx.temperature = sampled->temperature;
        }
        ctx.options = branches != nullptr;
        std::vector<int32_t> draft, parent;
        std::vector<TokenDist> spread;
        if (drawn_ok || branches) {
            IDraftSource::DrawnDraft d = draft_source_->propose_drawn(ctx);
            draft = std::move(d.tokens);
            spread = std::move(d.spread);
            parent = std::move(d.parent);
            if (!parent.empty() && (!branches || !spread.empty() || parent.size() != draft.size()))
                throw std::runtime_error("copy_step: draft 'parent' expected one per token (" + std::to_string(draft.size()) +
                                         "), no spread and a pass with branches, actual " + std::to_string(parent.size()) + " entries");
            if (!spread.empty() && spread.size() != draft.size())
                throw std::runtime_error("copy_step: draft 'spread' expected one per token (" + std::to_string(draft.size()) +
                                         "), actual " + std::to_string(spread.size()));
        } else {
            draft = draft_source_->propose(ctx);
        }
        // The cap depends on memory, not on any drawn token.
        if (draft.size() > max_draft) {
            draft.resize(max_draft);
            if (!spread.empty()) spread.resize(max_draft);
            if (!parent.empty()) parent.resize(max_draft);   // a prefix of a tree is a tree
        }
        if (is_row(parent)) parent.clear();
        if (draft.empty()) {
            stats_.normal_decodes++;
            return false;
        }
        stats_.drafts_found++;
        stats_.tokens_drafted += static_cast<int64_t>(draft.size());

        std::vector<int32_t> fed;
        fed.reserve(draft.size() + 1);
        fed.push_back(generated_tokens.back());
        fed.insert(fed.end(), draft.begin(), draft.end());
        const ScoreRows rows = parent.empty() ? verify(fed) : branches->verify(fed, fed_parents(parent));
        if (rows.listed()) {
            if (rows.ids.size() != rows.values.size() || rows.ids.size() % fed.size() != 0)
                throw std::runtime_error("copy_step: listed rows expected one score per word and " + std::to_string(fed.size()) +
                                         " rows of one length, actual " + std::to_string(rows.values.size()) + " scores, " +
                                         std::to_string(rows.ids.size()) + " words");
        } else if (rows.values.size() != fed.size() * static_cast<std::size_t>(vocab_size_)) {
            throw std::runtime_error(
                "copy_step: verify logits size expected " + std::to_string(fed.size() * vocab_size_) +
                " (" + std::to_string(fed.size()) + " rows * vocab " + std::to_string(vocab_size_) +
                "), actual " + std::to_string(rows.values.size()));
        }
        const std::size_t width = rows.values.size() / fed.size();

        // Rows 0..i were fed up to the last emitted token, which was not.
        const int64_t accepted_before = stats_.tokens_accepted;
        if (!spread.empty()) {
            const uint32_t keep = walk_drawn(rows, width, draft, spread, *sampled, emit);
            note_draft(slot, draft.size(), stats_.tokens_accepted - accepted_before);
            commit(keep);
            return true;
        }
        const std::vector<uint32_t> path = walk(rows, width, 0, draft, parent, sample, sample_listed, emit);
        note_draft(slot, draft.size(), stats_.tokens_accepted - accepted_before);
        if (parent.empty()) commit(static_cast<uint32_t>(path.size()));
        else                branches->commit(path);
        return true;
    }

    // ========================================================================
    // copy_step_batch: copy_step for several decoding slots in ONE pass
    //
    // Each slot's pass rows are [its unfed token, its draft...], one after the
    // other; each slot walks its own rows with its own sampler and commits its
    // own keep. The draft lengths are chosen together (draft_value::allocate):
    // a slot may draft nothing and still advance its one token. Returns false,
    // having touched nothing, when no slot is worth a draft — the caller runs
    // its batched decode step.
    // ========================================================================
    struct BatchSlot {
        uint32_t                    slot = 0;
        const std::vector<int32_t>* prompt = nullptr;
        const std::vector<int32_t>* generated = nullptr;   // ends with the unfed token
        uint32_t                    max_draft = 0;         // 0 = never drafts
        SampleFunc                  sample;
        EmitFunc                    emit;
    };
    struct Rows {
        uint32_t             slot = 0;
        std::vector<int32_t> tokens;
        std::vector<int32_t> parent = {};   // second options, as in BranchPass; empty = a row
    };
    using VerifyBatchFunc = std::function<std::vector<float>(const std::vector<Rows>&)>;
    using CommitBatchFunc = std::function<void(const std::vector<uint32_t>& keep)>;
    // Given = the pass can check second options; settles a pass that held some: a path per slot.
    using CommitPathsFunc = std::function<void(const std::vector<std::vector<uint32_t>>& paths)>;

    // True when the draft source can choose lengths across slots.
    bool batches() const { return draft_source_->values_drafts(); }

    bool copy_step_batch(const std::vector<BatchSlot>& slots, uint32_t max_rows,
                         const VerifyBatchFunc& verify, const CommitBatchFunc& commit,
                         const draft_value::PriceList& prices = draft_value::kQwen4Prices,
                         const CommitPathsFunc& commit_paths = {})
    {
        assert(vocab_size_ > 0 && "Must set vocab_size before calling");
        if (slots.size() < 2 || slots.size() > static_cast<std::size_t>(draft_value::kMaxMultiSlots))
            throw std::runtime_error("copy_step_batch: slot 'slots' expected 2.." +
                std::to_string(draft_value::kMaxMultiSlots) + ", actual " + std::to_string(slots.size()));

        static const std::vector<float> no_hidden;
        std::vector<IDraftSource::ValuedDraft> drafts(slots.size());
        std::vector<std::vector<double>> accept(slots.size());
        std::vector<int> cap(slots.size(), 0);
        for (std::size_t s = 0; s < slots.size(); ++s) {
            const BatchSlot& b = slots[s];
            if (b.generated->empty())
                throw std::runtime_error("copy_step_batch: slot 'generated_tokens' expected the unfed token, actual empty");
            cap[s] = static_cast<int>(b.max_draft);
            if (cap[s] == 0) continue;
            DraftContext ctx{*b.prompt, *b.generated, no_hidden, b.slot, 0, -1};
            ctx.options = static_cast<bool>(commit_paths);
            drafts[s] = draft_source_->propose_valued(ctx);
            accept[s] = drafts[s].accept;
        }
        const draft_value::Allocation a = draft_value::allocate(accept, cap, static_cast<int>(max_rows), prices);
        std::size_t drafting = 0;
        for (int d : a.length) drafting += d > 0 ? 1 : 0;
        if (drafting == 0) return false;

        std::vector<Rows> fed(slots.size());
        std::size_t n_rows = 0;
        bool branched = false;
        for (std::size_t s = 0; s < slots.size(); ++s) {
            std::vector<int32_t>& d = drafts[s].tokens;
            d.resize(static_cast<std::size_t>(a.length[s]));
            fed[s].slot = slots[s].slot;
            fed[s].tokens = {slots[s].generated->back()};
            fed[s].tokens.insert(fed[s].tokens.end(), d.begin(), d.end());
            n_rows += fed[s].tokens.size();
            std::vector<int32_t>& parent = drafts[s].parent;
            if (!parent.empty()) parent.resize(d.size());
            if (is_row(parent)) parent.clear();
            if (!parent.empty()) fed[s].parent = fed_parents(parent);
            branched = branched || !parent.empty();
            stats_.drafts_attempted++;
            if (d.empty()) stats_.normal_decodes++;
            else { stats_.drafts_found++; stats_.tokens_drafted += static_cast<int64_t>(d.size()); }
        }
        const ScoreRows rows = verify(fed);
        if (rows.listed() || rows.values.size() != n_rows * static_cast<std::size_t>(vocab_size_))
            throw std::runtime_error(
                "copy_step_batch: verify logits size expected " + std::to_string(n_rows * vocab_size_) +
                " (" + std::to_string(n_rows) + " rows * vocab " + std::to_string(vocab_size_) +
                "), actual " + std::to_string(rows.values.size()) + (rows.listed() ? " listed" : ""));

        std::vector<uint32_t> keep(slots.size());
        std::vector<std::vector<uint32_t>> paths(slots.size());
        std::size_t row0 = 0;
        for (std::size_t s = 0; s < slots.size(); ++s) {
            const int64_t accepted_before = stats_.tokens_accepted;
            paths[s] = walk(rows, static_cast<std::size_t>(vocab_size_), row0, drafts[s].tokens, drafts[s].parent, slots[s].sample, {}, slots[s].emit);
            keep[s] = static_cast<uint32_t>(paths[s].size());
            note_draft(slots[s].slot, drafts[s].tokens.size(), stats_.tokens_accepted - accepted_before);
            row0 += fed[s].tokens.size();
        }
        if (branched) commit_paths(paths);
        else          commit(keep);
        batch_passes_++;
        return true;
    }

    // What the last copy_step / copy_step_batch pass did for `slot`: tokens it
    // drafted (0 = the slot's row was plain) and how many were accepted.
    struct SlotDraft { uint32_t drafted = 0, accepted = 0; };
    SlotDraft last_draft(uint32_t slot) const {
        return slot < last_draft_.size() ? last_draft_[slot] : SlotDraft{};
    }

    int64_t batch_passes() const { return batch_passes_; }

    const SpeculativeStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }

private:
    // A scratch copy of row i, given to the function for its kind.
    template <class Whole, class Listed>
    static auto read_row(const ScoreRows& rows, std::size_t width, std::size_t i, std::vector<float>& row,
                         std::vector<int32_t>& ids, const Whole& whole, const Listed& listed) -> decltype(whole(row)) {
        const auto at = static_cast<std::ptrdiff_t>(i * width);
        row.assign(rows.values.begin() + at, rows.values.begin() + at + static_cast<std::ptrdiff_t>(width));
        if (!rows.listed()) return whole(row);
        if (!listed)
            throw std::runtime_error("speculative: listed rows expected a function that reads them, actual none");
        ids.assign(rows.ids.begin() + at, rows.ids.begin() + at + static_cast<std::ptrdiff_t>(width));
        return listed(row, ids);
    }

    // What each fed token follows: the fed tokens are the pending one and the draft.
    static std::vector<int32_t> fed_parents(const std::vector<int32_t>& parent) {
        std::vector<int32_t> out{-1};
        for (int32_t p : parent) out.push_back(p + 1);
        return out;
    }

    // One slot's verified rows, from row0: sample row i, emit, go on while the
    // sample is a token the draft has behind row i (`parent` empty: a row, its
    // next token). Returns the rows to keep, those fed up to the last emitted
    // token, which was not: 0, 1, 2, .. of a row, one branch of a tree.
    std::vector<uint32_t> walk(const ScoreRows& rows, std::size_t width, std::size_t row0, const std::vector<int32_t>& draft,
                               const std::vector<int32_t>& parent, const SampleFunc& sample, const SampleListedFunc& sample_listed,
                               const EmitFunc& emit) {
        std::vector<float>    row;
        std::vector<int32_t>  ids;
        std::vector<uint32_t> path{0};
        for (;;) {
            const std::size_t i = path.back();   // the draft token j sits in row j + 1
            const int32_t t = read_row(rows, width, row0 + i, row, ids, sample, sample_listed);
            std::size_t next = i;
            while (next < draft.size() && !(draft[next] == t && (parent.empty() || parent[next] == static_cast<int32_t>(i) - 1)))
                next = parent.empty() ? draft.size() : next + 1;
            const bool hit = next < draft.size();
            const bool more = emit(t);
            if (hit) stats_.tokens_accepted++;
            if (!hit) stats_.bonus_tokens++;
            if (!hit || !more) break;
            path.push_back(static_cast<uint32_t>(next) + 1);
        }
        return path;
    }

    // walk() for a drawn draft: each row is checked against p, not sampled.
    uint32_t walk_drawn(const ScoreRows& rows, std::size_t width, const std::vector<int32_t>& draft,
                        const std::vector<TokenDist>& spread, const SampledVerify& sv, const EmitFunc& emit) {
        std::vector<float>   row;
        std::vector<int32_t> ids;
        std::size_t i = 0;
        for (;; ++i) {
            const TokenDist p = read_row(rows, width, i, row, ids, sv.dist, sv.dist_listed);
            int32_t t;
            bool hit = false;
            if (i < draft.size()) {
                const GuessVerdict v = verify_drawn_guess(p, spread[i], draft[i], sv.uniform);
                t = v.token;
                hit = v.kept;
            } else {
                t = dist_draw(p, sv.uniform());
            }
            if (sv.accept) sv.accept(t);
            const bool more = emit(t);
            if (hit) stats_.tokens_accepted++;
            if (!hit) stats_.bonus_tokens++;
            if (!hit || !more) break;
        }
        return static_cast<uint32_t>(i + 1);
    }

    void note_draft(uint32_t slot, std::size_t drafted, int64_t accepted) {
        if (slot >= last_draft_.size()) last_draft_.resize(slot + 1);
        last_draft_[slot] = {static_cast<uint32_t>(drafted), static_cast<uint32_t>(accepted)};
    }

    std::vector<SlotDraft> last_draft_;
    int64_t batch_passes_ = 0;

    static int argmax(const float* data, int size) {
        int best = 0;
        float best_val = data[0];
        for (int i = 1; i < size; ++i) {
            if (data[i] > best_val) {
                best_val = data[i];
                best = i;
            }
        }
        return best;
    }

    std::unique_ptr<IDraftSource> draft_source_;
    int vocab_size_ = 0;
    SpeculativeStats stats_;
};

} // namespace qinf