#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "engine/model.h"
#include "../state/kv_cache_simple.h"
#include "../graph_inputs/graph_input.h"
#include "../layers/expert_banks.h"
#include "../engine/graph_compute.h"
#include "graph_arena.h"
#include "decode_policy.h"
#include "decode_shape_key.h"
#include "ggml-backend.h"

struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;
class CheckpointedState;  // state/checkpointed_state.h
class DeltaNetState;  // L2 snapshot reach-through (OverwriteRecurrent lane)

// forward_pass_base.h — the base every model recipe derives from.
//
// Responsibility: own the per-forward-pass ggml context and buffer, provide the
//   graph-building scaffolding every recipe shares (embedding lookup, output
//   head, the Seam B image splice), and declare the interface the engine drives
//   a recipe through. Recipes own their own state (KV cache, recurrent state)
//   and their own layer composition; this class owns neither.
// Public surface, in four groups:
//   (1) the recipe interface — build_prefill_graph / build_decoding_graph /
//       advance_cache / clear_slot / set_cache_pos / clone_slot, plus the
//       run_prefill and feed_tokens drivers built on them;
//   (2) per-slot rope coordinate (get_rope_pos) — NOT the KV row count; an
//       M-RoPE image span consumes nx*ny rows while advancing position by
//       max(nx, ny), so the two diverge and every decode site wants the former;
//   (3) opt-in, default-off output seams — hidden state (MTP, plan-mtp-decode.md
//       §5 D3), attention rows (the lens tap, plan-qemmi-lens.md P1/A1), sparse
//       LM head ids, and the L2 snapshot reach-through;
//   (4) decode-path policy the engine sets — KV write mode (baked-offset cpy vs
//       value-driven set_rows) and n_kv bucketing, which move together and only
//       under --persistent-graph.
// Invariants:
//   - The opt-in seams are byte-inert when disarmed: an empty tap set marks no
//     node, output_hidden_ adds no graph output. Gated by
//     tests/unit/test_forward_pass_base.cpp (TapOffByteIdentical).
//   - graph_inputs_ must be cleared BEFORE build_image_substitution, never
//     after — clearing after discards the ImageEmbeddingsInput that uploads the
//     encoder output while leaving the splice in place, so the image span
//     carries stale buffer contents and the model describes noise. That was the
//     qwen36 vision bug; set_prefill_inputs now refuses it fail-loud
//     (GraphInputSet::has_slot).
//   - Architecture direction: this is a shared base class, and the blueprint
//     wants composition over inheritance — a known eventual deletion target
//     (architecture.md §12).
// Unit test: tests/unit/test_forward_pass_base.cpp
class ForwardPassBase {
public:
    ForwardPassBase(const Model& model, const ModelMetadata* metadata);
    virtual ~ForwardPassBase();

    // want_logits=false prunes the LM head (the single per-recipe head-guard
    // site) so the graph advances state only — see feed_tokens and
    // docs/plan-feed-tokens.md. State-write roots are independent graph roots;
    // pruning the head leaves them intact.
    virtual ggml_cgraph* build_prefill_graph(const std::vector<int32_t>& tokens, int pos, uint32_t slot_idx = 0, bool want_logits = true) = 0;
    virtual void advance_cache(uint32_t n_tokens, uint32_t slot_idx) = 0;
    virtual void clear_slot(uint32_t slot_idx) = 0;
    virtual void set_cache_pos(uint32_t pos, uint32_t slot_idx) = 0;
    virtual uint32_t get_cache_pos(uint32_t slot_idx) const = 0;

    virtual void clone_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens) = 0;
    virtual ggml_cgraph* build_decoding_graph(
        const std::vector<int32_t>& tokens,
        const std::vector<uint32_t>& slots,
        const std::vector<int32_t>& positions) = 0;

    // Encapsulates the full prefill pipeline: build → alloc → set → compute → advance.
    // Returns output logits.
    virtual std::vector<float> run_prefill(
        const std::vector<int32_t>& tokens,
        int pos, uint32_t slot_idx,
        ggml_backend_sched_t scheduler) {
        return run_prefill(tokens, pos, slot_idx, scheduler, nullptr);
    }

    // Same pipeline, additionally capturing the D3 "hidden_out" output (all
    // positions) when the caller wants it. hidden_out non-null requires
    // set_output_hidden(true) before the call — get_output_hidden fails loud
    // otherwise. The MTP drafting loop is the consumer.
    std::vector<float> run_prefill(
        const std::vector<int32_t>& tokens,
        int pos, uint32_t slot_idx,
        ggml_backend_sched_t scheduler,
        std::vector<float>* hidden_out) {
        // Chunked prefill (E2, 2026-12-05): a prompt longer than one chunk runs
        // as head-less feed_tokens chunks, then the last chunk with the head, so
        // per-graph buffers stay bounded at long context. Prompts that fit one
        // chunk take the unchanged single-graph path (byte-identical). Recipes
        // opt in (supports_chunked_prefill) once gated: a chunk boundary inside
        // an armed image span would split it. Not with hidden_out/routing
        // capture, all-position logits or armed attention taps, which want
        // every position from one graph.
        const size_t width = prefill_chunk();
        if (supports_chunked_prefill() && tokens.size() > width &&
            hidden_out == nullptr && routing_capture_ == nullptr &&
            policy_.slice_prefill_head && policy_.attention_taps.empty()) {
            size_t off = 0;
            for (; tokens.size() - off > width; off += width) {
                const std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + off + width);
                announce_next_chunk(chunk_after(tokens, off, width), slot_idx, pos + static_cast<int>(off + width));
                feed_tokens(chunk, slot_idx, scheduler, pos + static_cast<int>(off));
            }
            const std::vector<int32_t> last(tokens.begin() + off, tokens.end());
            return run_prefill(last, pos + static_cast<int>(off), slot_idx, scheduler, nullptr);
        }
        ggml_backend_sched_reset(scheduler);
        ggml_cgraph* gf = build_prefill_graph(tokens, pos, slot_idx);
        if (routing_capture_) mark_moe_routing(gf);   // before alloc, like the taps
        alloc_readback_graph(scheduler, gf);           // plain alloc unless capture marked
        set_prefill_inputs(gf, tokens, pos);
        qinf::engine::require_compute_success(
            ggml_backend_sched_graph_compute(scheduler, gf), "run_prefill");
        if (routing_capture_) read_moe_routing(gf, *routing_capture_, pos);
        advance_cache(tokens.size(), slot_idx);
        if (hidden_out) *hidden_out = get_output_hidden(gf);
        return get_output_logits(gf);
    }

    // ── feed_tokens ──────────────────────────────────────────────
    // Advance this slot's model state — attention KV-append AND recurrent
    // overwrite — over a span of already-known tokens WITHOUT building the
    // LM head or producing logits. The inverse of run_prefill-with-logits:
    // consume tokens to condition future predictions; predict nothing.
    // State mutation, no return value.
    //
    // Contract: token-stable across span vs. sequential decode — the sampled
    // token never flips, low FP bits may differ. See plan-feed-tokens.md.
    //
    // Standalone at the API; thin parameterization underneath: the internal
    // impl is the existing prefill builder with want_logits=false (exactly
    // one head-guard site per recipe). NOT a forked KV/recurrent write.
    // `pos_override` (P4): the rope position this batch starts at. Default -1
    // keeps the historical behaviour of deriving it from the KV row count.
    //
    // Those two were always the same number until M-RoPE: an image span
    // occupies nx·ny KV rows but advances the position by only max(nx, ny), so
    // after an image the cache length and the rope coordinate DIVERGE and
    // get_cache_pos is no longer a valid position source. Callers that prefill
    // across an image must pass the position they are tracking.
    // ── Per-slot rope coordinate ─────────────────────────────────────────────
    //
    // The KV row count and the rope position were the same number until M-RoPE.
    // An image span occupies nx·ny rows but advances the position by only
    // max(nx, ny), so from the first image onward `get_cache_pos()` answers
    // "how many rows" and NOT "what position comes next". Anything feeding a
    // rotation angle must ask here instead.
    //
    // Stored as a per-slot ROW-MINUS-POSITION DELTA rather than an absolute
    // counter, because the delta is self-maintaining: every ordinary token
    // advances rows and positions by exactly one, so only an image span ever
    // changes it. Absent/zero delta ⇒ get_rope_pos() == get_cache_pos(), which
    // is every recipe and every text path — byte-identical, no new bookkeeping.
    //
    // KNOWN LIMIT: a slot truncated back *into* or *before* an image span keeps
    // the stale delta. Snapshots carry the coordinate (the RPOS section,
    // session/slot_snapshot.cpp, 2026-10-01 — docs/plan-image-verdict.md §4);
    // the prefix caches still refuse M-RoPE image turns at setup.
    int32_t get_rope_pos(uint32_t slot) const {
        const int32_t rows = static_cast<int32_t>(get_cache_pos(slot));
        const RopeDivergence* rec = live_rope_record(slot);
        return rec ? rows - rec->delta : rows;
    }

    // Record that a span just written to `slot` occupied `n_rows` KV rows while
    // advancing the sequence position by only `n_pos`. Called by the multimodal
    // orchestrator, the only place that knows the two differ.
    void note_span_rows_vs_positions(uint32_t slot, uint32_t n_rows,
                                     uint32_t n_pos) {
        if (n_pos > n_rows)
            throw std::runtime_error(
                "note_span_rows_vs_positions: slot 'n_pos': expected <= n_rows ("
                + std::to_string(n_rows) + "), got: " + std::to_string(n_pos));
        if (n_rows == n_pos) return;  // scalar-position recipe: nothing to track
        // Drop a record the slot has already outlived BEFORE accumulating onto
        // it. The writer must apply the same staleness test as the readers: a
        // server slot is cleared between image requests, so without this the
        // second image's delta lands on top of the first image's and every
        // decode position after it is ~n_rows too low — coherent request #1,
        // token soup from request #2 on. `+=` is still right within one live
        // history (a future multi-image turn accumulates span by span).
        RopeDivergence& rec = mutable_rope_record(slot);
        rec.delta += static_cast<int32_t>(n_rows) - static_cast<int32_t>(n_pos);
        rec.rows_after = static_cast<int32_t>(get_cache_pos(slot)) +
                         static_cast<int32_t>(n_rows);
    }

    // True when this slot's rows and rope positions have diverged — i.e. it has
    // hosted an image span. capture_slot asks, to append the RPOS section that
    // carries the rope coordinate (session/slot_snapshot.cpp); the image-prefix
    // caches refuse M-RoPE recipes at setup (they place the question by rows).
    bool has_rope_divergence(uint32_t slot) const {
        return live_rope_record(slot) != nullptr;
    }

    // Drop a slot's divergence record explicitly. get_rope_pos also self-heals
    // (see above), so this is belt-and-braces for callers that clear a slot.
    void reset_rope_pos(uint32_t slot) { rope_row_delta_.erase(slot); }

    // The slot's live divergence record, for the snapshot's RPOS section
    // (session/slot_snapshot.cpp — the one consumer). False when the slot has
    // not diverged, i.e. every text slot and every Gemma image slot.
    bool rope_record(uint32_t slot, int32_t& delta, int32_t& rows_after) const {
        const RopeDivergence* rec = live_rope_record(slot);
        if (!rec) return false;
        delta = rec->delta;
        rows_after = rec->rows_after;
        return true;
    }

    // Re-install a record on restore, AFTER the slot's rows are back: a record
    // past the slot's row count would be stale on its first read, and a
    // non-positive delta is not a divergence. Fail-loud on either.
    void set_rope_record(uint32_t slot, int32_t delta, int32_t rows_after) {
        if (delta <= 0)
            throw std::runtime_error(
                "set_rope_record: slot '" + std::to_string(slot) +
                "' delta: expected > 0, got: " + std::to_string(delta));
        const int32_t rows = static_cast<int32_t>(get_cache_pos(slot));
        if (rows_after > rows || rows_after < delta)
            throw std::runtime_error(
                "set_rope_record: slot '" + std::to_string(slot) +
                "' rows_after: expected within [delta=" + std::to_string(delta) +
                ", rows=" + std::to_string(rows) + "], got: " + std::to_string(rows_after));
        rope_row_delta_[slot] = RopeDivergence{delta, rows_after};
    }

    void feed_tokens(const std::vector<int32_t>& tokens, uint32_t slot,
                     ggml_backend_sched_t scheduler, int pos_override = -1) {
        if (!feed_tokens_supported())
            throw std::runtime_error(
                "feed_tokens: feed_tokens_supported expected=true "
                "actual=false — this recipe has no want_logits=false head "
                "guard yet. docs/plan-feed-tokens.md is phased (qwen36 "
                "first); refusing rather than silently building the head.");

        const int pos = pos_override >= 0
            ? pos_override
            : static_cast<int>(get_cache_pos(slot));

        // Chunked like run_prefill (E2), same opt-in and chunk size, so a long
        // head-less span — the --chat-prefix-cache prompt before its checkpoint
        // (P5) — keeps per-graph buffers bounded too. run_prefill's own chunks
        // are exactly prefill_chunk() long and so never re-enter this branch.
        const size_t width = prefill_chunk();
        if (supports_chunked_prefill() && tokens.size() > width &&
            routing_capture_ == nullptr) {
            for (size_t off = 0; off < tokens.size(); off += width) {
                const size_t end = std::min(tokens.size(), off + width);
                const std::vector<int32_t> chunk(tokens.begin() + off, tokens.begin() + end);
                if (end < tokens.size())
                    announce_next_chunk(chunk_after(tokens, off, width), slot, pos + static_cast<int>(end));
                feed_tokens(chunk, slot, scheduler, pos + static_cast<int>(off));
            }
            return;
        }

        ggml_backend_sched_reset(scheduler);
        ggml_cgraph* gf =
            build_prefill_graph(tokens, pos, slot, /*want_logits=*/false);
        if (routing_capture_) mark_moe_routing(gf);
        alloc_readback_graph(scheduler, gf);           // plain alloc unless capture marked
        set_prefill_inputs(gf, tokens, pos);
        qinf::engine::require_compute_success(
            ggml_backend_sched_graph_compute(scheduler, gf), "feed_tokens");
        if (routing_capture_) read_moe_routing(gf, *routing_capture_, pos);
        advance_cache(static_cast<uint32_t>(tokens.size()), slot);
        // No get_output_logits: head-less by contract.
    }

    // Chunked prefill opt-in (see run_prefill). Requires feed_tokens.
    static constexpr size_t kPrefillChunk = 2048;
    // The chunk width of THIS pass, in tokens: > 0, and the same from the first prompt on.
    // A recipe answers with another width where a chunk has a price that does not depend on
    // its length (Qwen4 with streamed experts). Everything that splits, plans or reserves a
    // prefill asks here; kPrefillChunk is only the usual answer.
    virtual size_t prefill_chunk() const { return kPrefillChunk; }
    // The chunk after the one of `width` tokens that starts at `off` (the last one may be shorter).
    static std::vector<int32_t> chunk_after(const std::vector<int32_t>& tokens, size_t off, size_t width) {
        const size_t begin = std::min(tokens.size(), off + width);
        const size_t end   = std::min(tokens.size(), begin + width);
        return {tokens.begin() + static_cast<std::ptrdiff_t>(begin), tokens.begin() + static_cast<std::ptrdiff_t>(end)};
    }
    virtual bool supports_chunked_prefill() const { return false; }

    // The chunk width feed_tokens / run_prefill would use for a long span right
    // now (0 = they run one graph). The server's interleaved prefill runs those
    // chunks one per scheduler turn, so it must split exactly where the engine
    // would (server/prefill_plan.h): same conditions as the two chunk branches.
    size_t feed_chunk_size() const {
        return supports_chunked_prefill() && routing_capture_ == nullptr ? prefill_chunk() : 0;
    }
    size_t head_chunk_size() const {
        return feed_chunk_size() > 0 && policy_.slice_prefill_head && policy_.attention_taps.empty()
            ? prefill_chunk() : 0;
    }

    // ── Room per slot ───────────────────────────────────────────────────────
    // A recipe may hold less memory for a slot than its context ceiling and give it
    // more as it fills. grow_slots_by(step) switches that on, in steps of `step`
    // rows: after everything is reserved, before the first token. False = this recipe
    // (or a context of one step) keeps all rows from the start; only Qwen4 grows.
    // make_room(slot, rows): `slot` is about to hold `rows` rows in all. A recipe's own
    // passes ask for what they write; a caller that knows the whole prompt asks for it
    // at once, so that its rows move only once. Throws, with nothing changed, when the
    // machine has not got the memory.
    virtual bool grow_slots_by(uint32_t /*step*/) { return false; }
    virtual void make_room(uint32_t /*slot*/, uint32_t /*rows*/) {}

    // A hint, given right before the feed_tokens / run_prefill call that reads the
    // tokens in front of them: `tokens`, starting at position `pos`, are what `slot`
    // reads after that call. A recipe may use the time that call spends on the GPU
    // to get ready for them (Qwen4 pages in their n-gram table rows). It must never
    // change a result, and nothing may rely on it: a prompt can be cancelled, and
    // other slots may step in between. Given by the chunk loops above and by the
    // server's chunk-by-chunk prefill. Default: nothing to prepare.
    virtual void announce_next_chunk(const std::vector<int32_t>& /*tokens*/, uint32_t /*slot*/, int /*pos*/) {}

    // True only for recipes whose build_prefill_graph honors want_logits=false
    // with exactly one head-guard site. Phased per docs/plan-feed-tokens.md
    // (qwen36 first). Default false so feed_tokens fails loud for recipes
    // that have not implemented the guard, rather than silently building the
    // head (wasteful) or shipping an unverified state-advance path.
    virtual bool feed_tokens_supported() const { return false; }

    // ── Copy speculation: verify, then commit what was accepted ─────────────
    // verify_tokens runs tokens of one slot in one pass and returns the logits
    // of EVERY position ([n·vocab]), leaving the recurrent state as it was;
    // the KV position moves by n. commit_verified(keep) then makes the slot's
    // state that of having fed only the first `keep` of them (1..n). Exactly
    // one commit per verify, before any other pass on the slot (fail-loud).
    // Family-neutral: a pure-attention recipe commits by moving the KV position
    // (Muse Glimmer), a hybrid settles its recurrent state too (Qwen4).
    virtual bool supports_copy_speculation() const { return false; }
    // The largest n verify_tokens takes.
    virtual uint32_t max_verify_tokens() const { return 0; }
    virtual std::vector<float> verify_tokens(const std::vector<int32_t>& /*tokens*/, uint32_t /*slot*/,
                                             ggml_backend_sched_t /*scheduler*/) {
        throw std::runtime_error(
            "verify_tokens: supports_copy_speculation expected=true actual=false");
    }
    virtual void commit_verified(uint32_t /*keep*/, uint32_t /*slot*/,
                                 ggml_backend_sched_t /*scheduler*/) {
        throw std::runtime_error(
            "commit_verified: supports_copy_speculation expected=true actual=false");
    }

    // The same, for several slots in ONE pass (distinct slots, at most
    // max_verify_slots(), at most max_verify_tokens() rows IN TOTAL — above
    // that the backend's kernels change and results stop being token-stable).
    // verify_batch returns every row's logits, in request order. commit_batch
    // takes one keep per request, in the same order; a request of one token
    // cannot be rejected and is settled by the pass itself (keep 1).
    struct VerifyRequest {
        uint32_t             slot = 0;
        std::vector<int32_t> tokens;
        // Guesses with second options, only where can_verify_branches(slot): tokens[i] follows
        // tokens[parent[i]], parent[i] < i, and parent[0] is -1. Empty = a row, each follows the one
        // before. Row i of the scores then predicts what follows tokens[i] in its own branch.
        std::vector<int32_t> parent = {};
    };
    virtual uint32_t max_verify_slots() const { return 1; }
    // Allocate what a verify pass needs, now instead of at the first one (so a memory check at
    // start counts it). Default: nothing to allocate.
    virtual void reserve_verify_staging() {}
    // Graphs of verify passes a recipe keeps and runs again (Qwen4: models/kept_graphs),
    // for the front end's log lines. All zero = none kept.
    struct KeptVerifyStats { uint32_t kept = 0; uint64_t hits = 0, misses = 0; size_t bytes = 0; };
    virtual KeptVerifyStats kept_verify_stats() const { return {}; }
    virtual std::vector<float> verify_batch(const std::vector<VerifyRequest>& /*requests*/,
                                            ggml_backend_sched_t /*scheduler*/) {
        throw std::runtime_error("verify_batch: max_verify_slots expected > 1, actual 1");
    }
    virtual void commit_batch(const std::vector<uint32_t>& /*keep*/, ggml_backend_sched_t /*scheduler*/) {
        throw std::runtime_error("commit_batch: max_verify_slots expected > 1, actual 1");
    }
    // Can a check of `slot` hold alternatives now (VerifyRequest::parent)? It is then settled with
    // commit_paths: per request the tokens that stay, from token 0 down one branch.
    virtual bool can_verify_branches(uint32_t /*slot*/) const { return false; }
    virtual void commit_paths(const std::vector<std::vector<uint32_t>>& /*paths*/, ggml_backend_sched_t /*scheduler*/) {
        throw std::runtime_error("commit_paths: can_verify_branches expected true, actual false");
    }

    // ── L2 session snapshot reach-through ────────────────────────────────────
    // Accessors (not logic) exposing the per-sequence state an L2 snapshot
    // serializes: the AppendKV cache and the OverwriteRecurrent state. A recipe
    // returns its own member, or nullptr if it has none (e.g. pure-attention
    // recipes have no recurrent state). The L2 manifest borrows these to build a
    // KvCacheSection / DeltaNetStateSection. Default nullptr so a recipe without
    // a snapshot accessor is treated fail-loud (no silent empty section) by the
    // caller rather than silently snapshotting nothing.
    virtual simple_kv_cache* snapshot_kv_cache() { return nullptr; }
    virtual DeltaNetState*   snapshot_recurrent() { return nullptr; }

    // Multi-cache reach-through: the ordered list of AppendKV caches an L2
    // snapshot serializes. Single-cache recipes (Qwen35, Gemma3) inherit this
    // default, which wraps snapshot_kv_cache(). Recipes with more than one
    // physical KV cache (Gemma4 — disjoint sliding + global caches) OVERRIDE it
    // to return all of them IN A FIXED ORDER; the manifest adds one
    // KvCacheSection per cache, matched positionally on restore. The order MUST
    // be identical between capture and restore. Empty when the recipe has no L2
    // support. This is the load-bearing generalization that lets Gemma4's dual
    // cache host L2/V2 without bending the single-cache recipes.
    virtual std::vector<simple_kv_cache*> snapshot_kv_caches() {
        simple_kv_cache* one = snapshot_kv_cache();
        if (one) return {one};
        return {};
    }

    // Every recurrent (overwrite-semantics) state the recipe keeps, for a
    // caller that checkpoints and restores a slot AS A WHOLE — the
    // --chat-prefix-cache prompt-end rewind (P5, 2026-12-06): checkpoint each
    // state after a prompt's prefill, later restore them all and set_cache_pos
    // back to the prompt end. The KV side needs no copy: append-semantics rows
    // past the cut are simply rewritten. Default wraps snapshot_recurrent();
    // recipes with more than one state override (Qwen4: DeltaNet + the n-gram
    // conv history). Empty = a KV-only recipe (every Gemma), whose rewind is
    // set_cache_pos alone.
    // Restore what a slot remembers of its token ids, for rows written from
    // outside (the conversation store): `tokens` are the ids of KV rows
    // [first_row, first_row + tokens.size()). No-op for a recipe whose graph
    // inputs depend on no earlier ids (every recipe but Qwen4, whose n-gram
    // hash reads the previous ones).
    virtual void restore_token_history(uint32_t /*slot*/, uint32_t /*first_row*/,
                                       const std::vector<int32_t>& /*tokens*/) {}

    virtual std::vector<DeltaNetState*> recurrent_states() {
        DeltaNetState* one = snapshot_recurrent();
        if (one) return {one};
        return {};
    }

    // Everything of a slot that a rewind needs a saved copy of: the recurrent
    // states, and rows a recipe gives up as it goes (Muse Glimmer's window
    // layers). What the server checkpoints, forks and rewinds by.
    virtual std::vector<CheckpointedState*> checkpointed_states();
    // True: a slot restored from the conversation store (row_stores, and what the
    // checkpointed states add) is the slot that was saved, and a test holds it to that.
    virtual bool supports_conversation_store() const { return false; }
    // The rows of a slot the conversation store saves, in a fixed order.
    virtual std::vector<KvRowStore*> row_stores() {
        std::vector<KvRowStore*> out;
        for (simple_kv_cache* c : snapshot_kv_caches()) out.push_back(c);
        return out;
    }

    // Typed inputs the most-recently-built graph owns. Populated by the
    // recipe's build_*_graph; consumed by run_prefill / decode_step via
    // StepContext.
    GraphInputSet& graph_inputs() { return graph_inputs_; }

    // Populate the current prefill graph's typed inputs (contiguous
    // positions: row r -> pos + r). sparse_decode_ids_ is consumed on use
    // (clear mirrors the former upload_sparse_indices semantics).
    void set_prefill_inputs(ggml_cgraph* gf,
        const std::vector<int32_t>& tokens, int pos) {
        // build_image_substitution registers the ImageEmbeddingsInput that
        // uploads the encoder output into the "image_embeddings" slot. A recipe
        // that calls graph_inputs_.clear() AFTER the splice silently discards
        // it: the graph still has the tensor and the splice still overwrites the
        // residual stream with it, but nothing ever fills it, so the image span
        // carries whatever the buffer held. The model then reads noise and says
        // so confidently, with no error anywhere in the engine.
        //
        // That was the qwen36 P4 bug (docs/plan-qwen35-vision-impl.md §9) and it
        // survived weeks of investigation precisely because every component was
        // correct in isolation. Refuse it instead.
        if (image_spliced_ && !graph_inputs_.has_slot("image_embeddings"))
            throw std::runtime_error(
                "set_prefill_inputs: slot 'image_embeddings': expected the "
                "ImageEmbeddingsInput registered by build_image_substitution to "
                "still be present at set_input time, got: absent (the recipe "
                "called graph_inputs_.clear() AFTER the image splice; clear "
                "before it)");
        image_spliced_ = false;

        StepContext step;
        step.gf         = gf;
        step.tokens     = &tokens;
        step.pos        = pos;
        step.img_grid_w = mrope_img_grid_w_;
        step.kv_base    = mrope_kv_base_;
        step.sparse_ids = sparse_decode_ids_.empty()
            ? nullptr : &sparse_decode_ids_;
        graph_inputs_.set_input(step);
        // Bind the trace to the tokens it is being captured over. Here rather
        // than at the call sites because a trace replayed onto DIFFERENT tokens
        // pins one token's experts onto another, and the only defence is a
        // binding no caller can forget to make.
        if (routing_capture_) routing_capture_->note_tokens((size_t)pos, tokens);
        sparse_decode_ids_.clear();
        mrope_img_grid_w_ = 0;  // consume-on-use, like sparse_decode_ids_
        mrope_kv_base_    = -1;
    }

    // Populate the current decode graph's typed inputs for a batched step.
    void set_decode_inputs(ggml_cgraph* gf,
        const std::vector<int32_t>& tokens,
        const std::vector<uint32_t>& slots,
        const std::vector<int32_t>& positions) {
        StepContext step;
        step.gf         = gf;
        step.tokens     = &tokens;
        step.positions  = &positions;
        step.slots      = &slots;
        step.sparse_ids = sparse_decode_ids_.empty()
            ? nullptr : &sparse_decode_ids_;
        // The mask indexes KV ROWS; after an M-RoPE image a slot holds more rows
        // than positions (get_rope_pos). Each row's KV row is its position plus
        // its slot's delta. No diverged slot in the batch ⇒ no vector ⇒ the
        // mask is exactly what it was (every text path, every Gemma path).
        std::vector<int64_t> kv_rows;
        for (size_t r = 0; r < positions.size(); ++r) {
            if (r >= slots.size())
                throw std::runtime_error(
                    "set_decode_inputs: slot 'slots': expected one per row (" +
                    std::to_string(positions.size()) + "), got: " +
                    std::to_string(slots.size()));
            const RopeDivergence* rec = live_rope_record(slots[r]);
            if (rec == nullptr) continue;
            if (kv_rows.empty())
                kv_rows.assign(positions.begin(), positions.end());
            kv_rows[r] = static_cast<int64_t>(positions[r]) + rec->delta;
        }
        if (!kv_rows.empty()) step.kv_rows = &kv_rows;
        graph_inputs_.set_input(step);
        if (routing_capture_ && !positions.empty())
            routing_capture_->note_tokens((size_t)positions[0], tokens);
        sparse_decode_ids_.clear();
    }

    // --- Output extraction (shared by all architectures) ---
    std::vector<float> get_output_logits(ggml_cgraph* gf);
    std::vector<float> get_output_logits_for_slot(ggml_cgraph* gf, uint32_t slot_index);

    // ── D3: opt-in hidden-state output (docs/plan-mtp-decode.md §5 D3) ────────
    // When on, the recipe marks the pre-final-norm residual tip (all positions)
    // as a graph output named "hidden_out" — the input the MTP head conditions
    // on. Default OFF ⇒ the graph is node-for-node what it is today (marking an
    // existing node as an output adds no compute), so the MTP-off byte-identity
    // gate holds. Turned on only when the active draft source
    // needs_hidden_state(). A no-op on recipes that don't read it (Gemma), so
    // their byte gate is unaffected. Honoured by qwen36's prefill AND decode
    // graphs (the Phase-3 "prefill + batched decode" scope decision).
    // True when the caller reads values from inside the graph: hidden state,
    // attention taps or an MoE routing capture. A recipe then builds the plain
    // ops, not the fused ones, so every intermediate tensor exists. (Qwen4 asks
    // a narrower question: a tap's table does not come from its plain ops.)
    bool reads_intermediates() const {
        return policy_.output_hidden || !policy_.attention_taps.empty() || routing_capture_ != nullptr;
    }
    void set_output_hidden(bool on) { policy_.output_hidden = on; }
    bool output_hidden() const { return policy_.output_hidden; }
    std::vector<float> get_output_hidden(ggml_cgraph* gf);

    // ── Lens tap: opt-in attention-row output (docs/plan-qemmi-lens.md P1/A1) ─
    // The Qemmi-Lens trust layer reads each tapped attention layer's
    // post-softmax row `kq_soft.<il>` (the distribution over KV positions for
    // the query token). Those tensors are already NAMED by layers/attention.cpp
    // on every recipe (but Qwen4, which adds the table for an armed layer of a
    // prompt pass: layers/qsa), so this seam is recipe-agnostic (Gemma hosts it inert)
    // and requires zero layer/recipe edits — the same "mark an existing node as
    // an output" trick as D3 set_output_hidden above. Default (empty layer set)
    // ⇒ nothing is marked ⇒ the graph is node-for-node what it is today, so the
    // tap-off byte-identity gate holds.
    //
    // Usage mirrors the QDOCS probe sequence, caller-driven so no recipe method
    // changes: build_decoding_graph(...) → mark_attention_taps(gf) →
    // alloc_readback_graph(sched, gf) → set_decode_inputs → compute →
    // get_attention_taps(gf). Marking must happen after build and before graph
    // alloc (galloc would otherwise reuse the buffer), and the alloc must be
    // alloc_readback_graph (see there). Single query token per call (decode); the
    // row is [n_kv, n_head].
    //
    // ── Prefill shape (teacher-forced verification, plan-lens-server-shape.md
    //    §3.4) ─────────────────────────────────────────────────────────────
    // The SAME tensor at PREFILL covers every query position the graph
    // processed in one pass: ggml ne = [n_kv, n_q, n_head] (n_q == 1 collapses
    // to exactly today's decode shape/layout, byte-for-byte). get_attention_taps
    // reads whatever n_q the tensor actually has — no separate method, no
    // recipe change, since the tap tensor is named identically either way. A
    // caller reading a prefill tap must know the memory order: ggml's ne[0] is
    // fastest-varying, so `rows` is flat index kv + n_kv*(q + n_q*head), i.e.
    // row-major [head][q][kv] — NOT [q][head][kv]. Slicing out one query row's
    // decode-shaped [head][kv] block is therefore a strided read (server_lens.cpp
    // does this; see its slice_prefill_tap_row).
    struct AttentionTap {
        int layer;                 // attention layer index (il), as requested
        int n_kv;                  // KV positions in the row (= tensor ne[0])
        int n_head;                // head BLOCKS in `rows`: every head (= tensor
                                   // ne[2]) on a full tap, heads.size() on a
                                   // head-selected one
        int n_q = 1;                // query rows this tap covers (= tensor ne[1]);
                                     // 1 at decode (today's shape, unchanged), >1 at
                                     // a tapped prefill block (verify).
        std::vector<float> rows;   // flat kv + n_kv*(q + n_q*block); n_q==1 is
                                    // exactly today's row-major [n_head][n_kv]
        // heads[b] = the model head whose rows sit in block b. The identity
        // 0..n_head-1 on a full tap, so indexing a full tap by head is unchanged.
        std::vector<int> heads;
        // Block holding model head `h`, or -1 when this tap did not keep it.
        int block_of(int h) const {
            for (size_t b = 0; b < heads.size(); ++b) if (heads[b] == h) return (int)b;
            return -1;
        }
    };
    // Arm the tap on `layers`. `heads` empty (default) = every head, today's
    // tap; non-empty = copy out only those heads of each layer, in that order.
    // ONE call sets both, so a caller that arms taps without naming heads resets
    // the list instead of inheriting the previous caller's selection.
    void set_attention_taps(std::vector<int> layers, std::vector<int> heads = {}) {
        policy_.attention_taps = std::move(layers);
        policy_.attention_tap_heads = std::move(heads);
    }
    const std::vector<int>& attention_taps() const { return policy_.attention_taps; }
    const std::vector<int>& attention_tap_heads() const { return policy_.attention_tap_heads; }
    // Mark each armed layer's `kq_soft.<il>` as a graph output on `gf`. No-op
    // when the layer set is empty (byte-inert). Fail-loud if an armed layer's
    // tap tensor is absent from the graph (names the layer, expected, actual).
    // With a head list, `kq_soft.<il>` itself is NOT marked: each selected head
    // is copied into its own output `kq_tap.<il>.<h>` (a view of one head's
    // contiguous [n_kv, n_q] block, made contiguous), so only those copies stay
    // alive and are read back. Fail-loud on a head outside [0, n_head) or a
    // repeated head.
    void mark_attention_taps(ggml_cgraph* gf);

    // Allocate a graph whose intermediates are READ BACK after compute — the
    // attention taps (mark_attention_taps) and MoE routing capture
    // (mark_moe_routing) — with a memory plan made for THIS graph. Every such
    // graph allocates through here, after its marks and before set_*_inputs;
    // get_attention_taps and read_moe_routing refuse a graph that did not
    // (fail-loud, naming the state they found).
    //
    // Why a plain ggml_backend_sched_alloc_graph is not enough:
    // ggml_gallocr_needs_realloc reuses the previous plan whenever the node
    // count matches and every node fits, and never compares output flags. A
    // tapped graph shaped like an earlier one on the same scheduler (same
    // truncation and head count, a different tapped layer; or a full tap after
    // an untapped pass) inherits a plan in which its tap is ordinary scratch,
    // recycled by a later layer. When that later layer is another kq_soft —
    // same size, also within [0, 1] — get_attention_taps' range check cannot
    // see it: a silent wrong receipt (measured 2026-09-27 on qwen35 and qwen3;
    // gemma3/gemma4 tripped the range check instead —
    // SameShapeDifferentTapLayerGetsItsOwnPlan). The cached plan is replaced by
    // one for a one-node graph first, so this graph's alloc must plan afresh
    // from its own output flags (the .cpp says why not reserve(gf) + alloc(gf)).
    // Routing capture has the same hazard: mark_moe_routing only flags nodes
    // the graph already has, so a captured prefill after a longer uncaptured
    // one of the same shape recorded the wrong experts in 40 of 40 layers on
    // Qwen3.6-35B-A3B and 29 of 30 on gemma-4-26B-A4B, silently
    // (RoutingCaptureAfterSameShapePassGetsItsOwnPlan). With nothing marked
    // this is the plain reset + alloc, so a call site whose taps or capture are
    // optional can use it always.
    void alloc_readback_graph(ggml_backend_sched_t sched, ggml_cgraph* gf);

    // ── Routing capture / replay (MoE only) ──────────────────────────────
    //
    // Same build -> mark -> alloc -> compute -> read ordering as the attention
    // taps, and for the same reason: marking a tensor as a graph output has to
    // happen before allocation or its buffer is reused.
    //
    // CAPTURE marks every `moe_idx.<il>` and reads the selections out after
    // compute. `pos` is the batch's base position, because a trace is indexed
    // by where a token sits in the SEQUENCE, not in this batch — prefill may
    // be chunked and decode arrives one row at a time.
    void mark_moe_routing(ggml_cgraph* gf);
    // Returns the number of MoE layers captured. ZERO means this recipe is
    // dense — a legitimate answer, not an error. A graph that HAS routing must
    // have been marked and allocated through alloc_readback_graph, else this
    // throws; one read per graph.
    int  read_moe_routing(ggml_cgraph* gf, RoutingTrace& trace, int pos);

    // CAPTURE, as a standing mode rather than a per-call-site chore. Borrowed;
    // null (default) captures nothing and is byte-identical to before.
    //
    // A mode, not N call sites, on purpose: the extract path prefills through
    // run_prefill, which builds AND computes internally, so wiring capture at
    // the server's visible graph sites would have silently missed every
    // document position and produced a fingerprint of the generation only —
    // a digest that looks complete and is not. Callers that build their own
    // graphs (the lens tapped decode) still call mark/read themselves.
    void set_routing_capture(RoutingTrace* trace) { routing_capture_ = trace; }
    RoutingTrace* routing_capture() const { return routing_capture_; }

    // REPLAY. Borrowed; must outlive every graph built after this call. Null
    // restores the router path. Takes effect at the next graph build, because
    // the selection's source is a graph-construction choice, not a run-time one.
    void set_routing_replay(const RoutingTrace* trace) { policy_.routing_replay = trace; }
    const RoutingTrace* routing_replay() const { return policy_.routing_replay; }
    // Read the marked rows back after compute. Result[i] corresponds to
    // attention_taps()[i]. Fail-loud if the graph was not marked and allocated
    // through alloc_readback_graph, or a tap tensor is missing. Reading consumes
    // the plan state: one read per tapped graph.
    std::vector<AttentionTap> get_attention_taps(ggml_cgraph* gf);

    // ── Prefill truncation: opt-in, default-off (docs/plan-lens-server-shape.md
    //    §3.4) ─────────────────────────────────────────────────────────────
    // Stop build_prefill_graph's layer loop after physical layer `il`
    // (inclusive); -1 (default) = full stack, byte-reproducible, today's
    // behaviour. Every recipe honors this the same way — bound its layer
    // loop(s) with policy_.effective_layer_count() — because it is a plain
    // iteration-count change, not a per-recipe kernel capability like
    // --flash-attn or --persistent-graph, so there is no "supports_*" gate.
    // Decode graphs never read this field. See DecodePolicy::
    // truncate_after_layer for the exactness argument (causality).
    void set_truncate_after_layer(int il) { policy_.truncate_after_layer = il; }
    int  truncate_after_layer() const { return policy_.truncate_after_layer; }

protected:
    const ModelMetadata& meta_;
    const Model& model_;
    // Composition, not inheritance: the context lifecycle is a value this class
    // HOLDS. First extraction toward retiring this base class entirely
    // (architecture.md §12). Recipes reach the context as arena_.ctx().
    GraphArena arena_;

    // Typed inputs for the current graph. Each recipe rebuilds this in its
    // build_*_graph; run_prefill / decode_step fan set_input over it.
    GraphInputSet graph_inputs_;
    RoutingTrace* routing_capture_ = nullptr;

    // Register the routing-replay input iff the policy asks for it. Every
    // recipe that can host a MoE calls this unconditionally after clearing
    // graph_inputs_; the one conditional lives here so no recipe has to spell
    // it out, and absence of the input IS the router path, not an error.
    void add_routing_replay_input();

    // Sparse decode: host-side valid token ids armed before graph build.
    // build_output_head registers a SparseHeadInput when this is non-empty;
    // set_prefill_inputs / set_decode_inputs upload it via StepContext and
    // clear it (consume-on-use).
    std::vector<int32_t> sparse_decode_ids_;

    // --- Context management ---
    // Reset the ggml context (call at the start of every graph build)
    void reset_context();

    // Create a new graph
    ggml_cgraph* new_graph();

    // --- Shared graph-building primitives ---

    ggml_tensor* embedding(ggml_cgraph* gf, const std::vector<int32_t>& tokens);

    ggml_tensor* build_norm(
        ggml_cgraph* gf,
        ggml_tensor* cur,
        ggml_tensor* mw,
        int il) const;

    // Build the output head: final norm → LM head matmul → "logits" tensor
    // valid_idx: [k] int32 input tensor selecting which vocab rows to compute;
    // nullptr = dense (full vocab). Use when the caller knows the candidate set
    // ahead of the forward pass and wants to avoid materializing the full vocab matmul.
    // If valid_idx is nullptr and sparse_decode_ids_ is non-empty, the tensor is
    // created automatically from sparse_decode_ids_ (set by set_sparse_decode_ids).
    //
    // The final norm is x * w for every recipe: converters store Gemma's norm
    // weights as 1 + w. final_softcap: cap * tanh(x / cap) on the logits, 0 = off.
    // logit_scale: a multiplier on the logits before the soft cap, 1 = off (Muse).
    void build_output_head(ggml_cgraph* gf, ggml_tensor* cur,
                           ggml_tensor* valid_idx = nullptr,
                           float final_softcap = 0.0f,
                           float logit_scale = 1.0f);

    // The head for a recipe whose final normalisation is its own: Qwen4's
    // last hyper-connection mixer IS the output norm (there is no
    // output_norm.weight). `cur` is already normalised; this arms the sparse
    // path and projects to logits exactly as build_output_head does after its
    // norm — the two share arm_sparse_head + build_logits.
    void build_output_head_prenormed(ggml_cgraph* gf, ggml_tensor* cur);

    // Prefill-only token-position slice. Inserts a ggml_get_rows on the hidden
    // state immediately before the LM head so the ~150k-wide head runs only on
    // the position(s) that produce logits (default: last token). Registers an
    // OutputIdsInput owning the "out_ids" slot. Returns `cur` unchanged when
    // the slice is disabled (the differential dense-reference seam) — this is
    // an explicit, caller-selected path, NOT a silent fallback on error.
    //
    // Orthogonal to the vocab-axis sparse slice in build_output_head: this
    // gathers the hidden state, that gathers the head weight. Both compose
    // order-independently in one graph. Called at the single per-recipe
    // prefill head site only — never from build_decoding_graph (decode with
    // n_tokens=1 is already trivially sliced).
    ggml_tensor* build_out_ids_slice(ggml_cgraph* gf, ggml_tensor* cur);

private:
    // The two halves of the head either side of the final norm.
    ggml_tensor* arm_sparse_head(ggml_cgraph* gf, ggml_tensor* valid_idx);
    void build_logits(ggml_cgraph* gf, ggml_tensor* cur, ggml_tensor* valid_idx, float final_softcap, float logit_scale = 1.0f);
protected:

    // Substitute a span of precomputed image-token embeddings into the scaled
    // residual stream at columns [span_start, span_start + n_img). Shared by
    // every vision recipe (Gemma 3, Gemma 4): one graph shape, one fail-loud
    // validation, and the galloc-output pin that keeps multi-request image
    // prefill deterministic (docs/server-image-multirequest-bug.md). Operates on
    // a generic float span — it does NOT know how the embeddings were produced;
    // vision stays out of the base (see i_image_embeddable.h). Consumes `embd`
    // (moved into the registered ImageEmbeddingsInput). Returns the new residual
    // root, named "inpL_image_subst" and pinned as a graph output.
    //
    // Image rows enter UNSCALED: the recipe must call this AFTER its
    // sqrt(d_model) embed scale, so ggml_set_2d overwrites the scaled text
    // columns wholesale (llama.cpp gemma3: scale = ubatch.token ? sqrt : 1.0).
    // Recipe-specific concerns (e.g. Gemma 3's bidirectional image mask) stay in
    // the recipe; this is only the residual-stream substitution.
    // P4 (docs/plan-qwen35-vision-impl.md) — set by a recipe's
    // build_prefill_graph when the batch it just built IS an image chunk and
    // the recipe uses M-RoPE; the value is the image's soft-token grid width.
    // Read and cleared by set_prefill_inputs. 0 = ordinary text batch, which is
    // every batch for every recipe that does not set it.
    // Per-slot rows-minus-positions divergence; see get_rope_pos. Empty for
    // every text-only session, which is why the scalar path is untouched.
    // `rows_after` is the slot's row count just after the span was recorded, so
    // a later rewind past it can invalidate the record instead of corrupting
    // every subsequent position. Mutable: get_rope_pos is const and self-heals.
    struct RopeDivergence {
        int32_t delta      = 0;  // rows - positions accumulated on this slot
        int32_t rows_after = 0;  // row count the delta was recorded at
    };
    mutable std::unordered_map<uint32_t, RopeDivergence> rope_row_delta_;

    // The ONE staleness test, so no reader or writer can apply a record the
    // slot has already outlived. A record describes a specific stretch of
    // history; if the slot has since been cleared or rewound to before
    // `rows_after`, that history is gone. Applying the delta anyway hands back
    // a position BELOW where the slot actually is (negative, after a clear),
    // and accumulating onto it doubles the divergence. Returns null once the
    // record is dropped — rows == positions, exactly right for a freshly
    // cleared slot and the pre-M-RoPE behaviour otherwise.
    const RopeDivergence* live_rope_record(uint32_t slot) const {
        const auto it = rope_row_delta_.find(slot);
        if (it == rope_row_delta_.end()) return nullptr;
        if (static_cast<int32_t>(get_cache_pos(slot)) < it->second.rows_after) {
            rope_row_delta_.erase(it);
            return nullptr;
        }
        return &it->second;
    }

    // Writer-side counterpart: the live record for this slot, or a fresh zeroed
    // one if there is none (or the previous one was stale and just dropped).
    RopeDivergence& mutable_rope_record(uint32_t slot) {
        live_rope_record(slot);          // drops a stale record if present
        return rope_row_delta_[slot];    // live one, or a fresh zeroed one
    }

    // Set by build_image_substitution, consumed by set_prefill_inputs, cleared
    // by reset_context. Exists only so the guard above can tell "this graph
    // spliced an image" from "this is a text graph".
    bool image_spliced_ = false;

    uint32_t mrope_img_grid_w_ = 0;

    // KV rows already written for the slot this prefill targets, when that
    // differs from the rope position (i.e. after an image span under M-RoPE).
    // -1 = they coincide, which is the case for every other recipe and every
    // text-only batch. Set by build_prefill_graph, consumed by
    // set_prefill_inputs alongside mrope_img_grid_w_.
    int mrope_kv_base_ = -1;

    ggml_tensor* build_image_substitution(
        ggml_cgraph* gf,
        ggml_tensor* inpL,
        std::vector<float>&& embd,
        int32_t span_start,
        uint32_t n_img,
        int hidden_dim,
        size_t n_tokens);

    // Build the batched-decode KQ masks, deduplicated by window value. Qwen
    // already use a single mask, so they are unaffected; this is the Gemma
    // 2/3/4 sliding-window
    std::vector<ggml_tensor*> build_decode_layer_masks(
        ggml_cgraph* gf,
        const std::vector<uint32_t>& layer_windows,
        uint32_t n_kv_len, uint32_t n_tokens);

    // The prefill counterpart: one [n_kv, n_tokens] mask per DISTINCT window,
    // returned per layer. Registers one AttnMaskInput per distinct mask
    // ("kq_mask.w<window>"); the bidi span is the same for every layer of one
    // graph, so the window alone identifies a mask. Under flash prefill the
    // returned tensors are F16 casts, one per distinct mask. A mask per layer
    // costs layers x 4 x n^2 bytes, since masks are leafs and all live at once.
    std::vector<ggml_tensor*> build_prefill_layer_masks(
        ggml_cgraph* gf,
        const std::vector<uint32_t>& layer_windows,
        uint32_t n_kv, uint32_t n_tokens,
        int32_t bidi_start = -1, uint32_t bidi_len = 0);

    void set_tensor_name(ggml_cgraph* gf, ggml_tensor* tensor, const char* name, int il = -1) const;

public:
    // ── Sparse decode support ────────────────────────────────────────────────
    // Set the host-side valid token indices for the next decode step.
    // Pass an empty vector to use the dense path (default).
    // Must be called before build_decoding_graph.
    void set_sparse_decode_ids(std::vector<int32_t> ids) {
        sparse_decode_ids_ = std::move(ids);
    }

    // Differential seam for the prefill output-position slice. Default true:
    // prefill builds the LM head only on the last token (the optimization).
    // Set false to build the dense head over all N positions — the bit-for-bit
    // reference the slice differential compares against. Explicit and
    // caller-selected; not an error fallback (CLAUDE.md fail-loud contract).
    void set_slice_prefill_head(bool on) { policy_.slice_prefill_head = on; }
    bool slice_prefill_head() const { return policy_.slice_prefill_head; }

    // ── Decode KV write mode ─────────────────────────────────────────────────
    // Differential seam for the decode KV write, mirroring slice_prefill_head:
    // Cpy (default) → the legacy baked-offset ggml_cpy write — today's decode,
    // byte-reproducible; SetRows → the value-driven ggml_set_rows write whose
    // position is a graph input; persistent-graph capable — see
    // docs/plan-persistent-decode-graph.md §2.1. Byte-identical to Cpy at exact
    // n_kv (P1 gate); the persistent path turns it ON together with bucketing.
    // Only recipes that pass kv_write_indices into the batched attention
    // helpers honor it; others are Cpy-only regardless. Explicit and
    // caller-selected; not a fallback.
    // The enum lives on DecodePolicy; aliased here so existing call sites keep
    // spelling it ForwardPassBase::KvWriteMode.
    using KvWriteMode = DecodePolicy::KvWriteMode;
    void set_kv_write_mode(KvWriteMode m) { policy_.kv_write_mode = m; }
    KvWriteMode kv_write_mode() const { return policy_.kv_write_mode; }

    // ── Attention implementation ─────────────────────────────────────────────
    // Materialized (default) → kq / kq_soft / kqv are real tensors, the
    // byte-reproducible path the receipts identity is defined on. Flash → one
    // ggml_flash_attn_ext per attention layer; drops 3 dispatches (2 of them
    // matmuls) and the V transpose, at the cost of byte-identity and of
    // kq_soft ever existing. Opt-in via --flash-attn; only recipes that thread
    // it into the attention helpers honor it, others stay Materialized.
    using AttnImpl = DecodePolicy::AttnImpl;

    // Also stamps every KV cache's path salt. Flash changes the attention
    // output, so it changes the residual stream, so it changes every later
    // layer's K/V — a prefix or session blob frozen under one implementation is
    // not valid to resume under the other. Stamping here rather than at each
    // make_snapshot_header call site means none of the ~10 of them can forget.
    void set_attn_impl(AttnImpl a) {
        policy_.attn_impl         = a;
        policy_.prefill_attn_impl = a;
        restamp_attn_path_salt();
    }

    // Prefill only, leaving decode where it is. The lens path is the caller:
    // `extract` taps decode and never taps prefill, so the prefill — the
    // dominant cost on a document workload — can run flash while the tapped
    // decode stays materialized (plan-lens-server-shape.md §4.2.1). Stamps the
    // salt too: a flash prefill writes different K/V from layer 1 onward, so a
    // blob frozen under one prefill implementation is not resumable under the
    // other.
    void set_prefill_attn_impl(AttnImpl a) {
        policy_.prefill_attn_impl = a;
        restamp_attn_path_salt();
    }

    AttnImpl attn_impl() const { return policy_.attn_impl; }
    AttnImpl prefill_attn_impl() const { return policy_.prefill_attn_impl; }

    // DECODE's implementation. Recipes read this in build_decoding_graph.
    bool use_flash_attn() const { return policy_.attn_impl == AttnImpl::Flash; }

    // PREFILL's implementation. Recipes read this in build_prefill_graph —
    // never use_flash_attn(), which now answers only for decode.
    bool use_flash_attn_prefill() const {
        return policy_.prefill_attn_impl == AttnImpl::Flash;
    }

    // True ⇒ this recipe's build_decoding_graph is persistent-graph capable:
    // every step-varying quantity is a graph-input VALUE (tokens, positions,
    // mask, gather indices, KV write rows), so a built+allocated decode graph
    // can be recomputed across steps without rebuild. Consumed by the P3
    // DecodeGraphCache; false keeps the recipe on the rebuild-per-step path.
    virtual bool supports_persistent_decode() const { return false; }

    // ── Persistent-decode shape key (the DecodeGraphCache seam) ──────────────
    // The cache reuses a built+allocated decode graph while {active slot set,
    // decode_shape_key()} is unchanged and the arena has not been reset since.
    // The recipe says what makes ITS graph's topology or tensor shapes change:
    //   default (Qwen 3.5/3.6, Gemma 3): {bucketed n_kv of the deepest slot} —
    //     the n_kv bucket the recipe sizes its mask/gather with.
    //   Qwen4: the QSA plan's sizes, exact (no bucket, so bit-identical).
    // Must be cheap (called every step) and must NOT build graph nodes.
    // Only meaningful when supports_persistent_decode().
    virtual DecodeShapeKey decode_shape_key(const std::vector<uint32_t>& slots,
                                            const std::vector<int32_t>& positions);

    // Fail-loud: the graph the recipe built (or the cache retained) must have
    // the shapes `key` promises. Called after a build AND on every hit, so a
    // recipe that mis-keys throws naming expected and actual rather than
    // computing into a mis-sized graph. Default: the decode mask's width equals
    // key.v[0] (the n_kv bucket); a graph with no mask is not checked.
    virtual void verify_decode_graph_shape(ggml_cgraph* gf, const DecodeShapeKey& key);

    // Number of arena resets so far (every build_* resets it). A graph retained
    // across a changed value is dangling. DecodeGraphCache compares it per step.
    uint64_t graph_generation() const { return arena_.generation(); }

    // True ⇒ this recipe threads use_flash into its decode attention builder
    // AND casts its kq_mask to F16 (ggml_flash_attn_ext hard-asserts an F16
    // mask). A recipe that does neither would silently keep the materialized
    // path, so --flash-attn refuses rather than pretending it applied.
    // Every recipe threads it into PREFILL too (the prefill mask is cast
    // per layer inside attention.cpp, not by the recipe), so this one answer
    // covers both phases — there is no recipe with flash decode and
    // materialized-only prefill.
    virtual bool supports_flash_attn() const { return false; }

    // ── Decode n_kv bucketing ────────────────────────────────────────────────
    // Bucket B ⇒ converted recipes size the decode graph's KV read width
    // (mask / gather / gathered views) at the next multiple of B instead of
    // exactly max_pos+1, capped at the cache's n_ctx_max — so one graph shape
    // (hence one allocation) stays valid across a whole bucket of steps: the
    // persistent-graph precondition (plan-persistent-decode-graph.md §2.2).
    // Padded columns are −inf-masked and read zero-initialized cache rows.
    // DEFAULT 0 = exact sizing (today's decode; byte-reproducible). Bucketing
    // is NOT byte-identical to exact: widening n_kv re-blocks the softmax /
    // scores·V reduction, so it is token-stable-modulo-ties, not bit-identical
    // (test_decode_kv_bucket; same fork class as architecture.md §11). The
    // persistent path opts IN to bucket 256; the default decode path stays
    // exact. Only recipes that call decode_kv_len() honor it.
    void set_decode_kv_bucket(uint32_t b) { policy_.decode_kv_bucket = b; }
    uint32_t decode_kv_bucket() const { return policy_.decode_kv_bucket; }

    // The whole run-time policy as one value, for a caller that wants to read or
    // assert on the pass's mode rather than poll five getters.
    const DecodePolicy& decode_policy() const { return policy_; }

    // Expert banks (--expert-cache-gb): where the MoE layers get their expert
    // weights when those do not all live in GPU memory. Null (the default) is
    // today's graph, node for node. Set by create_forward_pass from the Model;
    // must be set before the first graph is built.
    void set_expert_banks(const qinf::layers::IExpertBanks* b) { expert_banks_ = b; }
    const qinf::layers::IExpertBanks* expert_banks() const { return expert_banks_; }

protected:
    const qinf::layers::IExpertBanks* expert_banks_ = nullptr;

    // One salt per (prefill, decode) implementation pair, not per phase: the
    // three reachable configurations (materialized, flash-prefill-only, flash
    // everywhere) each produce a different KV cache, and a snapshot must not
    // resume across them. Stamping here rather than at each make_snapshot_header
    // call site means none of the ~10 of them can forget.
    void restamp_attn_path_salt() {
        const bool fp_flash = policy_.prefill_attn_impl == AttnImpl::Flash;
        const bool dp_flash = policy_.attn_impl == AttnImpl::Flash;
        uint64_t salt = 0ull;
        if (fp_flash && dp_flash)
            salt = static_cast<uint64_t>(std::hash<std::string>{}("attn=flash"));
        else if (fp_flash)
            salt = static_cast<uint64_t>(std::hash<std::string>{}("attn=flash-prefill"));
        else if (dp_flash)
            salt = static_cast<uint64_t>(std::hash<std::string>{}("attn=flash-decode"));
        for (KvRowStore* c : row_stores())
            if (c) c->set_path_salt(salt);
    }

    uint32_t decode_kv_len(uint32_t max_pos_plus_1, uint32_t n_ctx_max) const {
        return policy_.decode_kv_len(max_pos_plus_1, n_ctx_max);
    }

    // Run-time policy, held not inherited (see decode_policy.h). Defaults are
    // the byte-reproducible path; --persistent-graph is the only thing that sets
    // kv_write_mode and decode_kv_bucket, and it sets them together.
    DecodePolicy policy_;

    // Where the current read-back graph is in mark → alloc_readback_graph →
    // read, one state per reader. mark_* sets Marked (for its graph),
    // alloc_readback_graph moves Marked → Planned, the reader
    // (get_attention_taps / read_moe_routing) requires Planned and resets to
    // None. A reader whose graph was allocated any other way therefore fails
    // loud instead of reading a plan made for another graph.
    enum class ReadbackPlan { None, Marked, Planned };
    ReadbackPlan tap_plan_ = ReadbackPlan::None;
    const ggml_cgraph* tap_plan_graph_ = nullptr;
    ReadbackPlan route_plan_ = ReadbackPlan::None;
    const ggml_cgraph* route_plan_graph_ = nullptr;
};