#pragma once
// inference_server.h — the scheduler of the HTTP server: the request queue, the
// inference loop, slot placement and reuse, and the decode steps. It sees the
// engine only through the callbacks below. Its parts: inference_request.h (the
// request and slot types), slot_choice.h (the pure picks), slot_store.h (the
// conversation store), request_trace.h (the trace and token-log files).

#include <queue>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <optional>
#include <vector>
#include <set>
#include <unordered_map>
#include <atomic>
#include <random>
#include <future>
#include <chrono>
#include <string>
#include <fstream>
#include <functional>
#include <cstdint>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <ctime>
#include <cstdio>

#include "inference_request.h"
#include "request_trace.h"
#include "slot_choice.h"
#include "slot_store.h"
#include "fast_compaction.h"
#include "slot_checkpoints.h"
#include "engine/backend_latch.h"
#include "engine/expert_read_latch.h"
#include "session/conv_store.h"

namespace qinf {

class InferenceServer {
public:
    // Slot choice works on token streams (slot_choice.h).
    using ForkFrom = slot_choice::ForkFrom;
    using ForkSource = slot_choice::ForkSource;

    struct Config {
        int max_slots = 10;
        int max_queue_depth = 100;  // 0 = unlimited
        int max_context = 0;        // Per-slot prompt-token ceiling; 0 = no limit (fail-loud guard)
        std::chrono::seconds request_timeout{60};
        // request_timeout bounds the time a request is CHARGED, not its age:
        // the work of placing it on a slot (a whole monolithic prefill), its own
        // prefill chunks, and the decode steps it is in. Waiting in the queue
        // and waiting while another slot's prefill runs are free.
        //
        // The clock it reads, replaceable so a test can make the machine
        // "sleep" without sleeping it. Default: time awake only.
        std::function<std::chrono::nanoseconds()> awake_clock = awake_clock_now;
        // Runaway guard (--no-repetition-guard turns it off). A slot whose most
        // recent generated tokens are one block of 1..512 tokens repeated at
        // least 8 times over at least 2048 tokens is in a verbatim loop and
        // ends with finish_reason "repetition" instead of running to
        // max_tokens or the request timeout. Qwen Code sends max_tokens of
        // 32768-64000, so nothing else stops a loop. See tail_is_verbatim_loop.
        bool repetition_guard = true;
        // Opt-in transparent warm-KV prefix reuse for multi-turn chat
        // (--chat-prefix-cache). When on, a finished slot's KV is RETAINED (not
        // cleared) and the next text request that starts with exactly that token
        // stream prefills only its suffix — token-identical to a cold prefill.
        // Default off: stateless, every prompt prefilled whole. See
        // docs/plan-chat-prefix-cache.md.
        bool chat_prefix_cache = false;
        // Slot fork (--no-slot-fork turns it off; only meaningful with
        // chat_prefix_cache). A request whose closest retained prefix lives in
        // a slot that is still decoding (an agent forks its live conversation:
        // same history, different tail) copies that slot's state up to a safe
        // boundary into a free slot and prefills only the rest, instead of a
        // cold prefill of the whole prompt. See slot_fork_pick.
        bool slot_fork = true;
        // A fork cheaper than this many reused tokens is not worth a copy.
        size_t slot_fork_min_tokens = 2048;
        // Recurrent-state checkpoints kept per slot on a hybrid recipe
        // (--slot-checkpoints N; only meaningful with chat_prefix_cache). 1 or 2
        // is the legacy pair — the newest prompt end plus the reuse boundary —
        // exactly the behaviour before 2026-12-11. 3 or more keeps a set: one at
        // the end of the system prompt, one every 16384 tokens, the prompt ends
        // and the reuse boundaries, evicting by the rule in slot_checkpoints.h.
        // A KV-only recipe keeps only the prompt end whatever this says.
        size_t slot_checkpoints = 8;
        // Prefill interleaved with decode (--no-prefill-interleave clears it).
        // A text prefill runs as one chunk (<= 2048 tokens) per scheduler turn,
        // each followed by batched decode steps for the decoding slots, and
        // concurrent prefills take turns chunk by chunk, so a 60 K cold prompt
        // no longer freezes every other slot's decode and a small request is not
        // stuck behind a big one. Cancel and timeout are checked between chunks.
        // The chunk offsets are the monolithic ones (prefill_plan.h): same
        // numerics. Needs set_prefill_interleave; image prefill, conversations,
        // the system-prefix disk cache and the verify/rewind --speculative loop
        // stay monolithic (copy speculation interleaves).
        bool prefill_interleave = true;
        // Batched decode steps run after each prefill chunk while a prefill is in
        // flight and a slot is decoding. 0 (default) = by time: steps run until
        // decode has had prefill_decode_share of the time since the chunk
        // started, so a decoding slot gets about share / step-cost steps a second
        // (0.25 and a 40 ms step: 6 a second) whatever a chunk costs; at least
        // one step. 1-64 (--prefill-decode-steps K) = that many steps instead.
        size_t prefill_decode_steps = 0;
        // Decode's share of the time under the time rule (in (0, 1)).
        double prefill_decode_share = 0.25;
        // Opt-in warm conversational server (--conversational). When on, a
        // request may carry a conversation_id: the server retains that
        // conversation's KV + token log across turns and appends only the new
        // rendered turn (chat.cpp-grade reasoning retention — warm != cold by
        // construction). Default off: §1 stateless stays the default and a
        // conversation_id is rejected fail-loud. See
        // docs/plan-warm-conversational-server.md.
        bool conversational = false;
        // Token-id request log (--token-log <path>). Empty = disabled, and
        // disabled is the DEFAULT: token ids are losslessly reversible to the
        // prompt text, so this is opt-in, not on by accident.
        //
        // Ids, not text, and that is the whole point: re-tokenizing logged text
        // yields a DIFFERENT sequence than the model actually saw (chat-template
        // rendering, special tokens, thinking scaffold), and every offline
        // analysis this log exists to serve -- draft hit rate / accepted length
        // for a speculative source, strict-prefix reuse for --chat-prefix-cache,
        // how much of max_tokens the thought channel spends -- depends on exact
        // token boundaries. One JSON object per completed request, appended.
        //
        // n_generated COUNTS THE STOP TOKEN; the OpenAI usage.completion_tokens
        // in the response does not. The log is deliberately the wider of the two
        // -- a replay needs the turn terminator -- so the two numbers differ by
        // one on a "stop" finish. Do not treat them as the same quantity.
        std::string token_log_path;

        // Request trace (--request-trace <path>). Empty = disabled. One JSON
        // line per finished request: how its prompt was served (route, tokens
        // reused, the closest cached prefix on a miss), queue / prefill / total
        // time, finish reason, and its prompt as 64-bit hashes of every
        // 256-token prefix plus the positions of stop tokens (message ends).
        // No token ids and no text: a week of agent traffic can be replayed
        // offline (which prefixes repeat, where edits land, what a checkpoint
        // or an SSD cache would have saved) without storing the client's work.
        std::string request_trace_path;
        // --speculative dflash: the trace line carries the drafter's counts.
        bool trace_drafter = false;

        // Conversation store (--conv-store, set_conv_store): a node is saved
        // about every conv_store_step prefilled tokens, and a chain from disk
        // is restored only if it reaches at least conv_store_min_gain tokens
        // further than what a slot in memory offers.
        size_t conv_store_step = 4096;
        size_t conv_store_min_gain = 2048;
        // A save that is not a request end and adds fewer tokens than this over
        // the chain's last node waits for the next one (it adds one 66 MB state).
        size_t conv_store_min_new = 256;
        // A node that adds fewer than conv_store_hold_tokens over the chain's
        // last written node is copied but HELD in RAM, one per slot (0 = hold
        // nothing). A later node of the same stream replaces it. It is written
        // when its slot has been idle for conv_store_hold_idle (awake_clock),
        // takes a request that does not extend it, or the server shuts down.
        // The system end and the opening end are never held: other
        // conversations branch off there. A crash (not a shutdown) therefore
        // loses at most one held node per slot: fewer than
        // conv_store_hold_tokens tokens past the last written node, and only of
        // a slot that is busy with that stream or has been idle for less than
        // conv_store_hold_idle.
        size_t conv_store_hold_tokens = 4096;
        std::chrono::nanoseconds conv_store_hold_idle = std::chrono::seconds(30);
    };

    // Callback types for integration with your existing code
    using TokenizeFunc = std::function<std::vector<int32_t>(const std::string&)>;
    using DetokenizeFunc = std::function<std::string(int)>;
    using PrefillFunc = std::function<int(int slot_id, const std::vector<int32_t>& tokens, int start_pos)>;
    // Multimodal prefill: the image variant of PrefillFunc. The integration owns
    // the whole image-prefill flow — it tokenizes req.prompt (already image-marker
    // rendered), expands the marker into the soft-token span, encodes req.image_bytes
    // through the vision encoder, splices the soft tokens into the residual stream,
    // and prefills slot_id at start_pos. Returns the sampled first token and writes
    // the FULL expanded token stream (incl. the soft-token placeholders) back via
    // `out_tokens`, so the slot's context length / prompt_tokens / KV positions are
    // correct. Fail-loud: throws (named param) on a malformed image, a missing
    // capability, or an over-ceiling prompt; the server catches and surfaces it as
    // a named request error. Optional — when unset, image requests are rejected.
    using MultimodalPrefillFunc = std::function<int(
        int slot_id, const InferenceRequest& req, int start_pos,
        std::vector<int32_t>& out_tokens)>;
    // Cached text prefill: the prefix-cache variant of PrefillFunc (same shape
    // as MultimodalPrefillFunc — request-aware, writes the full token stream
    // back). The integration tokenizes req.prompt, splits off the cacheable
    // system-prefix (req.cacheable_prefix_text), restores/stores its KV via the
    // prefix library, and prefills only the variable suffix. Optional — used
    // only for a text request whose cacheable_prefix_text is non-empty when a
    // text prefix cache is wired; otherwise the plain PrefillFunc runs.
    using CachedTextPrefillFunc = MultimodalPrefillFunc;
    // Configure the per-slot control state (sampler, and later grammar) for a
    // freshly assigned request, BEFORE its prefill samples the first token. The
    // integration owns the slot→sampler mapping; the engine just signals "slot
    // slot_id now serves this request." Optional — unset leaves whatever default
    // the integration set up.
    using PrepareSlotFunc = std::function<void(int slot_id, const InferenceRequest& req)>;
    // True iff slot slot_id has reached its own self-contained completion (today:
    // a constrained-output grammar in an accepting state). Checked after each
    // delivered token, alongside the stop-token / stop-string / max_tokens
    // checks. Generic: the engine does not know WHY the slot is done. Optional —
    // unset means only the token/string/length checks apply.
    using SlotCompleteFunc = std::function<bool(int slot_id)>;
    using BatchedDecodeFunc = std::function<std::vector<int>(const std::vector<int32_t>& tokens,
                                                              const std::vector<int>& slot_ids)>;
    using ClearSlotFunc = std::function<void(int slot_id)>;
    // Current KV append position for a slot (= bos_count + tokens already
    // materialized). The warm chat-prefix path appends a turn's suffix here
    // rather than deriving the position from its own BOS-free token count, so a
    // model that prepends BOS at pos 0 (Gemma -it) stays consistent. Engine
    // truth; required only when chat_prefix_cache is on.
    using GetCachePosFunc = std::function<int(int slot_id)>;
    // Prompt-end rewind (--chat-prefix-cache, P5 2026-12-06).
    // checkpointed prefill: prefill_ (same arguments, same first token), but
    // save the slot's recurrent state — replacing any earlier checkpoint —
    // once tokens[0, checkpoint_at) are in. Returns the first token and the
    // index the checkpoint was actually taken at (an integration that cannot
    // split the prefill takes it at the end, tokens.size()).
    // rewind: restore that checkpoint and set the slot's KV append position to
    // `rows`. Both optional and set together; unset ⇒ append-only reuse.
    //
    // Since 2026-12-11 a slot keeps a SET of checkpoints (slot_checkpoints.h),
    // each named by its BOS-free position. The prefill takes `cuts` — ascending
    // positions in [base, base + tokens.size()), `base` being the BOS-free index
    // of tokens[0] — and returns where it saved (the same positions; a recipe
    // that cannot split the prefill saves once, at the very end).
    // rewind restores the checkpoint saved at `pos` and sets the KV append
    // position to `rows` (= leading BOS + pos). drop frees the checkpoint at
    // `pos`; optional (a fake engine holds no state), a missing position is a no-op.
    struct CheckpointedPrefill { int first_token; std::vector<size_t> saved_at; };
    using CheckpointedPrefillFunc = std::function<CheckpointedPrefill(
        int slot_id, const std::vector<int32_t>& tokens, int start_pos, size_t base,
        const std::vector<size_t>& cuts)>;
    using RewindSlotFunc = std::function<void(int slot_id, int rows, size_t pos)>;
    using DropCheckpointFunc = std::function<void(int slot_id, size_t pos)>;
    // Interleaved prefill seam: start a text prefill as a resumable job (the same
    // arguments as CheckpointedPrefillFunc; empty `cuts` = no checkpoints). The
    // job's chunks are the monolithic prefill's, one per step(). Optional: unset,
    // or Config::prefill_interleave off, leaves every prefill monolithic.
    using PrefillBeginFunc = std::function<std::unique_ptr<PrefillJob>(
        int slot_id, const std::vector<int32_t>& tokens, int start_pos, size_t base,
        const std::vector<size_t>& cuts)>;
    // Copy the source slot's first `rows` KV rows (rows = leading BOS + tokens)
    // into dst_slot, restore the source's checkpoint saved at BOS-free `pos`
    // (`from` names which kind it is) into dst_slot's recurrent state(s), and
    // set dst_slot's KV append position to `rows`. The source may be mid-decode:
    // it is not touched. Throws (named) on a missing checkpoint.
    using ForkSlotFunc = std::function<void(int src_slot, int dst_slot, int rows,
                                            ForkFrom from, size_t pos)>;
    // Save slot_id's recurrent state(s) as a checkpoint at BOS-free `pos` (its
    // reuse boundary), replacing one already there. Called just before a warm
    // request prefills its suffix, so the saved state is the one before that suffix.
    using SaveBoundaryFunc = std::function<void(int slot_id, size_t pos)>;
    // How far before a prompt's end its checkpoint is taken: the generation
    // prompt can carry a scaffold the re-rendered history never contains —
    // Qwen's empty think block "<think>\n\n</think>\n\n", Gemma 4's
    // "<|channel>thought\n<channel|>", 4 tokens each — so a checkpoint AT the
    // end would never be a prefix of the next turn. llama.cpp's server takes
    // its checkpoint 4 tokens before the end for the same reason (PR 20288).
    static constexpr size_t kCheckpointTail = 4;
    // True iff `token` ends generation. The model has a SET of stop tokens
    // (primary EOS plus family end-of-turn markers, e.g. Gemma 4 IT's <turn|>),
    // not one — checking only the primary EOS lets a model emit its turn-ender,
    // have it ignored, and run past the turn boundary to the max_tokens cap.
    using IsStopTokenFunc = std::function<bool(int)>;

    // ── Speculative decoding (--speculative, optional) ───────────────────────
    // The server's batch axis is SLOTS (one forward pass advances every active
    // slot); speculation's batch axis is DRAFT POSITIONS. They multiply, and
    // that multiplication is not affordable here (Gemma 4-12B: 4 verify lanes
    // = 1.41x a single step, 8 = 2.64x, 16 = 2.98x — cost grows faster than
    // acceptance with width; the Qwen hybrids fail-loud-abort a decode graph
    // above 10 slots on node count, and 5 slots x 4 drafts = 20 lanes would
    // walk straight into that). So: speculation engages ONLY when exactly one
    // slot is active; two or more falls back to the unchanged batched path.
    // See docs/architecture.md §6.

    // What one speculative decode step produced. `delivered_tokens` are
    // ALREADY model-verified (accepted draft tokens, plus the model's own eos
    // id appended when generation ended on it) — the engine delivers each via
    // deliver_token(), in order, stopping at the first one that completes the
    // slot (mirrors the CLI's per-accepted-token stop check, cli/complete.cpp).
    // `has_next`/`next_token`: when generation continues without terminating,
    // the trailing token is the model's own next-position prediction — already
    // computed by the same verify pass, but NOT YET fed through the model or
    // delivered. It becomes the slot's pending last_token for the FOLLOWING
    // step (Slot::last_token_pending), exactly mirroring the CLI deferring
    // next_token_id to the top of its next loop iteration.
    struct SpeculativeStepResult {
        std::vector<int32_t> delivered_tokens;
        bool    has_next   = false;
        int32_t next_token = -1;
    };
    // Run one speculative step for the single active slot: feed `last_token`
    // through the model, draft + verify a continuation in one batched pass,
    // and return every token it produced. `prompt_tokens` / `generated_tokens`
    // mirror the CLI's own two vectors (draft sources read them; `generated_tokens`
    // already includes `last_token` — the engine delivers it before calling in).
    // Reuses SpeculativeDecoder::try_speculative_step (sampling/speculative.h)
    // end to end — the same verify/rewind/checkpoint machinery the CLI uses,
    // not a second implementation.
    using SpeculativeDecodeFunc = std::function<SpeculativeStepResult(
        int slot_id, int32_t last_token,
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& generated_tokens)>;
    // False => this slot must not speculate this step (today: a per-request
    // GBNF grammar is active — matches the CLI, which disables speculative
    // decoding outright when a grammar is set; draft tokens are never checked
    // against the grammar). Optional — unset means every slot is eligible.
    using SpeculativeEligibleFunc = std::function<bool(int slot_id)>;

    static constexpr size_t kMaxPrefillDecodeSteps = 64;
    // Stops the time rule's loop if a step costs (or the clock shows) nothing.
    static constexpr size_t kMaxSharedDecodeSteps = 256;

    InferenceServer(const Config& config);

    // Wire up callbacks before calling start()
    void set_tokenize(TokenizeFunc fn) { tokenize_ = std::move(fn); }
    // Raw (no chat template) tokenizer for requests with skip_template=true.
    void set_raw_tokenize(TokenizeFunc fn) { raw_tokenize_ = std::move(fn); }
    void set_detokenize(DetokenizeFunc fn) { detokenize_ = std::move(fn); }
    void set_prefill(PrefillFunc fn) { prefill_ = std::move(fn); }
    // Optional: per-slot sampler/grammar setup, invoked once per request at
    // assignment (before prefill). Leave unset for a fixed default sampler.
    void set_prepare_slot(PrepareSlotFunc fn) { prepare_slot_ = std::move(fn); }
    // Optional: per-slot self-completion check (e.g. grammar accepting state).
    void set_slot_complete(SlotCompleteFunc fn) { slot_complete_ = std::move(fn); }
    // Optional: enables image input. Leave unset for a text-only server.
    void set_multimodal_prefill(MultimodalPrefillFunc fn) { multimodal_prefill_ = std::move(fn); }
    // Optional: enables content-keyed text prefix caching. Leave unset to always
    // prefill text prompts whole (the stateless default).
    void set_cached_text_prefill(CachedTextPrefillFunc fn) { cached_text_prefill_ = std::move(fn); }
    void set_batched_decode(BatchedDecodeFunc fn) { batched_decode_ = std::move(fn); }
    // Optional: enables single-slot speculative decoding (--speculative). Unset
    // (the default) leaves decode_step() exactly as it was — the byte-identical
    // gate depends on that. Set together; speculative_eligible_ alone with no
    // decode fn is a no-op (decode_step() only branches on the decode fn).
    void set_speculative_decode(SpeculativeDecodeFunc fn) { speculative_decode_ = std::move(fn); }

    // Copy speculation (--speculative suffix on a recipe with verify/commit,
    // Qwen4): one forward pass per step, every token decided by the slot's own
    // sampler and handed to `emit` as it is (false = the generation ended).
    // `generated` ends with the token sampled but not yet fed. Returns false,
    // having done nothing, when there is no draft: the batched path takes the
    // step. The slot's state is settled when it returns, so interleaved prefill
    // stays on. Same eligibility as the legacy path (one active slot,
    // speculative_eligible). Mutually exclusive with set_speculative_decode.
    using CopySpeculateFunc = std::function<bool(
        int slot_id,
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<int32_t>& generated_tokens,
        const std::function<bool(int32_t)>& emit)>;
    void set_copy_speculate(CopySpeculateFunc fn) { copy_speculate_ = std::move(fn); }

    // Copy speculation over SEVERAL decoding slots in one pass. Same contract as
    // CopySpeculateFunc for each entry (`draft` false = the slot advances one
    // token and drafts nothing: a per-request grammar or bans), and false =
    // nothing done, the batched path takes the step. Consulted when 2..max_slots
    // slots are decoding; unset, or max_slots < 2, keeps the batched path.
    struct CopySlot {
        int                          slot_id = 0;
        std::vector<int32_t>         prompt_tokens;
        std::vector<int32_t>         generated_tokens;   // ends with the unfed token
        bool                         draft = true;
        std::function<bool(int32_t)> emit;
    };
    using CopySpeculateBatchFunc = std::function<bool(const std::vector<CopySlot>& slots)>;
    void set_copy_speculate_batch(CopySpeculateBatchFunc fn, size_t max_slots);
    // For --request-trace: what the last copy-speculation pass did for a slot.
    struct DraftCount { uint32_t drafted = 0, accepted = 0; bool drafter = false; };
    using DraftCountFunc = std::function<DraftCount(int slot_id)>;
    void set_draft_count(DraftCountFunc fn) { draft_count_ = std::move(fn); }
    void set_speculative_eligible(SpeculativeEligibleFunc fn) { speculative_eligible_ = std::move(fn); }
    void set_clear_slot(ClearSlotFunc fn) { clear_slot_ = std::move(fn); }
    // Required when Config::chat_prefix_cache is on; harmless otherwise.
    void set_get_cache_pos(GetCachePosFunc fn) { get_cache_pos_ = std::move(fn); }
    // The conversation store (server/../session/conv_store.h). capture copies a
    // slot's rows of BOS-free positions [begin, end) and its recurrent state
    // (which must be that of `end`). load writes the rows of [begin, begin +
    // tokens.size()) of a cleared slot; with `state` non-null it then installs
    // the recurrent state and the slot's position at the end of those tokens.
    // load throws ConvStoreError for bytes that do not fit.
    using ConvPieces = SlotStore::Pieces;
    using ConvCaptureFunc = SlotStore::CaptureFunc;
    using ConvLoadFunc = SlotStore::LoadFunc;
    void set_conv_store(std::shared_ptr<session::ConvStore> store, ConvCaptureFunc capture,
                        ConvLoadFunc load);
    const session::ConvStore* conv_store() const { return store_ ? &store_->files() : nullptr; }

    void set_prompt_checkpoint(CheckpointedPrefillFunc prefill, RewindSlotFunc rewind,
                               DropCheckpointFunc drop = nullptr);
    // Slot fork seam. kv_only = the recipe has no recurrent state (then
    // save_boundary is never called and a fork may cut at any row). Optional:
    // unset, or Config::slot_fork off, leaves every request's routing as before.
    void set_prefill_interleave(PrefillBeginFunc begin) { prefill_begin_ = std::move(begin); }
    void set_slot_fork(ForkSlotFunc fork, SaveBoundaryFunc save_boundary, bool kv_only);
    void set_is_stop_token(IsStopTokenFunc fn) { is_stop_token_ = std::move(fn); }
    // --fast-compaction: what the slot search of a cold compaction request needs.
    // `text` decodes a run of token ids, special tokens kept; `turn_start` is the
    // id of <|im_start|>. Unset: cold requests are served as any other.
    using TurnTextFunc = std::function<std::string(const int32_t*, size_t)>;
    void set_turn_text(TurnTextFunc text, int32_t turn_start);
    // Room a matched slot must have left for the summary (or max_tokens, if less).
    static constexpr size_t kCompactionReplyReserve = 8192;

    // ── Runaway guard (--no-repetition-guard turns it off) ───────────────────
    // A generation that has fallen into a verbatim loop never ends by itself
    // (Qwen Code sends max_tokens 32768-64000), so it ran to the request
    // timeout: 14,619 tokens of one repeated block in the 2026-12-08 trace.
    //
    // The rule is deliberately conservative, because code legitimately
    // repeats (tables, boilerplate, indentation runs): the most recent
    // generated tokens are one block of p tokens (1 <= p <= kLoopMaxPeriod)
    // repeated back to back at least kLoopMinRepeats times, and that span is
    // at least kLoopMinSpan tokens. Generated tokens only, never the prompt.
    static constexpr size_t kLoopMaxPeriod  = 512;
    static constexpr size_t kLoopMinRepeats = 8;
    static constexpr size_t kLoopMinSpan    = 2048;
    // The check runs when the generated count is a multiple of this, so its
    // cost (below) is paid once per 64 tokens, not once per token.
    static constexpr int    kLoopCheckEvery = 64;

    // Speculation stops this many positions before the end of a slot's context,
    // so a draft can never write past it; plain decode takes the last steps.
    static constexpr int    kSpeculationEdge = 256;

    // True iff v[begin..end) ends in a verbatim loop under the rule above.
    // Work is bounded: per period p it compares backwards from the end and
    // stops at the first mismatch or after max(kLoopMinSpan, 8p) tokens, so
    // one call touches at most 512 * 4096 tokens, and normal text mismatches
    // at the first comparison of almost every p.
    static bool tail_is_verbatim_loop(const std::vector<int32_t>& v, size_t begin);

    // ── Warm conversational server (--conversational) ────────────────────────
    // The reserved conversation_id a client sends to START a conversation; the
    // server replaces it with a real minted id in the response. An absent/empty
    // id => stateless (invariant 1: no handle, zero state). A real id => continue.
    static constexpr const char* kNewConversation = "new";

    // Routing decision for a request carrying a conversation_id — the
    // explicit-handle analog of warm_prefix_pick. See
    // docs/plan-warm-conversational-server.md.
    enum class ConvRoute {
        Stateless,          // no create/continue intent → existing stateless path
        Create,             // create sentinel → mint id, cold-prefill full at pos 0
        ContinueWarm,       // known id, KV resident → append delta at get_cache_pos
        ContinueRebuild,    // known id, KV evicted → prefill log++delta at pos 0
        FailUnknown,        // continue id not in registry → resend full history
        FailNotContinuable, // id known, last turn left no clean closer → resend full
        FailModeOff,        // create/continue asked but --conversational is off
    };

    // Classify a conversational request from registry state. Pure & unit-tested.
    //   mode_on         — Config::conversational
    //   wants_create    — request carries the kNewConversation create sentinel
    //   has_continue_id — request carries a real (non-sentinel) conversation_id
    //   id_known        — that id is in the registry
    //   kv_resident     — the conversation's slot still holds its KV (warm, idle)
    //   continuable     — the conversation's last turn ended on a clean closer
    // kv_resident / continuable are only meaningful when id_known.
    static ConvRoute classify_conversation_request(
            bool mode_on, bool wants_create, bool has_continue_id,
            bool id_known, bool kv_resident, bool continuable);

    // Submit a request (called from HTTP thread)
    bool submit(std::shared_ptr<InferenceRequest> req);

    // Decode a token (called from HTTP thread for streaming)
    std::string decode_token(int token_id) {
        return detokenize_(token_id);
    }

    // Clear conversation state (called from HTTP threads). The registry + KV are
    // owned by the inference thread, so the op is marshaled onto it; the returned
    // future resolves to the number cleared (clear_conversation: 1, or -1 if the
    // id is unknown; flush: the count). See process_control_ops().
    std::future<int> clear_conversation(const std::string& id);
    std::future<int> clear_all_conversations();

    // Why this server can no longer answer, or nullopt while it can (thread-safe):
    // the loop died on an exception, or the compute backend is latched
    // (engine/backend_latch.h) and the loop runs on, failing every request.
    // Not set by one request's failure, before run(), or by stop().
    std::optional<std::string> failure() const;

    // Get stats (thread-safe)
    const ServerStats& stats() const { return stats_; }

    // Requests waiting for a slot, read live under the queue's lock.
    uint64_t queue_depth() const { return request_queue_.size(); }

    // Start inference loop (blocks - run in dedicated thread)
    // Backstop: this runs as a bare std::thread, so an escaping exception is
    // std::terminate — the whole server dies with no diagnosis. Individual
    // failure modes are contained at their own call sites (prefill callbacks,
    // batched decode); this catches anything that got past them, reports it, and
    // stops the loop cleanly instead of aborting the process.
    void run();

    // Once the loop has exited nothing decodes again, so every request still
    // in a slot or in the queue is finished here with a named error. Without
    // this its HTTP thread waits in pop_blocking forever, and http.stop() then
    // waits on that thread: SIGTERM during a request never exited. That
    // includes the one a fatal exception caught between queue and slot.
    // Slots and KV are left as they are; the process is on its way out.
    void fail_unfinished(const std::string& why);

    void run_loop();

    // Sticky: a stop() that lands before run() has started still ends the loop
    // (run_loop's own running_ = true would otherwise erase it).
    void stop() {
        stop_requested_ = true;
    }

    bool is_running() const { return running_; }

private:
    // The decode steps that follow a prefill chunk which took `chunk_time`: a
    // fixed count, or (Config::prefill_decode_steps == 0) until decode has had
    // prefill_decode_share of chunk plus decode time. None when nothing decodes.
    void decode_between_chunks(std::chrono::nanoseconds chunk_time);

    void assign_requests_to_slots();

    // assign_to_slot with the slot being prefilled counted as active for
    // /health while the prefill runs (a long cold prefill otherwise reads as
    // "0 active, N queued" — a busy server that looks hung). activate_slot
    // recounts once the slot decodes; the line after the call recounts when
    // the request ended without one. Both ways a request reaches a slot go
    // through here: the idle wait in run_loop took the other path without the
    // count, so an idle server still read 0 active through its first prefill
    // (a 1-in-50 flake of ServerStats.ASlotBeingPrefilledCountsAsActive).
    void assign_counted(std::shared_ptr<InferenceRequest> req);

    // Slots decoding plus slots whose prefill job is in flight: /health's
    // active_slots counts both, as it counted a slot during a monolithic prefill.
    size_t busy_slot_count() const { return active_slot_ids_.size() + prefilling_ids_.size(); }
    void refresh_active_stat() { stats_.active_slots = busy_slot_count(); }

    // Interleaving is on, wired, and not defeated by --speculative (whose decode
    // step engages only with exactly one active slot and drives its own engine
    // calls: it keeps the monolithic prefill).
    bool interleave_active() const {
        return config_.prefill_interleave && prefill_begin_ && !speculative_decode_;
    }

    // A request the client gave up on while it was still queued: counted,
    // logged, and traced like every other outcome. It used to be popped and
    // dropped silently — the accounting gap behind "received > completed +
    // cancelled + timed_out" when a client abandons requests during a long
    // cold prefill on another slot.
    void finish_cancelled_queued(const std::shared_ptr<InferenceRequest>& req) {
        end_request(req, Outcome::Cancelled, "cancelled-queued");
    }

    // A cold request is about to overwrite a slot that still holds a warm
    // prefix (not its own earlier version): advance the eviction clock to that
    // slot's keep score, so prefixes kept longer than they are used age out.
    void note_cold_eviction(int slot_id);

    int find_free_slot();

    // See Slot::prior_age.
    void keep_prior_age(int slot_id);

    // ── Fast compaction (--fast-compaction, fast_compaction.h) ───────────────
    // A cold compaction request shares no prefix with anything, though a slot
    // holds its conversation. When an idle one does, `tokens` (the request as
    // sent) becomes that slot's stream up to the request's last history turn
    // plus one instruction turn, and the request goes on as a warm hit: rewind
    // the slot to `lcp`, prefill the rest. False = served as any other request;
    // the reason is logged. Logs carry counts and slot numbers, never text.
    bool use_conversation_slot(const InferenceRequest& req, std::vector<int32_t>& tokens,
                               int& slot_id, size_t& lcp, bool& rewind);

    // A plain text request eligible for warm chat-prefix reuse: the cache is on,
    // it carries no image (image KV splices placeholder ids — not token-prefix
    // reusable), and it is not routed to the disk system-prefix cache. The same
    // predicate gates slot routing (assign) and KV retention (release), so the
    // two never disagree about which slots are warm-managed.
    bool is_warm_text_request(const InferenceRequest& req) const;

    // On completion: retain this slot's KV as a warm prefix (warm text request)
    // or clear it (everything else — the stateless default). Retain records the
    // exact BOS-free token stream the slot materialized so the next turn can
    // reuse the longest matching prefix; the KV is left live and its position
    // pointer stays put. Reads slot.context_tokens — call BEFORE slot.reset().
    void release_slot_kv(int slot_id);

    // A pos-0 prefill (image / disk-cache / cold text) needs a clean slot. If a
    // previous warm turn retained KV here, drop it so the new prefill starts at
    // position 0 with no stale prefix underneath.
    void clear_retained_if_any(int slot_id);

    // The checkpoint policy in force: the flag's cap, or the legacy pair for a
    // KV-only recipe (its rewind is a KV cut, so saved positions add nothing).
    slot_ckpt::Policy checkpoint_policy() const;

    // Free the integration's checkpoint at `pos` of the slot (a no-op when no
    // drop callback is wired).
    void drop_checkpoint_at(int slot_id, size_t pos) {
        if (drop_checkpoint_) drop_checkpoint_(slot_id, pos);
    }

    // The slot's saved states go with its resident stream.
    void forget_checkpoints(int slot_id);

    // Where the slot's last prompt ended (0 = none): the near-copy test and the
    // trace's closest_checkpoint read this, as they read the single value before.
    size_t prompt_end_len(size_t slot_id) const;

    // Where the prompt's structure puts checkpoints (system end, opening end,
    // last-message start; each 0 = none, or the set is off). Read from the
    // message-end stop tokens, never from a fixed count.
    slot_ckpt::Marks prompt_marks(const std::vector<int32_t>& tokens) const;

    // A warm-text prefill of `part` (= the prompt's tokens[done, n)) at
    // start_pos, saving checkpoints when rewind is wired: the next turn of the
    // conversation re-sends the reply as text, which rarely re-tokenizes to the
    // generated ids, but this prompt — up to its last kCheckpointTail tokens —
    // stays its prefix, so the slot can rewind here. With --slot-checkpoints >= 3
    // the prefill also saves the end of the system prompt, the opening end, the
    // start of the last message (`marks`, 0 = none) and every 16384th token.
    // slot_ckpt::plan_prefill decides which;
    // nothing is placed before `done` (the part already in KV).
    int warm_prefill(int slot_id, const std::vector<int32_t>& part, int start_pos,
                     size_t done, const slot_ckpt::Marks& marks = {}, bool* deferred = nullptr);

    // The set after a prefill is the plan, minus any position the integration did
    // not save, plus the one it saved instead (a recipe that cannot split the
    // prefill saves once, at the end: the prompt end).
    void commit_plan(int slot_id, slot_ckpt::Plan& plan, const std::vector<size_t>& saved_at);

    // Queue the prefill as a job on the slot (interleaved prefill). The slot is
    // busy from here; prefill_step() runs its chunks and finish_prefill() ends it.
    void begin_deferred(int slot_id, const std::vector<int32_t>& part, int start_pos, size_t done,
                        const std::vector<size_t>& cuts, const slot_ckpt::Plan* plan);

    // Between two steps of a prefill job: save where the checkpoint plan saved,
    // and about every conv_store_step tokens. A store point adds no cut to the
    // prefill: it only copies the state between two engine calls.
    void conv_save_point(int slot_id);

    // The slot now holds tokens[0, at) from disk: from here it is a warm hit of
    // `at` tokens (reuse-boundary checkpoint, checkpoint plan, suffix job).
    std::unique_ptr<PrefillJob> conv_start_suffix(int slot_id, size_t at,
                                                  const std::vector<int32_t>& prompt);

    // Remove `role` from every entry of the slot; an entry left with no role is
    // dropped (legacy pair bookkeeping).
    void strip_role(int slot_id, unsigned role);

    // Install a freshly-prefilled request into its slot and deliver the first
    // token; on immediate completion (EOS / stop / max_tokens == 1) release the
    // slot. `tokens` is the FULL prompt stream the slot's KV now materializes
    // (warm or cold), so resident bookkeeping and usage counts are correct.
    // Shared tail of every prefill branch in assign_to_slot.
    void activate_slot(int slot_id, std::shared_ptr<InferenceRequest> req,
                       std::vector<int32_t>&& tokens, int first_token);

    // The slots a fork may copy from: those decoding a plain warm text request
    // right now. Their KV holds the prompt (context_tokens[0, prompt_n)) and
    // their checkpoints refer to that prompt, not to the retained stream of the
    // PREVIOUS turn that slot_resident_tokens_ still shows while they run.
    std::vector<ForkSource> fork_sources() const;

    // Save the slot's reuse-boundary checkpoint (hybrid recipes) just before a
    // warm request prefills its suffix, so a fork can later start from here.
    // A KV-only recipe has no recurrent state to save. Replaces the previous one.
    void note_reuse_boundary(int slot_id, size_t at);

    // Snapshot the active flag of every slot (for warm_prefix_pick, which is
    // decoupled from Slot so it stays pure and unit-testable).
    std::vector<char> slot_active_flags() const;

    // ── Warm conversational server: execution (--conversational) ─────────────
    // Fail a request fail-loud: a named error, queue finished, slot NOT
    // consumed. Counted, logged, and traced like every other outcome — a
    // request the server accepted must never vanish without a trace. Void so
    // callers can `return fail_request(...)`.
    void fail_request(const std::shared_ptr<InferenceRequest>& req,
                      const std::string& message, int slot_id = -1,
                      const char* where = "rejected");

    // Once the server has failed, a request ends with that reason and 503, not
    // with the one compute it happened to run into.
    void name_failure(InferenceRequest& req) const;

    // Opaque conversation id, "conv_"-prefixed so it never collides with the
    // kNewConversation create sentinel. Minted on the inference thread only.
    std::string mint_conversation_id();

    // Snapshot a completed conversational turn into its log + closer, KEEPING the
    // slot's KV live and bound (warm for the next turn). Same off-by-one as
    // release_slot_kv (resident == get_cache_pos - bos). Reads context_tokens, so
    // it runs BEFORE slot.reset().
    void release_conversation_turn(int slot_id);

    // A clear/flush op marshaled from an HTTP thread onto the inference thread;
    // its result resolves the caller's future (clear: 1 / -1 unknown; flush: count).
    struct ControlOp {
        enum class Type { ClearConversation, ClearAll } type;
        std::string id;
        std::promise<int> result;
    };

    // Enqueue a control op (HTTP thread) and return the future its result lands on.
    std::future<int> enqueue_control(ControlOp op);

    // Drain queued clear ops (inference thread, top of the run loop). Safe to
    // touch the registry + KV here — this thread solely owns them.
    void process_control_ops();

    // Drop one conversation: its registry entry, its slot binding, and (if the
    // slot is idle) its KV. If a turn is mid-flight on the slot, only unbind —
    // that generation's release becomes a no-op and the KV is cleared when the
    // slot is next reused. Returns 1, or -1 if the id is unknown.
    int do_clear_conversation(const std::string& id);

    // Flush every conversation; returns the count cleared.
    int do_clear_all_conversations();

    // Choose a slot for a Create / Rebuild (pos-0) prefill. Prefer a truly idle,
    // clean slot; else sacrifice an idle transparent resident; else evict the LRU
    // idle conversation (its log survives → ContinueRebuild later). The chosen
    // slot is unbound here; the caller's pos-0 prefill clears its KV. Returns -1
    // only if every slot is active (the run loop assigns only when one is idle).
    int pick_slot_for_conversation();

    // The conversational counterpart of assign_to_slot's text path: route a
    // request carrying a conversation_id through the registry (create / continue-
    // warm / rebuild / fail). Reuses prefill_ (append at get_cache_pos for warm;
    // pos 0 for create/rebuild) and activate_slot. Text only — caller gates on no
    // image. See docs/plan-warm-conversational-server.md.
    void assign_conversational_slot(std::shared_ptr<InferenceRequest> req);

    // The deferral tail of assign_to_slot: the request's prefill is a job on the
    // slot now. Bind the request to the slot (not active: it does not decode yet)
    // so cancel, timeout, the trace and a failure all find it.
    void park_prefilling(int slot_id, std::shared_ptr<InferenceRequest> req,
                         std::vector<int32_t>&& tokens, bool observe_bos);

    // End a cancelled or timed-out prefill. A warm-text request keeps what its
    // finished steps fed: the slot becomes an idle warm slot holding that part
    // of the prompt and the checkpoints saved inside it, so a resend prefills
    // only the rest. Everything else (cache off, or nothing fed) is cleared.
    void end_prefill_early(int slot_id);

    // How many prompt tokens a stopped prefill may leave resident; 0 = none,
    // clear the slot.
    size_t keepable_prefill_tokens(int slot_id);

    // Release a slot whose prefill FAILED: the engine stopped mid-compute, so
    // nothing in it can be trusted. Also the path for a stop that keeps nothing.
    void abort_prefill(int slot_id);

    // One prefill chunk for the next prefilling slot (prefill_pick). Cancel and
    // timeout are checked for every prefilling slot first, so a cancelled 60 K
    // prefill stops at the next chunk boundary instead of running to its end,
    // and is counted like any other cancelled / timed-out request.
    void prefill_step();

    // The job ran its last chunk: commit the checkpoint plan and start decoding,
    // exactly as the monolithic path does after its prefill call.
    void finish_prefill(int slot_id);

    // assigning_ holds the request while it is in no queue and no slot set, so a
    // fatal exception from here cannot strand its client (fail_unfinished).
    void assign_to_slot(std::shared_ptr<InferenceRequest> req);

    // What carrying out a placement leaves for the slot: the prompt as its KV
    // will hold it, and its first token, unless the prefill became a job
    // (deferred: prefill_step finishes it).
    struct Carried {
        std::vector<int32_t> tokens;
        int first_token = 0;
        bool deferred = false;
    };

    // What slot_choice::place reads of this server's state.
    slot_choice::PlacementInput placement_input(const InferenceRequest& req, bool warm_text,
                                                const std::vector<int32_t>& warm_tokens) const;

    // Decide where a request goes (slot_choice::place, pure), then carry it out
    // (one carry_* per route).
    void place_request(std::shared_ptr<InferenceRequest> req);

    bool carry_image(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out);

    bool carry_cached_text(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out);

    bool carry_stateless(const std::shared_ptr<InferenceRequest>& req, int slot_id, Carried& out);

    bool carry_restore(const std::shared_ptr<InferenceRequest>& req, int slot_id,
                       std::vector<session::ConvStore::Node>& chain, size_t offered, Carried& out);

    bool carry_fork(const std::shared_ptr<InferenceRequest>& req,
                    const slot_choice::Placement& place, Carried& out);

    bool carry_warm_hit(const std::shared_ptr<InferenceRequest>& req,
                        const slot_choice::Placement& place, Carried& out);

    void carry_cold(const std::shared_ptr<InferenceRequest>& req,
                    const slot_choice::Placement& place, Carried& out);

    // Record one generated token against a slot's request: deliver it to streaming
    // consumers, fold it into the canonical output_text, and decide whether the
    // request is now complete. Callers must set slot.tokens_generated to the count
    // including this token before calling. Returns true when generation is done;
    // the request's finish_reason is set on the boundary.
    bool deliver_token(Slot& slot, int token);
    // Positions the slot's context still has free (max_context minus the tokens
    // held, counting a leading BOS the KV has and context_tokens has not).
    // INT_MAX without a max_context.
    int context_room(const Slot& slot) const;
    // True when any active slot has kSpeculationEdge or fewer positions left.
    bool any_slot_near_context_edge() const;

    // ── The end of a request ─────────────────────────────────────────────────
    // Every accepted request ends here, once: the finish reason, the log and
    // trace lines, the token queue (its HTTP thread may then read the request)
    // and the counter. Delivered = deliver_token ended the reply and set the
    // reason (stop, length, repetition). Failed = the caller set error_message.
    enum class Outcome { Delivered, Cancelled, TimedOut, Failed };

    // A request a slot serves. The caller releases the slot afterwards.
    void end_request(Slot& slot, Outcome outcome, const char* where);

    // A request with no prefilled slot: refused, cancelled in the queue, failed
    // at shutdown.
    void end_request(const std::shared_ptr<InferenceRequest>& req, Outcome outcome,
                     const char* where, int slot_id = -1);

    void set_outcome(InferenceRequest& req, Outcome outcome) const;

    void close_request(InferenceRequest& req, Outcome outcome);

    // Charge a request for the scheduler step that began at `since`.
    void charge(InferenceRequest& req, std::chrono::nanoseconds since) const {
        req.charged += config_.awake_clock() - since;
    }

    // The request timeout, over charged time (see Config::request_timeout).
    bool request_timed_out(const InferenceRequest& req) const {
        return req.charged > config_.request_timeout;
    }

    // DEBUG: one line at every generation-end boundary, naming the reason and
    // the numbers that tell them apart — charged≈timeout ⇒ timed out (awake is
    // the time on a slot and runs past charged by the time spent waiting on
    // other slots; elapsed is wall time and runs past awake by however long the
    // machine slept);
    // gen==max_tokens ⇒ length; reason="stop" mid-sentence ⇒ an EOS/stop-seq
    // hit. If the server dies WITHOUT printing this first, the decode path threw.
    void log_slot_end(const Slot& slot, const char* where);

    // One line per finished request (deliver, stop, timeout, cancel — every
    // path through log_slot_end), plus every request that never reached a slot
    // (rejected, cancelled while queued, failed at shutdown — log_request_end,
    // traced with slot -1 and no materialized tokens). The path is checked at
    // startup (fail-loud); a write that fails later is reported on stderr and
    // serving goes on — a full disk must not take down the user's server.
    void write_request_trace(const Slot& slot, const char* where);

    // The core writer, shared with the slot-less requests above. Every field
    // keeps its meaning; a request that never started (no started_at) has no
    // prefill, and its whole life is queue time.
    void write_request_trace(const std::shared_ptr<InferenceRequest>& req,
                             int slot_id, size_t prompt_n,
                             const std::vector<int32_t>& context_tokens,
                             int generated, const char* where);

    // The [server-stop] line + trace line for a request that never reached a
    // slot: the same visibility every slot-served request gets, so no accepted
    // request can end without a line in the log and in --request-trace.
    void log_request_end(const std::shared_ptr<InferenceRequest>& req,
                         int slot_id, const char* where);

    void decode_step();

    // Edge-triggered operator log: prints once when the engine ENTERS a
    // fallback stretch (was speculating, now isn't — or never got to start),
    // and stays silent while it continues, however many steps that takes.
    // decode_step() clears the latch the moment speculation resumes, so a
    // later re-entry logs again. This is a policy choice (batch axes don't
    // compose past one slot, or a grammar request), not an error: the
    // request is served correctly by the batched path either way.
    void log_speculative_fallback(const std::string& reason);

    void count_copy_pass(int slot_id, bool shared);

    // Copy speculation's step, when exactly one eligible slot is decoding.
    // False => nothing was done and the batched path takes this step (also for
    // a cancelled or timed-out request, so it ends there like any other).
    bool copy_speculate_step();

    // Copy speculation's step for every decoding slot at once. False => nothing
    // was done (too many slots, a cancelled or timed-out one, or no draft worth
    // verifying) and the batched path takes the step.
    bool copy_speculate_batch_step();

    // One speculative decode step for the single active slot (decode_step()
    // has already confirmed eligibility). Delivers 0..K+1 tokens through the
    // same deliver_token() every other path uses, so termination (stop token,
    // stop string, grammar, max_tokens) is decided identically regardless of
    // how many tokens a step produces.
    void decode_step_speculative(int slot_id);

    Config config_;
    RequestQueue request_queue_;
    std::vector<Slot> slots_;
    std::set<int> active_slot_ids_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    mutable std::mutex failure_mutex_;
    std::string loop_error_;   // why run() died; empty otherwise
    std::shared_ptr<InferenceRequest> assigning_;   // see assign_to_slot
    TurnTextFunc turn_text_;                        // --fast-compaction
    int32_t turn_start_ = -1;
    ServerStats stats_;

    // Callbacks
    TokenizeFunc tokenize_;
    TokenizeFunc raw_tokenize_;   // no-template variant (skip_template requests)
    DetokenizeFunc detokenize_;
    PrefillFunc prefill_;
    PrepareSlotFunc prepare_slot_;  // optional; per-slot sampler/grammar setup
    SlotCompleteFunc slot_complete_;  // optional; grammar accepting-state stop
    MultimodalPrefillFunc multimodal_prefill_;  // optional; image requests only
    CachedTextPrefillFunc cached_text_prefill_;  // optional; text prefix-cache path
    BatchedDecodeFunc batched_decode_;
    ClearSlotFunc clear_slot_;
    GetCachePosFunc get_cache_pos_;   // engine KV append position (chat prefix cache)
    CheckpointedPrefillFunc checkpointed_prefill_;  // prompt-end rewind (chat prefix cache, P5)
    RewindSlotFunc rewind_slot_;
    DropCheckpointFunc drop_checkpoint_;  // optional: frees one saved checkpoint
    PrefillBeginFunc prefill_begin_;      // optional: resumable text prefill (interleave)
    std::set<int> prefilling_ids_;        // slots whose prefill job is in flight
    uint64_t prefill_order_ = 0;          // next PendingPrefill::order
    std::unique_ptr<SlotStore> store_;   // --conv-store; null = off
    IsStopTokenFunc is_stop_token_;
    SpeculativeDecodeFunc speculative_decode_;      // optional; --speculative
    CopySpeculateFunc copy_speculate_;              // optional; --speculative suffix on Qwen4
    CopySpeculateBatchFunc copy_speculate_batch_;   // optional; several slots, one pass
    DraftCountFunc draft_count_;                    // optional; the trace's per-request counts
    size_t copy_batch_max_slots_ = 0;
    SpeculativeEligibleFunc speculative_eligible_;  // optional; false => grammar active
    // Edge-triggered latch for log_speculative_fallback: true once the
    // operator has been told about the CURRENT fallback stretch, reset the
    // moment speculation resumes. Inference-thread-only, like everything else
    // decode_step() touches.
    bool spec_fallback_logged_ = false;

    // Warm chat-prefix cache (Config::chat_prefix_cache). Per slot: the exact
    // BOS-free token stream the slot's KV currently materializes ([0,pos) minus
    // any leading BOS), or empty if the slot's KV is clear. Retained across
    // requests so the next turn of a conversation reuses the longest matching
    // prefix. Never consulted while a slot is active.
    std::vector<std::vector<int32_t>> slot_resident_tokens_;
    // GreedyDual-Size keep score per slot (eviction_clock_ + retained tokens at
    // its last release_slot_kv): which idle warm slot a cold request evicts —
    // the lowest (cold_slot_pick). The clock rises to each evicted score.
    std::vector<uint64_t> slot_keep_score_;
    // When each slot was last released (its idleness weighs how likely its
    // stream is to return; see warm_prefix_pick_set).
    std::vector<std::chrono::steady_clock::time_point> slot_released_at_;
    uint64_t eviction_clock_ = 0;
    // Per slot: the recurrent-state checkpoints saved for it (positions and
    // roles; the states live in the integration, keyed by the same positions).
    // Every position is ≤ the resident's length; reset wherever the resident is
    // dropped (forget_checkpoints). See slot_checkpoints.h.
    std::vector<std::vector<slot_ckpt::Entry>> slot_ckpts_;
    ForkSlotFunc fork_slot_;
    SaveBoundaryFunc save_boundary_;
    bool fork_kv_only_ = false;
    // Leading-BOS count the prefill prepends at pos 0 (0 for Qwen, 1 for Gemma
    // -it). Model-global, so captured once at the first cold prefill:
    // get_cache_pos - prefilled_token_count. Used to retain EXACTLY the
    // materialized KV (resident) so a turn's suffix appends without a position
    // skip. -1 = not yet observed.
    int kv_bos_count_ = -1;

    // ── Warm conversational server state (Config::conversational) ────────────
    // Separate from slot_resident_tokens_ (the transparent handle-free path):
    // different lifecycle (explicit handle, chat.cpp reasoning-retention,
    // warm != cold), so NOT unified (CLAUDE.md parameterize-or-split). A
    // conversation is an opaque minted id owning a token log + a slot binding.
    struct Conversation {
        // BOS-free materialized token stream of every COMPLETED turn so far
        // (scaffolds retained), EXCLUDING the last turn's closer (see
        // last_closer). prefill(log, 0) rebuilds the conversation's KV exactly.
        std::vector<int32_t> log;
        // Slot currently holding this conversation's warm KV, or -1 if evicted
        // (the next turn rebuilds from log). A warm hit appends the delta here.
        int slot = -1;
        // The stop token the last turn ended on (the assistant turn's
        // end-of-turn marker), re-fed as the FIRST delta token next turn so the
        // KV closes the prior turn before the new one. -1 = the last turn had no
        // clean closer (length / stop-string) → not delta-continuable, the next
        // continue fails loud and the client resends full history.
        int last_closer = -1;
        std::chrono::steady_clock::time_point last_used;
    };
    std::unordered_map<std::string, Conversation> conversations_;
    // Which conversation owns each slot's retained KV (empty = none /
    // transparent-managed). Lets a slot-stealing request evict the prior owner.
    std::vector<std::string> slot_conversation_;
    // RNG for opaque conversation ids (inference-thread only).
    std::mt19937_64 conv_rng_{std::random_device{}()};

    // Control-op queue (ControlOp defined above) marshaling clear/flush from HTTP
    // threads onto the inference thread, which solely owns the registry + KV.
    // Drained in process_control_ops() at the top of the run loop.
    std::queue<ControlOp> control_queue_;
    std::mutex control_mutex_;
};

}  // namespace qinf
