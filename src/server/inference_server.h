#pragma once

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

#include "fast_compaction.h"
#include "slot_checkpoints.h"
#include "engine/backend_latch.h"
#include "engine/expert_read_latch.h"
#include "session/conv_store.h"

namespace qinf {

// Time the machine was awake, as a monotonic count. The request timeout reads
// this clock and no other: std::chrono::steady_clock keeps counting through
// system sleep on macOS (it is mach_continuous_time), so a lid closed for ten
// minutes timed out every request in flight at the next wake. CLOCK_UPTIME_RAW
// stops while the machine sleeps; on Linux CLOCK_MONOTONIC already does.
inline std::chrono::nanoseconds awake_clock_now() {
#if defined(__APPLE__)
    return std::chrono::nanoseconds(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return std::chrono::seconds(ts.tv_sec) + std::chrono::nanoseconds(ts.tv_nsec);
#endif
}

// The finish reason a client sees. "repetition" (a generation that fell into a
// verbatim loop, see InferenceServer::tail_is_verbatim_loop) and "timeout" both
// mean the answer was cut off, which OpenAI calls "length". Every other reason
// passes through unchanged. A client must know the word: Qwen Code 0.29.9 maps
// an unknown reason to UNSPECIFIED and takes the cut reply as complete, while on
// "length" it says the reply was truncated and continues it. The log, the trace
// and the stats keep the internal reason.
inline std::string client_finish_reason(const std::string& internal) {
    return internal == "repetition" || internal == "timeout" ? std::string("length") : internal;
}

// Forward declarations - these come from your existing codebase
class Model;
class Qwen3ForwardPass;
class SimpleKVCache;
class Tokenizer;
class GreedySampler;

// =============================================================================
// TokenQueue: Per-request token delivery (HTTP handler blocks on this)
// =============================================================================
struct TokenQueue {
    static constexpr int QUEUE_END = -1;  // Sentinel for completion

    void push(int token_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        tokens_.push(token_id);
        cv_.notify_one();
    }

    void finish() {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
        cv_.notify_one();
    }

    bool finished() {
        std::lock_guard<std::mutex> lock(mutex_);
        return finished_;
    }

    // Returns token_id, or QUEUE_END when done
    int pop_blocking() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return !tokens_.empty() || finished_; });
        if (tokens_.empty()) return QUEUE_END;
        int token = tokens_.front();
        tokens_.pop();
        return token;
    }

    // pop_blocking that gives up after `wait` (nullopt): a stream has other
    // things to do while its request is queued or prefilling.
    std::optional<int> pop_for(std::chrono::milliseconds wait) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!cv_.wait_for(lock, wait, [this] { return !tokens_.empty() || finished_; }))
            return std::nullopt;
        if (tokens_.empty()) return QUEUE_END;
        int token = tokens_.front();
        tokens_.pop();
        return token;
    }

    // Non-blocking version, returns false if nothing available
    bool try_pop(int& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (tokens_.empty()) {
            if (finished_) {
                out = QUEUE_END;
                return true;
            }
            return false;
        }
        out = tokens_.front();
        tokens_.pop();
        return true;
    }

private:
    std::queue<int> tokens_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool finished_ = false;
};

// =============================================================================
// InferenceRequest: Submitted by HTTP handlers
// =============================================================================
struct InferenceRequest {
    std::string prompt;
    int max_tokens = 256;
    // Sampling controls (per request → built into a per-slot sampler at assign
    // time). temperature 0 => greedy (deterministic argmax, byte-identical to the
    // pre-sampling server). temperature > 0 => TemperatureSampler with
    // top_k/top_p/min_p; `seed` >= 0 makes that draw stream reproducible (OpenAI
    // `seed`), < 0 leaves it random_device-seeded. The routes fill these from the
    // body through sampling/sampling_defaults.h (request, then the GGUF's
    // recommended values, then these struct defaults), so what a request really
    // used is what is stored here and what the request trace records.
    float temperature = 0.0f;  // 0 = greedy
    float top_p = 0.95f;       // nucleus cutoff (temperature path only)
    int   top_k = 40;          // top-k cutoff (temperature path only)
    float min_p = 0.0f;        // keep p >= min_p * p_max; 0 = off (temperature path only)
    float repetition_penalty = 1.0f;  // 1 = off
    long long seed = -1;       // >=0 => reproducible; <0 => non-deterministic
    // Optional GBNF grammar for constrained (structured) output. Empty => no
    // constraint. When set (text requests only), the slot's sampler masks logits
    // to grammar-valid tokens each step and generation ends when the grammar
    // reaches an accepting state. A parse failure is a fail-loud request error.
    std::string grammar;
    std::vector<std::string> stop;  // Optional: generation ends before first match
    // Token ids the slot's sampler must never return (tool_choice "none" bans
    // the tool format's call opener). Empty for every other request. A slot
    // with bans does not speculate (drafts bypass the sampler).
    std::vector<int32_t> banned_tokens;
    // Reasoning gate for `grammar` (tool_choice "required" / a named function):
    // the grammar does not apply between these two token ids (the model's
    // reasoning block). -1 = no gate. See Sampler::set_grammar_gate.
    int32_t grammar_gate_opener = -1;
    int32_t grammar_gate_closer = -1;
    bool    grammar_gate_start_inside = false;
    bool skip_template = false;  // true => `prompt` is ALREADY fully templated
                                 // (e.g. a rendered <|im_start|> chat conversation
                                 // from /v1/chat/completions); tokenize it raw
                                 // instead of wrapping it as a single user turn.
                                 // Default false keeps /v1/completions unchanged.

    // Decoded image payloads (raw PNG/JPEG/… bytes). Empty for every text-only request, so
    // the text path is byte-identical. When non-empty, `prompt` has already had
    // the projector's image marker rendered into the turn, and the server routes
    // this request through the multimodal prefill callback (which tokenizes,
    // expands the marker into the soft-token span, encodes the image, splices the
    // soft tokens, and prefills). Only /v1/chat/completions populates this;
    // /v1/completions never does.
    std::vector<std::vector<uint8_t>> image_bytes;

    // Optional content-keyed prefix-cache hint (text path, server §1 decision A
    // follow-on). When non-empty, this is the ALREADY-TEMPLATED leading prefix
    // of `prompt` (the system-turn block) whose KV is a recurring, cacheable
    // unit — the route fills it from the system message so a recurring system
    // prompt skips its prefill on a cache HIT. Empty => no prefix caching (the
    // request prefills its whole prompt fresh, unchanged). Only consulted when
    // the server has a text prefix cache wired AND this is a text request
    // (image requests use the multimodal path instead). Transparent: a HIT is
    // byte-identical to a full re-prefill, version-gated fail-loud.
    std::string cacheable_prefix_text;

    // Conversation continuation handle (--conversational). INPUT: the client's
    // conversation_id, or empty for a new/stateless request. OUTPUT: on a CREATE
    // the engine writes the minted id here and the route returns it. A non-empty
    // id means "continue this conversation" — the engine appends the rendered
    // delta to the conversation's retained KV instead of prefilling whole. An
    // unknown/closed id is fail-loud (resend full history). Text path only.
    std::string conversation_id;

    std::shared_ptr<TokenQueue> token_queue = std::make_shared<TokenQueue>();
    std::atomic<bool> cancelled{false};

    // Outputs set by the inference thread. These are written before
    // token_queue->finish(), so the happens-before edge of the queue mutex makes
    // them safe to read once the HTTP handler observes QUEUE_END.
    int         prompt_tokens     = 0;   // Tokens in the (templated) prompt
    int         completion_tokens = 0;   // Tokens generated so far
    std::string output_text;             // Canonical completion (stop-truncated)
    std::string finish_reason;           // "stop" | "length" | "repetition" | "timeout" | "cancelled" | "error"
    std::string error_message;           // Non-empty => fail-loud: request rejected with a named reason
    int         error_status = 0;        // HTTP status for error_message; 0 => the route's 413 (a refused request)

    // Timing info (set by server)
    std::chrono::steady_clock::time_point submitted_at;
    std::chrono::steady_clock::time_point started_at;
    // started_at on the awake clock (awake_clock_now), for the [server-stop]
    // line's awake= figure. steady_clock above stays for the trace and logs.
    std::chrono::nanoseconds started_awake{0};
    // Time of the scheduler steps this request took part in, on the awake
    // clock: what the request timeout measures (request_timed_out). Written by
    // the inference thread only.
    std::chrono::nanoseconds charged{0};

    // --request-trace bookkeeping, written by the inference thread. Counts and
    // routing only, never content: how the prompt was served and when.
    struct Trace {
        const char* route = "stateless";  // see InferenceServer::write_request_trace
        size_t reused = 0;                // prompt tokens served from a slot's cache
        int    closest_slot = -1;         // warm MISS: slot sharing the longest prefix
        size_t closest_matched = 0;       //   ...how many leading tokens it shares
        size_t closest_checkpoint = 0;    //   ...where that slot's last prompt ended
        std::chrono::steady_clock::time_point prefilled_at;  // first token sampled
        // Decode steps this request was in: with a draft, or without one
        // (batched steps and plain rows of a shared pass). Copy speculation
        // only fills the other three; the verify/rewind loop counts nothing.
        uint32_t drafted_steps = 0, undrafted_steps = 0;
        uint32_t tokens_drafted = 0, tokens_accepted = 0;
        uint32_t multi_slot_passes = 0;   // passes shared with another slot
        // The part of the three counts above that came from a drafter model
        // (--speculative dflash).
        uint32_t drafter_steps = 0, drafter_drafted = 0, drafter_accepted = 0;
    } trace;

    // --fast-compaction: set by the chat route for a client's compaction request
    // (fast_compaction.h). Shared: the route has already closed the prompt's
    // think block. Cold: the scheduler looks for the slot that holds its
    // history; `compaction_user_parts` are the content arrays of its user
    // messages, which the rendered prompt no longer shows.
    qinf::compaction::Kind compaction = qinf::compaction::Kind::None;
    std::vector<std::vector<std::string>> compaction_user_parts;
};

// =============================================================================
// RequestQueue: Thread-safe queue for incoming requests
// =============================================================================
struct RequestQueue {
    // False once close() has run: nothing would ever pop the request, and the
    // HTTP thread would wait on its token queue forever.
    bool push(std::shared_ptr<InferenceRequest> req) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) return false;
        queue_.push(std::move(req));
        cv_.notify_one();
        return true;
    }

    // Refuse further pushes and hand back what was still queued, so the
    // stopping inference thread can finish each one.
    std::vector<std::shared_ptr<InferenceRequest>> close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        std::vector<std::shared_ptr<InferenceRequest>> left;
        while (!queue_.empty()) {
            left.push_back(std::move(queue_.front()));
            queue_.pop();
        }
        return left;
    }

    std::shared_ptr<InferenceRequest> pop_or_wait(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!cv_.wait_for(lock, timeout, [this] { return !queue_.empty(); })) {
            return nullptr;
        }
        auto req = std::move(queue_.front());
        queue_.pop();
        return req;
    }

    bool try_pop(std::shared_ptr<InferenceRequest>& out) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

private:
    std::queue<std::shared_ptr<InferenceRequest>> queue_;
    bool closed_ = false;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
};

// =============================================================================
// PrefillJob: one text prefill, resumable (prefill interleaved with decode)
// =============================================================================
// The integration owns the engine calls; the scheduler only asks for the next
// one. Each step() is one engine call (one chunk of at most
// ForwardPassBase::kPrefillChunk tokens, or a checkpoint save before it) taken
// under the integration's model lock and released again, so the scheduler can
// run a batched decode step, or another request's chunk, between two steps.
// The calls and their chunk offsets are exactly those of the monolithic
// prefill (server/prefill_plan.h), so the numerics do not change.
struct PrefillJob {
    virtual ~PrefillJob() = default;
    // Run the next chunk. true = the prompt is fully prefilled (first_token() is
    // valid). Throws, naming the slot, on an engine failure.
    virtual bool step() = 0;
    virtual int first_token() const = 0;
    // BOS-free positions at which checkpoints were saved (complete after the last step).
    virtual std::vector<size_t> saved_at() const = 0;
    // Prompt tokens the remaining steps still feed (the scheduler runs the job
    // with the fewest left first).
    virtual size_t remaining_tokens() const = 0;
    // BOS-free prompt tokens the slot's state holds after the steps run so far,
    // the reused prefix it started from included. Between two steps every state
    // of the slot (KV, recurrent, host-side) is that of exactly these tokens:
    // the next step continues from them, so a later request can too.
    virtual size_t resident_tokens() const = 0;
};

// What a slot remembers while its prefill is in flight.
struct PendingPrefill {
    std::unique_ptr<PrefillJob> job;
    bool plan_valid = false;        // a checkpoint plan to commit when the job ends
    slot_ckpt::Plan plan;
    bool observe_bos = false;       // a cold pos-0 prefill: learn the leading-BOS count
    size_t chunks = 0;              // steps run so far
    uint64_t order = 0;             // assignment order: the older job wins a tie
    size_t last_stored = 0;         // conversation store: the position last saved
};

// =============================================================================
// Slot: Tracks state for one active generation
// =============================================================================
struct Slot {
    int slot_id = -1;
    std::shared_ptr<InferenceRequest> request;
    std::vector<int32_t> context_tokens;  // Full context including prompt
    int last_token = 0;
    int tokens_generated = 0;
    bool active = false;
    // The slot holds a request whose prefill is still running in chunks (see
    // PrefillJob). Not `active` (it does not decode yet) but not free either.
    bool prefilling = false;
    std::unique_ptr<PendingPrefill> pf;
    bool busy() const { return active || prefilling; }
    // The stop token this turn ended on (a clean turn closer for conversational
    // continuation), or -1 if it ended on length / stop-string / grammar.
    int end_token = -1;
    // True when `last_token` was drafted/verified by a PRIOR speculative step
    // but never delivered — the engine's analogue of the CLI printing
    // next_token_id at the top of each loop iteration before feeding it
    // onward (cli/complete.cpp). decode_step_speculative() delivers it (via
    // deliver_token, same as every other path) before feeding it back through
    // the model. False for every non-speculative token: the batched path and
    // a slot's first token (activate_slot) always deliver immediately, so
    // last_token is already part of context_tokens by the time it's read.
    bool last_token_pending = false;
    // --token-log bookkeeping. prompt_n marks how much of context_tokens was
    // prompt at slot start (context_tokens may grow past it); generated_ids
    // accumulates exactly what this request emitted.
    size_t prompt_n = 0;
    std::vector<int32_t> generated_ids;
    // A fast compaction answers from a conversation the client is about to
    // rewrite: the slot's keep score and release time stay what they were.
    std::optional<std::pair<uint64_t, std::chrono::steady_clock::time_point>> prior_age;

    void reset() {
        request.reset();
        context_tokens.clear();
        last_token = 0;
        tokens_generated = 0;
        active = false;
        prefilling = false;
        pf.reset();
        end_token = -1;
        last_token_pending = false;
        prompt_n = 0;
        generated_ids.clear();
        prior_age.reset();
    }
};

// =============================================================================
// ServerStats: Observable metrics
// =============================================================================
struct ServerStats {
    // Accounting invariant: every request submit() accepted ends under
    // exactly one outcome — requests_received == completed + cancelled +
    // timed_out + repetition + failed. failed covers the requests that were
    // accepted but ended in a named error (rejected before a slot ran, failed
    // at shutdown, decode compute failure); they are neither a completion, a
    // client cancel, nor a timeout. repetition is a generation the runaway
    // guard ended because it fell into a verbatim loop: not a completion (the
    // answer is cut off), not a timeout (it was stopped early on purpose).
    std::atomic<uint64_t> requests_received{0};
    std::atomic<uint64_t> requests_completed{0};
    std::atomic<uint64_t> requests_cancelled{0};
    std::atomic<uint64_t> requests_timed_out{0};
    std::atomic<uint64_t> requests_repetition{0};
    // --conv-store: restores from disk, the tokens they brought back, nodes that
    // could not be read (dropped) and states that could not be copied.
    std::atomic<uint64_t> conv_restores{0};
    std::atomic<uint64_t> conv_restored_tokens{0};
    std::atomic<uint64_t> conv_load_errors{0};
    std::atomic<uint64_t> conv_capture_errors{0};
    std::atomic<uint64_t> conv_skipped_small{0};   // saves not made: see conv_save
    std::atomic<uint64_t> requests_failed{0};
    std::atomic<uint64_t> tokens_generated{0};
    std::atomic<uint64_t> active_slots{0};
    // Queue depth is not a stat copy: a copy written after push() raced the
    // scheduler's pop and could stay stale at 1 on an idle server. Read the
    // live queue with InferenceServer::queue_depth().
};

// =============================================================================
// InferenceServer: Main server class (runs inference loop in dedicated thread)
// =============================================================================
class InferenceServer {
public:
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
    // Slot fork (--chat-prefix-cache, on unless --no-slot-fork).
    // Which saved state a fork restores into the destination slot.
    //   KvOnly        the recipe keeps no recurrent state (every Gemma): the KV
    //                 rows [0, rows) are the whole state, any `rows` will do.
    //   PromptEnd     the source's prompt-end checkpoint (save in prefill).
    //   ReuseBoundary the source's reuse-boundary checkpoint: the state before
    //                 the suffix its current request prefilled (save_boundary).
    //   Checkpoint    any other entry of the source's set (system end, periodic,
    //                 an older prompt end or boundary).
    enum class ForkFrom { KvOnly, PromptEnd, ReuseBoundary, Checkpoint };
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

    InferenceServer(const Config& config)
        : config_(config), slots_(config.max_slots),
          slot_resident_tokens_(config.max_slots),
          slot_keep_score_(config.max_slots, 0),
          slot_released_at_(config.max_slots, std::chrono::steady_clock::now()),
          slot_ckpts_(config.max_slots), conv_held_(config.max_slots) {
        if (config.prefill_decode_steps > kMaxPrefillDecodeSteps)
            throw std::invalid_argument(
                "parameter 'prefill_decode_steps': expected 0 (by time share) or an integer in [1, " +
                std::to_string(kMaxPrefillDecodeSteps) + "], actual " +
                std::to_string(config.prefill_decode_steps));
        if (!(config.prefill_decode_share > 0.0 && config.prefill_decode_share < 1.0))
            throw std::invalid_argument(
                "parameter 'prefill_decode_share': expected a number in (0, 1), actual " +
                std::to_string(config.prefill_decode_share));
        if (config.slot_checkpoints < 1 ||
            config.slot_checkpoints > slot_ckpt::Policy::kMaxCap)
            throw std::invalid_argument(
                "parameter 'slot_checkpoints': expected an integer in [1, " +
                std::to_string(slot_ckpt::Policy::kMaxCap) + "], actual " +
                std::to_string(config.slot_checkpoints));
        slot_conversation_.resize(config.max_slots);
        for (int i = 0; i < config.max_slots; ++i) {
            slots_[i].slot_id = i;
        }
    }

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
    void set_copy_speculate_batch(CopySpeculateBatchFunc fn, size_t max_slots) {
        copy_speculate_batch_ = std::move(fn);
        copy_batch_max_slots_ = max_slots;
    }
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
    struct ConvPieces { std::vector<uint8_t> rows, state; };
    using ConvCaptureFunc = std::function<ConvPieces(int slot_id, size_t begin, size_t end)>;
    using ConvLoadFunc = std::function<void(int slot_id, size_t begin,
                                            const std::vector<int32_t>& tokens,
                                            const std::vector<uint8_t>& rows,
                                            const std::vector<uint8_t>* state)>;
    void set_conv_store(std::shared_ptr<session::ConvStore> store, ConvCaptureFunc capture,
                        ConvLoadFunc load) {
        conv_store_ = std::move(store);
        conv_capture_ = std::move(capture);
        conv_load_ = std::move(load);
    }
    const session::ConvStore* conv_store() const { return conv_store_.get(); }

    void set_prompt_checkpoint(CheckpointedPrefillFunc prefill, RewindSlotFunc rewind,
                               DropCheckpointFunc drop = nullptr) {
        checkpointed_prefill_ = std::move(prefill);
        rewind_slot_ = std::move(rewind);
        drop_checkpoint_ = std::move(drop);
    }
    // Slot fork seam. kv_only = the recipe has no recurrent state (then
    // save_boundary is never called and a fork may cut at any row). Optional:
    // unset, or Config::slot_fork off, leaves every request's routing as before.
    void set_prefill_interleave(PrefillBeginFunc begin) { prefill_begin_ = std::move(begin); }
    void set_slot_fork(ForkSlotFunc fork, SaveBoundaryFunc save_boundary, bool kv_only) {
        fork_slot_ = std::move(fork);
        save_boundary_ = std::move(save_boundary);
        fork_kv_only_ = kv_only;
    }
    void set_is_stop_token(IsStopTokenFunc fn) { is_stop_token_ = std::move(fn); }
    // --fast-compaction: what the slot search of a cold compaction request needs.
    // `text` decodes a run of token ids, special tokens kept; `turn_start` is the
    // id of <|im_start|>. Unset: cold requests are served as any other.
    using TurnTextFunc = std::function<std::string(const int32_t*, size_t)>;
    void set_turn_text(TurnTextFunc text, int32_t turn_start) {
        turn_text_ = std::move(text);
        turn_start_ = turn_start;
    }
    // Room a matched slot must have left for the summary (or max_tokens, if less).
    static constexpr size_t kCompactionReplyReserve = 8192;

    // Result of warm slot selection: the chosen slot and how many of its
    // retained tokens are reused (lcp). lcp > 0 ⇒ warm hit (append the suffix);
    // lcp == 0 ⇒ cold (prefill the whole prompt). slot_id == -1 ⇒ no free slot.
    // rewind ⇒ the hit is the slot's prompt-end checkpoint, not its whole
    // retained stream: restore it and cut the KV back to lcp before appending.
    struct WarmPick { int slot_id; size_t lcp; bool rewind = false; bool superseded = false; };
    // Loss weights of warm_prefix_pick_set, out of kLossScale.
    static constexpr long long kLossScale = 60, kLossLive = 20, kLossDead = 3;
    static constexpr double kLiveWithinS = 120.0;

    // Prefix-aware slot routing (pure; unit-tested in test_inference_server.cpp).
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
    static WarmPick warm_prefix_pick(
            const std::vector<std::vector<int32_t>>& residents,
            const std::vector<char>& active,
            const std::vector<int32_t>& tokens,
            const std::vector<size_t>& checkpoints = {},
            const std::vector<uint64_t>& keep_score = {}) {
        std::vector<std::vector<size_t>> sets(checkpoints.size());
        for (size_t i = 0; i < checkpoints.size(); ++i)
            if (checkpoints[i] > 0) sets[i].push_back(checkpoints[i]);
        return warm_prefix_pick_set(residents, active, tokens, sets, checkpoints, keep_score);
    }

    // The same pick over a SET of checkpoints per slot (--slot-checkpoints):
    // `sets[i]` holds every BOS-free position slot i can restore (empty = none),
    // `prompt_ends[i]` where its last prompt ended (the near-copy test of
    // superseded_slot_pick). A request whose longest common prefix with slot i's
    // retained stream is L restores the DEEPEST checkpoint at or below L (and
    // below the request's own length: a suffix must remain); a whole-stream
    // hit still wins when the whole stream is the prefix. The first slot wins a tie.
    static WarmPick warm_prefix_pick_set(
            const std::vector<std::vector<int32_t>>& residents,
            const std::vector<char>& active,
            const std::vector<int32_t>& tokens,
            const std::vector<std::vector<size_t>>& sets,
            const std::vector<size_t>& prompt_ends = {},
            const std::vector<uint64_t>& keep_score = {},
            const std::vector<double>& idle_s = {}) {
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
    static int prefill_pick(const std::vector<PrefillCandidate>& c) {
        int best = -1;
        for (size_t i = 0; i < c.size(); ++i)
            if (best < 0 || c[i].remaining < c[best].remaining ||
                (c[i].remaining == c[best].remaining && c[i].order < c[best].order))
                best = static_cast<int>(i);
        return best < 0 ? -1 : c[best].slot_id;
    }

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
        std::vector<size_t> checkpoints;  // every other position it can fork at (--slot-checkpoints)
    };
    struct ForkPick {
        int src = -1;                // -1 = no fork
        size_t at = 0;               // tokens reused (BOS-free)
        size_t matched = 0;          // tokens the request shares with src's prompt
        ForkFrom from = ForkFrom::KvOnly;
    };
    static ForkPick slot_fork_pick(const std::vector<ForkSource>& sources, int dst,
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
    static int superseded_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                                    const std::vector<char>& active,
                                    const std::vector<int32_t>& tokens,
                                    const std::vector<size_t>& checkpoints = {}) {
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

    // True iff v[begin..end) ends in a verbatim loop under the rule above.
    // Work is bounded: per period p it compares backwards from the end and
    // stops at the first mismatch or after max(kLoopMinSpan, 8p) tokens, so
    // one call touches at most 512 * 4096 tokens, and normal text mismatches
    // at the first comparison of almost every p.
    static bool tail_is_verbatim_loop(const std::vector<int32_t>& v, size_t begin) {
        const size_t end = v.size();
        if (end < begin + kLoopMinSpan) return false;
        const size_t n = end - begin;
        for (size_t p = 1; p <= kLoopMaxPeriod; ++p) {
            const size_t span = std::max(kLoopMinSpan, kLoopMinRepeats * p);
            if (n < span) break;  // larger periods need even more tokens
            // v[i] == v[i - p] for the last span - p positions <=> the last
            // `span` tokens are one block of p repeated span / p times.
            size_t i = end;
            const size_t stop = end - (span - p);
            while (i > stop && v[i - 1] == v[i - 1 - p]) --i;
            if (i == stop) return true;
        }
        return false;
    }

    // ── --request-trace (pure parts unit-tested) ─────────────────────────────
    static constexpr size_t kTraceBlock = 256;

    // FNV-1a over the token ids, emitted after every full `block` tokens: equal
    // k-th hashes mean the two prompts agree on their first (k+1)*block tokens.
    static std::vector<uint64_t> prefix_block_hashes(const std::vector<int32_t>& tokens,
                                                     size_t n, size_t block) {
        std::vector<uint64_t> out;
        uint64_t h = 1469598103934665603ull;
        n = std::min(n, tokens.size());
        for (size_t i = 0; i < n; ++i) {
            const uint32_t v = static_cast<uint32_t>(tokens[i]);
            for (int b = 0; b < 4; ++b) {
                h ^= (v >> (8 * b)) & 0xffu;
                h *= 1099511628211ull;
            }
            if (block > 0 && (i + 1) % block == 0) out.push_back(h);
        }
        return out;
    }

    // Hash of the whole first n tokens (same FNV-1a), for exact-repeat checks.
    static uint64_t prompt_hash(const std::vector<int32_t>& tokens, size_t n) {
        const auto all = prefix_block_hashes(tokens, std::min(n, tokens.size()),
                                             std::min(n, tokens.size()));
        return all.empty() ? 0 : all.back();
    }

    struct TraceLine {
        long long t_ms = 0;            // wall clock at request start (unix ms)
        int slot = -1;
        std::string route, finish, where;
        size_t prompt = 0, reused = 0;
        int closest_slot = -1;
        size_t closest_matched = 0, closest_checkpoint = 0;
        int max_tokens = 0, generated = 0;
        // total_ms runs from the slot assignment (queue_ms is before it);
        // prefill_ms ends at the first token, decode_ms is what follows.
        long long queue_ms = 0, prefill_ms = 0, decode_ms = 0, total_ms = 0;
        uint32_t drafted_steps = 0, undrafted_steps = 0;
        uint32_t tokens_drafted = 0, tokens_accepted = 0, multi_slot_passes = 0;
        // Written only when `drafter` (--speculative dflash is on).
        bool drafter = false;
        uint32_t drafter_steps = 0, drafter_drafted = 0, drafter_accepted = 0;
        bool grammar = false;
        // The sampling the request really used (after GGUF defaults).
        float temperature = 0.0f, top_p = 0.95f, min_p = 0.0f;
        int top_k = 40;
        std::vector<uint64_t> prefix_hashes;
        uint64_t prompt_hash = 0;
        std::vector<size_t> stop_positions;
    };

    // Shortest round-trip-ish decimal for a JSON number ("0.95", not "0.949999988").
    static std::string trace_float(float v) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
        return buf;
    }

    static std::string format_trace_line(const TraceLine& t) {
        auto hex = [](uint64_t v) {
            static const char* d = "0123456789abcdef";
            std::string s(16, '0');
            for (int i = 15; i >= 0; --i) { s[static_cast<size_t>(i)] = d[v & 0xf]; v >>= 4; }
            return s;
        };
        std::string o = "{\"t_ms\":" + std::to_string(t.t_ms) +
            ",\"slot\":" + std::to_string(t.slot) +
            ",\"route\":\"" + t.route + "\"" +
            ",\"finish\":\"" + t.finish + "\"" +
            ",\"where\":\"" + t.where + "\"" +
            ",\"prompt\":" + std::to_string(t.prompt) +
            ",\"reused\":" + std::to_string(t.reused) +
            ",\"closest_slot\":" + std::to_string(t.closest_slot) +
            ",\"closest_matched\":" + std::to_string(t.closest_matched) +
            ",\"closest_checkpoint\":" + std::to_string(t.closest_checkpoint) +
            ",\"max_tokens\":" + std::to_string(t.max_tokens) +
            ",\"generated\":" + std::to_string(t.generated) +
            ",\"queue_ms\":" + std::to_string(t.queue_ms) +
            ",\"prefill_ms\":" + std::to_string(t.prefill_ms) +
            ",\"decode_ms\":" + std::to_string(t.decode_ms) +
            ",\"total_ms\":" + std::to_string(t.total_ms) +
            ",\"drafted_steps\":" + std::to_string(t.drafted_steps) +
            ",\"undrafted_steps\":" + std::to_string(t.undrafted_steps) +
            ",\"tokens_drafted\":" + std::to_string(t.tokens_drafted) +
            ",\"tokens_accepted\":" + std::to_string(t.tokens_accepted) +
            ",\"multi_slot_passes\":" + std::to_string(t.multi_slot_passes) +
            (t.drafter ? ",\"drafter_steps\":" + std::to_string(t.drafter_steps) +
                         ",\"drafter_drafted\":" + std::to_string(t.drafter_drafted) +
                         ",\"drafter_accepted\":" + std::to_string(t.drafter_accepted)
                       : std::string()) +
            ",\"grammar\":" + (t.grammar ? "true" : "false") +
            ",\"temperature\":" + trace_float(t.temperature) +
            ",\"top_k\":" + std::to_string(t.top_k) +
            ",\"top_p\":" + trace_float(t.top_p) +
            ",\"min_p\":" + trace_float(t.min_p) +
            ",\"block\":" + std::to_string(kTraceBlock) +
            ",\"prompt_hash\":\"" + hex(t.prompt_hash) + "\"" +
            ",\"prefix_hashes\":[";
        for (size_t i = 0; i < t.prefix_hashes.size(); ++i)
            o += (i ? ",\"" : "\"") + hex(t.prefix_hashes[i]) + "\"";
        o += "],\"stop_positions\":[";
        for (size_t i = 0; i < t.stop_positions.size(); ++i)
            o += (i ? "," : "") + std::to_string(t.stop_positions[i]);
        o += "]}";
        return o;
    }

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
    static int cold_slot_pick(const std::vector<std::vector<int32_t>>& residents,
                              const std::vector<char>& active,
                              const std::vector<uint64_t>& keep_score = {}) {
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

    // The longest token prefix `tokens` shares with any slot's retained stream,
    // busy slots included (pure; unit-tested). Diagnostic only, for the MISS
    // log line: it tells "the client edited its history at token N" apart from
    // "nothing cached matches". Never used for routing — reuse stays
    // strict-prefix-append or checkpoint (warm_prefix_pick). slot -1 = no
    // retained stream shares even its first token.
    struct PrefixMatch { int slot_id; size_t matched; };
    static PrefixMatch closest_resident_prefix(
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
            bool id_known, bool kv_resident, bool continuable) {
        const bool wants_conv = wants_create || has_continue_id;
        if (!mode_on) return wants_conv ? ConvRoute::FailModeOff : ConvRoute::Stateless;
        if (wants_create) return ConvRoute::Create;
        if (!has_continue_id) return ConvRoute::Stateless;
        if (!id_known) return ConvRoute::FailUnknown;
        if (!continuable) return ConvRoute::FailNotContinuable;
        return kv_resident ? ConvRoute::ContinueWarm : ConvRoute::ContinueRebuild;
    }

    // Submit a request (called from HTTP thread)
    bool submit(std::shared_ptr<InferenceRequest> req) {
        if (const auto why = failure()) {
            req->error_status = 503;
            req->error_message = *why;
            return false;
        }
        if (config_.max_queue_depth > 0 && request_queue_.size() >= (size_t)config_.max_queue_depth) {
            return false;  // Queue full, reject
        }
        req->submitted_at = std::chrono::steady_clock::now();
        if (!request_queue_.push(req)) {
            // Closed: the loop has ended. failure() again, for a loop that died
            // since the check above.
            req->error_status = 503;
            req->error_message = failure().value_or("server is shutting down");
            return false;
        }
        stats_.requests_received++;
        return true;
    }

    // Decode a token (called from HTTP thread for streaming)
    std::string decode_token(int token_id) {
        return detokenize_(token_id);
    }

    // Clear conversation state (called from HTTP threads). The registry + KV are
    // owned by the inference thread, so the op is marshaled onto it; the returned
    // future resolves to the number cleared (clear_conversation: 1, or -1 if the
    // id is unknown; flush: the count). See process_control_ops().
    std::future<int> clear_conversation(const std::string& id) {
        return enqueue_control(
            ControlOp{ControlOp::Type::ClearConversation, id, std::promise<int>()});
    }
    std::future<int> clear_all_conversations() {
        return enqueue_control(
            ControlOp{ControlOp::Type::ClearAll, std::string(), std::promise<int>()});
    }

    // Why this server can no longer answer, or nullopt while it can (thread-safe):
    // the loop died on an exception, or the compute backend is latched
    // (engine/backend_latch.h) and the loop runs on, failing every request.
    // Not set by one request's failure, before run(), or by stop().
    std::optional<std::string> failure() const {
        {
            std::lock_guard<std::mutex> lock(failure_mutex_);
            if (!loop_error_.empty()) return loop_error_;
        }
        if (const auto cause = engine::backend_latched_cause())
            return "the GPU backend failed: " + *cause + "; restart the server";
        // --expert-cache-gb: a read of expert weights failed. The cache may hold a partial
        // expert, so like a dead backend this does not recover (engine/expert_read_latch.h).
        if (const auto cause = engine::expert_read_error())
            return "an expert read failed: " + *cause + "; restart the server";
        return std::nullopt;
    }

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
    void run() {
        try {
            run_loop();
            running_ = false;
            conv_flush_all();
            fail_unfinished("server is shutting down");
        } catch (const std::exception& e) {
            std::cerr << "[inference] fatal: " << e.what()
                      << "\n[inference] the inference loop has stopped; "
                         "restart the server" << std::endl;
            running_ = false;
            std::string why = std::string("the inference loop stopped: ") + e.what() +
                              "; restart the server";
            {
                // Before the queue closes, so a refused submit() can read it.
                std::lock_guard<std::mutex> lock(failure_mutex_);
                loop_error_ = why;
            }
            conv_flush_all();   // held nodes are finished copies: still good
            fail_unfinished(why);
        }
    }

    // Once the loop has exited nothing decodes again, so every request still
    // in a slot or in the queue is finished here with a named error. Without
    // this its HTTP thread waits in pop_blocking forever, and http.stop() then
    // waits on that thread: SIGTERM during a request never exited. That
    // includes the one a fatal exception caught between queue and slot.
    // Slots and KV are left as they are; the process is on its way out.
    void fail_unfinished(const std::string& why) {
        auto fail = [&](const std::shared_ptr<InferenceRequest>& req, int slot_id) {
            if (!req || req->token_queue->finished()) return;
            req->error_status = 503;  // the request was fine; the server is going away
            fail_request(req, why, slot_id, "shutdown");
        };
        for (const auto& req : request_queue_.close()) fail(req, -1);
        for (int slot_id : active_slot_ids_)
            fail(slots_[slot_id].request, slot_id);
        for (int slot_id : prefilling_ids_)
            fail(slots_[slot_id].request, slot_id);
        fail(assigning_, -1);
    }

    void run_loop() {
        running_ = true;
        while (!stop_requested_) {
            // 0. Apply any queued clear/flush control ops (from HTTP threads).
            process_control_ops();
            // Held store nodes of idle slots; the idle wait below returns every
            // 100 ms, so this runs on a quiet server too.
            conv_flush_idle();

            // 1. Assign pending requests to free slots
            assign_requests_to_slots();

            // 2. If nothing active or prefilling, wait for requests
            if (active_slot_ids_.empty() && prefilling_ids_.empty()) {
                auto req = request_queue_.pop_or_wait(std::chrono::milliseconds(100));
                if (req) {
                    if (req->cancelled) finish_cancelled_queued(req);
                    else assign_counted(req);
                }
                continue;
            }

            // 3. One prefill chunk (shortest remaining first), then the decoding
            //    slots' turn: a long prefill no longer holds them for its whole
            //    length. With nothing prefilling, one batched decode step.
            if (!prefilling_ids_.empty()) {
                const auto chunk_start = config_.awake_clock();
                prefill_step();
                decode_between_chunks(config_.awake_clock() - chunk_start);
            } else if (!active_slot_ids_.empty()) {
                decode_step();
            }
        }
    }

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
    void decode_between_chunks(std::chrono::nanoseconds chunk_time) {
        const size_t fixed = config_.prefill_decode_steps;
        const double share = config_.prefill_decode_share;
        const auto due = std::chrono::duration_cast<std::chrono::nanoseconds>(
            chunk_time * (share / (1.0 - share)));
        const auto start = config_.awake_clock();
        size_t steps = 0;
        while (!active_slot_ids_.empty() && !stop_requested_) {
            decode_step();
            ++steps;
            if (fixed ? steps >= fixed
                      : steps >= kMaxSharedDecodeSteps || config_.awake_clock() - start >= due)
                break;
        }
    }

    void assign_requests_to_slots() {
        std::shared_ptr<InferenceRequest> req;
        while (busy_slot_count() < (size_t)config_.max_slots && request_queue_.try_pop(req)) {
            if (req->cancelled) {
                finish_cancelled_queued(req);
                continue;
            }
            assign_counted(req);
        }
    }

    // assign_to_slot with the slot being prefilled counted as active for
    // /health while the prefill runs (a long cold prefill otherwise reads as
    // "0 active, N queued" — a busy server that looks hung). activate_slot
    // recounts once the slot decodes; the line after the call recounts when
    // the request ended without one. Both ways a request reaches a slot go
    // through here: the idle wait in run_loop took the other path without the
    // count, so an idle server still read 0 active through its first prefill
    // (a 1-in-50 flake of ServerStats.ASlotBeingPrefilledCountsAsActive).
    void assign_counted(std::shared_ptr<InferenceRequest> req) {
        stats_.active_slots = busy_slot_count() + 1;
        assign_to_slot(std::move(req));
        refresh_active_stat();
    }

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
        req->finish_reason = "cancelled";
        log_request_end(req, -1, "cancelled-queued");
        req->token_queue->finish();
        stats_.requests_cancelled++;
    }

    // A cold request is about to overwrite a slot that still holds a warm
    // prefix (not its own earlier version): advance the eviction clock to that
    // slot's keep score, so prefixes kept longer than they are used age out.
    void note_cold_eviction(int slot_id) {
        if (slot_resident_tokens_[static_cast<size_t>(slot_id)].empty()) return;
        eviction_clock_ = std::max(eviction_clock_,
                                   slot_keep_score_[static_cast<size_t>(slot_id)]);
    }

    int find_free_slot() {
        // With the chat cache on, idle slots hold warm prefixes: take the
        // cheapest one to lose (cold_slot_pick), not simply the first.
        if (config_.chat_prefix_cache)
            return cold_slot_pick(slot_resident_tokens_, slot_active_flags(), slot_keep_score_);
        for (int i = 0; i < config_.max_slots; ++i) {
            if (!slots_[i].busy()) return i;
        }
        return -1;
    }

    // See Slot::prior_age.
    void keep_prior_age(int slot_id) {
        const auto& age = slots_[slot_id].prior_age;
        if (!age) return;
        slot_keep_score_[slot_id] = age->first;
        slot_released_at_[slot_id] = age->second;
    }

    // ── Fast compaction (--fast-compaction, fast_compaction.h) ───────────────
    // A cold compaction request shares no prefix with anything, though a slot
    // holds its conversation. When an idle one does, `tokens` (the request as
    // sent) becomes that slot's stream up to the request's last history turn
    // plus one instruction turn, and the request goes on as a warm hit: rewind
    // the slot to `lcp`, prefill the rest. False = served as any other request;
    // the reason is logged. Logs carry counts and slot numbers, never text.
    bool use_conversation_slot(const InferenceRequest& req, std::vector<int32_t>& tokens,
                               int& slot_id, size_t& lcp, bool& rewind) {
        if (!turn_text_ || !raw_tokenize_ || !get_cache_pos_) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const auto ms = [&t0] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        compaction::Request ask;
        compaction::split_turns(tokens, turn_start_, turn_text_, ask.turns);
        ask.user_parts = req.compaction_user_parts;
        std::vector<compaction::Slot> held;
        std::vector<size_t> held_at(slots_.size(), 0);
        size_t read = 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const bool busy = slots_[i].busy();
            const std::vector<int32_t>& stream = busy ? slots_[i].context_tokens : slot_resident_tokens_[i];
            if (stream.empty() || !slot_conversation_[i].empty()) continue;
            compaction::Slot s;
            s.id = static_cast<int>(i);
            s.busy = busy;
            s.n_tokens = stream.size();
            compaction::split_turns(stream, turn_start_, turn_text_, s.turns, &s.turn_begin);
            read += stream.size();
            held_at[i] = held.size();
            held.push_back(std::move(s));
        }
        compaction::Limits lim;
        lim.capacity = config_.max_context > 0 ? static_cast<size_t>(config_.max_context - 1) : SIZE_MAX / 2;
        lim.tail_tokens = raw_tokenize_(compaction::instruction_tail(ask, "<|im_end|>\n")).size() + 2;
        lim.reserve = std::min(static_cast<size_t>(std::max(req.max_tokens, 1)), kCompactionReplyReserve);
        const compaction::Match found = compaction::match(ask, held, lim);
        const auto today = [&](const std::string& why) {
            std::cout << "[fast-compaction] cold request of " << tokens.size() << " tokens served as sent: "
                      << why << " (" << held.size() << " slot(s), " << read << " tokens read in "
                      << ms() << " ms)" << std::endl;
            return false;
        };
        if (found.cuts.empty()) return today(found.reason);

        // Of equivalent slots, the one with a saved state nearest its cut.
        const slot_ckpt::Policy pol = checkpoint_policy();
        compaction::Cut best;
        size_t at = 0;
        for (const compaction::Cut& c : found.cuts) {
            const size_t n = slot_resident_tokens_[c.slot].size();
            const size_t p = c.tokens >= n ? n
                : slot_ckpt::deepest_at_or_below(slot_ckpt::restorable_positions(slot_ckpts_[c.slot], pol), c.tokens);
            if (p > at) { at = p; best = c; }
        }
        if (at == 0)
            return today("slot " + std::to_string(found.cuts[0].slot) + " holds the conversation but no saved state at or below " +
                         std::to_string(found.cuts[0].tokens) + " tokens");
        const std::vector<int32_t>& res = slot_resident_tokens_[best.slot];
        const std::vector<int32_t> tail = raw_tokenize_(
            compaction::instruction_tail(ask, held[held_at[best.slot]].turns[best.turns - 1]));
        std::vector<int32_t> next(res.begin(), res.begin() + static_cast<long>(best.tokens));
        next.insert(next.end(), tail.begin(), tail.end());
        const size_t reread = next.size() - at;
        const size_t back = best.tokens - std::min(at, best.tokens);
        std::string from = "its end";
        if (at != res.size())
            for (const slot_ckpt::Entry& e : slot_ckpts_[best.slot])
                if (e.pos == at) from = std::string("its ") + slot_ckpt::role_name(e.roles) + " checkpoint";
        if (reread >= tokens.size())
            return today("slot " + std::to_string(best.slot) + " holds the conversation but its nearest saved state is " +
                         std::to_string(back) + " tokens before the cut: " + std::to_string(reread) + " to read");
        std::cout << "[fast-compaction] cold request of " << tokens.size() << " tokens answered from slot="
                  << best.slot << ": keeps " << best.tokens << " of its " << res.size() << " tokens, appends "
                  << tail.size() << "; resumes at " << from << ", " << at << " (" << back
                  << " tokens before the cut), reads " << reread << " (" << held.size() << " slot(s), "
                  << read << " tokens read in " << ms() << " ms)" << std::endl;
        slot_id = best.slot;
        lcp = at;
        rewind = at != res.size();
        tokens = std::move(next);
        return true;
    }

    // A plain text request eligible for warm chat-prefix reuse: the cache is on,
    // it carries no image (image KV splices placeholder ids — not token-prefix
    // reusable), and it is not routed to the disk system-prefix cache. The same
    // predicate gates slot routing (assign) and KV retention (release), so the
    // two never disagree about which slots are warm-managed.
    bool is_warm_text_request(const InferenceRequest& req) const {
        return config_.chat_prefix_cache && req.image_bytes.empty() &&
               !(cached_text_prefill_ && !req.cacheable_prefix_text.empty());
    }

    // On completion: retain this slot's KV as a warm prefix (warm text request)
    // or clear it (everything else — the stateless default). Retain records the
    // exact BOS-free token stream the slot materialized so the next turn can
    // reuse the longest matching prefix; the KV is left live and its position
    // pointer stays put. Reads slot.context_tokens — call BEFORE slot.reset().
    void release_slot_kv(int slot_id) {
        Slot& slot = slots_[slot_id];
        // GreedyDual-Size keep score: the eviction clock plus this slot's
        // rebuild cost, the tokens it holds (see cold_slot_pick).
        slot_keep_score_[slot_id] = eviction_clock_ + slot.context_tokens.size();
        slot_released_at_[slot_id] = std::chrono::steady_clock::now();
        keep_prior_age(slot_id);
        // Conversational slot (--conversational): snapshot the turn into the
        // conversation log + closer and KEEP the KV live + bound (warm for the
        // next turn) instead of the transparent retain/clear below.
        if (!slot_conversation_[slot_id].empty()) {
            release_conversation_turn(slot_id);
            return;
        }
        if (slot.request && is_warm_text_request(*slot.request) && !failure()) {
            // Retain EXACTLY the tokens the KV materialized. context_tokens holds
            // the full prompt + every generated token, but the FINAL sampled
            // token is never fed back into the KV (generation stops on it), and a
            // leading BOS the prefill prepends is not in context_tokens. So the
            // materialized BOS-free length is get_cache_pos - bos; truncate to it
            // to keep the invariant get_cache_pos == bos + resident.size(). A
            // resident longer than the KV would make the next turn's suffix
            // prefill start one position late (a skipped token = corruption).
            const int mat = get_cache_pos_
                ? get_cache_pos_(slot_id) : static_cast<int>(slot.context_tokens.size());
            const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
            int keep = mat - bos;
            if (keep < 0) keep = 0;
            if (keep > static_cast<int>(slot.context_tokens.size()))
                keep = static_cast<int>(slot.context_tokens.size());
            slot_resident_tokens_[slot_id].assign(
                slot.context_tokens.begin(), slot.context_tokens.begin() + keep);
            // The store's node up to here, the reply included. Only when the KV
            // ends exactly there (the recurrent state is then that of these
            // tokens), and never after a failed step.
            if (conv_store_ && get_cache_pos_ && mat - bos == keep && keep > 0 &&
                slot.request->finish_reason != "error")
                conv_save(slot_id, slot_resident_tokens_[slot_id], static_cast<size_t>(keep), /*request_end=*/true);
        } else if (clear_slot_) {
            clear_slot_(slot_id);
            forget_checkpoints(slot_id);
        }
    }

    // A pos-0 prefill (image / disk-cache / cold text) needs a clean slot. If a
    // previous warm turn retained KV here, drop it so the new prefill starts at
    // position 0 with no stale prefix underneath.
    void clear_retained_if_any(int slot_id) {
        // A conversation may own this slot's KV; unbind it (its log survives in
        // the registry → it falls back to ContinueRebuild) before the pos-0
        // prefill steals the slot.
        const bool bound = !slot_conversation_[slot_id].empty();
        if (bound) {
            auto it = conversations_.find(slot_conversation_[slot_id]);
            if (it != conversations_.end()) it->second.slot = -1;
            slot_conversation_[slot_id].clear();
        }
        if (bound || !slot_resident_tokens_[slot_id].empty()) {
            if (clear_slot_) clear_slot_(slot_id);
            slot_resident_tokens_[slot_id].clear();
            forget_checkpoints(slot_id);
        }
    }

    // The checkpoint policy in force: the flag's cap, or the legacy pair for a
    // KV-only recipe (its rewind is a KV cut, so saved positions add nothing).
    slot_ckpt::Policy checkpoint_policy() const {
        slot_ckpt::Policy p;
        p.cap = fork_kv_only_ ? 1 : config_.slot_checkpoints;
        p.tail = kCheckpointTail;
        return p;
    }

    // Free the integration's checkpoint at `pos` of the slot (a no-op when no
    // drop callback is wired).
    void drop_checkpoint_at(int slot_id, size_t pos) {
        if (drop_checkpoint_) drop_checkpoint_(slot_id, pos);
    }

    // The slot's saved states go with its resident stream.
    void forget_checkpoints(int slot_id) {
        for (const slot_ckpt::Entry& e : slot_ckpts_[slot_id]) drop_checkpoint_at(slot_id, e.pos);
        slot_ckpts_[slot_id].clear();
    }

    // Where the slot's last prompt ended (0 = none): the near-copy test and the
    // trace's closest_checkpoint read this, as they read the single value before.
    size_t prompt_end_len(size_t slot_id) const {
        return slot_id < slot_ckpts_.size()
            ? slot_ckpt::newest_with_role(slot_ckpts_[slot_id], slot_ckpt::kPromptEnd) : 0;
    }

    // Where the prompt's structure puts checkpoints (system end, opening end,
    // last-message start; each 0 = none, or the set is off). Read from the
    // message-end stop tokens, never from a fixed count.
    slot_ckpt::Marks prompt_marks(const std::vector<int32_t>& tokens) const {
        const slot_ckpt::Policy pol = checkpoint_policy();
        if (pol.legacy() || !is_stop_token_) return {};
        std::vector<size_t> stops;
        for (size_t i = 0; i < tokens.size(); ++i)
            if (is_stop_token_(tokens[i])) stops.push_back(i);
        return slot_ckpt::marks_from_stops(stops, pol);
    }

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
                     size_t done, const slot_ckpt::Marks& marks = {}, bool* deferred = nullptr) {
        const slot_ckpt::Policy pol = checkpoint_policy();
        auto& ents = slot_ckpts_[slot_id];
        const size_t n = done + part.size();
        const bool interleave = deferred && interleave_active();
        if (!checkpointed_prefill_ || !rewind_slot_ || n <= kCheckpointTail) {
            // No checkpoint is taken: the legacy pair forgets its old prompt end
            // (it described the previous prompt).
            if (pol.legacy()) strip_role(slot_id, slot_ckpt::kPromptEnd);
            if (interleave) {
                begin_deferred(slot_id, part, start_pos, done, {}, nullptr);
                *deferred = true;
                return 0;
            }
            return prefill_(slot_id, part, start_pos);
        }
        slot_ckpt::Plan plan = slot_ckpt::plan_prefill(ents, done, n, marks.system_end, pol,
                                                       marks.opening_end, marks.last_msg);
        for (size_t pos : plan.drop) drop_checkpoint_at(slot_id, pos);
        if (interleave) {
            begin_deferred(slot_id, part, start_pos, done, plan.save, &plan);
            *deferred = true;
            return 0;
        }
        CheckpointedPrefill r;
        try {
            r = checkpointed_prefill_(slot_id, part, start_pos, done, plan.save);
        } catch (...) {
            forget_checkpoints(slot_id);   // the set no longer matches what was saved
            throw;
        }
        commit_plan(slot_id, plan, r.saved_at);
        return r.first_token;
    }

    // The set after a prefill is the plan, minus any position the integration did
    // not save, plus the one it saved instead (a recipe that cannot split the
    // prefill saves once, at the end: the prompt end).
    void commit_plan(int slot_id, slot_ckpt::Plan& plan, const std::vector<size_t>& saved_at) {
        const slot_ckpt::Policy pol = checkpoint_policy();
        for (size_t pos : plan.save) {
            if (std::find(saved_at.begin(), saved_at.end(), pos) != saved_at.end()) continue;
            plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(),
                [&](const slot_ckpt::Entry& e) { return e.pos == pos; }), plan.entries.end());
        }
        for (size_t pos : saved_at)
            if (std::find(plan.save.begin(), plan.save.end(), pos) == plan.save.end())
                slot_ckpt::add_role(plan.entries, pos, slot_ckpt::kPromptEnd);
        auto& ents = slot_ckpts_[slot_id];
        ents = plan.entries;
        if (!pol.legacy())
            for (size_t pos : slot_ckpt::evict(ents, pol.cap)) drop_checkpoint_at(slot_id, pos);
    }

    // Queue the prefill as a job on the slot (interleaved prefill). The slot is
    // busy from here; prefill_step() runs its chunks and finish_prefill() ends it.
    void begin_deferred(int slot_id, const std::vector<int32_t>& part, int start_pos, size_t done,
                        const std::vector<size_t>& cuts, const slot_ckpt::Plan* plan) {
        std::unique_ptr<PrefillJob> job;
        try {
            job = prefill_begin_(slot_id, part, start_pos, done, cuts);
        } catch (...) {
            forget_checkpoints(slot_id);
            throw;
        }
        if (!job)
            throw std::runtime_error("slot " + std::to_string(slot_id) +
                ": prefill_begin expected a job, actual: null (server wiring error)");
        Slot& slot = slots_[slot_id];
        slot.pf = std::make_unique<PendingPrefill>();
        slot.pf->job = std::move(job);
        slot.pf->last_stored = done;
        if (plan) { slot.pf->plan_valid = true; slot.pf->plan = *plan; }
    }

    // ── Conversation store (--conv-store) ────────────────────────────────────
    // A node copied from a slot and not yet written (Config::
    // conv_store_hold_tokens). It owns its bytes and token ids, so nothing done
    // to the slot afterwards can change what gets written.
    struct HeldNode {
        std::vector<int32_t> tokens;   // the slot's stream [0, end)
        size_t begin = 0;              // the parent: the last written node's end
        ConvPieces pieces;
        double copy_ms = 0.0;
        std::chrono::nanoseconds since{0};   // awake_clock at the copy
    };

    // True iff `tokens` begins with all of `prefix`.
    static bool conv_extends(const std::vector<int32_t>& tokens, const std::vector<int32_t>& prefix) {
        return tokens.size() >= prefix.size() &&
               std::equal(prefix.begin(), prefix.end(), tokens.begin());
    }

    // Copy the store's node that ends at `end` of the slot's stream `tokens`;
    // the slot's state must be exactly that of tokens[0, end). The node is
    // written at once or held (Config::conv_store_hold_tokens); `shared` = the
    // system end or opening end, written at once. A failure to copy costs the
    // node, not the request. Two copies are not made, and a restart restores
    // nothing less for it:
    //  - end < conv_store_min_gain: a restore needs a chain that reaches that
    //    far, and a later node on this slot copies these rows again;
    //  - not a request end, and fewer than conv_store_min_new tokens over the
    //    chain's last node: the next save covers them (at most that many tokens
    //    are lost when a request fails before its end).
    void conv_save(int slot_id, const std::vector<int32_t>& tokens, size_t end, bool request_end,
                   bool shared = false) {
        // A failed server writes no new node (held ones: conv_write).
        if (failure()) return;
        if (end < config_.conv_store_min_gain) {
            stats_.conv_skipped_small++;
            return;
        }
        bool exists = false;
        const size_t begin = conv_store_->parent_end(tokens, end, exists);
        if (exists || begin >= end) return;
        if (!request_end && end - begin < config_.conv_store_min_new) {
            stats_.conv_skipped_small++;
            return;
        }
        try {
            const auto t0 = std::chrono::steady_clock::now();
            HeldNode node;
            node.pieces = conv_capture_(slot_id, begin, end);
            node.copy_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            node.tokens.assign(tokens.begin(), tokens.begin() + static_cast<long>(end));
            node.begin = begin;
            node.since = config_.awake_clock();
            // The older held node: covered by this one if this stream contains
            // it (this node starts at or below it), else it is written now.
            std::optional<HeldNode>& held = conv_held_[slot_id];
            if (held && !conv_extends(node.tokens, held->tokens)) conv_write_held(slot_id, "new stream");
            if (!shared && end - begin < config_.conv_store_hold_tokens)
                held = std::move(node);
            else if (conv_write(slot_id, node, ""))
                held.reset();   // the written node covers it
        } catch (const std::exception& e) {
            stats_.conv_capture_errors++;
            std::cerr << "[conv-store] error: slot " << slot_id << ": node at " << end
                      << ": expected a copy of the slot, actual: " << e.what() << std::endl;
        }
    }

    // Queue a copied node for the store's writer (the node's bytes are
    // consumed). False = not queued: the store says why on stderr when it is an
    // error (a full queue).
    bool conv_write(int slot_id, HeldNode& node, const char* why) {
        const size_t end = node.tokens.size();
        // A failed GPU step is noticed one compute late (engine/graph_compute.h),
        // so a node copied just before may hold its damaged state.
        if (engine::backend_latched_cause() || engine::expert_read_error()) {
            std::cerr << "[conv-store] warning: slot " << slot_id << ": node at " << end
                      << " dropped, not written: the GPU backend or an expert read has failed" << std::endl;
            return false;
        }
        const double mb = static_cast<double>(node.pieces.rows.size() + node.pieces.state.size()) / 1e6;
        if (!conv_store_->save(node.tokens, node.begin, end, std::move(node.pieces.rows),
                               std::move(node.pieces.state)))
            return false;
        std::cout << "[conv-store] SAVE slot=" << slot_id << ": [" << node.begin << ", " << end
                  << "), " << mb << " MB, copied in " << node.copy_ms << " ms";
        if (*why) std::cout << ", held until " << why;
        std::cout << std::endl;
        return true;
    }

    void conv_write_held(int slot_id, const char* why) {
        std::optional<HeldNode>& held = conv_held_[slot_id];
        if (!held) return;
        conv_write(slot_id, *held, why);
        held.reset();
    }

    // The slot takes a request whose prompt is `tokens` (null = not a warm text
    // request). A held node waits on only while that stream contains it.
    void conv_release_held(int slot_id, const std::vector<int32_t>* tokens) {
        const std::optional<HeldNode>& held = conv_held_[slot_id];
        if (held && (!tokens || !conv_extends(*tokens, held->tokens)))
            conv_write_held(slot_id, "reuse");
    }

    // Write the held nodes of slots idle for conv_store_hold_idle. A busy slot's
    // stream contains its held node: the request's own save will cover it.
    void conv_flush_idle() {
        const auto now = config_.awake_clock();
        for (size_t i = 0; i < conv_held_.size(); ++i)
            if (conv_held_[i] && !slots_[i].busy() &&
                now - conv_held_[i]->since >= config_.conv_store_hold_idle)
                conv_write_held(static_cast<int>(i), "idle");
    }

    // Shutdown: write every held node. The writer queue is emptied before each,
    // so its bound never drops one; the store's destructor writes the last.
    void conv_flush_all() {
        for (size_t i = 0; i < conv_held_.size(); ++i) {
            if (!conv_held_[i]) continue;
            try {
                conv_store_->drain();
                conv_write_held(static_cast<int>(i), "shutdown");
            } catch (const std::exception& e) {
                std::cerr << "[conv-store] error: slot " << i
                          << ": expected the held node to be written, actual: " << e.what() << std::endl;
            }
        }
    }

    // Between two steps of a prefill job: save where the checkpoint plan saved,
    // and about every conv_store_step tokens. A store point adds no cut to the
    // prefill: it only copies the state between two engine calls.
    void conv_save_point(int slot_id) {
        Slot& slot = slots_[slot_id];
        if (!conv_store_ || !is_warm_text_request(*slot.request)) return;
        const size_t at = slot.pf->job->resident_tokens();
        if (at == 0 || at <= slot.pf->last_stored || at > slot.context_tokens.size()) return;
        const auto& save = slot.pf->plan.save;
        bool planned = slot.pf->plan_valid && std::find(save.begin(), save.end(), at) != save.end();
        // A last-message point is a RAM point for the next side request or retry;
        // a node on disk for it would add a 66 MB state per prompt for nothing.
        bool shared = false;
        if (planned)
            for (const slot_ckpt::Entry& e : slot.pf->plan.entries) {
                if (e.pos != at) continue;
                if (e.roles == slot_ckpt::kLastMsg) planned = false;
                shared = (e.roles & (slot_ckpt::kSystemEnd | slot_ckpt::kOpeningEnd)) != 0;
            }
        if (!planned && at < slot.pf->last_stored + config_.conv_store_step) return;
        conv_save(slot_id, slot.context_tokens, at, /*request_end=*/false, shared);
        slot.pf->last_stored = at;
    }

    void conv_load_failed(int slot_id, const std::string& why) {
        stats_.conv_load_errors++;
        std::cerr << "[conv-store] error: slot " << slot_id << ": restore expected a readable node, actual: "
                  << why << "; dropped, prefilling instead" << std::endl;
        if (!conv_failed_.hash && !conv_failed_.end) return;
        conv_store_->drop(conv_failed_);
        conv_failed_ = {};
    }

    // Load node `i` of `chain` into the (cleared) slot; the last one brings the
    // recurrent state. Names the node in conv_failed_ before anything can throw.
    void conv_load_node(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t i,
                        const std::vector<int32_t>& prompt) {
        const session::ConvStore::Node& node = chain[i];
        const bool last = i + 1 == chain.size();
        conv_failed_ = node.key;
        const session::ConvStore::Loaded data = conv_store_->load(node, /*want_state=*/last);
        // The stored ids are compared: a hash collision must not restore.
        if (node.key.end > prompt.size() ||
            !std::equal(data.tokens.begin(), data.tokens.end(),
                        prompt.begin() + static_cast<long>(node.begin)))
            throw session::ConvStoreError("conv store: node [" + std::to_string(node.begin) + ", " +
                std::to_string(node.key.end) + "): token ids expected to be the prompt's, actual differ");
        conv_load_(slot_id, node.begin, data.tokens, data.rows, last ? &data.state : nullptr);
        conv_failed_ = {};
    }

    void conv_restored(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t offered,
                       double ms) {
        uint64_t bytes = 0;
        for (const auto& n : chain) bytes += n.bytes;
        stats_.conv_restores++;
        stats_.conv_restored_tokens += chain.back().key.end;
        std::cout << "[conv-store] RESTORE slot=" << slot_id << ": " << chain.back().key.end
                  << " tokens from " << chain.size() << " nodes, " << bytes / 1e6 << " MB in " << ms
                  << " ms (memory offered " << offered << ")" << std::endl;
    }

    // The interleaved restore: one node per step, then the prompt's suffix as an
    // ordinary warm prefill job.
    class RestoreJob final : public PrefillJob {
    public:
        RestoreJob(InferenceServer* server, int slot_id, std::vector<session::ConvStore::Node> chain,
                   std::vector<int32_t> prompt, size_t offered)
            : server_(server), store_(server->conv_store_), slot_(slot_id), chain_(std::move(chain)),
              prompt_(std::move(prompt)), offered_(offered) {}
        ~RestoreJob() override { unpin(); }

        bool step() override {
            if (suffix_) return suffix_->step();
            const auto t0 = std::chrono::steady_clock::now();
            server_->conv_load_node(slot_, chain_, next_, prompt_);
            ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (++next_ == chain_.size()) {
                server_->conv_restored(slot_, chain_, offered_, ms_);
                unpin();
                suffix_ = server_->conv_start_suffix(slot_, chain_.back().key.end, prompt_);
            }
            return false;
        }
        int first_token() const override { return suffix_ ? suffix_->first_token() : -1; }
        std::vector<size_t> saved_at() const override {
            return suffix_ ? suffix_->saved_at() : std::vector<size_t>{};
        }
        size_t remaining_tokens() const override {
            return suffix_ ? suffix_->remaining_tokens() : prompt_.size() - chain_.back().key.end;
        }
        // Nothing is keepable while rows are still being loaded.
        size_t resident_tokens() const override { return suffix_ ? suffix_->resident_tokens() : 0; }

    private:
        void unpin() {
            if (pinned_) store_->unpin(chain_);
            pinned_ = false;
        }
        InferenceServer* server_;
        std::shared_ptr<session::ConvStore> store_;
        int slot_;
        std::vector<session::ConvStore::Node> chain_;
        std::vector<int32_t> prompt_;
        size_t offered_;
        size_t next_ = 0;
        double ms_ = 0.0;
        bool pinned_ = true;
        std::unique_ptr<PrefillJob> suffix_;
    };

    // The slot now holds tokens[0, at) from disk: from here it is a warm hit of
    // `at` tokens (reuse-boundary checkpoint, checkpoint plan, suffix job).
    std::unique_ptr<PrefillJob> conv_start_suffix(int slot_id, size_t at,
                                                  const std::vector<int32_t>& prompt) {
        const int pos = get_cache_pos_(slot_id);
        kv_bos_count_ = pos - static_cast<int>(at);
        const std::vector<int32_t> suffix(prompt.begin() + static_cast<long>(at), prompt.end());
        note_reuse_boundary(slot_id, at);
        const slot_ckpt::Marks marks = prompt_marks(prompt);
        slot_ckpt::Plan plan = slot_ckpt::plan_prefill(slot_ckpts_[slot_id], at, prompt.size(),
                                                       marks.system_end, checkpoint_policy(),
                                                       marks.opening_end, marks.last_msg);
        for (size_t p : plan.drop) drop_checkpoint_at(slot_id, p);
        std::unique_ptr<PrefillJob> job = prefill_begin_(slot_id, suffix, pos, at, plan.save);
        if (!job)
            throw std::runtime_error("slot " + std::to_string(slot_id) +
                ": prefill_begin expected a job, actual: null (server wiring error)");
        Slot& slot = slots_[slot_id];
        slot.pf->plan_valid = true;
        slot.pf->plan = std::move(plan);
        slot.pf->last_stored = at;
        return job;
    }

    // Remove `role` from every entry of the slot; an entry left with no role is
    // dropped (legacy pair bookkeeping).
    void strip_role(int slot_id, unsigned role) {
        auto& ents = slot_ckpts_[slot_id];
        for (slot_ckpt::Entry& e : ents) e.roles &= ~role;
        for (const slot_ckpt::Entry& e : ents)
            if (e.roles == 0) drop_checkpoint_at(slot_id, e.pos);
        ents.erase(std::remove_if(ents.begin(), ents.end(),
            [](const slot_ckpt::Entry& e) { return e.roles == 0; }), ents.end());
    }

    // Install a freshly-prefilled request into its slot and deliver the first
    // token; on immediate completion (EOS / stop / max_tokens == 1) release the
    // slot. `tokens` is the FULL prompt stream the slot's KV now materializes
    // (warm or cold), so resident bookkeeping and usage counts are correct.
    // Shared tail of every prefill branch in assign_to_slot.
    void activate_slot(int slot_id, std::shared_ptr<InferenceRequest> req,
                       std::vector<int32_t>&& tokens, int first_token) {
        auto& slot = slots_[slot_id];
        slot.request = req;
        slot.context_tokens = std::move(tokens);
        slot.prompt_n = slot.context_tokens.size();
        slot.last_token = first_token;
        req->trace.prefilled_at = std::chrono::steady_clock::now();
        // One line per prompt: its token count, not its text (the rendered
        // prompt can be ~150 KB and carries the client's content).
        std::cout << "[server-prompt] slot=" << slot_id
                  << " prompt_tokens=" << slot.prompt_n
                  << " max_tokens=" << req->max_tokens << std::endl;
        slot.tokens_generated = 1;
        slot.active = true;
        active_slot_ids_.insert(slot_id);
        refresh_active_stat();

        if (deliver_token(slot, first_token)) {
            log_slot_end(slot, "first-token");
            req->token_queue->finish();
            count_delivered_end(*req);
            release_slot_kv(slot_id);
            slots_[slot_id].reset();
            active_slot_ids_.erase(slot_id);
            refresh_active_stat();
        }
    }

    // The slots a fork may copy from: those decoding a plain warm text request
    // right now. Their KV holds the prompt (context_tokens[0, prompt_n)) and
    // their checkpoints refer to that prompt, not to the retained stream of the
    // PREVIOUS turn that slot_resident_tokens_ still shows while they run.
    std::vector<ForkSource> fork_sources() const {
        std::vector<ForkSource> out(slots_.size());
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& sl = slots_[i];
            if (!sl.active || !sl.request || !slot_conversation_[i].empty() ||
                !is_warm_text_request(*sl.request))
                continue;
            out[i].stream = &sl.context_tokens;
            out[i].len = std::min(sl.prompt_n, sl.context_tokens.size());
            out[i].prompt_end = slot_ckpt::newest_with_role(slot_ckpts_[i], slot_ckpt::kPromptEnd);
            out[i].reuse_boundary = slot_ckpt::newest_with_role(slot_ckpts_[i], slot_ckpt::kBoundary);
            if (!checkpoint_policy().legacy())
                out[i].checkpoints = slot_ckpt::positions_of(slot_ckpts_[i]);
        }
        return out;
    }

    // Save the slot's reuse-boundary checkpoint (hybrid recipes) just before a
    // warm request prefills its suffix, so a fork can later start from here.
    // A KV-only recipe has no recurrent state to save. Replaces the previous one.
    void note_reuse_boundary(int slot_id, size_t at) {
        const slot_ckpt::Policy pol = checkpoint_policy();
        if (!config_.slot_fork || !fork_slot_ || fork_kv_only_ || !save_boundary_ || at == 0) {
            if (pol.legacy()) strip_role(slot_id, slot_ckpt::kBoundary);  // the old one is replaced
            return;
        }
        std::vector<size_t> drop;
        const bool save = slot_ckpt::plan_boundary(slot_ckpts_[slot_id], at, pol, drop);
        for (size_t pos : drop) drop_checkpoint_at(slot_id, pos);
        if (save) save_boundary_(slot_id, at);
    }

    // Snapshot the active flag of every slot (for warm_prefix_pick, which is
    // decoupled from Slot so it stays pure and unit-testable).
    std::vector<char> slot_active_flags() const {
        std::vector<char> a(slots_.size());
        for (size_t i = 0; i < slots_.size(); ++i) a[i] = slots_[i].busy() ? 1 : 0;
        return a;
    }

    // ── Warm conversational server: execution (--conversational) ─────────────
    // Fail a request fail-loud: a named error, queue finished, slot NOT
    // consumed. Counted, logged, and traced like every other outcome — a
    // request the server accepted must never vanish without a trace. Void so
    // callers can `return fail_request(...)`.
    void fail_request(const std::shared_ptr<InferenceRequest>& req,
                      const std::string& message, int slot_id = -1,
                      const char* where = "rejected") {
        req->error_message = message;
        req->finish_reason = "error";
        name_failure(*req);
        req->token_queue->finish();
        log_request_end(req, slot_id, where);
        stats_.requests_failed++;
    }

    // Once the server has failed, a request ends with that reason and 503, not
    // with the one compute it happened to run into.
    void name_failure(InferenceRequest& req) const {
        if (const auto why = failure()) {
            req.error_message = *why;
            req.error_status = 503;
        }
    }

    // Opaque conversation id, "conv_"-prefixed so it never collides with the
    // kNewConversation create sentinel. Minted on the inference thread only.
    std::string mint_conversation_id() {
        return "conv_" + std::to_string(conv_rng_()) + "_" +
               std::to_string(conv_rng_());
    }

    // Snapshot a completed conversational turn into its log + closer, KEEPING the
    // slot's KV live and bound (warm for the next turn). Same off-by-one as
    // release_slot_kv (resident == get_cache_pos - bos). Reads context_tokens, so
    // it runs BEFORE slot.reset().
    void release_conversation_turn(int slot_id) {
        Slot& slot = slots_[slot_id];
        auto it = conversations_.find(slot_conversation_[slot_id]);
        if (it == conversations_.end()) return;  // shouldn't happen
        Conversation& c = it->second;
        const int mat = get_cache_pos_ ? get_cache_pos_(slot_id)
                                       : static_cast<int>(slot.context_tokens.size());
        const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
        int keep = mat - bos;
        if (keep < 0) keep = 0;
        if (keep > static_cast<int>(slot.context_tokens.size()))
            keep = static_cast<int>(slot.context_tokens.size());
        c.log.assign(slot.context_tokens.begin(),
                     slot.context_tokens.begin() + keep);
        c.last_closer = slot.end_token;  // clean closer (stop token) or -1
        c.slot = slot_id;                // stays bound; KV not cleared
        c.last_used = std::chrono::steady_clock::now();
    }

    // A clear/flush op marshaled from an HTTP thread onto the inference thread;
    // its result resolves the caller's future (clear: 1 / -1 unknown; flush: count).
    struct ControlOp {
        enum class Type { ClearConversation, ClearAll } type;
        std::string id;
        std::promise<int> result;
    };

    // Enqueue a control op (HTTP thread) and return the future its result lands on.
    std::future<int> enqueue_control(ControlOp op) {
        auto f = op.result.get_future();
        { std::lock_guard<std::mutex> lock(control_mutex_); control_queue_.push(std::move(op)); }
        return f;
    }

    // Drain queued clear ops (inference thread, top of the run loop). Safe to
    // touch the registry + KV here — this thread solely owns them.
    void process_control_ops() {
        std::queue<ControlOp> ops;
        { std::lock_guard<std::mutex> lock(control_mutex_); std::swap(ops, control_queue_); }
        while (!ops.empty()) {
            ControlOp op = std::move(ops.front()); ops.pop();
            const int r = (op.type == ControlOp::Type::ClearAll)
                ? do_clear_all_conversations() : do_clear_conversation(op.id);
            op.result.set_value(r);
        }
    }

    // Drop one conversation: its registry entry, its slot binding, and (if the
    // slot is idle) its KV. If a turn is mid-flight on the slot, only unbind —
    // that generation's release becomes a no-op and the KV is cleared when the
    // slot is next reused. Returns 1, or -1 if the id is unknown.
    int do_clear_conversation(const std::string& id) {
        auto it = conversations_.find(id);
        if (it == conversations_.end()) return -1;
        const int slot = it->second.slot;
        if (slot >= 0) {
            if (!slots_[slot].busy() && clear_slot_) clear_slot_(slot);
            slot_conversation_[slot].clear();
        }
        conversations_.erase(it);
        return 1;
    }

    // Flush every conversation; returns the count cleared.
    int do_clear_all_conversations() {
        const int n = static_cast<int>(conversations_.size());
        for (int i = 0; i < config_.max_slots; ++i) {
            if (slot_conversation_[i].empty()) continue;
            if (!slots_[i].busy() && clear_slot_) clear_slot_(i);
            slot_conversation_[i].clear();
        }
        conversations_.clear();
        return n;
    }

    // Choose a slot for a Create / Rebuild (pos-0) prefill. Prefer a truly idle,
    // clean slot; else sacrifice an idle transparent resident; else evict the LRU
    // idle conversation (its log survives → ContinueRebuild later). The chosen
    // slot is unbound here; the caller's pos-0 prefill clears its KV. Returns -1
    // only if every slot is active (the run loop assigns only when one is idle).
    int pick_slot_for_conversation() {
        int clean = -1, transparent = -1, lru_conv = -1;
        std::chrono::steady_clock::time_point lru_time =
            std::chrono::steady_clock::time_point::max();
        for (int i = 0; i < config_.max_slots; ++i) {
            if (slots_[i].busy()) continue;
            const bool bound = !slot_conversation_[i].empty();
            if (!bound && slot_resident_tokens_[i].empty()) { clean = i; break; }
            if (!bound) { if (transparent < 0) transparent = i; continue; }
            auto it = conversations_.find(slot_conversation_[i]);
            const auto t = (it != conversations_.end())
                ? it->second.last_used
                : std::chrono::steady_clock::time_point::min();
            if (t < lru_time) { lru_time = t; lru_conv = i; }
        }
        const int chosen = clean >= 0 ? clean
                         : (transparent >= 0 ? transparent : lru_conv);
        if (chosen < 0) return -1;
        if (!slot_conversation_[chosen].empty()) {  // evict the prior owner
            auto it = conversations_.find(slot_conversation_[chosen]);
            if (it != conversations_.end()) it->second.slot = -1;
            slot_conversation_[chosen].clear();
        }
        slot_resident_tokens_[chosen].clear();
        forget_checkpoints(chosen);
        return chosen;
    }

    // The conversational counterpart of assign_to_slot's text path: route a
    // request carrying a conversation_id through the registry (create / continue-
    // warm / rebuild / fail). Reuses prefill_ (append at get_cache_pos for warm;
    // pos 0 for create/rebuild) and activate_slot. Text only — caller gates on no
    // image. See docs/plan-warm-conversational-server.md.
    void assign_conversational_slot(std::shared_ptr<InferenceRequest> req) {
        const std::string cid = req->conversation_id;
        const bool wants_create = (cid == kNewConversation);
        const bool has_continue_id = !cid.empty() && !wants_create;

        Conversation* conv = nullptr;
        bool id_known = false, kv_resident = false, continuable = false;
        if (has_continue_id) {
            auto it = conversations_.find(cid);
            if (it != conversations_.end()) {
                conv = &it->second;
                id_known = true;
                kv_resident = (conv->slot >= 0 && !slots_[conv->slot].busy());
                continuable = (conv->last_closer >= 0);
            }
        }

        const ConvRoute route = classify_conversation_request(
            config_.conversational, wants_create, has_continue_id,
            id_known, kv_resident, continuable);
        switch (route) {
            case ConvRoute::FailModeOff:
                return fail_request(req, "field 'conversation_id': conversational "
                    "mode is not enabled on this server (start it with "
                    "--conversational)");
            case ConvRoute::FailUnknown:
                return fail_request(req, "field 'conversation_id': unknown "
                    "conversation '" + cid + "'; resend the full history with no "
                    "conversation_id to start a new one");
            case ConvRoute::FailNotContinuable:
                return fail_request(req, "field 'conversation_id': conversation '" +
                    cid + "' did not end on a turn boundary (last turn hit a length "
                    "or stop limit); resend the full history to continue");
            case ConvRoute::Stateless:
                return;  // unreachable: callers delegate only non-empty ids
            case ConvRoute::Create:
            case ConvRoute::ContinueWarm:
            case ConvRoute::ContinueRebuild:
                break;
        }
        const bool warm = (route == ConvRoute::ContinueWarm);

        // Render → this turn's tokens (chat-completions is pre-templated).
        std::vector<int32_t> turn_tokens = (req->skip_template && raw_tokenize_)
            ? raw_tokenize_(req->prompt) : tokenize_(req->prompt);

        const int slot_id = warm ? conv->slot : pick_slot_for_conversation();
        if (slot_id < 0)  // every slot active (run loop shouldn't allow it)
            return fail_request(req, "internal error: no free slot available");

        req->started_at = std::chrono::steady_clock::now();
        req->started_awake = config_.awake_clock();
        if (prepare_slot_) {
            try { prepare_slot_(slot_id, *req); }
            catch (const std::exception& e) { return fail_request(req, e.what()); }
        }

        // Build the prefill stream (fed now) and the full BOS-free stream the KV
        // will hold. Warm appends [closer]+turn at the engine position; create and
        // rebuild prefill the whole thing at pos 0.
        std::vector<int32_t> prefill_tokens, tokens;
        int prefill_pos = 0;
        if (warm) {
            if (!get_cache_pos_)
                return fail_request(req, "slot " + std::to_string(slot_id) +
                    ": '--conversational': expected a get_cache_pos callback, "
                    "actual: none (server wiring error)");
            if (conv->last_closer >= 0) prefill_tokens.push_back(conv->last_closer);
            prefill_tokens.insert(prefill_tokens.end(),
                                  turn_tokens.begin(), turn_tokens.end());
            prefill_pos = get_cache_pos_(slot_id);
            tokens = conv->log;
            tokens.insert(tokens.end(), prefill_tokens.begin(), prefill_tokens.end());
        } else {  // Create or ContinueRebuild
            if (conv) {  // Rebuild: replay the log + its closer, then this turn
                tokens = conv->log;
                if (conv->last_closer >= 0) tokens.push_back(conv->last_closer);
            }
            tokens.insert(tokens.end(), turn_tokens.begin(), turn_tokens.end());
            prefill_tokens = tokens;
            prefill_pos = 0;
        }

        req->prompt_tokens = static_cast<int>(tokens.size());
        // One row is kept for the reply: a prompt that fills the context would
        // be prefilled in full and fail on the first decode row. The CLI uses
        // the same bound (src/cli/prompt_budget.h).
        if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context)
            return fail_request(req, "slot " + std::to_string(slot_id) +
                ": prompt too large; expected: <= " +
                std::to_string(config_.max_context - 1) + " tokens, actual: " +
                std::to_string(req->prompt_tokens));

        if (prefill_pos == 0 && clear_slot_) clear_slot_(slot_id);  // reset KV+recurrent
        const int first_token = prefill_(slot_id, prefill_tokens, prefill_pos);
        if (prefill_pos == 0 && get_cache_pos_ && kv_bos_count_ < 0)
            kv_bos_count_ = get_cache_pos_(slot_id) -
                            static_cast<int>(prefill_tokens.size());

        // Bind the slot to the conversation (create mints + returns the id).
        const std::string id = wants_create ? mint_conversation_id() : cid;
        if (wants_create) req->conversation_id = id;  // OUTPUT: returned to client
        Conversation& centry = conversations_[id];
        centry.slot = slot_id;
        centry.last_used = std::chrono::steady_clock::now();
        slot_conversation_[slot_id] = id;

        req->trace.route = "conversational";
        req->trace.reused = tokens.size() - prefill_tokens.size();
        charge(*req, req->started_awake);
        activate_slot(slot_id, req, std::move(tokens), first_token);
    }

    // The deferral tail of assign_to_slot: the request's prefill is a job on the
    // slot now. Bind the request to the slot (not active: it does not decode yet)
    // so cancel, timeout, the trace and a failure all find it.
    void park_prefilling(int slot_id, std::shared_ptr<InferenceRequest> req,
                         std::vector<int32_t>&& tokens, bool observe_bos) {
        Slot& slot = slots_[slot_id];
        slot.request = std::move(req);
        slot.prompt_n = tokens.size();
        slot.context_tokens = std::move(tokens);
        slot.tokens_generated = 0;
        slot.prefilling = true;
        slot.pf->observe_bos = observe_bos;
        slot.pf->order = prefill_order_++;
        prefilling_ids_.insert(slot_id);
        refresh_active_stat();
    }

    // End a cancelled or timed-out prefill. A warm-text request keeps what its
    // finished steps fed: the slot becomes an idle warm slot holding that part
    // of the prompt and the checkpoints saved inside it, so a resend prefills
    // only the rest. Everything else (cache off, or nothing fed) is cleared.
    void end_prefill_early(int slot_id) {
        Slot& slot = slots_[slot_id];
        const size_t have = keepable_prefill_tokens(slot_id);
        if (have == 0) {
            abort_prefill(slot_id);
            return;
        }
        if (slot.pf->plan_valid) commit_plan(slot_id, slot.pf->plan, slot.pf->job->saved_at());
        for (size_t pos : slot_ckpt::trim_above(slot_ckpts_[slot_id], have))
            drop_checkpoint_at(slot_id, pos);
        slot_resident_tokens_[slot_id].assign(
            slot.context_tokens.begin(), slot.context_tokens.begin() + static_cast<long>(have));
        if (conv_store_) conv_save(slot_id, slot_resident_tokens_[slot_id], have, /*request_end=*/true);
        slot_keep_score_[slot_id] = eviction_clock_ + have;   // as release_slot_kv
        slot_released_at_[slot_id] = std::chrono::steady_clock::now();
        keep_prior_age(slot_id);
        std::cout << "[chat-cache] KEPT slot=" << slot_id << ": " << have << " of "
                  << slot.context_tokens.size() << " prompt tokens after a "
                  << slot.request->finish_reason << " prefill" << std::endl;
        prefilling_ids_.erase(slot_id);
        slot.reset();
        refresh_active_stat();
    }

    // How many prompt tokens a stopped prefill may leave resident; 0 = none,
    // clear the slot.
    size_t keepable_prefill_tokens(int slot_id) {
        const Slot& slot = slots_[slot_id];
        if (failure() || !is_warm_text_request(*slot.request) || !get_cache_pos_) return 0;
        const size_t have = slot.pf->job->resident_tokens();
        if (have == 0 || have > slot.context_tokens.size()) return 0;
        // The warm path appends at get_cache_pos == bos + resident: check it
        // here, a slot off by one would corrupt the next reply.
        const int pos = get_cache_pos_(slot_id);
        const int bos = kv_bos_count_ >= 0 ? kv_bos_count_
                                           : (slot.pf->observe_bos ? pos - static_cast<int>(have) : 0);
        if (bos < 0 || bos > 1 || pos != bos + static_cast<int>(have)) {
            std::cerr << "[chat-cache] error: slot " << slot_id
                      << ": kept prefill: KV position expected " << std::max(bos, 0) + static_cast<int>(have)
                      << ", actual " << pos << "; slot cleared" << std::endl;
            return 0;
        }
        kv_bos_count_ = bos;
        return have;
    }

    // Release a slot whose prefill FAILED: the engine stopped mid-compute, so
    // nothing in it can be trusted. Also the path for a stop that keeps nothing.
    void abort_prefill(int slot_id) {
        if (clear_slot_) clear_slot_(slot_id);
        slot_resident_tokens_[slot_id].clear();
        forget_checkpoints(slot_id);
        prefilling_ids_.erase(slot_id);
        slots_[slot_id].reset();
        refresh_active_stat();
    }

    // One prefill chunk for the next prefilling slot (prefill_pick). Cancel and
    // timeout are checked for every prefilling slot first, so a cancelled 60 K
    // prefill stops at the next chunk boundary instead of running to its end,
    // and is counted like any other cancelled / timed-out request.
    void prefill_step() {
        for (int id : std::vector<int>(prefilling_ids_.begin(), prefilling_ids_.end())) {
            Slot& slot = slots_[id];
            if (slot.request->cancelled) {
                slot.request->finish_reason = "cancelled";
                log_slot_end(slot, "cancelled-prefill");
                slot.request->token_queue->finish();
                stats_.requests_cancelled++;
                end_prefill_early(id);
            } else if (request_timed_out(*slot.request)) {
                slot.request->finish_reason = "timeout";
                log_slot_end(slot, "timeout-prefill");
                slot.request->token_queue->finish();
                stats_.requests_timed_out++;
                end_prefill_early(id);
            }
        }
        if (prefilling_ids_.empty()) return;
        std::vector<PrefillCandidate> cands;
        for (int pid : prefilling_ids_)
            cands.push_back({pid, slots_[pid].pf->job->remaining_tokens(), slots_[pid].pf->order});
        const int id = prefill_pick(cands);
        Slot& slot = slots_[id];
        bool done = false;
        const auto chunk_start = config_.awake_clock();
        try {
            done = slot.pf->job->step();
            slot.pf->chunks++;
            if (!done) conv_save_point(id);
            charge(*slot.request, chunk_start);
        } catch (const session::ConvStoreError& e) {
            // A damaged node: drop it and its descendants, and serve the request
            // again without it.
            charge(*slot.request, chunk_start);
            std::shared_ptr<InferenceRequest> req = slot.request;
            conv_load_failed(id, e.what());
            abort_prefill(id);
            assign_to_slot(std::move(req));
            return;
        } catch (const std::exception& e) {
            charge(*slot.request, chunk_start);
            slot.request->error_message = e.what();
            slot.request->finish_reason = "error";
            name_failure(*slot.request);
            log_slot_end(slot, "prefill-error");
            slot.request->token_queue->finish();
            stats_.requests_failed++;
            abort_prefill(id);
            return;
        }
        if (done) finish_prefill(id);
    }

    // The job ran its last chunk: commit the checkpoint plan and start decoding,
    // exactly as the monolithic path does after its prefill call.
    void finish_prefill(int slot_id) {
        Slot& slot = slots_[slot_id];
        const int first_token = slot.pf->job->first_token();
        if (slot.pf->plan_valid) commit_plan(slot_id, slot.pf->plan, slot.pf->job->saved_at());
        if (slot.pf->observe_bos && get_cache_pos_ && kv_bos_count_ < 0)
            kv_bos_count_ = get_cache_pos_(slot_id) - static_cast<int>(slot.context_tokens.size());
        std::shared_ptr<InferenceRequest> req = slot.request;
        std::vector<int32_t> tokens = std::move(slot.context_tokens);
        slot.pf.reset();
        slot.prefilling = false;
        prefilling_ids_.erase(slot_id);
        activate_slot(slot_id, req, std::move(tokens), first_token);
    }

    // assigning_ holds the request while it is in no queue and no slot set, so a
    // fatal exception from here cannot strand its client (fail_unfinished).
    void assign_to_slot(std::shared_ptr<InferenceRequest> req) {
        assigning_ = req;
        place_request(std::move(req));
        assigning_.reset();
    }

    void place_request(std::shared_ptr<InferenceRequest> req) {
        // A latched backend computes nothing: do not touch the engine.
        if (const auto why = failure()) return fail_request(req, *why);
        // Warm conversational server: a request carrying a conversation_id routes
        // through the registry (create/continue/fail), NOT the transparent
        // chat-prefix path. An empty id => the stateless/transparent path below
        // (invariant 1). Image requests ignore conversation_id in v1 (text only).
        if (req->image_bytes.empty() && !req->conversation_id.empty()) {
            assign_conversational_slot(std::move(req));
            return;
        }

        // Warm chat-prefix eligibility (a plain text request, cache on). Drives
        // both prefix-aware slot routing and KV retention. A warm request is
        // tokenized BEFORE slot choice so it can route to the slot whose
        // retained KV is the longest prefix of it.
        const bool warm_text = is_warm_text_request(*req);
        std::vector<int32_t> warm_tokens;
        size_t warm_lcp = 0;
        bool warm_rewind = false;
        bool warm_superseded = false;
        PrefixMatch miss_match{-1, 0};      // closest retained prefix on a MISS
        size_t miss_match_checkpoint = 0;   // that slot's prompt end (0 = none)
        ForkPick fork;                      // src >= 0: a cold miss served by copying instead
        int slot_id;
        if (warm_text)
            warm_tokens = (req->skip_template && raw_tokenize_)
                ? raw_tokenize_(req->prompt) : tokenize_(req->prompt);
        const size_t sent_tokens = warm_tokens.size();   // the request as the client sent it
        // --fast-compaction: warm_tokens, the slot and the cut come from the slot
        // that holds the request's history.
        const bool compacted = warm_text && req->compaction == compaction::Kind::Cold &&
                               use_conversation_slot(*req, warm_tokens, slot_id, warm_lcp, warm_rewind);
        if (compacted) {
            // chosen above
        } else if (warm_text) {
            std::vector<std::vector<size_t>> ckpt_sets(slots_.size());
            std::vector<size_t> prompt_ends(slots_.size(), 0);
            const slot_ckpt::Policy ckpt_policy = checkpoint_policy();
            for (size_t i = 0; i < slots_.size(); ++i) {
                ckpt_sets[i] = slot_ckpt::restorable_positions(slot_ckpts_[i], ckpt_policy);
                prompt_ends[i] = prompt_end_len(i);
            }
            std::vector<double> idle_s(slots_.size());
            const auto now = std::chrono::steady_clock::now();
            for (size_t i = 0; i < slots_.size(); ++i)
                idle_s[i] = std::chrono::duration<double>(now - slot_released_at_[i]).count();
            const WarmPick pick = warm_prefix_pick_set(
                slot_resident_tokens_, slot_active_flags(), warm_tokens,
                ckpt_sets, prompt_ends, slot_keep_score_, idle_s);
            slot_id = pick.slot_id;
            warm_lcp = pick.lcp;
            warm_rewind = pick.rewind;
            warm_superseded = pick.superseded;
            if (pick.lcp == 0) {
                if (config_.slot_fork && fork_slot_ && get_cache_pos_)
                    fork = slot_fork_pick(fork_sources(), pick.slot_id, warm_tokens,
                                          fork_kv_only_, config_.slot_fork_min_tokens);
                // Before the cold slot's stream is cleared: logged on the MISS.
                miss_match = closest_resident_prefix(slot_resident_tokens_, warm_tokens);
                if (miss_match.slot_id >= 0)
                    miss_match_checkpoint = prompt_end_len(static_cast<size_t>(miss_match.slot_id));
            }
        } else {
            slot_id = find_free_slot();
        }
        if (slot_id < 0)
            return fail_request(req, "internal error: no free slot available");
        if (conv_store_) conv_release_held(slot_id, warm_text ? &warm_tokens : nullptr);

        // Conversation store: a chain on disk that reaches well past what the
        // slots in memory offer replaces the warm hit, the rewind or the fork.
        std::vector<session::ConvStore::Node> chain;
        const size_t offered = fork.src >= 0 ? fork.at : warm_lcp;
        if (warm_text && !compacted && conv_store_ && get_cache_pos_ && checkpointed_prefill_ &&
            !(config_.max_context > 0 && static_cast<int>(warm_tokens.size()) >= config_.max_context)) {
            chain = conv_store_->lookup(warm_tokens);
            if (!chain.empty() && chain.back().key.end < offered + config_.conv_store_min_gain) {
                conv_store_->unpin(chain);
                chain.clear();
            }
        }
        if (config_.chat_prefix_cache && warm_lcp == 0 && !warm_superseded)
            note_cold_eviction(slot_id);

        req->started_at = std::chrono::steady_clock::now();
        req->started_awake = config_.awake_clock();
        slots_[slot_id].prior_age.reset();
        if (compacted)
            slots_[slot_id].prior_age.emplace(slot_keep_score_[slot_id], slot_released_at_[slot_id]);

        // Configure this slot's sampler + grammar from the request BEFORE prefill
        // samples the first token, so the whole generation — first token included
        // — honors the request's temperature/top_p/seed and grammar. Fail-loud: a
        // bad GBNF grammar ends the request with a named error and no slot used.
        if (prepare_slot_) {
            try {
                prepare_slot_(slot_id, *req);
            } catch (const std::exception& e) {
                return fail_request(req, e.what());  // slot not consumed
            }
        }

        std::vector<int32_t> tokens;
        int first_token = 0;
        bool deferred = false;   // the prefill became a PrefillJob: finished by prefill_step

        if (!req->image_bytes.empty()) {
            // ── Image request: the integration owns the whole image-prefill flow
            // (tokenize → expand marker → encode → splice → prefill). It writes the
            // expanded token stream (with the soft-token span) back into `tokens`,
            // so slot bookkeeping below is unchanged. Decode after this is identical
            // text decode over the spliced KV cache.
            if (!multimodal_prefill_) {
                return fail_request(req,
                    "slot " + std::to_string(slot_id) +
                    ": parameter 'image': expected a vision-capable server "
                    "(started with --mmproj), actual: no multimodal prefill "
                    "configured (text-only server)");  // slot not consumed
            }
            // A previous warm turn may have retained KV on this slot; an image
            // prefill writes at pos 0, so drop it first (chat-cache off ⇒ no-op).
            clear_retained_if_any(slot_id);
            req->trace.route = "image";
            try {
                first_token = multimodal_prefill_(slot_id, *req, /*start_pos=*/0, tokens);
            } catch (const std::exception& e) {
                // Fail-loud: malformed image, capability mismatch, or over-ceiling
                // prompt. The callback guards before touching the slot KV, so the
                // slot is not consumed.
                return fail_request(req, e.what());
            }
            req->prompt_tokens = static_cast<int>(tokens.size());
        } else if (cached_text_prefill_ && !req->cacheable_prefix_text.empty()) {
            // ── Text prefix-cache request: the integration owns the whole flow
            // (tokenize → split off the cacheable system-prefix → restore/store
            // its KV → prefill only the variable suffix). Like the image branch,
            // it does its own tokenize + oversize guard and writes the full token
            // stream back into `tokens`. Decode after this is identical. The
            // result is byte-identical to the plain prefill below (transparent);
            // a foreign/stale cached blob is refused fail-loud, never re-used.
            clear_retained_if_any(slot_id);  // pos-0 prefill needs a clean slot
            req->trace.route = "system-prefix-cache";
            try {
                first_token = cached_text_prefill_(slot_id, *req, /*start_pos=*/0, tokens);
            } catch (const std::exception& e) {
                return fail_request(req, e.what());  // slot not consumed
            }
            req->prompt_tokens = static_cast<int>(tokens.size());
        } else if (warm_text) {
            // ── Warm chat-prefix request (--chat-prefix-cache). Already
            // tokenized above for routing. On a HIT the matching slot's KV
            // already holds tokens[0,warm_lcp); we append only the suffix at the
            // engine's current position (which already counts any leading BOS),
            // so the result is token-identical to a cold prefill. On a MISS we
            // drop any stale retained KV and prefill the whole prompt at 0. The
            // FULL token stream is recorded as the slot's resident prefix on
            // completion (release_slot_kv), so the next turn can reuse it.
            tokens = std::move(warm_tokens);
            req->prompt_tokens = static_cast<int>(tokens.size());
            if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context) {
                return fail_request(req,
                    "slot " + std::to_string(slot_id) +
                    ": prompt too large; expected: <= " + std::to_string(config_.max_context - 1) +
                    " tokens, actual: " + std::to_string(req->prompt_tokens));  // slot not consumed
            }
            if (!chain.empty()) {
                // ── Restore from the conversation store into this slot.
                clear_retained_if_any(slot_id);
                const size_t at = chain.back().key.end;
                req->trace.route = "disk-restore";
                req->trace.reused = at;
                try {
                    if (clear_slot_) clear_slot_(slot_id);
                    if (interleave_active()) {
                        Slot& slot = slots_[slot_id];
                        slot.request = req;   // cancel, timeout and errors find it
                        slot.pf = std::make_unique<PendingPrefill>();
                        slot.pf->last_stored = at;
                        slot.pf->job = std::make_unique<RestoreJob>(this, slot_id, std::move(chain),
                                                                    tokens, offered);
                        deferred = true;
                    } else {
                        const auto t0 = std::chrono::steady_clock::now();
                        try {
                            for (size_t i = 0; i < chain.size(); ++i)
                                conv_load_node(slot_id, chain, i, tokens);
                        } catch (...) {
                            conv_store_->unpin(chain);
                            throw;
                        }
                        conv_restored(slot_id, chain, offered, std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
                        conv_store_->unpin(chain);
                        const int pos = get_cache_pos_(slot_id);
                        kv_bos_count_ = pos - static_cast<int>(at);
                        const std::vector<int32_t> suffix(tokens.begin() + static_cast<long>(at), tokens.end());
                        note_reuse_boundary(slot_id, at);
                        first_token = warm_prefill(slot_id, suffix, pos, at, prompt_marks(tokens), &deferred);
                    }
                } catch (const session::ConvStoreError& e) {
                    conv_load_failed(slot_id, e.what());
                    if (clear_slot_) clear_slot_(slot_id);
                    forget_checkpoints(slot_id);
                    return assign_to_slot(std::move(req));
                } catch (const std::exception& e) {
                    if (clear_slot_) clear_slot_(slot_id);
                    forget_checkpoints(slot_id);
                    return fail_request(req, e.what());
                }
            } else if (fork.src >= 0) {
                // ── Slot fork: the closest prefix is in a slot that is still
                // decoding. Copy its state up to fork.at into this free slot,
                // prefill the rest. The source is not touched.
                clear_retained_if_any(slot_id);  // the destination's stale warm state goes
                const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
                try {
                    fork_slot_(fork.src, slot_id, bos + static_cast<int>(fork.at), fork.from, fork.at);
                    const int pos = get_cache_pos_(slot_id);
                    const std::vector<int32_t> suffix(
                        tokens.begin() + static_cast<long>(fork.at), tokens.end());
                    note_reuse_boundary(slot_id, fork.at);
                    first_token = warm_prefill(slot_id, suffix, pos, fork.at,
                                               prompt_marks(tokens), &deferred);
                    std::cout << "[chat-cache] FORK slot=" << slot_id << " from slot="
                              << fork.src << " at pos=" << fork.at << ", prefilled "
                              << suffix.size() << " suffix (matched " << fork.matched
                              << (fork.from == ForkFrom::PromptEnd ? ", its prompt-end checkpoint"
                                  : fork.from == ForkFrom::ReuseBoundary ? ", its reuse-boundary checkpoint"
                                  : fork.from == ForkFrom::Checkpoint ? ", one of its checkpoints"
                                  : ", KV only")
                              << ")" << std::endl;
                } catch (const std::exception& e) {
                    // The destination may hold half a fork: leave the SLOT usable.
                    if (clear_slot_) clear_slot_(slot_id);
                    slot_resident_tokens_[slot_id].clear();
                    forget_checkpoints(slot_id);
                    return fail_request(req,
                        "slot " + std::to_string(slot_id) + ": fork from slot " +
                        std::to_string(fork.src) + " at " + std::to_string(fork.at) +
                        " failed; expected: a copied prefix, actual: " + e.what());
                }
                req->trace.route = "fork";
                req->trace.reused = fork.at;
                req->trace.closest_slot = fork.src;
                req->trace.closest_matched = fork.matched;
                req->trace.closest_checkpoint = prompt_end_len(static_cast<size_t>(fork.src));
            } else if (warm_lcp > 0) {
                if (!get_cache_pos_) {
                    return fail_request(req,
                        "slot " + std::to_string(slot_id) +
                        ": '--chat-prefix-cache': expected a get_cache_pos "
                        "callback, actual: none (server wiring error)");  // slot not consumed
                }
                // A checkpoint hit first cuts the slot back to its last prompt
                // end: recurrent state restored, KV position = bos + lcp (the
                // rows past it are rewritten by the suffix).
                const char* rewind_to = "prompt-end";
                if (warm_rewind) {
                    const int bos = kv_bos_count_ >= 0 ? kv_bos_count_ : 0;
                    for (const slot_ckpt::Entry& e : slot_ckpts_[slot_id])
                        if (e.pos == warm_lcp) rewind_to = slot_ckpt::role_name(e.roles);
                    rewind_slot_(slot_id, bos + static_cast<int>(warm_lcp), warm_lcp);
                    slot_resident_tokens_[slot_id].resize(warm_lcp);
                    // States saved past the cut describe a stream that is gone.
                    for (size_t pos : slot_ckpt::trim_above(slot_ckpts_[slot_id], warm_lcp))
                        drop_checkpoint_at(slot_id, pos);
                }
                const int pos = get_cache_pos_(slot_id);
                const std::vector<int32_t> suffix(
                    tokens.begin() + static_cast<long>(warm_lcp), tokens.end());
                note_reuse_boundary(slot_id, warm_lcp);
                first_token = warm_prefill(slot_id, suffix, pos, warm_lcp,
                                           prompt_marks(tokens), &deferred);
                req->trace.route = warm_rewind ? "warm-rewind" : "warm-hit";
                req->trace.reused = warm_lcp;
                std::cout << "[chat-cache] HIT slot=" << slot_id << ": reused "
                          << warm_lcp << " tokens"
                          << (warm_rewind ? std::string(" (rewound to its ") + rewind_to + " checkpoint)"
                                          : std::string())
                          << ", prefilled " << suffix.size()
                          << " suffix at pos " << pos << std::endl;
            } else {
                clear_retained_if_any(slot_id);  // drop stale KV; prefill at 0
                first_token = warm_prefill(slot_id, tokens, /*start_pos=*/0, 0,
                                           prompt_marks(tokens), &deferred);
                // Observe the model's leading-BOS count once: after a pos-0
                // prefill of N tokens the KV is at bos + N (the callback prepends
                // BOS for Gemma -it). Needed to retain exactly the materialized KV.
                // A deferred prefill observes it when its job ends.
                if (!deferred && get_cache_pos_ && kv_bos_count_ < 0)
                    kv_bos_count_ = get_cache_pos_(slot_id) - static_cast<int>(tokens.size());
                req->trace.route = warm_superseded ? "cold-superseded" : "cold";
                req->trace.closest_slot = miss_match.slot_id;
                req->trace.closest_matched = miss_match.matched;
                req->trace.closest_checkpoint = miss_match_checkpoint;
                std::cout << "[chat-cache] MISS slot=" << slot_id << ": prefilled "
                          << tokens.size() << " tokens cold";
                if (miss_match.slot_id < 0) {
                    std::cout << " (no cached prefix matches)";
                } else {
                    std::cout << " (closest cache: slot " << miss_match.slot_id
                              << " matched " << miss_match.matched << " tokens";
                    if (miss_match_checkpoint > 0)
                        std::cout << ", its prompt ended at " << miss_match_checkpoint;
                    std::cout << ")";
                }
                std::cout << std::endl;
            }

        } else {
            // Tokenize prompt. skip_template requests (chat-completions, already
            // fully <|im_start|>-rendered) bypass the single-user-turn wrap.
            tokens = (req->skip_template && raw_tokenize_)
                ? raw_tokenize_(req->prompt)
                : tokenize_(req->prompt);
            req->prompt_tokens = static_cast<int>(tokens.size());

            // Fail-loud guard: an oversized prompt would overflow the per-slot KV
            // cache (a downstream GGML_ASSERT abort). Reject it here with a named
            // error naming the slot, the expected ceiling, and the actual count.
            if (config_.max_context > 0 && req->prompt_tokens >= config_.max_context) {
                return fail_request(req,
                    "slot " + std::to_string(slot_id) +
                    ": prompt too large; expected: <= " + std::to_string(config_.max_context - 1) +
                    " tokens, actual: " + std::to_string(req->prompt_tokens));  // slot not consumed
            }

            // Stateless: every request prefills its full prompt fresh at
            // position 0 (no system-prompt prefix cache). Drop any retained KV /
            // conversation binding first (no-op unless a cache/mode left some) so
            // the pos-0 prefill — and hybrid recurrent state — starts clean.
            clear_retained_if_any(slot_id);
            // Wrapped like every sibling prefill above (multimodal :1004,
            // cached-text :1025). It was NOT, and that was a real defect: this is
            // the ordinary /v1/completions path, and prefill_ genuinely throws
            // here — the oversize-prompt guard and any engine fail-loud both
            // surface as exceptions. Unwrapped, such a throw escaped
            // assign_to_slot, so the request was never activated, its TokenQueue
            // was never finish()ed, and the HTTP thread blocked forever in
            // pop_blocking: the client hung instead of getting an error. Found
            // 2026-09-02 while testing a slot-hygiene assertion on this path.
            try {
                if (interleave_active()) {
                    begin_deferred(slot_id, tokens, /*start_pos=*/0, 0, {}, nullptr);
                    deferred = true;
                } else {
                    first_token = prefill_(slot_id, tokens, /*start_pos=*/0);
                }
            } catch (const std::exception& e) {
                // Leave the SLOT recoverable, not just the server. A prefill can
                // fail part-way with KV already written, and nothing else clears
                // it: the slot is never activated, so no release fires, and every
                // later request routed here would fail on the same debris —
                // one failure would poison the slot for the process lifetime.
                if (clear_slot_) clear_slot_(slot_id);
                return fail_request(req, e.what());  // slot not consumed
            }
        }

        if (compacted) {
            req->trace.route = "compaction-warm";
            req->prompt_tokens = static_cast<int>(sent_tokens);
        } else if (req->compaction == compaction::Kind::Shared) {
            req->trace.route = "compaction-shared";
            req->prompt_tokens--;   // the route appended </think>
        }
        charge(*req, req->started_awake);   // placement, and a monolithic prefill
        if (deferred) {
            park_prefilling(slot_id, std::move(req), std::move(tokens),
                            /*observe_bos=*/warm_text && fork.src < 0 && warm_lcp == 0);
            return;
        }
        activate_slot(slot_id, req, std::move(tokens), first_token);
    }

    // Record one generated token against a slot's request: deliver it to streaming
    // consumers, fold it into the canonical output_text, and decide whether the
    // request is now complete. Callers must set slot.tokens_generated to the count
    // including this token before calling. Returns true when generation is done;
    // the request's finish_reason is set on the boundary.
    bool deliver_token(Slot& slot, int token) {
        auto& req = *slot.request;

        // Always deliver the raw token id to streaming consumers.
        req.token_queue->push(token);
        stats_.tokens_generated++;
        if (!config_.token_log_path.empty()) slot.generated_ids.push_back(token);

        if (is_stop_token_(token)) {
            req.finish_reason = "stop";
            slot.end_token = token;  // clean turn closer for conversational continue
            return true;
        }

        req.completion_tokens = slot.tokens_generated;
        req.output_text += detokenize_(token);
        slot.context_tokens.push_back(token);
        slot.last_token = token;

        // Stop strings (item 2): end the output *before* the first match.
        for (const auto& s : req.stop) {
            if (s.empty()) continue;
            size_t pos = req.output_text.find(s);
            if (pos != std::string::npos) {
                req.output_text.erase(pos);
                req.finish_reason = "stop";
                return true;
            }
        }

        // Grammar completion (item 4): the slot's grammar has reached an
        // accepting state after this token — the constrained output is complete,
        // so stop (mirrors the CLI's is_accepting_state() break). The grammar
        // was already advanced by accept_token in the prefill/decode callback,
        // so this reflects post-token state. No-op when no grammar is attached.
        if (slot_complete_ && slot_complete_(slot.slot_id)) {
            req.finish_reason = "stop";
            return true;
        }

        // max_tokens bound (item 3): clean termination, reason reported.
        if (slot.tokens_generated >= req.max_tokens) {
            req.finish_reason = "length";
            return true;
        }

        // Runaway guard: every delivery path (first token, batched, speculative)
        // comes through here, so one check covers all of them.
        if (config_.repetition_guard &&
            slot.tokens_generated % kLoopCheckEvery == 0 &&
            slot.context_tokens.size() >= slot.prompt_n &&
            tail_is_verbatim_loop(slot.context_tokens, slot.prompt_n)) {
            req.finish_reason = "repetition";
            return true;
        }
        return false;
    }

    // A request deliver_token ended: "repetition" is its own outcome, every
    // other reason (stop, length) is a completion.
    void count_delivered_end(const InferenceRequest& req) {
        if (req.finish_reason == "repetition") stats_.requests_repetition++;
        else stats_.requests_completed++;
    }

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
    void log_slot_end(const Slot& slot, const char* where) {
        const auto& req = *slot.request;
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - req.started_at).count();
        // elapsed minus any time the machine slept.
        const double awake_s = std::chrono::duration<double>(
            config_.awake_clock() - req.started_awake).count();
        // The timeout's own measure.
        const double charged_s =
            std::chrono::duration<double>(req.charged).count();
        std::cout << "[server-stop] slot=" << slot.slot_id
                  << " reason=" << req.finish_reason
                  << " where=" << where
                  << " gen=" << slot.tokens_generated
                  << " max_tokens=" << req.max_tokens
                  << " elapsed=" << elapsed_s << "s"
                  << " awake=" << awake_s << "s"
                  << " charged=" << charged_s << "s"
                  << " timeout=" << config_.request_timeout.count() << "s"
                  << std::endl;
        write_token_log(slot);
        write_request_trace(slot, where);
    }

    // One line per finished request (deliver, stop, timeout, cancel — every
    // path through log_slot_end), plus every request that never reached a slot
    // (rejected, cancelled while queued, failed at shutdown — log_request_end,
    // traced with slot -1 and no materialized tokens). The path is checked at
    // startup (fail-loud); a write that fails later is reported on stderr and
    // serving goes on — a full disk must not take down the user's server.
    void write_request_trace(const Slot& slot, const char* where) {
        write_request_trace(slot.request, slot.slot_id, slot.prompt_n,
                            slot.context_tokens, slot.tokens_generated, where);
    }

    // The core writer, shared with the slot-less requests above. Every field
    // keeps its meaning; a request that never started (no started_at) has no
    // prefill, and its whole life is queue time.
    void write_request_trace(const std::shared_ptr<InferenceRequest>& req,
                             int slot_id, size_t prompt_n,
                             const std::vector<int32_t>& context_tokens,
                             int generated, const char* where) {
        if (config_.request_trace_path.empty()) return;
        using namespace std::chrono;
        const auto now = steady_clock::now();
        const auto ms = [](steady_clock::duration d) {
            return static_cast<long long>(duration_cast<milliseconds>(d).count());
        };
        const size_t pn = std::min(prompt_n, context_tokens.size());
        const bool started = req->started_at.time_since_epoch().count() != 0;
        TraceLine t;
        t.total_ms = ms(now - (started ? req->started_at : req->submitted_at));
        t.t_ms = static_cast<long long>(duration_cast<milliseconds>(
                     system_clock::now().time_since_epoch()).count()) - t.total_ms;
        t.slot = slot_id;
        t.route = req->trace.route;
        t.finish = req->finish_reason;
        t.where = where;
        t.prompt = pn;
        t.reused = req->trace.reused;
        t.closest_slot = req->trace.closest_slot;
        t.closest_matched = req->trace.closest_matched;
        t.closest_checkpoint = req->trace.closest_checkpoint;
        t.max_tokens = req->max_tokens;
        t.generated = generated;
        t.queue_ms = started ? ms(req->started_at - req->submitted_at) : 0;
        // A request refused after it started (e.g. prompt too large) never
        // prefilled: prefilled_at is unset, and the difference would be a
        // large negative number.
        const bool prefilled = req->trace.prefilled_at.time_since_epoch().count() != 0;
        t.prefill_ms = (started && prefilled) ? ms(req->trace.prefilled_at - req->started_at) : 0;
        t.decode_ms = prefilled ? ms(now - req->trace.prefilled_at) : 0;
        t.drafted_steps = req->trace.drafted_steps;
        t.undrafted_steps = req->trace.undrafted_steps;
        t.tokens_drafted = req->trace.tokens_drafted;
        t.tokens_accepted = req->trace.tokens_accepted;
        t.multi_slot_passes = req->trace.multi_slot_passes;
        t.drafter = config_.trace_drafter;
        t.drafter_steps = req->trace.drafter_steps;
        t.drafter_drafted = req->trace.drafter_drafted;
        t.drafter_accepted = req->trace.drafter_accepted;
        t.grammar = !req->grammar.empty();
        t.temperature = req->temperature;
        t.top_k = req->top_k;
        t.top_p = req->top_p;
        t.min_p = req->min_p;
        t.prefix_hashes = prefix_block_hashes(context_tokens, pn, kTraceBlock);
        t.prompt_hash = prompt_hash(context_tokens, pn);
        if (is_stop_token_)
            for (size_t i = 0; i < pn; ++i)
                if (is_stop_token_(context_tokens[i])) t.stop_positions.push_back(i);
        std::ofstream out(config_.request_trace_path, std::ios::app);
        if (out) out << format_trace_line(t) << "\n";
        if (!out)
            std::cerr << "[request-trace] error: slot " << slot_id
                      << ": expected an appendable file, actual '"
                      << config_.request_trace_path << "' failed; request not traced"
                      << std::endl;
    }

    // The [server-stop] line + trace line for a request that never reached a
    // slot: the same visibility every slot-served request gets, so no accepted
    // request can end without a line in the log and in --request-trace.
    void log_request_end(const std::shared_ptr<InferenceRequest>& req,
                         int slot_id, const char* where) {
        const auto& r = *req;
        const bool started = r.started_at.time_since_epoch().count() != 0;
        const auto start = started ? r.started_at : r.submitted_at;
        const double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << "[server-stop] slot=" << slot_id
                  << " reason=" << r.finish_reason
                  << " where=" << where
                  << " gen=" << r.completion_tokens
                  << " max_tokens=" << r.max_tokens
                  << " elapsed=" << elapsed_s << "s"
                  << " timeout=" << config_.request_timeout.count() << "s"
                  << std::endl;
        write_request_trace(req, slot_id, 0, {}, 0, where);
    }

    // One JSON object per completed request, appended to config_.token_log_path.
    // Called from log_slot_end, which every completion path already converges on,
    // so no exit route can silently skip it. Fail-loud on an unopenable path:
    // a logging flag that silently does nothing is worse than no flag.
    void write_token_log(const Slot& slot) {
        if (config_.token_log_path.empty()) return;
        std::ofstream out(config_.token_log_path, std::ios::app);
        if (!out) {
            throw std::runtime_error(
                "write_token_log: token_log_path expected an appendable file, actual '"
                + config_.token_log_path + "' (slot " + std::to_string(slot.slot_id) + ")");
        }
        const auto& req = *slot.request;
        const size_t pn = std::min(slot.prompt_n, slot.context_tokens.size());
        out << "{\"slot\":" << slot.slot_id
            << ",\"finish_reason\":\"" << req.finish_reason << "\""
            << ",\"n_prompt\":" << pn
            << ",\"n_generated\":" << slot.generated_ids.size()
            << ",\"max_tokens\":" << req.max_tokens
            << ",\"grammar\":" << (req.grammar.empty() ? "false" : "true")
            << ",\"prompt\":[";
        for (size_t i = 0; i < pn; ++i) out << (i ? "," : "") << slot.context_tokens[i];
        out << "],\"generated\":[";
        for (size_t i = 0; i < slot.generated_ids.size(); ++i)
            out << (i ? "," : "") << slot.generated_ids[i];
        out << "]}\n";
    }

    void decode_step() {
        // Speculative decoding (--speculative): engage ONLY when exactly one
        // slot is active. speculative_decode_ unset (the default) leaves this
        // whole branch dead — decode_step() falls straight through to the
        // unchanged batched path below, which is what the byte-identical
        // gate (speculation OFF) depends on. See the SpeculativeDecodeFunc
        // comment above for why >1 slot is never attempted.
        if (speculative_decode_) {
            if (active_slot_ids_.size() == 1) {
                const int slot_id = *active_slot_ids_.begin();
                const bool eligible =
                    !speculative_eligible_ || speculative_eligible_(slot_id);
                if (eligible) {
                    spec_fallback_logged_ = false;  // re-arm the edge-triggered log
                    decode_step_speculative(slot_id);
                    return;
                }
                log_speculative_fallback(
                    "grammar active on slot " + std::to_string(slot_id));
            } else {
                log_speculative_fallback(
                    std::to_string(active_slot_ids_.size()) +
                    " active slots (>1) — speculation's draft-position batch "
                    "axis does not compose with the slot batch axis");
            }
        }

        if (copy_speculate_ && active_slot_ids_.size() > 1 && copy_speculate_batch_step()) return;
        if (copy_speculate_ && copy_speculate_step()) return;

        // Gather tokens from all active slots
        std::vector<int32_t> batch_tokens;
        std::vector<int> batch_slot_ids;

        for (int slot_id : active_slot_ids_) {
            batch_tokens.push_back(slots_[slot_id].last_token);
            batch_slot_ids.push_back(slot_id);
        }

        // Single batched forward pass - returns next token for each slot.
        //
        // A throw here is a backend compute failure (engine/graph_compute.h) —
        // in practice a Metal command-buffer failure, usually GPU OOM. It is not
        // per-request bad input: the pass computed nothing, so EVERY slot in this
        // batch is affected and none of them has a next token. Fail them all with
        // the named error rather than let the exception escape run(), which is
        // launched as a bare std::thread and would std::terminate the server.
        //
        // Metal latches this state, so subsequent batches will fail the same way.
        // That is deliberate and honest: every client gets a clear error until the
        // process is restarted, instead of one wrong answer followed by more.
        std::vector<int> next_tokens;
        // Every slot of the batch takes part in the step and is charged all of
        // it (not 1/n): a request's budget does not grow with its neighbours.
        const auto step_start = config_.awake_clock();
        try {
            next_tokens = batched_decode_(batch_tokens, batch_slot_ids);
        } catch (const std::exception& e) {
            for (int slot_id : batch_slot_ids) {
                auto& slot = slots_[slot_id];
                if (slot.request) {
                    charge(*slot.request, step_start);
                    slot.request->error_message = e.what();
                    slot.request->finish_reason = "error";
                    name_failure(*slot.request);
                    log_slot_end(slot, "decode-error");
                    slot.request->token_queue->finish();
                    stats_.requests_failed++;
                }
                // Same teardown the normal completion path uses.
                release_slot_kv(slot_id);
                slots_[slot_id].reset();
                active_slot_ids_.erase(slot_id);
            }
            refresh_active_stat();
            return;
        }

        const auto step_time = config_.awake_clock() - step_start;
        for (int slot_id : batch_slot_ids) {
            slots_[slot_id].request->charged += step_time;
            slots_[slot_id].request->trace.undrafted_steps++;
        }

        // Process results
        std::vector<int> slots_to_remove;

        for (size_t i = 0; i < batch_slot_ids.size(); ++i) {
            int slot_id = batch_slot_ids[i];
            auto& slot = slots_[slot_id];
            int next_token = next_tokens[i];

            // Check for cancellation
            if (slot.request->cancelled) {
                slot.request->finish_reason = "cancelled";
                log_slot_end(slot, "cancelled");
                slots_to_remove.push_back(slot_id);
                slot.request->token_queue->finish();
                stats_.requests_cancelled++;
                continue;
            }

            // Check for timeout
            if (request_timed_out(*slot.request)) {
                slot.request->finish_reason = "timeout";
                log_slot_end(slot, "timeout");
                slots_to_remove.push_back(slot_id);
                slot.request->token_queue->finish();
                stats_.requests_timed_out++;
                continue;
            }

            // Deliver token, fold into output_text, decide completion (eos / stop / max_tokens)
            slot.tokens_generated++;
            if (deliver_token(slot, next_token)) {
                log_slot_end(slot, "deliver");
                slots_to_remove.push_back(slot_id);
                slot.request->token_queue->finish();
                count_delivered_end(*slot.request);
            }
        }

        // Cleanup completed slots: retain the KV as a warm prefix (chat-cache,
        // warm text request) or clear it (default). Reads slot state, so it runs
        // BEFORE reset().
        for (int slot_id : slots_to_remove) {
            release_slot_kv(slot_id);
            slots_[slot_id].reset();
            active_slot_ids_.erase(slot_id);
        }
        refresh_active_stat();
    }

    // Edge-triggered operator log: prints once when the engine ENTERS a
    // fallback stretch (was speculating, now isn't — or never got to start),
    // and stays silent while it continues, however many steps that takes.
    // decode_step() clears the latch the moment speculation resumes, so a
    // later re-entry logs again. This is a policy choice (batch axes don't
    // compose past one slot, or a grammar request), not an error: the
    // request is served correctly by the batched path either way.
    void log_speculative_fallback(const std::string& reason) {
        if (spec_fallback_logged_) return;
        std::cout << "[speculative] fallback to batched decode: " << reason
                  << std::endl;
        spec_fallback_logged_ = true;
    }

    void count_copy_pass(int slot_id, bool shared) {
        auto& t = slots_[slot_id].request->trace;
        const DraftCount c = draft_count_ ? draft_count_(slot_id) : DraftCount{};
        if (c.drafted > 0) t.drafted_steps++;
        else t.undrafted_steps++;
        t.tokens_drafted += c.drafted;
        t.tokens_accepted += c.accepted;
        if (c.drafter) {
            t.drafter_steps++;
            t.drafter_drafted += c.drafted;
            t.drafter_accepted += c.accepted;
        }
        if (shared) t.multi_slot_passes++;
    }

    // Copy speculation's step, when exactly one eligible slot is decoding.
    // False => nothing was done and the batched path takes this step (also for
    // a cancelled or timed-out request, so it ends there like any other).
    bool copy_speculate_step() {
        if (active_slot_ids_.size() != 1) {
            if (!copy_speculate_batch_)
                log_speculative_fallback(std::to_string(active_slot_ids_.size()) +
                                         " active slots (>1) — one pass per step verifies one slot's draft");
            else if (active_slot_ids_.size() > copy_batch_max_slots_)
                log_speculative_fallback(std::to_string(active_slot_ids_.size()) +
                                         " active slots, one pass takes " + std::to_string(copy_batch_max_slots_));
            return false;
        }
        const int slot_id = *active_slot_ids_.begin();
        if (speculative_eligible_ && !speculative_eligible_(slot_id)) {
            log_speculative_fallback("grammar or banned tokens on slot " + std::to_string(slot_id));
            return false;
        }
        spec_fallback_logged_ = false;
        Slot& slot = slots_[slot_id];
        if (slot.request->cancelled || request_timed_out(*slot.request)) return false;

        const std::vector<int32_t> prompt_tokens(
            slot.context_tokens.begin(), slot.context_tokens.begin() + slot.request->prompt_tokens);
        const std::vector<int32_t> generated_tokens(
            slot.context_tokens.begin() + slot.request->prompt_tokens, slot.context_tokens.end());
        bool ended = false;
        auto emit = [&](int32_t tok) {
            slot.tokens_generated++;
            ended = deliver_token(slot, tok);
            return !ended;
        };
        auto teardown = [this, slot_id]() {
            release_slot_kv(slot_id);
            slots_[slot_id].reset();
            active_slot_ids_.erase(slot_id);
            refresh_active_stat();
        };
        const auto step_start = config_.awake_clock();
        try {
            const bool stepped = copy_speculate_(slot_id, prompt_tokens, generated_tokens, emit);
            charge(*slot.request, step_start);
            if (!stepped) return false;
            count_copy_pass(slot_id, /*shared=*/false);
        } catch (const std::exception& e) {
            charge(*slot.request, step_start);
            // Same fail-loud contract as the batched path's compute failure.
            slot.request->error_message = e.what();
            slot.request->finish_reason = "error";
            name_failure(*slot.request);
            log_slot_end(slot, "decode-error");
            slot.request->token_queue->finish();
            stats_.requests_failed++;
            teardown();
            return true;
        }
        if (ended) {
            log_slot_end(slot, "deliver-speculative");
            slot.request->token_queue->finish();
            count_delivered_end(*slot.request);
            teardown();
        }
        return true;
    }

    // Copy speculation's step for every decoding slot at once. False => nothing
    // was done (too many slots, a cancelled or timed-out one, or no draft worth
    // verifying) and the batched path takes the step.
    bool copy_speculate_batch_step() {
        if (!copy_speculate_batch_ || active_slot_ids_.size() < 2 ||
            active_slot_ids_.size() > copy_batch_max_slots_)
            return false;
        const std::vector<int> ids(active_slot_ids_.begin(), active_slot_ids_.end());
        for (int id : ids)
            if (slots_[id].request->cancelled || request_timed_out(*slots_[id].request)) return false;

        std::vector<char> ended(ids.size(), 0);
        std::vector<CopySlot> batch(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const int id = ids[i];
            Slot& slot = slots_[id];
            const auto split = slot.context_tokens.begin() + slot.request->prompt_tokens;
            batch[i].slot_id = id;
            batch[i].prompt_tokens.assign(slot.context_tokens.begin(), split);
            batch[i].generated_tokens.assign(split, slot.context_tokens.end());
            batch[i].draft = !speculative_eligible_ || speculative_eligible_(id);
            batch[i].emit = [this, id, i, &ended](int32_t tok) {
                Slot& s = slots_[id];
                s.tokens_generated++;
                ended[i] = deliver_token(s, tok);
                return !ended[i];
            };
        }
        auto teardown = [this](int id) {
            release_slot_kv(id);
            slots_[id].reset();
            active_slot_ids_.erase(id);
            refresh_active_stat();
        };
        // As the batched step: every slot takes part and is charged all of it.
        const auto step_start = config_.awake_clock();
        try {
            if (!copy_speculate_batch_(batch)) return false;
        } catch (const std::exception& e) {
            // The pass computes for every slot at once: all of them fail.
            for (int id : ids) {
                Slot& slot = slots_[id];
                charge(*slot.request, step_start);
                slot.request->error_message = e.what();
                slot.request->finish_reason = "error";
                name_failure(*slot.request);
                log_slot_end(slot, "decode-error");
                slot.request->token_queue->finish();
                stats_.requests_failed++;
                teardown(id);
            }
            return true;
        }
        spec_fallback_logged_ = false;
        const auto step_time = config_.awake_clock() - step_start;
        for (int id : ids) {
            slots_[id].request->charged += step_time;
            count_copy_pass(id, /*shared=*/true);
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!ended[i]) continue;
            Slot& slot = slots_[ids[i]];
            log_slot_end(slot, "deliver-speculative");
            slot.request->token_queue->finish();
            count_delivered_end(*slot.request);
            teardown(ids[i]);
        }
        return true;
    }

    // One speculative decode step for the single active slot (decode_step()
    // has already confirmed eligibility). Delivers 0..K+1 tokens through the
    // same deliver_token() every other path uses, so termination (stop token,
    // stop string, grammar, max_tokens) is decided identically regardless of
    // how many tokens a step produces.
    void decode_step_speculative(int slot_id) {
        Slot& slot = slots_[slot_id];
        auto teardown = [this, slot_id]() {
            release_slot_kv(slot_id);
            slots_[slot_id].reset();
            active_slot_ids_.erase(slot_id);
            refresh_active_stat();
        };

        // A token drafted/verified by the PRIOR speculative step but not yet
        // delivered must be delivered now — see Slot::last_token_pending.
        // Cleared unconditionally: whether or not it turns out to be a stop
        // token, this step is done deciding its fate.
        if (slot.last_token_pending) {
            slot.last_token_pending = false;
            slot.tokens_generated++;
            if (deliver_token(slot, slot.last_token)) {
                log_slot_end(slot, "deliver-speculative");
                slot.request->token_queue->finish();
                count_delivered_end(*slot.request);
                teardown();
                return;
            }
        }

        // Draft sources read the same two vectors the CLI passes them
        // (sampling/draft_source.h DraftContext): the original prompt, and
        // everything generated since — INCLUDING the token just delivered
        // above, which is what this step is about to feed through the model
        // and draft a continuation from.
        std::vector<int32_t> prompt_tokens(
            slot.context_tokens.begin(),
            slot.context_tokens.begin() + slot.request->prompt_tokens);
        std::vector<int32_t> generated_tokens(
            slot.context_tokens.begin() + slot.request->prompt_tokens,
            slot.context_tokens.end());

        SpeculativeStepResult result;
        const auto step_start = config_.awake_clock();
        try {
            result = speculative_decode_(slot_id, slot.last_token,
                                         prompt_tokens, generated_tokens);
            charge(*slot.request, step_start);
        } catch (const std::exception& e) {
            charge(*slot.request, step_start);
            // Same fail-loud contract as the batched path's compute failure:
            // this slot's request gets a named error, the slot is released.
            slot.request->error_message = e.what();
            slot.request->finish_reason = "error";
            name_failure(*slot.request);
            log_slot_end(slot, "decode-error");
            slot.request->token_queue->finish();
            stats_.requests_failed++;
            teardown();
            return;
        }

        // Cancellation / timeout: checked once per step, same contract as
        // the batched path. A step here can now cover several tokens (up to
        // the draft width), so a cancelled/timed-out request may discard
        // that many already-computed-but-undelivered tokens instead of at
        // most one — the compute already happened either way (the batched
        // path also discards one already-computed token on the same check);
        // this bounds the discard at the draft width, not an unbounded
        // amount. Detection itself is not delayed: still checked every step.
        if (slot.request->cancelled) {
            slot.request->finish_reason = "cancelled";
            log_slot_end(slot, "cancelled");
            slot.request->token_queue->finish();
            stats_.requests_cancelled++;
            teardown();
            return;
        }
        if (request_timed_out(*slot.request)) {
            slot.request->finish_reason = "timeout";
            log_slot_end(slot, "timeout");
            slot.request->token_queue->finish();
            stats_.requests_timed_out++;
            teardown();
            return;
        }

        for (int32_t tok : result.delivered_tokens) {
            slot.tokens_generated++;
            if (deliver_token(slot, tok)) {
                log_slot_end(slot, "deliver-speculative");
                slot.request->token_queue->finish();
                count_delivered_end(*slot.request);
                teardown();
                return;
            }
        }

        if (result.has_next) {
            slot.last_token = result.next_token;
            slot.last_token_pending = true;
        }
        // !has_next with no delivered token having completed the slot would
        // mean the integration returned a result that neither continues nor
        // terminates — a wiring bug in the SpeculativeDecodeFunc, not a
        // request-level condition. try_speculative_step's contract (an
        // attempted draft always yields either an accepted prefix ending on
        // eos, or a bonus token to continue with) rules this out; nothing
        // else to do here.
    }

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
    std::shared_ptr<session::ConvStore> conv_store_;   // --conv-store; null = off
    ConvCaptureFunc conv_capture_;
    ConvLoadFunc conv_load_;
    session::ConvStore::Key conv_failed_;              // the node a failing load was on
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
    std::vector<std::optional<HeldNode>> conv_held_;   // per slot: copied, not yet written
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