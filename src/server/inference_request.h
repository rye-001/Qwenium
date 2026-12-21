#pragma once
// inference_request.h — what a request is between the HTTP threads and the
// inference thread: the request, its token queue, the request queue, a slot and
// the server's counters.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <ctime>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "fast_compaction.h"
#include "slot_checkpoints.h"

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

}  // namespace qinf
