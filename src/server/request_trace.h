#pragma once
// request_trace.h — the files that record finished requests: the
// --request-trace line (counts, times and prefix hashes) and the --token-log
// line (token ids).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "inference_request.h"

namespace qinf::request_trace {

inline constexpr size_t kTraceBlock = 256;

// FNV-1a over the token ids, emitted after every full `block` tokens: equal
// k-th hashes mean the two prompts agree on their first (k+1)*block tokens.
std::vector<uint64_t> prefix_block_hashes(const std::vector<int32_t>& tokens,
                                          size_t n, size_t block);

// Hash of the whole first n tokens (same FNV-1a), for exact-repeat checks.
uint64_t prompt_hash(const std::vector<int32_t>& tokens, size_t n);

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
std::string trace_float(float v);

std::string format_trace_line(const TraceLine& t);

// The line of one finished request. `slot_id` -1 and no tokens: it never reached
// a slot. `is_stop_token` may be empty (no stop positions then).
TraceLine make_trace_line(const InferenceRequest& req, int slot_id, size_t prompt_n,
                          const std::vector<int32_t>& context_tokens, int generated,
                          const char* where, bool drafter,
                          const std::function<bool(int)>& is_stop_token);

// Appends the line. A write that fails is reported on stderr and serving goes on:
// a full disk must not take down the user's server.
void append_trace_line(const std::string& path, const TraceLine& line);

// Appends the slot's finished request to the token log. Throws when the file
// cannot be opened.
void write_token_log(const std::string& path, const Slot& slot);

}  // namespace qinf::request_trace
