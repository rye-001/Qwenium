// stream_heartbeat.h — keeps a streamed reply's connection busy while it has
// nothing to say (queued, prefilling, a tool call held back), and finds out that
// the client left. Model-free; unit-tested in tests/unit/test_stream_heartbeat.cpp.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"

namespace qinf::server {

// The longest a stream stays silent. Qwen Code 0.29.9 aborts after 240 s with no
// chunk (streamIdleTimeoutMs).
inline constexpr std::chrono::milliseconds kHeartbeatInterval{15000};

// The heartbeat of /v1/chat/completions: a real data event (an SSE comment is
// not a chunk to a client's idle timer) whose delta is empty, so it adds no
// role, text, tool call, finish_reason or usage to the reply.
inline std::string chat_heartbeat(const std::string& model, long long created) {
    using json = nlohmann::json;
    const json chunk = {
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model},
        {"choices", {{{"index", 0}, {"delta", json::object()}, {"finish_reason", nullptr}}}}
    };
    return "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

// The heartbeat of /v1/completions: a chunk with empty text.
inline std::string completion_heartbeat() {
    using json = nlohmann::json;
    const json chunk = {
        {"object", "text_completion"},
        {"choices", {{{"text", ""}, {"index", 0}, {"finish_reason", nullptr}}}}
    };
    return "data: " + chunk.dump() + "\n\n";
}

// One stream's wait for its next token. The caller reports each write of its own
// (wrote()); next() writes a heartbeat once `interval` has passed without one.
class StreamPulse {
public:
    using Clock = std::function<std::chrono::nanoseconds()>;
    // The next token or the queue's end; nullopt when `wait` passed with neither.
    using Pop = std::function<std::optional<int>(std::chrono::milliseconds wait)>;
    using Alive = std::function<bool()>;   // false = the client is gone
    using Beat = std::function<bool()>;    // write one heartbeat; false = it failed

    // While nothing arrives, the client is looked at this often.
    static constexpr std::chrono::milliseconds kPoll{1000};

    explicit StreamPulse(std::chrono::milliseconds interval = kHeartbeatInterval,
                         Clock clock = steady_now)
        : interval_(interval), clock_(std::move(clock)), last_(clock_()) {}

    void wrote() { last_ = clock_(); }

    // The next token (or the queue's end). nullopt = the client is gone, and
    // `cancelled` is set so the scheduler stops the request.
    std::optional<int> next(const Pop& pop, const Alive& alive, const Beat& beat,
                            std::atomic<bool>& cancelled) {
        using std::chrono::milliseconds;
        for (;;) {
            const auto left = last_ + interval_ - clock_();
            if (left <= std::chrono::nanoseconds::zero()) {
                if (!beat()) break;
                wrote();
                continue;
            }
            const auto wait = std::min<milliseconds>(
                std::chrono::ceil<milliseconds>(left), kPoll);
            if (const std::optional<int> token = pop(wait)) return token;
            if (!alive()) break;
        }
        cancelled = true;
        return std::nullopt;
    }

private:
    static std::chrono::nanoseconds steady_now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch());
    }

    std::chrono::nanoseconds interval_;
    Clock clock_;
    std::chrono::nanoseconds last_;
};

}  // namespace qinf::server
