// reply_end.h — how a reply that has ended is told to the client. Pure and
// model-free; unit-tested in tests/unit/test_reply_end.cpp.
#pragma once

#include <string>

#include "nlohmann/json.hpp"

namespace qinf::server {

// Appended to a tool-call error on a reply that was cut off, so the message
// names the cause and not only the call it left unfinished. `finish_reason` is
// the INTERNAL one: a client sees "length" for all three, and this is where it
// can still tell them apart. Empty for a reply that ended on its own.
inline std::string cut_reply_note(const std::string& finish_reason) {
    if (finish_reason == "length") return " (the reply hit max_tokens)";
    if (finish_reason == "timeout") return " (the reply hit the request timeout)";
    if (finish_reason == "repetition") return " (the reply was stopped for repeating itself)";
    return "";
}

// The end of a /v1/completions SSE stream: the chunk that carries
// finish_reason (without it a cut-off reply looks complete), or the named error
// of a request that failed, then [DONE].
inline std::string completion_stream_tail(const std::string& finish_reason,
                                          const std::string& error_message,
                                          int error_status) {
    using json = nlohmann::json;
    json last;
    if (error_message.empty()) {
        last["object"] = "text_completion";
        last["choices"] = json::array();
        last["choices"].push_back({{"text", ""}, {"index", 0}, {"finish_reason", finish_reason}});
    } else {
        last["error"] = {{"message", error_message},
                         {"type", error_status == 503 ? "server_error" : "invalid_request_error"}};
    }
    return "data: " + last.dump(-1, ' ', false, json::error_handler_t::replace) +
           "\n\ndata: [DONE]\n\n";
}

}  // namespace qinf::server
