#pragma once
// tool_stream.h — a tool request's reply, streamed (docs/plan-streamed-tool-calls.md).
//
// Three phases: reasoning and content stream live; from the format's call
// opener on nothing streams, and at the end the whole reply goes through
// ToolFormat::parse — the same parser and checks as the non-streamed path —
// so every call reaches the client whole and validated (S1).
//
// Which text is reasoning and which is content is parse()'s decision, not a
// second implementation: each feed() re-parses the text so far (minus a tail
// that could still become a marker, StreamMarks) and streams only what that
// parse added since the last one. So the concatenated deltas equal the
// non-streamed reply's reasoning_content and content — the property
// tests/unit/test_tool_stream.cpp checks on every measured template.
//
// Model-free; lives in qinf-server with tool_request.

#include <string>

#include "loader/tool_format.h"

namespace qinf::server {

// Bytes at the end of `s` that open a UTF-8 sequence not yet complete (0 when
// it ends on a whole character). A token can end inside a character — an
// emoji spans several byte tokens — and a JSON string must not.
size_t utf8_incomplete_tail(const std::string& s);

struct StreamDelta {
    std::string reasoning;   // reasoning_content to send now ("" = none)
    std::string content;     // content to send now
};

class ToolStream {
public:
    ToolStream(const qinf::tools::ToolFormat& format, const qinf::tools::ToolChat& chat);

    // Appends one decoded piece of the reply; returns what may be streamed now.
    StreamDelta feed(const std::string& piece);

    // True once the call opener has appeared: nothing more streams until finish.
    bool in_calls() const { return in_calls_; }

    // End of generation: parse `reply` — the server's canonical output text,
    // stop strings cut, exactly what the non-streamed path parses — (throws
    // ToolCallError, as that path does) and set `rest` to the reasoning /
    // content not yet streamed.
    qinf::tools::ParsedReply finish(const std::string& reply, StreamDelta& rest);

    const std::string& text() const { return text_; }

private:
    StreamDelta advance(const qinf::tools::ParsedReply& r);

    const qinf::tools::ToolFormat& format_;
    const qinf::tools::ToolChat&   chat_;
    qinf::tools::StreamMarks       marks_;
    std::string text_;
    std::string sent_reasoning_, sent_content_;
    bool in_calls_ = false;
};

}  // namespace qinf::server
