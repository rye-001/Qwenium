#include "tool_stream.h"

#include <algorithm>

namespace qinf::server {

using qinf::tools::ParsedReply;
using qinf::tools::ToolCallError;

namespace {

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// The longest tail of `text` that is a proper prefix of `marker`.
size_t partial_tail(const std::string& text, const std::string& marker) {
    if (marker.empty()) return 0;
    for (size_t k = std::min(text.size(), marker.size() - 1); k > 0; --k)
        if (text.compare(text.size() - k, k, marker, 0, k) == 0) return k;
    return 0;
}

}  // namespace

size_t utf8_incomplete_tail(const std::string& s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;                  // continuation byte
        const size_t need = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        return back < need ? back : 0;
    }
    return 0;
}

ToolStream::ToolStream(const qinf::tools::ToolFormat& format, const qinf::tools::ToolChat& chat)
    : format_(format), chat_(chat), marks_(format.stream_marks()) {}

StreamDelta ToolStream::advance(const ParsedReply& r) {
    StreamDelta d;
    // Each part grows only by extension; reasoning may grow after content went
    // out (Muse thinks again between its messages). A parse that would rewrite
    // what was sent streams nothing now — finish() sends what is still consistent.
    if (starts_with(r.reasoning, sent_reasoning_)) {
        d.reasoning = r.reasoning.substr(sent_reasoning_.size());
        sent_reasoning_ = r.reasoning;
    }
    if (starts_with(r.content, sent_content_)) {
        d.content = r.content.substr(sent_content_.size());
        sent_content_ = r.content;
    }
    return d;
}

StreamDelta ToolStream::feed(const std::string& piece) {
    if (in_calls_) { text_ += piece; return {}; }
    text_ += piece;
    std::string safe;
    const size_t opener = text_.find(marks_.call_opener);
    if (opener != std::string::npos) {
        in_calls_ = true;
        safe = text_.substr(0, opener);
    } else {
        size_t keep = std::max(partial_tail(text_, marks_.call_opener), utf8_incomplete_tail(text_));
        for (const std::string& m : marks_.held) keep = std::max(keep, partial_tail(text_, m));
        safe = text_.substr(0, text_.size() - keep);
    }
    try {
        return advance(format_.parse(safe, chat_));
    } catch (const ToolCallError&) {
        return {};   // no call in `safe`, so not expected; finish() decides
    }
}

ParsedReply ToolStream::finish(const std::string& reply, StreamDelta& rest) {
    text_ = reply;
    ParsedReply r = format_.parse(text_, chat_);
    rest = advance(r);
    return r;
}

}  // namespace qinf::server
