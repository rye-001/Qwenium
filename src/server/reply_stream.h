#pragma once
// reply_stream.h — a reply streamed as SSE: the chunks of /v1/completions and of
// /v1/chat/completions over one stream loop (heartbeats, the client leaving),
// and how a reply's text is split into reasoning and content.

#include <algorithm>
#include <functional>
#include <memory>
#include <string>

#include "httplib.h"

#include "chat_request.h"
#include "inference_server.h"
#include "loader/tool_format.h"

namespace qinf::server {

// A reply that starts INSIDE the reasoning block (the chat template's
// generation prompt opened it — ChatTemplate::opens_reasoning, Qwen4): the
// text up to the first "</think>" is reasoning_content, the rest the content.
// Fed piece by piece for a stream; a "</think>" split across pieces is held
// back until it resolves. With no closer (the reply hit max_tokens inside its
// reasoning) everything is reasoning.
struct ReasoningSplit {
    bool inside = false;
    std::string held;
    // Appends this piece's reasoning and content parts to the two outputs.
    void feed(const std::string& piece, std::string& reasoning, std::string& content) {
        if (!inside) { content += piece; return; }
        held += piece;
        static const std::string closer = "</think>";
        const size_t at = held.find(closer);
        if (at != std::string::npos) {
            reasoning += held.substr(0, at);
            content += held.substr(at + closer.size());
            held.clear();
            inside = false;
            return;
        }
        size_t keep = 0;   // the longest tail that is a prefix of the closer
        for (size_t k = std::min(held.size(), closer.size() - 1); k > 0; --k)
            if (held.compare(held.size() - k, k, closer, 0, k) == 0) { keep = k; break; }
        reasoning += held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
    }
    void finish(std::string& reasoning) { reasoning += held; held.clear(); }
};

// Both write `res`'s headers and its chunked body; the request must have been
// submitted. `fmt` is the model's tool format, read only for a tool request.
// `inference` must outlive the server's listen loop.
void stream_completion(httplib::Response& res, qinf::InferenceServer& inference,
                       std::shared_ptr<qinf::InferenceRequest> req);
void stream_chat(httplib::Response& res, qinf::InferenceServer& inference, const ChatCall& call,
                 const qinf::tools::ToolFormat* fmt);

}  // namespace qinf::server
