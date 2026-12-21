#pragma once
// chat_request.h — a POST body of /v1/completions or /v1/chat/completions turned
// into an InferenceRequest: validation, rendering, sampling, stop strings, and
// --fast-compaction's hook (its only one outside the scheduler).

#include <memory>
#include <optional>
#include <string>

#include "inference_server.h"
#include "routes.h"
#include "tool_request.h"

namespace qinf::server {

// A request refused before it is queued: the reply is {"error": message}.
struct Reject {
    int status;
    std::string message;
};

struct CompletionCall {
    std::shared_ptr<qinf::InferenceRequest> req = std::make_shared<qinf::InferenceRequest>();
    bool stream = false;
};

struct ChatCall {
    std::shared_ptr<qinf::InferenceRequest> req = std::make_shared<qinf::InferenceRequest>();
    std::optional<ToolRequest> tool;   // the reply is parsed back into calls
    bool stream = false;
    bool include_usage = false;        // stream_options.include_usage
    bool reasoning_opened = false;     // plain chat: the reply starts inside its reasoning
    std::string model_name;
    long created = 0;
};

// Fill `call` from the request body, or say why it is refused.
std::optional<Reject> parse_completion_request(const std::string& body, const IRouteModel& model,
                                               CompletionCall& call);
std::optional<Reject> parse_chat_request(const std::string& body, const IRouteModel& model,
                                         ChatCall& call);

}  // namespace qinf::server
