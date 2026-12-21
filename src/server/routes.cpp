// routes.cpp — the generation server's HTTP endpoints. What they ask of the
// loaded model is IRouteModel (routes.h). The request side is chat_request.cpp,
// streamed replies reply_stream.cpp; their test is
// tests/integration/test_http_server.cpp.

#include "routes.h"

#include <cerrno>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"

#include "chat_request.h"
#include "health.h"
#include "listen_address.h"
#include "loader/channel_filter.h"
#include "reply_end.h"
#include "reply_stream.h"
#include "tool_request.h"

namespace qinf::server {

using json = nlohmann::json;

namespace {

// The non-streamed plain chat message: Gemma 4 channel framing stripped; a
// reply that started inside its reasoning split into reasoning_content and
// content, each trimmed (the template trims both when it re-renders them).
json plain_message(const std::string& output, bool reasoning_opened) {
    const std::string text = ChannelFilter::strip(output);
    if (!reasoning_opened) return {{"role", "assistant"}, {"content", text}};
    const auto trim = [](const std::string& t) {
        const size_t b = t.find_first_not_of(" \t\n\r");
        return b == std::string::npos ? std::string() : t.substr(b, t.find_last_not_of(" \t\n\r") - b + 1);
    };
    ReasoningSplit split{true, {}};
    std::string reasoning, content;
    split.feed(text, reasoning, content);
    split.finish(reasoning);
    json m = {{"role", "assistant"}, {"content", trim(content)}};
    if (!trim(reasoning).empty()) m["reasoning_content"] = trim(reasoning);
    return m;
}

void send_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    res.set_content(json({{"error", message}}).dump(), "application/json");
}

// Queue a parsed request. False = refused (queue full or server failed), and the
// 503 is already set.
bool submit_or_refuse(qinf::InferenceServer& inference,
                      const std::shared_ptr<qinf::InferenceRequest>& req, httplib::Response& res) {
    if (inference.submit(req)) return true;
    send_error(res, 503, req->error_message.empty() ? std::string("Server overloaded, queue full")
                                                    : req->error_message);
    return false;
}

// The reply's size, not its text (it carries the client's content).
void log_reply_size(const qinf::InferenceRequest& req) {
    std::cout << "[server-response] completion_tokens=" << req.completion_tokens
              << " chars=" << req.output_text.size() << std::endl;
}

void reply_completion(httplib::Response& res, qinf::InferenceRequest& req) {
    // Non-streaming: block until the inference thread signals completion.
    // The server owns the canonical (stop-truncated) output_text, token
    // counts, and finish_reason; drain the queue only to wait for the end.
    while (req.token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
        // tokens are folded into output_text on the inference thread
    }

    // Fail-loud: a named rejection (e.g. oversized prompt) ends the
    // request with no slot and a populated error_message.
    if (!req.error_message.empty()) {
        res.status = req.error_status ? req.error_status : 413;  // Payload Too Large
        res.set_content(json({{"error", req.error_message}}).dump(), "application/json");
        return;
    }
    log_reply_size(req);

    json response = {
        {"object", "text_completion"},
        {"choices", {{
            // Strip Gemma 4 channel framing once over the full assembled
            // text (stateful state machine; see normalize_output). Inert
            // for non-Gemma-4 models.
            {"text", ChannelFilter::strip(req.output_text)},
            {"index", 0},
            {"finish_reason", qinf::client_finish_reason(req.finish_reason)}
        }}},
        {"usage", {
            {"prompt_tokens", req.prompt_tokens},
            {"completion_tokens", req.completion_tokens},
            {"total_tokens", req.prompt_tokens + req.completion_tokens}
        }}
    };
    res.set_content(response.dump(), "application/json");
}

void reply_chat(httplib::Response& res, const IRouteModel& model, const ChatCall& call) {
    qinf::InferenceRequest& req = *call.req;
    // Block until the inference thread signals completion.
    while (req.token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
        // tokens are folded into output_text on the inference thread
    }

    if (!req.error_message.empty()) {
        res.status = req.error_status ? req.error_status : 413;  // Payload Too Large (fail-loud, named reason)
        res.set_content(json({{"error", req.error_message}}).dump(), "application/json");
        return;
    }
    log_reply_size(req);

    const json usage = {
        {"prompt_tokens", req.prompt_tokens},
        {"completion_tokens", req.completion_tokens},
        {"total_tokens", req.prompt_tokens + req.completion_tokens}
    };
    if (call.tool) {
        // The reply parsed back into calls. Output that does not parse as
        // the format, or a call that breaks its schema, is a 502 with the
        // raw text — never an answer (docs/plan-tool-calling.md §4).
        const auto bad_gateway = [&](const std::string& why) {
            res.status = 502;
            res.set_content(json({{"error", why},
                                  {"raw_output", req.output_text},
                                  {"finish_reason", qinf::client_finish_reason(req.finish_reason)},
                                  {"usage", usage}}).dump(), "application/json");
        };
        qinf::tools::ParsedReply reply;
        try {
            reply = model.tool_format()->parse(req.output_text, call.tool->chat);
        } catch (const qinf::tools::ToolCallError& e) {
            bad_gateway(std::string("tool call: ") + e.what() +
                        cut_reply_note(req.finish_reason));
            return;
        }
        const std::string violation =
            tool_choice_violation(reply, *call.tool, req.finish_reason);
        if (!violation.empty()) {
            bad_gateway("tool call: " + violation);
            return;
        }
        note_undeclared_calls(reply, *call.tool);
        json response = {
            {"object", "chat.completion"},
            {"created", call.created},
            {"model", call.model_name},
            {"choices", {{
                {"index", 0},
                {"message", tool_reply_message(reply, new_tool_call_id)},
                {"finish_reason", reply.calls.empty()
                                      ? qinf::client_finish_reason(req.finish_reason)
                                      : std::string("tool_calls")}
            }}},
            {"usage", usage}
        };
        res.set_content(response.dump(), "application/json");
        return;
    }

    json response = {
        {"object", "chat.completion"},
        {"created", call.created},
        {"model", call.model_name},
        {"choices", {{
            {"index", 0},
            // Strip Gemma 4 channel framing once over the full assembled
            // text (stateful; see normalize_output). Inert otherwise.
            {"message", plain_message(req.output_text, call.reasoning_opened)},
            {"finish_reason", qinf::client_finish_reason(req.finish_reason)}
        }}},
        {"usage", {
            {"prompt_tokens", req.prompt_tokens},
            {"completion_tokens", req.completion_tokens},
            {"total_tokens", req.prompt_tokens + req.completion_tokens}
        }}
    };
    // Echo the conversation handle (minted on create) so the client can
    // continue; absent for stateless requests (--conversational off / no id).
    if (!req.conversation_id.empty())
        response["conversation_id"] = req.conversation_id;
    res.set_content(response.dump(), "application/json");
}

}  // namespace

// Bind before anything else starts, and fail loud when the port is taken.
// cpp-httplib's default sets SO_REUSEPORT on macOS, so a second server bound
// the same busy port and the kernel split connections between two models.
// SO_REUSEADDR alone still allows a restart over TIME_WAIT. listen() used to
// swallow a failed bind: the server printed its banner and then hung.
// port_answers covers the case SO_REUSEADDR lets through (listen_address.h).
bool bind_or_report(httplib::Server& http, const std::string& address, int port) {
    if (qinf::server::port_answers(address, port)) {
        std::cerr << "--port: expected a free port, actual: " << address << ":" << port
                  << " is taken by a server that is already running" << std::endl;
        return false;
    }
    http.set_socket_options([](socket_t sock) {
        int yes = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&yes), sizeof(yes));
    });
    if (http.bind_to_port(address, port)) return true;
    const int err = errno;
    std::cerr << (err == EADDRNOTAVAIL ? "--host: expected an address of this machine, actual: "
                                       : "--port: expected a free port, actual: ")
              << address << ":" << port
              << " cannot be bound (" << std::strerror(err) << ")" << std::endl;
    return false;
}

void setup_routes(httplib::Server& http, qinf::InferenceServer& inference, IRouteModel& model) {

    // Health check
    http.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"active_slots", inference.stats().active_slots.load()},
            {"queue_depth", inference.queue_depth()},
            {"requests_received", inference.stats().requests_received.load()},
            {"requests_completed", inference.stats().requests_completed.load()},
            {"requests_cancelled", inference.stats().requests_cancelled.load()},
            {"requests_timed_out", inference.stats().requests_timed_out.load()},
            {"requests_repetition", inference.stats().requests_repetition.load()},
            {"requests_failed", inference.stats().requests_failed.load()},
            {"tokens_generated", inference.stats().tokens_generated.load()},
            {"tool_calls_unknown", qinf::server::undeclared_call_count()}
        };
        if (const auto* store = inference.conv_store()) {
            const auto st = store->stats();
            response["conv_store"] = {
                {"nodes", st.nodes}, {"bytes", st.bytes}, {"written", st.written},
                {"written_bytes", st.written_bytes}, {"skipped", st.skipped},
                {"write_errors", st.write_errors}, {"evicted", st.evicted}, {"dropped", st.dropped}, {"expired", st.expired},
                {"restores", inference.stats().conv_restores.load()},
                {"restored_tokens", inference.stats().conv_restored_tokens.load()},
                {"load_errors", inference.stats().conv_load_errors.load()},
                {"capture_errors", inference.stats().conv_capture_errors.load()},
                {"skipped_small", inference.stats().conv_skipped_small.load()}};
        }
        qinf::server::set_health_reply(res, std::move(response), inference.failure());
    });

    // OpenAI-compatible completions endpoint
    http.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
        CompletionCall call;
        if (const auto bad = parse_completion_request(req.body, model, call))
            return send_error(res, bad->status, bad->message);
        if (!submit_or_refuse(inference, call.req, res)) return;
        if (call.stream) stream_completion(res, inference, call.req);
        else reply_completion(res, *call.req);
    });

    // OpenAI-compatible CHAT completions endpoint. Renders messages[] through
    // the Qwen <|im_start|> template and reuses the same generation path as
    // /v1/completions (skip_template=true so it is not re-wrapped). Supports
    // the OpenAI chat.completion (non-stream) and chat.completion.chunk (SSE)
    // response shapes so standard chat clients (e.g. Qwen Code) can connect.
    http.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        ChatCall call;
        if (const auto bad = parse_chat_request(req.body, model, call))
            return send_error(res, bad->status, bad->message);
        if (!submit_or_refuse(inference, call.req, res)) return;
        if (call.stream) stream_chat(res, inference, call, call.tool ? model.tool_format() : nullptr);
        else reply_chat(res, model, call);
    });

    // Conversation management (--conversational): clear one conversation or flush
    // all. The registry lives on the inference thread, so these marshal the op and
    // wait briefly for the result (fail-loud 503 if the engine is unresponsive).
    // Clearing is always safe: a continue against a cleared id fails loud (recover
    // → resend full history), never corruption.
    auto await_clear = [](std::future<int>& fut, httplib::Response& res,
                          const std::function<void(int)>& on_ok) {
        if (fut.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
            res.status = 503;
            res.set_content(json({{"error", "conversation clear timed out"}}).dump(),
                            "application/json");
            return;
        }
        on_ok(fut.get());
    };
    http.Delete(R"(/v1/conversations/([^/]+))",
                [&inference, await_clear](const httplib::Request& req, httplib::Response& res) {
        const std::string id = req.matches[1];
        auto fut = inference.clear_conversation(id);
        await_clear(fut, res, [&](int n) {
            if (n < 0) {
                res.status = 404;
                res.set_content(json({{"error", "unknown conversation_id '" + id + "'"}}).dump(),
                                "application/json");
            } else {
                res.set_content(json({{"deleted", id}, {"cleared", n}}).dump(),
                                "application/json");
            }
        });
    });
    http.Delete("/v1/conversations",
                [&inference, await_clear](const httplib::Request&, httplib::Response& res) {
        auto fut = inference.clear_all_conversations();
        await_clear(fut, res, [&](int n) {
            res.set_content(json({{"flushed", n}}).dump(), "application/json");
        });
    });

    // Models endpoint (for compatibility)
    http.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"object", "list"},
            {"data", {{
                {"id", "qwen-local"},
                {"object", "model"},
                {"owned_by", "local"}
            }}}
        };
        res.set_content(response.dump(), "application/json");
    });
}

}  // namespace qinf::server
