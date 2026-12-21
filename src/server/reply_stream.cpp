// reply_stream.cpp — see reply_stream.h.

#include "reply_stream.h"

#include <chrono>
#include <iostream>
#include <optional>

#include "nlohmann/json.hpp"

#include "loader/channel_filter.h"
#include "reply_end.h"
#include "stream_heartbeat.h"
#include "tool_stream.h"

namespace qinf::server {

using json = nlohmann::json;

namespace {

std::string sse_data(const json& chunk) {
    return "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

// The reply's size, not its text (it carries the client's content).
void log_reply_size(const qinf::InferenceRequest& req) {
    std::cout << "[server-response] completion_tokens=" << req.completion_tokens
              << " chars=" << req.output_text.size() << std::endl;
}

// Token pieces as the client may see them: whole characters only, Gemma 4's
// channel framing removed.
class ReplyText {
public:
    std::string feed(const std::string& piece) {
        // Bytes of a character not yet complete: a token can end inside one (an
        // emoji spans byte tokens), and a JSON string must not — dump() throws,
        // and uncaught on this HTTP thread it terminated the server (found
        // 2026-12-06).
        utf8_carry_ += piece;
        const size_t whole = utf8_carry_.size() - utf8_incomplete_tail(utf8_carry_);
        if (whole == 0) return "";
        std::string text = channel_filter_.feed(utf8_carry_.substr(0, whole));
        utf8_carry_.erase(0, whole);
        return text;   // empty = suppressed (thought / marker)
    }

private:
    // One stateful channel filter per stream (mirrors the CLI's per-turn
    // instance): the <|channel> thought-channel span lives across tokens, so it
    // must be fed token by token. Inert for non-Gemma-4 models.
    ChannelFilter channel_filter_;
    std::string utf8_carry_;
};

// What one endpoint puts on the wire. One instance per stream.
class Events {
public:
    virtual ~Events() = default;
    virtual std::string open() { return ""; }
    virtual std::string heartbeat() const = 0;
    virtual std::string token(const std::string& decoded) = 0;   // empty = nothing to send
    virtual std::string end() = 0;                               // everything up to [DONE]
};

class CompletionEvents final : public Events {
public:
    explicit CompletionEvents(std::shared_ptr<qinf::InferenceRequest> req) : req_(std::move(req)) {}
    std::string heartbeat() const override { return completion_heartbeat(); }
    std::string token(const std::string& decoded) override {
        const std::string text = text_.feed(decoded);
        if (text.empty()) return "";
        const json chunk = {
            {"object", "text_completion"},
            {"choices", {{
                {"text", text},
                {"index", 0},
                {"finish_reason", nullptr}
            }}}
        };
        return sse_data(chunk);
    }
    std::string end() override {
        log_reply_size(*req_);
        // finish_reason (or the named error), then [DONE]
        return completion_stream_tail(qinf::client_finish_reason(req_->finish_reason),
                                      req_->error_message, req_->error_status);
    }

private:
    std::shared_ptr<qinf::InferenceRequest> req_;
    ReplyText text_;
};

class ChatEvents final : public Events {
public:
    ChatEvents(const ChatCall& call, std::shared_ptr<ToolRequest> tools, const qinf::tools::ToolFormat* fmt)
        : req_(call.req), model_name_(call.model_name), created_(call.created),
          include_usage_(call.include_usage), tools_(std::move(tools)), split_{call.reasoning_opened, {}} {
        // A tool request splits by its format's own parse (raw text: the parser
        // reads Gemma's channels itself).
        if (tools_) tool_stream_ = std::make_unique<ToolStream>(*fmt, tools_->chat);
    }
    // The first chunk announces the assistant role (OpenAI convention).
    std::string open() override { return sse({{"role", "assistant"}}, nullptr); }
    std::string heartbeat() const override { return chat_heartbeat(model_name_, created_); }
    std::string token(const std::string& decoded) override {
        if (tool_stream_) {
            const StreamDelta d = tool_stream_->feed(decoded);
            return parts(d.reasoning, d.content);
        }
        const std::string text = text_.feed(decoded);
        if (text.empty()) return "";
        std::string reasoning_part, content_part;
        split_.feed(text, reasoning_part, content_part);
        return parts(reasoning_part, content_part);
    }
    std::string end() override {
                std::string payload;
                if (!req_->error_message.empty()) {
                    // Fail-loud: surface the named rejection (e.g.
                    // oversized prompt) in the stream rather than
                    // ending empty — clients otherwise report
                    // "stream ended with empty response text".
                    json err = {{"error", {
                        {"message", req_->error_message},
                        {"type", req_->error_status == 503 ? "server_error"
                                                              : "invalid_request_error"}
                    }}};
                    payload = sse_data(err) + "data: [DONE]\n\n";
                    return payload;
                }
                // The reply's size, not its text (it carries the client's content).
                std::cout << "[server-response] completion_tokens=" << req_->completion_tokens
                          << " chars=" << req_->output_text.size() << std::endl;

                json finish_reason = qinf::client_finish_reason(req_->finish_reason);
                if (tool_stream_) {
                    // The non-streamed 502 cases, as one error event
                    // (S3): no tool_calls delta for a failed reply.
                    StreamDelta rest;
                    qinf::tools::ParsedReply reply;
                    std::string why;
                    try {
                        reply = tool_stream_->finish(req_->output_text, rest);
                    } catch (const qinf::tools::ToolCallError& e) {
                        why = e.what() + cut_reply_note(req_->finish_reason);
                    }
                    if (why.empty())
                        why = tool_choice_violation(reply, *tools_,
                                                                  req_->finish_reason);
                    if (why.empty()) note_undeclared_calls(reply, *tools_);
                    if (!why.empty()) {
                        json err = {{"error", {
                            {"message", "tool call: " + why},
                            {"type", "tool_call_error"},
                            {"raw_output", req_->output_text},
                            {"finish_reason", qinf::client_finish_reason(req_->finish_reason)}
                        }}};
                        payload = sse_data(err) + "data: [DONE]\n\n";
                        return payload;
                    }
                    payload += parts(rest.reasoning, rest.content);
                    for (size_t i = 0; i < reply.calls.size(); ++i) {
                        json call = tool_call_json(reply.calls[i],
                                                                 new_tool_call_id());
                        call["index"] = i;
                        payload += sse({{"tool_calls", json::array({call})}}, nullptr);
                    }
                    if (!reply.calls.empty()) finish_reason = "tool_calls";
                } else {
                    // Reasoning held back on a possible "</think>" prefix.
                    std::string rest;
                    split_.finish(rest);
                    payload += parts(rest, "");
                }

                json tail = {
                    {"object", "chat.completion.chunk"},
                    {"created", created_},
                    {"model", model_name_},
                    {"choices", {{
                        {"index", 0},
                        {"delta", json::object()},
                        {"finish_reason", finish_reason}
                    }}}
                };
                // Echo the conversation handle on the terminal
                // chunk so a streaming client can continue.
                if (!req_->conversation_id.empty())
                    tail["conversation_id"] = req_->conversation_id;
                payload += sse_data(tail);
                if (include_usage_) {
                    const json usage_chunk = {
                        {"object", "chat.completion.chunk"},
                        {"created", created_},
                        {"model", model_name_},
                        {"choices", json::array()},
                        {"usage", {
                            {"prompt_tokens", req_->prompt_tokens},
                            {"completion_tokens", req_->completion_tokens},
                            {"total_tokens", req_->prompt_tokens + req_->completion_tokens}
                        }}
                    };
                    payload += sse_data(usage_chunk);
                }
                payload += "data: [DONE]\n\n";
                return payload;
    }

private:
    std::string sse(const json& delta, const json& finish) const {
        const json chunk = {
            {"object", "chat.completion.chunk"},
            {"created", created_},
            {"model", model_name_},
            {"choices", {{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}}}
        };
        return sse_data(chunk);
    }
    std::string parts(const std::string& reasoning, const std::string& content) const {
        std::string out;
        if (!reasoning.empty()) out += sse({{"reasoning_content", reasoning}}, nullptr);
        if (!content.empty()) out += sse({{"content", content}}, nullptr);
        return out;
    }

    std::shared_ptr<qinf::InferenceRequest> req_;
    std::string model_name_;
    long created_;
    bool include_usage_;
    // The request outlives the route's handler (the provider runs after it
    // returns), so the stream holds its own copy.
    std::shared_ptr<ToolRequest> tools_;
    std::unique_ptr<ToolStream> tool_stream_;
    // Qwen4: the reply starts inside its reasoning block, streamed as
    // reasoning_content deltas up to "</think>".
    ReasoningSplit split_;
    ReplyText text_;
};

// The one stream loop. `make` builds the endpoint's events when the provider
// first runs.
void serve(httplib::Response& res, qinf::InferenceServer& inference,
           std::shared_ptr<qinf::InferenceRequest> req,
           std::function<std::unique_ptr<Events>()> make) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Accel-Buffering", "no");  // Disable nginx buffering

    res.set_chunked_content_provider(
        "text/event-stream",
        [req, &inference, make = std::move(make)](size_t /*offset*/, httplib::DataSink& sink) {
            const std::unique_ptr<Events> events = make();
            // A heartbeat goes out when nothing else has for a while: while
            // queued, prefilling, or a tool call is held back.
            StreamPulse pulse;
            const auto send = [&](const std::string& s) {
                if (s.empty()) return true;
                if (sink.write(s.c_str(), s.size())) {
                    pulse.wrote();
                    return true;
                }
                req->cancelled = true;   // client disconnected
                return false;
            };
            const auto pop = [&](std::chrono::milliseconds wait) {
                return req->token_queue->pop_for(wait);
            };
            const auto alive = [&] { return sink.is_writable(); };
            const auto beat = [&] { return send(events->heartbeat()); };

            if (!send(events->open())) return false;

            while (true) {
                const std::optional<int> next = pulse.next(pop, alive, beat, req->cancelled);
                if (!next) return false;   // the client left
                if (*next == qinf::TokenQueue::QUEUE_END) {
                    const std::string tail = events->end();
                    sink.write(tail.c_str(), tail.size());
                    sink.done();
                    return false;  // Stop
                }
                if (!send(events->token(inference.decode_token(*next)))) return false;
            }
        },
        [req](bool success) {
            if (!success) req->cancelled = true;
        });
}

}  // namespace

void stream_completion(httplib::Response& res, qinf::InferenceServer& inference,
                       std::shared_ptr<qinf::InferenceRequest> req) {
    serve(res, inference, req, [req] { return std::make_unique<CompletionEvents>(req); });
}

void stream_chat(httplib::Response& res, qinf::InferenceServer& inference, const ChatCall& call,
                 const qinf::tools::ToolFormat* fmt) {
    std::shared_ptr<ToolRequest> tools;
    if (call.tool) tools = std::make_shared<ToolRequest>(*call.tool);
    serve(res, inference, call.req,
          [call, tools, fmt] { return std::make_unique<ChatEvents>(call, tools, fmt); });
}

}  // namespace qinf::server
