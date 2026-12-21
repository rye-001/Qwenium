// routes.cpp — the generation server's HTTP endpoints and their OpenAI mapping.
// What they ask of the loaded model is IRouteModel (routes.h);
// their test is tests/integration/test_http_server.cpp.

#include "routes.h"

#include <chrono>
#include <ctime>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

#include "fast_compaction.h"
#include "health.h"
#include "image_data_uri.h"
#include "loader/channel_filter.h"
#include "reply_end.h"
#include "stream_heartbeat.h"
#include "tool_request.h"
#include "tool_stream.h"

namespace qinf::server {

using json = nlohmann::json;

// =============================================================================
// Chat-completions helpers
// =============================================================================

// Extract a chat message's text. OpenAI allows `content` to be a string OR an
// array of content parts ({type:"text", text:"..."}); join the text parts.
static std::string chat_content_to_text(const json& content) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content) {
            if (part.is_string()) out += part.get<std::string>();
            else if (part.is_object() && part.value("type", "") == "text")
                out += part.value("text", "");
        }
        return out;
    }
    return "";  // null / absent (e.g. an assistant tool-call message)
}

// Render an OpenAI messages[] array into the model's chat template (F6) via the
// architecture's registered ChatTemplate — handles Qwen <|im_start|>, Gemma
// <start_of_turn>, and Gemma-4's distinct markers, including per-family role
// mapping (assistant→model, system handling).
static std::string render_chat(const json& messages, const ChatTemplate* tmpl,
                               std::optional<bool> enable_thinking) {
    std::vector<ChatMessage> history;
    history.reserve(messages.size());
    for (const auto& msg : messages) {
        history.push_back(ChatMessage{
            msg.value("role", "user"),
            chat_content_to_text(msg.contains("content") ? msg["content"] : json())});
        // Read only by a template that re-renders past reasoning (Qwen4).
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
            history.back().reasoning = msg["reasoning_content"].get<std::string>();
    }
    return tmpl->render(history, /*add_assistant_prompt=*/true, enable_thinking);
}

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

// The non-streamed plain chat message: Gemma 4 channel framing stripped; a
// reply that started inside its reasoning split into reasoning_content and
// content, each trimmed (the template trims both when it re-renders them).
static json plain_message(const std::string& output, bool reasoning_opened) {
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

// Image-aware variant of render_chat. For every message carrying an image_url
// content part, the projector's image marker (`image_marker_prefix`, e.g.
// "\n\n<start_of_image>\n\n") is prepended to that turn's text and the decoded
// image bytes are appended to `out_images` in order — the marker is what the
// integration's expand_image_markers later turns into the soft-token span.
// Throws (named param) via extract_images_from_content on a malformed image part.
static std::string render_chat_with_images(
    const json& messages, const ChatTemplate* tmpl,
    std::optional<bool> enable_thinking, const std::string& image_marker_prefix,
    size_t max_image_bytes, std::vector<std::vector<uint8_t>>& out_images,
    bool wants_thinking) {
    std::vector<ChatMessage> history;
    history.reserve(messages.size() + 1);
    // Gemma 4 image input requires the thinking branch: force it on and ensure a
    // leading system turn exists (the template injects <|think|> into it). Gemma 3
    // image input is unaffected (its template ignores enable_thinking and emits no
    // <|think|>). See docs/server-image-multirequest-bug.md §5.
    bool has_system = !messages.empty() &&
                      messages.front().value("role", "user") == "system";
    if (wants_thinking) {
        enable_thinking = true;
        if (!has_system) history.push_back(ChatMessage{"system", ""});
    }
    for (const auto& msg : messages) {
        const json content = msg.contains("content") ? msg["content"] : json();
        std::string text = chat_content_to_text(content);
        if (qinf::content_has_image(content)) {
            for (auto& img :
                 qinf::extract_images_from_content(content, max_image_bytes))
                out_images.push_back(std::move(img.bytes));
            text = image_marker_prefix + text;  // marker before the user's text
        }
        history.push_back(ChatMessage{msg.value("role", "user"), std::move(text)});
    }
    return tmpl->render(history, /*add_assistant_prompt=*/true, enable_thinking);
}

// Extract an explicit thinking toggle from an OpenAI-style request body.
// Honors a top-level "enable_thinking" and the vLLM/Qwen
// "chat_template_kwargs": {"enable_thinking": bool} convention; nullopt means
// the caller did not specify, so the template's family default applies (and
// for Qwen, a "/no_think" soft-switch in the messages can still take effect).
static std::optional<bool> extract_enable_thinking(const json& body) {
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean())
        return body["enable_thinking"].get<bool>();
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean())
            return kw["enable_thinking"].get<bool>();
    }
    return std::nullopt;
}

// --fast-compaction: marks a client's compaction request for the scheduler
// (fast_compaction.h). A shared one (the normal prompt plus one instruction)
// also starts its reply after an empty think block, so the reply is parsed as
// one without reasoning.
static void mark_compaction(const json& body, std::optional<qinf::server::ToolRequest>& tool_req,
                            qinf::InferenceRequest& req, bool& reasoning_opened) {
    namespace fc = qinf::compaction;
    std::vector<fc::Message> messages;
    for (const auto& m : body["messages"])
        messages.push_back({m.value("role", "user"),
                            chat_content_to_text(m.contains("content") ? m["content"] : json())});
    static const std::string off = "<|im_start|>assistant\n<think></think>";
    const bool thinking_off = req.prompt.size() >= off.size() &&
                              req.prompt.compare(req.prompt.size() - off.size(), off.size(), off) == 0;
    const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
    const fc::Kind kind = fc::recognise(messages, has_tools, thinking_off);
    if (kind == fc::Kind::Shared && fc::close_think(req.prompt)) {
        req.compaction = kind;
        reasoning_opened = false;
        if (tool_req) {   // what the reply parser reads; the prompt is already rendered
            tool_req->chat.enable_thinking = false;
            tool_req->chat.reasoning_effort = "off";
        }
        std::cout << "[fast-compaction] shared request: the reply starts after an empty think block"
                  << std::endl;
    } else if (kind == fc::Kind::Cold) {
        req.compaction = kind;
        for (const auto& m : body["messages"]) {
            if (m.value("role", "user") != "user" || !m.contains("content") || !m["content"].is_array())
                continue;
            std::vector<std::string> parts;
            for (const auto& part : m["content"]) {
                std::string text = chat_content_to_text(json::array({part}));
                if (!text.empty()) parts.push_back(std::move(text));
            }
            if (parts.size() > 1) req.compaction_user_parts.push_back(std::move(parts));
        }
    }
}

// =============================================================================
// HTTP Routes
// =============================================================================
// A body field that is absent or null counts as left out (nullopt); a present
// field of the wrong type throws std::invalid_argument naming it.
static std::optional<float> body_opt_float(const json& body, const char* key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (!it->is_number())
        throw std::invalid_argument(std::string("parameter '") + key +
                                    "': expected a number, actual " + it->dump());
    return it->get<float>();
}
static std::optional<int> body_opt_int(const json& body, const char* key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (!it->is_number())
        throw std::invalid_argument(std::string("parameter '") + key +
                                    "': expected a number, actual " + it->dump());
    return it->get<int>();
}

// Fill req's sampling fields from the body: request > GGUF > built-in. On a bad
// value, answers 400 naming the parameter, the expected range and the actual
// value, and returns false.
static bool apply_sampling(const json& body, const qinf::SamplingDefaults& defaults,
                           qinf::InferenceRequest& req, httplib::Response& res) {
    try {
        qinf::SamplingOverrides o;
        o.temperature        = body_opt_float(body, "temperature");
        o.top_k              = body_opt_int(body, "top_k");
        o.top_p              = body_opt_float(body, "top_p");
        o.min_p              = body_opt_float(body, "min_p");
        o.repetition_penalty = body_opt_float(body, "repetition_penalty");
        const qinf::SamplingParams p = qinf::resolve_sampling(o, defaults);
        req.temperature        = p.temperature;
        req.top_k              = p.top_k;
        req.top_p              = p.top_p;
        req.min_p              = p.min_p;
        req.repetition_penalty = p.repetition_penalty;
        return true;
    } catch (const std::invalid_argument& e) {
        res.status = 400;
        res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        return false;
    }
}

void setup_routes(httplib::Server& http, qinf::InferenceServer& inference, IRouteModel& integration) {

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
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::parse_error& e) {
            res.status = 400;
            res.set_content(json({{"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }

        // Extract parameters
        std::string prompt = body.value("prompt", "");
        if (prompt.empty()) {
            res.status = 400;
            res.set_content(json({{"error", "Missing 'prompt' field"}}).dump(), "application/json");
            return;
        }


        auto inf_req = std::make_shared<qinf::InferenceRequest>();
        inf_req->prompt = prompt;
        inf_req->max_tokens = body.value("max_tokens", 256);
        // Sampling controls: an absent (or null) field falls back to the GGUF's
        // recommended value, then the built-in (sampling_defaults.h). An
        // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
        // when temperature > 0. `seed` (OpenAI) makes a stochastic run
        // reproducible; omit for non-deterministic sampling.
        if (!apply_sampling(body, integration.sampling_defaults(), *inf_req, res)) return;
        inf_req->seed  = body.value("seed", static_cast<long long>(-1));
        // Optional GBNF grammar for constrained (structured) output.
        inf_req->grammar = body.value("grammar", "");

        // Stop sequences: OpenAI allows a single string or an array of strings.
        if (body.contains("stop")) {
            const auto& stop = body["stop"];
            if (stop.is_string()) {
                inf_req->stop.push_back(stop.get<std::string>());
            } else if (stop.is_array()) {
                for (const auto& s : stop) {
                    if (s.is_string()) inf_req->stop.push_back(s.get<std::string>());
                }
            } else {
                res.status = 400;
                res.set_content(json({{"error", "'stop' must be a string or array of strings"}}).dump(),
                                "application/json");
                return;
            }
        }

        // A top-level system_prompt is rendered together with the user prompt
        // into one fully-templated turn and prefilled whole. Requests without it
        // are unchanged: the bare user prompt goes through set_tokenize's
        // single-user-turn wrap.
        std::string system_prompt = body.value("system_prompt", "");
        if (!system_prompt.empty()) {
            std::cout << "Received system prompt: " << system_prompt << std::endl;
            inf_req->prompt = integration.render_system_user_turn(system_prompt, prompt);
            inf_req->skip_template = true;  // already fully templated
            // Mark the system-turn block as the cacheable prefix (no-op unless
            // --prefix-cache is wired). It is a token-prefix of the full render,
            // so a recurring system_prompt skips its prefill on a cache HIT.
            if (integration.text_prefix_cache_enabled())
                inf_req->cacheable_prefix_text =
                    integration.render_system_prefix(system_prompt);
        }

        bool stream = body.value("stream", false);

        // Submit request
        if (!inference.submit(inf_req)) {
            res.status = 503;
            res.set_content(json({{"error", inf_req->error_message.empty()
                                                ? "Server overloaded, queue full"
                                                : inf_req->error_message}}).dump(),
                            "application/json");
            return;
        }

        if (stream) {
            // SSE streaming response
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");  // Disable nginx buffering

            res.set_chunked_content_provider(
                "text/event-stream",
                [inf_req, &inference](size_t /*offset*/, httplib::DataSink& sink) {
                    // One stateful channel filter per stream (mirrors the CLI's
                    // per-turn instance): the <|channel> thought-channel span lives
                    // across tokens, so it must be fed token-by-token, not stripped
                    // per token. Inert for non-Gemma-4 models.
                    ChannelFilter channel_filter;
                    // Bytes of a character not yet complete: a token can end
                    // inside one (an emoji spans byte tokens), and a JSON string
                    // must not — dump() throws, and uncaught on this HTTP thread
                    // it terminated the server (found 2026-12-06).
                    std::string utf8_carry;
                    qinf::server::StreamPulse pulse;
                    const auto pop = [&](std::chrono::milliseconds wait) {
                        return inf_req->token_queue->pop_for(wait);
                    };
                    const auto alive = [&] { return sink.is_writable(); };
                    const auto beat = [&] {
                        const std::string s = qinf::server::completion_heartbeat();
                        return sink.write(s.c_str(), s.size());
                    };
                    while (true) {
                        const std::optional<int> next =
                            pulse.next(pop, alive, beat, inf_req->cancelled);
                        if (!next) return false;   // the client left
                        const int token_id = *next;

                        if (token_id == qinf::TokenQueue::QUEUE_END) {
                            // The reply's size, not its text (it carries the client's content).
                            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                                      << " chars=" << inf_req->output_text.size() << std::endl;
                            // finish_reason (or the named error), then [DONE]
                            const std::string tail = qinf::server::completion_stream_tail(
                                qinf::client_finish_reason(inf_req->finish_reason),
                                inf_req->error_message, inf_req->error_status);
                            sink.write(tail.c_str(), tail.size());
                            sink.done();
                            return false;  // Stop
                        }

                        utf8_carry += inference.decode_token(token_id);
                        const size_t whole = utf8_carry.size() - qinf::server::utf8_incomplete_tail(utf8_carry);
                        if (whole == 0) continue;
                        std::string token_text = channel_filter.feed(utf8_carry.substr(0, whole));
                        utf8_carry.erase(0, whole);
                        if (token_text.empty()) continue;  // suppressed (thought / marker)

                        json chunk = {
                            {"object", "text_completion"},
                            {"choices", {{
                                {"text", token_text},
                                {"index", 0},
                                {"finish_reason", nullptr}
                            }}}
                        };
                        
                        std::string sse = "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(sse.c_str(), sse.size())) {
                            // Client disconnected
                            inf_req->cancelled = true;
                            return false;
                        }
                        pulse.wrote();
                    }
                    return true;
                },
                [inf_req](bool success) {
                    if (!success) {
                        inf_req->cancelled = true;
                    }
                }
            );
        } else {
            // Non-streaming: block until the inference thread signals completion.
            // The server owns the canonical (stop-truncated) output_text, token
            // counts, and finish_reason; drain the queue only to wait for the end.
            while (inf_req->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
                // tokens are folded into output_text on the inference thread
            }

            // Fail-loud: a named rejection (e.g. oversized prompt) ends the
            // request with no slot and a populated error_message.
            if (!inf_req->error_message.empty()) {
                res.status = inf_req->error_status ? inf_req->error_status : 413;  // Payload Too Large
                res.set_content(json({{"error", inf_req->error_message}}).dump(), "application/json");
                return;
            }
            // The reply's size, not its text (it carries the client's content).
            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                      << " chars=" << inf_req->output_text.size() << std::endl;


            json response = {
                {"object", "text_completion"},
                {"choices", {{
                    // Strip Gemma 4 channel framing once over the full assembled
                    // text (stateful state machine; see normalize_output). Inert
                    // for non-Gemma-4 models.
                    {"text", ChannelFilter::strip(inf_req->output_text)},
                    {"index", 0},
                    {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                }}},
                {"usage", {
                    {"prompt_tokens", inf_req->prompt_tokens},
                    {"completion_tokens", inf_req->completion_tokens},
                    {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                }}
            };
            res.set_content(response.dump(), "application/json");
        }
    });

    // OpenAI-compatible CHAT completions endpoint. Renders messages[] through
    // the Qwen <|im_start|> template and reuses the same generation path as
    // /v1/completions (skip_template=true so it is not re-wrapped). Supports
    // the OpenAI chat.completion (non-stream) and chat.completion.chunk (SSE)
    // response shapes so standard chat clients (e.g. Qwen Code) can connect.
    http.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::parse_error& e) {
            res.status = 400;
            res.set_content(json({{"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array() ||
            body["messages"].empty()) {
            res.status = 400;
            res.set_content(json({{"error", "Missing or empty 'messages' array"}}).dump(),
                            "application/json");
            return;
        }

        // Legacy function calling (functions / function_call / role "function")
        // is refused by name on every request (docs/plan-tool-calling.md §3).
        if (const std::string refusal = qinf::server::refuse_legacy_tool_fields(body); !refusal.empty()) {
            res.status = 400;
            res.set_content(json({{"error", refusal}}).dump(), "application/json");
            return;
        }
        // Structured output by response_format is not served: refused, never
        // ignored (a client would take free text for validated JSON).
        if (const std::string refusal = qinf::server::refuse_response_format(body); !refusal.empty()) {
            res.status = 400;
            res.set_content(json({{"error", refusal}}).dump(), "application/json");
            return;
        }

        // A tool request (tools, or tool calls / results in the history) is
        // rendered in the checkpoint's own trained format and its reply parsed
        // back into tool_calls (docs/plan-tool-calling.md). Validated in full
        // before anything is queued; a model without a measured tool format
        // refuses it by name.
        std::optional<qinf::server::ToolRequest> tool_req;
        if (qinf::server::is_tool_request(body)) {
            if (!integration.tool_format()) {
                res.status = 400;
                std::string measured;
                for (const auto& h : qinf::tools::measured_tool_templates()) measured += (measured.empty() ? "" : ", ") + h;
                res.set_content(json({{"error",
                    "'tools': expected a model with a measured tool format (hermes-json, qwen-xml or gemma4; "
                    "measured chat templates " + measured + "), actual: " + integration.model_label() +
                    ", chat template " + (integration.tool_template_sha16().empty() ? std::string("absent")
                                                                                    : integration.tool_template_sha16())}}).dump(),
                    "application/json");
                return;
            }
            try {
                tool_req = qinf::server::parse_tool_request(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(), "application/json");
                return;
            }
        }

        // Detect image content parts up front so the capability gate fires
        // before we attempt to decode anything.
        bool wants_image = false;
        for (const auto& msg : body["messages"]) {
            if (msg.contains("content") &&
                qinf::content_has_image(msg["content"])) {
                wants_image = true;
                break;
            }
        }

        auto inf_req = std::make_shared<qinf::InferenceRequest>();
        bool reasoning_opened = false;   // plain text chat only (ReasoningSplit)
        if (wants_image) {
            // Capability gate (fail-loud, CLAUDE.md): a text-only model cannot
            // consume image input — name the field, the expected capability, and
            // the actual model rather than silently dropping the image.
            if (!integration.vision_enabled()) {
                res.status = 400;
                res.set_content(json({{"error",
                    "field 'messages[].content[].image_url': image input requires "
                    "a vision-capable model started with --mmproj (Gemma 3/4 "
                    "vision); loaded model is text-only: " +
                    integration.model_label()}}).dump(), "application/json");
                return;
            }
            try {
                inf_req->prompt = render_chat_with_images(
                    body["messages"], integration.chat_template(),
                    extract_enable_thinking(body), integration.image_marker_prefix(),
                    integration.max_image_bytes(), inf_req->image_bytes,
                    integration.image_wants_thinking());
            } catch (const std::exception& e) {
                // Malformed base64 / unsupported mime / oversize / non-data URI.
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(),
                                "application/json");
                return;
            }
            // v1 single-image scope: refuse >1 image fail-loud (the encoder arms
            // one span) rather than encode only the first.
            if (inf_req->image_bytes.size() != 1) {
                res.status = 400;
                res.set_content(json({{"error",
                    "field 'messages[].content[].image_url': expected exactly 1 "
                    "image per request (single-image scope), got: " +
                    std::to_string(inf_req->image_bytes.size())}}).dump(),
                    "application/json");
                return;
            }
        } else if (tool_req) {
            const qinf::tools::ToolFormat* fmt = integration.tool_format();
            try {
                inf_req->prompt = fmt->render(tool_req->chat);
            } catch (const std::invalid_argument& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(), "application/json");
                return;
            }
            // "required" / a named function: a grammar for exactly one call,
            // gated off inside the model's reasoning block.
            if (tool_req->choice == qinf::server::ToolChoice::Required ||
                tool_req->choice == qinf::server::ToolChoice::Named) {
                const auto g = fmt->grammar(tool_req->chat,
                                            tool_req->choice == qinf::server::ToolChoice::Named ? &tool_req->named : nullptr);
                inf_req->grammar = g.gbnf;
                if (!g.gate_closer.empty()) {
                    inf_req->grammar_gate_opener = g.gate_opener.empty() ? -1 : integration.special_token_id(g.gate_opener);
                    inf_req->grammar_gate_closer = integration.special_token_id(g.gate_closer);
                    inf_req->grammar_gate_start_inside = g.gate_start_inside;
                    if (inf_req->grammar_gate_closer < 0 || (!g.gate_opener.empty() && inf_req->grammar_gate_opener < 0)) {
                        res.status = 500;
                        res.set_content(json({{"error", "tool grammar gate '" + g.gate_opener + "' / '" + g.gate_closer +
                                               "': expected special tokens, actual: not in the vocabulary"}}).dump(),
                                        "application/json");
                        return;
                    }
                }
            }
            // The system turn carries the tools block: the part an agent re-sends
            // every turn, so it is the cacheable prefix (no-op unless
            // --prefix-cache is wired). A render with the tools undeclared
            // (tool_choice "none") may have no system turn: its first turn is
            // the prefix then.
            if (integration.text_prefix_cache_enabled()) {
                const std::string end = fmt->system_turn_end();
                const size_t at = inf_req->prompt.find(end);
                if (at == std::string::npos) {
                    res.status = 500;
                    res.set_content(json({{"error", std::string("tool render: expected a system turn closed by '") +
                                           end + "', actual: none (a tool_format bug)"}}).dump(), "application/json");
                    return;
                }
                inf_req->cacheable_prefix_text = inf_req->prompt.substr(0, at + end.size());
            }
        } else {
            const std::optional<bool> enable_thinking = extract_enable_thinking(body);
            inf_req->prompt = render_chat(body["messages"],
                                          integration.chat_template(),
                                          enable_thinking);
            reasoning_opened = integration.chat_template()->opens_reasoning(enable_thinking);
            // Mark a LEADING system message as the cacheable prefix (no-op unless
            // --prefix-cache is wired). Rendered with the SAME thinking flag so it
            // stays a byte-aligned token-prefix of the full render. Only a system
            // message that opens the conversation is a clean leading prefix.
            const auto& msgs = body["messages"];
            if (integration.text_prefix_cache_enabled() && !msgs.empty() &&
                msgs.front().value("role", "") == "system") {
                const std::string system_content = chat_content_to_text(
                    msgs.front().contains("content") ? msgs.front()["content"] : json());
                if (!system_content.empty())
                    inf_req->cacheable_prefix_text =
                        integration.render_system_prefix(system_content, enable_thinking);
            }
        }
        inf_req->skip_template = true;  // already fully <|im_start|>-rendered
        inf_req->max_tokens = body.value("max_tokens", 1024);
        // Conversation continuation handle (--conversational). 'new' starts a
        // conversation (server mints + returns a real id); a real id continues;
        // absent/empty stays stateless. The engine rejects it fail-loud unless
        // the server enabled the mode.
        inf_req->conversation_id = body.value("conversation_id", "");
        // Sampling controls: an absent (or null) field falls back to the GGUF's
        // recommended value, then the built-in (sampling_defaults.h). An
        // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
        // when temperature > 0. `seed` (OpenAI) makes a stochastic run
        // reproducible; omit for non-deterministic sampling.
        if (!apply_sampling(body, integration.sampling_defaults(), *inf_req, res)) return;
        inf_req->seed  = body.value("seed", static_cast<long long>(-1));
        // Optional GBNF grammar for constrained (structured) output. (A tool
        // request refuses a client grammar; its own was set above.)
        if (!tool_req) inf_req->grammar = body.value("grammar", "");

        // Stop sequences: OpenAI allows a single string or an array of strings.
        if (body.contains("stop")) {
            const auto& stop = body["stop"];
            if (stop.is_string()) {
                inf_req->stop.push_back(stop.get<std::string>());
            } else if (stop.is_array()) {
                for (const auto& s : stop) {
                    if (s.is_string()) inf_req->stop.push_back(s.get<std::string>());
                }
            } else {
                res.status = 400;
                res.set_content(json({{"error", "'stop' must be a string or array of strings"}}).dump(),
                                "application/json");
                return;
            }
        }

        // Gemma 4 emits <|tool_response> after a call and must stop there.
        if (tool_req)
            for (const std::string& stop : integration.tool_format()->extra_stops())
                inf_req->stop.push_back(stop);

        const std::string model_name = body.value("model", "qwen-local");
        const long created = static_cast<long>(std::time(nullptr));
        const bool stream = body.value("stream", false);

        // stream_options (docs/plan-streamed-tool-calls.md S4): include_usage
        // adds a final usage chunk; any other key is refused by name, not
        // ignored, and so is stream_options without stream (as OpenAI does).
        bool include_usage = false;
        if (body.contains("stream_options") && !body["stream_options"].is_null()) {
            const json& so = body["stream_options"];
            std::string why;
            if (!stream) {
                why = "'stream_options': expected absent unless stream is true, actual: present";
            } else if (!so.is_object()) {
                why = "'stream_options': expected an object, actual: " + std::string(so.type_name());
            } else {
                for (auto it = so.begin(); it != so.end() && why.empty(); ++it) {
                    if (it.key() != "include_usage")
                        why = "'stream_options." + it.key() +
                              "': expected absent (only include_usage is served), actual: present";
                    else if (!it.value().is_boolean())
                        why = "'stream_options.include_usage': expected a boolean, actual: " +
                              std::string(it.value().type_name());
                    else
                        include_usage = it.value().get<bool>();
                }
            }
            if (!why.empty()) {
                res.status = 400;
                res.set_content(json({{"error", why}}).dump(), "application/json");
                return;
            }
        }

        // --fast-compaction. A grammar (the client's, or a forced tool call's)
        // or a conversation handle keeps the request as it is.
        if (integration.fast_compaction() && !wants_image && inf_req->grammar.empty() &&
            inf_req->conversation_id.empty())
            mark_compaction(body, tool_req, *inf_req, reasoning_opened);

        if (!inference.submit(inf_req)) {
            res.status = 503;
            res.set_content(json({{"error", inf_req->error_message.empty()
                                                ? "Server overloaded, queue full"
                                                : inf_req->error_message}}).dump(),
                            "application/json");
            return;
        }

        if (stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");

            // A streamed tool request (docs/plan-streamed-tool-calls.md):
            // reasoning and content stream live, calls go out whole once the
            // reply is parsed. The request outlives this handler (the provider
            // runs after it returns), so it is held by the lambda.
            std::shared_ptr<qinf::server::ToolRequest> stream_tools;
            if (tool_req) stream_tools = std::make_shared<qinf::server::ToolRequest>(*tool_req);
            const qinf::tools::ToolFormat* fmt = tool_req ? integration.tool_format() : nullptr;

            res.set_chunked_content_provider(
                "text/event-stream",
                [inf_req, &inference, model_name, created, reasoning_opened, include_usage,
                 stream_tools, fmt](size_t /*offset*/, httplib::DataSink& sink) {
                    // One stateful channel filter per stream (mirrors the CLI's
                    // per-turn instance): the <|channel> thought-channel span lives
                    // across tokens, so it must be fed token-by-token. Inert for
                    // non-Gemma-4 models.
                    ChannelFilter channel_filter;
                    // Qwen4: the reply starts inside its reasoning block, streamed
                    // as reasoning_content deltas up to "</think>".
                    ReasoningSplit split{reasoning_opened, {}};
                    std::string utf8_carry;
                    // A tool request instead splits by its format's own parse
                    // (raw text: the parser reads Gemma's channels itself).
                    std::unique_ptr<qinf::server::ToolStream> tool_stream;
                    if (stream_tools)
                        tool_stream = std::make_unique<qinf::server::ToolStream>(*fmt, stream_tools->chat);
                    const auto sse = [&](const json& delta, const json& finish) {
                        const json chunk = {
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", model_name},
                            {"choices", {{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}}}
                        };
                        return "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                    };
                    // A heartbeat goes out when nothing else has for a while:
                    // while queued, prefilling, or a tool call is held back.
                    qinf::server::StreamPulse pulse;
                    const auto send = [&](const std::string& s) {
                        if (s.empty()) return true;
                        if (sink.write(s.c_str(), s.size())) {
                            pulse.wrote();
                            return true;
                        }
                        inf_req->cancelled = true;
                        return false;
                    };
                    const auto pop = [&](std::chrono::milliseconds wait) {
                        return inf_req->token_queue->pop_for(wait);
                    };
                    const auto alive = [&] { return sink.is_writable(); };
                    const auto beat = [&] {
                        return send(qinf::server::chat_heartbeat(model_name, created));
                    };
                    const auto parts = [&](const std::string& reasoning, const std::string& content) {
                        std::string out;
                        if (!reasoning.empty()) out += sse({{"reasoning_content", reasoning}}, nullptr);
                        if (!content.empty()) out += sse({{"content", content}}, nullptr);
                        return out;
                    };

                    // First chunk announces the assistant role (OpenAI convention).
                    if (!send(sse({{"role", "assistant"}}, nullptr))) return false;

                    while (true) {
                        const std::optional<int> next =
                            pulse.next(pop, alive, beat, inf_req->cancelled);
                        if (!next) return false;   // the client left
                        const int token_id = *next;
                        if (token_id == qinf::TokenQueue::QUEUE_END) {
                            std::string payload;
                            if (!inf_req->error_message.empty()) {
                                // Fail-loud: surface the named rejection (e.g.
                                // oversized prompt) in the stream rather than
                                // ending empty — clients otherwise report
                                // "stream ended with empty response text".
                                json err = {{"error", {
                                    {"message", inf_req->error_message},
                                    {"type", inf_req->error_status == 503 ? "server_error"
                                                                          : "invalid_request_error"}
                                }}};
                                payload = "data: " + err.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\ndata: [DONE]\n\n";
                                sink.write(payload.c_str(), payload.size());
                                sink.done();
                                return false;
                            }
                            // The reply's size, not its text (it carries the client's content).
                            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                                      << " chars=" << inf_req->output_text.size() << std::endl;

                            json finish_reason = qinf::client_finish_reason(inf_req->finish_reason);
                            if (tool_stream) {
                                // The non-streamed 502 cases, as one error event
                                // (S3): no tool_calls delta for a failed reply.
                                qinf::server::StreamDelta rest;
                                qinf::tools::ParsedReply reply;
                                std::string why;
                                try {
                                    reply = tool_stream->finish(inf_req->output_text, rest);
                                } catch (const qinf::tools::ToolCallError& e) {
                                    why = e.what() + qinf::server::cut_reply_note(inf_req->finish_reason);
                                }
                                if (why.empty())
                                    why = qinf::server::tool_choice_violation(reply, *stream_tools,
                                                                              inf_req->finish_reason);
                                if (why.empty()) qinf::server::note_undeclared_calls(reply, *stream_tools);
                                if (!why.empty()) {
                                    json err = {{"error", {
                                        {"message", "tool call: " + why},
                                        {"type", "tool_call_error"},
                                        {"raw_output", inf_req->output_text},
                                        {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                                    }}};
                                    payload = "data: " + err.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\ndata: [DONE]\n\n";
                                    sink.write(payload.c_str(), payload.size());
                                    sink.done();
                                    return false;
                                }
                                payload += parts(rest.reasoning, rest.content);
                                for (size_t i = 0; i < reply.calls.size(); ++i) {
                                    json call = qinf::server::tool_call_json(reply.calls[i],
                                                                             qinf::server::new_tool_call_id());
                                    call["index"] = i;
                                    payload += sse({{"tool_calls", json::array({call})}}, nullptr);
                                }
                                if (!reply.calls.empty()) finish_reason = "tool_calls";
                            } else {
                                // Reasoning held back on a possible "</think>" prefix.
                                std::string rest;
                                split.finish(rest);
                                payload += parts(rest, "");
                            }

                            json tail = {
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_name},
                                {"choices", {{
                                    {"index", 0},
                                    {"delta", json::object()},
                                    {"finish_reason", finish_reason}
                                }}}
                            };
                            // Echo the conversation handle on the terminal
                            // chunk so a streaming client can continue.
                            if (!inf_req->conversation_id.empty())
                                tail["conversation_id"] = inf_req->conversation_id;
                            payload += "data: " + tail.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            if (include_usage) {
                                const json usage_chunk = {
                                    {"object", "chat.completion.chunk"},
                                    {"created", created},
                                    {"model", model_name},
                                    {"choices", json::array()},
                                    {"usage", {
                                        {"prompt_tokens", inf_req->prompt_tokens},
                                        {"completion_tokens", inf_req->completion_tokens},
                                        {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                                    }}
                                };
                                payload += "data: " + usage_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            }
                            payload += "data: [DONE]\n\n";
                            sink.write(payload.c_str(), payload.size());
                            sink.done();
                            return false;
                        }

                        if (tool_stream) {
                            const qinf::server::StreamDelta d =
                                tool_stream->feed(inference.decode_token(token_id));
                            if (!send(parts(d.reasoning, d.content))) return false;
                            continue;
                        }
                        // A character split across tokens waits for its last byte
                        // (see the completions stream above).
                        utf8_carry += inference.decode_token(token_id);
                        const size_t whole = utf8_carry.size() - qinf::server::utf8_incomplete_tail(utf8_carry);
                        if (whole == 0) continue;
                        std::string token_text = channel_filter.feed(utf8_carry.substr(0, whole));
                        utf8_carry.erase(0, whole);
                        if (token_text.empty()) continue;  // suppressed (thought / marker)
                        std::string reasoning_part, content_part;
                        split.feed(token_text, reasoning_part, content_part);
                        if (!send(parts(reasoning_part, content_part))) return false;
                    }
                    return true;
                },
                [inf_req](bool success) {
                    if (!success) inf_req->cancelled = true;
                }
            );
        } else {
            // Block until the inference thread signals completion.
            while (inf_req->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
                // tokens are folded into output_text on the inference thread
            }

            if (!inf_req->error_message.empty()) {
                res.status = inf_req->error_status ? inf_req->error_status : 413;  // Payload Too Large (fail-loud, named reason)
                res.set_content(json({{"error", inf_req->error_message}}).dump(), "application/json");
                return;
            }
            // The reply's size, not its text (it carries the client's content).
            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                      << " chars=" << inf_req->output_text.size() << std::endl;

            const json usage = {
                {"prompt_tokens", inf_req->prompt_tokens},
                {"completion_tokens", inf_req->completion_tokens},
                {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
            };
            if (tool_req) {
                // The reply parsed back into calls. Output that does not parse as
                // the format, or a call that breaks its schema, is a 502 with the
                // raw text — never an answer (docs/plan-tool-calling.md §4).
                const auto bad_gateway = [&](const std::string& why) {
                    res.status = 502;
                    res.set_content(json({{"error", why},
                                          {"raw_output", inf_req->output_text},
                                          {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)},
                                          {"usage", usage}}).dump(), "application/json");
                };
                qinf::tools::ParsedReply reply;
                try {
                    reply = integration.tool_format()->parse(inf_req->output_text, tool_req->chat);
                } catch (const qinf::tools::ToolCallError& e) {
                    bad_gateway(std::string("tool call: ") + e.what() +
                                qinf::server::cut_reply_note(inf_req->finish_reason));
                    return;
                }
                const std::string violation =
                    qinf::server::tool_choice_violation(reply, *tool_req, inf_req->finish_reason);
                if (!violation.empty()) {
                    bad_gateway("tool call: " + violation);
                    return;
                }
                qinf::server::note_undeclared_calls(reply, *tool_req);
                json response = {
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", model_name},
                    {"choices", {{
                        {"index", 0},
                        {"message", qinf::server::tool_reply_message(reply, qinf::server::new_tool_call_id)},
                        {"finish_reason", reply.calls.empty()
                                              ? qinf::client_finish_reason(inf_req->finish_reason)
                                              : std::string("tool_calls")}
                    }}},
                    {"usage", usage}
                };
                res.set_content(response.dump(), "application/json");
                return;
            }

            json response = {
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_name},
                {"choices", {{
                    {"index", 0},
                    // Strip Gemma 4 channel framing once over the full assembled
                    // text (stateful; see normalize_output). Inert otherwise.
                    {"message", plain_message(inf_req->output_text, reasoning_opened)},
                    {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                }}},
                {"usage", {
                    {"prompt_tokens", inf_req->prompt_tokens},
                    {"completion_tokens", inf_req->completion_tokens},
                    {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                }}
            };
            // Echo the conversation handle (minted on create) so the client can
            // continue; absent for stateless requests (--conversational off / no id).
            if (!inf_req->conversation_id.empty())
                response["conversation_id"] = inf_req->conversation_id;
            res.set_content(response.dump(), "application/json");
        }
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
