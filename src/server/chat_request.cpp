// chat_request.cpp — see chat_request.h.

#include "chat_request.h"

#include <ctime>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "nlohmann/json.hpp"

#include "fast_compaction.h"
#include "image_data_uri.h"

namespace qinf::server {

using json = nlohmann::json;

namespace {

// The day this server started, for a chat format that tells the model the date
// (ToolChat::current_date). Not today's: the date stands at the top of the
// prompt, so at midnight every open conversation would be read again from its
// first token.
const std::string kStartDate = [] {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &local);
    return std::string(buf);
}();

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
// (fast_compaction.h), which looks for the slot that holds its conversation.
static qinf::compaction::Kind compaction_kind(const json& body, bool thinking_off) {
    std::vector<qinf::compaction::Message> messages;
    for (const auto& m : body["messages"])
        messages.push_back({m.value("role", "user"),
                            chat_content_to_text(m.contains("content") ? m["content"] : json())});
    const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
    return qinf::compaction::recognise(messages, has_tools, thinking_off);
}

static void mark_compaction(const json& body, const qinf::compaction::Format& format, bool thinking_off,
                            qinf::InferenceRequest& req) {
    namespace fc = qinf::compaction;
    const fc::Kind kind = compaction_kind(body, thinking_off);
    if (kind == fc::Kind::None) return;
    if (!thinking_off) {   // its prompt is the conversation's, so the plain prefix reuse finds the slot
        std::cout << "[fast-compaction] shared request with thinking on: served as any request" << std::endl;
        return;
    }
    req.compaction = kind;
    for (const auto& m : body["messages"]) {
        if (m.value("role", "user") != "user" || !m.contains("content") || !m["content"].is_array())
            continue;
        std::vector<std::string> parts;
        for (const auto& part : m["content"]) {
            std::string text = chat_content_to_text(json::array({part}));
            if (!text.empty()) parts.push_back(fc::shown_part(format, std::move(text)));
        }
        if (parts.size() > 1) req.compaction_user_parts.push_back(std::move(parts));
    }
}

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

// Fill req's sampling fields from the body: request > GGUF > built-in. A bad
// value is refused with 400 naming the parameter, the expected range and the
// actual value.
std::optional<Reject> apply_sampling(const json& body, const qinf::SamplingDefaults& defaults,
                                     qinf::InferenceRequest& req) {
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
        return std::nullopt;
    } catch (const std::invalid_argument& e) {
        return Reject{400, e.what()};
    }
}

std::optional<Reject> parse_body(const std::string& text, json& body) {
    try {
        body = json::parse(text);
    } catch (const json::parse_error&) {
        return Reject{400, "Invalid JSON"};
    }
    return std::nullopt;
}

// Stop sequences: OpenAI allows a single string or an array of strings.
std::optional<Reject> parse_stop(const json& body, qinf::InferenceRequest& req) {
    if (!body.contains("stop")) return std::nullopt;
    const auto& stop = body["stop"];
    if (stop.is_string()) {
        req.stop.push_back(stop.get<std::string>());
    } else if (stop.is_array()) {
        for (const auto& s : stop) {
            if (s.is_string()) req.stop.push_back(s.get<std::string>());
        }
    } else {
        return Reject{400, "'stop' must be a string or array of strings"};
    }
    return std::nullopt;
}

}  // namespace

std::optional<Reject> parse_completion_request(const std::string& text, const IRouteModel& model,
                                           CompletionCall& call) {
    json body;
    if (auto bad = parse_body(text, body)) return bad;

    // Extract parameters
    std::string prompt = body.value("prompt", "");
    if (prompt.empty()) {
        return Reject{400, "Missing 'prompt' field"};
    }

    qinf::InferenceRequest& req = *call.req;
    req.prompt = prompt;
    req.max_tokens = body.value("max_tokens", 256);
    // Sampling controls: an absent (or null) field falls back to the GGUF's
    // recommended value, then the built-in (sampling_defaults.h). An
    // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
    // when temperature > 0. `seed` (OpenAI) makes a stochastic run
    // reproducible; omit for non-deterministic sampling.
    if (auto bad = apply_sampling(body, model.sampling_defaults(), req)) return bad;
    req.seed  = body.value("seed", static_cast<long long>(-1));
    // Optional GBNF grammar for constrained (structured) output.
    req.grammar = body.value("grammar", "");

    if (auto bad = parse_stop(body, req)) return bad;

    // A top-level system_prompt is rendered together with the user prompt
    // into one fully-templated turn and prefilled whole. Requests without it
    // are unchanged: the bare user prompt goes through set_tokenize's
    // single-user-turn wrap.
    std::string system_prompt = body.value("system_prompt", "");
    if (!system_prompt.empty()) {
        std::cout << "Received system prompt: " << system_prompt << std::endl;
        req.prompt = model.render_system_user_turn(system_prompt, prompt);
        req.skip_template = true;  // already fully templated
        // Mark the system-turn block as the cacheable prefix (no-op unless
        // --prefix-cache is wired). It is a token-prefix of the full render,
        // so a recurring system_prompt skips its prefill on a cache HIT.
        if (model.text_prefix_cache_enabled())
            req.cacheable_prefix_text =
                model.render_system_prefix(system_prompt);
    }

    call.stream = body.value("stream", false);

    return std::nullopt;
}

std::optional<Reject> parse_chat_request(const std::string& text, const IRouteModel& model,
                                     ChatCall& call) {
    json body;
    if (auto bad = parse_body(text, body)) return bad;

    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
        return Reject{400, "Missing or empty 'messages' array"};
    }

    // Legacy function calling (functions / function_call / role "function")
    // is refused by name on every request (docs/plan-tool-calling.md §3).
    if (const std::string refusal = refuse_legacy_tool_fields(body); !refusal.empty()) {
        return Reject{400, refusal};
    }
    // conversation_id went with --conversational (2026-12-22): refused, never
    // ignored (the client would think the server keeps a conversation for it).
    if (body.contains("conversation_id") && !body["conversation_id"].is_null() &&
        body["conversation_id"] != "")
        return Reject{400, "field 'conversation_id': expected absent, actual " + body["conversation_id"].dump() +
                           " (removed: the chat prefix cache reuses a conversation's KV when the request "
                           "sends its full history)"};
    // Structured output by response_format is not served: refused, never
    // ignored (a client would take free text for validated JSON).
    if (const std::string refusal = refuse_response_format(body); !refusal.empty()) {
        return Reject{400, refusal};
    }

    // A tool request (tools, or tool calls / results in the history) is
    // rendered in the checkpoint's own trained format and its reply parsed
    // back into tool_calls (docs/plan-tool-calling.md). Validated in full
    // before anything is queued; a model without a measured tool format
    // refuses it by name.
    // A format that structures every reply (Muse: several addressed messages)
    // takes the chats without tools the same way: as requests that declare none.
    std::optional<ToolRequest>& tool_req = call.tool;
    const qinf::compaction::Format* const compaction = model.compaction_format();   // null = --fast-compaction off
    bool thinking_off = false;                                                      // as the client asked
    const bool plain_by_format = !is_tool_request(body) && model.tool_format() && model.tool_format()->plain_chats();
    if (plain_by_format && body.contains("grammar") && !body["grammar"].is_null() && body["grammar"] != "")
        return Reject{400, "'grammar': expected absent (this model's replies are addressed messages, and a "
                           "grammar would have to cover them), actual: present"};
    if (plain_by_format || is_tool_request(body)) {
        if (!model.tool_format()) {
            std::string measured;
            for (const auto& h : qinf::tools::measured_tool_templates()) measured += (measured.empty() ? "" : ", ") + h;
            return Reject{400,
                "'tools': expected a model with a measured tool format (hermes-json, qwen-xml, gemma4 or atem; "
                "measured chat templates " + measured + "), actual: " + model.model_label() +
                ", chat template " + (model.tool_template_sha16().empty() ? std::string("absent")
                                                                                : model.tool_template_sha16())};
        }
        try {
            tool_req = parse_tool_request(text);
            qinf::tools::ToolChat& chat = tool_req->chat;
            if (model.dates_prompts()) chat.current_date = kStartDate;
            const std::string effort = model.default_reasoning_effort();
            if (!effort.empty() && !chat.reasoning_effort && chat.enable_thinking != false) chat.reasoning_effort = effort;
        } catch (const std::exception& e) {
            return Reject{400, std::string(e.what())};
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

    qinf::InferenceRequest& req = *call.req;
    bool& reasoning_opened = call.reasoning_opened;   // plain text chat only (ReasoningSplit)
    if (wants_image) {
        // Capability gate (fail-loud, CLAUDE.md): a text-only model cannot
        // consume image input — name the field, the expected capability, and
        // the actual model rather than silently dropping the image.
        if (!model.vision_enabled()) {
            return Reject{400,
                "field 'messages[].content[].image_url': image input requires "
                "a vision-capable model started with --mmproj (Gemma 3/4 "
                "vision); loaded model is text-only: " +
                model.model_label()};
        }
        try {
            req.prompt = render_chat_with_images(
                body["messages"], model.chat_template(),
                extract_enable_thinking(body), model.image_marker_prefix(),
                model.max_image_bytes(), req.image_bytes,
                model.image_wants_thinking());
        } catch (const std::exception& e) {
            // Malformed base64 / unsupported mime / oversize / non-data URI.
            return Reject{400, std::string(e.what())};
        }
        // v1 single-image scope: refuse >1 image fail-loud (the encoder arms
        // one span) rather than encode only the first.
        if (req.image_bytes.size() != 1) {
            return Reject{400,
                "field 'messages[].content[].image_url': expected exactly 1 "
                "image per request (single-image scope), got: " +
                std::to_string(req.image_bytes.size())};
        }
    } else if (tool_req) {
        const qinf::tools::ToolFormat* fmt = model.tool_format();
        // Muse's prompt names the thinking level early, before the first turn: a shared
        // compaction request keeps the conversation's, else it would be read from there on.
        // Its reply does not think all the same (Format::first_words).
        thinking_off = tool_req->chat.enable_thinking == false;
        if (compaction && compaction->shared_is_prefix && thinking_off && !tool_req->chat.reasoning_effort &&
            tool_req->choice != ToolChoice::Required && tool_req->choice != ToolChoice::Named &&
            compaction_kind(body, true) == qinf::compaction::Kind::Shared) {
            tool_req->chat.enable_thinking.reset();
            if (const std::string effort = model.default_reasoning_effort(); !effort.empty())
                tool_req->chat.reasoning_effort = effort;
        }
        try {
            req.prompt = fmt->render(tool_req->chat);
        } catch (const std::invalid_argument& e) {
            return Reject{400, std::string(e.what())};
        }
        // "required" / a named function: a grammar for exactly one call,
        // gated off inside the model's reasoning block.
        if (tool_req->choice == ToolChoice::Required ||
            tool_req->choice == ToolChoice::Named) {
            const auto g = fmt->grammar(tool_req->chat,
                                        tool_req->choice == ToolChoice::Named ? &tool_req->named : nullptr);
            req.grammar = g.gbnf;
            if (!g.gate_closer.empty()) {
                req.grammar_gate_opener = g.gate_opener.empty() ? -1 : model.special_token_id(g.gate_opener);
                req.grammar_gate_closer = model.special_token_id(g.gate_closer);
                req.grammar_gate_start_inside = g.gate_start_inside;
                if (req.grammar_gate_closer < 0 || (!g.gate_opener.empty() && req.grammar_gate_opener < 0)) {
                    return Reject{500, "tool grammar gate '" + g.gate_opener + "' / '" + g.gate_closer +
                                           "': expected special tokens, actual: not in the vocabulary"};
                }
            }
        }
        // The system turn carries the tools block: the part an agent re-sends
        // every turn, so it is the cacheable prefix (no-op unless
        // --prefix-cache is wired). A render with the tools undeclared
        // (tool_choice "none") may have no system turn: its first turn is
        // the prefix then.
        if (model.text_prefix_cache_enabled()) {
            const std::string end = fmt->system_turn_end();
            const size_t at = req.prompt.find(end);
            if (at == std::string::npos) {
                return Reject{500, std::string("tool render: expected a system turn closed by '") +
                                       end + "', actual: none (a tool_format bug)"};
            }
            req.cacheable_prefix_text = req.prompt.substr(0, at + end.size());
        }
    } else {
        const std::optional<bool> enable_thinking = extract_enable_thinking(body);
        req.prompt = render_chat(body["messages"],
                                      model.chat_template(),
                                      enable_thinking);
        reasoning_opened = model.chat_template()->opens_reasoning(enable_thinking);
        // Mark a LEADING system message as the cacheable prefix (no-op unless
        // --prefix-cache is wired). Rendered with the SAME thinking flag so it
        // stays a byte-aligned token-prefix of the full render. Only a system
        // message that opens the conversation is a clean leading prefix.
        const auto& msgs = body["messages"];
        if (model.text_prefix_cache_enabled() && !msgs.empty() &&
            msgs.front().value("role", "") == "system") {
            const std::string system_content = chat_content_to_text(
                msgs.front().contains("content") ? msgs.front()["content"] : json());
            if (!system_content.empty())
                req.cacheable_prefix_text =
                    model.render_system_prefix(system_content, enable_thinking);
        }
    }
    req.skip_template = true;  // already fully <|im_start|>-rendered
    req.max_tokens = body.value("max_tokens", 1024);
    // Sampling controls: an absent (or null) field falls back to the GGUF's
    // recommended value, then the built-in (sampling_defaults.h). An
    // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
    // when temperature > 0. `seed` (OpenAI) makes a stochastic run
    // reproducible; omit for non-deterministic sampling.
    if (auto bad = apply_sampling(body, model.sampling_defaults(), req)) return bad;
    req.seed  = body.value("seed", static_cast<long long>(-1));
    // Optional GBNF grammar for constrained (structured) output. (A tool
    // request refuses a client grammar; its own was set above.)
    if (!tool_req) req.grammar = body.value("grammar", "");

    if (auto bad = parse_stop(body, req)) return bad;

    // Gemma 4 emits <|tool_response> after a call and must stop there.
    if (tool_req)
        for (const std::string& stop : model.tool_format()->extra_stops())
            req.stop.push_back(stop);

    call.model_name = body.value("model", "qwen-local");
    call.created = static_cast<long>(std::time(nullptr));
    const bool stream = call.stream = body.value("stream", false);

    // stream_options (docs/plan-streamed-tool-calls.md S4): include_usage
    // adds a final usage chunk; any other key is refused by name, not
    // ignored, and so is stream_options without stream (as OpenAI does).
    bool& include_usage = call.include_usage;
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
            return Reject{400, why};
        }
    }

    // --fast-compaction. A grammar (the client's, or a forced tool call's)
    // keeps the request as it is.
    if (compaction && req.image_bytes.empty() && req.grammar.empty()) {
        if (!compaction->addressed) {
            static const std::string off = "<|im_start|>assistant\n<think></think>";
            thinking_off = req.prompt.size() >= off.size() &&
                           req.prompt.compare(req.prompt.size() - off.size(), off.size(), off) == 0;
        }
        mark_compaction(body, *compaction, thinking_off, req);
    }

    return std::nullopt;
}

}  // namespace qinf::server
