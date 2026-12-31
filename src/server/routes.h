#pragma once
// routes.h — the generation server's HTTP endpoints (/health, /v1/completions,
// /v1/chat/completions, /v1/models).
//
// The routes reach the loaded model only through IRouteModel, so a test can
// serve the real routes over a fake model and a fake engine.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "httplib.h"

#include "fast_compaction.h"
#include "inference_server.h"
#include "loader/chat_template.h"
#include "loader/tool_format.h"
#include "sampling/sampling_defaults.h"

namespace qinf::server {

// What the routes ask of the model adapter. All calls are read-only and are
// made from HTTP threads.
class IRouteModel {
public:
    virtual ~IRouteModel() = default;

    virtual const qinf::SamplingDefaults& sampling_defaults() const = 0;
    virtual const ChatTemplate* chat_template() const = 0;
    virtual std::string model_label() const = 0;

    // Tool calling: null when the model's chat template was never measured.
    virtual const qinf::tools::ToolFormat* tool_format() const = 0;
    // Does a chat format that can tell the model the date do so? Not with chats kept on
    // disk: the date stands at the top of the prompt, and after a restart on another day
    // every one of them would be read again from its first token.
    virtual bool dates_prompts() const { return true; }
    // The thinking level of a request that names none (--reasoning-effort); empty = the
    // chat template's own. Only for a format that renders every chat (ToolFormat::plain_chats).
    virtual std::string default_reasoning_effort() const { return {}; }
    virtual const std::string& tool_template_sha16() const = 0;
    virtual int32_t special_token_id(const std::string& text) const = 0;

    // Image input. The two accessors after vision_enabled() are only called
    // when it is true.
    virtual bool vision_enabled() const = 0;
    virtual const std::string& image_marker_prefix() const = 0;
    virtual bool image_wants_thinking() const = 0;
    virtual size_t max_image_bytes() const = 0;

    // --prefix-cache and --fast-compaction.
    virtual bool text_prefix_cache_enabled() const = 0;
    virtual std::string render_system_user_turn(const std::string& system, const std::string& user) const = 0;
    virtual std::string render_system_prefix(const std::string& system,
                                             std::optional<bool> enable_thinking = std::nullopt) const = 0;
    virtual const compaction::Format* compaction_format() const { return nullptr; }   // null = off
};

// Binds `http` before anything else starts; false, with the reason printed, when
// the address is taken or cannot be bound.
bool bind_or_report(httplib::Server& http, const std::string& address, int port);

// Registers the endpoints. `http`, `inference` and `model` must outlive the
// server's listen loop.
void setup_routes(httplib::Server& http, qinf::InferenceServer& inference, IRouteModel& model);

}  // namespace qinf::server
