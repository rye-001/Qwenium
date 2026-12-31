// Unit tests for parse_completion_request / parse_chat_request
// (src/server/chat_request): what a body becomes, and what is refused. No server
// and no model; the rendered chat paths run in test_http_server.cpp.

#include <gtest/gtest.h>

#include "../../src/server/chat_request.h"

namespace {

using namespace qinf::server;

// The completion path reads only the sampling defaults and the two renderers.
class FakeModel : public IRouteModel {
public:
    const qinf::SamplingDefaults& sampling_defaults() const override { return defaults_; }
    const ChatTemplate* chat_template() const override { return nullptr; }
    std::string model_label() const override { return "fake"; }
    const qinf::tools::ToolFormat* tool_format() const override { return nullptr; }
    const std::string& tool_template_sha16() const override { return empty_; }
    int32_t special_token_id(const std::string&) const override { return -1; }
    bool vision_enabled() const override { return false; }
    const std::string& image_marker_prefix() const override { return empty_; }
    bool image_wants_thinking() const override { return false; }
    size_t max_image_bytes() const override { return 0; }
    bool text_prefix_cache_enabled() const override { return true; }
    std::string render_system_user_turn(const std::string& s, const std::string& u) const override {
        return "[" + s + "][" + u + "]";
    }
    std::string render_system_prefix(const std::string& s, std::optional<bool>) const override {
        return "[" + s + "]";
    }

private:
    qinf::SamplingDefaults defaults_{};
    std::string empty_;
};

TEST(ChatRequest, ACompletionBodyFillsTheRequest) {
    CompletionCall call;
    const auto bad = parse_completion_request(
        R"({"prompt":"hi","system_prompt":"sys","stop":["a","b"],"max_tokens":3,"stream":true})",
        FakeModel(), call);
    ASSERT_FALSE(bad) << bad->message;
    EXPECT_TRUE(call.stream);
    EXPECT_EQ(call.req->prompt, "[sys][hi]");
    EXPECT_TRUE(call.req->skip_template);
    EXPECT_EQ(call.req->cacheable_prefix_text, "[sys]");
    EXPECT_EQ(call.req->stop, (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(call.req->max_tokens, 3);
}

TEST(ChatRequest, BothEndpointsRefuseTheSameBadStopAndJson) {
    CompletionCall c;
    ChatCall h;
    const auto a = parse_completion_request("{", FakeModel(), c);
    const auto b = parse_chat_request("{", FakeModel(), h);
    ASSERT_TRUE(a && b);
    EXPECT_EQ(a->status, 400);
    EXPECT_EQ(a->message, b->message);
    const auto s = parse_completion_request(R"({"prompt":"x","stop":3})", FakeModel(), c);
    ASSERT_TRUE(s);
    EXPECT_EQ(s->message, "'stop' must be a string or array of strings");
}

TEST(ChatRequest, AnEmptyMessagesArrayIsRefused) {
    ChatCall call;
    const auto bad = parse_chat_request(R"({"messages":[]})", FakeModel(), call);
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->message, "Missing or empty 'messages' array");
}

// A format that structures every reply renders the chats without tools too, and
// is told the day the server started.
class MuseModel final : public FakeModel {
public:
    const qinf::tools::ToolFormat* tool_format() const override {
        return qinf::tools::lookup_tool_format("ea996e9c9830d740");
    }
};

TEST(ChatRequest, AMuseChatWithoutToolsIsRenderedByItsFormat) {
    ChatCall call;
    const auto bad = parse_chat_request(
        R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}],"reasoning_effort":"high"})",
        MuseModel(), call);
    ASSERT_FALSE(bad) << bad->message;
    ASSERT_TRUE(call.tool);
    EXPECT_FALSE(call.tool->chat.declare_tools);
    EXPECT_EQ(call.tool->chat.current_date.size(), 10u);
    const std::string& p = call.req->prompt;
    EXPECT_NE(p.find("Current date: " + call.tool->chat.current_date + ".\n\nBe brief.\n\nReasoning strength: 256."),
              std::string::npos) << p;
    EXPECT_EQ(p.substr(p.size() - 51), "<|start|>user<|message|>hi<|eot|><|start|>assistant") << p;
    // The recurring part ends with the system turn.
    EXPECT_EQ(call.req->cacheable_prefix_text, p.substr(0, p.find("<|eot|>") + 7));
}

// With a conversation store the prompt must read the same on another day, else
// no saved chat is found again: the model says so and the date line stays out.
TEST(ChatRequest, AModelThatDoesNotDateItsPromptsGetsNoDateLine) {
    class Undated final : public FakeModel {
    public:
        const qinf::tools::ToolFormat* tool_format() const override {
            return qinf::tools::lookup_tool_format("ea996e9c9830d740");
        }
        bool dates_prompts() const override { return false; }
    };
    ChatCall call;
    const auto bad = parse_chat_request(
        R"({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]})", Undated(), call);
    ASSERT_FALSE(bad) << bad->message;
    ASSERT_TRUE(call.tool);
    EXPECT_TRUE(call.tool->chat.current_date.empty());
    EXPECT_EQ(call.req->prompt.find("Current date"), std::string::npos) << call.req->prompt;
    EXPECT_NE(call.req->prompt.find("Be brief."), std::string::npos) << call.req->prompt;
}

// --reasoning-effort speaks for a request that says nothing about thinking, and for no other.
TEST(ChatRequest, TheServersThinkingLevelFillsAGap) {
    class Set final : public FakeModel {
    public:
        const qinf::tools::ToolFormat* tool_format() const override {
            return qinf::tools::lookup_tool_format("ea996e9c9830d740");
        }
        std::string default_reasoning_effort() const override { return "high"; }
    };
    const auto strength = [](const IRouteModel& model, const std::string& more) {
        ChatCall call;
        const auto bad = parse_chat_request(R"({"messages":[{"role":"user","content":"hi"}])" + more + "}", model, call);
        if (bad) return bad->message;
        const std::string& p = call.req->prompt, key = "Reasoning strength: ";
        const size_t at = p.find(key) + key.size();
        return p.substr(at, p.find('.', at) - at);
    };
    EXPECT_EQ(strength(MuseModel(), ""), "512");   // the template's own
    EXPECT_EQ(strength(Set(), ""), "256");
    EXPECT_EQ(strength(Set(), R"(,"reasoning_effort":"medium")"), "32");
    EXPECT_EQ(strength(Set(), R"(,"chat_template_kwargs":{"enable_thinking":false})"), "8");
}

// Qwen Code's first compaction of a chat: the chat's own request plus one turn, but with
// thinking off. Muse names the level early in its prompt, so the chat's level stays.
TEST(ChatRequest, MusesSharedCompactionKeepsTheChatsPrompt) {
    class Compacting final : public FakeModel {
    public:
        const qinf::tools::ToolFormat* tool_format() const override {
            return qinf::tools::lookup_tool_format("ea996e9c9830d740");
        }
        std::string default_reasoning_effort() const override { return "high"; }
        const qinf::compaction::Format* compaction_format() const override { return &qinf::compaction::kAtem; }
    };
    namespace fc = qinf::compaction;
    const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{}}}}])";
    const std::string chat = R"({"role":"system","content":"agent"},{"role":"user","content":"hi"},{"role":"assistant","content":"yo"})";
    const std::string ask = std::string(fc::kPromptOpening) + " is full.\n\n" + std::string(fc::kNoTools) + std::string(fc::kDirective);
    const std::string off = R"(,"chat_template_kwargs":{"enable_thinking":false})";
    const auto parse = [&](const std::string& last, const std::string& more, ChatCall& call) {
        const auto bad = parse_chat_request(R"({"messages":[)" + chat + R"(,{"role":"user","content":")" +
                                            nlohmann::json(last).dump().substr(1) + "}]" + tools + more + "}", Compacting(), call);
        EXPECT_FALSE(bad) << bad->message;
    };
    ChatCall normal, shared, other;
    parse("next", "", normal);
    parse(ask, off, shared);
    parse("next", off, other);
    const std::string& p = normal.req->prompt;
    const size_t same = p.rfind("next");
    EXPECT_EQ(shared.req->prompt.compare(0, same, p, 0, same), 0);
    EXPECT_EQ(shared.req->compaction, fc::Kind::Shared);
    EXPECT_EQ(other.req->compaction, fc::Kind::None);
    EXPECT_NE(other.req->prompt.find("Reasoning strength: 8."), std::string::npos);   // any other request: as asked
}

TEST(ChatRequest, AToolRequestWithoutAMeasuredFormatNamesTheModel) {
    ChatCall call;
    const auto bad = parse_chat_request(
        R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}]})",
        FakeModel(), call);
    ASSERT_TRUE(bad);
    EXPECT_EQ(bad->status, 400);
    EXPECT_NE(bad->message.find("actual: fake"), std::string::npos) << bad->message;
}

}  // namespace
