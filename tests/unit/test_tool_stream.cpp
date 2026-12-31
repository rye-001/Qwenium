// test_tool_stream.cpp — server/tool_stream against ToolFormat::parse, model-free
// (docs/plan-streamed-tool-calls.md gate G1).
//
// For every measured template, every fixture case and every assistant turn in
// it, the turn is rendered as the model's reply (what follows the generation
// prompt) and fed to ToolStream in pieces of every size 1…8 bytes. The
// concatenated reasoning / content deltas must equal parse()'s reasoning /
// content exactly, the calls must be parse()'s, and nothing may stream after
// the call opener. Streamed and non-streamed replies then cannot disagree.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../../src/loader/tool_format.h"
#include "../../src/server/tool_stream.h"

namespace fs = std::filesystem;
using qinf::tools::ojson;
using qinf::tools::ParsedReply;
using qinf::tools::ToolCall;
using qinf::tools::ToolCallError;
using qinf::tools::ToolChat;
using qinf::tools::ToolTurn;
using qinf::server::StreamDelta;
using qinf::server::ToolStream;

namespace {

const fs::path kFx = fs::path(QINF_TEST_FIXTURES_DIR) / "chat_tools";

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("open '" + p.string() + "': expected readable, actual: failed");
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

const ojson& cases() {
    static const ojson c = ojson::parse(slurp(kFx / "cases.json"));
    return c;
}

// A case with "only" belongs to the templates it names.
bool applies(const ojson& c, const std::string& sha16) {
    if (!c.contains("only")) return true;
    for (const ojson& h : c["only"]) if (h == sha16) return true;
    return false;
}

// As test_tool_format.cpp: cases.json is already normalised.
ToolChat chat_of(const ojson& c) {
    ToolChat chat;
    chat.tools = cases()["tool_sets"][c["tools"].get<std::string>()];
    chat.declare_tools = c.value("declare_tools", true);
    for (const ojson& m : c["messages"]) {
        ToolTurn t;
        t.role = m["role"].get<std::string>();
        t.content = m.value("content", std::string());
        if (m.contains("reasoning_content")) t.reasoning = m["reasoning_content"].get<std::string>();
        t.tool_call_id = m.value("tool_call_id", std::string());
        if (m.contains("tool_calls"))
            for (const ojson& tc : m["tool_calls"])
                t.tool_calls.push_back(ToolCall{tc["id"].get<std::string>(),
                                                tc["function"]["name"].get<std::string>(),
                                                tc["function"]["arguments"]});
        chat.messages.push_back(std::move(t));
    }
    const ojson kw = c.value("kwargs", ojson::object());
    if (kw.contains("enable_thinking"))   chat.enable_thinking = kw["enable_thinking"].get<bool>();
    if (kw.contains("preserve_thinking")) chat.preserve_thinking = kw["preserve_thinking"].get<bool>();
    if (kw.contains("reasoning_effort"))  chat.reasoning_effort = kw["reasoning_effort"].get<std::string>();
    chat.current_date = kw.value("current_date", std::string("2026-12-29"));   // the captures' date
    return chat;
}

// The assistant turn k as the model would generate it after render(before):
// render(upto) minus the generation prompt (Gemma with thinking off: its empty
// thought block is in the prompt, never re-rendered in history).
bool model_turn(const qinf::tools::ToolFormat& f, const ToolChat& full, size_t k,
                ToolChat& before, std::string& gen) {
    before = full;
    ToolChat upto = full;
    before.messages.resize(k);
    upto.messages.resize(k + 1);
    upto.add_generation_prompt = false;
    std::string P, Q;
    try { P = f.render(before); Q = f.render(upto); } catch (const std::invalid_argument&) { return false; }
    const std::string empty_thought = "<|channel>thought\n<channel|>";
    size_t cut = P.size();
    if (Q.rfind(P, 0) != 0) {
        if (P.size() >= empty_thought.size() &&
            P.compare(P.size() - empty_thought.size(), empty_thought.size(), empty_thought) == 0 &&
            Q.rfind(P.substr(0, P.size() - empty_thought.size()), 0) == 0)
            cut = P.size() - empty_thought.size();
        else
            return false;
    }
    gen = Q.substr(cut);
    return true;
}

}  // namespace

TEST(ToolStream, DeltasEqualTheNonStreamedParseOnEveryMeasuredTemplate) {
    std::map<std::string, int> turns;
    int failures = 0;
    for (const std::string& h : qinf::tools::measured_tool_templates()) {
        const auto* f = qinf::tools::lookup_tool_format(h);
        const std::string opener = f->stream_marks().call_opener;
        for (const ojson& c : cases()["cases"]) {
            if (!applies(c, h)) continue;
            const ToolChat full = chat_of(c);
            for (size_t k = 0; k < full.messages.size(); ++k) {
                if (full.messages[k].role != "assistant") continue;
                ToolChat before;
                std::string gen;
                if (!model_turn(*f, full, k, before, gen)) continue;
                const std::string what = h + "/" + c["name"].get<std::string>() + " k=" + std::to_string(k);
                ParsedReply want;
                bool want_error = false;
                try { want = f->parse(gen, before); } catch (const ToolCallError&) { want_error = true; }
                for (size_t step = 1; step <= 8; ++step) {
                    ToolStream ts(*f, before);
                    std::string reasoning, content;
                    bool streamed_after_opener = false, split_char = false;
                    for (size_t i = 0; i < gen.size(); i += step) {
                        const StreamDelta d = ts.feed(gen.substr(i, step));
                        if ((!d.reasoning.empty() || !d.content.empty()) &&
                            gen.substr(0, i).find(opener) != std::string::npos)
                            streamed_after_opener = true;
                        split_char |= qinf::server::utf8_incomplete_tail(d.reasoning) != 0 ||
                                      qinf::server::utf8_incomplete_tail(d.content) != 0;
                        reasoning += d.reasoning;
                        content += d.content;
                    }
                    EXPECT_FALSE(streamed_after_opener) << what << " step=" << step;
                    EXPECT_FALSE(split_char) << what << " step=" << step << ": a delta ends inside a character";
                    StreamDelta rest;
                    if (want_error) {
                        EXPECT_THROW(ts.finish(gen, rest), ToolCallError) << what;
                        continue;
                    }
                    const ParsedReply got = ts.finish(gen, rest);
                    reasoning += rest.reasoning;
                    content += rest.content;
                    const bool ok = reasoning == want.reasoning && content == want.content &&
                                    got.calls.size() == want.calls.size();
                    EXPECT_EQ(reasoning, want.reasoning) << what << " step=" << step << "\n" << gen;
                    EXPECT_EQ(content, want.content) << what << " step=" << step << "\n" << gen;
                    ASSERT_EQ(got.calls.size(), want.calls.size()) << what;
                    for (size_t i = 0; i < got.calls.size(); ++i) {
                        EXPECT_EQ(got.calls[i].name, want.calls[i].name) << what;
                        EXPECT_EQ(got.calls[i].arguments, want.calls[i].arguments) << what;
                    }
                    if (!ok && ++failures > 20) FAIL() << "stopping after 20 failures";
                }
                ++turns[h];
            }
        }
    }
    for (const std::string& h : qinf::tools::measured_tool_templates()) {
        EXPECT_GE(turns[h], 9) << h << ": too few assistant turns";
        RecordProperty("turns_" + h, turns[h]);
    }
}

// Reasoning that is still open when generation stops (max_tokens inside the
// thought): it all streams as reasoning, nothing as content, no calls.
TEST(ToolStream, AnUnclosedReasoningBlockStreamsAsReasoning) {
    const auto* f = qinf::tools::lookup_tool_format("50383841da44f207");   // Qwen4: prompt opens <think>
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    ToolStream ts(*f, chat);
    std::string r;
    for (const char* piece : {"The user", " wants the", " weather. </th"}) r += ts.feed(piece).reasoning;
    StreamDelta rest;
    const ParsedReply got = ts.finish(ts.text(), rest);
    EXPECT_EQ(r + rest.reasoning, "The user wants the weather. </th");
    EXPECT_TRUE(got.calls.empty());
    EXPECT_EQ(got.content, "");
}

// A request with tools and thinking off (Qwen Code's shared compaction request):
// the reply is content from its first byte, and a call in it still arrives whole.
TEST(ToolStream, AReplyAfterAClosedThinkBlockIsContentAndCalls) {
    const auto* f = qinf::tools::lookup_tool_format("50383841da44f207");   // Qwen4
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    chat.enable_thinking = false;
    chat.reasoning_effort = "off";
    chat.allow_undeclared_calls = true;
    const std::string reply = "<analysis>a</analysis>\n\n<tool_call>\n<function=read_file>\n"
                              "<parameter=path>\n/tmp/x\n</parameter>\n</function>\n</tool_call>";
    ToolStream ts(*f, chat);
    std::string content, reasoning;
    for (size_t i = 0; i < reply.size(); i += 3) {
        const StreamDelta d = ts.feed(reply.substr(i, 3));
        content += d.content;
        reasoning += d.reasoning;
    }
    StreamDelta rest;
    const ParsedReply got = ts.finish(reply, rest);
    EXPECT_EQ(content + rest.content, "<analysis>a</analysis>");
    EXPECT_EQ(reasoning + rest.reasoning, "");
    ASSERT_EQ(got.calls.size(), 1u);
    EXPECT_EQ(got.calls[0].name, "read_file");
}

TEST(ToolStream, Utf8IncompleteTail) {
    using qinf::server::utf8_incomplete_tail;
    const std::string rain = "\xF0\x9F\x8C\xA7";   // U+1F327, 4 bytes
    EXPECT_EQ(utf8_incomplete_tail("ab"), 0u);
    EXPECT_EQ(utf8_incomplete_tail("ab" + rain), 0u);
    EXPECT_EQ(utf8_incomplete_tail("ab" + rain.substr(0, 1)), 1u);
    EXPECT_EQ(utf8_incomplete_tail("ab" + rain.substr(0, 3)), 3u);
    EXPECT_EQ(utf8_incomplete_tail("\xC3"), 1u);                 // first byte of "é"
    EXPECT_EQ(utf8_incomplete_tail("\xC3\xA9"), 0u);
}

// An emoji split over byte tokens never leaves a delta inside it (the crash
// found 2026-12-06: json::dump threw on the partial sequence and the uncaught
// exception on the HTTP thread terminated the server).
TEST(ToolStream, AnEmojiSplitAcrossPiecesStreamsWhole) {
    const auto* f = qinf::tools::lookup_tool_format("50383841da44f207");
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    ToolStream ts(*f, chat);
    const std::string reply = "ok</think>17 C \xF0\x9F\x8C\xA7 rain";
    std::string content;
    for (char b : reply) {
        const StreamDelta d = ts.feed(std::string(1, b));
        EXPECT_EQ(qinf::server::utf8_incomplete_tail(d.content), 0u);
        content += d.content;
    }
    StreamDelta rest;
    ts.finish(reply, rest);
    EXPECT_EQ(content + rest.content, "17 C \xF0\x9F\x8C\xA7 rain");
}

// A value that carries "</parameter>" (and the call opener) reaches the client
// whole, however the pieces cut it, and nothing of the call streams as content.
TEST(ToolStream, AParameterCloserInsideAValueArrivesWhole) {
    const auto* f = qinf::tools::lookup_tool_format("50383841da44f207");
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    const std::string name  = chat.tools[0]["function"]["name"].get<std::string>();
    const std::string key   = chat.tools[0]["function"]["parameters"]["properties"].begin().key();
    const std::string value = "s = \"</parameter>\"; t = \"<tool_call>\";";
    const std::string reply = "Writing.</think><tool_call>\n<function=" + name + ">\n<parameter=" + key + ">\n" +
                              value + "\n</parameter>\n</function>\n</tool_call>";
    for (size_t step = 1; step <= 8; ++step) {
        ToolStream ts(*f, chat);
        std::string content;
        for (size_t i = 0; i < reply.size(); i += step) content += ts.feed(reply.substr(i, step)).content;
        StreamDelta rest;
        const ParsedReply got = ts.finish(reply, rest);
        EXPECT_EQ(content + rest.content, "") << step;
        ASSERT_EQ(got.calls.size(), 1u) << step;
        EXPECT_EQ(got.calls[0].arguments[key].get<std::string>(), value) << step;
    }
}

// An undeclared call under auto streams as one whole call, equal to the
// non-streamed parse; without the flag the stream ends in the same error.
TEST(ToolStream, AnUndeclaredCallPassesThroughStreamedLikeNonStreamed) {
    const auto* f = qinf::tools::lookup_tool_format("50383841da44f207");
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    const std::string reply = "Delegating.</think><tool_call>\n<function=agent>\n<parameter=prompt>\nhi\n"
                              "</parameter>\n</function>\n</tool_call>";
    {
        ToolStream ts(*f, chat);
        for (size_t i = 0; i < reply.size(); i += 3) ts.feed(reply.substr(i, 3));
        StreamDelta rest;
        EXPECT_THROW(ts.finish(reply, rest), qinf::tools::ToolCallError);
    }
    chat.allow_undeclared_calls = true;
    for (size_t step = 1; step <= 8; ++step) {
        ToolStream ts(*f, chat);
        std::string content;
        for (size_t i = 0; i < reply.size(); i += step) content += ts.feed(reply.substr(i, step)).content;
        StreamDelta rest;
        const ParsedReply got = ts.finish(reply, rest);
        const ParsedReply direct = f->parse(reply, chat);
        ASSERT_EQ(got.calls.size(), 1u) << step;
        EXPECT_TRUE(got.calls[0].undeclared) << step;
        EXPECT_EQ(got.calls[0].name, "agent") << step;
        EXPECT_EQ(got.calls[0].arguments.dump(), direct.calls[0].arguments.dump()) << step;
        EXPECT_EQ(content + rest.content, "") << step;   // "Delegating." is reasoning
    }
}

// A doubled name is put right in a streamed reply as in a whole one.
TEST(ToolStream, MuseDoubledToolNameIsPutRight) {
    const auto* f = qinf::tools::lookup_tool_format("ea996e9c9830d740");
    ASSERT_NE(f, nullptr);
    ToolChat chat = chat_of(cases()["cases"][0]);
    chat.allow_undeclared_calls = true;
    const std::string name = chat.tools[0]["function"]["name"].get<std::string>();
    chat.tools[0]["function"]["parameters"] = ojson::object();   // any argument fits
    const std::string reply = " to=self<|message|>Look.<|eom|><|start|>assistant to=" + name + "." + name +
                              "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "." + name +
                              "\">\n<atem:parameter name=\"q\">hi</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    for (size_t step = 1; step <= 8; ++step) {
        ToolStream ts(*f, chat);
        std::string content;
        for (size_t i = 0; i < reply.size(); i += step) content += ts.feed(reply.substr(i, step)).content;
        StreamDelta rest;
        const ParsedReply got = ts.finish(reply, rest);
        ASSERT_EQ(got.calls.size(), 1u) << step;
        EXPECT_EQ(got.calls[0].name, name) << step;
        EXPECT_EQ(got.calls[0].written_name, name + "." + name) << step;
        EXPECT_FALSE(got.calls[0].undeclared) << step;
        EXPECT_EQ(content + rest.content, "") << step;
    }
}

// Muse can think again after it has said something: the later thought streams
// too, and the deltas still add up to the non-streamed reply.
TEST(ToolStream, MuseThinksAgainAfterACommentary) {
    const auto* f = qinf::tools::lookup_tool_format("ea996e9c9830d740");
    ToolChat chat;
    chat.tools = ojson::array();
    chat.declare_tools = false;
    chat.messages.push_back(ToolTurn{"user", "Go."});
    const std::string next = "<|eom|><|start|>assistant";
    const std::string reply = " to=self<|message|>One." + next + " to=commentary<|message|>Working." + next +
                              " to=self<|message|>Two." + next + " to=user<|message|>Done.";
    const ParsedReply want = f->parse(reply, chat);
    EXPECT_EQ(want.reasoning, "One.\n\nTwo.");
    EXPECT_EQ(want.content, "Working.\n\nDone.");
    for (size_t step = 1; step <= 8; ++step) {
        ToolStream ts(*f, chat);
        std::string reasoning, content;
        for (size_t i = 0; i < reply.size(); i += step) {
            const StreamDelta d = ts.feed(reply.substr(i, step));
            reasoning += d.reasoning;
            content += d.content;
        }
        EXPECT_EQ(reasoning, want.reasoning) << "step=" << step << ": before the end already";
        StreamDelta rest;
        ts.finish(reply, rest);
        EXPECT_EQ(reasoning + rest.reasoning, want.reasoning) << "step=" << step;
        EXPECT_EQ(content + rest.content, want.content) << "step=" << step;
    }
}
