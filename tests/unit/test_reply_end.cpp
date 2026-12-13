// test_reply_end.cpp — how an ended reply is told to the client. Model-free.
#include <gtest/gtest.h>

#include <string>

#include "server/reply_end.h"

using nlohmann::json;
using qinf::server::completion_stream_tail;
using qinf::server::cut_reply_note;

namespace {

// The JSON of the first SSE event; the second must be [DONE].
json first_event(const std::string& tail) {
    const std::string done = "\n\ndata: [DONE]\n\n";
    EXPECT_EQ(tail.rfind("data: ", 0), 0u) << tail;
    EXPECT_GE(tail.size(), done.size() + 6);
    EXPECT_EQ(tail.substr(tail.size() - done.size()), done) << tail;
    return json::parse(tail.substr(6, tail.size() - done.size() - 6));
}

}  // namespace

TEST(CompletionStreamTail, CarriesTheFinishReasonBeforeDone) {
    const json j = first_event(completion_stream_tail("length", "", 0));
    EXPECT_EQ(j["object"], "text_completion");
    EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
    EXPECT_EQ(j["choices"][0]["text"], "");
    EXPECT_EQ(j["choices"][0]["index"], 0);
}

TEST(CompletionStreamTail, AFailedRequestEndsWithItsNamedError) {
    const json j = first_event(completion_stream_tail("error", "slot 0: compute failed", 503));
    EXPECT_EQ(j["error"]["message"], "slot 0: compute failed");
    EXPECT_EQ(j["error"]["type"], "server_error");
    EXPECT_FALSE(j.contains("choices"));
    EXPECT_EQ(first_event(completion_stream_tail("", "prompt too large", 0))["error"]["type"],
              "invalid_request_error");
}

TEST(CutReplyNote, NamesOnlyACutOffReply) {
    EXPECT_EQ(cut_reply_note("timeout"), " (the reply hit the request timeout)");
    EXPECT_EQ(cut_reply_note("length"), " (the reply hit max_tokens)");
    EXPECT_EQ(cut_reply_note("repetition"), " (the reply was stopped for repeating itself)");
    EXPECT_EQ(cut_reply_note("stop"), "");
}
