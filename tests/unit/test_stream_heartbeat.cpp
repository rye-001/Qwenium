// The stream heartbeat (server/stream_heartbeat.h): what it writes, when, and
// what happens to the request when the client has gone. Model-free.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "httplib.h"
#include "inference_server.h"
#include "stream_heartbeat.h"

using qinf::server::StreamPulse;
using ms = std::chrono::milliseconds;
using json = nlohmann::json;

namespace {

json payload_of(const std::string& sse) {
    EXPECT_EQ(sse.rfind("data: ", 0), 0u) << sse;
    EXPECT_EQ(sse.substr(sse.size() - 2), "\n\n") << sse;
    return json::parse(sse.substr(6));
}

// A pulse on a fake clock: a pop that finds nothing takes its whole wait.
struct FakeStream {
    std::chrono::nanoseconds now{0};
    std::vector<long long> beats;   // when, in ms
    std::atomic<bool> cancelled{false};
    bool beat_ok = true;
    bool client = true;
    StreamPulse pulse{ms(15000), [this] { return now; }};

    std::optional<int> next(const StreamPulse::Pop& pop) {
        return pulse.next(
            pop, [this] { return client; },
            [this] {
                beats.push_back(std::chrono::duration_cast<ms>(now).count());
                return beat_ok;
            },
            cancelled);
    }
    // Nothing until `at`, then `token`.
    StreamPulse::Pop token_at(ms at, int token) {
        return [this, at, token](ms wait) -> std::optional<int> {
            if (now + wait >= at) {
                now = std::max<std::chrono::nanoseconds>(now, at);
                return token;
            }
            now += wait;
            return std::nullopt;
        };
    }
};

}  // namespace

TEST(Heartbeat, TheChatChunkCarriesAnEmptyDeltaAndNothingElse) {
    const json c = payload_of(qinf::server::chat_heartbeat("m", 7));
    EXPECT_EQ(c.at("object"), "chat.completion.chunk");
    EXPECT_EQ(c.at("model"), "m");
    EXPECT_EQ(c.at("created"), 7);
    ASSERT_EQ(c.at("choices").size(), 1u);
    EXPECT_EQ(c["choices"][0].at("index"), 0);
    EXPECT_TRUE(c["choices"][0].at("delta").is_object());
    EXPECT_TRUE(c["choices"][0]["delta"].empty());
    EXPECT_TRUE(c["choices"][0].at("finish_reason").is_null());
    EXPECT_FALSE(c.contains("usage"));
}

TEST(Heartbeat, TheCompletionChunkCarriesEmptyText) {
    const json c = payload_of(qinf::server::completion_heartbeat());
    EXPECT_EQ(c.at("object"), "text_completion");
    ASSERT_EQ(c.at("choices").size(), 1u);
    EXPECT_EQ(c["choices"][0].at("text"), "");
    EXPECT_TRUE(c["choices"][0].at("finish_reason").is_null());
    EXPECT_FALSE(c.contains("usage"));
}

TEST(StreamPulse, BeatsEveryIntervalWhileNothingArrives) {
    FakeStream s;
    const auto t = s.next(s.token_at(ms(50000), 42));
    ASSERT_TRUE(t);
    EXPECT_EQ(*t, 42);
    EXPECT_EQ(s.beats, (std::vector<long long>{15000, 30000, 45000}));
    EXPECT_FALSE(s.cancelled);
}

TEST(StreamPulse, AWriteOfTheCallersPostponesTheBeat) {
    FakeStream s;
    ASSERT_TRUE(s.next(s.token_at(ms(14000), 1)));
    s.pulse.wrote();
    ASSERT_TRUE(s.next(s.token_at(ms(28000), 2)));
    EXPECT_TRUE(s.beats.empty());
}

TEST(StreamPulse, TokensThatWriteNothingDoNotSilenceTheBeat) {
    // A tool call held back: a token a second, none of them written.
    FakeStream s;
    for (int i = 1; i <= 40; ++i) ASSERT_TRUE(s.next(s.token_at(ms(1000 * i), i)));
    EXPECT_EQ(s.beats, (std::vector<long long>{15000, 30000}));
}

TEST(StreamPulse, TheQueuesEndIsPassedThrough) {
    FakeStream s;
    const auto t = s.next(s.token_at(ms(10), qinf::TokenQueue::QUEUE_END));
    ASSERT_TRUE(t);
    EXPECT_EQ(*t, qinf::TokenQueue::QUEUE_END);
}

TEST(StreamPulse, AFailedHeartbeatCancelsTheRequest) {
    FakeStream s;
    s.beat_ok = false;
    EXPECT_FALSE(s.next(s.token_at(ms(60000), 1)));
    EXPECT_TRUE(s.cancelled);
    EXPECT_EQ(s.beats, (std::vector<long long>{15000}));
}

TEST(StreamPulse, AClientThatLeftIsNoticedBeforeTheNextBeat) {
    FakeStream s;
    s.client = false;
    EXPECT_FALSE(s.next(s.token_at(ms(60000), 1)));
    EXPECT_TRUE(s.cancelled);
    EXPECT_TRUE(s.beats.empty());
    EXPECT_EQ(s.now, std::chrono::nanoseconds(StreamPulse::kPoll));
}

TEST(TokenQueuePopFor, NothingThenATokenThenTheEnd) {
    qinf::TokenQueue q;
    EXPECT_FALSE(q.pop_for(ms(1)));
    q.push(5);
    q.finish();
    EXPECT_EQ(q.pop_for(ms(1)), std::optional<int>(5));
    EXPECT_EQ(q.pop_for(ms(1)), std::optional<int>(qinf::TokenQueue::QUEUE_END));
}

// Over a real socket: the client reads two heartbeats of a request that never
// produces a token, and leaves.
TEST(StreamPulse, AClientThatDisconnectsCancelsAWaitingRequest) {
    auto req = std::make_shared<qinf::InferenceRequest>();
    req->token_queue = std::make_shared<qinf::TokenQueue>();
    std::atomic<bool> ended{false};
    httplib::Server http;
    http.Get("/s", [&](const httplib::Request&, httplib::Response& res) {
        res.set_chunked_content_provider(
            "text/event-stream",
            [&](size_t, httplib::DataSink& sink) {
                StreamPulse pulse(ms(50));
                const auto next = pulse.next(
                    [&](ms wait) { return req->token_queue->pop_for(wait); },
                    [&] { return sink.is_writable(); },
                    [&] {
                        const std::string s = qinf::server::completion_heartbeat();
                        return sink.write(s.c_str(), s.size());
                    },
                    req->cancelled);
                ended = true;
                return next.has_value();
            });
    });
    const int port = http.bind_to_any_port("127.0.0.1");
    std::thread server([&] { http.listen_after_bind(); });
    http.wait_until_ready();

    std::string got;
    {
        httplib::Client client("127.0.0.1", port);
        client.Get("/s", [&](const char* data, size_t n) {
            got.append(data, n);
            return got.size() < 2 * qinf::server::completion_heartbeat().size();
        });
    }   // the connection closes here
    for (int i = 0; i < 500 && !ended; ++i) std::this_thread::sleep_for(ms(10));
    EXPECT_TRUE(ended);
    EXPECT_TRUE(req->cancelled);
    EXPECT_GE(got.size(), 2 * qinf::server::completion_heartbeat().size());

    req->token_queue->finish();   // releases the provider if the check failed
    http.stop();
    server.join();
}
