// /health over a real socket (server/health.h): unchanged while the server
// serves and after a clean stop, 503 with the cause once it cannot answer.
#include <atomic>
#include <thread>

#include "gtest/gtest.h"

#include "engine/graph_compute.h"
#include "server/health.h"
#include "server/inference_server.h"

using json = nlohmann::json;

TEST(Health, OkUntilTheServerCannotAnswerThen503WithTheCause) {
    qinf::engine::reset_backend_latch_for_test();
    qinf::InferenceServer::Config c;
    c.max_slots = 1;
    qinf::InferenceServer inference(c);

    httplib::Server http;
    http.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        qinf::server::set_health_reply(res, {{"queue_depth", inference.queue_depth()}},
                                       inference.failure());
    });
    const int port = http.bind_to_any_port("127.0.0.1");
    std::thread server([&] { http.listen_after_bind(); });
    http.wait_until_ready();
    httplib::Client client("127.0.0.1", port);

    const auto expect_ok = [&] {
        const auto res = client.Get("/health");
        ASSERT_TRUE(res);
        EXPECT_EQ(res->status, 200);
        EXPECT_EQ(res->body, R"({"queue_depth":0,"status":"ok"})");
    };
    expect_ok();                                  // before the loop runs
    std::thread loop([&] { inference.run(); });
    expect_ok();
    inference.stop();                             // an ordinary shutdown
    loop.join();
    expect_ok();

    EXPECT_THROW(qinf::engine::require_compute_success(GGML_STATUS_FAILED, "decode_step"),
                 std::runtime_error);
    const auto res = client.Get("/health");
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 503);
    const json body = json::parse(res->body);
    EXPECT_EQ(body["status"], "failed");
    EXPECT_EQ(body["queue_depth"], 0);
    const std::string error = body["error"];
    EXPECT_NE(error.find("the GPU backend failed: decode_step"), std::string::npos) << error;
    EXPECT_NE(error.find("restart the server"), std::string::npos) << error;

    http.stop();
    server.join();
    qinf::engine::reset_backend_latch_for_test();
}
