// Unit tests for request_trace::make_trace_line (src/server/request_trace). The
// line's format and hashes are tested with the server's in
// test_inference_server.cpp.

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "../../src/server/request_trace.h"

namespace {

TEST(RequestTraceLine, ARequestThatNeverReachedASlotHasNoPrefill) {
    qinf::InferenceRequest req;
    req.finish_reason = "error";
    req.submitted_at = std::chrono::steady_clock::now();
    const auto t = qinf::request_trace::make_trace_line(req, -1, 0, {}, 0, "rejected", false, {});
    EXPECT_EQ(t.slot, -1);
    EXPECT_EQ(t.where, "rejected");
    EXPECT_EQ(t.prompt, 0u);
    EXPECT_EQ(t.prefill_ms, 0);
    EXPECT_EQ(t.decode_ms, 0);
    EXPECT_TRUE(t.stop_positions.empty());
}

TEST(RequestTraceLine, StopPositionsCoverThePromptOnly) {
    qinf::InferenceRequest req;
    req.submitted_at = std::chrono::steady_clock::now();
    const std::vector<int32_t> tokens{7, 2, 5, 2};
    const auto t = qinf::request_trace::make_trace_line(req, 0, 3, tokens, 1, "deliver", false,
                                                        [](int id) { return id == 2; });
    EXPECT_EQ(t.prompt, 3u);
    EXPECT_EQ(t.generated, 1);
    EXPECT_EQ(t.stop_positions, std::vector<size_t>{1});
}

}  // namespace
