#pragma once
// backend_latch.h — "the compute backend is dead", process-wide.
//
// ggml-metal remembers a failed command buffer (ctx->has_error) and returns
// GGML_STATUS_FAILED from every later graph_compute until the backend is
// recreated, which nothing does mid-run. require_compute_success
// (graph_compute.h) records that here; the server reads it for /health.
// Only GGML_STATUS_FAILED sets it: a graph that did not fit
// (GGML_STATUS_ALLOC_FAILED) says nothing about the next one.
//
// No ggml include, so inference_server.h and its model-free tests can use it.

#include <atomic>
#include <mutex>
#include <optional>
#include <string>

namespace qinf::engine {

struct BackendLatch {
    std::atomic<bool> set{false};
    std::mutex mutex;       // guards cause
    std::string cause;      // the first failure: later ones only repeat it
};

inline BackendLatch& backend_latch() {
    static BackendLatch latch;
    return latch;
}

inline void note_backend_latched(const std::string& cause) {
    BackendLatch& l = backend_latch();
    std::lock_guard<std::mutex> lock(l.mutex);
    if (l.set) return;
    l.cause = cause;
    l.set = true;
}

inline std::optional<std::string> backend_latched_cause() {
    BackendLatch& l = backend_latch();
    if (!l.set) return std::nullopt;
    std::lock_guard<std::mutex> lock(l.mutex);
    return l.cause;
}

// The real backend never recovers; only a test that faked a failure does.
inline void reset_backend_latch_for_test() {
    BackendLatch& l = backend_latch();
    std::lock_guard<std::mutex> lock(l.mutex);
    l.cause.clear();
    l.set = false;
}

}  // namespace qinf::engine
