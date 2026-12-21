#pragma once
// expert_read_latch.h — "an expert read failed", process-wide.
//
// ggml turns a `false` from the per-node eval callback into SUCCESS, and a
// callback must never throw through ggml. ExpertStore therefore records a failed
// read here and require_compute_success (graph_compute.h) throws it after the
// compute returns, naming file, layer, expected and actual. Like the Metal
// latch (backend_latch.h) it is sticky: the cache may hold a half-written
// expert, so every later compute throws too rather than decoding from it.
//
// No ggml include, so graph_compute.h and its model-free tests can use it.

#include <atomic>
#include <mutex>
#include <optional>
#include <string>

namespace qinf::engine {

struct ExpertReadLatch {
    std::atomic<bool> set{false};
    std::mutex mutex;       // guards cause
    std::string cause;      // the first failure: later ones only repeat it
};

inline ExpertReadLatch& expert_read_latch() {
    static ExpertReadLatch latch;
    return latch;
}

inline void note_expert_read_error(const std::string& cause) {
    ExpertReadLatch& l = expert_read_latch();
    std::lock_guard<std::mutex> lock(l.mutex);
    if (l.set) return;
    l.cause = cause;
    l.set = true;
}

inline std::optional<std::string> expert_read_error() {
    ExpertReadLatch& l = expert_read_latch();
    if (!l.set) return std::nullopt;
    std::lock_guard<std::mutex> lock(l.mutex);
    return l.cause;
}

// Only a test that forced a failure clears it.
inline void reset_expert_read_latch_for_test() {
    ExpertReadLatch& l = expert_read_latch();
    std::lock_guard<std::mutex> lock(l.mutex);
    l.cause.clear();
    l.set = false;
}

}  // namespace qinf::engine
