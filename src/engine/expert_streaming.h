#pragma once
// expert_streaming.h — what every front end needs to run --expert-cache-gb:
// the decision before any weights load, the memory check once everything the
// process allocates at start exists, and the one-line report.
//
// Responsibility: the CLI (src/cli/expert_cache_cli.cpp) and the server
//   (src/server/http_server.cpp) both turn the flag into the same three calls;
//   the mechanism stays in engine/expert_store.h. A front end keeps only what is
//   its own: how its flags map to ExpertStreamingRequest, and which schedulers,
//   slots and extra allocations it has.
// Order (docs/plan-expert-streaming.md section 5):
//   1. expert_streaming_prepare()   after load_metadata, before load_tensors:
//      every refusal with its numbers, then Model::set_expert_cache_bytes.
//   2. expert_streaming_check_total()  after the front end has created and
//      reserved EVERYTHING it allocates at start (all slots, every scheduler,
//      the persistent graph's scheduler, copy-speculation staging): the real
//      total against the cap again.
//   3. expert_streaming_report()    at exit.
// Unit test: tests/unit/test_expert_streaming.cpp (the pure parts), and
//   tests/unit/test_expert_store.cpp (refusals and the arithmetic).

#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "expert_store.h"

class Model;

namespace qinf::engine {

struct ExpertStreamingRequest {
    double   gb = 0.0;               // --expert-cache-gb, 2^30 bytes
    uint32_t ctx_per_slot = 0;       // context per slot
    uint32_t slots = 1;              // KV is sized for every slot
    ggml_type kv_type = GGML_TYPE_F32;   // as stored, not as asked for (model_registry.h, stored_kv_type)
    ExpertCacheRequest flags;        // the refusals (model_is_moe is filled in here)
    // Drafters (server): GPU bytes of what they add that the weights and KV above do not
    // count, estimated before the weights load (DFlash2: its file's tensors, K/V, the target's
    // feature rings; MTP head: its two caches and residual ring; compute buffers are only known
    // after the reserve and are counted by expert_streaming_check_total). The NextN experts of the
    // head are weights: counted in resident_weight_bytes when `flags` asks for the MTP head.
    uint64_t drafter_bytes = 0;
};

// Before Model::load_tensors(): refuse (non-empty message, with the numbers) or arm
// the model. Empty = go on.
std::string expert_streaming_prepare(::Model& model, const ExpertStreamingRequest& req);

struct ExpertStreamingTotals {
    uint32_t ctx_per_slot = 0;
    uint32_t slots = 1;
    ggml_type kv_type = GGML_TYPE_F32;   // as stored
    // Every scheduler that was reserved: its compute buffers are counted.
    std::vector<ggml_backend_sched_t> schedulers;
    // GPU memory the front end allocated at start and that no scheduler or model
    // buffer accounts for (counted in `accounted` and in the message; the
    // measured total below is still the larger of the three readings).
    uint64_t extra_bytes = 0;
};
// After the reservations: the largest of the accounted parts, Metal's own
// allocation count plus host-side compute buffers, and the OS footprint is
// checked against the cap. Prints the three readings. Non-empty = over (the
// caller exits). No-op without a store.
std::string expert_streaming_check_total(::Model& model, const ExpertStreamingTotals& totals);

// One line for the log: experts per layer and the memory. "" without a store.
std::string expert_streaming_start_line(::Model& model);

// The store's counters, and the check that its memory is what it allocated at
// start. `*line` gets the counters line. Non-empty return = a violation.
std::string expert_streaming_report(::Model& model, std::string* line);

}  // namespace qinf::engine
