#pragma once
// decode_graph_cache.h — the persistent decode graph (opt-in, --persistent-graph).
//
// Responsibility: build + allocate the single-token decode graph ONCE per
//   {active slots, recipe shape key} and reuse it across steps — on a key hit
//   only refill the typed inputs and recompute, skipping the ~12 ms galloc
//   replan that decode_breakdown localized (docs/note-decode-overhead-probes.md).
//   Delivered 1.32× decode on Qwen 3.6 (20 → 27 tok/s, stable ×3); the
//   standalone probe's ceiling for the same move was 1.28×. This is the payoff
//   of P1 (value-driven set_rows KV write) + P2 (bucketed n_kv) in
//   docs/plan-persistent-decode-graph.md.
// Runs on a DEDICATED ggml_backend_sched so prefill / feed_tokens / MTP graph
//   work on the main scheduler can never invalidate the persistent allocation
//   (same galloc-isolation rule as the MTP head and image-prefill scheds;
//   docs/server-image-multirequest-bug.md).
// The shape key is the RECIPE's (ForwardPassBase::decode_shape_key): bucketed
//   n_kv for Qwen 3.5/3.6/Gemma 3, the exact QSA plan sizes for Qwen4.
// Correctness: Qwen 3.5/3.6/Gemma 3 are token-stable but NOT byte-identical vs
//   the exact-n_kv rebuild path (bucketing re-blocks the reduction — plan §0.1).
//   Qwen4 reuses at exact width and IS bit-identical to the per-step rebuild.
//   Either way the whole path is opt-in.
// NOT for: sparse-head (grammar) steps, or recipes with
//   supports_persistent_decode()==false — those keep the per-step rebuild.
// Unit test: tests/unit/test_decode_graph_cache.cpp

#include <cstdint>
#include <vector>

#include "ggml-backend.h"

#include "../models/decode_shape_key.h"

class Model;
namespace qinf::engine { class ExpertStore; }
class ForwardPassBase;
struct ggml_cgraph;

class DecodeGraphCache {
public:
    // Bucket width for the persistent n_kv (plan §2.2). One allocation stays
    // valid for a whole bucket of positions; re-alloc only at bucket crossings.
    static constexpr uint32_t kBucket = 256;

    // Creates and owns a dedicated scheduler over the model's backends. The
    // caller must set the forward pass to the persistent write mode + bucket
    // before first step() (enable_persistent_decode() does this).
    DecodeGraphCache(Model& model, ForwardPassBase* fp);
    ~DecodeGraphCache();

    DecodeGraphCache(const DecodeGraphCache&) = delete;
    DecodeGraphCache& operator=(const DecodeGraphCache&) = delete;

    // A caller that wants the scheduler sized once for the deepest batched decode
    // (as the main one is) reserves it itself: engine/worst_case_reserve
    // reserve_decode_headroom(fp, cache.scheduler(), ...), then invalidate(). The
    // cache cannot (that module sits above qinf-models; this one below). Without
    // a reserve the scheduler grows its compute buffer as Qwen4's n_pool grows;
    // with only a worst-case reserve it still reallocates on about half the
    // misses, because the plan of a smaller graph can need a few KB more than the
    // worst one's (measured on Qwen4, 2 slots, 8 K: miss alloc 3.0 ms, 1.6 ms with
    // the headroom sweep).

    // One single-token-per-slot decode step. Rebuilds (reset+build+alloc) when
    // the {slots, recipe shape key} changes, any other graph was built on the
    // forward pass since (arena generation), or invalidate() was called; otherwise
    // refills inputs + recomputes on the retained graph. Returns the graph so
    // the caller reads logits via fp->get_output_logits(gf). Does NOT advance
    // the KV position — the caller owns advance_cache, exactly as the rebuild
    // path does.
    ggml_cgraph* step(const std::vector<int32_t>& tokens,
                      const std::vector<uint32_t>& slots,
                      const std::vector<int32_t>& positions);

    // Force the next step() to rebuild. Anything that resets the forward pass's
    // ggml_context (prefill, feed_tokens, a sparse/bridge decode step) leaves
    // the retained graph dangling; step() detects that itself via the arena
    // generation, so this is belt and braces. Cheap (a bool); the rebuild is the
    // normal ~13 ms miss path. Redundant with the arena-generation check (which
    // catches every reset), kept for callers that want it explicit.
    void invalidate() { has_cached_ = false; }

    ggml_backend_sched_t scheduler() const { return sched_; }

    // GPU/host bytes the dedicated scheduler holds for the retained graph's
    // intermediates (summed over its backends) — the memory this feature costs.
    size_t compute_buffer_bytes() const;

    // Diagnostics for the perf/A-B harness.
    uint64_t rebuilds() const { return rebuilds_; }
    uint64_t reuses()   const { return reuses_; }

private:
    ForwardPassBase*     fp_;
    ggml_backend_sched_t sched_ = nullptr;
    bool                 owns_sched_ = false;
    qinf::engine::ExpertStore* store_ = nullptr;   // --expert-cache-gb: the store this scheduler is attached to
    std::vector<ggml_backend_t> backends_;   // the scheduler's backends, for compute_buffer_bytes

    // The retained graph and the key it was built for.
    ggml_cgraph*          gf_ = nullptr;
    bool                  has_cached_ = false;
    std::vector<uint32_t> key_slots_;
    DecodeShapeKey        key_shape_;            // the recipe's key (decode_shape_key)
    uint64_t              built_generation_ = 0; // fp->graph_generation() right after our build

    uint64_t rebuilds_ = 0;
    uint64_t reuses_   = 0;
};

// Put a forward pass into the persistent-decode configuration: value-driven
// set_rows KV write + bucketed n_kv. The inverse (exact/cpy) is the default.
// Fail-loud if the recipe is not persistent-capable — the caller must gate on
// supports_persistent_decode() first; this refuses rather than silently
// producing an unbucketed graph the cache would mis-key.
void enable_persistent_decode(ForwardPassBase* fp);
