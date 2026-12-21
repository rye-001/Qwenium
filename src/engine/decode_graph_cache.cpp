#include "decode_graph_cache.h"
#include "graph_compute.h"

#include <stdexcept>
#include <string>

#include "model.h"
#include "expert_store.h"
#include "../models/forward_pass_base.h"

#include "ggml.h"

void enable_persistent_decode(ForwardPassBase* fp) {
    if (!fp->supports_persistent_decode())
        throw std::runtime_error(
            "enable_persistent_decode: supports_persistent_decode expected "
            "true, actual false — this recipe has no value-driven decode graph "
            "(--persistent-graph requires qwen35/qwen36/qwen4exp/gemma3). Refusing "
            "rather than building a graph the cache would mis-key.");
    fp->set_kv_write_mode(ForwardPassBase::KvWriteMode::SetRows);
    fp->set_decode_kv_bucket(DecodeGraphCache::kBucket);
}

DecodeGraphCache::DecodeGraphCache(Model& model, ForwardPassBase* fp) : fp_(fp) {
    // Dedicated scheduler over the same backends — isolates the persistent
    // decode allocation from main-scheduler graph work (MTP/image-prefill
    // precedent). parallel flag matches Model's own scheduler construction.
    if (model.has_metal_backend()) {
        ggml_backend_t backends[] = {model.get_backend_metal(),
                                     model.get_backend_cpu()};
        backends_ = {backends[0], backends[1]};
        sched_ = ggml_backend_sched_new(backends, nullptr, 2, FP_GRAPH_SIZE,
                                        /*parallel=*/true, /*op_offload=*/false);
    } else {
        ggml_backend_t backends[] = {model.get_backend_cpu()};
        backends_ = {backends[0]};
        sched_ = ggml_backend_sched_new(backends, nullptr, 1, FP_GRAPH_SIZE,
                                        /*parallel=*/false, /*op_offload=*/false);
    }
    if (!sched_)
        throw std::runtime_error(
            "DecodeGraphCache: ggml_backend_sched_new expected a scheduler, "
            "got null");
    owns_sched_ = true;
    // Expert streaming (--expert-cache-gb): this scheduler runs MoE graphs too, so
    // it must stop at every moe_slot node like the main one.
    if (qinf::engine::ExpertStore* store = model.expert_store()) { store->attach(sched_); store_ = store; }
}

DecodeGraphCache::~DecodeGraphCache() {
    if (store_ && sched_) store_->detach(sched_);
    if (owns_sched_ && sched_) ggml_backend_sched_free(sched_);
}

size_t DecodeGraphCache::compute_buffer_bytes() const {
    size_t total = 0;
    for (ggml_backend_t b : backends_) total += ggml_backend_sched_get_buffer_size(sched_, b);
    return total;
}

ggml_cgraph* DecodeGraphCache::step(const std::vector<int32_t>& tokens,
                                    const std::vector<uint32_t>& slots,
                                    const std::vector<int32_t>& positions) {
    // The recipe says what changes its graph's shape (bucketed n_kv for
    // Qwen 3.5/3.6/Gemma 3, the QSA plan sizes for Qwen4). The cache only
    // compares it; a mis-key is caught by verify_decode_graph_shape below.
    const DecodeShapeKey key = fp_->decode_shape_key(slots, positions);

    // A hit also needs the arena untouched since our build: any other graph
    // built on the forward pass (prefill, feed_tokens, a sparse decode step)
    // resets it and leaves gf_ dangling. This makes invalidation automatic for
    // callers that never call invalidate() (the server).
    const bool key_hit = has_cached_ &&
                         key_slots_ == slots &&
                         key_shape_ == key &&
                         built_generation_ == fp_->graph_generation();

    if (!key_hit) {
        // MISS: reset + build + alloc on the dedicated scheduler (~13 ms).
        ggml_backend_sched_reset(sched_);
        gf_ = fp_->build_decoding_graph(tokens, slots, positions);
        built_generation_ = fp_->graph_generation();
        has_cached_       = false;   // not trusted until alloc + verify pass
        if (!ggml_backend_sched_alloc_graph(sched_, gf_))
            throw std::runtime_error(
                "DecodeGraphCache::step: ggml_backend_sched_alloc_graph "
                "expected success, got failure (persistent decode graph, "
                "shape key " + key.describe() + ")");
        fp_->verify_decode_graph_shape(gf_, key);
        key_slots_  = slots;
        key_shape_  = key;
        has_cached_ = true;
        ++rebuilds_;
    } else {
        // Fail-loud on every hit: the retained graph must still have the shapes
        // the key promises (never re-key silently).
        fp_->verify_decode_graph_shape(gf_, key);
        ++reuses_;
    }

    // HIT and MISS both end the same way: refill typed inputs + recompute. On a
    // hit this is the ONLY work — no reset, no build, no alloc.
    fp_->set_decode_inputs(gf_, tokens, slots, positions);
    qinf::engine::require_compute_success(
        ggml_backend_sched_graph_compute(sched_, gf_), "decode_graph_cache");
    return gf_;
}
