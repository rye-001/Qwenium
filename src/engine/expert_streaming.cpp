#include "expert_streaming.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "model.h"

namespace qinf::engine {

std::string expert_streaming_prepare(::Model& model, const ExpertStreamingRequest& req) {
    if (!(req.gb > 0.0))
        return "--expert-cache-gb: expected a number of GB > 0, actual " + std::to_string(req.gb);
    if (!model.has_metal_backend())
        return "--expert-cache-gb: expected a Metal backend (the caches live in GPU memory), actual CPU only";
    try {
        // --speculative mtp (qwen4exp): the head's experts load resident, never as stubs. Decided
        // before discovery, which lists the stubs.
        const ModelMetadata& meta = model.get_metadata();
        ExpertCacheRequest flags = req.flags;
        flags.arch_has_mtp_head = meta.architecture == "qwen4exp" && meta.nextn_predict_layers() >= 1;
        model.set_expert_nextn_resident(flags.drafters_supported && flags.arch_has_mtp_head &&
                                        flags.speculative && flags.speculative_mode == "mtp");
        const ExpertDiscovery d = model.discover_experts();
        flags.model_is_moe = !d.layers.empty();
        if (const std::string r = expert_cache_refusal(flags); !r.empty()) return r;

        const size_t budget = static_cast<size_t>(req.gb * static_cast<double>(kExpertGiB));
        const ExpertPlan plan = plan_expert_memory(d.layers, budget);

        model.set_expert_cache_bytes(budget);   // resident_weight_bytes() now leaves the experts out
        ExpertMemoryInputs in;
        in.weights_bytes = model.resident_weight_bytes();
        in.kv_bytes = estimate_kv_bytes(model.get_metadata(), req.ctx_per_slot, req.kv_type) * req.slots;
        in.expert_bytes = plan.total_bytes();
        in.other_bytes = req.drafter_bytes;
        check_expert_memory(in, query_expert_memory_limits(), "before the weights load");
        std::ostringstream o;
        o << "[expert-cache] " << plan.places << " experts per layer (" << plan.cache_bytes / (1024 * 1024)
          << " MB) + two layer buffers " << plan.layer_buffer_bytes * kExpertLayerBuffers / (1024 * 1024)
          << " MB; weights " << in.weights_bytes / (1024 * 1024) << " MB, KV estimate "
          << in.kv_bytes / (1024 * 1024) << " MB for " << req.slots << " slot(s)";
        if (req.drafter_bytes) o << ", drafter " << req.drafter_bytes / (1024 * 1024) << " MB (estimate)";
        std::cout << o.str() << std::endl;
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

std::string expert_streaming_check_total(::Model& model, const ExpertStreamingTotals& totals) {
    ExpertStore* store = model.expert_store();
    if (!store) return "";
    try {
        // 1. The parts we know: weights buffer, the store, the compute buffers, a KV estimate
        //    (attention layers only: Qwen4's indexer cache and recurrent state are not in it).
        ExpertMemoryInputs in;
        in.weights_bytes = model.weights_buffer_bytes();
        in.kv_bytes = estimate_kv_bytes(model.get_metadata(), totals.ctx_per_slot, totals.kv_type) * totals.slots;
        in.expert_bytes = store->measure_bytes();
        uint64_t host_buffers = 0;   // compute buffers on the CPU backend
        ggml_backend_t be[] = {model.get_backend_metal(), model.get_backend_cpu()};
        for (ggml_backend_sched_t s : totals.schedulers) {
            if (!s) continue;
            for (ggml_backend_t b : be) {
                if (!b) continue;
                const uint64_t sz = ggml_backend_sched_get_buffer_size(s, b);
                if (b == model.get_backend_cpu()) host_buffers += sz;
                else in.other_bytes += sz;
            }
        }
        in.other_bytes += host_buffers + totals.extra_bytes;
        const uint64_t accounted = in.total();
        // 2. What Metal says this process holds (weights, store, KV, recurrent state,
        //    indexer cache, every slot, compute buffers, staging), plus the host-side buffers.
        bool clamped = false;
        const uint64_t metal_plus_host = metal_allocated_bytes(model.get_backend_metal(), &clamped) + host_buffers;
        // 3. What the OS says.
        const uint64_t footprint = process_footprint_bytes();
        in.measured_total = std::max({accounted, metal_plus_host, footprint});

        // What macOS calls available now no longer includes what this process
        // already holds, so add it back: the check is then "the whole process
        // within available-before-us less 6 GB", the same question as before the
        // load, asked of the real total.
        ExpertMemoryLimits lim = query_expert_memory_limits();
        lim.available_bytes += in.measured_total;
        std::cout << "[expert-cache] after reservation: accounted " << accounted / (1024 * 1024) << " MB (weights "
                  << in.weights_bytes / (1024 * 1024) << ", KV estimate " << in.kv_bytes / (1024 * 1024)
                  << ", experts " << in.expert_bytes / (1024 * 1024) << ", compute buffers + other "
                  << in.other_bytes / (1024 * 1024) << "), Metal allocation + host buffers "
                  << metal_plus_host / (1024 * 1024) << " MB" << (clamped ? " (Metal count clamped: a lower bound)" : "")
                  << ", OS footprint " << footprint / (1024 * 1024) << " MB; checked total "
                  << in.measured_total / (1024 * 1024) << " MB" << std::endl;
        check_expert_memory(in, lim, "after the graph reservation");
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

std::string expert_streaming_start_line(::Model& model) {
    ExpertStore* store = model.expert_store();
    if (!store) return "";
    const int il = store->first_layer();
    std::ostringstream o;
    o << "Expert streaming ON (--expert-cache-gb): " << store->cache_places(il) << " of "
      << store->n_experts(il) << " experts per layer cached in GPU memory, " << store->layer_count()
      << " layers, " << store->allocated_bytes() / (1024 * 1024) << " MB for experts (caches + two layer buffers); "
      << model.weights_buffer_bytes() / (1024 * 1024) << " MB of other weights resident.";
    return o.str();
}

std::string expert_streaming_report(::Model& model, std::string* line) {
    ExpertStore* store = model.expert_store();
    if (!store) return "";
    const ExpertStore::Stats& s = store->stats();
    const size_t at_start = store->allocated_bytes();
    const size_t at_end = store->measure_bytes();
    std::ostringstream o;
    o << "[expert-cache] stops " << s.stops << ", ids " << s.ids << ", experts read " << s.misses
      << " (hit rate " << (s.ids ? 100.0 * (1.0 - static_cast<double>(s.misses) / static_cast<double>(s.ids)) : 0.0)
      << "%), whole layers read " << s.layer_loads << ", short-path stops " << s.short_stops << " ("
      << s.short_cached << " experts from the cache, " << s.short_read << " read), signalled stops " << s.signalled_stops
      << " (" << s.spin_stops << " spun), plain stops " << s.plain_stops << ", fill copies " << s.fill_copies
      << ", " << s.bytes_read / (1024 * 1024) << " MB read; expert memory " << at_start << " bytes at start, "
      << at_end << " at end";
    if (line) *line = o.str();
    if (at_start != at_end)
        return "expert store memory: expected " + std::to_string(at_start) + " bytes at the end (as allocated), actual " +
               std::to_string(at_end);
    return "";
}

}  // namespace qinf::engine
