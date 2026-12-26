#include "expert_cache_cli.h"

#include "engine/decode_graph_cache.h"
#include "engine/expert_streaming.h"
#include "engine/model.h"
#include "engine/worst_case_reserve.h"
#include "../models/forward_pass_base.h"
#include "../models/model_registry.h"

#include <iostream>

using namespace qinf::engine;

std::string expert_cache_prepare(Model& model, const CliArgs& args) {
    if (!args.expert_cache_set) return "";
    ExpertStreamingRequest req;
    req.gb = args.expert_cache_gb;
    req.ctx_per_slot = args.context_length;
    req.slots = 1;   // the CLI's estimate has always counted one slot; the real total is checked after the reservation
    req.kv_type = stored_kv_type(model.get_metadata().architecture, args.kv_type);
    req.flags.mmap_weights = args.mmap_weights;
    req.flags.speculative = args.speculative;
    req.flags.speculative_mode = args.speculative_mode;
    req.flags.images = !args.image_path.empty() || !args.mmproj_path.empty();
    return expert_streaming_prepare(model, req);
}

std::string expert_cache_after_reserve(Model& model, ForwardPassBase& fp, ggml_backend_sched_t sched,
                                       const CliArgs& args, DecodeGraphCache* cache) {
    if (!model.expert_store()) return "";
    try {
        reserve_worst_case(fp, sched, 1, static_cast<int>(args.context_length));
        // The persistent decode graph runs on its own scheduler: size it now, so its
        // compute buffer is counted before anything is prefilled.
        if (cache) {
            reserve_decode_headroom(fp, cache->scheduler(), 1, static_cast<int>(args.context_length));
            cache->invalidate();
            fp.clear_slot(0);
        }
    } catch (const std::exception& e) {
        return e.what();
    }
    ExpertStreamingTotals totals;
    totals.ctx_per_slot = args.context_length;
    totals.slots = 1;
    totals.kv_type = stored_kv_type(model.get_metadata().architecture, args.kv_type);
    totals.schedulers.push_back(sched);
    if (cache) totals.schedulers.push_back(cache->scheduler());
    return expert_streaming_check_total(model, totals);
}

std::string expert_cache_report(Model& model) {
    std::string line;
    const std::string bad = expert_streaming_report(model, &line);
    if (!line.empty()) std::cout << line << std::endl;
    return bad;
}
