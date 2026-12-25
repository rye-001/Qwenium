#include "expert_store.h"

#include "expert_read_latch.h"
#include "model.h"

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <stdexcept>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

#include <sys/stat.h>
#include <unistd.h>

namespace qinf::engine {

namespace {

size_t align_up(size_t n) { return (n + kExpertAlign - 1) / kExpertAlign * kExpertAlign; }
uint64_t page_down(uint64_t n) { return n / kExpertPage * kExpertPage; }
uint64_t page_up(uint64_t n) { return (n + kExpertPage - 1) / kExpertPage * kExpertPage; }

std::string gib(double bytes) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f GB", bytes / static_cast<double>(kExpertGiB));
    return buf;
}

// Bytes per job when a whole tensor is read: small enough to spread over the
// threads, large enough that a job is mostly read.
constexpr size_t kChunkBytes = size_t(8) << 20;

}  // namespace

const char* expert_stop_mode_name(ExpertStopMode m) {
    switch (m) {
        case ExpertStopMode::Plain:  return "plain";
        case ExpertStopMode::Signal: return "signal";
        case ExpertStopMode::Sleep:  return "sleep";
        case ExpertStopMode::Spin:   return "spin";
    }
    return "unknown";
}

// ── discovery ────────────────────────────────────────────────────────────────

ExpertDiscovery discover_expert_tensors(const ModelMetadata& meta, bool nextn_resident) {
    static const std::regex re(R"(^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$)");
    const uint32_t nextn = meta.nextn_predict_layers();
    if (nextn >= meta.block_count && meta.block_count != 0)
        throw std::runtime_error("discover_expert_tensors: field 'nextn_predict_layers' expected < block_count (" +
                                 std::to_string(meta.block_count) + "), actual " + std::to_string(nextn));
    const int n_main = static_cast<int>(meta.block_count - nextn);

    ExpertDiscovery d;
    std::unordered_map<int, ExpertLayerInfo> by_layer;
    for (const auto& [name, tm] : meta.tensor_inventory) {
        std::smatch m;
        if (!std::regex_match(name, m, re)) continue;
        const int il = std::stoi(m[1].str());
        if (il >= n_main) {           // an MTP block's: never served; a stub unless the head runs
            if (!nextn_resident) d.stub_names.push_back(name);
            continue;
        }
        d.stub_names.push_back(name);
        if (tm.shape.size() != 3)
            throw std::runtime_error("discover_expert_tensors: tensor '" + name +
                                     "' expected 3 dimensions [in, out, n_experts], actual " +
                                     std::to_string(tm.shape.size()));
        ExpertTensorInfo t;
        t.name = name;
        t.type = tm.type;
        t.ne0 = static_cast<int64_t>(tm.shape[0]);
        t.ne1 = static_cast<int64_t>(tm.shape[1]);
        t.n_experts = static_cast<int64_t>(tm.shape[2]);
        t.expert_bytes = ggml_row_size(tm.type, t.ne0) * static_cast<size_t>(t.ne1);
        ExpertLayerInfo& L = by_layer[il];
        L.il = il;
        if (L.n_experts != 0 && L.n_experts != t.n_experts)
            throw std::runtime_error("discover_expert_tensors: layer " + std::to_string(il) +
                                     " expected one expert count for all its tensors, actual " +
                                     std::to_string(L.n_experts) + " and " + std::to_string(t.n_experts));
        L.n_experts = t.n_experts;
        L.tensors.push_back(std::move(t));
    }
    std::sort(d.stub_names.begin(), d.stub_names.end());
    for (auto& [il, L] : by_layer) {
        std::sort(L.tensors.begin(), L.tensors.end(),
                  [](const ExpertTensorInfo& a, const ExpertTensorInfo& b) { return a.name < b.name; });
        d.layers.push_back(std::move(L));
    }
    std::sort(d.layers.begin(), d.layers.end(),
              [](const ExpertLayerInfo& a, const ExpertLayerInfo& b) { return a.il < b.il; });
    return d;
}

// ── plan ─────────────────────────────────────────────────────────────────────

size_t expert_cache_bytes(const std::vector<ExpertLayerInfo>& layers, int places) {
    size_t total = 0;
    for (const ExpertLayerInfo& L : layers) {
        const size_t p = static_cast<size_t>(std::min<int64_t>(places, L.n_experts));
        size_t layer = 0;
        for (const ExpertTensorInfo& t : L.tensors) layer += align_up(t.expert_bytes * p);
        total += layer;
    }
    return total;
}

std::vector<ExpertTensorPlace> expert_layer_places(const ExpertLayerInfo& L) {
    std::vector<ExpertTensorPlace> out;
    size_t at = 0;
    for (const ExpertTensorInfo& t : L.tensors) {
        ExpertTensorPlace p;
        p.read_start = page_down(t.file_offset);
        p.read_bytes = static_cast<size_t>(page_up(t.file_offset + t.total_bytes()) - p.read_start);
        p.buf_offset = at;
        p.data_offset = at + static_cast<size_t>(t.file_offset - p.read_start);
        at += p.read_bytes;
        out.push_back(p);
    }
    return out;
}

size_t expert_layer_buffer_bytes(const std::vector<ExpertLayerInfo>& layers) {
    size_t best = 0;
    for (const ExpertLayerInfo& L : layers) {
        const std::vector<ExpertTensorPlace> p = expert_layer_places(L);
        if (!p.empty()) best = std::max(best, p.back().buf_offset + p.back().read_bytes);
    }
    return best + kExpertPage;   // the allocator's base may not be page aligned: room to shift to one
}

ExpertPlan plan_expert_memory(const std::vector<ExpertLayerInfo>& layers, size_t budget_bytes) {
    if (layers.empty())
        throw std::runtime_error("plan_expert_memory: parameter 'layers' expected at least one MoE layer, actual none");
    int64_t max_experts = 0, min_experts = INT64_MAX;
    for (const auto& L : layers) {
        max_experts = std::max(max_experts, L.n_experts);
        min_experts = std::min(min_experts, L.n_experts);
    }
    // The plan's floor is 16 experts a layer (a layer with fewer experts than
    // that is held whole).
    const int floor_places = static_cast<int>(std::min<int64_t>(kMinCachePlaces, min_experts));
    const size_t layer_buf = expert_layer_buffer_bytes(layers);
    const size_t bufs = kExpertLayerBuffers * layer_buf;
    const size_t floor_bytes = bufs + expert_cache_bytes(layers, floor_places);
    if (budget_bytes < floor_bytes)
        throw std::runtime_error(
            "--expert-cache-gb: expected at least " + gib(static_cast<double>(floor_bytes)) +
            " (the " + std::to_string(kExpertLayerBuffers) + " whole-layer buffers " + gib(static_cast<double>(bufs)) +
            " plus " + std::to_string(floor_places) + " experts for each of " + std::to_string(layers.size()) +
            " layers " + gib(static_cast<double>(floor_bytes - bufs)) + "), actual " +
            gib(static_cast<double>(budget_bytes)));
    ExpertPlan plan;
    plan.layer_buffer_bytes = layer_buf;
    for (int places = static_cast<int>(max_experts); places >= floor_places; --places) {
        const size_t cache = expert_cache_bytes(layers, places);
        if (bufs + cache <= budget_bytes) {
            plan.places = places;
            plan.cache_bytes = cache;
            return plan;
        }
    }
    throw std::runtime_error("plan_expert_memory: unreachable (floor fits but no places count does)");
}

size_t expert_budget_for_places(const std::vector<ExpertLayerInfo>& layers, int places) {
    const size_t b = kExpertLayerBuffers * expert_layer_buffer_bytes(layers) + expert_cache_bytes(layers, places);
    return (b + 1023) / 1024 * 1024;
}

// ── limits ───────────────────────────────────────────────────────────────────

void check_expert_memory(const ExpertMemoryInputs& in, const ExpertMemoryLimits& lim, const char* when) {
    const uint64_t total = in.total();
    const uint64_t cap = static_cast<uint64_t>(static_cast<double>(lim.ram_bytes) * lim.ram_cap_fraction);
    const std::string parts =
        "weights " + gib(static_cast<double>(in.weights_bytes)) + " + KV " + gib(static_cast<double>(in.kv_bytes)) +
        " + state " + gib(static_cast<double>(in.state_bytes)) + " + experts " + gib(static_cast<double>(in.expert_bytes)) +
        (in.other_bytes ? " + other " + gib(static_cast<double>(in.other_bytes)) : std::string()) + " = " +
        gib(static_cast<double>(total));
    if (total > cap)
        throw std::runtime_error(
            std::string("memory limit (") + when + "): expected the process within " +
            std::to_string(static_cast<int>(lim.ram_cap_fraction * 100)) + "% of RAM (" + gib(static_cast<double>(cap)) +
            " of " + gib(static_cast<double>(lim.ram_bytes)) + "), actual " + parts +
            ". Lower --expert-cache-gb, the context size (--ctx-size; --ctx and --slots on the server) or the KV type; there is no flag to raise the limit.");
    const uint64_t avail = lim.available_bytes > lim.available_margin_bytes
                               ? lim.available_bytes - lim.available_margin_bytes : 0;
    if (total > avail)
        throw std::runtime_error(
            std::string("memory limit (") + when + "): expected the process within available memory less " +
            gib(static_cast<double>(lim.available_margin_bytes)) + " (" + gib(static_cast<double>(avail)) +
            " of " + gib(static_cast<double>(lim.available_bytes)) + " available), actual " + parts +
            ". Close other programs or lower --expert-cache-gb.");
}

uint64_t expert_available_from_pages(uint64_t free_pages, uint64_t purgeable_pages,
                                     uint64_t file_backed_pages, uint64_t page_bytes, uint64_t ram_bytes) {
    return std::min<uint64_t>(ram_bytes, (free_pages + purgeable_pages + file_backed_pages) * page_bytes);
}

uint64_t metal_allocated_bytes(ggml_backend_t metal, bool* clamped) {
    if (clamped) *clamped = false;
    if (!metal) return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(metal);
    if (!dev) return 0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if (total_b == 0) return 0;
    if (free_b == 0 && clamped) *clamped = true;
    return static_cast<uint64_t>(total_b - free_b);
}

ExpertMemoryLimits query_expert_memory_limits() {
    ExpertMemoryLimits lim;
#ifdef __APPLE__
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) != 0 || mem == 0)
        throw std::runtime_error("query_expert_memory_limits: sysctl hw.memsize expected a size, actual failure");
    lim.ram_bytes = mem;
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS)
        throw std::runtime_error("query_expert_memory_limits: host_statistics64 expected KERN_SUCCESS, actual failure");
    const uint64_t page = static_cast<uint64_t>(vm_page_size);
    lim.available_bytes = expert_available_from_pages(vm.free_count, vm.purgeable_count, vm.external_page_count,
                                                      page, mem);
    lim.wired_bytes = static_cast<uint64_t>(vm.wire_count) * page;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE), avail = sysconf(_SC_AVPHYS_PAGES);
    lim.ram_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz);
    lim.available_bytes = static_cast<uint64_t>(avail) * static_cast<uint64_t>(psz);
#endif
    return lim;
}

uint64_t process_footprint_bytes() {
#ifdef __APPLE__
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 0;
    return static_cast<uint64_t>(info.phys_footprint);
#else
    return 0;
#endif
}

uint64_t estimate_kv_bytes(const ModelMetadata& meta, uint32_t ctx, ggml_type kv_type) {
    const uint32_t nextn = meta.nextn_predict_layers();
    const uint32_t n_main = meta.block_count > nextn ? meta.block_count - nextn : meta.block_count;
    const uint32_t interval = meta.raw_kv.get_uint32_opt(meta.architecture + ".full_attention_interval").value_or(0);
    const uint32_t n_attn = interval > 0 ? n_main / interval : n_main;
    const size_t per_elem_x_blck = ggml_type_size(kv_type);
    const uint64_t elems = static_cast<uint64_t>(ctx) * meta.attention_head_count_kv *
                           (static_cast<uint64_t>(meta.attention_key_length) + meta.attention_value_length);
    return static_cast<uint64_t>(n_attn) * (elems / static_cast<uint64_t>(ggml_blck_size(kv_type))) * per_elem_x_blck;
}

std::string expert_cache_refusal(const ExpertCacheRequest& req) {
    if (!req.model_is_moe)
        return "--expert-cache-gb: expected a MoE model (expert weight tensors in the GGUF), actual a dense model";
    if (req.mmap_weights)
        return "--expert-cache-gb: expected no --mmap-weights (the mapped weights buffer would hold the experts "
               "the cache exists to keep out of memory), actual both given";
    if (req.speculative && (req.speculative_mode == "mtp" || req.speculative_mode == "dflash") &&
        !req.drafters_supported)
        return "--expert-cache-gb: expected no --speculative " + req.speculative_mode +
               " in this front end (only the server runs drafters with an expert cache), actual both given";
    if (req.speculative && req.speculative_mode == "mtp" && !req.arch_has_mtp_head)
        return "--expert-cache-gb: expected --speculative mtp on a qwen4exp model (the only recipe whose MTP head "
               "runs with an expert cache), actual another model";
    if (req.draft_model && !req.drafters_supported)
        return "--expert-cache-gb: expected no DFlash2 drafter in this front end (only the server runs it with an "
               "expert cache), actual one given";
    if (req.images)
        return "--expert-cache-gb: expected no --image / --mmproj (images are not supported with an expert cache), actual given";
    return "";
}

// ── the store ────────────────────────────────────────────────────────────────

ExpertStore::ExpertStore(ggml_backend_t backend, std::vector<ExpertLayerInfo> layers, const ExpertPlan& plan,
                         int read_threads, int copy_threads)
    : backend_(backend), pool_(read_threads), copy_pool_(copy_threads) {
    if (!backend_)
        throw std::runtime_error("ExpertStore: parameter 'backend' expected a backend, actual null");
    if (layers.empty())
        throw std::runtime_error("ExpertStore: parameter 'layers' expected at least one MoE layer, actual none");
    if (plan.places < 1)
        throw std::runtime_error("ExpertStore: parameter 'plan.places' expected >= 1, actual " + std::to_string(plan.places));

    size_t n_tensors = 0;
    for (const auto& L : layers) n_tensors += L.tensors.size();
    ggml_init_params ip{};
    ip.mem_size = (2 * n_tensors + 8) * ggml_tensor_overhead() + 4096;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ctx_ = ggml_init(ip);
    if (!ctx_) throw std::runtime_error("ExpertStore: ggml_init expected a context, actual null");

    auto cleanup = [this] {
        for (LayerBank& L : layers_) if (L.cache_buf) ggml_backend_buffer_free(L.cache_buf);
        for (ggml_backend_buffer_t b : layer_buf_) if (b) ggml_backend_buffer_free(b);
        for (int fd : fds_) ::close(fd);
        ggml_free(ctx_);
    };
    try {
        // Files: one descriptor per distinct shard.
        for (const auto& L : layers)
            for (const auto& t : L.tensors)
                if (std::find(files_.begin(), files_.end(), t.file) == files_.end()) files_.push_back(t.file);
        for (const std::string& f : files_) {
            fds_.push_back(open_uncached(f));
            struct stat st{};
            if (::fstat(fds_.back(), &st) != 0)
                throw std::runtime_error("ExpertStore: file '" + f + "' expected a size, actual fstat() failed: " + std::strerror(errno));
            file_sizes_.push_back(static_cast<uint64_t>(st.st_size));
        }

        layers_.resize(layers.size());
        size_t layer_buf_need = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            LayerBank& B = layers_[li];
            B.info = std::move(layers[li]);
            const ExpertLayerInfo& L = B.info;
            if (layer_index_.count(L.il))
                throw std::runtime_error("ExpertStore: layer " + std::to_string(L.il) + " expected once, actual twice");
            layer_index_[L.il] = li;
            B.index = li;
            B.place = expert_layer_places(L);
            B.places = static_cast<int>(std::min<int64_t>(plan.places, L.n_experts));
            B.lru = std::make_unique<ExpertLru>(static_cast<int32_t>(L.n_experts), B.places);
            size_t cache_need = 0;
            for (size_t ti = 0; ti < L.tensors.size(); ++ti) {
                const ExpertTensorInfo& t = L.tensors[ti];
                if (t.n_experts != L.n_experts)
                    throw std::runtime_error("ExpertStore: tensor '" + t.name + "' expected " + std::to_string(L.n_experts) +
                                             " experts like its layer, actual " + std::to_string(t.n_experts));
                B.fd_of.push_back(static_cast<int>(std::find(files_.begin(), files_.end(), t.file) - files_.begin()));
                ggml_tensor* c = ggml_new_tensor_3d(ctx_, t.type, t.ne0, t.ne1, B.places);
                ggml_set_name(c, ("expert_cache." + t.name).c_str());
                ggml_tensor* w = ggml_new_tensor_3d(ctx_, t.type, t.ne0, t.ne1, t.n_experts);
                ggml_set_name(w, ("expert_layer." + t.name).c_str());
                if (ggml_nbytes(c) != t.expert_bytes * static_cast<size_t>(B.places) ||
                    ggml_nbytes(w) != t.total_bytes())
                    throw std::runtime_error("ExpertStore: tensor '" + t.name + "' expected " +
                                             std::to_string(t.expert_bytes) + " bytes per expert, actual " +
                                             std::to_string(ggml_nbytes(c) / static_cast<size_t>(B.places)));
                B.cache.push_back(c);
                B.whole.push_back(w);
                cache_need += align_up(ggml_nbytes(c));
                if (t.file_offset % ggml_backend_get_alignment(backend_) != 0)
                    throw std::runtime_error("ExpertStore: tensor '" + t.name + "' expected a file offset that is a multiple of the backend's tensor alignment (" +
                                             std::to_string(ggml_backend_get_alignment(backend_)) + "), actual " + std::to_string(t.file_offset));
                // The page-aligned read, cut at the end of the file (a tensor that runs past it
                // is NOT cut: its read then fails with the named end-of-file error).
                const ExpertTensorPlace& pl = B.place[ti];
                const uint64_t fsize = file_sizes_[static_cast<size_t>(B.fd_of.back())];
                B.read_bytes.push_back(t.file_offset + t.total_bytes() <= fsize
                                           ? std::min<size_t>(pl.read_bytes, static_cast<size_t>(fsize - pl.read_start))
                                           : pl.read_bytes);
                if (t.stub) stub_index_[t.stub] = {li, ti};
            }
            layer_buf_need = std::max(layer_buf_need, B.place.back().buf_offset + B.place.back().read_bytes + kExpertPage);
            B.cache_buf = ggml_backend_alloc_buffer(backend_, cache_need);
            if (!B.cache_buf)
                throw std::runtime_error("ExpertStore: layer " + std::to_string(L.il) + " cache expected " +
                                         std::to_string(cache_need) + " bytes of backend memory, actual allocation failed");
            char* base = static_cast<char*>(ggml_backend_buffer_get_base(B.cache_buf));
            size_t off = 0;
            for (ggml_tensor* c : B.cache) {
                ggml_backend_tensor_alloc(B.cache_buf, c, base + off);
                off += align_up(ggml_nbytes(c));
            }
            allocated_bytes_ += ggml_backend_buffer_get_size(B.cache_buf);
        }
        for (int b = 0; b < kExpertLayerBuffers; ++b) {
            layer_buf_[b] = ggml_backend_alloc_buffer(backend_, layer_buf_need);
            if (!layer_buf_[b])
                throw std::runtime_error("ExpertStore: layer buffer " + std::to_string(b) + " expected " + std::to_string(layer_buf_need) +
                                         " bytes of backend memory, actual allocation failed");
            allocated_bytes_ += ggml_backend_buffer_get_size(layer_buf_[b]);
            // Tensors are placed from the first page boundary of the buffer.
            char* base = static_cast<char*>(ggml_backend_buffer_get_base(layer_buf_[b]));
            const size_t shift = (kExpertPage - reinterpret_cast<uintptr_t>(base) % kExpertPage) % kExpertPage;
            layer_base_[b] = base + shift;
        }
        for (LayerBank& B : layers_) {
            const size_t b = B.index % kExpertLayerBuffers;   // fixed at construction: the graph is built against it
            for (size_t ti = 0; ti < B.whole.size(); ++ti)
                ggml_backend_tensor_alloc(layer_buf_[b], B.whole[ti], layer_base_[b] + B.place[ti].data_offset);
        }
        if (allocated_bytes_ > plan.total_bytes())
            throw std::runtime_error("ExpertStore: allocation expected within the plan (" + std::to_string(plan.total_bytes()) +
                                     " bytes), actual " + std::to_string(allocated_bytes_));
        announced_.assign(layers_.size(), 0);
        served_.reset(new std::atomic<uint32_t>[layers_.size()]);
        for (size_t i = 0; i < layers_.size(); ++i) served_[i].store(0);
        // A Metal backend serves the cache path through the node hook; any other backend keeps the plain stop.
        set_stop_mode(ExpertStopMode::Signal);
    } catch (...) {
        cleanup();
        throw;
    }
}

ExpertStore::~ExpertStore() {
    // Unhook first: it waits for the service thread, which may still be inside serve(), and no hook
    // may outlive the buffers it writes into.
    remove_hook();
    settle();   // a read-ahead of an abandoned pass must not write into freed memory
    for (LayerBank& L : layers_) if (L.cache_buf) ggml_backend_buffer_free(L.cache_buf);
    for (ggml_backend_buffer_t b : layer_buf_) if (b) ggml_backend_buffer_free(b);
    for (int fd : fds_) ::close(fd);
    if (ctx_) ggml_free(ctx_);
}

size_t ExpertStore::measure_bytes() const {
    size_t total = 0;
    for (ggml_backend_buffer_t b : layer_buf_) total += b ? ggml_backend_buffer_get_size(b) : 0;
    for (const LayerBank& L : layers_) total += ggml_backend_buffer_get_size(L.cache_buf);
    return total;
}

int ExpertStore::cache_places(int il) const {
    const auto it = layer_index_.find(il);
    if (it == layer_index_.end())
        throw std::runtime_error("ExpertStore::cache_places: layer " + std::to_string(il) + " expected served, actual not served");
    return layers_[it->second].places;
}

bool ExpertStore::uses_cache(int il, int64_t n_ids) const { return n_ids <= cache_places(il); }

ggml_tensor* ExpertStore::operand(int il, const ggml_tensor* w, int64_t n_ids) const {
    const auto it = stub_index_.find(w);
    if (it == stub_index_.end())
        throw std::runtime_error("ExpertStore::operand: layer " + std::to_string(il) + " tensor '" +
                                 std::string(w ? w->name : "(null)") + "' expected one of the layer's expert tensors, actual unknown");
    const LayerBank& B = layers_[it->second.first];
    if (B.info.il != il)
        throw std::runtime_error("ExpertStore::operand: tensor '" + std::string(w->name) + "' expected in layer " +
                                 std::to_string(il) + ", actual layer " + std::to_string(B.info.il));
    return uses_cache(il, n_ids) ? B.cache[it->second.second] : B.whole[it->second.second];
}

const std::vector<ggml_tensor*>& ExpertStore::cache_tensors(int il) const {
    return layers_.at(layer_index_.at(il)).cache;
}
const std::vector<ggml_tensor*>& ExpertStore::layer_buffer_tensors(int il) const {
    return layers_.at(layer_index_.at(il)).whole;
}

void ExpertStore::attach(ggml_backend_sched_t sched) {
    if (!sched) throw std::runtime_error("ExpertStore::attach: parameter 'sched' expected a scheduler, actual null");
    ggml_backend_sched_set_eval_callback(sched, &ExpertStore::eval_callback, this);
    if (!is_attached(sched)) attached_.push_back(sched);
}

void ExpertStore::detach(ggml_backend_sched_t sched) {
    attached_.erase(std::remove(attached_.begin(), attached_.end(), sched), attached_.end());
}

bool ExpertStore::is_attached(ggml_backend_sched_t sched) const {
    return std::find(attached_.begin(), attached_.end(), sched) != attached_.end();
}

bool ExpertStore::eval_callback(ggml_tensor* t, bool ask, void* user_data) {
    // Called for every node: keep the question cheap.
    if (ask) {
        if (t->name[0] != 'm' || std::strncmp(t->name, "moe_slot.", 9) != 0) return false;
        ExpertStore* self = static_cast<ExpertStore*>(user_data);
        if (!self || !self->hooked_ || !self->hook_serves(t)) return true;   // a plain stop
        // The hook serves it: no split here. Remember that it must be, and check the last pass did.
        const auto it = self->layer_index_.find(std::atoi(t->name + 9));
        const size_t i = it->second;   // hook_serves found it
        if (!expert_read_error() && self->served_[i].load() != self->announced_[i])
            note_expert_read_error("expert_store: layer " + std::to_string(self->layers_[i].info.il) + ": slot '" + std::string(t->name) +
                                   "' expected served by the node hook once in the last pass, actual announced " +
                                   std::to_string(self->announced_[i]) + " times and served " + std::to_string(self->served_[i].load()) +
                                   " (the node ran on a backend without the hook?)");
        ++self->announced_[i];
        return false;
    }
    // Never false: ggml would read it as "done, success" and carry on with the
    // rest of the graph anyway. A failure is latched and the ids made safe.
    ExpertStore* self = static_cast<ExpertStore*>(user_data);
    const bool r = self->serve(t);
    ++self->stats_.plain_stops;
    if (self->after_serve_) self->after_serve_(t);
    return r;
}

// ── the node hook (stage 5) ──────────────────────────────────────────────────

bool ExpertStore::hook_serves(const ggml_tensor* t) const {
    if (!hooked_) return false;
    if (t->view_src) return false;   // a view inherits its source's name; the node is the source
    if (t->name[0] != 'm' || std::strncmp(t->name, "moe_slot.", 9) != 0) return false;
    // Runs on the hooked backend iff its output sits in that backend's buffer type (the scheduler
    // allocates a node's output on the backend it assigns the node to).
    if (!t->buffer || ggml_backend_buffer_get_type(t->buffer) != ggml_backend_get_default_buffer_type(backend_)) return false;
    const auto it = layer_index_.find(std::atoi(t->name + 9));
    if (it == layer_index_.end()) return false;   // the plain stop reports the unknown layer by name
    return uses_cache(layers_[it->second].info.il, static_cast<int64_t>(ggml_nelements(t)));
}

bool ExpertStore::hook_match(const ggml_tensor* t, void* user_data) {
    // Once per node of every graph the backend computes while the hook is registered.
    if (t->name[0] != 'm') return false;
    return static_cast<const ExpertStore*>(user_data)->hook_serves(t);
}

void ExpertStore::hook_run(ggml_tensor* t, void* user_data) {
    // On the backend's service thread. Nothing may throw into the Objective-C caller.
    ExpertStore* self = static_cast<ExpertStore*>(user_data);
    try {
        self->serve(t);
        ++self->stats_.signalled_stops;
        if (self->last_wait_was_spin_) ++self->stats_.spin_stops;
        if (self->after_serve_) self->after_serve_(t);
    } catch (const std::exception& e) {
        note_expert_read_error(std::string("expert_store: slot 'node hook' expected serve() not to throw, actual: ") + e.what());
    } catch (...) {
        note_expert_read_error("expert_store: slot 'node hook' expected serve() not to throw, actual: unknown exception");
    }
    const auto it = self->layer_index_.find(std::atoi(t->name + 9));
    if (it != self->layer_index_.end()) self->served_[it->second].fetch_add(1);
}

bool ExpertStore::hook_spin(void* user_data) {
    ExpertStore* self = static_cast<ExpertStore*>(user_data);
    switch (self->mode_) {
        case ExpertStopMode::Spin:  self->last_wait_was_spin_ = true; break;
        case ExpertStopMode::Sleep: self->last_wait_was_spin_ = false; break;
        default:                    self->last_wait_was_spin_ = self->stop_rule_.spin(); break;
    }
    return self->last_wait_was_spin_;
}

void ExpertStore::set_stop_mode(ExpertStopMode mode) {
    if (mode == ExpertStopMode::Plain) {
        remove_hook();
        mode_ = mode;
        return;
    }
    mode_ = mode;
    install_hook();
}

void ExpertStore::install_hook() {
    if (hooked_) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg || std::strcmp(ggml_backend_reg_name(reg), "MTL") != 0   /* GGML_METAL_NAME */) {
        // Not Metal (the unit tests' CPU backend): the plain stop is the only one there is. Asked for
        // by name, that is an error; as the default it is the design.
        if (mode_ != ExpertStopMode::Signal)
            throw std::runtime_error(std::string("ExpertStore::set_stop_mode: mode '") + expert_stop_mode_name(mode_) +
                                     "' expected a Metal backend, actual " + (reg ? ggml_backend_reg_name(reg) : "none"));
        mode_ = ExpertStopMode::Plain;
        return;
    }
#ifdef GGML_USE_METAL
    set_hook_fn_ = ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_set_node_hook");
    if (!set_hook_fn_)
        throw std::runtime_error("ExpertStore: slot 'ggml_backend_metal_set_node_hook' expected exported by the Metal backend, actual missing "
                                 "(ggml patch patches/0009-metal-node-hook.patch is not applied to this ggml)");
    ggml_backend_metal_node_hook h{};
    h.match = &ExpertStore::hook_match;
    h.run = &ExpertStore::hook_run;
    h.spin = &ExpertStore::hook_spin;
    h.user_data = this;
    reinterpret_cast<ggml_backend_metal_set_node_hook_t>(set_hook_fn_)(backend_, &h);
    hooked_ = true;
#else
    throw std::runtime_error("ExpertStore::set_stop_mode: expected a build with GGML_USE_METAL, actual without");
#endif
}

void ExpertStore::remove_hook() {
    if (!hooked_) return;
#ifdef GGML_USE_METAL
    // Waits for the graphs in flight: the service thread is not inside serve() after this returns.
    reinterpret_cast<ggml_backend_metal_set_node_hook_t>(set_hook_fn_)(backend_, nullptr);
#endif
    hooked_ = false;
}

std::string ExpertStore::unserved_report() const {
    std::string out;
    for (size_t i = 0; i < layers_.size(); ++i)
        if (served_[i].load() != announced_[i])
            out += (out.empty() ? "" : "; ") + std::string("layer ") + std::to_string(layers_[i].info.il) + " announced " +
                   std::to_string(announced_[i]) + " served " + std::to_string(served_[i].load());
    return out;
}

void ExpertStore::fail(const LayerBank& L, const std::string& what) {
    note_expert_read_error("expert_store: layer " + std::to_string(L.info.il) + ": " + what);
}

ExpertStore::Settled ExpertStore::settle() {
    Settled out;
    if (!pending_.active) return out;
    ReadResult r;
    if (pending_.reading) r = pool_.wait();
    if (pending_.copying) {
        const ReadResult c = copy_pool_.wait();   // memcpy cannot fail
        (void)c;
    }
    const int load = pending_.load;
    pending_ = Pending{};
    if (load >= 0) {
        out.loaded = load;
        if (r.ok) {
            holds_[static_cast<size_t>(load) % kExpertLayerBuffers] = load;
        } else {
            out.failed = true;
            out.error = r.error;   // holds_ stays -1: the buffer holds a partial layer
        }
    }
    return out;
}

// The one outstanding background batch: reads (a read-ahead of layer `load`, or -1) on the read
// pool, copies (the cache fill) on the copy pool.
void ExpertStore::start_background(std::vector<ReadJob> reads, std::vector<ReadJob> copies, int load) {
    const bool has_reads = !reads.empty(), has_copies = !copies.empty();
    if (!has_reads && !has_copies) return;
    if (has_reads) pool_.start(std::move(reads));
    if (has_copies) copy_pool_.start(std::move(copies));
    pending_.active = true;
    pending_.reading = has_reads;
    pending_.copying = has_copies;
    pending_.load = has_reads ? load : -1;
}

bool ExpertStore::serve(ggml_tensor* t) {
    const int il = std::atoi(t->name + 9);
    int32_t* ids = (t->type == GGML_TYPE_I32 && t->data) ? static_cast<int32_t*>(t->data) : nullptr;
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    const auto make_safe = [&] { if (ids) std::fill(ids, ids + n, 0); };

    if (expert_read_error()) { make_safe(); return true; }   // already failed: no more reads
    const auto it = layer_index_.find(il);
    if (it == layer_index_.end()) {
        note_expert_read_error("expert_store: layer " + std::to_string(il) + ": slot 'layer' expected served by the store, actual not served (tensor '" +
                               std::string(t->name) + "')");
        make_safe();
        return true;
    }
    LayerBank& L = layers_[it->second];
    if (!ids || t->ne[2] != 1 || t->ne[3] != 1 || t->nb[0] != sizeof(int32_t) ||
        t->nb[1] != static_cast<size_t>(t->ne[0]) * sizeof(int32_t)) {
        fail(L, "slot '" + std::string(t->name) + "' expected a contiguous I32 host-visible ids tensor, actual type " +
                    ggml_type_name(t->type) + (t->data ? "" : " without data"));
        make_safe();
        return true;
    }
    ++stats_.stops;
    bool ok = false;
    try {
        if (uses_cache(il, static_cast<int64_t>(n))) {
            settle();   // a read-ahead or fill of an abandoned pass: drained before the pool is used again
            ok = serve_cache(L, ids, n);
        } else if (t->ne[1] <= short_tokens_) {
            ok = serve_short(L, ids, n);
        } else {
            ok = serve_long(L, ids, n);
        }
    } catch (const std::exception& e) {
        fail(L, e.what());
    }
    if (!ok) make_safe();
    return true;
}

bool ExpertStore::serve_cache(LayerBank& L, int32_t* ids, size_t n) {
    L.lru->assign(ids, n, places_scratch_, misses_scratch_);
    stop_rule_.observe(!misses_scratch_.empty());
    stats_.ids += n;
    stats_.misses += misses_scratch_.size();
    std::vector<ReadJob> jobs;
    jobs.reserve(misses_scratch_.size() * L.cache.size());
    for (const ExpertLru::Miss& m : misses_scratch_) {
        for (size_t ti = 0; ti < L.cache.size(); ++ti) {
            const ExpertTensorInfo& info = L.info.tensors[ti];
            ReadJob j;
            j.fd = fds_[static_cast<size_t>(L.fd_of[ti])];
            j.offset = info.file_offset + static_cast<uint64_t>(m.expert) * info.expert_bytes;
            j.dest = static_cast<char*>(L.cache[ti]->data) + static_cast<size_t>(m.place) * info.expert_bytes;
            j.bytes = info.expert_bytes;
            j.what = files_[static_cast<size_t>(L.fd_of[ti])].c_str();
            jobs.push_back(j);
        }
        stats_.bytes_read += L.info.expert_bytes();
    }
    const ReadResult r = pool_.run(jobs);
    if (!r.ok) {
        for (const ExpertLru::Miss& m : misses_scratch_) L.lru->forget(m.place);   // the cache must not claim them
        fail(L, "reading " + std::to_string(misses_scratch_.size()) + " expert(s) into the cache: " + r.error);
        return false;
    }
    std::copy(places_scratch_.begin(), places_scratch_.end(), ids);
    return true;
}

// One layer's page-aligned reads, in chunks the threads can share.
void ExpertStore::add_layer_jobs(const LayerBank& L, std::vector<ReadJob>& jobs) {
    const size_t buf = L.index % kExpertLayerBuffers;
    for (size_t ti = 0; ti < L.whole.size(); ++ti) {
        const ExpertTensorPlace& pl = L.place[ti];
        const size_t total = L.read_bytes[ti];
        for (size_t off = 0; off < total; off += kChunkBytes) {   // kChunkBytes is a multiple of the page
            ReadJob j;
            j.fd = fds_[static_cast<size_t>(L.fd_of[ti])];
            j.offset = pl.read_start + off;
            j.dest = buffer_base(buf) + pl.buf_offset + off;
            j.bytes = std::min(kChunkBytes, total - off);
            j.what = files_[static_cast<size_t>(L.fd_of[ti])].c_str();
            jobs.push_back(j);
        }
        stats_.bytes_read += total;
    }
    ++stats_.layer_loads;
}

// Copies of the experts `fill_scratch_` lists, from the layer's buffer into its cache.
void ExpertStore::add_fill_jobs(const LayerBank& L, std::vector<ReadJob>& jobs) {
    for (const ExpertLru::Miss& m : fill_scratch_) {
        for (size_t ti = 0; ti < L.cache.size(); ++ti) {
            const size_t eb = L.info.tensors[ti].expert_bytes;
            ReadJob j;
            j.src = static_cast<const char*>(L.whole[ti]->data) + static_cast<size_t>(m.expert) * eb;
            j.dest = static_cast<char*>(L.cache[ti]->data) + static_cast<size_t>(m.place) * eb;
            j.bytes = eb;
            jobs.push_back(j);
        }
    }
    stats_.fill_copies += fill_scratch_.size();
}

bool ExpertStore::serve_long(LayerBank& L, const int32_t* ids, size_t n) {
    const size_t li = L.index;
    const size_t b = li % kExpertLayerBuffers;
    const auto t0 = std::chrono::steady_clock::now();

    // 1. The batch the previous stop started. Its load is for the NEXT layer of the
    //    list, which is this one in a normal pass; the tag decides, not that guess.
    const Settled s = settle();
    if (s.failed && static_cast<size_t>(s.loaded) == li) {
        fail(L, "read-ahead of this layer failed: " + s.error);
        return false;
    }
    // 2. Not there (first layer of the pass, or a read-ahead of another layer): read it now.
    if (holds_[b] != static_cast<int>(li)) {
        holds_[b] = -1;
        std::vector<ReadJob> jobs;
        add_layer_jobs(L, jobs);
        const ReadResult r = pool_.run(jobs);
        if (!r.ok) {
            fail(L, "reading the whole layer into layer buffer " + std::to_string(b) + ": " + r.error);
            return false;
        }
        holds_[b] = static_cast<int>(li);
    }
    stats_.wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // 3. The other buffer is free (the GPU is synchronised at this stop): read the next
    //    layer into it while this one computes, and fill this layer's cache from its
    //    buffer. Not waited for here.
    std::vector<ReadJob> jobs, copies;
    int load = -1;
    if (li + 1 < layers_.size() && holds_[(li + 1) % kExpertLayerBuffers] != static_cast<int>(li + 1)) {
        holds_[(li + 1) % kExpertLayerBuffers] = -1;
        add_layer_jobs(layers_[li + 1], jobs);
        load = static_cast<int>(li + 1);
    }
    if (fill_) {
        L.lru->fill(ids, n, fill_scratch_);
        add_fill_jobs(L, copies);
    }
    start_background(std::move(jobs), std::move(copies), load);
    return true;   // the ids stay the real expert ids
}

bool ExpertStore::serve_short(LayerBank& L, const int32_t* ids, size_t n) {
    const size_t li = L.index;
    const size_t b = li % kExpertLayerBuffers;
    settle();             // nothing may still be writing this buffer or the cache
    holds_[b] = -1;       // it will hold only the experts of this pass

    // The distinct experts, ascending.
    distinct_scratch_.assign(ids, ids + n);
    std::sort(distinct_scratch_.begin(), distinct_scratch_.end());
    distinct_scratch_.erase(std::unique(distinct_scratch_.begin(), distinct_scratch_.end()), distinct_scratch_.end());
    for (const int32_t e : distinct_scratch_)
        if (e < 0 || e >= L.info.n_experts)
            throw std::runtime_error("slot 'expert id' expected 0.." + std::to_string(L.info.n_experts - 1) + ", actual " + std::to_string(e));

    std::vector<ReadJob> jobs;
    for (size_t i = 0; i < distinct_scratch_.size();) {
        const int32_t e = distinct_scratch_[i];
        const int32_t p = L.lru->place_of(e);
        if (p >= 0) {   // in the cache: copy it to its real index
            for (size_t ti = 0; ti < L.cache.size(); ++ti) {
                const size_t eb = L.info.tensors[ti].expert_bytes;
                ReadJob j;
                j.src = static_cast<const char*>(L.cache[ti]->data) + static_cast<size_t>(p) * eb;
                j.dest = static_cast<char*>(L.whole[ti]->data) + static_cast<size_t>(e) * eb;
                j.bytes = eb;
                jobs.push_back(j);
            }
            ++stats_.short_cached;
            ++i;
            continue;
        }
        // Missing: one read per expert. (Reads of several experts in one request are large and
        // unaligned in the file, and those fill the page cache; one expert's read does not.)
        for (size_t ti = 0; ti < L.cache.size(); ++ti) {
            const ExpertTensorInfo& info = L.info.tensors[ti];
            ReadJob j;
            j.fd = fds_[static_cast<size_t>(L.fd_of[ti])];
            j.offset = info.file_offset + static_cast<uint64_t>(e) * info.expert_bytes;
            j.dest = static_cast<char*>(L.whole[ti]->data) + static_cast<size_t>(e) * info.expert_bytes;
            j.bytes = info.expert_bytes;
            j.what = files_[static_cast<size_t>(L.fd_of[ti])].c_str();
            jobs.push_back(j);
        }
        ++stats_.short_read;
        stats_.bytes_read += L.info.expert_bytes();
        ++i;
    }
    ++stats_.short_stops;
    const auto t0 = std::chrono::steady_clock::now();
    const ReadResult r = pool_.run(jobs);
    stats_.wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!r.ok) {
        fail(L, "reading " + std::to_string(distinct_scratch_.size()) + " expert(s) into layer buffer " + std::to_string(b) + ": " + r.error);
        return false;
    }
    if (fill_) {   // the buffer now holds every expert the pass uses; the cache is filled behind the GPU
        L.lru->fill(ids, n, fill_scratch_);
        std::vector<ReadJob> copies;
        add_fill_jobs(L, copies);
        start_background({}, std::move(copies), -1);
    }
    return true;   // the ids stay the real expert ids
}

}  // namespace qinf::engine
