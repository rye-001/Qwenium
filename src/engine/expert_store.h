#pragma once
// expert_store.h — MoE models bigger than RAM: the experts stay on the SSD and
// a fixed amount of GPU memory serves them (--expert-cache-gb).
//
// Responsibility: own that GPU memory, the open GGUF files, the load path and
//   the memory limits. docs/plan-expert-streaming.md is the approved design;
//   this is stage 3 (CLI and server; one cache for all slots).
//
// How a pass runs. The operand is chosen at graph build from n_tokens * top_k
//   (IExpertBanks::uses_cache), the path inside the layer-buffer operand at run
//   time from the ids tensor's shape; both are pure functions of the pass's
//   shape, never of the routing:
//   - CACHE (n_ids <= places): each layer has a cache of S experts. The MoE
//     builder copies the router's ids into "moe_slot.<il>" (layers/moe.h). The
//     store's eval callback stops the scheduler after that node, looks the ids
//     up in the layer's ExpertLru, reads the missing experts from the GGUF into
//     their places (ReadPool), and overwrites the ids with PLACES. The experts
//     then run from the cache.
//   - Otherwise the experts run from a LAYER BUFFER and the ids stay the real
//     expert ids. There are two buffers, each sized for the largest layer; the
//     layer at position `li` of the served list always uses buffer li % 2 (the
//     layer's operand tensors are placed there once, at construction):
//       SHORT (n_tokens <= short_pass_tokens, default 704): only the distinct
//         experts the pass routes to are put into the buffer, at their real
//         index — those in the layer's cache are copied from it, the rest read
//         from the GGUF. No read-ahead.
//       LONG: the whole layer is read, page-aligned. At the stop of layer li the
//         GPU is synchronised, so the OTHER buffer is free: the callback waits
//         for li's load (starting it if it was not started) and starts loading
//         li + 1 in the background, which overlaps li's compute.
//   After a pass on either buffer path the layer's cache is filled from the
//   pass: it ends up holding the S experts the pass's tokens used most
//   recently, in token order, with the LRU order that matches (ExpertLru::fill).
//   The copies come from the layer buffer, run on their own small pool (the
//   reads' threads are busy with the read-ahead) and are not waited for: the next stop (or the destructor) settles them first.
//   Stopping at each layer changes no bit (measured, ~/qwenium-traces/
//   moe-expert-streaming-step1.md); the same kernels read the same bytes.
//
// Two ways to stop (stage 5, ggml patch 0009). The PLAIN stop is the scheduler's: it drains the GPU at
//   every moe_slot node (about 200 us each), calls the eval callback on the caller's thread and goes on.
//   On a Metal backend the CACHE path uses the SIGNAL stop instead: the store registers a node hook on
//   the backend (patches/0009-metal-node-hook.patch; ggml-metal.h says what the backend promises). The
//   scheduler does not split at the node, the GPU signals an event after it, a service thread of the
//   backend runs serve() and replies, and the GPU waits for the reply just before the first node that
//   reads the ids. SHORT and LONG keep the plain stop: their read-ahead relies on the GPU being
//   drained. `hook_serves` is the one question both sides ask — "does the hook serve this node?" —
//   answered false by the eval callback's `ask` (so the scheduler does not split) and true by the
//   hook's `match`; a node is served exactly once. Every announced node is counted, and the next pass
//   fails loud if one was not served.
//   How the service thread waits for the GPU's signal (spin or sleep) is timing only; ExpertStopRule
//   chooses it from the recent share of stops with a miss.
//
// Threads. In the signal stop serve() runs on the backend's service thread while the caller's thread
//   is inside ggml_backend_sched_graph_compute or between that and the synchronize that follows it;
//   ggml_backend_synchronize joins the service thread (every serve() of earlier graphs has returned and
//   its writes are visible). The caller's thread must therefore not call stats(), drain(), lru(),
//   set_fill_from_passes() or the destructor in that window; all of them are called between passes
//   (the compute entry points synchronize before they return, ggml_backend_sched_graph_compute does),
//   and the destructor unhooks first, which joins. A pass never mixes the two threads on one store
//   member: the plain stops of a pass (SHORT, LONG, a CPU split) run on the caller's thread after a
//   synchronize, the signal stops on the service thread, and the scheduler synchronizes between them.
//
// Layer buffer bookkeeping: holds_[b] = the layer (position in the served list)
//   whose WHOLE bytes buffer b holds, or -1 (nothing, partial, or a load in
//   flight). It is set only when a load has been waited for and succeeded, and
//   cleared when a load or the short path starts writing the buffer. A
//   read-ahead is never trusted to be for the layer now asked for: the tag is
//   compared. One background batch is outstanding at most (the read-ahead on the
//   read pool and/or the fill copies on the copy pool, of the last stop); every callback and the destructor settle it first,
//   so an abandoned pass (truncated prefill, error) is drained before a buffer
//   is used for anything else and before the store is destroyed.
//
// Memory: every byte the store uses is allocated once, in the constructor, and
//   never grows. N (the flag) covers the caches AND both layer buffers. The caps
//   — 65% of RAM on the whole process, no flag to raise it — are checked before
//   any weights load (check_expert_memory) and again after the graphs are
//   reserved.
// Errors: ggml turns a `false` from an eval callback into success, and nothing
//   may throw through ggml. A failed read is latched (expert_read_latch.h) and
//   require_compute_success throws it. After a failure the callback keeps every
//   later id in range (place 0), so the pass that follows reads valid memory
//   and its garbage is never used.
// Slots: one store serves every slot of a server; a batched step's ids are the union of its
//   slots' (the ids tensor is per token, so nothing here knows a slot).
//
// Unit tests: tests/unit/test_expert_lru.cpp, test_read_pool.cpp, test_expert_store.cpp, test_expert_stop_rule.cpp;
//   the node hook on a synthetic graph: tests/unit/test_metal_node_hook.cpp

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

#include "expert_lru.h"
#include "expert_stop_rule.h"
#include "read_pool.h"
#include "../layers/expert_banks.h"

struct ModelMetadata;

namespace qinf::engine {

// 1 GB in the flag (--expert-cache-gb) is 2^30 bytes, as macOS reports memory.
constexpr size_t kExpertGiB = size_t(1) << 30;
// Fewest experts a layer's cache may hold (the plan's floor).
constexpr int kMinCachePlaces = 16;
// Placement alignment inside the cache buffers.
constexpr size_t kExpertAlign = 256;
// Page size the whole-layer reads are aligned to (Apple Silicon: 16 KiB).
constexpr size_t kExpertPage = 16384;
// Whole-layer buffers (read-ahead needs two).
constexpr int kExpertLayerBuffers = 2;
// A pass of at most this many tokens that does not fit the cache loads only the
// experts it routes to (see "SHORT" above). Where the two paths cross with about 40%
// of the experts cached (102 of 256, Qwen4 IQ4_XS, M5 Pro): short 1.31 s / long 1.36 s at 640
// tokens, 1.33 / 1.35 at 704, 1.45 / 1.35 at 768; the long path is flat (~1.35 s: it
// reads every layer, 17 GB at ~13 GB/s). It moves with the cache: ~250 tokens at 6% cached
// (16 places), beyond 1024 at 66% (170).
constexpr int kExpertShortPassTokens = 704;

// ── What the GGUF has ────────────────────────────────────────────────────────

// One expert weight tensor of one layer, as the GGUF stores it.
struct ExpertTensorInfo {
    std::string name;            // "blk.3.ffn_gate_exps.weight"
    const ggml_tensor* stub = nullptr;  // the model's shape-only tensor: the key banks are asked by
    ggml_type type = GGML_TYPE_F32;
    int64_t ne0 = 0, ne1 = 0;    // one expert is [ne0, ne1]
    int64_t n_experts = 0;
    size_t  expert_bytes = 0;    // bytes of one expert (the tensor's nb[2])
    std::string file;            // the shard holding it
    uint64_t file_offset = 0;    // absolute offset of expert 0 in `file`
    size_t total_bytes() const { return expert_bytes * static_cast<size_t>(n_experts); }
};

struct ExpertLayerInfo {
    int il = 0;
    int64_t n_experts = 0;
    std::vector<ExpertTensorInfo> tensors;
    size_t expert_bytes() const {
        size_t b = 0;
        for (const auto& t : tensors) b += t.expert_bytes;
        return b;
    }
};

// Every expert weight tensor name of the file ("blk.<i>.ffn_{gate,up,down,gate_up}
// _exps.weight"), for ALL blocks — including an MTP block's, which is not served
// and whose tensors are left without data. `layers` are the served ones (the
// main stack), geometry only: `stub`, `file`, `file_offset` are filled by
// Model once it has created the stubs and knows the files.
struct ExpertDiscovery {
    std::vector<std::string>   stub_names;
    std::vector<ExpertLayerInfo> layers;
};
// `nextn_resident`: the NextN (MTP) block's expert tensors are NOT stubs, so the model loads them
// like any weight (--speculative mtp: the head's graph reads them directly, never the banks). They
// are never in `layers` either way.
ExpertDiscovery discover_expert_tensors(const ModelMetadata& meta, bool nextn_resident = false);

// ── Where a layer sits in a layer buffer ─────────────────────────────────────

// Whole-layer reads are page-aligned: each tensor is read as the file's pages
// that hold it, and placed in the buffer at the same offset modulo the page as it
// has in the file. (Large reads at an unaligned file offset are slower and fill
// the page cache.) The buffer's page-aligned base is used; the store shifts to
// it when the allocator's base is not aligned.
struct ExpertTensorPlace {
    uint64_t read_start = 0;   // file offset of the first page read (page aligned)
    size_t   buf_offset = 0;   // where those bytes go, from the aligned base (page aligned)
    size_t   read_bytes = 0;   // up to the page boundary after the tensor's last byte
                               // (an upper bound: the store cuts it at the end of the file)
    size_t   data_offset = 0;  // where the tensor's own first byte lands
};
// The places of one layer's tensors, in the layer's tensor order. Regions do not
// overlap (two tensors sharing a file page read it twice).
std::vector<ExpertTensorPlace> expert_layer_places(const ExpertLayerInfo& L);

// ── What N buys ──────────────────────────────────────────────────────────────

struct ExpertPlan {
    int    places = 0;              // experts per layer cache (same for all layers)
    size_t cache_bytes = 0;         // all layer caches, with placement padding
    size_t layer_buffer_bytes = 0;  // ONE whole-layer buffer, with its page slack
    size_t total_bytes() const { return cache_bytes + kExpertLayerBuffers * layer_buffer_bytes; }
};

// Bytes of all layer caches at `places` experts per layer, and of ONE layer
// buffer (the largest layer's page-rounded tensors plus one page for the base).
size_t expert_cache_bytes(const std::vector<ExpertLayerInfo>& layers, int places);
size_t expert_layer_buffer_bytes(const std::vector<ExpertLayerInfo>& layers);

// The largest `places` that fits in `budget_bytes` after both layer buffers, at
// most the layers' expert count. Fail-loud, with the numbers, when even
// kMinCachePlaces does not fit.
ExpertPlan plan_expert_memory(const std::vector<ExpertLayerInfo>& layers, size_t budget_bytes);

// The budget (rounded up to a whole KiB) at which plan_expert_memory gives
// exactly `places`. For tests and the gate tool.
size_t expert_budget_for_places(const std::vector<ExpertLayerInfo>& layers, int places);

// ── The limits (decision D2: 65% of RAM, no flag to raise it) ────────────────

struct ExpertMemoryInputs {
    uint64_t weights_bytes = 0;   // resident weights (experts excluded)
    uint64_t kv_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t expert_bytes = 0;    // N: caches + layer buffer
    uint64_t other_bytes = 0;     // anything else the caller measured (compute buffers)
    // After the graphs are reserved the caller has MEASURED the process (the larger
    // of its accounted parts, Metal's allocation plus host buffers, and the OS
    // footprint). When set it is the total checked; the parts above are only for
    // the message. 0 = the total is the sum of the parts (the pre-load estimate).
    uint64_t measured_total = 0;
    uint64_t total() const {
        return measured_total ? measured_total : weights_bytes + kv_bytes + state_bytes + expert_bytes + other_bytes;
    }
};
struct ExpertMemoryLimits {
    uint64_t ram_bytes = 0;
    uint64_t available_bytes = 0;            // what macOS reports as available now
    uint64_t wired_bytes = 0;                // held on the whole Mac, the GPU's buffers included (0 elsewhere)
    double   ram_cap_fraction = 0.65;        // of RAM, whole process
    uint64_t available_margin_bytes = 6ull * 1024 * 1024 * 1024;
};
// Throws, naming each number, when the total is over 65% of RAM or over
// available - 6 GB. `when` says which check ("before the weights load",
// "after the graph reservation").
void check_expert_memory(const ExpertMemoryInputs& in, const ExpertMemoryLimits& lim, const char* when);

// Memory that can be given to a new allocation without swapping: free pages, purgeable
// pages and FILE-BACKED pages (macOS `external_page_count`: clean, reclaimable by
// dropping them), capped at RAM. NOT inactive pages: those include anonymous pages
// that can only be freed by swapping, and the count misses active file pages.
// Pure, so the rule is unit-tested without a Mac's counters.
uint64_t expert_available_from_pages(uint64_t free_pages, uint64_t purgeable_pages,
                                     uint64_t file_backed_pages, uint64_t page_bytes, uint64_t ram_bytes);

// RAM and available memory of this machine (macOS: hw.memsize and the page counts
// above).
ExpertMemoryLimits query_expert_memory_limits();

// Bytes this process has allocated on the Metal device now (ggml_backend_dev_memory:
// total - free, where free is `total - currentAllocatedSize`, clamped at 0 when the
// process is over the recommended working set — then this returns `total`, a lower
// bound, and `clamped` is set). 0 for a device that reports nothing.
uint64_t metal_allocated_bytes(ggml_backend_t metal, bool* clamped = nullptr);
// Physical footprint of this process (macOS task_info), 0 when unknown.
uint64_t process_footprint_bytes();

// A conservative size of the attention KV cache for `ctx` positions, from the
// metadata only: every attention layer, `kv_type` elements. Recurrent state is
// not counted (it is small next to the weights). The exact total is checked
// again after the graphs are reserved.
uint64_t estimate_kv_bytes(const ModelMetadata& meta, uint32_t ctx, ggml_type kv_type);

// What the flags the user gave allow. Empty = fine; otherwise the refusal in
// the fail-loud form. Called before any weights load.
struct ExpertCacheRequest {
    bool   model_is_moe = false;            // discover_expert_tensors found served layers
    bool   mmap_weights = false;
    bool   speculative = false;
    std::string speculative_mode;           // "pld" | "mtp" | "suffix" | "dflash"
    bool   draft_model = false;             // a DFlash2 drafter was asked for
    bool   images = false;                  // --image / --mmproj
    // Drafters (stage 5b, server only): a front end that runs them sets `drafters_supported`
    // (they own dense weights and their own schedulers, none of which reads the store). The MTP
    // head also needs a model whose recipe drives one (qwen4exp), which prepare fills in.
    bool   drafters_supported = false;
    bool   arch_has_mtp_head = false;
};
std::string expert_cache_refusal(const ExpertCacheRequest& req);

// ── The store ────────────────────────────────────────────────────────────────

// How the cache path stops. Signal is the default on a Metal backend; the others are for the gate tool
// and tests (a CPU backend only has Plain).
enum class ExpertStopMode {
    Plain,    // the scheduler's stop: drain the GPU, call back
    Signal,   // the node hook; spin or sleep by ExpertStopRule
    Sleep,    // the node hook; always sleep
    Spin,     // the node hook; always spin
};
const char* expert_stop_mode_name(ExpertStopMode m);

class ExpertStore final : public qinf::layers::IExpertBanks {
public:
    // `backend`: where the caches live (Metal; a CPU backend works for tests).
    // Allocates every byte of `plan` here; fail-loud if the real allocation does
    // not fit `plan`. Opens each shard with F_NOCACHE.
    // `read_threads` serve the SSD reads; `copy_threads` the memcpy between buffers (the
    // cache fill). They are separate pools on purpose: copies in the reads' pool took
    // threads from the read-ahead and cost 5-10% of a multi-chunk prefill; apart they cost
    // under 1% (measured, step-2 report).
    ExpertStore(ggml_backend_t backend, std::vector<ExpertLayerInfo> layers, const ExpertPlan& plan,
                int read_threads = 8, int copy_threads = 2);
    ~ExpertStore() override;
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // IExpertBanks
    bool serves(int il) const override { return layer_index_.count(il) != 0; }
    int  cache_places(int il) const override;
    bool uses_cache(int il, int64_t n_ids) const override;
    ggml_tensor* operand(int il, const ggml_tensor* w, int64_t n_ids) const override;

    // Stop `sched` after every "moe_slot.<il>" node and serve the experts. Every
    // scheduler that runs a graph with banks must be attached, or its ids stay
    // real expert ids and read past the cache. Replaces the scheduler's callback.
    void attach(ggml_backend_sched_t sched);
    // Was `sched` attached? A front end asks this of every scheduler that can run
    // a MoE graph once it has built them all (an unattached one would read past
    // the cache): refuse to serve rather than forget one.
    bool is_attached(ggml_backend_sched_t sched) const;
    // Forget a scheduler that is about to be freed (its address may be reused).
    void detach(ggml_backend_sched_t sched);

    // The callback itself (user_data = the store): public so a test can wrap it.
    static bool eval_callback(ggml_tensor* t, bool ask, void* user_data);

    // What a front end prints about the store.
    size_t  layer_count() const { return layers_.size(); }
    int     first_layer() const { return layers_.front().info.il; }
    int64_t n_experts(int il) const { return layers_.at(layer_index_.at(il)).info.n_experts; }

    // Bytes the store allocated at construction, and what its buffers hold now.
    // Equal for the life of the store: nothing grows.
    size_t allocated_bytes() const { return allocated_bytes_; }
    size_t measure_bytes() const;

    struct Stats {
        uint64_t stops = 0;           // moe_slot nodes served
        uint64_t ids = 0;             // expert ids seen on the cache path
        uint64_t misses = 0;          // experts read into the cache (cache path)
        uint64_t layer_loads = 0;     // whole layers read (waited for or read ahead)
        uint64_t short_stops = 0;     // stops served on the short path
        uint64_t short_cached = 0;    // ... experts copied from the cache
        uint64_t short_read = 0;      // ... experts read from the GGUF
        uint64_t fill_copies = 0;     // experts copied from a layer buffer into a cache
        uint64_t bytes_read = 0;
        double   wait_seconds = 0;    // time a callback spent waiting for a layer load
        // stops = signalled_stops + plain_stops
        uint64_t signalled_stops = 0; // served by the node hook (cache path, Metal)
        uint64_t plain_stops = 0;     // served by the scheduler's callback (all paths)
        uint64_t spin_stops = 0;      // signalled stops whose wait was a spin
    };
    const Stats& stats() const { return stats_; }

    // `tokens` = the short path's limit (0 = never short; measurement and tests only).
    // `fill` = fill the cache from the pass: the server switches it off while another slot is
    // busy (http_server.cpp, apply_expert_fill_rule).
    void set_short_pass_tokens(int tokens) { short_tokens_ = tokens; }
    void set_fill_from_passes(bool fill) { fill_ = fill; }
    int  short_pass_tokens() const { return short_tokens_; }

    // How the cache path stops (see "Two ways to stop"). Before any pass, from the thread that runs
    // them. Signal needs a Metal backend with ggml patch 0009: a Metal backend without it is a
    // fail-loud error naming the patch, never a silent fallback to Plain.
    void set_stop_mode(ExpertStopMode mode);
    ExpertStopMode stop_mode() const { return mode_; }
    // Is the node hook registered on the backend?
    bool hooked() const { return hooked_; }

    // Does the node hook serve this node (a "moe_slot.<il>" on the hooked backend, cache path)? The
    // scheduler's `ask` and the hook's `match` both call this and nothing else.
    bool hook_serves(const ggml_tensor* t) const;
    // Empty when every moe_slot node the scheduler was told the hook serves was served; otherwise what
    // is missing. Between passes.
    std::string unserved_report() const;

    // Test only: called with each moe_slot node after the store has served it, on the thread that served it
    // (before the GPU is released). The gate's --break-place control.
    void set_after_serve_for_test(std::function<void(ggml_tensor*)> fn) { after_serve_ = std::move(fn); }

    // Wait for the background batch (a read-ahead and/or the cache fill) of the last
    // stop. Callbacks and the destructor do it themselves; a caller that reads the
    // caches or buffers from outside (a test) must call it first.
    void drain() { settle(); }
    // The layer's cache bookkeeping, for a test.
    const ExpertLru& lru(int il) const { return *layers_.at(layer_index_.at(il)).lru; }
    // The layer (position in the served list) buffer `b` holds whole, or -1.
    int layer_held_by_buffer(int b) const { return holds_[b]; }

    // The layer's cache tensors, for a test (same order as the layer's tensors).
    const std::vector<ggml_tensor*>& cache_tensors(int il) const;
    const std::vector<ggml_tensor*>& layer_buffer_tensors(int il) const;

private:
    struct LayerBank {
        ExpertLayerInfo info;
        size_t index = 0;                          // position in the served list; buffer = index % 2
        int places = 0;
        std::vector<int> fd_of;                    // per tensor: index into fds_
        std::vector<ExpertTensorPlace> place;      // per tensor: where it sits in the layer buffer
        std::vector<size_t> read_bytes;            // per tensor: bytes of the page-aligned read (cut at EOF)
        ggml_backend_buffer_t cache_buf = nullptr;
        std::vector<ggml_tensor*> cache;           // [ne0, ne1, places]
        std::vector<ggml_tensor*> whole;           // [ne0, ne1, n_experts] in the layer buffer
        std::unique_ptr<ExpertLru> lru;
    };

    bool serve(ggml_tensor* t);
    static bool hook_match(const ggml_tensor* t, void* user_data);
    static void hook_run(ggml_tensor* t, void* user_data);
    static bool hook_spin(void* user_data);
    void install_hook();
    void remove_hook();
    bool serve_cache(LayerBank& L, int32_t* ids, size_t n);
    bool serve_short(LayerBank& L, const int32_t* ids, size_t n);
    bool serve_long(LayerBank& L, const int32_t* ids, size_t n);
    void fail(const LayerBank& L, const std::string& what);

    // The outstanding batch (read-ahead and/or fill copies): wait for it, tag the
    // buffer it loaded. `loaded` = the layer it was loading (-1 none), `error` set
    // when that load failed.
    struct Settled { int loaded = -1; bool failed = false; std::string error; };
    Settled settle();
    void add_layer_jobs(const LayerBank& L, std::vector<ReadJob>& jobs);
    void add_fill_jobs(const LayerBank& L, std::vector<ReadJob>& jobs);
    void start_background(std::vector<ReadJob> reads, std::vector<ReadJob> copies, int load);
    char* buffer_base(size_t buf) const { return layer_base_[buf]; }

    ggml_backend_t backend_;
    std::vector<ggml_backend_sched_t> attached_;
    ggml_context* ctx_ = nullptr;
    std::vector<std::string> files_;
    std::vector<int> fds_;
    std::vector<LayerBank> layers_;
    std::unordered_map<int, size_t> layer_index_;
    std::unordered_map<const ggml_tensor*, std::pair<size_t, size_t>> stub_index_;
    std::vector<uint64_t> file_sizes_;             // per files_
    ggml_backend_buffer_t layer_buf_[kExpertLayerBuffers] = {nullptr, nullptr};
    char* layer_base_[kExpertLayerBuffers] = {nullptr, nullptr};   // page-aligned starts
    int holds_[kExpertLayerBuffers] = {-1, -1};     // layer whose whole bytes the buffer holds, or -1
    struct Pending { bool active = false; bool reading = false; bool copying = false; int load = -1; } pending_;
    int  short_tokens_ = kExpertShortPassTokens;
    bool fill_ = true;
    size_t allocated_bytes_ = 0;
    ReadPool pool_;        // reads from the GGUF (SSD bound)
    ReadPool copy_pool_;   // copies between buffers (memory bound): a few threads, so they do not take the reads' threads
    Stats stats_;
    std::vector<int32_t> places_scratch_;
    std::vector<ExpertLru::Miss> misses_scratch_;
    std::vector<ExpertLru::Miss> fill_scratch_;
    std::vector<int32_t> distinct_scratch_;

    // The node hook (stage 5). Written between passes, read by the service thread during one.
    ExpertStopMode mode_ = ExpertStopMode::Plain;
    bool hooked_ = false;
    void* set_hook_fn_ = nullptr;                  // ggml_backend_metal_set_node_hook, from the backend's proc address
    ExpertStopRule stop_rule_;                     // service thread (and the caller's, for a plain stop) only
    bool last_wait_was_spin_ = false;              // service thread only
    std::function<void(ggml_tensor*)> after_serve_;
    // Per layer (position in the served list): moe_slot nodes announced to the scheduler as hook-served, and served.
    std::vector<uint32_t> announced_;              // caller's thread
    std::unique_ptr<std::atomic<uint32_t>[]> served_;   // service thread
};

}  // namespace qinf::engine
