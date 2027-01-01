#include "kv_cache_simple.h"
#include "snapshot_io.h"

#include <cstdint>
#include <algorithm>
#include <atomic>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

simple_kv_cache::simple_kv_cache(
        uint32_t n_layers,
        uint32_t n_ctx_max,
        uint32_t n_batch_max,
        uint32_t n_embd_k,
        uint32_t n_embd_v,
        ggml_type type_k,
        ggml_type type_v,
        ggml_backend_t backend) :
    n_layers(n_layers),
    n_ctx_max(n_ctx_max),
    n_batch_max(n_batch_max),
    n_embd_k(n_embd_k),
    n_embd_v(n_embd_v),
    type_k(type_k),
    type_v(type_v),
    backend(backend),
    buf(nullptr, ggml_backend_buffer_free),
    ctx(nullptr, ggml_free) {

    positions.resize(n_batch_max, 0);
    rows_ = SlotRows::equal(n_batch_max, n_ctx_max, n_ctx_max);
    init_cache();
}

// reference-mode constructor ─────────────────────────────────────────
simple_kv_cache::simple_kv_cache(
        uint32_t n_layers,
        uint32_t n_ctx_max,
        uint32_t n_batch_max,
        uint32_t n_embd_k,
        uint32_t n_embd_v,
        ggml_type type_k,
        ggml_type type_v,
        ggml_backend_t backend,
        const std::vector<KvSharingSpec>& sharing) :
    n_layers(n_layers),
    n_ctx_max(n_ctx_max),
    n_batch_max(n_batch_max),
    n_embd_k(n_embd_k),
    n_embd_v(n_embd_v),
    type_k(type_k),
    type_v(type_v),
    backend(backend),
    buf(nullptr, ggml_backend_buffer_free),
    ctx(nullptr, ggml_free),
    sharing_(sharing) {

    if (!sharing_.empty() && sharing_.size() != n_layers) {
        throw std::runtime_error(
            "simple_kv_cache: field \"sharing.size\" expected " +
            std::to_string(n_layers) + ", got " +
            std::to_string(sharing_.size()));
    }

    // Fail-loud: every reference must point to an in-range, owning layer.
    // Catching the malformed spec at construction beats discovering it at
    // graph-build time when k_cache[il] would silently be nullptr.
    for (size_t il = 0; il < sharing_.size(); ++il) {
        if (!sharing_[il].is_reference) continue;
        const int src = sharing_[il].source_layer;
        if (src < 0 || src >= static_cast<int>(il)) {
            throw std::runtime_error(
                "simple_kv_cache: layer " + std::to_string(il) +
                " field \"source_layer\" expected in [0, " +
                std::to_string(il) + "), got " + std::to_string(src));
        }
        if (sharing_[src].is_reference) {
            throw std::runtime_error(
                "simple_kv_cache: layer " + std::to_string(il) +
                " references layer " + std::to_string(src) +
                " which is itself a reference; expected an owning layer "
                "(transitive aliasing not supported)");
        }
    }

    positions.resize(n_batch_max, 0);
    rows_ = SlotRows::equal(n_batch_max, n_ctx_max, n_ctx_max);
    init_cache();
}

void simple_kv_cache::init_cache() {
    // Calculate memory for tensor metadata, including headroom for views
    const size_t ctx_size = (n_layers * 2 + 512) * ggml_tensor_overhead();

    // Create context with no_alloc=true
    struct ggml_init_params params = {
        .mem_size   = ctx_size,
        .mem_buffer = nullptr,
        .no_alloc   = true,  // Don't allocate data
    };
    ctx.reset(ggml_init(params));

    // Create tensors (metadata only, no data allocated yet).
    // reference layers do NOT allocate their own tensors — their
    // k_cache[il] / v_cache[il] are bound to the source layer's tensors
    // after the buffer is allocated below.  Skipping allocation here is
    // what makes reference mode "free" memory-wise.
    k_cache.resize(n_layers);
    v_cache.resize(n_layers);

    for (uint32_t il = 0; il < n_layers; ++il) {
        const bool is_ref = !sharing_.empty() && sharing_[il].is_reference;
        if (is_ref) continue;  // bind below
        k_cache[il] = ggml_new_tensor_3d(ctx.get(), type_k, n_embd_k, n_ctx_max, n_batch_max);
        if (n_embd_v > 0)   // 0: a K-only cache, v_cache[il] stays null
            v_cache[il] = ggml_new_tensor_3d(ctx.get(), type_v, n_embd_v, n_ctx_max, n_batch_max);
    }

    // Choose buffer type based on backend availability
    // If Metal backend provided, use it; otherwise fall back to CPU
    ggml_backend_buffer_type_t buffer_type;
    if (backend) {
        buffer_type = ggml_backend_get_default_buffer_type(backend);
    } else {
        buffer_type = ggml_backend_cpu_buffer_type();
    }

    // Allocate buffer and assign all tensors to it
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buffer_type));

    // Zero-fill once: bucketed decode graphs (plan-persistent-decode-graph.md
    // §2.2) gather rows beyond the written position; they are −inf-masked, but
    // the mask is ADDED to the KQ scores, and NaN + (−inf) = NaN — so padded
    // rows must be FINITE, not just masked. Zeros make that unconditional;
    // stale rows left by truncation are finite by the same argument.
    if (buf) ggml_backend_buffer_clear(buf.get(), 0);

    // now that the source layers' tensors are backed by real storage,
    // alias every reference layer's slot to its source.  Reads through
    // get_k / get_v on the reference layer hit the same backing memory the
    // source's writes go to, so cross-layer KV sharing is "free" at runtime.
    for (uint32_t il = 0; il < sharing_.size(); ++il) {
        if (!sharing_[il].is_reference) continue;
        const int src = sharing_[il].source_layer;
        k_cache[il] = k_cache[src];
        v_cache[il] = v_cache[src];
    }




    // DEBUG: Verify cache buffer backend
    if (buf) {
        ggml_backend_buffer_type_t buf_type = ggml_backend_buffer_get_type(buf.get());
        const char* buf_name = ggml_backend_buft_name(buf_type);
        printf("KV cache allocated on: %s\n", buf_name);
        printf("KV cache size: %.2f MB\n", 
               ggml_backend_buffer_get_size(buf.get()) / (1024.0 * 1024.0));
    } else {
        printf("ERROR: KV cache buffer is NULL!\n");
    }

}

size_t simple_kv_cache::memory_bytes() const {
    size_t n = buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
    for (const LayerStore& l : layer_stores_)
        if (l.buf) n += ggml_backend_buffer_get_size(l.buf.get());
    return n;
}

void simple_kv_cache::require_first_layout(const char* what) const {
    if (!layer_stores_.empty())
        throw std::runtime_error(std::string("simple_kv_cache::") + what +
                                 ": expected the first layout (slot * n_ctx_max + row), actual: the slots have room of their own (move_rows)");
}

namespace {

// Pieces of a move, run by a few threads: a copy between two tables, or zeros (src null).
struct RowPiece {
    const ggml_tensor* src;
    ggml_tensor*       dst;
    size_t src_at, dst_at, bytes;
};

void add_pieces(std::vector<RowPiece>& out, const ggml_tensor* src, size_t src_at, ggml_tensor* dst, size_t dst_at, size_t bytes) {
    constexpr size_t kPiece = size_t(1) << 20;
    for (size_t at = 0; at < bytes; at += kPiece)
        out.push_back({src, dst, src_at + at, dst_at + at, std::min(kPiece, bytes - at)});
}

void run_pieces(const std::vector<RowPiece>& pieces) {
    std::atomic<size_t> next{0};
    const auto work = [&] {
        std::vector<uint8_t> host;
        for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
            const RowPiece& p = pieces[i];
            if (!p.src) { ggml_backend_tensor_memset(p.dst, 0, p.dst_at, p.bytes); continue; }
            host.resize(p.bytes);
            ggml_backend_tensor_get(p.src, host.data(), p.src_at, p.bytes);
            ggml_backend_tensor_set(p.dst, host.data(), p.dst_at, p.bytes);
        }
    };
    const size_t n = std::min<size_t>(pieces.size() / 4, 8);
    std::vector<std::thread> threads;
    for (size_t i = 1; i < n; ++i) threads.emplace_back(work);
    work();
    for (std::thread& t : threads) t.join();
}

}  // namespace

void simple_kv_cache::move_rows(const SlotRows& next, bool keep) {
    if (!sharing_.empty())
        throw std::runtime_error("simple_kv_cache::move_rows: expected a cache without shared layers, actual " +
                                 std::to_string(sharing_.size()) + " sharing entries");
    if (next.n_slots() != n_batch_max || next.n_ctx_max != n_ctx_max)
        throw std::runtime_error("simple_kv_cache::move_rows: layout expected " + std::to_string(n_batch_max) + " slots of at most " +
                                 std::to_string(n_ctx_max) + " rows, actual " + std::to_string(next.n_slots()) + " of " +
                                 std::to_string(next.n_ctx_max));
    if (!keep) {
        layer_stores_.clear();
        buf.reset();
    }
    std::vector<LayerStore> stores = std::move(layer_stores_);
    stores.resize(n_layers);
    ggml_backend_buffer_type_t type = backend ? ggml_backend_get_default_buffer_type(backend) : ggml_backend_cpu_buffer_type();
    for (uint32_t il = 0; il < n_layers; ++il) {
        LayerStore store;
        store.ctx.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
        ggml_tensor* k = ggml_new_tensor_3d(store.ctx.get(), type_k, n_embd_k, next.total(), 1);
        ggml_tensor* v = n_embd_v > 0 ? ggml_new_tensor_3d(store.ctx.get(), type_v, n_embd_v, next.total(), 1) : nullptr;
        store.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(store.ctx.get(), type));
        if (!store.buf)
            throw std::runtime_error("simple_kv_cache::move_rows: layer " + std::to_string(il) + " expected tables of " +
                                     std::to_string(next.total()) + " rows, actual: allocation failed");
        std::vector<RowPiece> pieces;
        for (const auto& [from, to] : {std::pair{k_cache[il], k}, std::pair{v_cache[il], v}}) {
            if (!to) continue;
            for (uint32_t s = 0; s < n_batch_max; ++s) {
                const size_t row = to->nb[1], at = static_cast<size_t>(next.first[s]) * row;
                const size_t kept = keep ? std::min(rows_.room[s], next.room[s]) : 0;
                if (kept > 0) add_pieces(pieces, from, slot_offset(s, from), to, at, kept * row);
                add_pieces(pieces, nullptr, 0, to, at + kept * row, (next.room[s] - kept) * row);
            }
        }
        run_pieces(pieces);
        k_cache[il] = k;
        v_cache[il] = v;
        stores[il] = std::move(store);   // the layer's old tables go here
    }
    layer_stores_ = std::move(stores);
    buf.reset();   // the first layout's, when this was the first move
    ctx.reset();
    rows_ = next;
}

ggml_tensor * simple_kv_cache::get_k(ggml_context * ctx_compute, int32_t il, uint32_t n_kv, uint32_t slot_idx) {
    require_first_layout("get_k");
    return ggml_view_2d(ctx_compute, 
        k_cache[il],
        n_embd_k, 
        n_kv,
        k_cache[il]->nb[1],
        slot_idx * k_cache[il]->nb[2]);
}

ggml_tensor * simple_kv_cache::get_v(ggml_context * ctx_compute, int32_t il, uint32_t n_kv, uint32_t slot_idx) {
    require_first_layout("get_v");
    return ggml_view_2d(ctx_compute, 
        v_cache[il],
        n_embd_v, 
        n_kv,
        v_cache[il]->nb[1],
        slot_idx * v_cache[il]->nb[2]);
}

ggml_tensor * simple_kv_cache::cpy_k(ggml_context * ctx_compute, ggml_tensor * k_cur, int32_t il, uint32_t slot_idx) {
    require_first_layout("cpy_k");
    const uint32_t n_tokens = k_cur->ne[2];

    if (slot_idx >= n_batch_max) {
        throw std::runtime_error(
            "simple_kv_cache::cpy_k: slot_idx (" + std::to_string(slot_idx) +
            ") exceeds n_batch_max (" + std::to_string(n_batch_max) + ")");
    }
    if (positions[slot_idx] + n_tokens > n_ctx_max) {
        throw std::runtime_error(
            "simple_kv_cache::cpy_k: KV cache context overflow on slot " + std::to_string(slot_idx) +
            ": current pos=" + std::to_string(positions[slot_idx]) +
            ", adding " + std::to_string(n_tokens) + " tokens exceeds n_ctx_max=" +
            std::to_string(n_ctx_max));
    }

    // Create view at current position: [n_embd_k, n_tokens]
    ggml_tensor * k_dst = ggml_view_2d(ctx_compute, k_cache[il],
        n_embd_k, n_tokens,
        k_cache[il]->nb[1],
        slot_idx * k_cache[il]->nb[2] + positions[slot_idx] * k_cache[il]->nb[1]);

    return ggml_cpy(ctx_compute, k_cur, k_dst);
}

ggml_tensor * simple_kv_cache::cpy_v(ggml_context * ctx_compute, ggml_tensor * v_cur, int32_t il, uint32_t slot_idx) {
    require_first_layout("cpy_v");
    const uint32_t n_tokens = v_cur->ne[2];

    if (slot_idx >= n_batch_max) {
        throw std::runtime_error(
            "simple_kv_cache::cpy_v: slot_idx (" + std::to_string(slot_idx) +
            ") exceeds n_batch_max (" + std::to_string(n_batch_max) + ")");
    }
    if (positions[slot_idx] + n_tokens > n_ctx_max) {
        throw std::runtime_error(
            "simple_kv_cache::cpy_v: KV cache context overflow on slot " + std::to_string(slot_idx) +
            ": current pos=" + std::to_string(positions[slot_idx]) +
            ", adding " + std::to_string(n_tokens) + " tokens exceeds n_ctx_max=" +
            std::to_string(n_ctx_max));
    }

    // Create view at current position: [n_embd_v, n_tokens]
    ggml_tensor * v_dst = ggml_view_2d(ctx_compute, v_cache[il],
        n_embd_v, n_tokens,
        v_cache[il]->nb[1],
        slot_idx * v_cache[il]->nb[2] + positions[slot_idx] * v_cache[il]->nb[1]);

    return ggml_cpy(ctx_compute, v_cur, v_dst);
}

ggml_tensor * simple_kv_cache::set_rows_k(ggml_context * ctx_compute, ggml_tensor * k_cur, int32_t il, ggml_tensor * row_indices) {
    require_first_layout("set_rows_k");
    if (k_cur->ne[1] != row_indices->ne[0]) {
        throw std::runtime_error(
            "simple_kv_cache::set_rows_k: row_indices rows expected " +
            std::to_string(k_cur->ne[1]) + " (k_cur batch), actual " +
            std::to_string(row_indices->ne[0]));
    }
    // Whole cache as 2D rows [n_embd_k, n_ctx_max * n_batch_max]; destination
    // row for batch element i is slot_i * n_ctx_max + pos_i (index VALUES).
    ggml_tensor * k_rows = ggml_reshape_2d(ctx_compute, k_cache[il],
        n_embd_k, static_cast<int64_t>(n_ctx_max) * n_batch_max);
    return ggml_set_rows(ctx_compute, k_rows, k_cur, row_indices);
}

ggml_tensor * simple_kv_cache::set_rows_v(ggml_context * ctx_compute, ggml_tensor * v_cur, int32_t il, ggml_tensor * row_indices) {
    require_first_layout("set_rows_v");
    if (v_cur->ne[1] != row_indices->ne[0]) {
        throw std::runtime_error(
            "simple_kv_cache::set_rows_v: row_indices rows expected " +
            std::to_string(v_cur->ne[1]) + " (v_cur batch), actual " +
            std::to_string(row_indices->ne[0]));
    }
    ggml_tensor * v_rows = ggml_reshape_2d(ctx_compute, v_cache[il],
        n_embd_v, static_cast<int64_t>(n_ctx_max) * n_batch_max);
    return ggml_set_rows(ctx_compute, v_rows, v_cur, row_indices);
}

void simple_kv_cache::advance(uint32_t n_tokens, uint32_t slot_idx) {
    positions[slot_idx] += n_tokens;
    GGML_ASSERT(positions[slot_idx] <= n_ctx_max);
}

void simple_kv_cache::clear_slot(uint32_t slot_idx) {
    positions[slot_idx] = 0;
}

void simple_kv_cache::clear_all() {
    std::fill(positions.begin(), positions.end(), 0);
}

void simple_kv_cache::set_pos(uint32_t p, uint32_t slot_idx) {
    GGML_ASSERT(p <= n_ctx_max);
    positions[slot_idx] = p;
}

void simple_kv_cache::clone_slot(uint32_t src_slot, uint32_t dst_slot, uint32_t n_tokens) {
    GGML_ASSERT(src_slot < n_batch_max);
    GGML_ASSERT(dst_slot < n_batch_max);
    if (n_tokens > std::min(rows_.room[src_slot], rows_.room[dst_slot]))
        throw std::runtime_error("kv_cache: clone of slot " + std::to_string(src_slot) + " into " + std::to_string(dst_slot) +
                                 " expected at most " + std::to_string(std::min(rows_.room[src_slot], rows_.room[dst_slot])) +
                                 " rows, got " + std::to_string(n_tokens));

    // Scratch context for temporary views - freed at end of function
    std::vector<uint8_t> scratch_buf(1024 * 1024);
    struct ggml_init_params params = {
        .mem_size   = scratch_buf.size(),
        .mem_buffer = scratch_buf.data(),
        .no_alloc   = true,
    };
    ggml_context* scratch_ctx = ggml_init(params);

    for (uint32_t il = 0; il < n_layers; ++il) {
        ggml_tensor * k_src = ggml_view_2d(scratch_ctx, k_cache[il], n_embd_k, n_tokens, k_cache[il]->nb[1], slot_offset(src_slot, k_cache[il]));
        ggml_tensor * k_dst = ggml_view_2d(scratch_ctx, k_cache[il], n_embd_k, n_tokens, k_cache[il]->nb[1], slot_offset(dst_slot, k_cache[il]));
        
        k_src->buffer = k_cache[il]->buffer;
        k_dst->buffer = k_cache[il]->buffer;

        ggml_backend_tensor_copy(k_src, k_dst);
        if (!v_cache[il]) continue;   // K-only
        ggml_tensor * v_src = ggml_view_2d(scratch_ctx, v_cache[il], n_embd_v, n_tokens, v_cache[il]->nb[1], slot_offset(src_slot, v_cache[il]));
        ggml_tensor * v_dst = ggml_view_2d(scratch_ctx, v_cache[il], n_embd_v, n_tokens, v_cache[il]->nb[1], slot_offset(dst_slot, v_cache[il]));

        v_src->buffer = v_cache[il]->buffer;
        v_dst->buffer = v_cache[il]->buffer;

        ggml_backend_tensor_copy(v_src, v_dst);
    }
    
    ggml_free(scratch_ctx);
    positions[dst_slot] = n_tokens;
}

// --- L2 session snapshot (AppendKV lane) -----------------------------------

uint64_t simple_kv_cache::path_tag() const {
    const char* buft = buf
        ? ggml_backend_buft_name(ggml_backend_buffer_get_type(buf.get()))
        : "none";
    const std::string s = std::string(buft) + "|tk" +
        std::to_string(static_cast<int>(type_k)) + "|tv" +
        std::to_string(static_cast<int>(type_v)) + "|ctx" +
        std::to_string(n_ctx_max) + "|salt" +
        std::to_string(path_salt_) + (n_embd_v == 0 ? "|k-only" : "");
    return static_cast<uint64_t>(std::hash<std::string>{}(s));
}

void simple_kv_cache::serialize_slot(qinf::session::SnapshotWriter& w,
                                     uint32_t slot) const {
    if (slot >= n_batch_max) {
        throw std::runtime_error(
            "kv_cache: serialize slot expected < " + std::to_string(n_batch_max) +
            ", got " + std::to_string(slot));
    }
    const uint32_t N = positions[slot];

    w.put_u32(n_layers);
    w.put_u32(n_embd_k);
    w.put_u32(n_embd_v);
    w.put_u32(static_cast<uint32_t>(type_k));
    w.put_u32(static_cast<uint32_t>(type_v));
    w.put_u32(n_ctx_max);
    w.put_u32(N);

    for (uint32_t il = 0; il < n_layers; ++il) {
        if (is_reference_layer(il)) continue;  // aliased; source carries the data
        ggml_tensor* k = k_cache[il];
        ggml_tensor* v = v_cache[il];
        const size_t k_bytes = static_cast<size_t>(N) * k->nb[1];
        const size_t v_bytes = v ? static_cast<size_t>(N) * v->nb[1] : 0;   // K-only: an empty V block
        std::vector<uint8_t> kbuf(k_bytes), vbuf(v_bytes);
        ggml_backend_tensor_get(k, kbuf.data(),
                                slot_offset(slot, k), k_bytes);
        if (v) ggml_backend_tensor_get(v, vbuf.data(),
                                       slot_offset(slot, v), v_bytes);
        w.put_bytes(kbuf.data(), k_bytes);
        w.put_bytes(vbuf.data(), v_bytes);
    }
}

size_t simple_kv_cache::row_bytes() const {
    size_t n = 0;
    for (uint32_t il = 0; il < n_layers; ++il)
        if (!is_reference_layer(il)) n += k_cache[il]->nb[1] + (v_cache[il] ? v_cache[il]->nb[1] : 0);
    return n;
}

namespace {
void check_row_range(uint32_t slot, const SlotRows& rows, uint32_t r0, uint32_t r1) {
    const uint32_t n_slots = rows.n_slots();
    if (slot >= n_slots)
        throw std::runtime_error("kv_cache: rows slot expected < " + std::to_string(n_slots) +
                                 ", got " + std::to_string(slot));
    const uint32_t n_ctx = rows.room[slot];
    if (r0 > r1 || r1 > n_ctx)
        throw std::runtime_error("kv_cache: rows range expected r0 <= r1 <= " + std::to_string(n_ctx) +
                                 ", got [" + std::to_string(r0) + ", " + std::to_string(r1) + ")");
}
}  // namespace

void simple_kv_cache::read_rows(uint32_t slot, uint32_t r0, uint32_t r1, uint8_t* out) const {
    check_row_range(slot, rows_, r0, r1);
    const size_t n = r1 - r0;
    if (n == 0) return;
    for (uint32_t il = 0; il < n_layers; ++il) {
        if (is_reference_layer(il)) continue;
        for (ggml_tensor* t : {k_cache[il], v_cache[il]}) {
            if (!t) continue;   // K-only
            const size_t bytes = n * t->nb[1];
            ggml_backend_tensor_get(t, out, slot_offset(slot, t) + r0 * t->nb[1], bytes);
            out += bytes;
        }
    }
}

void simple_kv_cache::write_rows(uint32_t slot, uint32_t r0, uint32_t r1, const uint8_t* in) {
    check_row_range(slot, rows_, r0, r1);
    const size_t n = r1 - r0;
    if (n == 0) return;
    for (uint32_t il = 0; il < n_layers; ++il) {
        if (is_reference_layer(il)) continue;
        for (ggml_tensor* t : {k_cache[il], v_cache[il]}) {
            if (!t) continue;   // K-only
            const size_t bytes = n * t->nb[1];
            ggml_backend_tensor_set(t, in, slot_offset(slot, t) + r0 * t->nb[1], bytes);
            in += bytes;
        }
    }
}

void simple_kv_cache::copy_row(uint32_t slot, uint32_t from, uint32_t to) {
    if (from == to) return;
    std::vector<uint8_t> row(row_bytes());
    read_rows(slot, from, from + 1, row.data());
    write_rows(slot, to, to + 1, row.data());
}

void simple_kv_cache::deserialize_slot(qinf::session::SnapshotReader& r,
                                       uint32_t slot) {
    if (slot >= n_batch_max) {
        throw std::runtime_error(
            "kv_cache: restore slot expected < " + std::to_string(n_batch_max) +
            ", got " + std::to_string(slot));
    }
    auto require = [](const char* field, uint64_t expected, uint64_t actual) {
        if (expected != actual) {
            throw std::runtime_error(
                std::string("kv_cache: field \"") + field + "\" expected " +
                std::to_string(expected) + ", got " + std::to_string(actual));
        }
    };
    require("n_layers", n_layers, r.get_u32());
    require("n_embd_k", n_embd_k, r.get_u32());
    require("n_embd_v", n_embd_v, r.get_u32());
    require("type_k", static_cast<uint32_t>(type_k), r.get_u32());
    require("type_v", static_cast<uint32_t>(type_v), r.get_u32());
    r.get_u32();  // producer n_ctx_max — not required to match, only N must fit
    const uint32_t N = r.get_u32();
    if (N > rows_.room[slot]) {
        throw std::runtime_error(
            "kv_cache: restore span length expected <= the slot's room of " +
            std::to_string(rows_.room[slot]) + " rows, got " + std::to_string(N));
    }

    for (uint32_t il = 0; il < n_layers; ++il) {
        if (is_reference_layer(il)) continue;
        ggml_tensor* k = k_cache[il];
        ggml_tensor* v = v_cache[il];
        const size_t k_bytes = static_cast<size_t>(N) * k->nb[1];
        const size_t v_bytes = v ? static_cast<size_t>(N) * v->nb[1] : 0;
        std::vector<uint8_t> kbuf, vbuf;
        r.get_bytes(kbuf);
        r.get_bytes(vbuf);
        if (kbuf.size() != k_bytes || vbuf.size() != v_bytes) {
            throw std::runtime_error(
                "kv_cache: layer " + std::to_string(il) +
                " block size expected k=" + std::to_string(k_bytes) + " v=" +
                std::to_string(v_bytes) + ", got k=" + std::to_string(kbuf.size()) +
                " v=" + std::to_string(vbuf.size()));
        }
        ggml_backend_tensor_set(k, kbuf.data(),
                                slot_offset(slot, k), k_bytes);
        if (v) ggml_backend_tensor_set(v, vbuf.data(),
                                       slot_offset(slot, v), v_bytes);
    }
    positions[slot] = N;
}

ggml_tensor* simple_kv_cache::gather_k(ggml_context* ctx_compute, ggml_cgraph* gf, int32_t il, ggml_tensor* indices, uint32_t n_active, uint32_t n_kv) {
    require_first_layout("gather_k");
    // 1. Reshape Cache to Flat [n_embd, n_ctx_max * n_batch_max]
    int32_t flat_size = n_ctx_max * n_batch_max;
    ggml_tensor* flat_cache = ggml_reshape_2d(ctx_compute, k_cache[il], n_embd_k, flat_size);

    // 2. Gather
    // src[ne0, ne1], indices[n] -> dst[ne0, n]
    ggml_tensor* gathered_flat = ggml_get_rows(ctx_compute, flat_cache, indices);

    // 3. Reshape to [n_embd, n_kv, n_active]
    ggml_tensor* dst = ggml_reshape_3d(ctx_compute, gathered_flat, n_embd_k, n_kv, n_active);
    
    return dst;
}

ggml_tensor* simple_kv_cache::gather_v(ggml_context* ctx_compute, ggml_cgraph* gf, int32_t il, ggml_tensor* indices, uint32_t n_active, uint32_t n_kv) {
    require_first_layout("gather_v");
    int32_t flat_size = n_ctx_max * n_batch_max;
    ggml_tensor* flat_cache = ggml_reshape_2d(ctx_compute, v_cache[il], n_embd_v, flat_size);

    ggml_tensor* gathered_flat = ggml_get_rows(ctx_compute, flat_cache, indices);

    ggml_tensor* dst = ggml_reshape_3d(ctx_compute, gathered_flat, n_embd_v, n_kv, n_active);

    return dst;
}

// Gather from a caller-supplied rows-view (the set_rows write result) so the
// read is a graph-DEPENDENT of the write — see header. src_rows must already be
// [n_embd_k, n_ctx_max*n_batch_max]; we gather + reshape exactly as gather_k.
ggml_tensor* simple_kv_cache::gather_k_from(ggml_context* ctx_compute, ggml_tensor* src_rows, ggml_tensor* indices, uint32_t n_active, uint32_t n_kv) {
    require_first_layout("gather_k_from");
    ggml_tensor* gathered_flat = ggml_get_rows(ctx_compute, src_rows, indices);
    return ggml_reshape_3d(ctx_compute, gathered_flat, n_embd_k, n_kv, n_active);
}

ggml_tensor* simple_kv_cache::gather_v_from(ggml_context* ctx_compute, ggml_tensor* src_rows, ggml_tensor* indices, uint32_t n_active, uint32_t n_kv) {
    require_first_layout("gather_v_from");
    ggml_tensor* gathered_flat = ggml_get_rows(ctx_compute, src_rows, indices);
    return ggml_reshape_3d(ctx_compute, gathered_flat, n_embd_v, n_kv, n_active);
}

// Identity-gather fast path — see header. One slot's rows are contiguous in the
// flattened cache ([n_embd, n_ctx_max * n_batch_max], row = slot*n_ctx_max + t),
// so get_k/get_v's 2-d view already IS the gather result; only the trailing
// n_active = 1 dimension has to be put back on.
ggml_tensor* simple_kv_cache::gather_k_single(ggml_context* ctx_compute, int32_t il, uint32_t slot, uint32_t n_kv) {
    require_first_layout("gather_k_single");
    if (slot >= n_batch_max) {
        throw std::runtime_error(
            "simple_kv_cache::gather_k_single: layer " + std::to_string(il) +
            " expected slot < n_batch_max (" + std::to_string(n_batch_max) +
            "), got: " + std::to_string(slot));
    }
    if (n_kv > n_ctx_max) {
        throw std::runtime_error(
            "simple_kv_cache::gather_k_single: layer " + std::to_string(il) +
            " expected n_kv <= n_ctx_max (" + std::to_string(n_ctx_max) +
            "), got: " + std::to_string(n_kv));
    }
    return ggml_reshape_3d(ctx_compute, get_k(ctx_compute, il, n_kv, slot), n_embd_k, n_kv, 1);
}

ggml_tensor* simple_kv_cache::gather_v_single(ggml_context* ctx_compute, int32_t il, uint32_t slot, uint32_t n_kv) {
    require_first_layout("gather_v_single");
    if (slot >= n_batch_max) {
        throw std::runtime_error(
            "simple_kv_cache::gather_v_single: layer " + std::to_string(il) +
            " expected slot < n_batch_max (" + std::to_string(n_batch_max) +
            "), got: " + std::to_string(slot));
    }
    if (n_kv > n_ctx_max) {
        throw std::runtime_error(
            "simple_kv_cache::gather_v_single: layer " + std::to_string(il) +
            " expected n_kv <= n_ctx_max (" + std::to_string(n_ctx_max) +
            "), got: " + std::to_string(n_kv));
    }
    return ggml_reshape_3d(ctx_compute, get_v(ctx_compute, il, n_kv, slot), n_embd_v, n_kv, 1);
}
