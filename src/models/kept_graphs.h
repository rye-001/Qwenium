#pragma once
// kept_graphs.h — a few finished graphs, kept by shape and run again.
//
// Responsibility: hold up to `capacity` graphs that are already built and
//   allocated, each under its shape key, and hand the caller the one for the key
//   it needs. A hit is refilled and computed; a miss gives back the least
//   recently used entry, emptied, for the caller to build and allocate in.
//   Building and allocating a Qwen4 check pass takes the CPU 1.4 ms while the GPU
//   has nothing to do; refilling a kept one takes 0.05 ms.
// Each entry owns everything its graph lives in — arena, typed inputs, scheduler —
//   so no other graph work (prefill, commit, decode, a drafter) can invalidate it,
//   and an entry's compute memory stays its own (DecodeGraphCache keeps ONE graph,
//   in the recipe's arena, and loses it to every other pass).
// The key (DecodeShapeKey) must hold everything that fixes the graph besides its
//   input values, the slot included when state rows are baked in. This class never
//   reads it.
// NOT for: deciding which graphs are worth keeping, building or running them (the
//   recipe does: Qwen4ForwardPass::run_kept_check).
// Unit test: tests/unit/test_kept_graphs.cpp

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <vector>

#include "ggml-backend.h"

#include "decode_shape_key.h"
#include "graph_arena.h"
#include "../graph_inputs/graph_input.h"

class KeptGraphs {
public:
    struct Entry {
        explicit Entry(size_t arena_bytes) : arena(arena_bytes) {}
        ~Entry();
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;
        DecodeShapeKey       key;
        GraphArena           arena;
        GraphInputSet        inputs;
        ggml_cgraph*         gf = nullptr;      // null = nothing built under `key` yet
        ggml_backend_sched_t sched = nullptr;   // owned
    };

    // One scheduler per entry over `backends` (the last one is the CPU, as ggml asks).
    KeptGraphs(const std::vector<ggml_backend_t>& backends, uint32_t capacity, size_t arena_bytes);
    KeptGraphs(const KeptGraphs&) = delete;
    KeptGraphs& operator=(const KeptGraphs&) = delete;

    // The entry of `key`, now the most recently used one. gf set: a hit. gf null: a
    // miss; the caller builds in the entry's arena, allocates on its scheduler and
    // sets gf. A build that throws leaves gf null, so the next take builds again.
    Entry& take(const DecodeShapeKey& key);

    // Every entry, most recently used first (reserving their memory at start).
    std::list<std::unique_ptr<Entry>>& entries() { return entries_; }

    uint32_t capacity() const { return static_cast<uint32_t>(entries_.size()); }
    uint64_t hits()   const { return hits_; }
    uint64_t misses() const { return misses_; }
    // Compute buffers and arenas of all entries.
    size_t bytes() const;

private:
    std::list<std::unique_ptr<Entry>> entries_;
    uint64_t hits_ = 0, misses_ = 0;
};
