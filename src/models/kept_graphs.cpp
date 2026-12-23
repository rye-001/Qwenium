#include "kept_graphs.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

KeptGraphs::Entry::~Entry()
{
    if (sched) ggml_backend_sched_free(sched);
}

KeptGraphs::KeptGraphs(const std::vector<ggml_backend_t>& backends, uint32_t capacity, size_t arena_bytes)
{
    if (backends.empty() || capacity == 0)
        throw std::runtime_error("KeptGraphs: 'backends' and 'capacity' expected at least 1 each, actual " +
                                 std::to_string(backends.size()) + " and " + std::to_string(capacity));
    std::vector<ggml_backend_t> b = backends;
    for (uint32_t i = 0; i < capacity; ++i) {
        entries_.push_back(std::make_unique<Entry>(arena_bytes));
        entries_.back()->sched = ggml_backend_sched_new(b.data(), nullptr, static_cast<int>(b.size()), FP_GRAPH_SIZE,
                                                        /*parallel=*/false, /*op_offload=*/false);
        if (!entries_.back()->sched)
            throw std::runtime_error("KeptGraphs: ggml_backend_sched_new expected a scheduler, actual null (entry " +
                                     std::to_string(i) + ")");
    }
}

KeptGraphs::Entry& KeptGraphs::take(const DecodeShapeKey& key)
{
    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [&](const std::unique_ptr<Entry>& e) { return e->gf && e->key == key; });
    if (it != entries_.end()) {
        ++hits_;
    } else {
        ++misses_;
        it = std::prev(entries_.end());
        (*it)->key = key;
        (*it)->gf  = nullptr;
        (*it)->inputs.clear();
    }
    entries_.splice(entries_.begin(), entries_, it);
    return **it;
}

size_t KeptGraphs::bytes() const
{
    size_t n = 0;
    for (const auto& e : entries_) {
        n += e->arena.buffer_bytes();
        for (int i = 0; i < ggml_backend_sched_get_n_backends(e->sched); ++i)
            n += ggml_backend_sched_get_buffer_size(e->sched, ggml_backend_sched_get_backend(e->sched, i));
    }
    return n;
}
