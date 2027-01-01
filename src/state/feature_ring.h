#pragma once
// feature_ring.h — per-slot ring of the target's hidden features, for a drafter.
//
// Responsibility: the GPU tensors a recipe writes tapped rows into (F16 by
//   default, or the type given: [width, rows × n_slots], one per tapped layer) and, per slot, the range of
//   positions whose rows are right. Position p of slot s sits at column
//   s·rows + p % rows, so a rejected draft's rows are overwritten when those
//   positions are fed again, as the KV cache does.
// An empty or short range is legal: the drafter then sees less context.
// Never saved: snapshots, checkpoints and the conversation store ignore it.
// Unit test: tests/unit/test_feature_ring.cpp

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// The valid positions [lo, hi) of one slot.
struct FeatureRingRange {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t consumed = 0;     // rows below this are unchanged since the consumer last read

    bool empty() const { return lo >= hi; }

    // Rows [a, b) were written (b - a <= rows). Writing row p overwrites row
    // p - rows, so lo rises at the write; a rewind never lowers it again.
    void write(uint32_t a, uint32_t b, uint32_t rows);
    void rewind(uint32_t r);
    void clear();
};

class FeatureRing {
public:
    FeatureRing(uint32_t n_layers, uint32_t width, uint32_t rows, uint32_t n_slots,
                ggml_backend_t backend, ggml_type type = GGML_TYPE_F16);
    ~FeatureRing();
    FeatureRing(const FeatureRing&) = delete;
    FeatureRing& operator=(const FeatureRing&) = delete;

    uint32_t n_layers() const { return static_cast<uint32_t>(layers_.size()); }
    uint32_t width() const { return width_; }
    uint32_t rows() const { return rows_; }
    uint32_t n_slots() const { return n_slots_; }
    ggml_tensor* layer(uint32_t k) const { return layers_.at(k); }   // [width, rows·n_slots]
    size_t bytes() const;

    // Column of position p of slot s.
    int64_t column(uint32_t slot, uint32_t pos) const {
        return static_cast<int64_t>(slot) * rows_ + pos % rows_;
    }

    const FeatureRingRange& range(uint32_t slot) const { return range_.at(check(slot)); }
    // n rows from position `a` were written; only the last `rows` of them are kept.
    void write(uint32_t slot, uint32_t a, uint32_t n);
    void rewind(uint32_t slot, uint32_t r) { range_[check(slot)].rewind(r); }
    // Position `to` gets the features of position `from` (a landed guess from a side branch), before
    // the consumer reads either.
    void copy_row(uint32_t slot, uint32_t from, uint32_t to);
    void clear(uint32_t slot) { range_[check(slot)].clear(); }
    void reset_consumed(uint32_t slot) { range_[check(slot)].consumed = 0; }   // a new consumer
    // The consumer has read every row below `upto`.
    void mark_consumed(uint32_t slot, uint32_t upto) { range_[check(slot)].consumed = upto; }

private:
    uint32_t check(uint32_t slot) const;

    uint32_t width_ = 0, rows_ = 0, n_slots_ = 0;
    ggml_context* ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    std::vector<ggml_tensor*> layers_;
    std::vector<FeatureRingRange> range_;
};
