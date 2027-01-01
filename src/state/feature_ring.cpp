#include "feature_ring.h"

#include <algorithm>
#include <stdexcept>
#include <string>

void FeatureRingRange::write(uint32_t a, uint32_t b, uint32_t rows) {
    if (b <= a || b - a > rows)
        throw std::runtime_error("FeatureRingRange::write: slot 'rows' expected 1.." + std::to_string(rows) +
                                 ", actual [" + std::to_string(a) + ", " + std::to_string(b) + ")");
    lo = a > hi ? a : std::min(lo, a);   // a gap starts over
    hi = b;
    lo = std::max(lo, b > rows ? b - rows : 0u);
    consumed = std::min(consumed, a);
}

void FeatureRingRange::rewind(uint32_t r) {
    hi = std::min(hi, r);
    consumed = std::min(consumed, r);
}

void FeatureRingRange::clear() { *this = FeatureRingRange{}; }

FeatureRing::FeatureRing(uint32_t n_layers, uint32_t width, uint32_t rows, uint32_t n_slots,
                         ggml_backend_t backend, ggml_type type)
    : width_(width), rows_(rows), n_slots_(n_slots) {
    if (n_layers == 0 || width == 0 || rows == 0 || n_slots == 0)
        throw std::runtime_error("FeatureRing: parameters 'n_layers, width, rows, n_slots' expected > 0, actual " +
                                 std::to_string(n_layers) + ", " + std::to_string(width) + ", " +
                                 std::to_string(rows) + ", " + std::to_string(n_slots));
    ggml_init_params ip{ggml_tensor_overhead() * (n_layers + 1), nullptr, /*no_alloc=*/true};
    ctx_ = ggml_init(ip);
    if (!ctx_) throw std::runtime_error("FeatureRing: ggml_init expected a context, actual null");
    for (uint32_t k = 0; k < n_layers; ++k) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx_, type, width,
                                            static_cast<int64_t>(rows) * n_slots);
        ggml_set_name(t, ("feature_ring." + std::to_string(k)).c_str());
        layers_.push_back(t);
    }
    buf_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
    if (!buf_) {
        ggml_free(ctx_);
        throw std::runtime_error("FeatureRing: backend buffer expected, actual null");
    }
    range_.assign(n_slots, FeatureRingRange{});
}

FeatureRing::~FeatureRing() {
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

size_t FeatureRing::bytes() const { return ggml_backend_buffer_get_size(buf_); }

uint32_t FeatureRing::check(uint32_t slot) const {
    if (slot >= n_slots_)
        throw std::runtime_error("FeatureRing: slot " + std::to_string(slot) + " expected < " +
                                 std::to_string(n_slots_) + ", actual out of range");
    return slot;
}

void FeatureRing::write(uint32_t slot, uint32_t a, uint32_t n) {
    if (n == 0) return;
    const uint32_t b = a + n;
    range_[check(slot)].write(n > rows_ ? b - rows_ : a, b, rows_);
}

void FeatureRing::copy_row(uint32_t slot, uint32_t from, uint32_t to) {
    const FeatureRingRange& r = range_[check(slot)];
    const uint32_t low = std::min(from, to), high = std::max(from, to);
    if (low < std::max(r.lo, r.consumed) || high >= r.hi)
        throw std::runtime_error("FeatureRing::copy_row: slot " + std::to_string(slot) + ": positions expected in " +
                                 std::to_string(std::max(r.lo, r.consumed)) + ".." + std::to_string(r.hi) +
                                 " (written and not read yet), actual " + std::to_string(from) + " and " + std::to_string(to));
    if (from == to) return;
    for (ggml_tensor* t : layers_) {
        std::vector<uint8_t> row(t->nb[1]);
        ggml_backend_tensor_get(t, row.data(), static_cast<size_t>(column(slot, from)) * t->nb[1], row.size());
        ggml_backend_tensor_set(t, row.data(), static_cast<size_t>(column(slot, to)) * t->nb[1], row.size());
    }
}
