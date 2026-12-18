#include "feature_tap_rows_input.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <stdexcept>
#include <string>

std::vector<int64_t> FeatureTapRowsInput::columns(const StepContext& step) const {
    const size_t n = step.n_rows();
    const size_t first = n > ring_rows_ ? n - ring_rows_ : 0;
    const bool per_row = step.slots && step.positions;
    if (per_row && (step.slots->size() != n || step.positions->size() != n))
        throw std::runtime_error("FeatureTapRowsInput: slot 'slots/positions' expected " + std::to_string(n) +
                                 " entries, actual " + std::to_string(step.slots->size()) + "/" +
                                 std::to_string(step.positions->size()));
    std::vector<int64_t> out;
    out.reserve(n - first);
    for (size_t r = first; r < n; ++r) {
        const int64_t slot = per_row ? (*step.slots)[r] : slot_id_;
        const int64_t row  = per_row ? (*step.positions)[r] : static_cast<int64_t>(row0_ + r);
        out.push_back(slot * ring_rows_ + row % ring_rows_);
    }
    return out;
}

void FeatureTapRowsInput::set_input(const StepContext& step) {
    const std::vector<int64_t> cols = columns(step);
    ggml_tensor* t = require_tensor(step, slot_, GGML_TYPE_I64);
    if (static_cast<size_t>(t->ne[0]) != cols.size())
        throw std::runtime_error(std::string("FeatureTapRowsInput: slot '") + slot_ + "' expected " +
                                 std::to_string(t->ne[0]) + " rows, actual " + std::to_string(cols.size()));
    ggml_backend_tensor_set(t, cols.data(), 0, cols.size() * sizeof(int64_t));
}
