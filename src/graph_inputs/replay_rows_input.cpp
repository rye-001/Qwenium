#include "replay_rows_input.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

void ReplayRowsInput::set_input(const StepContext& step) {
    if (keep_ > max_keep_)
        throw std::runtime_error("ReplayRowsInput: parameter 'keep' expected at most " + std::to_string(max_keep_) +
                                 ", actual " + std::to_string(keep_));
    const int32_t n = static_cast<int32_t>(keep_);
    ggml_backend_tensor_set(require_tensor(step, n_, GGML_TYPE_I32), &n, 0, sizeof(n));
    for (const char* name : {dn_cols_, ngram_cols_}) {
        ggml_tensor* t = require_tensor(step, name, GGML_TYPE_I32);
        std::vector<int32_t> cols(static_cast<size_t>(t->ne[0]));
        std::iota(cols.begin(), cols.end(), n);
        ggml_backend_tensor_set(t, cols.data(), 0, cols.size() * sizeof(int32_t));
    }
}
