#include "attn_mask_input.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

void AttnMaskInput::set_input(const StepContext& step) {
    ggml_tensor* t = require_tensor(step, slot_.c_str(), GGML_TYPE_F32);

    const uint32_t n_kv   = static_cast<uint32_t>(t->ne[0]);
    const size_t   n_rows = step.n_rows();

    if (first_rows_.size() > 1 && first_rows_.size() != n_rows)
        throw std::runtime_error("AttnMaskInput: slot '" + slot_ + "' first_rows: expected 1 or " + std::to_string(n_rows) +
                                 " entries, actual " + std::to_string(first_rows_.size()));

    // Bidirectional image span (absolute positions), disabled when bidi_len_==0.
    const bool    has_bidi  = (bidi_len_ > 0) && (bidi_start_ >= 0);
    const int64_t span_lo   = bidi_start_;
    const int64_t span_hi   = bidi_start_ + static_cast<int64_t>(bidi_len_);  // exclusive

    // Filled and uploaded a block of rows at a time through one bounded host
    // buffer. A whole n_kv x n_rows buffer per call grew with the position on
    // chunked prefill ((pos + 2048) x 2048 floats, ~0.7 GB at 85 K), and the
    // allocator kept every freed block because the next one was larger: ~14 GB
    // of host heap after one cold 85 K prompt (2026-12-07, Qwen3.8-9B).
    // Same bytes, same layout; at most kBlockFloats floats live at once.
    constexpr size_t kBlockFloats = size_t{4} << 20;  // 16 MiB of F32
    const size_t rows_per_block =
        std::max<size_t>(1, kBlockFloats / std::max<uint32_t>(n_kv, 1));
    std::vector<float> block(std::min(n_rows, rows_per_block) * static_cast<size_t>(n_kv));
    for (size_t r = 0; r < n_rows; ++r) {
        float* row = block.data() + (r % rows_per_block) * n_kv;
        const int64_t q_pos = step.row_pos(r);
        // `j` indexes KV ROWS, so the causal and window tests must compare it
        // against this query's ROW, not its rope position. The two are the same
        // number for every recipe that has not written an image span under
        // M-RoPE (kv_base < 0 ⇒ row_kv == row_pos), so this is a no-op there —
        // but after an image the position lags the row count badly, and
        // comparing against the position masks off most of the image.
        const int64_t q_row = step.row_kv(r);
        const bool q_in_span = has_bidi && q_pos >= span_lo && q_pos < span_hi;
        const int64_t first = first_rows_.empty() ? 0 : first_rows_[first_rows_.size() == 1 ? 0 : r];
        for (uint32_t col = 0; col < n_kv; ++col) {
            const int64_t j = first + col;
            const bool causal = (j <= q_row);
            const bool in_win = (window_ == 0) ||
                                (q_row - j <
                                 static_cast<int64_t>(window_));
            // Both query and key inside the image span => attend regardless of
            // causal order or window (image tokens see the whole image). Every
            // other pair keeps the standard causal+window rule.
            const bool j_in_span = has_bidi &&
                                   j >= span_lo &&
                                   j < span_hi;
            const bool allow = (q_in_span && j_in_span) || (causal && in_win);
            row[col] = allow ? 0.0f : -INFINITY;
        }
        // Upload when the block is full or this is the last row.
        if ((r + 1) % rows_per_block == 0 || r + 1 == n_rows) {
            const size_t first = r - (r % rows_per_block);
            const size_t count = r + 1 - first;
            ggml_backend_tensor_set(t, block.data(), first * n_kv * sizeof(float),
                                    count * n_kv * sizeof(float));
        }
    }
}
