#include "ngram_rows_input.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ngram_row_prefetch.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

void NgramHashParams::validate() const
{
    auto fail = [](const std::string& what) {
        throw std::runtime_error("NgramHashParams: " + what);
    };
    if (ngram_size < 2) fail("ngram_size expected >= 2, actual " + std::to_string(ngram_size));
    if (heads_per_ngram == 0) fail("heads_per_ngram expected > 0, actual 0");
    if (multipliers.size() < ngram_size)
        fail("multipliers expected >= " + std::to_string(ngram_size) + " entries, actual " +
             std::to_string(multipliers.size()));
    if (head_offsets.size() < n_heads() || head_vocab_sizes.size() < n_heads())
        fail("head_offsets/head_vocab_sizes expected >= " + std::to_string(n_heads()) +
             " entries, actual " + std::to_string(head_offsets.size()) + "/" +
             std::to_string(head_vocab_sizes.size()));
    if (eos_token < 0) fail("eos_token expected >= 0, actual " + std::to_string(eos_token));
    for (uint32_t h = 0; h < n_heads(); ++h) {
        if (head_vocab_sizes[h] == 0) fail("head_vocab_sizes[" + std::to_string(h) + "] expected > 0, actual 0");
        if (head_offsets[h] + head_vocab_sizes[h] > static_cast<uint64_t>(INT32_MAX))
            fail("head " + std::to_string(h) + " row range expected to fit int32, actual end " +
                 std::to_string(head_offsets[h] + head_vocab_sizes[h]));
    }
}

void ngram_hash_token(const NgramHashParams& p, int32_t token, const int32_t* prev,
                      int32_t* rows_out)
{
    const uint32_t n_gram = p.ngram_size;
    int64_t ctx[8];   // ngram_size is 3 for Qwen4; validate() keeps it small in practice
    if (n_gram > 8)
        throw std::runtime_error("ngram_hash_token: ngram_size expected <= 8, actual " + std::to_string(n_gram));
    ctx[0] = token;
    bool cut = false;
    for (uint32_t s = 1; s < n_gram; ++s) {
        const int32_t t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == p.eos_token;
        ctx[s] = cut ? p.eos_token : t;
    }
    for (uint32_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.multipliers[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * p.multipliers[j];
        const uint32_t base = (n - 2) * p.heads_per_ngram;
        for (uint32_t g = 0; g < p.heads_per_ngram; ++g) {
            const uint32_t h = base + g;
            rows_out[h] = static_cast<int32_t>(mixed % p.head_vocab_sizes[h] + p.head_offsets[h]);
        }
    }
}

void NgramHistory::record(uint32_t slot, int64_t kv_row, int32_t token)
{
    auto& v = by_slot.at(slot);
    if (kv_row < 0)
        throw std::runtime_error("NgramHistory::record: kv_row expected >= 0, actual " + std::to_string(kv_row));
    if (v.size() <= static_cast<size_t>(kv_row)) v.resize(static_cast<size_t>(kv_row) + 1, -1);
    v[static_cast<size_t>(kv_row)] = token;
}

int32_t NgramHistory::at(uint32_t slot, int64_t kv_row) const
{
    const auto& v = by_slot.at(slot);
    if (kv_row < 0 || static_cast<size_t>(kv_row) >= v.size()) return -1;
    return v[static_cast<size_t>(kv_row)];
}

void NgramHistory::clone_slot(uint32_t src, uint32_t dst, int64_t n_rows)
{
    const auto& s = by_slot.at(src);
    auto& d = by_slot.at(dst);
    const size_t n = std::min(s.size(), static_cast<size_t>(n_rows < 0 ? 0 : n_rows));
    d.assign(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(n));
}

std::vector<int32_t> plan_ngram_rows(const NgramHashParams& params, const NgramHistory& history,
                                     const std::vector<uint32_t>& slots, const std::vector<int64_t>& kv_rows,
                                     const std::vector<int32_t>& tokens)
{
    const size_t n = tokens.size();
    if (slots.size() != n || kv_rows.size() != n)
        throw std::runtime_error("plan_ngram_rows: slots and kv_rows expected " + std::to_string(n) +
                                 " entries each (one per token), actual " + std::to_string(slots.size()) + " and " +
                                 std::to_string(kv_rows.size()));
    const uint32_t n_heads = params.n_heads();
    std::vector<int32_t> rows(n * n_heads);
    std::vector<int32_t> prev(params.ngram_size - 1);
    for (size_t r = 0; r < n; ++r) {
        for (size_t s = 1; s < params.ngram_size; ++s) {
            const int64_t want = kv_rows[r] - static_cast<int64_t>(s);
            prev[s - 1] = (r >= s && slots[r - s] == slots[r] && kv_rows[r - s] == want)
                              ? tokens[r - s]
                              : history.at(slots[r], want);
        }
        ngram_hash_token(params, tokens[r], prev.data(), rows.data() + r * n_heads);
    }
    return rows;
}

void NgramRowsInput::set_input(const StepContext& step)
{
    ggml_tensor* t = require_tensor(step, slot_, GGML_TYPE_I32);
    const size_t n = step.n_rows();
    const uint32_t n_heads = params_.n_heads();
    if (static_cast<size_t>(t->ne[0]) != n * n_heads)
        throw std::runtime_error("NgramRowsInput: slot 'ngram_rows' expected " + std::to_string(n * n_heads) +
                                 " entries (n_heads × rows), actual " + std::to_string(t->ne[0]));

    std::vector<uint32_t> slots(n);
    std::vector<int64_t>  kv_rows(n);
    for (size_t r = 0; r < n; ++r) {
        slots[r]   = step.slots ? (*step.slots)[r] : prefill_slot_;
        kv_rows[r] = step.row_kv(r);
    }

    // 1. This step's tokens are in the cache once it runs: record them first,
    //    so earlier tokens of the same batch are predecessors of later ones.
    for (size_t r = 0; r < n; ++r)
        history_.record(slots[r], kv_rows[r], (*step.tokens)[r]);

    // 2. Hash.
    const std::vector<int32_t> rows = plan_ngram_rows(params_, history_, slots, kv_rows, *step.tokens);
    ggml_backend_tensor_set(t, rows.data(), 0, rows.size() * sizeof(int32_t));
    if (prefetch_) prefetch_->start(rows.data(), rows.size());   // a repeat of an earlier hook's rows is skipped
}
