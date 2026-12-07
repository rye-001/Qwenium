#include "ngram_rows_input.h"

#include "ggml.h"
#include "ggml-backend.h"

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

void NgramRowsInput::set_input(const StepContext& step)
{
    ggml_tensor* t = require_tensor(step, slot_, GGML_TYPE_I32);
    const size_t n = step.n_rows();
    const uint32_t n_heads = params_.n_heads();
    if (static_cast<size_t>(t->ne[0]) != n * n_heads)
        throw std::runtime_error("NgramRowsInput: slot 'ngram_rows' expected " + std::to_string(n * n_heads) +
                                 " entries (n_heads × rows), actual " + std::to_string(t->ne[0]));

    auto slot_of = [&](size_t r) -> uint32_t {
        return step.slots ? (*step.slots)[r] : prefill_slot_;
    };

    // 1. This step's tokens are in the cache once it runs: record them first,
    //    so earlier tokens of the same batch are predecessors of later ones.
    for (size_t r = 0; r < n; ++r)
        history_.record(slot_of(r), step.row_kv(r), (*step.tokens)[r]);

    // 2. Hash.
    std::vector<int32_t> rows(n * n_heads);
    std::vector<int32_t> prev(params_.ngram_size - 1);
    for (size_t r = 0; r < n; ++r) {
        const uint32_t slot = slot_of(r);
        const int64_t  kv   = step.row_kv(r);
        for (size_t s = 1; s < params_.ngram_size; ++s)
            prev[s - 1] = history_.at(slot, kv - static_cast<int64_t>(s));
        ngram_hash_token(params_, (*step.tokens)[r], prev.data(), rows.data() + r * n_heads);
    }
    ggml_backend_tensor_set(t, rows.data(), 0, rows.size() * sizeof(int32_t));
}
