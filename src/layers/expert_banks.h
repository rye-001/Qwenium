#pragma once
// expert_banks.h — the small interface the MoE builders see when the experts
// of a layer do not all live in GPU memory (--expert-cache-gb).
//
// Responsibility: say, for one layer of one pass, WHICH tensor holds the expert
//   weights the pass reads. The model keeps its own expert tensors as shape-only
//   stubs (no data); a builder asks the banks for the operand that stands in for
//   one of them. engine/ExpertStore implements this; layers/ must not depend on
//   engine/, so this header is all a builder knows of it.
// The two operands, chosen at graph build from the number of expert ids the pass
//   routes (n_tokens * top_k):
//   - cache: a tensor with ne[2] = cache_places(il) places; the ids the builder
//     passes to ggml_mul_mat_id are cache PLACES, written by the store after the
//     router has chosen (see the "moe_slot.<il>" tensor, moe.h).
//   - layer buffer: a tensor with ne[2] = n_experts, filled before the experts
//     run — with the WHOLE layer, or, for a pass of a few tokens, with only the
//     experts the pass routes to, each at its real index (the store decides
//     which at run time; the builder sees the same operand either way). The ids
//     stay the real expert ids.
//   Both have the stub's type and ne[0], ne[1], so a builder takes shapes from
//   the operand (Gemma's gate/up views must use ne[2] of what they are given,
//   not the configured expert count).
// Invariants:
//   - uses_cache(il, n_ids) is a pure function of its arguments: the store
//     decides again from the shape of the ids tensor at run time and must reach
//     the same answer the builder did.
//   - Without banks (a null pointer in the builder) nothing here is touched and
//     the graph is the one the engine built before this interface existed.
// Unit test: tests/unit/test_expert_store.cpp

#include <cstdint>

struct ggml_tensor;

namespace qinf::layers {

class IExpertBanks {
public:
    virtual ~IExpertBanks() = default;

    // Does this layer's expert weights come from the banks?
    virtual bool serves(int il) const = 0;

    // Experts the layer's cache holds.
    virtual int cache_places(int il) const = 0;

    // Does a pass routing `n_ids` expert ids use the cache (true) or the
    // whole-layer buffer (false)?
    virtual bool uses_cache(int il, int64_t n_ids) const = 0;

    // The tensor to give ggml_mul_mat_id in place of the model's stub `w` of
    // layer `il`. Fail-loud when `w` is not one of the layer's expert tensors.
    virtual ggml_tensor* operand(int il, const ggml_tensor* w, int64_t n_ids) const = 0;
};

}  // namespace qinf::layers
