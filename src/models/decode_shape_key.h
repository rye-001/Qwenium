#pragma once
// decode_shape_key.h — what a recipe says about the SHAPE of its decode graph.
//
// Responsibility: a plain list of integers a recipe computes from one decode
//   step (slots, positions, its own state). Two steps with equal keys (and the
//   same active-slot set) build graphs of identical topology and tensor shapes,
//   so a graph built and allocated for one can be recomputed for the other
//   after only its input VALUES are refilled. DecodeGraphCache keys on
//   {slot set, DecodeShapeKey}; it never inspects the integers.
//   Qwen 3.5/3.6/Gemma 3: one entry, the bucketed n_kv. Qwen4: the QSA plan's
//   sizes (n_tokens, n_new, n_pool, n_top, tail_len, ...) — exact, no padding.
// NOT for: per-step VALUES (tokens, positions, KV rows, QSA row lists). Those
//   are refilled into the retained graph and must not be in the key.
// Unit test: tests/unit/test_decode_shape_key.cpp

#include <cstdint>
#include <string>
#include <vector>

struct DecodeShapeKey {
    std::vector<int64_t> v;

    bool operator==(const DecodeShapeKey& o) const { return v == o.v; }
    bool operator!=(const DecodeShapeKey& o) const { return v != o.v; }

    // "[a, b, c]" — for fail-loud messages.
    std::string describe() const {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ", ";
            s += std::to_string(v[i]);
        }
        return s + "]";
    }
};
