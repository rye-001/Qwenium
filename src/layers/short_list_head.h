#pragma once
// short_list_head.h — the output matrix for a few words only: a small copy of it picks them.
//
// Multiplying a state with all rows of the output matrix (one per word) is one of the largest single
// reads of a check pass. A draw needs only the best few words. So every word gets a rough score from a
// small copy of the matrix — the state seen from `directions` fixed directions, that many numbers per
// word — and only the words with the best rough scores are scored by the matrix itself.
// The small copy is not equally wrong for all words, so each has a margin of its own on top of its rough score:
// a word is left out only when even that much more would not bring it into the list. Without margins the list goes by
// the rough scores alone: enough for a drafter, whose missed word costs a guess and never a token.
//
// Contract: `scores` are the numbers of the whole head for those words (same product, last digits may
// differ). `rough`, margin included, differs from them by an offset per token and an error; both can be measured
// on the list (sampling/score_rows.h), which is how a caller tells that a list may miss a word it needs.
// NOT for: whoever needs every word's score (a grammar mask, a sampler without top_k).
//
// Cross-family: nothing here knows a model. Any head that is one matrix on a normed state fits; the
// small copy is made for one file's output matrix.
//
// Unit test: tests/unit/test_short_list_head.cpp

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

struct ShortListHead {
    ggml_tensor* down   = nullptr;  // F16 [n_embd, directions]
    ggml_tensor* rough  = nullptr;  // [directions, n_vocab], any type ggml_mul_mat takes
    ggml_tensor* margin = nullptr;  // F32 [n_vocab]; null = none
    int32_t      n_list = 0;        // words per token

    explicit operator bool() const { return rough != nullptr; }
};

struct ShortListScores {
    ggml_tensor* ids    = nullptr;  // I32 [n_list, n_tokens], in no useful order
    ggml_tensor* rough  = nullptr;  // F32 [n_list, n_tokens]
    ggml_tensor* scores = nullptr;  // F32 [n_list, n_tokens]
};

// Can `backend` score listed rows of `output` (ggml_mul_mat_rows, patches/0019)?
bool short_list_supported(ggml_backend_t backend, const ggml_tensor* output);

// `cur`: the normed states, F32 [n_embd, n_tokens]. `output`: the output matrix [n_embd, n_vocab].
ShortListScores build_short_list_head(ggml_context* ctx, const ShortListHead& head, ggml_tensor* output, ggml_tensor* cur);
