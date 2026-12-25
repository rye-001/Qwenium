#pragma once
// short_list_file.h — the small copy of an output matrix, read from its own GGUF (--short-list).
//
// The file is made for ONE model file (scripts/make_short_list.cpp): its tensors approximate that file's output
// matrix, and it carries a fingerprint of it. Another quant of the same model is refused, not approximated.
//   short_list.down.weight   F16  [n_embd, directions]
//   short_list.rough.weight  Q4_0 [directions, n_vocab]
//   short_list.margin.weight F32  [n_vocab]
//   short_list.output_matrix  string  fingerprint (output_matrix_fingerprint)
// Owns the tensors on `backend`; whoever gets head() must not outlive it.
// Unit test: tests/unit/test_short_list_file.cpp

#include "../layers/short_list_head.h"

#include <cstddef>
#include <string>

// Type, shape and 64 rows of the matrix, hashed: enough to tell two files apart, not a checksum.
std::string output_matrix_fingerprint(const ggml_tensor* output);

class ShortListFile {
public:
    // Throws when the file does not fit `output`.
    ShortListFile(const std::string& path, ggml_backend_t backend, const ggml_tensor* output);
    ~ShortListFile();
    ShortListFile(const ShortListFile&) = delete;
    ShortListFile& operator=(const ShortListFile&) = delete;

    static constexpr int32_t kListWords = 4096;   // per token; see tests and docs/architecture.md for how it was chosen
    ShortListHead head() const { return head_; }
    size_t bytes() const { return ggml_backend_buffer_get_size(buffer_); }

private:
    ggml_context*         ctx_    = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ShortListHead         head_;
};
