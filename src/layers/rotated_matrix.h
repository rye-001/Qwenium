#pragma once
// rotated_matrix.h — products of ordinary matrices in whole numbers, for reading prompts.
//
// A product W·x is also (W·H)·(H·x), H the Hadamard matrix over sqrt(n), H·H = 1. Rotated like that,
// neither side has a few numbers that stick out, so both can be rounded to 8 bits: W once at load,
// with one scale per row, x in the kernel (ggml_mul_mat_rot, patches/0018). The M5's matrix units
// multiply 8-bit whole numbers about 1.6 times as fast as F16, and nothing has to be unpacked.
//
// Where the rows of W·H come from (RotatedRows):
//   Kept      a second copy in memory, a byte per weight. For a few GB of matrices (Qwen4).
//   OnTheWay  made from the Q4_K or Q4_1 matrix for every product and forgotten again (ggml_rot_rows, patches/0020, 0022):
//             a graph's largest matrix as scratch, plus the scales (4 bytes a row). For a dense model, whose
//             copies would not fit (Muse: 28 GB). It pays when some 160 tokens or more share the work.
//
// Not the numbers of ggml_mul_mat: the result is off by about 5e-3 (F16 weights: 4e-4). Good for the
// input projections of a layer. NOT for a projection whose result is a small sum of large parts: the
// output projections of Qwen4 (ssm_out, attn_output) come out 4 to 7 % off.
//
// Contract: the source matrices are read once, in the constructor, and stay what every other pass uses.
// Matrices that multiply the same x can be stacked (Kept): x is then rotated once, and each has its own result.
//
// Cross-family: nothing here knows a model. Any projection [n, rows] with a multiple of 64 rows fits, n = 512 or
// 2048 when Kept, any multiple of 512 up to 20,480 OnTheWay; a recipe that does not ask for it builds the graph
// it always built.
//
// Unit test: tests/unit/test_rotated_matrix.cpp

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

enum class RotatedRows { Kept, OnTheWay };

struct RotatedMatrix {
    ggml_tensor*         w      = nullptr;  // Kept: I8 [n, rows], the rows of W·H, each over its scale
    ggml_tensor*         from   = nullptr;  // OnTheWay: the matrix itself; `w` is null
    ggml_tensor*         scales = nullptr;  // F32 [rows]
    std::vector<int32_t> part_rows;         // rows of each result

    explicit operator bool() const { return scales != nullptr; }
};

// What one layer of a hybrid recipe can keep twice; empty members are read the usual way.
struct RotatedLayer {
    RotatedMatrix attn;           // DeltaNet: qkv, z.  Attention: q (with its gate), k, v
    RotatedMatrix shexp_gate_up;  // shared expert: gate, up
    RotatedMatrix shexp_down;
};

// The matrices of one x, rows stacked in this order. part_rows says how the rows are handed out as
// results; it may cut a matrix (a merged qkv + z tensor), its sum is the number of all rows.
struct RotatedSource {
    std::vector<ggml_tensor*> matrices;         // each [n, rows_i], any type ggml can unpack; OnTheWay: one
    std::vector<int32_t>            part_rows;
};

// Can `backend` run this product? On Metal: GPUs with matrix units (M5 on), and OnTheWay only from Q4_K and Q4_1. False, not
// a refusal, for a number of columns that does not fit (no power of two when Kept, no multiple of 512 OnTheWay).
bool rotated_matrix_supported(ggml_backend_t backend, const RotatedSource& src, RotatedRows rows = RotatedRows::Kept);

// The results of m's parts for x [n, T], F32 [part_rows[i], T] each.
std::vector<ggml_tensor*> build_rotated_mul_mat(ggml_context* ctx, const RotatedMatrix& m, ggml_tensor* x);

// Owns what is kept: the second copies (one byte per weight) with their scales, or the scales alone.
class RotatedMatrices {
public:
    // Kept: reads, rotates and rounds every source (on all cores; about a second per GB).
    // OnTheWay: counts the scales on the backend, one matrix at a time.
    RotatedMatrices(ggml_backend_t backend, const std::vector<RotatedSource>& sources, RotatedRows rows = RotatedRows::Kept);
    ~RotatedMatrices();
    RotatedMatrices(const RotatedMatrices&) = delete;
    RotatedMatrices& operator=(const RotatedMatrices&) = delete;

    const RotatedMatrix& at(size_t i) const { return all_.at(i); }   // of sources[i]
    size_t size() const { return all_.size(); }
    size_t bytes() const;

private:
    void keep_rows(const std::vector<RotatedSource>& sources);
    void count_scales(ggml_backend_t backend);

    ggml_context*              ctx_ = nullptr;
    ggml_backend_buffer_t      buf_ = nullptr;
    std::vector<RotatedMatrix> all_;
};
