#include "rotated_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("rotated_matrix: " + what + " expected " + expected + ", actual " + actual);
}

int64_t rows_of(const RotatedSource& src) {
    int64_t rows = 0;
    for (const ggml_tensor* m : src.matrices) rows += m->ne[1];
    return rows;
}

void check(const RotatedSource& src) {
    if (src.matrices.empty()) refuse("slot 'matrices'", "at least one", "none");
    const int64_t n = src.matrices[0] ? src.matrices[0]->ne[0] : 0;
    for (const ggml_tensor* m : src.matrices) {
        if (!m) refuse("slot 'matrices'", "tensors", "null");
        if (m->ne[0] != n || m->ne[2] != 1 || !ggml_is_contiguous(m))
            refuse(std::string("tensor '") + m->name + "'", "a contiguous matrix of " + std::to_string(n) + " columns",
                   std::to_string(m->ne[0]) + " x " + std::to_string(m->ne[1]) + " x " + std::to_string(m->ne[2]));
    }
    if (n < 1 || (n & (n - 1))) refuse("number of columns", "a power of two", std::to_string(n));
    if (src.part_rows.empty() || src.part_rows.size() > GGML_MUL_MAT_ROT_MAX_PARTS)
        refuse("slot 'part_rows'", "1 to " + std::to_string(GGML_MUL_MAT_ROT_MAX_PARTS) + " entries", std::to_string(src.part_rows.size()));
    const int64_t parts = std::accumulate(src.part_rows.begin(), src.part_rows.end(), int64_t{0});
    if (parts != rows_of(src)) refuse("sum of 'part_rows'", std::to_string(rows_of(src)), std::to_string(parts));
}

// v times the Hadamard matrix over sqrt(n), in place.
void rotate(float* v, int64_t n) {
    for (int64_t h = 1; h < n; h *= 2)
        for (int64_t i = 0; i < n; i += 2 * h)
            for (int64_t j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (int64_t i = 0; i < n; ++i) v[i] *= s;
}

template <typename F>
void on_all_cores(int64_t n, F f) {
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(n, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    for (int64_t w = 0; w < workers; ++w) threads.emplace_back([=] { f(n * w / workers, n * (w + 1) / workers); });
    for (std::thread& t : threads) t.join();
}

}  // namespace

bool rotated_matrix_supported(ggml_backend_t backend, const RotatedSource& src)
{
    if (!backend) return false;
    if (!src.matrices.empty() && src.matrices[0] && (src.matrices[0]->ne[0] & (src.matrices[0]->ne[0] - 1))) return false;
    check(src);
    ggml_context* ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    const int64_t n = src.matrices[0]->ne[0], rows = rows_of(src);
    ggml_tensor* op = ggml_mul_mat_rot(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_I8, n, rows), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows),
                                       ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 2), src.part_rows.data(),
                                       static_cast<int>(src.part_rows.size()));
    const bool ok = ggml_backend_supports_op(backend, op);
    ggml_free(ctx);
    return ok;
}

std::vector<ggml_tensor*> build_rotated_mul_mat(ggml_context* ctx, const RotatedMatrix& m, ggml_tensor* x)
{
    if (!m) refuse("matrix", "set", "empty");
    if (x->ne[0] != m.w->ne[0]) refuse("numbers per token", std::to_string(m.w->ne[0]), std::to_string(x->ne[0]));
    const int64_t T = x->ne[1];
    ggml_tensor* all = ggml_mul_mat_rot(ctx, m.w, m.scales, x, m.part_rows.data(), static_cast<int>(m.part_rows.size()));
    std::vector<ggml_tensor*> out;
    size_t at = 0;
    for (const int32_t rows : m.part_rows) {
        out.push_back(ggml_view_2d(ctx, all, rows, T, ggml_row_size(all->type, rows), at));
        at += ggml_row_size(all->type, rows * T);
    }
    return out;
}

RotatedMatrices::RotatedMatrices(ggml_backend_t backend, const std::vector<RotatedSource>& sources)
{
    for (const RotatedSource& s : sources) check(s);
    ctx_ = ggml_init({(2 * sources.size() + 1) * ggml_tensor_overhead(), nullptr, true});
    for (const RotatedSource& s : sources) {
        RotatedMatrix m;
        m.w         = ggml_new_tensor_2d(ctx_, GGML_TYPE_I8, s.matrices[0]->ne[0], rows_of(s));
        m.scales    = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, rows_of(s));
        m.part_rows = s.part_rows;
        all_.push_back(std::move(m));
    }
    if (sources.empty()) return;
    buf_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
    if (!buf_) {
        ggml_free(ctx_);
        refuse("buffer", "allocated", "null");
    }

    std::vector<uint8_t> raw;
    std::vector<int8_t>  ints;
    std::vector<float>   scales;
    for (size_t i = 0; i < sources.size(); ++i) {
        const int64_t n = all_[i].w->ne[0];
        int64_t row0 = 0;
        for (const ggml_tensor* src : sources[i].matrices) {
            const int64_t rows = src->ne[1];
            const size_t  row_size = ggml_row_size(src->type, n);
            const auto    to_float = ggml_get_type_traits(src->type)->to_float;
            if (src->type != GGML_TYPE_F32 && !to_float)
                refuse(std::string("type of tensor '") + src->name + "'", "one ggml can unpack", ggml_type_name(src->type));
            raw.resize(ggml_nbytes(src));
            ints.resize(static_cast<size_t>(n * rows));
            scales.resize(static_cast<size_t>(rows));
            ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
            on_all_cores(rows, [&, n](int64_t a, int64_t b) {
                std::vector<float> v(static_cast<size_t>(n));
                for (int64_t r = a; r < b; ++r) {
                    const uint8_t* from = raw.data() + static_cast<size_t>(r) * row_size;
                    if (src->type == GGML_TYPE_F32) std::memcpy(v.data(), from, row_size);
                    else                            to_float(from, v.data(), n);
                    rotate(v.data(), n);
                    float largest = 0.0f;
                    for (const float f : v) largest = std::max(largest, std::fabs(f));
                    const float to_int = largest > 0.0f ? 127.0f / largest : 0.0f;
                    scales[r] = largest / 127.0f;
                    int8_t* to = ints.data() + r * n;
                    for (int64_t k = 0; k < n; ++k) to[k] = static_cast<int8_t>(std::lrint(v[k] * to_int));
                }
            });
            ggml_backend_tensor_set(all_[i].w, ints.data(), static_cast<size_t>(row0 * n), ints.size());
            ggml_backend_tensor_set(all_[i].scales, scales.data(), static_cast<size_t>(row0) * sizeof(float), scales.size() * sizeof(float));
            row0 += rows;
        }
    }
}

RotatedMatrices::~RotatedMatrices()
{
    if (buf_) ggml_backend_buffer_free(buf_);
    if (ctx_) ggml_free(ctx_);
}

size_t RotatedMatrices::bytes() const { return buf_ ? ggml_backend_buffer_get_size(buf_) : 0; }
