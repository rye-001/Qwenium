#include "rotated_matrix.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

// OnTheWay rotates in blocks of this many numbers: two blocks of Q4_K, what one SIMD group holds (patches/0020).
constexpr int64_t kBlock = 512;

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("rotated_matrix: " + what + " expected " + expected + ", actual " + actual);
}

int64_t rows_of(const RotatedSource& src) {
    int64_t rows = 0;
    for (const ggml_tensor* m : src.matrices) rows += m->ne[1];
    return rows;
}

bool columns_fit(int64_t n, RotatedRows rows) {
    return n >= 1 && (rows == RotatedRows::Kept ? (n & (n - 1)) == 0 : n % kBlock == 0);
}

void check(const RotatedSource& src, RotatedRows rows) {
    if (src.matrices.empty()) refuse("slot 'matrices'", "at least one", "none");
    const int64_t n = src.matrices[0] ? src.matrices[0]->ne[0] : 0;
    for (const ggml_tensor* m : src.matrices) {
        if (!m) refuse("slot 'matrices'", "tensors", "null");
        if (m->ne[0] != n || m->ne[2] != 1 || !ggml_is_contiguous(m))
            refuse(std::string("tensor '") + m->name + "'", "a contiguous matrix of " + std::to_string(n) + " columns",
                   std::to_string(m->ne[0]) + " x " + std::to_string(m->ne[1]) + " x " + std::to_string(m->ne[2]));
    }
    if (!columns_fit(n, rows))
        refuse("number of columns", rows == RotatedRows::Kept ? "a power of two" : "a multiple of " + std::to_string(kBlock), std::to_string(n));
    if (rows == RotatedRows::OnTheWay && src.matrices.size() != 1)
        refuse("slot 'matrices'", "one matrix when its rows are made on the way", std::to_string(src.matrices.size()));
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

bool rotated_matrix_supported(ggml_backend_t backend, const RotatedSource& src, RotatedRows rows)
{
    if (!backend) return false;
    if (!src.matrices.empty() && src.matrices[0] && !columns_fit(src.matrices[0]->ne[0], rows)) return false;
    check(src, rows);
    ggml_context* ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    const int64_t n = src.matrices[0]->ne[0], m = rows_of(src);
    ggml_tensor* scales = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, m);
    ggml_tensor* w = rows == RotatedRows::Kept ? ggml_new_tensor_2d(ctx, GGML_TYPE_I8, n, m)
                                               : ggml_rot_rows(ctx, src.matrices[0], scales, static_cast<int>(kBlock));
    ggml_tensor* op = ggml_mul_mat_rot(ctx, w, scales, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 2), src.part_rows.data(),
                                       static_cast<int>(src.part_rows.size()),
                                       static_cast<int>(rows == RotatedRows::Kept ? n : kBlock));
    bool ok = ggml_backend_supports_op(backend, op);
    if (rows == RotatedRows::OnTheWay)
        ok = ok && ggml_backend_supports_op(backend, w) &&
             ggml_backend_supports_op(backend, ggml_rot_row_scales(ctx, src.matrices[0], static_cast<int>(kBlock)));
    ggml_free(ctx);
    return ok;
}

std::vector<ggml_tensor*> build_rotated_mul_mat(ggml_context* ctx, const RotatedMatrix& m, ggml_tensor* x)
{
    if (!m) refuse("matrix", "set", "empty");
    const int64_t n = m.w ? m.w->ne[0] : m.from->ne[0], T = x->ne[1];
    if (x->ne[0] != n) refuse("numbers per token", std::to_string(n), std::to_string(x->ne[0]));
    ggml_tensor* w   = m.w ? m.w : ggml_rot_rows(ctx, m.from, m.scales, static_cast<int>(kBlock));
    ggml_tensor* all = ggml_mul_mat_rot(ctx, w, m.scales, x, m.part_rows.data(), static_cast<int>(m.part_rows.size()),
                                        static_cast<int>(m.w ? n : kBlock));
    std::vector<ggml_tensor*> out;
    size_t at = 0;
    for (const int32_t rows : m.part_rows) {
        out.push_back(ggml_view_2d(ctx, all, rows, T, ggml_row_size(all->type, rows), at));
        at += ggml_row_size(all->type, rows * T);
    }
    return out;
}

RotatedMatrices::RotatedMatrices(ggml_backend_t backend, const std::vector<RotatedSource>& sources, RotatedRows rows)
{
    for (const RotatedSource& s : sources) check(s, rows);
    ctx_ = ggml_init({(2 * sources.size() + 1) * ggml_tensor_overhead(), nullptr, true});
    for (const RotatedSource& s : sources) {
        RotatedMatrix m;
        if (rows == RotatedRows::Kept) m.w    = ggml_new_tensor_2d(ctx_, GGML_TYPE_I8, s.matrices[0]->ne[0], rows_of(s));
        else                           m.from = s.matrices[0];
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
    if (rows == RotatedRows::Kept) keep_rows(sources);
    else                           count_scales(backend);
}

void RotatedMatrices::count_scales(ggml_backend_t backend)
{
    for (const RotatedMatrix& m : all_) {   // one graph per matrix: short GPU work, whatever the model's size
        ggml_context* ctx = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
        ggml_cgraph*  gf  = ggml_new_graph(ctx);
        ggml_tensor*  s   = ggml_rot_row_scales(ctx, m.from, static_cast<int>(kBlock));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, s, m.scales));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        const ggml_status status = buf ? ggml_backend_graph_compute(backend, gf) : GGML_STATUS_ALLOC_FAILED;
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (status != GGML_STATUS_SUCCESS)
            refuse(std::string("scales of tensor '") + m.from->name + "'", "counted", ggml_status_to_string(status));
    }
}

void RotatedMatrices::keep_rows(const std::vector<RotatedSource>& sources)
{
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
