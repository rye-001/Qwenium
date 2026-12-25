// make_short_list.cpp — makes the small copy of a model's output matrix that qwenium-server takes as --short-list.
//
//   make-short-list MODEL.gguf OUT.gguf DIRECTIONS TOKENS_PER_TEXT TEXT.txt...
//
// The model reads the texts; what counts is the second moment C of the states its output matrix multiplies (one per
// position), nothing of the texts goes into the file. With S = C^(1/2), W the output matrix without its mean row (the
// same for every word, so it changes no order) and U the main directions of S W'W S, a word's rough score for a state x
// is  A_word · (B x),  A = W S U  (4 bits),  B = U' S^-1  (F16): of all pairs of that size the one whose scores are off
// least for such states. Without the weighting by S the same number of directions keeps about half as much.
// What is left out of a word's row gives its error size r = sqrt(R_word C R_word'); a word's margin is kMargin of them.
// Use texts like the ones the model will write; about 10,000 positions are enough. 256 to 2,048 directions, in steps of
// 32; 768 of 2,048 for Qwen4-35B-A3B (docs/architecture.md, "Short list").
// Needs Apple's Accelerate (the eigenvectors); one model in memory.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "engine/model.h"
#include "gguf.h"
#include "loader/tokenizer.h"
#include "models/forward_pass_base.h"
#include "models/model_registry.h"
#include "models/short_list_file.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Matrix = std::vector<float>;   // row after row

// Error sizes on top of every word's rough score. 2 left out one word that could be drawn in 24,205 places (0: four
// times), and that list showed it (kShortListRoom); 3 is no better and doubts more lists.
constexpr float kMargin = 2.0f;

// The states of a pass: the input of the "logits" product.
bool read_states(ggml_tensor* t, bool ask, void* to) {
    const bool head = std::strcmp(t->name, "logits") == 0;
    if (ask || !head) return ask ? head : true;
    Matrix& states = *static_cast<Matrix*>(to);
    states.resize(static_cast<size_t>(ggml_nelements(t->src[1])));
    ggml_backend_tensor_get(t->src[1], states.data(), 0, states.size() * sizeof(float));
    return true;
}

// c = a · b for n x n matrices.
Matrix product(const Matrix& a, const Matrix& b, int n, bool a_transposed = false) {
    Matrix c(a.size());
    cblas_sgemm(CblasRowMajor, a_transposed ? CblasTrans : CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, a.data(), n, b.data(), n, 0.0f, c.data(), n);
    return c;
}

void mirror(Matrix& a, int n) {   // the upper half onto the lower
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) a[static_cast<size_t>(i) * n + j] = a[static_cast<size_t>(j) * n + i];
}

// Eigenvectors of a symmetric matrix as rows, eigenvalues rising.
std::vector<float> eigen(Matrix& a, int size) {
    __LAPACK_int n = size, lwork = -1, liwork = -1, info = 0, isize = 0;
    std::vector<float> values(static_cast<size_t>(size));
    float wsize = 0.0f;
    ssyevd_("V", "U", &n, a.data(), &n, values.data(), &wsize, &lwork, &isize, &liwork, &info);
    lwork = static_cast<__LAPACK_int>(wsize);
    liwork = isize;
    std::vector<float> work(static_cast<size_t>(lwork));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(liwork));
    ssyevd_("V", "U", &n, a.data(), &n, values.data(), work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) throw std::runtime_error("make-short-list: eigenvectors expected to converge, actual LAPACK info " + std::to_string(info));
    return values;
}

// V' diag(values^power) V for eigenvectors V in rows.
Matrix power(const Matrix& vectors, const std::vector<float>& values, float exponent, int n) {
    Matrix scaled = vectors;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) scaled[static_cast<size_t>(i) * n + j] *= std::pow(values[static_cast<size_t>(i)], exponent);
    return product(vectors, scaled, n, /*a_transposed=*/true);
}

int run(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: make-short-list MODEL.gguf OUT.gguf DIRECTIONS TOKENS_PER_TEXT TEXT.txt...\n");
        return 2;
    }
    const int k = std::atoi(argv[3]), per_text = std::atoi(argv[4]);
    if (k < 32 || k % 32 != 0) throw std::runtime_error("make-short-list: DIRECTIONS expected a multiple of 32, actual " + std::string(argv[3]));

    Model model;
    register_builtin_models();
    model.load_metadata(argv[1]);
    model.load_tensors();
    const ggml_tensor* output = model.get_output_weight() ? model.get_output_weight() : model.get_token_embedding_weight();
    const int n = static_cast<int>(output->ne[0]), words = static_cast<int>(output->ne[1]);
    if (k > n) throw std::runtime_error("make-short-list: DIRECTIONS expected at most " + std::to_string(n) + ", actual " + std::to_string(k));

    // 1. The second moment of the states.
    constexpr int kChunk = 256;
    Matrix c(static_cast<size_t>(n) * n), states;
    size_t positions = 0;
    {
        const uint32_t ctx = static_cast<uint32_t>((per_text + kChunk - 1) / kChunk * kChunk);
        auto fp = create_forward_pass(model, &model.get_metadata(), ctx, 1, GGML_TYPE_F16);
        ggml_backend_sched_t sched = model.get_scheduler();
        const Tokenizer tokenizer(&model.get_metadata());
        fp->set_slice_prefill_head(false);
        ggml_backend_sched_set_eval_callback(sched, read_states, &states);
        for (int a = 5; a < argc; ++a) {
            std::ifstream in(argv[a]);
            if (!in) throw std::runtime_error(std::string("make-short-list: text '") + argv[a] + "' expected readable, actual not");
            std::stringstream text;
            text << in.rdbuf();
            const std::vector<int32_t> tokens = tokenizer.encode(text.str());
            const int have = std::min<int>(per_text, static_cast<int>(tokens.size()));
            fp->clear_slot(0);
            for (int at = 0; at < have; at += kChunk) {
                const int m = std::min(kChunk, have - at);
                fp->run_prefill({tokens.begin() + at, tokens.begin() + at + m}, at, 0, sched);
                if (states.size() != static_cast<size_t>(m) * n)
                    throw std::runtime_error("make-short-list: states expected " + std::to_string(m) + " x " + std::to_string(n) +
                                             ", actual " + std::to_string(states.size()) + " numbers");
                cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, n, m, 1.0f, states.data(), n, 1.0f, c.data(), n);
                positions += static_cast<size_t>(m);
            }
            std::printf("%s: %d positions\n", argv[a], have);
        }
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    }
    if (positions == 0) throw std::runtime_error("make-short-list: texts expected at least one token, actual none");
    mirror(c, n);
    for (float& x : c) x /= static_cast<float>(positions);
    const Matrix moment = c;
    double trace = 0.0;
    for (int i = 0; i < n; ++i) trace += c[static_cast<size_t>(i) * n + i];
    for (int i = 0; i < n; ++i) c[static_cast<size_t>(i) * n + i] += static_cast<float>(0.05 * trace / n);   // directions the texts hardly use
    const std::vector<float> moments = eigen(c, n);
    const Matrix s = power(c, moments, 0.5f, n), s_inverse = power(c, moments, -0.5f, n);

    // 2. The output matrix without its mean row, and the main directions.
    Matrix w(static_cast<size_t>(words) * n);
    {
        std::vector<uint8_t> raw(ggml_nbytes(output));
        ggml_backend_tensor_get(output, raw.data(), 0, raw.size());
        const auto to_float = ggml_get_type_traits(output->type)->to_float;
        for (int r = 0; r < words; ++r) {
            const uint8_t* from = raw.data() + static_cast<size_t>(r) * output->nb[1];
            float* to = &w[static_cast<size_t>(r) * n];
            if (output->type == GGML_TYPE_F32) std::memcpy(to, from, static_cast<size_t>(n) * sizeof(float));
            else to_float(from, to, n);
        }
        std::vector<double> mean(static_cast<size_t>(n));
        for (int r = 0; r < words; ++r)
            for (int j = 0; j < n; ++j) mean[static_cast<size_t>(j)] += w[static_cast<size_t>(r) * n + j] / static_cast<double>(words);
        for (int r = 0; r < words; ++r)
            for (int j = 0; j < n; ++j) w[static_cast<size_t>(r) * n + j] -= static_cast<float>(mean[static_cast<size_t>(j)]);
    }
    Matrix g(static_cast<size_t>(n) * n);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, n, words, 1.0f, w.data(), n, 0.0f, g.data(), n);
    mirror(g, n);
    Matrix u = product(s, product(g, s, n), n);
    mirror(u, n);
    const std::vector<float> strength = eigen(u, n);
    double kept = 0.0, all = 0.0;
    for (int i = 0; i < n; ++i) (i >= n - k ? kept : all) += strength[static_cast<size_t>(i)];
    all += kept;

    // 3. The two tensors; the strongest directions are the last rows of u.
    const float* top = &u[static_cast<size_t>(n - k) * n];
    Matrix down(static_cast<size_t>(k) * n), up(static_cast<size_t>(k) * n), rough(static_cast<size_t>(words) * k);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, n, n, 1.0f, top, n, s_inverse.data(), n, 0.0f, down.data(), n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, k, n, n, 1.0f, top, n, s.data(), n, 0.0f, up.data(), n);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, words, k, n, 1.0f, w.data(), n, up.data(), n, 0.0f, rough.data(), k);

    const size_t bytes = ggml_row_size(GGML_TYPE_F16, n) * static_cast<size_t>(k) +
                         (ggml_row_size(GGML_TYPE_Q4_0, k) + sizeof(float)) * static_cast<size_t>(words);
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({bytes + 6 * ggml_tensor_overhead(), nullptr, false}), ggml_free);
    ggml_tensor* t_down  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n, k);
    ggml_tensor* t_rough = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, k, words);
    ggml_tensor* t_margin = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, words);
    ggml_set_name(t_down, "short_list.down.weight");
    ggml_set_name(t_rough, "short_list.rough.weight");
    ggml_set_name(t_margin, "short_list.margin.weight");
    ggml_fp32_to_fp16_row(down.data(), static_cast<ggml_fp16_t*>(t_down->data), k * static_cast<int64_t>(n));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, rough.data(), t_rough->data, 0, words, k, nullptr);

    // 4. The margins, from what the two stored tensors leave out of each row.
    for (int r = 0; r < words; ++r)
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(static_cast<const char*>(t_rough->data) + static_cast<size_t>(r) * t_rough->nb[1],
                                                       &rough[static_cast<size_t>(r) * k], k);
    ggml_fp16_to_fp32_row(static_cast<const ggml_fp16_t*>(t_down->data), down.data(), k * static_cast<int64_t>(n));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, words, n, k, -1.0f, rough.data(), k, down.data(), n, 1.0f, w.data(), n);
    constexpr int kRows = 4096;
    Matrix seen(static_cast<size_t>(kRows) * n);
    for (int at = 0; at < words; at += kRows) {
        const int m = std::min(kRows, words - at);
        const float* left = &w[static_cast<size_t>(at) * n];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, n, 1.0f, left, n, moment.data(), n, 0.0f, seen.data(), n);
        for (int r = 0; r < m; ++r) {
            const float square = cblas_sdot(n, left + static_cast<size_t>(r) * n, 1, &seen[static_cast<size_t>(r) * n], 1);
            static_cast<float*>(t_margin->data)[at + r] = kMargin * std::sqrt(std::max(0.0f, square));
        }
    }

    const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    gguf_set_val_str(file.get(), "general.architecture", "qinf-short-list");
    gguf_set_val_str(file.get(), "short_list.output_matrix", output_matrix_fingerprint(output).c_str());
    gguf_set_val_u32(file.get(), "short_list.positions", static_cast<uint32_t>(positions));
    gguf_add_tensor(file.get(), t_down);
    gguf_add_tensor(file.get(), t_rough);
    gguf_add_tensor(file.get(), t_margin);
    if (!gguf_write_to_file(file.get(), argv[2], /*only_meta=*/false))
        throw std::runtime_error(std::string("make-short-list: file '") + argv[2] + "' expected writable, actual not");
    std::printf("%s: %d of %d directions, %.1f %% of the weight, from %zu positions, %.0f MB\n", argv[2], k, n, 100.0 * kept / all, positions, bytes / 1e6);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
