#include "short_list_head.h"

#include <stdexcept>
#include <string>

namespace {

std::string shape(const ggml_tensor* t) {
    return t ? std::to_string(t->ne[0]) + " x " + std::to_string(t->ne[1]) : std::string("null");
}

[[noreturn]] void refuse(const char* slot, const std::string& expected, const std::string& actual) {
    throw std::runtime_error(std::string("short_list_head: slot '") + slot + "' expected " + expected + ", actual " + actual);
}

}  // namespace

bool short_list_supported(ggml_backend_t backend, const ggml_tensor* output)
{
    if (!backend || !output) return false;
    ggml_context* ctx = ggml_init({8 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor* op = ggml_mul_mat_rows(ctx, ggml_new_tensor_2d(ctx, output->type, output->ne[0], output->ne[1]),
                                        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, output->ne[0], 2),
                                        ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 2));
    const bool ok = ggml_backend_supports_op(backend, op);
    ggml_free(ctx);
    return ok;
}

ShortListScores build_short_list_head(ggml_context* ctx, const ShortListHead& head, ggml_tensor* output, ggml_tensor* cur)
{
    if (!head.down || !head.rough) refuse("head", "down and rough", "null");
    const int64_t n_vocab = output->ne[1], T = cur->ne[1];
    if (cur->ne[0] != output->ne[0] || head.down->ne[0] != output->ne[0])
        refuse("down", std::to_string(output->ne[0]) + " numbers per direction, as the output matrix and the state", shape(head.down));
    if (head.rough->ne[0] != head.down->ne[1] || head.rough->ne[1] != n_vocab)
        refuse("rough", std::to_string(head.down->ne[1]) + " x " + std::to_string(n_vocab), shape(head.rough));
    if (head.margin && (head.margin->ne[0] != n_vocab || head.margin->type != GGML_TYPE_F32))
        refuse("margin", std::to_string(n_vocab) + " F32 numbers", shape(head.margin));
    if (head.n_list < 1 || head.n_list > n_vocab)
        refuse("n_list", "1 to " + std::to_string(n_vocab), std::to_string(head.n_list));

    ggml_tensor* all = ggml_mul_mat(ctx, head.rough, ggml_mul_mat(ctx, head.down, cur));   // [n_vocab, T]
    if (head.margin) all = ggml_add(ctx, all, head.margin);
    ShortListScores s;
    s.ids    = ggml_top_k(ctx, all, head.n_list);
    s.scores = ggml_mul_mat_rows(ctx, output, cur, s.ids);
    s.rough  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, all, 1, n_vocab, T), s.ids), head.n_list, T);
    return s;
}
