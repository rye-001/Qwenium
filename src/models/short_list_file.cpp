#include "short_list_file.h"

#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

std::string output_matrix_fingerprint(const ggml_tensor* output)
{
    uint64_t h = 1469598103934665603ull;   // FNV-1a
    const auto add = [&h](const void* p, size_t n) {
        for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ull;
    };
    const int64_t head[3] = {output->type, output->ne[0], output->ne[1]};
    add(head, sizeof(head));
    std::vector<uint8_t> row(ggml_row_size(output->type, output->ne[0]));
    constexpr int64_t kRows = 64;
    for (int64_t i = 0; i < kRows; ++i) {
        const int64_t r = output->ne[1] * i / kRows;
        ggml_backend_tensor_get(output, row.data(), static_cast<size_t>(r) * output->nb[1], row.size());
        add(row.data(), row.size());
    }
    char text[20];
    snprintf(text, sizeof(text), "%016" PRIx64, h);
    return text;
}

ShortListFile::ShortListFile(const std::string& path, ggml_backend_t backend, const ggml_tensor* output)
{
    const auto refuse = [&path](const std::string& slot, const std::string& expected, const std::string& actual) {
        throw std::runtime_error("--short-list " + path + ": " + slot + " expected " + expected + ", actual " + actual);
    };
    ggml_context* host = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(path.c_str(), {/*no_alloc=*/false, &host}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(host, ggml_free);
    if (!file) refuse("file", "a readable GGUF", "none");
    const int64_t key = gguf_find_key(file.get(), "short_list.output_matrix");
    if (key < 0 || gguf_get_kv_type(file.get(), key) != GGUF_TYPE_STRING)
        refuse("key 'short_list.output_matrix'", "a fingerprint", "missing");
    const std::string made_for = gguf_get_val_str(file.get(), key), here = output_matrix_fingerprint(output);
    if (made_for != here) refuse("output matrix", "the one it was made for (" + made_for + ")", here + " (another model file?)");

    ctx_ = ggml_init({3 * ggml_tensor_overhead(), nullptr, true});
    const auto shape = [](const ggml_tensor* t) { return std::to_string(t->ne[0]) + " x " + std::to_string(t->ne[1]); };
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> copies;
    const auto take = [&](const char* name) {
        ggml_tensor* from = ggml_get_tensor(host, name);
        if (!from) { ggml_free(ctx_); refuse(std::string("tensor '") + name + "'", "present", "missing"); }
        ggml_tensor* to = ggml_dup_tensor(ctx_, from);
        ggml_set_name(to, name);
        copies.push_back({from, to});
        return to;
    };
    head_.down   = take("short_list.down.weight");
    head_.rough  = take("short_list.rough.weight");
    head_.margin = take("short_list.margin.weight");
    head_.n_list = kListWords;
    if (head_.down->ne[0] != output->ne[0] || head_.rough->ne[1] != output->ne[1] || head_.rough->ne[0] != head_.down->ne[1] ||
        head_.margin->ne[0] != output->ne[1]) {
        const std::string actual = shape(head_.down) + ", " + shape(head_.rough) + " and " + shape(head_.margin);
        ggml_free(ctx_);
        refuse("tensors", std::to_string(output->ne[0]) + " x directions, directions x " + std::to_string(output->ne[1]) + " and " + std::to_string(output->ne[1]), actual);
    }
    buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
    if (!buffer_) { ggml_free(ctx_); refuse("buffer", "allocated", "null"); }
    ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto& [from, to] : copies) ggml_backend_tensor_set(to, from->data, 0, ggml_nbytes(to));
}

ShortListFile::~ShortListFile()
{
    if (buffer_) ggml_backend_buffer_free(buffer_);
    if (ctx_) ggml_free(ctx_);
}
