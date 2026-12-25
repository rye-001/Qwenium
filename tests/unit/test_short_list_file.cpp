// test_short_list_file.cpp
//
// models/short_list_file (--short-list): a file made for a matrix loads with it, and is refused with another
// matrix, without its fingerprint, or with tensors that do not fit. CPU backend, small made-up tensors.

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../../src/models/short_list_file.h"

#include "ggml-cpu.h"
#include "gguf.h"

namespace {

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

// An output matrix of 200 words with 64 numbers each, on the CPU backend.
struct Output {
    std::unique_ptr<ggml_backend, void (*)(ggml_backend_t)> backend{ggml_backend_cpu_init(), ggml_backend_free};
    ggml_context*         ctx = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor*          t   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 200);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend.get());
    explicit Output(float first = 1.0f) {
        std::vector<float> v(64 * 200);
        for (size_t i = 0; i < v.size(); ++i) v[i] = first + static_cast<float>(i % 977);
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    ~Output() { ggml_backend_buffer_free(buf); ggml_free(ctx); }
};

struct File {
    std::string path = ::testing::TempDir() + "short_list_test_" + std::to_string(::getpid()) + ".gguf";
    File(const std::string& fingerprint, int64_t words = 200, bool margin = true) {
        ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
        gguf_context* g = gguf_init_empty();
        if (!fingerprint.empty()) gguf_set_val_str(g, "short_list.output_matrix", fingerprint.c_str());
        const auto add = [&](const char* name, ggml_type type, int64_t n, int64_t m) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx, type, n, m);
            std::memset(t->data, 7, ggml_nbytes(t));
            ggml_set_name(t, name);
            gguf_add_tensor(g, t);
        };
        add("short_list.down.weight", GGML_TYPE_F16, 64, 32);
        add("short_list.rough.weight", GGML_TYPE_Q4_0, 32, words);
        if (margin) add("short_list.margin.weight", GGML_TYPE_F32, words, 1);
        EXPECT_TRUE(gguf_write_to_file(g, path.c_str(), false));
        gguf_free(g);
        ggml_free(ctx);
    }
    ~File() { std::remove(path.c_str()); }
};

}  // namespace

TEST(ShortListFile, LoadsWithTheMatrixItWasMadeFor) {
    const Output output;
    const File file(output_matrix_fingerprint(output.t));
    const ShortListFile loaded(file.path, output.backend.get(), output.t);
    const ShortListHead h = loaded.head();
    ASSERT_TRUE(h);
    EXPECT_EQ(h.down->ne[1], 32);
    EXPECT_EQ(h.rough->ne[1], 200);
    EXPECT_EQ(h.margin->ne[0], 200);
    EXPECT_EQ(h.n_list, ShortListFile::kListWords);
    EXPECT_GE(loaded.bytes(), ggml_nbytes(h.down) + ggml_nbytes(h.rough) + ggml_nbytes(h.margin));
    std::vector<uint8_t> raw(ggml_nbytes(h.rough));
    ggml_backend_tensor_get(h.rough, raw.data(), 0, raw.size());
    EXPECT_EQ(raw, std::vector<uint8_t>(raw.size(), 7));
}

TEST(ShortListFile, AnotherMatrixHasAnotherFingerprint) {
    const Output a, b(2.0f);
    EXPECT_EQ(output_matrix_fingerprint(a.t), output_matrix_fingerprint(a.t));
    EXPECT_NE(output_matrix_fingerprint(a.t), output_matrix_fingerprint(b.t));
    const File file(output_matrix_fingerprint(a.t));
    const std::string e = refusal([&] { ShortListFile(file.path, b.backend.get(), b.t); });
    EXPECT_NE(e.find("--short-list"), std::string::npos) << e;
    EXPECT_NE(e.find("another model file?"), std::string::npos) << e;
}

TEST(ShortListFile, RefusesWhatItCannotUse) {
    const Output output;
    const std::string print = output_matrix_fingerprint(output.t);
    const auto load = [&](const std::string& path) { return refusal([&] { ShortListFile(path, output.backend.get(), output.t); }); };
    EXPECT_NE(load("/nowhere/short_list.gguf").find("a readable GGUF"), std::string::npos);
    { const File f(""); EXPECT_NE(load(f.path).find("key 'short_list.output_matrix'"), std::string::npos); }
    { const File f(print, 199); EXPECT_NE(load(f.path).find("tensors expected 64 x directions"), std::string::npos); }
    { const File f(print, 200, false); EXPECT_NE(load(f.path).find("'short_list.margin.weight'"), std::string::npos); }
}
