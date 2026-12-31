// Q4_K matrices written out as Q4_1: the same numbers but for the rounding of a scale, in the same places,
// and only where they belong.
#include <gtest/gtest.h>

#include "engine/ready_scales.h"
#include "models/model_registry.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace qinf::engine;

namespace {

std::vector<float> noise(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.003f, 0.02f);   // not centred: the offsets matter
    std::vector<float> out(n);
    for (float& x : out) x = dist(rng);
    return out;
}

std::vector<uint8_t> as_q4_K(const std::vector<float>& x, int64_t n) {
    const int64_t rows = static_cast<int64_t>(x.size()) / n;
    std::vector<uint8_t> out(ggml_row_size(GGML_TYPE_Q4_K, n) * static_cast<size_t>(rows));
    ggml_quantize_chunk(GGML_TYPE_Q4_K, x.data(), out.data(), 0, rows, n, nullptr);
    return out;
}

std::vector<float> unpacked(ggml_type type, const uint8_t* from, size_t n) {
    std::vector<float> out(n);
    ggml_get_type_traits(type)->to_float(from, out.data(), static_cast<int64_t>(n));
    return out;
}

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return "";
}

struct Context {
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    ~Context() { ggml_free(ctx); }
    ggml_tensor* tensor(ggml_type type, int64_t n, int64_t rows, const char* name) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, type, n, rows);
        ggml_set_name(t, name);
        return t;
    }
};

}  // namespace

TEST(ReadyScales, TheNumbersStayWhereTheyAreAndWhatTheyAre) {
    constexpr size_t kNumbers = 256 * 4000;   // several threads
    const std::vector<uint8_t> packed = as_q4_K(noise(kNumbers, 3), 256 * 8);
    std::vector<uint8_t> ready(kNumbers / 32 * 20);
    write_out_scales(packed.data(), ready.data(), kNumbers);
    const std::vector<float> a = unpacked(GGML_TYPE_Q4_K, packed.data(), kNumbers), b = unpacked(GGML_TYPE_Q4_1, ready.data(), kNumbers);
    double apart = 0, size = 0;
    float worst = 0.0f;
    for (size_t i = 0; i < kNumbers; ++i) {
        apart += (a[i] - b[i]) * (a[i] - b[i]);
        size += a[i] * a[i];
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    EXPECT_LT(std::sqrt(apart / size), 1.0e-3);
    EXPECT_LT(worst, 2.0e-4f) << "a step of 4 bits is about 5e-3 here";
}

TEST(ReadyScales, EveryBitOfAScaleAndAnOffsetArrives) {
    // Scales and offsets 0 to 63 in every one of the eight places, factors that F16 multiplies exactly.
    std::vector<uint8_t> block(144), ready(160);
    const ggml_fp16_t factor[2] = {ggml_fp32_to_fp16(0.5f), ggml_fp32_to_fp16(0.25f)};
    std::memcpy(block.data(), factor, 4);
    std::mt19937 rng(1);
    for (int round = 0; round < 200; ++round) {
        for (size_t i = 4; i < block.size(); ++i) block[i] = static_cast<uint8_t>(rng());
        write_out_scales(block.data(), ready.data(), 256);
        EXPECT_EQ(unpacked(GGML_TYPE_Q4_K, block.data(), 256), unpacked(GGML_TYPE_Q4_1, ready.data(), 256)) << "round " << round;
    }
    EXPECT_NE(refusal([&] { write_out_scales(block.data(), ready.data(), 100); }).find("expected a multiple of 256, actual 100"), std::string::npos);
}

TEST(ReadyScales, OnlyQ4KMatricesAndNotTheTokenTable) {
    Context c;
    EXPECT_TRUE(takes_ready_scales(c.tensor(GGML_TYPE_Q4_K, 512, 64, "blk.0.ffn_up.weight")));
    EXPECT_TRUE(takes_ready_scales(c.tensor(GGML_TYPE_Q4_K, 512, 64, "output.weight")));
    EXPECT_FALSE(takes_ready_scales(c.tensor(GGML_TYPE_Q4_K, 512, 64, "token_embd.weight")));
    EXPECT_FALSE(takes_ready_scales(c.tensor(GGML_TYPE_Q8_0, 512, 64, "blk.0.ffn_up.weight")));
    ggml_tensor* experts = ggml_new_tensor_3d(c.ctx, GGML_TYPE_Q4_K, 512, 64, 4);
    EXPECT_FALSE(takes_ready_scales(experts));
    EXPECT_NE(refusal([&] { retype_for_ready_scales(experts); }).find("expected a Q4_K matrix not allocated yet"), std::string::npos);
}

TEST(ReadyScales, ATensorIsFilledInPieces) {
    constexpr int64_t kColumns = 1024 * 1024, kRows = 130;   // 64 rows a piece: 3 pieces
    Context c;
    ggml_tensor* t = c.tensor(GGML_TYPE_Q4_K, kColumns, kRows, "w");
    std::vector<float> row = noise(kColumns, 5);
    std::vector<uint8_t> packed;
    for (int64_t r = 0; r < kRows; ++r) {   // rows that differ, cheaply
        if (r < 3) for (float& x : row) x = -x * 0.9f;
        const std::vector<uint8_t> one = r < 3 ? as_q4_K(row, kColumns) : std::vector<uint8_t>(packed.begin() + (r % 3) * static_cast<std::ptrdiff_t>(ggml_row_size(t->type, kColumns)),
                                                                                              packed.begin() + (r % 3 + 1) * static_cast<std::ptrdiff_t>(ggml_row_size(t->type, kColumns)));
        packed.insert(packed.end(), one.begin(), one.end());
    }
    retype_for_ready_scales(t);
    EXPECT_EQ(t->type, GGML_TYPE_Q4_1);
    EXPECT_EQ(ggml_nbytes(t), static_cast<size_t>(kColumns / 32 * 20 * kRows));
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c.ctx, cpu);
    set_with_ready_scales(t, packed.data());
    std::vector<uint8_t> want(ggml_nbytes(t));
    write_out_scales(packed.data(), want.data(), kColumns * kRows);
    EXPECT_EQ(std::memcmp(t->data, want.data(), want.size()), 0);
    EXPECT_NE(refusal([&] { retype_for_ready_scales(t); }).find("actual q4_1, allocated"), std::string::npos);
    EXPECT_FALSE(ready_scales_supported(cpu)) << "the CPU gains nothing";
    EXPECT_FALSE(ready_scales_supported(nullptr));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
}

TEST(ReadyScales, ARecipeAsksByName) {
    register_builtin_models();
    EXPECT_TRUE(lookup_ready_scales("muse-glimmer"));
    for (const char* other : {"qwen4exp", "qwen35moe", "gemma3", "gemma4", "no such model"}) EXPECT_FALSE(lookup_ready_scales(other)) << other;
}
