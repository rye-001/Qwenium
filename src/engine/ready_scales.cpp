#include "ready_scales.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qinf::engine {

namespace {

// Q4_K, 256 numbers: F16 factor of the scales, F16 factor of the offsets, 12 bytes with eight 6-bit
// scales and eight 6-bit offsets, 128 bytes of numbers (32 in the low halves of 32 bytes, the next 32
// in the high ones). Q4_1, 32 numbers: F16 scale, F16 offset (added), 16 bytes (16 low, 16 high).
constexpr int64_t kGroup = 256, kPart = 32;
constexpr size_t  kFrom = 144, kTo = 160;   // bytes per 256 numbers

void write_out_group(const uint8_t* from, uint8_t* to) {
    ggml_fp16_t factor[2];
    std::memcpy(factor, from, sizeof(factor));
    const float d = ggml_fp16_to_fp32(factor[0]), dmin = ggml_fp16_to_fp32(factor[1]);
    const uint8_t* s = from + 4;
    const uint8_t* q = from + 16;
    for (int j = 0; j < kGroup / kPart; ++j, to += 20) {
        const int k = j - 4;
        const int scale  = j < 4 ? s[j] & 63 : (s[8 + k] & 15) | ((s[k] >> 6) << 4);
        const int offset = j < 4 ? s[4 + j] & 63 : (s[8 + k] >> 4) | ((s[4 + k] >> 6) << 4);
        const ggml_fp16_t ready[2] = {ggml_fp32_to_fp16(d * static_cast<float>(scale)),
                                      ggml_fp32_to_fp16(-dmin * static_cast<float>(offset))};
        std::memcpy(to, ready, sizeof(ready));
        const uint8_t* p = q + 32 * (j / 2);
        const int shift = j % 2 ? 4 : 0;
        for (int i = 0; i < 16; ++i)
            to[4 + i] = static_cast<uint8_t>(((p[i] >> shift) & 15) | (((p[16 + i] >> shift) & 15) << 4));
    }
}

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("ready_scales: " + what + " expected " + expected + ", actual " + actual);
}

}  // namespace

void write_out_scales(const uint8_t* q4_K, uint8_t* q4_1, int64_t numbers) {
    if (numbers < 0 || numbers % kGroup != 0) refuse("numbers", "a multiple of " + std::to_string(kGroup), std::to_string(numbers));
    if (ggml_type_size(GGML_TYPE_Q4_K) != kFrom || ggml_type_size(GGML_TYPE_Q4_1) != kTo / 8)
        refuse("bytes of a Q4_K and a Q4_1 block", "144 and 20", std::to_string(ggml_type_size(GGML_TYPE_Q4_K)) + " and " +
                                                                     std::to_string(ggml_type_size(GGML_TYPE_Q4_1)));
    const int64_t groups = numbers / kGroup;
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(groups / 1024 + 1, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    for (int64_t w = 0; w < workers; ++w)
        threads.emplace_back([=] {
            for (int64_t g = groups * w / workers; g < groups * (w + 1) / workers; ++g) write_out_group(q4_K + g * kFrom, q4_1 + g * kTo);
        });
    for (std::thread& t : threads) t.join();
}

bool ready_scales_supported(ggml_backend_t backend) {
    if (!backend) return false;
    ggml_context* ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    ggml_tensor*  w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_1, 512, 64);
    const bool    ok  = !ggml_backend_is_cpu(backend) &&
                        ggml_backend_supports_op(backend, ggml_rot_rows(ctx, w, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), 512));
    ggml_free(ctx);
    return ok;
}

bool takes_ready_scales(const ggml_tensor* t) {
    return t->type == GGML_TYPE_Q4_K && t->ne[1] > 1 && t->ne[2] == 1 && t->ne[3] == 1 && std::strcmp(t->name, "token_embd.weight") != 0;
}

void retype_for_ready_scales(ggml_tensor* t) {
    if (!takes_ready_scales(t) || t->buffer || t->data)
        refuse(std::string("tensor '") + t->name + "'", "a Q4_K matrix not allocated yet",
               std::string(ggml_type_name(t->type)) + (t->buffer || t->data ? ", allocated" : ""));
    t->type  = GGML_TYPE_Q4_1;
    t->nb[0] = ggml_type_size(t->type);
    t->nb[1] = ggml_row_size(t->type, t->ne[0]);
    for (int i = 2; i < GGML_MAX_DIMS; ++i) t->nb[i] = t->nb[i - 1] * static_cast<size_t>(t->ne[i - 1]);
}

void set_with_ready_scales(ggml_tensor* t, const void* q4_K) {
    if (t->type != GGML_TYPE_Q4_1) refuse(std::string("tensor '") + t->name + "'", "Q4_1", ggml_type_name(t->type));
    const int64_t n = t->ne[0], rows = t->ne[1];
    const int64_t piece = std::max<int64_t>(1, (int64_t{64} << 20) / n);   // some 40 MB at a time
    std::vector<uint8_t> out;
    for (int64_t r = 0; r < rows; r += piece) {
        const int64_t count = std::min(piece, rows - r);
        out.resize(static_cast<size_t>(count) * t->nb[1]);
        write_out_scales(static_cast<const uint8_t*>(q4_K) + static_cast<size_t>(r) * ggml_row_size(GGML_TYPE_Q4_K, n), out.data(), n * count);
        ggml_backend_tensor_set(t, out.data(), static_cast<size_t>(r) * t->nb[1], out.size());
    }
}

}  // namespace qinf::engine
