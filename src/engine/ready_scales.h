#pragma once
// ready_scales.h — Q4_K matrices written out as Q4_1 while a model loads.
//
// Both formats hold 4 bits a number, 32 numbers under one scale and one offset. Q4_K packs those two
// into 6 bits each, times an F16 shared by 256 numbers; Q4_1 holds them as F16, ready to use. The GPU
// works them out for every product, and with few tokens at once (a check of guesses) that work, not
// the memory, sets the pace: a check of 8 tokens on Muse Glimmer takes 80 ms instead of 90 (M5 Pro).
// The price: 160 bytes where there were 144 (Muse 15.7 -> 17.3 GB), and one token alone takes 13 % longer,
// because there the memory does set the pace.
//
// The 4-bit numbers stay the same, bit for bit; the products of scale and shared factor are rounded to
// F16 (weights 7e-4 apart, rms). Not bit-identical to the file, so a recipe asks for it by name
// (models/model_registry.h, register_ready_scales).
//
// Only where the prompt kernels take the format too (ready_scales_supported). Never for weights that stay
// in the file's own pages (--mmap-weights), and not for the token table, which is only looked up in.
// Unit test: tests/unit/test_ready_scales.cpp

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

namespace qinf::engine {

// The rows of one Q4_K matrix, `numbers` of them (a multiple of 256), as Q4_1. On all cores.
void write_out_scales(const uint8_t* q4_K, uint8_t* q4_1, int64_t numbers);

// A GPU whose matrix units read prompts from Q4_1 (ggml_rot_rows, patches/0022).
bool ready_scales_supported(ggml_backend_t backend);

// Is `t` a matrix this is for: Q4_K, two-dimensional, not the token table?
bool takes_ready_scales(const ggml_tensor* t);

// Turns `t`, not allocated yet, into a Q4_1 tensor of the same shape. set_with_ready_scales then fills
// it from the file's Q4_K bytes, in pieces.
void retype_for_ready_scales(ggml_tensor* t);
void set_with_ready_scales(ggml_tensor* t, const void* q4_K);

}  // namespace qinf::engine
