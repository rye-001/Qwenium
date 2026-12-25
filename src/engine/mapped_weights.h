#pragma once
// mapped_weights.h — which stretches of the mapped model files become GPU buffers (--mmap-weights).
//
// A GPU buffer over mapped pages holds ALL of them in memory while the GPU works, read or not. So a
// file is not wrapped whole: it is cut wherever a large stretch holds nothing the model loads (an MTP
// head left out, blocks past a partial load, a host-mapped table). Pure arithmetic; Model::load_tensors
// creates the buffers.

#include <cstdint>
#include <vector>

namespace qinf::engine {

// One loaded tensor's bytes in the mapped files (file = the shard of a split GGUF, from 0).
struct MappedTensor {
    uint32_t file = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

// One buffer: the bytes [begin, end) of a file. begin is a page boundary.
struct MappedPiece {
    uint32_t file = 0;
    uint64_t begin = 0;
    uint64_t end = 0;
    uint64_t largest_tensor = 0;   // ggml overlaps the views of a piece above the device's buffer limit by this
};

// A stretch without a loaded tensor shorter than this stays inside a piece: every piece costs a buffer.
constexpr uint64_t kMappedHoleBytes = 16ull << 20;

// The pieces, by file and offset. Every tensor lies whole in exactly one; pieces never share a page.
// `hole` is held to at least two pages. Throws when `page` is not a power of two.
std::vector<MappedPiece> plan_mapped_pieces(std::vector<MappedTensor> tensors, uint64_t page,
                                            uint64_t hole = kMappedHoleBytes);

// The piece that holds `tensor` whole; throws naming the tensor's file and range when none does.
size_t mapped_piece_of(const std::vector<MappedPiece>& pieces, const MappedTensor& tensor);

}  // namespace qinf::engine
