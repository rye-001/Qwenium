#include "mapped_weights.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qinf::engine {

std::vector<MappedPiece> plan_mapped_pieces(std::vector<MappedTensor> tensors, uint64_t page, uint64_t hole) {
    if (page == 0 || (page & (page - 1)) != 0)
        throw std::runtime_error("plan_mapped_pieces: parameter 'page' expected a power of two, actual " +
                                 std::to_string(page));
    hole = std::max(hole, 2 * page);
    std::sort(tensors.begin(), tensors.end(), [](const MappedTensor& a, const MappedTensor& b) {
        return std::tie(a.file, a.offset) < std::tie(b.file, b.offset);
    });
    std::vector<MappedPiece> pieces;
    for (const MappedTensor& t : tensors) {
        const uint64_t end = t.offset + t.bytes;
        const bool joins = !pieces.empty() && pieces.back().file == t.file &&
                           (t.offset <= pieces.back().end || t.offset - pieces.back().end < hole);
        if (!joins) pieces.push_back({t.file, t.offset & ~(page - 1), end, 0});
        MappedPiece& p = pieces.back();
        p.end = std::max(p.end, end);
        p.largest_tensor = std::max(p.largest_tensor, t.bytes);
    }
    return pieces;
}

size_t mapped_piece_of(const std::vector<MappedPiece>& pieces, const MappedTensor& t) {
    for (size_t i = 0; i < pieces.size(); ++i)
        if (pieces[i].file == t.file && t.offset >= pieces[i].begin && t.offset + t.bytes <= pieces[i].end) return i;
    throw std::runtime_error("mapped_piece_of: tensor bytes [" + std::to_string(t.offset) + ", " +
                             std::to_string(t.offset + t.bytes) + ") of file " + std::to_string(t.file + 1) +
                             " expected inside one of the " + std::to_string(pieces.size()) + " pieces, actual in none");
}

}  // namespace qinf::engine
