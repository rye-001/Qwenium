// test_mapped_weights.cpp — src/engine/mapped_weights.cpp
//
// Which stretches of the mapped model files become GPU buffers (--mmap-weights). No model file.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "engine/mapped_weights.h"

using qinf::engine::MappedPiece;
using qinf::engine::MappedTensor;
using qinf::engine::mapped_piece_of;
using qinf::engine::plan_mapped_pieces;

namespace {
constexpr uint64_t kPage = 16384;
constexpr uint64_t kHole = 100 * kPage;
}  // namespace

TEST(MappedWeights, NeighboursShareOnePieceThatStartsOnAPage) {
    // A GGUF's data starts anywhere, and its tensors lie 32-byte aligned with small gaps.
    const auto p = plan_mapped_pieces({{0, kPage + 992, 5000}, {0, kPage + 6016, 70000}}, kPage, kHole);
    ASSERT_EQ(p.size(), 1u);
    EXPECT_EQ(p[0].file, 0u);
    EXPECT_EQ(p[0].begin, kPage);
    EXPECT_EQ(p[0].end, kPage + 6016 + 70000);
    EXPECT_EQ(p[0].largest_tensor, 70000u);
}

TEST(MappedWeights, AStretchNobodyLoadsIsLeftOut) {
    // The layout of Qwen4 with its MTP head left out: weights, a hole, weights.
    const uint64_t after = 50 * kPage + kHole + 96;
    const auto p = plan_mapped_pieces({{0, after, 300}, {0, 64, 50 * kPage - 64}}, kPage, kHole);
    ASSERT_EQ(p.size(), 2u);
    EXPECT_EQ(p[0].begin, 0u);
    EXPECT_EQ(p[0].end, 50 * kPage);
    EXPECT_EQ(p[0].largest_tensor, 50 * kPage - 64);
    EXPECT_EQ(p[1].begin, 50 * kPage + kHole);
    EXPECT_EQ(p[1].end, after + 300);
    EXPECT_EQ(p[1].largest_tensor, 300u);
}

TEST(MappedWeights, AShortHoleStaysInside) {
    EXPECT_EQ(plan_mapped_pieces({{0, 0, 100}, {0, 100 + kHole - 1, 100}}, kPage, kHole).size(), 1u);
    EXPECT_EQ(plan_mapped_pieces({{0, 0, 100}, {0, 100 + kHole, 100}}, kPage, kHole).size(), 2u);
}

TEST(MappedWeights, PiecesNeverShareAPage) {
    // A hole of 0 is held to two pages: ggml rounds every piece out to whole pages.
    const auto p = plan_mapped_pieces({{0, 0, 100}, {0, kPage + 100, 100}, {0, 3 * kPage + 200, 100}}, kPage, 0);
    ASSERT_EQ(p.size(), 2u);
    EXPECT_EQ(p[0].end, kPage + 200);
    EXPECT_GE(p[1].begin, (p[0].end + kPage - 1) / kPage * kPage);
}

TEST(MappedWeights, EveryFileOfASplitModelHasItsOwnPieces) {
    const auto p = plan_mapped_pieces({{1, 128, 40}, {0, 128, 60}}, kPage, kHole);
    ASSERT_EQ(p.size(), 2u);
    EXPECT_EQ(p[0].file, 0u);
    EXPECT_EQ(p[1].file, 1u);
    EXPECT_EQ(mapped_piece_of(p, {0, 128, 60}), 0u);
    EXPECT_EQ(mapped_piece_of(p, {1, 128, 40}), 1u);
}

TEST(MappedWeights, OneTensorInsideAnotherDoesNotShrinkThePiece) {
    const auto p = plan_mapped_pieces({{0, 0, 9000}, {0, 100, 50}}, kPage, kHole);
    ASSERT_EQ(p.size(), 1u);
    EXPECT_EQ(p[0].end, 9000u);
}

TEST(MappedWeights, NothingToLoadIsNoPiece) {
    EXPECT_TRUE(plan_mapped_pieces({}, kPage).empty());
}

TEST(MappedWeights, ATensorInNoPieceFailsLoud) {
    const auto p = plan_mapped_pieces({{0, 0, 100}}, kPage, kHole);
    EXPECT_THROW(mapped_piece_of(p, {1, 0, 100}), std::runtime_error);
    try {
        mapped_piece_of(p, {0, 50, 100});
        FAIL() << "a tensor past the end of its piece was accepted";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find("[50, 150) of file 1"), std::string::npos) << msg;
        EXPECT_NE(msg.find("expected inside one of the 1 pieces"), std::string::npos) << msg;
    }
}

TEST(MappedWeights, APageThatIsNoPowerOfTwoFailsLoud) {
    EXPECT_THROW(plan_mapped_pieces({{0, 0, 100}}, 0), std::runtime_error);
    EXPECT_THROW(plan_mapped_pieces({{0, 0, 100}}, 12000), std::runtime_error);
}
