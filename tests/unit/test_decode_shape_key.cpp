// test_decode_shape_key.cpp — the recipe-supplied decode-graph shape key
// (models/decode_shape_key.h). No model file. (The arena generation counter it
// pairs with is tested in test_graph_arena.cpp.)

#include <gtest/gtest.h>

#include "../../src/models/decode_shape_key.h"

TEST(DecodeShapeKey, EqualityIsEntrywise) {
    const DecodeShapeKey a{{1, 2, 3}}, b{{1, 2, 3}}, c{{1, 2, 4}}, d{{1, 2}};
    EXPECT_TRUE(a == b);
    EXPECT_TRUE(a != c);
    EXPECT_TRUE(a != d);   // a prefix is a different key
    EXPECT_TRUE(DecodeShapeKey{} == DecodeShapeKey{});
}

TEST(DecodeShapeKey, DescribeListsEveryEntry) {
    EXPECT_EQ((DecodeShapeKey{{256}}).describe(), "[256]");
    EXPECT_EQ((DecodeShapeKey{{1, 0, 7}}).describe(), "[1, 0, 7]");
    EXPECT_EQ(DecodeShapeKey{}.describe(), "[]");
}
