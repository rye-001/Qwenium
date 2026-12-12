#include "draft_config.h"

#include <gtest/gtest.h>

using namespace qinf;

TEST(DraftConfig, UnsetFlagsKeepEachSourcesDefaults) {
    const auto a = suffix_decoding_config_from_flags(-1, -1, -1, SIZE_MAX);
    EXPECT_EQ(a.max_match_len, 12);
    EXPECT_EQ(a.max_draft, 4);
    EXPECT_EQ(a.max_indexed_tokens, 8192u);
    const auto b = suffix_path_config_from_flags(-1, -1, -1, SIZE_MAX, 32, {7});
    EXPECT_EQ(b.max_match, 64);
    EXPECT_EQ(b.max_draft, 15);
    EXPECT_EQ(b.max_indexed_tokens, 0u);
    EXPECT_EQ(b.stop_tokens, (std::vector<int32_t>{7}));
}

TEST(DraftConfig, GivenFlagsOverride) {
    const auto b = suffix_path_config_from_flags(32, 3, 8, 1000, 32, {});
    EXPECT_EQ(b.max_match, 32);
    EXPECT_EQ(b.min_match, 3);
    EXPECT_EQ(b.max_draft, 8);
    EXPECT_EQ(b.max_indexed_tokens, 1000u);
}

TEST(DraftConfig, DraftAboveTheVerifyPassFailsLoud) {
    EXPECT_THROW(suffix_path_config_from_flags(-1, -1, 33, SIZE_MAX, 32, {}), std::runtime_error);
}
