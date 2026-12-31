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

TEST(DraftConfig, SuffixLengthDefaultsToExpectedValueAndFindsTheMarkers) {
    const std::vector<std::string> vocab{"a", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>"};
    for (const char* mode : {"", "value"}) {
        auto c = suffix_path_config_from_flags(-1, -1, -1, SIZE_MAX, 32, {});
        set_suffix_length(c, mode, vocab);
        EXPECT_TRUE(c.by_value) << mode;
        EXPECT_EQ(c.markers.think_open, 1);
        EXPECT_EQ(c.markers.think_close, 2);
        EXPECT_EQ(c.markers.tool_open, 3);
        EXPECT_EQ(c.markers.tool_close, 4);
        EXPECT_EQ(c.markers.turn_start, 5);
        EXPECT_NE(c.table, nullptr);
    }
    // Muse has none of these tokens: one region, plain text.
    auto none = suffix_path_config_from_flags(-1, -1, -1, SIZE_MAX, 32, {});
    set_suffix_length(none, "value", {"a", "<|message|>"});
    EXPECT_TRUE(none.by_value);
    EXPECT_EQ(none.markers.think_open, -1);
    EXPECT_EQ(none.markers.turn_start, -1);
    EXPECT_EQ(draft_value::region_of({0, 1}, {1}, none.markers), draft_value::Region::Text);
    auto tau = suffix_path_config_from_flags(-1, -1, -1, SIZE_MAX, 32, {});
    set_suffix_length(tau, "tau", {});          // the earlier rule needs no marker
    EXPECT_FALSE(tau.by_value);
}

TEST(DraftConfig, ABadSuffixLengthFailsNamed) {
    auto c = suffix_path_config_from_flags(-1, -1, -1, SIZE_MAX, 32, {});
    EXPECT_THROW(set_suffix_length(c, "longest", {}), std::runtime_error);
    try {
        set_suffix_length(c, "value", {"<think>"});
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("'</think>'"), std::string::npos) << e.what();
    }
}
