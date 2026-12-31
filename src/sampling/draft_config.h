#pragma once
// draft_config.h — the --suffix-* flags, mapped onto the two suffix draft
// sources. Both front ends (CLI, server) use it, so a flag means the same in
// each. -1 / SIZE_MAX = not given: the source's own default stands.
// Unit test: tests/unit/test_draft_config.cpp

#include "suffix_decoding.h"
#include "suffix_path_draft.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qinf {

inline SuffixDecodingConfig suffix_decoding_config_from_flags(
    int max_match, int min_match, int max_draft, std::size_t max_indexed) {
    SuffixDecodingConfig c;
    if (max_match != -1) c.max_match_len = max_match;
    if (min_match != -1) c.min_match_len = min_match;
    if (max_draft != -1) c.max_draft = max_draft;
    if (max_indexed != SIZE_MAX) c.max_indexed_tokens = max_indexed;
    return c;
}

// draft_limit: the most draft tokens the recipe's verify pass takes.
inline SuffixPathConfig suffix_path_config_from_flags(
    int max_match, int min_match, int max_draft, std::size_t max_indexed,
    uint32_t draft_limit, const std::vector<int32_t>& stop_tokens) {
    SuffixPathConfig c;
    if (max_match != -1) c.max_match = max_match;
    if (min_match != -1) c.min_match = min_match;
    if (max_draft != -1) c.max_draft = max_draft;
    if (max_indexed != SIZE_MAX) c.max_indexed_tokens = max_indexed;
    if (c.max_draft > static_cast<int>(draft_limit))
        throw std::runtime_error("--suffix-max-draft: expected <= " + std::to_string(draft_limit) +
                                 " (the verify pass), actual " + std::to_string(c.max_draft));
    c.stop_tokens = stop_tokens;
    return c;
}

// --suffix-length: how copy speculation sizes a draft. "value" (the default,
// also when not given) picks the most valuable length per region
// (draft_value.h); "tau" is the earlier cut on the path probability.
inline void set_suffix_length(SuffixPathConfig& c, const std::string& mode,
                              const std::vector<std::string>& id_to_token) {
    if (mode == "tau") return;
    if (!mode.empty() && mode != "value")
        throw std::runtime_error("--suffix-length: expected 'value' or 'tau', actual '" + mode + "'");
    // Qwen's marker tokens tell thinking, text and tool calls apart. A vocabulary without any of them (Muse
    // writes its parts with several tokens) has one region, text; one with only some is not a format we know.
    constexpr const char* kNames[] = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_start|>"};
    int32_t ids[] = {-1, -1, -1, -1, -1};
    int found = 0;
    for (std::size_t i = 0; i < id_to_token.size(); ++i)
        for (int k = 0; k < 5; ++k)
            if (ids[k] < 0 && id_to_token[i] == kNames[k]) { ids[k] = static_cast<int32_t>(i); ++found; }
    for (int k = 0; k < 5; ++k)
        if (found > 0 && ids[k] < 0)
            throw std::runtime_error(std::string("--suffix-length value: expected a marker token '") + kNames[k] +
                                     "' in the vocabulary, actual: none");
    c.markers = {ids[0], ids[1], ids[2], ids[3], ids[4]};
    c.table = &draft_value::kQwen4Accept;
    c.by_value = true;
}

}  // namespace qinf
