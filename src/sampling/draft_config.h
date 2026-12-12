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

}  // namespace qinf
