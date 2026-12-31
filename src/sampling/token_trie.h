#pragma once
// token_trie.h — the vocabulary by its spelling: which tokens begin with this text?
//
// Responsibility: the look-ups a grammar needs at every step (GrammarVocab).
// Layout: a tree by meaning, one sorted list in memory. The tokens of any branch
//   stand next to each other, so walking down a letter is narrowing a range. About
//   2 MB for 200,000 tokens. Until 2026-12-29 it was a tree of nodes with 256
//   branches each, 1.1 to 1.6 GB, built anew for every request with a grammar.
// Immutable after build(); one can serve every slot (Sampler::share_token_trie).
// Unit test: tests/unit/test_token_trie.cpp

#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace qinf {

class TokenTrie {
public:
    // vocab[i] is the decoded string of token i, copied. Empty strings are skipped.
    void build(const std::vector<std::string>& vocab);

    // Tokens that fit prefix[offset:], shortest first: those it begins with (a token
    // that is part of a literal, or all of it), then those that begin with it (a
    // token that goes on past the literal).
    void collect_by_prefix(const std::string& prefix, size_t offset,
                           std::vector<int32_t>& out) const;

    // Tokens whose first char is in the set; negated: is not in it.
    void collect_by_char_class(const std::set<char>& chars, bool negated,
                               std::vector<int32_t>& out) const;

    void collect_by_first_char(char c, std::vector<int32_t>& out) const;

    // collect_by_char_class into a mask by token id.
    void mark_char_class(const std::set<char>& chars, bool negated,
                         std::vector<bool>& valid_mask) const;

    // The non-empty tokens.
    size_t token_count() const { return ids_.size(); }

private:
    std::string_view text(size_t k) const { return std::string_view(chars_).substr(begin_[k], begin_[k + 1] - begin_[k]); }

    // Sorted by bytes, then by id: token ids_[k] is spelled text(k).
    std::vector<int32_t>  ids_;
    std::vector<uint32_t> begin_ = {0};
    std::string           chars_;
    // [first_[c], first_[c + 1]) = the tokens that begin with byte c.
    std::array<uint32_t, 257> first_{};
};

} // namespace qinf
