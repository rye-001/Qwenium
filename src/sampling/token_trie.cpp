// token_trie.cpp — TokenTrie: the vocabulary as one sorted list.

#include "token_trie.h"

#include <algorithm>

namespace qinf {

void TokenTrie::build(const std::vector<std::string>& vocab) {
    ids_.clear();
    begin_.assign(1, 0);
    chars_.clear();
    size_t n_chars = 0;
    for (size_t i = 0; i < vocab.size(); ++i) {
        if (vocab[i].empty()) continue;
        ids_.push_back(static_cast<int32_t>(i));
        n_chars += vocab[i].size();
    }
    std::sort(ids_.begin(), ids_.end(), [&](int32_t a, int32_t b) {
        const int order = vocab[a].compare(vocab[b]);   // by unsigned bytes
        return order != 0 ? order < 0 : a < b;
    });
    chars_.reserve(n_chars);
    begin_.reserve(ids_.size() + 1);
    first_.fill(0);
    for (const int32_t id : ids_) {
        chars_ += vocab[id];
        begin_.push_back(static_cast<uint32_t>(chars_.size()));
        ++first_[static_cast<unsigned char>(vocab[id][0]) + 1];
    }
    for (size_t c = 0; c < 256; ++c) first_[c + 1] += first_[c];
}

void TokenTrie::collect_by_prefix(const std::string& prefix, size_t offset,
                                  std::vector<int32_t>& out) const {
    // [lo, hi): the tokens that share the first `depth` chars of the text and are longer.
    size_t lo = 0, hi = ids_.size();
    for (size_t i = offset, depth = 0; i < prefix.size(); ++i, ++depth) {
        const auto c = static_cast<unsigned char>(prefix[i]);
        const auto split = [&](int below) {   // the first of them whose char at `depth` is not under `below`
            size_t a = lo, b = hi;
            while (a < b) {
                const size_t mid = a + (b - a) / 2;
                if (static_cast<unsigned char>(text(mid)[depth]) < below) a = mid + 1;
                else b = mid;
            }
            return a;
        };
        const size_t from = split(c), to = split(c + 1);
        lo = from;
        hi = to;
        for (; lo < hi && text(lo).size() == depth + 1; ++lo) out.push_back(ids_[lo]);   // ends here
        if (lo == hi) return;
    }
    out.insert(out.end(), ids_.begin() + lo, ids_.begin() + hi);
}

void TokenTrie::collect_by_char_class(const std::set<char>& chars, bool negated,
                                      std::vector<int32_t>& out) const {
    for (int c = 0; c < 256; ++c)
        if ((chars.count(static_cast<char>(c)) > 0) != negated) collect_by_first_char(static_cast<char>(c), out);
}

void TokenTrie::collect_by_first_char(char c, std::vector<int32_t>& out) const {
    const auto b = static_cast<unsigned char>(c);
    out.insert(out.end(), ids_.begin() + first_[b], ids_.begin() + first_[b + 1]);
}

void TokenTrie::mark_char_class(const std::set<char>& chars, bool negated,
                                std::vector<bool>& valid_mask) const {
    for (int c = 0; c < 256; ++c) {
        if ((chars.count(static_cast<char>(c)) > 0) == negated) continue;
        for (uint32_t k = first_[c]; k < first_[c + 1]; ++k) valid_mask[ids_[k]] = true;
    }
}

} // namespace qinf
