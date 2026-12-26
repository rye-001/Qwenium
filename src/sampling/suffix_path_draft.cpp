#include "suffix_path_draft.h"

#include "../qinf_error.h"

#include <algorithm>
#include <string>

namespace qinf {

namespace {

constexpr int32_t kSeparator = -1;   // between outputs in the global store; matches nothing

uint64_t bigram(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

}  // namespace

SuffixPathDraft::SuffixPathDraft(SuffixPathConfig config) : config_(std::move(config)) {
    QINF_ASSERT(config_.min_match >= 2,
        "SuffixPathDraft: min_match expected >= 2, got " + std::to_string(config_.min_match));
    QINF_ASSERT(config_.max_match >= config_.min_match,
        "SuffixPathDraft: max_match expected >= min_match (" + std::to_string(config_.min_match) +
        "), got " + std::to_string(config_.max_match));
    QINF_ASSERT(config_.max_draft >= 1,
        "SuffixPathDraft: max_draft expected >= 1, got " + std::to_string(config_.max_draft));
    QINF_ASSERT(config_.max_occurrences >= 1,
        "SuffixPathDraft: max_occurrences expected >= 1, got " + std::to_string(config_.max_occurrences));
    QINF_ASSERT(!config_.by_value || config_.table != nullptr,
        "SuffixPathDraft: by_value expected an acceptance table, got none");
    QINF_ASSERT(config_.prices != nullptr, "SuffixPathDraft: prices expected a list, got none");
}

void SuffixPathDraft::Corpus::push(int32_t t) {
    tokens.push_back(t);
    const std::size_t n = tokens.size();
    if (n >= 2) ends[bigram(tokens[n - 2], tokens[n - 1])].push_back(static_cast<int32_t>(n));
}

void SuffixPathDraft::Corpus::truncate(std::size_t len) {
    while (tokens.size() > len) {
        const std::size_t n = tokens.size();
        if (n >= 2) ends[bigram(tokens[n - 2], tokens[n - 1])].pop_back();
        tokens.pop_back();
    }
}

void SuffixPathDraft::add_to_global(const std::vector<int32_t>& output) {
    if (config_.max_global_tokens == 0 || output.empty()) return;
    for (int32_t t : output) global_.push(t);
    global_.push(kSeparator);
    if (global_.tokens.size() > config_.max_global_tokens) {
        const std::vector<int32_t> keep(global_.tokens.end() - static_cast<std::ptrdiff_t>(config_.max_global_tokens / 2),
                                        global_.tokens.end());
        global_.clear();
        for (int32_t t : keep) global_.push(t);
    }
}

void SuffixPathDraft::sync(uint32_t slot, const std::vector<int32_t>& prompt,
                           const std::vector<int32_t>& generated) {
    Stream& st = streams_[slot];
    const std::size_t total = prompt.size() + generated.size();
    auto at = [&](std::size_t i) { return i < prompt.size() ? prompt[i] : generated[i - prompt.size()]; };
    std::size_t common = 0;
    const std::size_t limit = std::min(total, st.corpus.tokens.size());
    while (common < limit && st.corpus.tokens[common] == at(common)) ++common;
    // Another stream took over the slot: what the previous one had generated
    // goes to the global store (a later turn of the same conversation carries
    // it in its prompt, and then also matches it locally).
    if (common < st.corpus.tokens.size() && st.corpus.tokens.size() > st.prompt_len) {
        add_to_global(std::vector<int32_t>(st.corpus.tokens.begin() + static_cast<std::ptrdiff_t>(st.prompt_len),
                                           st.corpus.tokens.end()));
    }
    st.corpus.truncate(common);
    for (std::size_t i = common; i < total; ++i) st.corpus.push(at(i));
    st.prompt_len = prompt.size();
    stream_ = &st.corpus;
}

SuffixPathDraft::Draft SuffixPathDraft::draft_from(const Corpus& src, bool is_stream, double tau) const {
    Draft r;
    const std::vector<int32_t>& t = stream_->tokens;
    const std::size_t L = t.size();
    if (L < 2) return r;
    const auto it = src.ends.find(bigram(t[L - 2], t[L - 1]));
    if (it == src.ends.end()) return r;

    const std::size_t lo = is_stream && config_.max_indexed_tokens && L > config_.max_indexed_tokens
        ? L - config_.max_indexed_tokens : 0;
    const std::vector<int32_t>& occ = it->second;
    const std::vector<int32_t>& s = src.tokens;
    const std::size_t n_src = s.size();

    // The occurrences with the longest match, most recent first.
    std::vector<std::size_t> paths;
    int best = 0, seen = 0;
    for (std::size_t q = occ.size(); q-- > 0 && seen < config_.max_occurrences; ) {
        const std::size_t e = static_cast<std::size_t>(occ[q]);
        if (is_stream && e >= L) continue;       // the suffix itself: nothing follows
        if (is_stream && e < lo + 2) break;
        ++seen;
        int m = 0;
        const std::size_t floor = is_stream ? lo : 0;
        while (m < config_.max_match && e >= floor + 1 + static_cast<std::size_t>(m) &&
               L >= 1 + static_cast<std::size_t>(m) &&
               s[e - 1 - m] == t[L - 1 - m] && s[e - 1 - m] != kSeparator) ++m;
        if (m < config_.min_match) continue;
        if (m > best) { best = m; paths.clear(); }
        if (m == best) paths.push_back(e);
    }
    if (paths.empty()) return r;

    r.match = best;
    const int max_len = std::min(config_.max_draft, static_cast<int>(config_.alpha * best));
    double cum = 1.0;
    std::vector<std::pair<int32_t, int>> next;   // token, count, in first-seen order
    std::vector<std::size_t> kept;
    for (int depth = 0; depth < max_len; ++depth) {
        next.clear();
        for (std::size_t e : paths) {
            const std::size_t p = e + static_cast<std::size_t>(depth);
            if (p >= n_src || (is_stream && p >= L) || s[p] == kSeparator) continue;
            auto f = std::find_if(next.begin(), next.end(), [&](const auto& x) { return x.first == s[p]; });
            if (f != next.end()) ++f->second;
            else if (next.size() < 64) next.emplace_back(s[p], 1);
        }
        if (next.empty()) break;
        auto top = next.begin();
        for (auto f = next.begin(); f != next.end(); ++f)
            if (f->second > top->second) top = f;
        const double share = static_cast<double>(top->second) / static_cast<double>(paths.size());
        if (cum * share < tau) break;
        cum *= share;
        r.score += cum;
        const int32_t tok = top->first;
        r.tokens.push_back(tok);
        r.steps.push_back({share, static_cast<int>(paths.size())});
        if (std::find(config_.stop_tokens.begin(), config_.stop_tokens.end(), tok) != config_.stop_tokens.end()) break;
        kept.clear();
        for (std::size_t e : paths) {
            const std::size_t p = e + static_cast<std::size_t>(depth);
            if (p < n_src && !(is_stream && p >= L) && s[p] == tok) kept.push_back(e);
        }
        paths.swap(kept);
    }
    return r;
}

SuffixPathDraft::Path SuffixPathDraft::path(const DraftContext& ctx, bool global_store, double tau) {
    sync(ctx.slot, ctx.prompt_tokens, ctx.generated_tokens);
    if (global_store && global_.tokens.empty()) return {};
    return draft_from(global_store ? global_ : *stream_, /*is_stream=*/!global_store, tau);
}

std::vector<int32_t> SuffixPathDraft::propose(const DraftContext& ctx) {
    sync(ctx.slot, ctx.prompt_tokens, ctx.generated_tokens);
    const double tau = config_.by_value ? config_.value_path_tau : config_.tau;
    Draft local = draft_from(*stream_, /*is_stream=*/true, tau);
    Draft global;
    if (!global_.tokens.empty()) global = draft_from(global_, /*is_stream=*/false, tau);
    if (!config_.by_value)
        return std::move(global.score > local.score ? global.tokens : local.tokens);

    const draft_value::Region region =
        draft_value::region_of(ctx.prompt_tokens, ctx.generated_tokens, config_.markers);
    const auto choose = [&](const Draft& d) {
        return draft_value::best_length(*config_.table, region, d.match, d.steps, 1.0, *config_.prices);
    };
    const draft_value::Choice a = choose(local), b = choose(global);
    Draft& pick = b.value > a.value ? global : local;   // a tie keeps this stream's
    pick.tokens.resize(static_cast<std::size_t>(b.value > a.value ? b.length : a.length));
    return std::move(pick.tokens);
}

IDraftSource::ValuedDraft SuffixPathDraft::propose_valued(const DraftContext& ctx) {
    if (!config_.by_value) return {};
    sync(ctx.slot, ctx.prompt_tokens, ctx.generated_tokens);
    Draft local = draft_from(*stream_, /*is_stream=*/true, config_.value_path_tau);
    Draft global;
    if (!global_.tokens.empty()) global = draft_from(global_, /*is_stream=*/false, config_.value_path_tau);
    const draft_value::Region region =
        draft_value::region_of(ctx.prompt_tokens, ctx.generated_tokens, config_.markers);
    const auto value = [&](const Draft& d) {
        return draft_value::best_length(*config_.table, region, d.match, d.steps, 1.0, *config_.prices).value;
    };
    const double a = value(local), b = value(global);
    // A tie keeps this stream's, unless it has no path at all.
    Draft& pick = b > a || local.tokens.empty() ? global : local;
    ValuedDraft out;
    out.accept = draft_value::cumulative_accept(*config_.table, region, pick.match, pick.steps);
    out.tokens = std::move(pick.tokens);
    return out;
}

}  // namespace qinf
