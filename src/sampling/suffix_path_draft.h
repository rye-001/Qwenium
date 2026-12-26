#pragma once
// suffix_path_draft.h — copy drafting for speculative decoding: a greedy
// single path through the earlier occurrences of the current suffix
// (SuffixDecoding's scored rule; Qwen4's --speculative suffix, 2026-12-12).
//
// Responsibility: propose what comes after (prompt ++ generated) by copying.
//   1. Longest suffix match (min_match..max_match tokens) among the last
//      max_occurrences occurrences of the stream's final two tokens.
//   2. Walk forward through those occurrences, at each depth taking the most
//      frequent next token; stop when the product of its shares falls below
//      tau, at alpha × match length, at max_draft, or after a stop token.
//   Two sources are searched: this stream, and a global store of earlier
//   streams' outputs; the draft with the larger expected accepted length (sum
//   of the path probabilities) wins.
// Why its own source, not a config of SuffixDecoding: SuffixDecoding is
//   documented session-scoped with a fixed draft width; this one has a global
//   store, a probability cut and no window.
// Why these numbers: docs/architecture.md §5 — on recorded Qwen Code chats the
//   draft length control (tau + match cap) matters more than the source.
// State: a bigram index of each slot's current stream (a memo: checked against
//   the context on every call, rebuilt where it differs) and the global store
//   (in memory, bounded, shared by the slots). Proposals only; every token is still decided by the
//   model, so neither can change the output distribution.
// Unit test: tests/unit/test_suffix_path_draft.cpp

#include "draft_source.h"
#include "draft_value.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace qinf {

struct SuffixPathConfig {
    int    min_match = 2;
    int    max_match = 64;
    int    max_occurrences = 1024;
    int    max_draft = 15;
    double tau = 0.6;
    double alpha = 1.0;
    // Bound on the stream searched (its most recent tokens). 0 = all of it.
    std::size_t max_indexed_tokens = 0;
    // Global store bound; the oldest half is dropped when it fills. 0 = off.
    std::size_t max_global_tokens = 1u << 18;
    // A draft ends after one of these (it cannot be followed by more output).
    std::vector<int32_t> stop_tokens;

    // Draft length by expected value per region (draft_value.h) instead of the
    // tau cut: the path is walked down to `value_path_tau`, then its most
    // valuable prefix is proposed, or nothing if none beats a plain step.
    bool by_value = false;
    draft_value::Markers markers;
    double value_path_tau = 0.05;
    const draft_value::AcceptTable* table = nullptr;   // required with by_value
    const draft_value::PriceList* prices = &draft_value::kQwen4Prices;   // of this setup; outlives the source
};

class SuffixPathDraft : public IDraftSource {
public:
    explicit SuffixPathDraft(SuffixPathConfig config = {});

    std::vector<int32_t> propose(const DraftContext& ctx) override;
    bool needs_hidden_state() const override { return false; }
    bool values_drafts() const override { return config_.by_value; }
    // The more valuable source's whole path (up to max_draft), not cut.
    ValuedDraft propose_valued(const DraftContext& ctx) override;

    // Adds a finished output to the global store. propose() calls this itself
    // for the previous stream's output when the stream changes to another one.
    void add_to_global(const std::vector<int32_t>& output);
    std::size_t global_size() const { return global_.tokens.size(); }

    const SuffixPathConfig& config() const { return config_; }

    // One source's path after the current stream, walked until the path
    // probability drops below `tau`: what propose() chooses from. Public for
    // the offline replay that measures the acceptance table.
    struct Path {
        std::vector<int32_t> tokens;
        std::vector<draft_value::PathStep> steps;   // one per token
        int match = 0;                              // suffix tokens matched
    };
    Path path(const DraftContext& ctx, bool global_store, double tau);

private:
    // Tokens plus, per bigram, the positions just after each of its occurrences.
    struct Corpus {
        std::vector<int32_t> tokens;
        std::unordered_map<uint64_t, std::vector<int32_t>> ends;
        void push(int32_t t);
        void truncate(std::size_t n);
        void clear() { tokens.clear(); ends.clear(); }
    };
    struct Draft : Path {
        double score = 0;   // sum of the path probabilities
    };
    // One slot's stream as indexed. A memo: checked against the context on
    // every call.
    struct Stream {
        Corpus      corpus;
        std::size_t prompt_len = 0;
    };
    // Makes slot's index equal to prompt ++ generated and returns it; it is the
    // stream draft_from reads until the next call.
    void sync(uint32_t slot, const std::vector<int32_t>& prompt, const std::vector<int32_t>& generated);
    Draft draft_from(const Corpus& src, bool is_stream, double tau) const;

    SuffixPathConfig config_;
    std::unordered_map<uint32_t, Stream> streams_;   // one per slot
    const Corpus* stream_ = nullptr;                 // the slot last synced
    Corpus global_;
};

}  // namespace qinf
