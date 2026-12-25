#pragma once
// i_short_list.h — a recipe whose check pass can score a short list of words instead of every word.
//
// Optional interface beside ForwardPassBase's verify_tokens / commit_verified (like IFeatureTaps, IMtpHead): a front
// end finds it with a dynamic_cast. The pass and its commit rules are verify_tokens' own; only what comes back
// differs. Whether a list is enough for a request is the caller's to say (Sampler::takes_lists,
// short_list_holds in sampling/score_rows.h); when it is not, whole_scores gives every word's score for the
// same positions. Implemented by Qwen4.

#include "ggml-backend.h"

#include "../layers/short_list_head.h"

#include <cstdint>
#include <vector>

class IShortList {
public:
    virtual ~IShortList() = default;

    struct Listed {
        std::vector<int32_t> ids;      // [positions][n_list]
        std::vector<float>   rough;    // the scores the words were picked by
        std::vector<float>   scores;   // the output matrix's own
    };

    // The small copy of the output matrix (its tensors outlive this object). Before reserve_verify_staging.
    virtual void set_short_list(const ShortListHead& head) = 0;
    // Can the pass of n tokens at the slot's position return lists? Otherwise: verify_tokens.
    virtual bool can_verify_listed(uint32_t slot, uint32_t n) const = 0;
    virtual Listed verify_tokens_listed(const std::vector<int32_t>& tokens, uint32_t slot, ggml_backend_sched_t scheduler) = 0;
    // Every word's score for the positions of the last verify_tokens_listed ([n·vocab]); before its commit.
    virtual std::vector<float> whole_scores(ggml_backend_sched_t scheduler) = 0;
};
