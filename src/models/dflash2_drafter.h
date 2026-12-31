#pragma once
// dflash2_drafter.h — the DFlash2 drafter (GGUF arch "dflash"): guesses the next
// tokens of a target from the target's own hidden features.
//
// Responsibility: load the drafter GGUF and refuse one that does not fit the
//   target; keep its K/V of the committed positions; per call run one pass over
//   [pending token, MASK × 7] and walk the low-rank selector: up to 7 tokens,
//   each with the probability the selector gives it. Never a target, so not in
//   the model registry. Guesses only: the caller verifies them.
// Why its own file: not a ForwardPassBase recipe (no logits of its own to
//   sample, no KV the engine manages); the block convolution and the selector
//   are used by nothing else. FFN and attention come from src/layers/.
// State owned: the weights buffer, one scheduler, and per slot a K/V ring
//   addressed like FeatureRing (position % rows), plus 8 rows for the block
//   itself so the block never evicts context.
// Reference: llama.cpp src/models/dflash.cpp, dflash2.cpp, common/speculative.cpp.
// Unit test: tests/unit/test_dflash2_drafter.cpp

#include "i_feature_taps.h"
#include "../engine/model.h"
#include "../layers/short_list_head.h"
#include "draft_guess.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// What the drafter must fit.
struct DraftTargetShape {
    uint32_t n_embd = 0;
    uint32_t vocab = 0;
    uint32_t n_layers = 0;
};

struct Dflash2Config {
    uint32_t n_layers = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    uint32_t block = 0;   // rows of one pass: the pending token and the blanks. The file may be trained on more
    uint32_t window = 0, kernel = 0, group = 0, rank = 0, top_k = 0;
    uint32_t ctx_train = 0;
    float    freq_base = 0.0f, eps = 0.0f;
    int32_t  mask_token = -1;
    FeatureTapKind tap = FeatureTapKind::LayerInput;
    bool causal = false;  // a block row sees the rows before it; false: all rows of the block
    std::vector<uint32_t> target_layers;
};

// The config of `meta`, checked against `target`: architecture, selector, tap,
// widths, layers and every tensor's presence and shape. Throws naming the
// parameter, the expected and the actual value.
Dflash2Config check_dflash2(const ModelMetadata& meta, const DraftTargetShape& target);

// check_dflash2 on the file at `path`, against a target whose metadata (not
// its weights) is loaded: a wrong file fails before the long load. The message
// names the file.
Dflash2Config probe_dflash2(const std::string& path, const ModelMetadata& target);

// GPU bytes the drafter file will hold before its compute buffers are known (its weights as the file
// stores them, K/V for `n_slots`, and the target's feature rings it needs). Reads the file's tensor
// table only, so it can run before the target's weights load (the --expert-cache-gb memory check).
uint64_t estimate_dflash2_bytes(const std::string& path, const ModelMetadata& target, uint32_t n_slots);

// The selector's best path (or, with `draw`, a path drawn from its spread). `cand` holds n_pos × top_k token ids, `scores`
// n_pos × top_k (predecessor) × top_k (candidate), candidate fastest. At the
// first position every predecessor row is the same (its predecessor is the
// pending token, not a candidate).
DraftGuess walk_selector(const std::vector<int32_t>& cand, const std::vector<float>& scores,
                         uint32_t top_k, uint32_t n_pos, const SelectorDraw* draw = nullptr);

// Which rows of the target's output head a guess scores: ids [0, first) and the
// last `last` ids of the vocabulary. A byte-pair vocabulary lists its tokens
// roughly by how common they are, with the special tokens at the end, so a part
// of the head finds nearly every guess the whole head finds, and the head is
// half of what a guess reads. A token outside only costs a guess: the target
// verifies with its whole head.
struct ShortHead {
    static constexpr uint32_t kFirst = 98304, kLast = 512;
    // A written token outside the short head switches the slot's next guesses to
    // the whole one: text in a script whose tokens lie further back.
    static constexpr uint32_t kWholeGuesses = 16;

    uint32_t vocab = 0, first = 0, last = 0;

    // The whole vocabulary (last = 0) when it is not larger than the short head.
    static ShortHead of(uint32_t vocab);
    uint32_t rows() const { return first + last; }
    bool whole() const { return rows() == vocab; }
    bool covers(int32_t token) const;
    int32_t token_at(uint32_t row) const { return static_cast<int32_t>(row < first ? row : vocab - rows() + row); }
};

// The best `top_k` words of every blank and their scores from the target's output head.
struct GuessWords {
    ggml_tensor* ids    = nullptr;   // I32 [top_k, n_pos], token ids
    ggml_tensor* scores = nullptr;   // F32 [top_k, n_pos]
};

// `output`: the target's output head [n_embd, vocab]; `guess`: the blanks' states [n_embd, n_pos]. Scores the rows of
// `head` (every row with `whole_head`); `head_ids` maps them to token ids (I32 [1, head.rows()], unused when whole).
// With `list` (rough not null) the small copy of the output head picks list.n_list of the rows [0, head.first) (of
// every row with `whole_head`), and only those and the last head.last rows meet the head itself.
GuessWords build_guess_words(ggml_context* ctx, ggml_tensor* output, ggml_tensor* guess, const ShortHead& head,
                             ggml_tensor* head_ids, bool whole_head, uint32_t top_k, const ShortListHead& list);

class Dflash2Drafter {
public:
    // `target` must be loaded; its token embedding and output head are used and
    // must outlive this.
    Dflash2Drafter(const std::string& path, const Model& target, uint32_t n_slots);
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    const Dflash2Config& config() const { return cfg_; }
    // Rows the target's feature ring needs: the window plus slack for rewinds.
    uint32_t ring_rows() const { return cfg_.window + 256; }

    // Guesses for the tokens after `pending`, which sits at position `pos`, from
    // the rows of `features` below pos. Projects the rows not yet projected.
    DraftGuess draft(uint32_t slot, int32_t pending, uint32_t pos, FeatureRing& features,
                     const SelectorDraw* draw = nullptr);

    // Pick the words of a guess by the target's short list (--short-list, layers/short_list_head) instead of scoring
    // the whole short head. A word the list misses costs a guess. The tensors must outlive this. Before reserve().
    void set_short_list(const ShortListHead& head);
    // Words a blank. 1,024 lose about one right guess in 600; a shorter list is hardly faster.
    static constexpr int32_t kListWords = 1024;

    // Allocate the compute buffer for the largest passes now, so startup either
    // has the memory or fails, and compute_bytes() is final. Call before the
    // first request: it overwrites slot 0's K/V and feature rows.
    void reserve(FeatureRing& features);

    // What the last draft() did: rows projected, and seconds in each pass. The last (usually the only)
    // projection pass of a draft runs inside the block pass, so project_s counts the earlier ones only.
    struct Timing { uint32_t rows = 0; double project_s = 0.0, block_s = 0.0; };
    Timing last_timing() const { return timing_; }

    size_t weight_bytes() const;
    size_t kv_bytes() const;
    size_t compute_bytes() const;

private:
    struct Layer {
        ggml_tensor *attn_norm, *q, *k, *v, *out, *q_norm, *k_norm;
        ggml_tensor *attn_conv_base, *attn_conv_proj, *ffn_conv_base, *ffn_conv_proj;
        ggml_tensor *ffn_norm, *gate, *up, *down;
    };

    // Rows per projection pass: a long prompt's window is projected in pieces,
    // which keeps the compute buffer small at no cost to a decode step.
    static constexpr uint32_t kProjectRows = 256;

    // The nodes that write feature rows [first, end) of a slot into this drafter's K/V, and the host arrays
    // for their three inputs (uploaded once the graph is allocated).
    struct ProjectNodes {
        ggml_tensor *src = nullptr, *dst = nullptr, *pos = nullptr;
        std::vector<ggml_tensor*> k_written, v_written;   // per layer: the set_rows results a later read of that K/V must depend on
        std::vector<int32_t> s, p;
        std::vector<int64_t> d;
    };

    void load(const std::string& path, const Model& target);
    ProjectNodes build_project(ggml_context* ctx, ggml_cgraph* gf, uint32_t slot, uint32_t first, uint32_t end,
                               const FeatureRing& features);
    void upload_project(const ProjectNodes& pn);
    void project(uint32_t slot, uint32_t first, uint32_t end, const FeatureRing& features);
    // The block pass for `slot`; when `merge` is set, the projection of its rows [merge_first, merge_end) runs in the
    // same graph, ahead of the block's K/V writes (one allocation and one submission instead of two).
    DraftGuess run_block(uint32_t slot, int32_t pending, uint32_t pos, uint32_t lo, uint32_t hi, const FeatureRing& features,
                         const SelectorDraw* draw, bool merge, uint32_t merge_first, uint32_t merge_end, bool whole_head);
    ggml_tensor* convolve(ggml_context* ctx, ggml_tensor* x, ggml_tensor* dynamic, ggml_tensor* base,
                          uint32_t side) const;

    Dflash2Config cfg_;
    const Model*  target_ = nullptr;
    uint32_t      n_slots_ = 0, ring_rows_ = 0, kv_rows_ = 0;

    ggml_context*         weights_ctx_ = nullptr;
    ggml_backend_buffer_t weights_buf_ = nullptr;
    ggml_tensor *fc_ = nullptr, *enc_norm_ = nullptr, *out_norm_ = nullptr;
    ggml_tensor *sel_hidden_ = nullptr, *sel_prev_ = nullptr, *sel_next_ = nullptr;
    std::vector<Layer> layers_;

    ggml_context*         kv_ctx_ = nullptr;
    ggml_backend_buffer_t kv_buf_ = nullptr;
    std::vector<ggml_tensor*> kv_k_, kv_v_;   // [head_dim·n_head_kv, kv_rows·n_slots] F16

    ShortHead head_;
    ggml_tensor* head_ids_ = nullptr;         // I32 [1, head_.rows()] with the weights: the token id of each short-head row; null when whole
    std::vector<uint32_t> whole_left_;        // per slot: guesses left that score the whole head
    ShortListHead short_list_;                // set_short_list; without margins, kListWords a blank

    // Lowest position whose K/V this drafter holds, per slot. A rewind can move
    // the window back over rows the first projection skipped.
    std::vector<uint32_t> kv_lo_;

    ggml_backend_sched_t sched_ = nullptr;
    std::vector<uint8_t> graph_mem_;
    Timing timing_;
};
