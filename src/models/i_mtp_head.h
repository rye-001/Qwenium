#pragma once
// i_mtp_head.h — the capability a recipe offers to run its own trained
// next-token head as a drafter (Qwen4's NextN block). Sits next to
// i_mtp_draftable.h and i_feature_taps.h.
//
// Why a seam beside IMtpDraftable and not an extension of it: that one is
//   stateless (the caller hands over the last hidden vector, the head keeps a
//   private KV for the length of one call) and shaped for Qwen 3.6, whose head
//   reads one hidden row. Qwen4's head is an attention block whose own cache
//   must hold a row for EVERY token the trunk saw, and its input is the trunk's
//   hyper-connection residual (4 x n_embd floats a row), so the recipe keeps
//   per slot a residual ring and a cursor of valid head rows. A stateful
//   catch-up/step pair is the common shape; Gemma-style assistant drafters
//   (target hidden + own KV) fit it. Not implemented there.
//
// Off by default: a recipe that was not asked builds exactly the graphs it
//   built before and holds no head memory (the head's weights are loaded with
//   the model either way).
// Exactness never depends on the head: its guesses are verified like any other.
//
// Row p of the head holds (token at p, trunk residual of row p-1). A slot's
//   valid rows are [0, mtp_valid_rows(slot)).

#include <cstdint>
#include <vector>

struct MtpRow {
    std::vector<float> logits;   // the head's prediction after this row (vocab)
    std::vector<float> hidden;   // its residual after the row, when asked for
};

class IMtpHead {
public:
    virtual ~IMtpHead() = default;

    // The file carries the head's weights.
    virtual bool has_mtp_head() const = 0;

    // Allocate the head's caches, residual ring (`ring_rows` deep per slot),
    // scheduler and graph arena. Once, before any pass. Refuses by name (expected,
    // actual) a file without the head or with a head of another shape.
    // The ring must hold the longest stretch the head can lag the trunk:
    // one prefill chunk plus the lag at which the caller catches up.
    virtual void enable_mtp_head(uint32_t ring_rows) = 0;
    virtual bool mtp_head_enabled() const = 0;
    // Device bytes the enabled head holds (caches, ring), for the startup log.
    virtual size_t mtp_head_bytes() const = 0;
    // Device bytes of the head's own scheduler's compute buffers (0 before enable). Counted by the
    // expert-cache memory check, which sees the head's scheduler only through this.
    virtual size_t mtp_compute_bytes() const { return 0; }

    // Rows of `slot` the head holds true inputs for. Lowered by every rewind,
    // clear and restore.
    virtual uint32_t mtp_valid_rows(uint32_t slot) const = 0;
    // Trunk rows of `slot` the head has not seen: cache position - valid rows.
    // The caller catches up before the ring wraps over them.
    virtual uint32_t mtp_lag(uint32_t slot) const = 0;
    // Head rows through the trunk's last fed row. No logits. Call after each
    // prefill chunk and whenever lag nears the ring depth.
    virtual void mtp_catch_up(uint32_t slot) = 0;

    // Catch up, then the head row of `pending` (the sampled token the trunk has
    // not fed; its residual is the trunk's last row's). The row's logits, and
    // its residual when `want_hidden`. The slot's valid rows end with `pending`'s.
    virtual MtpRow mtp_first(uint32_t slot, int32_t pending, bool want_hidden) = 0;
    // One more head row beyond the valid ones: `token` at `row` with `hidden`
    // (a previous row's residual). Written to the cache, not counted as valid:
    // the next catch-up rewrites it with the trunk's own inputs.
    virtual MtpRow mtp_next(uint32_t slot, int32_t token, const std::vector<float>& hidden, uint32_t row) = 0;

    // The trunk's residual of `row` of `slot` (mtp_hidden_width() floats), or empty
    // when the ring no longer holds it. Kept with a checkpoint and a stored node, so
    // a rewind, a fork or a restore can go on without a gap.
    virtual std::vector<float> mtp_residual(uint32_t slot, uint32_t row) const = 0;
    // Put it back (after the slot's position was set past `row`).
    virtual void mtp_set_residual(uint32_t slot, uint32_t row, const std::vector<float>& residual) = 0;

    // Head rows a slot can hold (the context). mtp_next refuses a row at or past it.
    virtual uint32_t mtp_row_limit() const = 0;

    // Floats in one residual (hyper-connection streams x embedding).
    virtual uint32_t mtp_hidden_width() const = 0;
};
