#pragma once
// prompt_budget.h — the CLI's pre-prefill prompt-size guard.
//
// Responsibility: one check every CLI mode that prefills a prompt runs BEFORE
//   it hands tokens to the KV cache, so an oversized prompt is refused instead
//   of being prefilled in full and failing on the first decode row.
//
// Why it exists: without it a 131,993-token prompt at --ctx-size 131072 was
//   prefilled completely (162 s) and only then threw from the QSA plan builder
//   ("make_qsa_plan: row expected < n_ctx_max"). The minutes of prefill are
//   wasted and the error surfaces far from its cause.
//
// The message mirrors the server's guard (src/server/inference_server.h,
// "prompt too large; expected: <= N tokens, actual: M") so both front ends
// refuse the same request the same way. `context_length` is the value handed to
// create_forward_pass, i.e. the KV cache's n_ctx_max — the ceiling the decode
// rows are checked against.
//
// Throws PromptTooLarge (a std::runtime_error): complete and session modes let
// it reach main.cpp, which prints it once and exits 1; chat catches it by type
// and resets the conversation, as it does for a KV-cache overflow, so a turn
// that no longer fits never ends the session.
//
// One row is kept for the reply: a prompt that fills the context exactly would
// still be prefilled in full and fail on the first decode row, so the bound is
// prompt + 1 <= context — the server's guard uses the same bound.
//
// The same header carries the decode-side half of the same budget — how many
// rows may still be written — as two pure functions the CLI decode loops read
// instead of counting KV rows themselves.
//
// Unit test: tests/unit/test_prompt_budget.cpp.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

struct PromptTooLarge : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Refuse a prompt that leaves no KV row for the reply in `context_length`. `prompt_tokens` is
// the total the slot would hold afterwards — for a chat turn, the rows already
// in the slot plus this turn's tokens. A context_length of 0 means "no limit",
// matching the server's max_context == 0 convention.
inline void require_prompt_fits(std::size_t prompt_tokens,
                                std::uint32_t context_length) {
    if (context_length > 0 && prompt_tokens + 1 > context_length) {
        throw PromptTooLarge(
            "prompt too large; expected: <= " + std::to_string(context_length - 1) +
            " tokens, actual: " + std::to_string(prompt_tokens));
    }
}

// KV rows still writable on a slot holding `rows_written` rows under a
// `context_length` ceiling: clamped at 0, and unbounded when the ceiling is 0
// ("no limit").
inline std::size_t rows_left(std::size_t rows_written,
                             std::uint32_t context_length) {
    if (context_length == 0) return std::numeric_limits<std::size_t>::max();
    return rows_written >= context_length ? 0 : context_length - rows_written;
}

// Whether a speculative step may start with `room` rows left: it writes one row
// for its own token plus one per draft token, and the draft length is chosen
// inside SpeculativeDecoder, so the only safe bound is declining to start.
inline bool room_for_speculation(std::size_t room, std::size_t widest_draft) {
    return room > widest_draft;
}