#pragma once
// guess_profile.h — the numbers that decide how far to guess, for one setup, read from a file
// (--tune guess-profile=FILE; made by make-guess-profile).
//
// What a check of k tokens and a drafter pass cost depends on the machine, the model file, the
// short list and whether the experts are streamed; how often a drafter's guess is right depends on
// the drafter and its model. The lists built into sampling/ were measured for ONE setup (Qwen4
// UD-IQ4_XS, DFlash2, --short-list, M5 Pro). A profile holds another setup's own numbers and says
// what it was made for; it is refused anywhere else, not approximated.
// NOT in it: how often copied text repeats (draft_value.h, kQwen4Accept: the client's habits, not
// the setup's) and the prices of a pass shared by three slots (multi_verify_cost, built in).
// Model-free. JSON, one object:
//   format "qwenium-guess-profile", version 1, note (free text, optional)
//   made_for  { model, drafter: fingerprints of the files (gguf_file_fingerprint) or "none" / "mtp-head",
//               chip, expert_cache_gb (0 = experts in memory), short_list }
//   check_ms  [16]     a step that checks 1..16 tokens; the first is a plain step
//   shared_check_ms    [15], optional: one pass over two slots that checks 2..16 tokens in all; the first is one each.
//                      With it the drafter also guesses for two slots at once; without it they copy only, at built-in prices
//   drafter_ms         one drafter pass
//   drafter_accept     [3][7], optional: DrafterAcceptTable, for guesses under the match rule
//   option_odds        [3][4][11], optional: OptionOdds (guess_tree.h). With it the drafter's guesses may hold second
//                      options where the model can check them; without it they are rows
// Unit test: tests/unit/test_guess_profile.cpp

#include "sampling/hybrid_draft.h"

#include <array>
#include <optional>
#include <string>

namespace qinf::server {

struct GuessSetup {
    std::string model, drafter, chip;
    double      expert_cache_gb = 0.0;
    bool        short_list = false;
};

struct GuessProfile {
    GuessSetup  made_for;
    std::string note;
    std::array<double, draft_value::kMaxVerifyTokens> check_ms{};   // [k - 1] = k tokens
    std::optional<std::array<double, draft_value::kMaxVerifyTokens - 1>> shared_check_ms;   // [k - 2] = k tokens
    double      drafter_ms = 0.0;
    std::optional<DrafterAcceptTable> drafter_accept;
    std::optional<OptionOdds>         option_odds;

    draft_value::PriceList prices() const;                               // in plain steps
    double drafter_cost() const { return drafter_ms / check_ms[0]; }     // the same
};

// Throws naming the file, the field, what was expected and what was found.
GuessProfile read_guess_profile(const std::string& path);
void write_guess_profile(const std::string& path, const GuessProfile& profile);

// "" when a profile made for `made_for` fits `here`, else every field that differs.
std::string guess_profile_misfit(const GuessSetup& made_for, const GuessSetup& here);

// Size, the first MiB (names, types, shapes) and the last 64 KiB of the file, hashed: enough to tell
// two files apart, not a checksum. For a split model: of its first file.
std::string gguf_file_fingerprint(const std::string& path);
std::string chip_name();   // "Apple M5 Pro"

}  // namespace qinf::server
