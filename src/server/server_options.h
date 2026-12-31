#pragma once
// server_options.h — qwenium-server's command line: one table with a row per
// flag (value type and range, help text, what it needs and excludes, whether
// --embed allows it). Parsing, --help and every check that needs no model read
// that table, so all of them run before a model is loaded. Checks that need
// the GGUF stay with the model adapter (engine_adapter.cpp).
//
// Tuning knobs (n-gram sizes, draft widths, scheduling switches) are not flags:
// they are `--tune name=value`, a second table of the same rows. A flag that was
// removed or moved is refused with what replaces it, never ignored.
// Unit test: tests/unit/test_server_options.cpp

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"

#include "listen_address.h"

namespace qinf::server {

// Slot ceiling of the generation server (--slots).
inline constexpr int kMaxServerSlots = 10;

struct ServerOptions {
    int port = 8080;
    std::string listen_on = kAllInterfaces;  // --host
    std::string model_path;
    std::string mmproj_path;             // vision projector GGUF
    int max_ctx = 2048;                  // per-slot context ceiling
    int max_slots = kMaxServerSlots;
    bool slots_set = false;

    std::string image_embed_cache_dir;
    std::string image_prefix_cache_dir;
    std::string prefix_cache_dir;
    ggml_type kv_type = GGML_TYPE_F32;
    bool chat_prefix_cache = true;       // on; --no-chat-prefix-cache turns it off
    bool fast_compaction = false;
    std::string conv_store_dir;
    long conv_store_max_gb = 20;
    long conv_store_max_age_days = 3;
    bool slot_fork = true;
    bool prefill_interleave = true;
    size_t prefill_decode_steps = 0;     // 0 = by time share
    size_t slot_checkpoints = 8;
    long long slot_room = 16384;   // --tune slot-room: tokens a slot's K/V grows by; 0 = all from the start
    bool slot_checkpoints_set = false;
    std::string token_log_path;
    std::string request_trace_path;
    bool repetition_guard = true;
    bool gguf_sampling = true;
    std::string reasoning_effort;        // --reasoning-effort; empty = the chat template's own
    bool flash_attn = false;
    bool persistent_graph = false;       // --persistent-graph given (on for every recipe that can)
    bool no_persistent_graph = false;    // --no-persistent-graph given
    double expert_cache_gb = 0.0;
    bool expert_cache_set = false;
    bool mmap_weights = false;           // --mmap-weights: the GPU reads the weights from the model file's own pages

    bool speculative = false;
    std::string speculative_mode = "pld";  // pld | mtp | suffix | dflash
    std::string draft_model_path;
    std::string short_list_path;           // --short-list; empty = every word is scored
    int pld_ngram_size = 3;
    int pld_max_draft = 5;
    // -1 = the architecture's default (qwen4exp 2, else 1). Depth 1 because on
    // a hybrid recipe acceptance falls and rollbacks rise with depth
    // (docs/note-mtp-step-breakdown.md: 28 / 23 / 18 tok/s at K=1/2/4).
    int mtp_max_draft = -1;
    std::string draft_sampling;            // match | sampled; empty = not given
    // -1 / SIZE_MAX = not given: the draft source's own default.
    int suffix_max_match_len = -1;
    int suffix_min_match_len = -1;
    int suffix_max_draft = -1;
    size_t suffix_max_indexed_tokens = SIZE_MAX;
    std::string suffix_length;             // empty = not given (copy speculation: "value")
    std::string guess_profile_path;        // --tune guess-profile; empty = the built-in prices and table
    bool multi_speculation = true;

    bool embed = false;                    // serve /v1/embeddings only

    // The persistent decode graph for a model of this architecture: on by
    // default for qwen4exp (exact width, bit-identical to a rebuilt graph), on
    // request elsewhere (n_kv is bucketed there: token-stable only).
    bool use_persistent_graph(const std::string& architecture) const {
        return !no_persistent_graph && (persistent_graph || architecture == "qwen4exp");
    }
};

struct OptionsResult {
    ServerOptions options;
    bool help = false;   // --help: print server_usage and exit 0
    std::string error;   // non-empty: print it and exit 1
};

// argv as main() gets it. An error names the flag, what was expected and what
// was given.
OptionsResult parse_server_options(int argc, const char* const* argv);

std::string server_usage(const char* prog);

// The names in the table, in --help order (for the unit test).
std::vector<std::string> server_flag_names();

// The names --tune takes (for the unit test).
std::vector<std::string> server_tune_names();

}  // namespace qinf::server
