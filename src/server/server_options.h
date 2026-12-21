#pragma once
// server_options.h — qwenium-server's command line: one table with a row per
// flag (value type and range, help text, what it needs and excludes, whether
// --embed allows it). Parsing, --help and every check that needs no model read
// that table, so all of them run before a model is loaded. Checks that need
// the GGUF stay with the model adapter (http_server.cpp).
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
    bool chat_prefix_cache = false;
    bool fast_compaction = false;
    std::string conv_store_dir;
    long conv_store_max_gb = 20;
    long conv_store_max_age_days = 3;
    bool slot_fork = true;
    bool prefill_interleave = true;
    size_t prefill_decode_steps = 0;     // 0 = by time share
    size_t slot_checkpoints = 8;
    bool slot_checkpoints_set = false;
    std::string token_log_path;
    std::string request_trace_path;
    bool repetition_guard = true;
    bool gguf_sampling = true;
    bool conversational = false;
    bool flash_attn = false;
    bool persistent_graph = false;
    double expert_cache_gb = 0.0;
    bool expert_cache_set = false;

    bool speculative = false;
    std::string speculative_mode = "pld";  // pld | mtp | suffix | dflash
    std::string draft_model_path;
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
    bool multi_speculation = true;

    bool embed = false;                    // serve /v1/embeddings only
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

}  // namespace qinf::server
