#pragma once

#include "ggml.h"
// cli_args.h — the parsed command line, one struct.
//
// Responsibility: hold every CLI flag's resolved value so chat/complete/
//   session_mode read fields instead of re-parsing argv. Parsing itself and the
//   --help text live in cli/main.cpp; this is only the shape.
// Defaults here are user-visible contract (context_length, sampling params), so
//   changing one changes behaviour for every invocation that omits the flag.
// No unit test: a plain aggregate; the flags it carries are covered where they
//   take effect.

#include "../loader/chat_template.h"

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <sstream>
#include <iostream>

struct CliArgs {
    std::string model_path;
    std::string prompt;
    int max_tokens = 100;
    float temperature = 0.7f;
    float repetition_penalty = 1.1f;
    // Whether --repeat-penalty was actually passed. The greedy path needs to
    // tell "user asked for 1.1" from "nobody said anything": greedy defaults to
    // a true argmax, but an explicit --repeat-penalty must still be honored
    // rather than silently dropped (it used to be).
    bool repetition_penalty_set = false;
    int top_k = 40;
    float top_p = 0.95f;
    bool verbose = false;
    bool help = false;
    bool run_test = false;
    bool chat_mode = false;
    std::string vocab_prune_list_path;
    uint32_t context_length = 4096;
    std::string token_log_path;
    std::string grammar_file;
    std::string system_prompt;
    // Gemma 4 channel stream: show the model's thought channel (reasoning) in
    // chat, rendered dimmed, instead of suppressing it. On by default; the
    // thought is shown but never saved into the assistant turn history.
    bool show_thinking = true;  // --hide-thinking to suppress
    // Speculative decoding (docs/plan-mtp-decode.md D5). Bare `--speculative`
    // and `--speculative pld` mean PLD (back-compat); `--speculative mtp`
    // drafts with the model's trained NextN head (MTP-converted GGUFs only);
    // `--speculative suffix` drafts with SuffixDecoding (session-scoped,
    // adaptive-length n-gram lookup — sampling/suffix_decoding.h).
    bool speculative = false;
    std::string speculative_mode = "pld";  // "pld" | "mtp" | "suffix"
    int pld_ngram_size = 3;
    int pld_max_draft = 5;
    // --mtp-max-draft: tokens drafted BY THE HEAD per step (the sampled token
    // rides the verify batch in addition); upstream guidance: start at 2.
    // Default 1, not 2. Measured 2026-09-11 on Qwen3.6-35B-A3B-MTP
    // (docs/note-mtp-step-breakdown.md): depth is self-defeating on a
    // hybrid recipe. Acceptance falls 88%/69%/45% at K=1/2/4 while the
    // recurrent-state rollback (DeltaNet cannot rewind, so a partial
    // reject re-feeds the accepted prefix) fires on 28%/61%/95% of
    // rounds. Measured end-to-end: 28 / 23 / 18 tok/s.
    int mtp_max_draft = 1;
    // SuffixDecoding config (docs/architecture.md §5). Defaults match the
    // offline replay's measured settings — see suffix_decoding.h for why.
    // -1 / SIZE_MAX = not given: the draft source's own default
    // (sampling/draft_config.h).
    int suffix_max_match_len = -1;
    int suffix_min_match_len = -1;
    int suffix_max_draft = -1;
    size_t suffix_max_indexed_tokens = SIZE_MAX;
    std::string suffix_length;   // empty = not given (copy speculation: "value")
    // Persistent decode graph (docs/plan-persistent-decode-graph.md). Opt-in:
    // build+alloc the decode graph once per n_kv bucket and reuse it across
    // steps, skipping the per-step galloc replan (measured 1.32× on Qwen 3.6,
    // 20 → 27 tok/s). NOT byte-identical to the default exact-n_kv decode —
    // bucketing re-blocks the attention reduction, so it is token-stable
    // modulo ties (same status as speculative). Qwen3.5/3.6 + Gemma3 only
    // (persistent-capable recipes).
    bool persistent_graph = false;  // --persistent-graph
    bool mmap_weights = false;      // --mmap-weights
    // Expert streaming (engine/expert_store.h, docs/plan-expert-streaming.md):
    // MoE experts stay on the SSD; this many GB (2^30 bytes) of GPU memory hold
    // the per-layer expert caches and both whole-layer buffers. Off by default.
    bool   expert_cache_set = false;   // --expert-cache-gb was given
    double expert_cache_gb = 0.0;      // --expert-cache-gb N
    // Attention KV cache element type. F32 (default) is the byte-identical
    // historical behaviour; F16 halves KV memory and is token-stable but not
    // byte-identical, so receipts baselines are per-kv-type. Recurrent
    // (DeltaNet/SSM) state is unaffected -- it is always F32.
    // --kv-type <f32|f16|q8_0|q4_0> (and the --kv-f16 alias). Default F32 is
    // the historical, byte-identical path. Quantized types are flash-only --
    // see kv_type_requires_flash_refusal in state/kv_cache_simple.h.
    ggml_type kv_type = GGML_TYPE_F32;
    // Flash attention on the DECODE path: one ggml_flash_attn_ext replaces
    // kq / soft_max / kqv and the V transpose. Faster, NOT byte-identical (the
    // softmax reduces in a different order), and kq_soft never exists — so it
    // is refused together with the attention lens, whose tap reads exactly
    // that tensor. Supported by every recipe.
    bool flash_attn = false;        // --flash-attn
    // Vision: a single image applied to the first user turn. Both
    // must be set together; requires a Gemma multimodal-capable tokenizer.
    std::string image_path;    // --image: JPEG/PNG to attach to the first turn
    std::string mmproj_path;   // --mmproj: Gemma vision projector GGUF
    // Vision V1 (docs/plan-session-snapshot.md): opt-in disk-backed embedding
    // cache. A recurring image is encoded once per node ever (ViT skip);
    // empty = no persistent cache (per-session in-memory reuse only).
    std::string image_embed_cache_dir;  // --image-embed-cache: directory for cached embeddings
    // L2 prefix library (docs/plan-session-snapshot.md, Phase 4). Opt-in,
    // version-gated warm-prefix KV cache for a recurring system prompt: prefill
    // it once, reuse the blob to skip the prefill on later runs. Empty = off.
    std::string prefix_cache_dir;   // --prefix-cache: dir for warm system-prompt KV blobs
    // Vision V2 (docs/plan-session-snapshot.md): opt-in image-prefix KV cache.
    // The image turn's KV up to and including the image span is stored keyed by
    // (preceding context + image content_id); a later run with the SAME image +
    // context skips BOTH the ViT encode and the image-position prefill. Empty =
    // off.
    std::string image_prefix_cache_dir;  // --image-prefix-cache: dir for warm image-prefix KV blobs
    // L1 portable session snapshot (docs/plan-session-snapshot.md, Phase 2).
    std::string save_session_path;  // --save-session: write an L1 snapshot mid-decode
    std::string load_session_path;  // --load-session: resume a saved L1 snapshot
    int save_session_at = 4;        // --save-session-at: generated-token index to snapshot
    // Text embeddings (cli/embed_mode.h). --embed switches the run from
    // generation to embedding; the input is -p TEXT or --embed-in FILE (one
    // text per line), the output JSONL on stdout or in --embed-out FILE.
    bool embed = false;             // --embed
    std::string embed_in_path;      // --embed-in FILE
    std::string embed_out_path;     // --embed-out FILE
};

inline std::string make_readable(std::string str) {
        size_t pos = 0;
    while ((pos = str.find("\xC4\xA0", pos)) != std::string::npos) {
        str.replace(pos, 2, " ");
        pos += 1;
    }
    // NOTE: Gemma 4 channel/turn control markers are removed upstream by the
    // ChannelFilter in run_chat (loader/channel_filter.h) before print_token is
    // called, so no tag-stripping is needed here.
    return str;
}

inline void print_token(std::string str) {
    std::cout << make_readable(str) << std::flush;
}
