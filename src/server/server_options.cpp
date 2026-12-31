// server_options.cpp — see server_options.h.

#include "server_options.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "inference_server.h"      // kMaxPrefillDecodeSteps
#include "slot_checkpoints.h"      // Policy::kMaxCap
#include "state/kv_cache_simple.h" // kv_type_from_string

namespace qinf::server {
namespace {

enum class Kind {
    Switch,       // no value
    Text,         // any value
    Integer,      // whole value is an integer in [lo, hi]
    Gigabytes,    // a number > 0
    Choice,       // one of `choices`
    Host,         // an IPv4 address or localhost
    KvType,       // a KV cache storage type
    Speculative,  // an optional value out of `choices`
    Tune,         // name=value, repeatable: the knobs in tune_table()
    Help,
};

struct Row {
    const char* name;
    const char* short_name;      // nullptr = none
    Kind kind;
    long long lo, hi;            // Integer only
    const char* choices;         // "a|b|c": Choice and Speculative
    const char* needs;           // a flag that must be given with this one
    const char* needs_why;
    const char* excludes;        // a flag that must not be given with this one
    const char* excludes_why;
    bool embed_ok;               // allowed with --embed
    void (*set)(ServerOptions&, const std::string& value, long long number);
    const char* help;
};

constexpr long long kIntMax = std::numeric_limits<int>::max();

const std::vector<Row>& table() {
    static const std::vector<Row> rows = {
        {"--port", "-p", Kind::Integer, 1, 65535, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.port = static_cast<int>(n); },
         "  --port,   -p PORT  Port to listen on (default: 8080)\n"},
        {"--host", nullptr, Kind::Host, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.listen_on = v; },
         "  --host ADDR        IPv4 address to listen on (default: 0.0.0.0, every network this machine is on; 127.0.0.1 or localhost: this machine only). There is no authentication\n"},
        {"--model", "-m", Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.model_path = v; },
         "  --model,  -m PATH  Path to model file\n"},
        {"--mmproj", "-j", Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.mmproj_path = v; },
         "  --mmproj, -j PATH  Vision projector GGUF (Gemma 3 / "
         "Gemma 4 / Qwen 3.5-family); enables image input on "
         "/v1/chat/completions\n"},
        {"--ctx", "-c", Kind::Integer, 1, kIntMax, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.max_ctx = static_cast<int>(n); },
         "  --ctx,    -c N     Per-slot context ceiling in tokens "
         "(default: 2048)\n"},
        {"--slots", "-s", Kind::Integer, 1, kMaxServerSlots, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.max_slots = static_cast<int>(n); o.slots_set = true; },
         "  --slots,  -s N     Concurrent slots, 1..10 (default: 10). "
         "Fewer slots = more context headroom.\n"},
        {"--image-embed-cache", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.image_embed_cache_dir = v; },
         "  --image-embed-cache DIR   Opt-in disk cache: encode each "
         "image once per node (V1, ViT skip)\n"},
        {"--image-prefix-cache", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.image_prefix_cache_dir = v; },
         "  --image-prefix-cache DIR  Opt-in disk cache: skip ViT + "
         "image-position prefill for a recurring (context,image) (V2). "
         "Refused on an M-RoPE recipe (Qwen 3.5-family): it places "
         "the question by KV rows, not M-RoPE positions\n"},
        {"--prefix-cache", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.prefix_cache_dir = v; },
         "  --prefix-cache DIR        Opt-in disk cache: skip the "
         "prefill of a recurring system prompt (text path)\n"},
        {"--kv-f16", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.kv_type = GGML_TYPE_F16; },
         "  --kv-f16                  Opt-in: store the attention KV "
         "cache as F16 instead of F32 (halves KV memory). Token-stable, "
         "not byte-identical; recurrent state stays F32\n"},
        {"--kv-type", nullptr, Kind::KvType, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions&, const std::string&, long long) {},
         "  --kv-type f32|f16|q8_0|q4_0  Storage type of the attention KV cache "
         "(default: f32; --kv-f16 is --kv-type f16). A quantized type needs "
         "--flash-attn\n"},
        {"--chat-prefix-cache", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.chat_prefix_cache = true; },
         "  --chat-prefix-cache       On by default (the flag is accepted and changes nothing): retain "
         "each slot's KV and prefill only the new turn of a growing conversation "
         "(transparent, token-identical; text path)\n"},
        {"--no-chat-prefix-cache", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, "--chat-prefix-cache", "one turns it on, the other off", false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.chat_prefix_cache = false; },
         "  --no-chat-prefix-cache    Turn the chat prefix cache off: every request prefills "
         "its whole prompt. Costs the kept slot state and its speed-up\n"},
        {"--fast-compaction", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.fast_compaction = true; },
         "  --fast-compaction         (qwen4exp, muse-glimmer; needs the chat prefix cache): "
         "answer Qwen Code's compaction requests from the slot that holds the "
         "conversation, when it can be told apart, without thinking first\n"},
        {"--conv-store", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.conv_store_dir = v; },
         "  --conv-store DIR          (qwen4exp, muse-glimmer; needs the chat prefix cache): "
         "keep slot state on disk and restore an evicted or finished "
         "conversation instead of prefilling it again. Off by default\n"},
        {"--conv-store-max-gb", nullptr, Kind::Integer, 1, 4096, nullptr,
         "--conv-store", nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.conv_store_max_gb = static_cast<long>(n); },
         "  --conv-store-max-gb N     Size cap of --conv-store, least "
         "recently used out first (default: 20)\n"},
        {"--conv-store-max-age-days", nullptr, Kind::Integer, 1, 3650, nullptr,
         "--conv-store", nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.conv_store_max_age_days = static_cast<long>(n); },
         "  --conv-store-max-age-days N  A node not used for N days is "
         "removed with its descendants (default: 3)\n"},
        {"--token-log", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.token_log_path = v; },
         "  --token-log PATH          Opt-in: append the token ids of every completed "
         "request. Ids are reversible to the prompt text: treat the file as sensitive\n"},
        {"--request-trace", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.request_trace_path = v; },
         "  --request-trace PATH      Opt-in: append one JSON line per "
         "finished request -- how its prompt was served, queue/prefill/"
         "total time, prefix hashes. No text, no token ids\n"},
        {"--no-repetition-guard", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.repetition_guard = false; },
         "  --no-repetition-guard     Turn off the runaway guard. By "
         "default a generation whose last tokens are one block "
         "(<=512 tokens) repeated >=8 times over >=2048 tokens ends "
         "early with finish_reason \"length\" (logged and traced as "
         "\"repetition\") instead of running to max_tokens\n"},
        {"--no-gguf-sampling", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.gguf_sampling = false; },
         "  --no-gguf-sampling        Ignore the model's recommended "
         "sampling (GGUF general.sampling.temp/top_k/top_p/min_p). "
         "By default a request that leaves a field out gets the "
         "GGUF's value, then the built-in; with this flag an absent "
         "temperature is greedy and min_p is off\n"},
        {"--reasoning-effort", nullptr, Kind::Choice, 0, 0, "low|medium|high|xhigh",
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.reasoning_effort = v; },
         "  --reasoning-effort low|medium|high|xhigh  (muse-glimmer): how much the model thinks "
         "when a request does not say. Default: the chat template's own, xhigh\n"},
        {"--flash-attn", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.flash_attn = true; },
         "  --flash-attn              Opt-in: flash attention "
         "(one fused kernel per attention layer) on prefill and "
         "decode. Token-stable, not byte-identical. Every recipe.\n"},
        {"--persistent-graph", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.persistent_graph = true; },
         "  --persistent-graph        Reuse one batched decode graph "
         "across steps (rebuilt when the slot set or its shape changes, "
         "and after any prefill chunk). On by default for Qwen4 (exact width, bit-identical "
         "to a rebuilt graph); opt-in for Qwen3.5/3.6 + Gemma3 (n_kv bucketed, token-"
         "stable). Costs one extra decode compute buffer on the GPU\n"},
        {"--no-persistent-graph", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, "--persistent-graph", "one turns it on, the other off", false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.no_persistent_graph = true; },
         "  --no-persistent-graph     Rebuild the batched decode graph every step, also on Qwen4\n"},
        {"--expert-cache-gb", nullptr, Kind::Gigabytes, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.expert_cache_set = true; },
         "  --expert-cache-gb N       Opt-in: MoE models bigger than RAM. The experts stay on the SSD; "
         "N GB (2^30 bytes) of GPU memory hold a per-layer expert cache and two whole-layer "
         "buffers (all slots share it). Same logits as resident, bit for bit; slower the less "
         "is cached. The whole process is held to 65% of RAM (checked before the load and "
         "after the reservations). Metal, MoE models only; refused with --mmproj, --embed\n"},
        {"--mmap-weights", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, "--expert-cache-gb", "the mapped weights would hold the experts the cache keeps out of memory", false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.mmap_weights = true; },
         "  --mmap-weights            The GPU reads the weights from the model file's own pages instead of a "
         "copy: same output and speed, a much faster start, and after 3 idle minutes macOS can "
         "take the memory for other programs without swapping (the next request reads it back "
         "from the file, about 2 s for 19 GB). Do not change or delete the file while the "
         "server runs. Metal only; refused with --embed\n"},
        {"--speculative", nullptr, Kind::Speculative, 0, 0, "pld|mtp|suffix|dflash",
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.speculative = true; if (!v.empty()) o.speculative_mode = v; },
         "  --speculative [pld|mtp|suffix|dflash]  Opt-in: speculative "
         "decoding; bare/pld = Prompt Lookup, mtp = trained "
         "NextN head (MTP GGUFs only; qwen4exp: copy first, else the head), suffix = session-scoped "
         "adaptive-length lookup (qwen4exp, muse-glimmer: suffix only, run as copy speculation: "
         "one pass per step, exact at any temperature). Engages only when exactly one "
         "slot is active (falls back to batched decode otherwise, "
         "logged once) and never on a slot running a per-request "
         "grammar. Token-stable, not byte-identical. dflash (qwen4exp, muse-glimmer): suffix "
         "plus a drafter model for the steps copying has nothing for; needs "
         "--draft-model (which alone already means dflash).\n"},
        {"--draft-model", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.draft_model_path = v; },
         "  --draft-model PATH        DFlash2 drafter GGUF made for this model. "
         "Alone it means --speculative dflash; with any other --speculative mode it is refused\n"},
        {"--short-list", nullptr, Kind::Text, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.short_list_path = v; },
         "  --short-list PATH         A small copy of the output matrix (GGUF, made for this model file by "
         "make-short-list; qwen4exp). A check of guesses then scores only the few thousand words it picks, "
         "when the request's sampling needs no others (top_k 1..128, no grammar, no penalty) and the list "
         "holds by its own measure; otherwise every word, as without it. The --draft-model drafter picks "
         "its words by it too\n"},
        {"--draft-sampling", nullptr, Kind::Choice, 0, 0, "match|sampled",
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.draft_sampling = v; },
         "  --draft-sampling match|sampled  Guesses of --speculative dflash (any model "
         "that takes it) or mtp (qwen4exp): match (default) = the drafter's best, kept "
         "when the sampler draws it; sampled = drawn from its spread, kept with "
         "probability min(1, p/q). Same output distribution; a seed gives other text\n"},
        {"--tune", nullptr, Kind::Tune, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, false,
         [](ServerOptions&, const std::string&, long long) {},
         "  --tune NAME[=VALUE]       Tuning knob, repeatable; a switch takes no value. They help to find a "
         "bug and nobody needs them daily. The names:\n"},
        {"--embed", nullptr, Kind::Switch, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.embed = true; },
         "  --embed                   Serve an embedding model "
         "(e.g. EmbeddingGemma-2): POST /v1/embeddings (OpenAI shape, "
         "float or base64), GET /health, GET /v1/models only. --ctx "
         "bounds one input in tokens; --flash-attn applies; "
         "--mmproj (a gemma4v image tower) adds image_url items; "
         "generation flags are refused\n"},
        {"--help", "-h", Kind::Help, 0, 0, nullptr,
         nullptr, nullptr, nullptr, nullptr, true,
         [](ServerOptions&, const std::string&, long long) {},
         "  --help,   -h       Show this help\n"},
    };
    return rows;
}

// The tuning knobs of `--tune name=value`. `row.name` is the knob's name (no dashes);
// `arg` is what --help shows after the "=" (nullptr: a switch, no value). Each was
// a flag of its own until 2026-12-22; those are refused with this table's name.
struct Knob {
    Row row;
    const char* arg;
};

const std::vector<Knob>& tune_table() {
    static const std::vector<Knob> knobs = {
        {{"pld-ngram", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.pld_ngram_size = static_cast<int>(n); },
          "    pld-ngram=N             PLD n-gram match size "
          "(default: 3)\n"}, "N"},
        {{"pld-max-draft", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.pld_max_draft = static_cast<int>(n); },
          "    pld-max-draft=K         PLD max draft tokens "
          "(default: 5)\n"}, "K"},
        {{"mtp-max-draft", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.mtp_max_draft = static_cast<int>(n); },
          "    mtp-max-draft=K         MTP head draft depth per "
          "step (default: 1; qwen4exp: 2, from the gate's tuning)\n"}, "K"},
        {{"suffix-max-match", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.suffix_max_match_len = static_cast<int>(n); },
          "    suffix-max-match=N      Suffix: longest n-gram "
          "tried first (default: 12)\n"}, "N"},
        {{"suffix-min-match", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.suffix_min_match_len = static_cast<int>(n); },
          "    suffix-min-match=N      Suffix: shortest n-gram "
          "tried (default: 2)\n"}, "N"},
        {{"suffix-max-draft", nullptr, Kind::Integer, 1, kIntMax, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.suffix_max_draft = static_cast<int>(n); },
          "    suffix-max-draft=K      Suffix: draft width B "
          "(default: 4; qwen4exp: 15)\n"}, "K"},
        {{"suffix-max-indexed", nullptr, Kind::Integer, 0, std::numeric_limits<long long>::max(), nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.suffix_max_indexed_tokens = static_cast<size_t>(n); },
          "    suffix-max-indexed=N    Suffix: cap on indexed "
          "session tokens (default: 8192)\n"}, "N"},
        {{"suffix-length", nullptr, Kind::Choice, 0, 0, "value|tau",
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.suffix_length = v; },
          "    suffix-length=value|tau copy speculation: draft length "
          "by expected value per region (default) or the earlier probability "
          "cut\n"}, "value|tau"},
        {{"guess-profile", nullptr, Kind::Text, 0, 0, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.guess_profile_path = v; },
          "    guess-profile=FILE      copy speculation: what checking guesses costs on this setup "
          "(JSON, from make-guess-profile), instead of the built-in list for UD-IQ4_XS with --short-list "
          "on an M5 Pro. Refused when it was made for another model file, drafter, chip or expert cache\n"}, "FILE"},
        {{"no-multi-speculation", nullptr, Kind::Switch, 0, 0, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.multi_speculation = false; },
          "    no-multi-speculation    qwen4exp copy drafting on a sole decoding "
          "slot only; by default 2-3 decoding slots are verified in one pass\n"}, nullptr},
        {{"prefill-decode-steps", nullptr, Kind::Integer, 1, static_cast<long long>(qinf::InferenceServer::kMaxPrefillDecodeSteps), nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.prefill_decode_steps = static_cast<size_t>(n); },
          "    prefill-decode-steps=K  While a prefill is in flight: exactly "
          "K batched decode steps after each prefill chunk (1-64; none when "
          "nothing decodes). Default: decode steps run until decode has had "
          "a quarter of the time since the chunk started\n"}, "K"},
        {{"no-prefill-interleave", nullptr, Kind::Switch, 0, 0, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.prefill_interleave = false; },
          "    no-prefill-interleave   Prefill a text prompt in one piece, holding every "
          "other slot's decode for its whole length. Default: prefill in chunks of "
          "<= 2048 tokens, batched decode steps for the other slots between "
          "chunks, concurrent prefills taking turns (same numerics; image prefill "
          "and --speculative stay in one piece)\n"}, nullptr},
        {{"no-slot-fork", nullptr, Kind::Switch, 0, 0, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.slot_fork = false; },
          "    no-slot-fork            With the chat prefix cache: do not "
          "copy a still-decoding slot's prefix into a free slot for "
          "a request that forks its conversation (it is then "
          "prefilled cold). Default: copy\n"}, nullptr},
        {{"slot-checkpoints", nullptr, Kind::Integer, 1, static_cast<long long>(qinf::slot_ckpt::Policy::kMaxCap), nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.slot_checkpoints = static_cast<size_t>(n); o.slot_checkpoints_set = true; },
          "    slot-checkpoints=N      With the chat prefix cache: recurrent-"
          "state checkpoints kept per slot on a hybrid model "
          "(Qwen 3.5/3.6/4), 1-64. Default 8: the end of the system "
          "prompt, one every 16384 tokens, the prompt ends and reuse "
          "boundaries. 1 or 2 = the previous behaviour (the last "
          "prompt end and the reuse boundary). Each costs one "
          "recurrent state of host RAM (~63 MB on Qwen4)\n"}, "N"},
        {{"slot-room", nullptr, Kind::Integer, 0, 1048576, nullptr,
          nullptr, nullptr, nullptr, nullptr, false,
          [](ServerOptions& o, [[maybe_unused]] const std::string& v, [[maybe_unused]] long long n) { o.slot_room = n; },
          "    slot-room=N             On Qwen4: a slot's K/V memory "
          "starts at N tokens and grows by N as its conversation "
          "does (~22.5 KB per token; a multiple of 4). Default "
          "16384; 0 = room for the whole context (-c) in every "
          "slot from the start. Not with --expert-cache-gb\n"}, "N"},
    };
    return knobs;
}

int knob_index(const std::string& name) {
    const auto& knobs = tune_table();
    for (size_t i = 0; i < knobs.size(); ++i)
        if (name == knobs[i].row.name) return static_cast<int>(i);
    return -1;
}

std::string tune_names_listed() {
    std::string out;
    for (const Knob& k : tune_table()) out += (out.empty() ? "" : ", ") + std::string(k.row.name);
    return out;
}

// A flag that is gone. Every old tuning flag is here by its knob, then the one
// that was removed outright.
std::string gone_message(const std::string& arg) {
    if (arg == "--conversational")
        return "--conversational: removed, with conversation_id and /v1/conversations. The chat prefix "
               "cache (on by default) reuses a conversation's KV when the next request sends its full history";
    if (arg.compare(0, 2, "--") != 0) return "";
    const int at = knob_index(arg.substr(2));
    if (at < 0) return "";
    const Knob& k = tune_table()[static_cast<size_t>(at)];
    return arg + ": moved, use --tune " + k.row.name + (k.arg ? std::string("=") + k.arg : std::string());
}

int row_index(const std::string& name) {
    const auto& rows = table();
    for (size_t i = 0; i < rows.size(); ++i)
        if (name == rows[i].name || (rows[i].short_name && name == rows[i].short_name))
            return static_cast<int>(i);
    return -1;
}

bool one_of(const std::string& value, const char* choices) {
    const std::string all = std::string("|") + choices + "|";
    return !value.empty() && value.find('|') == std::string::npos &&
           all.find("|" + value + "|") != std::string::npos;
}

// Checks one value against its row and stores it. Returns the error, or empty.
std::string apply_value(const Row& row, const std::string& shown, const std::string& value, ServerOptions& o) {
    const std::string& name = shown;
    long long number = 0;
    std::string stored = value;
    switch (row.kind) {
    case Kind::Integer: {
        char* end = nullptr;
        errno = 0;
        number = std::strtoll(value.c_str(), &end, 10);
        if (value.empty() || *end != '\0' || errno != 0 || number < row.lo || number > row.hi)
            return name + ": expected an integer in [" + std::to_string(row.lo) + ", " +
                   std::to_string(row.hi) + "], actual '" + value + "'";
        break;
    }
    case Kind::Gigabytes:
        try {
            size_t used = 0;
            o.expert_cache_gb = std::stod(value, &used);
            if (used != value.size() || !(o.expert_cache_gb > 0.0)) throw std::invalid_argument(value);
        } catch (const std::exception&) {
            return name + ": expected a number of GB > 0, actual '" + value + "'";
        }
        break;
    case Kind::Choice:
        if (!one_of(value, row.choices)) {
            std::string listed = row.choices;
            for (size_t at; (at = listed.find('|')) != std::string::npos;) listed.replace(at, 1, " or ");
            return name + ": expected " + listed + ", actual '" + value + "'";
        }
        break;
    case Kind::Host:
        stored = listen_address(value);
        if (stored.empty())
            return name + ": expected an IPv4 address or localhost, actual: '" + value + "'";
        break;
    case Kind::KvType:
        if (kv_type_from_string(value, &o.kv_type) != KvTypeSupport::Ok)
            return name + ": expected one of " + kv_type_choices() + ", actual '" + value + "'";
        break;
    default:
        break;
    }
    row.set(o, stored, number);
    return "";
}

// `--tune name[=value]`: the knob is looked up, its value checked like a flag's.
std::string apply_tune(const std::string& spec, ServerOptions& o) {
    const size_t eq = spec.find('=');
    const std::string name = spec.substr(0, eq);
    const int at = knob_index(name);
    if (at < 0)
        return "--tune: expected one of " + tune_names_listed() + ", actual '" + name + "'";
    const Row& row = tune_table()[static_cast<size_t>(at)].row;
    const std::string shown = "--tune " + name;
    if (row.kind == Kind::Switch) {
        if (eq != std::string::npos)
            return shown + ": expected no value (a switch), actual '" + spec.substr(eq + 1) + "'";
        row.set(o, "", 0);
        return "";
    }
    if (eq == std::string::npos)
        return shown + ": expected a value (--tune " + name + "=" + tune_table()[static_cast<size_t>(at)].arg +
               "), actual: none";
    return apply_value(row, shown, spec.substr(eq + 1), o);
}

// The checks between flags. `given` is parallel to the table.
std::string check_combinations(const ServerOptions& o, const std::vector<bool>& given) {
    const auto& rows = table();

    // A quantized KV cache is readable only by the flash attention kernel: the
    // materialized path transposes V, which would take ggml's silent CPU
    // fallback (architecture.md section 3).
    if (kv_type_is_quantized(o.kv_type) && !o.flash_attn)
        return kv_type_requires_flash_refusal(o.kv_type);

    if (o.embed)
        for (size_t i = 0; i < rows.size(); ++i)
            if (given[i] && !rows[i].embed_ok)
                return std::string("--embed: expected no ") + rows[i].name +
                       " (the embedding server has no generation path), actual: " +
                       rows[i].name + " given";

    for (size_t i = 0; i < rows.size(); ++i) {
        if (!given[i]) continue;
        const Row& row = rows[i];
        if (row.needs && !given[row_index(row.needs)])
            return std::string(row.name) + ": expected " + row.needs +
                   (row.needs_why ? std::string(" (") + row.needs_why + ")" : std::string()) +
                   ", actual: not given";
        if (row.excludes && given[row_index(row.excludes)])
            return std::string(row.name) + ": expected no " + row.excludes + " (" + row.excludes_why +
                   "), actual: " + row.excludes + " given";
    }

    // The rules that depend on a flag's value.
    if (!o.chat_prefix_cache && o.fast_compaction)
        return "--fast-compaction: expected the chat prefix cache on (it answers from that cache's slots), "
               "actual: --no-chat-prefix-cache given";
    if (!o.chat_prefix_cache && !o.conv_store_dir.empty())
        return "--conv-store: expected the chat prefix cache on (the store restores slots of that cache), "
               "actual: --no-chat-prefix-cache given";
    const bool dflash = o.speculative && o.speculative_mode == "dflash";
    const std::string mode = o.speculative ? "--speculative " + o.speculative_mode
                                           : std::string("no --speculative");
    if (!o.draft_sampling.empty() && !(o.speculative && (dflash || o.speculative_mode == "mtp")))
        return "--draft-sampling: expected --speculative dflash or mtp, actual " + mode;
    if (dflash && o.draft_model_path.empty())
        return "--speculative dflash: expected --draft-model, actual: not given";
    if (!o.draft_model_path.empty() && !dflash)
        return "--draft-model: expected no --speculative or --speculative dflash, actual: " + mode;
    if (!o.short_list_path.empty() && !(o.speculative && o.speculative_mode != "pld"))
        return "--short-list: expected --speculative suffix, dflash or mtp (it shortens the check of guesses), actual: " + mode;
    if (!o.short_list_path.empty() && o.expert_cache_set)
        return "--short-list: expected no --expert-cache-gb (its checks are not kept, so they score every word), actual: given";
    if (dflash && o.suffix_length == "tau")
        return "--tune suffix-length: expected 'value' with --speculative dflash (it chooses between copy "
               "and the drafter by value), actual 'tau'";
    if (!o.guess_profile_path.empty() && !(o.speculative && o.speculative_mode != "pld"))
        return "--tune guess-profile: expected --speculative suffix, dflash or mtp, actual " + mode;
    if (!o.guess_profile_path.empty() && o.suffix_length == "tau")
        return "--tune guess-profile: expected --tune suffix-length 'value' (the other rule has no prices), actual 'tau'";
    // mtp also needs the model's head: the adapter checks that after the load.
    if (!o.multi_speculation && !(o.speculative && o.speculative_mode != "pld"))
        return "--tune no-multi-speculation: expected --speculative suffix, dflash or mtp (qwen4exp), actual " + mode;
    return "";
}

}  // namespace

OptionsResult parse_server_options(int argc, const char* const* argv) {
    OptionsResult result;
    ServerOptions& o = result.options;
    const auto& rows = table();
    std::vector<bool> given(rows.size(), false);
    const std::string prog = argc > 0 ? argv[0] : "qwenium-server";
    const std::string see_help = "\nRun '" + prog + " --help' for the list of options.";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const int at = row_index(arg);
        if (at < 0) {
            const std::string gone = gone_message(arg);
            result.error = !gone.empty() ? gone : "argument: expected a known flag, actual '" + arg + "'" + see_help;
            return result;
        }
        const Row& row = rows[at];
        given[at] = true;
        if (row.kind == Kind::Help) {
            result.help = true;
            return result;
        }
        std::string value;
        if (row.kind == Kind::Speculative) {
            // Bare --speculative is pld: the next argument is taken only when it is a mode.
            if (i + 1 < argc && one_of(argv[i + 1], row.choices)) value = argv[++i];
        } else if (row.kind != Kind::Switch) {
            if (i + 1 >= argc) {
                result.error = arg + ": expected a value, actual: end of arguments" + see_help;
                return result;
            }
            value = argv[++i];
        }
        result.error = row.kind == Kind::Tune ? apply_tune(value, o) : apply_value(row, row.name, value, o);
        if (!result.error.empty()) return result;
    }
    // --draft-model has no other meaning than the DFlash drafter.
    if (!o.draft_model_path.empty() && !o.speculative) {
        o.speculative = true;
        o.speculative_mode = "dflash";
    }
    // --kv-type f32 is the default, not a choice of another cache.
    if (o.kv_type == GGML_TYPE_F32) given[row_index("--kv-type")] = false;
    result.error = check_combinations(o, given);
    return result;
}

std::string server_usage(const char* prog) {
    std::string out = std::string("Usage: ") + prog + " [options]\nOptions:\n";
    for (const Row& row : table()) {
        out += row.help;
        if (row.kind == Kind::Tune)
            for (const Knob& k : tune_table()) out += k.row.help;
    }
    return out;
}

std::vector<std::string> server_flag_names() {
    std::vector<std::string> names;
    for (const Row& row : table()) names.push_back(row.name);
    return names;
}

std::vector<std::string> server_tune_names() {
    std::vector<std::string> names;
    for (const Knob& k : tune_table()) names.push_back(k.row.name);
    return names;
}

}  // namespace qinf::server
