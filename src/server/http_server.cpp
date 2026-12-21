// http_server.cpp
// Minimal HTTP server for Qwen inference with OpenAI-compatible API
//
// Build dependencies:
//   - cpp-httplib (header-only): https://github.com/yhirose/cpp-httplib
//   - nlohmann/json (header-only): https://github.com/nlohmann/json
//
// Usage:
//   ./qwenium-server [--port 8080] [--model path/to/model.gguf]
//
// The FILE keeps the generic name; the BINARY does not. A process list is
// shared with every other program on the machine, so `http_server` there named
// nothing — `qwenium-server` says whose server it is (src/server/CMakeLists.txt).

#include "inference_server.h"
#include "prefill_plan.h"

// You'll need these headers - they're header-only libraries
// Place them in your include path or vendor them
#include "httplib.h"
#include "nlohmann/json.hpp"

// Your existing headers
#include "engine/model.h"
#include "engine/worst_case_reserve.h"
#include "engine/graph_compute.h"
#include "engine/decode_graph_cache.h"
#include "models/model_registry.h"
#include "loader/tokenizer.h"
#include "loader/chat_template.h"
#include "loader/channel_filter.h"
#include "sampling/sampling.h"
#include "sampling/sampling_defaults.h"  // request > GGUF > built-in sampling fallback
#include "sampling/grammar_vocab.h"  // GBNF constrained output (per-slot grammar)

// Vision (image input on /v1/chat/completions). The whole image pipeline lives
// in ServerVision (server_vision.{h,cpp}) and is inert unless the server is
// started with --mmproj: a text-only server never constructs one, and a
// text-only request never touches it. http_server.cpp keeps only the data-URI
// decode + capability gate it needs to route an image request.
#include "image_data_uri.h"
#include "server_vision.h"
#include "embedding_service.h"
#include "tool_request.h"
#include "tool_stream.h"
#include "reply_end.h"
#include "stream_heartbeat.h"
#include "loader/tool_format.h"
// Text prefix cache (server §1 decision A follow-on): the shipped, transparent,
// content-keyed L2 PrefixLibrary wired into the TEXT prefill path — a recurring
// system-prompt block skips its prefill on a HIT (mirrors the vision V2 move).
#include "session/prefix_library.h"
#include "session/slot_snapshot.h"
#include "session/conv_store.h"
#include "health.h"
#include "engine/expert_streaming.h"      // --expert-cache-gb
#include "listen_address.h"

// Speculative decoding (--speculative [pld|mtp|suffix|dflash]): reuses the CLI's
// exact draft-source seam and verify/rewind/checkpoint machinery
// (docs/architecture.md §5/§6) — no second verify path. The verify/rewind
// adapter itself (make_speculative_verify/rewind below) is intentionally
// NOT pulled in from cli/speculative_bridge.h: that header lives under the
// OTHER front end, and including it here would put a server -> cli
// dependency edge in the tree for ~15 lines of glue. Reimplemented inline;
// flagged in the task report as a smell worth a real home (sampling/ or
// models/) if a third front end ever needs it too.
#include "sampling/speculative.h"
#include "sampling/suffix_path_draft.h"
#include "sampling/hybrid_draft.h"      // --speculative dflash
#include "sampling/draft_config.h"
#include "sampling/draft_source.h"
#include "models/i_mtp_draftable.h"
#include "models/dflash2_drafter.h"  // --draft-model
#include "models/i_mtp_head.h"      // --speculative mtp on qwen4exp
#include "models/mtp_head_drafter.h"
#include "sampled_verify.h"         // --draft-sampling sampled
#include <random>
#include "models/graph_arena.h"     // FP_GRAPH_SIZE (MTP head's dedicated scheduler)
#include "state/deltanet_state.h"   // DeltaNetState::checkpoint/restore/release

#include <iostream>
#include <thread>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <atomic>
#include <ctime>
#include <cstdint>
#include <optional>
#include <algorithm>
#include <cstdlib>
#include <map>

using json = nlohmann::json;

// Global for signal handling. The watcher thread in main() polls this and does
// the actual shutdown (inference.stop() then http.stop()).
std::atomic<bool> g_shutdown_requested{false};
// Which signal arrived, for the watcher to report. sig_atomic_t because a
// signal handler may only touch a lock-free atomic or a volatile sig_atomic_t.
volatile std::sig_atomic_t g_shutdown_signal = 0;
static_assert(std::atomic<bool>::is_always_lock_free,
              "g_shutdown_requested is written from a signal handler and must be lock-free");

// Bind before anything else starts, and fail loud when the port is taken.
// cpp-httplib's default sets SO_REUSEPORT on macOS, so a second server bound
// the same busy port and the kernel split connections between two models.
// SO_REUSEADDR alone still allows a restart over TIME_WAIT. listen() used to
// swallow a failed bind: the server printed its banner and then hung.
// port_answers covers the case SO_REUSEADDR lets through (listen_address.h).
bool bind_or_report(httplib::Server& http, const std::string& address, int port) {
    if (qinf::server::port_answers(address, port)) {
        std::cerr << "--port: expected a free port, actual: " << address << ":" << port
                  << " is taken by a server that is already running" << std::endl;
        return false;
    }
    http.set_socket_options([](socket_t sock) {
        int yes = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const void*>(&yes), sizeof(yes));
    });
    if (http.bind_to_port(address, port)) return true;
    const int err = errno;
    std::cerr << (err == EADDRNOTAVAIL ? "--host: expected an address of this machine, actual: "
                                       : "--port: expected a free port, actual: ")
              << address << ":" << port
              << " cannot be bound (" << std::strerror(err) << ")" << std::endl;
    return false;
}

// ASYNC-SIGNAL-SAFE ONLY. This used to print the signal number here, and that
// was a latent hang: std::cout's operator<< allocates and takes the stream
// lock, so a SIGTERM landing while any thread was mid-log would deadlock the
// handler against the lock its own interrupted thread already held — and a
// handler that never returns is a process that ignores SIGTERM forever and
// needs SIGKILL. Set the flags and nothing else; the watcher thread is an
// ordinary thread and may print freely.
void signal_handler(int signal) {
    g_shutdown_signal    = signal;
    g_shutdown_requested = true;
}

// Helper to clean up token artifacts
std::string normalize_output(const std::string& output) {
    std::string normalized = output;
    
    // Replace Ä  (U+0120, UTF-8: C4 A0) with space - common in BPE tokenizers
    std::string g_char = "\xC4\xA0";  // UTF-8 encoding of Ä 
    size_t pos = 0;
    while ((pos = normalized.find(g_char, pos)) != std::string::npos) {
        normalized.replace(pos, g_char.length(), " ");
        pos += 1;
    }
    
    // Replace ÄŠ (U+010A, UTF-8: C4 8A) with newline - common in BPE tokenizers
    std::string c_char = "\xC4\x8A";  // UTF-8 encoding of ÄŠ
    pos = 0;
    while ((pos = normalized.find(c_char, pos)) != std::string::npos) {
        normalized.replace(pos, c_char.length(), "\n");
        pos += 1;
    }
    
    // Remove end-of-turn / EOS markers. Qwen (<|im_end|>) and Gemma
    // (<end_of_turn>, <eos>) markers are both listed — they are mutually
    // exclusive in practice (a model emits only its own), so the union is
    // safe cross-family and keeps this free function model-agnostic. (F6)
    std::vector<std::string> end_tokens = {
        "<|im_end|>", "<|endoftext|>", "</s>",
        "<end_of_turn>", "<eos>",
        // Gemma 4 IT's native end-of-turn marker. It IS a stop token (so the
        // slot halts before folding it into output_text), but the raw id is
        // still pushed to the SSE stream before the stop fires — strip it so the
        // streamed delta doesn't leak the literal marker.
        "<turn|>"};
    for (const auto& token : end_tokens) {
        pos = normalized.find(token);
        if (pos != std::string::npos) {
            normalized = normalized.substr(0, pos);
        }
    }

    // NB: Gemma 4 channel framing (the <|channel>/<channel|> thought channel) is
    // NOT stripped here. This function runs PER TOKEN (it backs detokenize_), and
    // the ChannelFilter is a state machine that spans tokens — running it
    // per-token resets its state every call, so the <|channel> marker is consumed
    // but the following "thought" name + content leak through on the next token.
    // Channel stripping is therefore applied at the RESPONSE BOUNDARY instead:
    // one-shot ChannelFilter::strip over the full assembled output_text for
    // non-streaming responses, and a single stateful ChannelFilter::feed() per
    // request for SSE streaming (mirroring the CLI). The BPE char fixups and
    // end-marker removal above ARE per-token-safe and stay here.
    return normalized;
}

// =============================================================================
// Integration layer: Wire up InferenceServer to your Qwen implementation
// =============================================================================
class QweniumServerIntegration {
    static constexpr int MAX_SLOTS = 10;

public:
    QweniumServerIntegration(const std::string& model_path, int max_ctx_per_slot = 2048,
                          int max_slots = MAX_SLOTS,
                          const std::string& mmproj_path = "",
                          const std::string& image_embed_cache_dir = "",
                          const std::string& image_prefix_cache_dir = "",
                          const std::string& prefix_cache_dir = "",
                          ggml_type kv_type = GGML_TYPE_F32,
                          bool gguf_sampling = true,
                          const std::string& draft_model_path = "",
                          bool want_mtp_head = false,
                          qinf::engine::ExpertStreamingRequest* expert_streaming = nullptr)
        : max_ctx_per_slot_(max_ctx_per_slot),
          max_slots_(max_slots < 1 ? 1 : (max_slots > MAX_SLOTS ? MAX_SLOTS : max_slots)),
          kv_type_(kv_type) {

        std::cout << "Loading model from: " << model_path << std::endl;
        // Register architectures BEFORE load_metadata: the GGUF loader validates
        // the model's architecture against the registered allow-list, so the
        // registry must be populated first or every load fails with an empty
        // "expected one of:" list.
        register_builtin_models();
        // --mmproj signals the vision pipeline: allow a checkpoint carrying
        // image-placeholder tokens instead of refusing it as multimodal-only
        // (mirrors the CLI; harmless for a text export, which still loads as text).
        model_.load_metadata(model_path, /*allow_multimodal=*/!mmproj_path.empty());

        // What a request that leaves a sampling field out gets: the GGUF's
        // recommended values (general.sampling.*), else the built-ins. A key of
        // the wrong type is a fail-loud load error (GGUFKVBag names key,
        // expected type and actual type).
        {
            const GGUFKVBag& kv = model_.get_metadata().raw_kv;
            qinf::GgufSampling g;
            g.temperature = kv.get_float_opt("general.sampling.temp");
            g.top_k       = kv.get_int32_opt("general.sampling.top_k");
            g.top_p       = kv.get_float_opt("general.sampling.top_p");
            g.min_p       = kv.get_float_opt("general.sampling.min_p");
            sampling_defaults_ = qinf::make_sampling_defaults(g, gguf_sampling);
            std::cout << "Sampling defaults: " << sampling_defaults_.describe() << std::endl;
        }

        // A wrong --draft-model file fails here, before the long load.
        std::optional<Dflash2Config> draft_config;
        if (!draft_model_path.empty())
            draft_config = probe_dflash2(draft_model_path, model_.get_metadata());

        // --expert-cache-gb: every refusal, with the numbers, before any weights load.
        if (expert_streaming) {
            expert_streaming->ctx_per_slot = static_cast<uint32_t>(max_ctx_per_slot_);
            expert_streaming->slots = static_cast<uint32_t>(max_slots_);
            expert_streaming->kv_type = kv_type_;
            // Drafters (stage 5b): what they add to the pre-load estimate. The head's experts are
            // weights (prepare loads them resident), counted there.
            expert_streaming->drafter_bytes = 0;
            if (draft_config) {
                expert_streaming->drafter_bytes +=
                    estimate_dflash2_bytes(draft_model_path, model_.get_metadata(), static_cast<uint32_t>(max_slots_));
            }
            if (want_mtp_head && model_.get_metadata().architecture == "qwen4exp") {
                const GGUFKVBag& kv = model_.get_metadata().raw_kv;
                const auto& md = model_.get_metadata();
                const uint64_t n_ctx = static_cast<uint64_t>(max_ctx_per_slot_);
                const uint64_t kvd = static_cast<uint64_t>(md.attention_head_count_kv) * md.attention_key_length;
                const uint64_t idx_dim = kv.get_uint32("qwen4exp.attention.indexer.key_length");
                const uint64_t hc = kv.get_uint32("qwen4exp.hyper_connection.count");
                const uint64_t elem = ggml_type_size(kv_type_) / ggml_blck_size(kv_type_);   // blck 1 for F32/F16
                expert_streaming->drafter_bytes += static_cast<uint64_t>(max_slots_) *
                    (n_ctx * 2 * kvd * elem + n_ctx * 2 * idx_dim * 4 + uint64_t(kMtpRingRows) * hc * md.embedding_length * 4);
            }
            if (const std::string refusal = qinf::engine::expert_streaming_prepare(model_, *expert_streaming);
                !refusal.empty())
                throw std::runtime_error(refusal);
        }

        model_.load_tensors();

        // F6: build the tokenizer with the architecture's registered
        // TokenizerConfig (NOT a config-less default). For Gemma this carries the
        // SPM normalizer, byte-fallback, BOS, and the <start_of_turn>/<end_of_turn>
        // specials; without it the server byte-explodes Gemma's control tokens
        // into garbage. Mirrors core/model.cpp's tokenizer init.
        const std::string& arch = model_.get_metadata().architecture;
        tokenizer_ = std::make_unique<Tokenizer>(&model_.get_metadata(),
                                                 lookup_tokenizer_config(arch));
        // One sampler + (optional) grammar per slot — control state is per-slot,
        // like KV. Default each sampler to greedy; prepare_slot() rebuilds a
        // slot's sampler/grammar from its request when that request is assigned.
        slot_samplers_.resize(max_slots_);
        slot_openers_.resize(max_slots_);
        for (auto& s : slot_samplers_)
            s = std::make_unique<qinf::GreedySampler>();
        slot_grammars_.resize(max_slots_);  // null unless a request sets a grammar

        // Cache the vocabulary once (id -> token string). Passed as token_strs to
        // sample() so a slot's grammar can mask logits, and used to build each
        // grammar slot's TokenTrie. ~vocab_size strings; built a single time.
        // DECODED text, as GrammarVocab requires ("vocab[i] is the decoded
        // string of token i") and the CLI chat path already does: the raw
        // GGUF strings spell a space "Ġ" / "▁" and a newline "Ċ", so until
        // 2026-10-27 a server grammar with a space or newline in a literal
        // could never match an ordinary token (the tool-call grammars of
        // docs/plan-tool-calling.md P4 are full of both).
        {
            const size_t n = tokenizer_->get_vocabulary().size();
            vocab_.reserve(n);
            for (size_t i = 0; i < n; ++i) vocab_.push_back(tokenizer_->decode(static_cast<int32_t>(i)));
        }

        // F6: render prompts with the architecture's registered ChatTemplate
        // (Qwen <|im_start|> vs Gemma <start_of_turn> vs Gemma-4's own markers),
        // not a hardwired Qwen string.
        chat_template_ = lookup_chat_template(arch);
        if (!chat_template_)
            throw std::runtime_error(
                "QweniumServerIntegration: no chat template registered for arch '" +
                arch + "'");
        std::cout << "Tokenizer + chat template wired for arch=" << arch << std::endl;

        // Tool calling (docs/plan-tool-calling.md): a format only for a GGUF
        // chat template that was measured (its renderings gated byte for
        // byte); any other model refuses tool requests by name.
        if (const auto tmpl = model_.get_metadata().raw_kv.get_string_opt("tokenizer.chat_template")) {
            tool_template_sha16_ = qinf::tools::template_sha16(*tmpl);
            tool_format_ = qinf::tools::lookup_tool_format(tool_template_sha16_);
        }
        if (tool_format_) {
            const std::string opener = tool_format_->call_opener();
            const int32_t opener_id = tokenizer_->get_special_token_id(opener);
            const auto& vocab = model_.get_metadata().id_to_token;
            if (opener_id < 0 || static_cast<size_t>(opener_id) >= vocab.size() || vocab[opener_id] != opener)
                throw std::runtime_error(
                    "QweniumServerIntegration: tool format " + std::string(qinf::tools::to_string(tool_format_->dialect())) +
                    " call opener '" + opener + "': expected one special token, actual: not in the vocabulary");
            std::cout << "Tool calling: " << qinf::tools::to_string(tool_format_->dialect())
                      << " (template " << tool_template_sha16_ << ")" << std::endl;
        } else {
            std::cout << "Tool calling: off (template "
                      << (tool_template_sha16_.empty() ? "absent" : tool_template_sha16_)
                      << " is not a measured tool template)" << std::endl;
        }

        // Initialize forward pass with max_slots_ slots (KV cache is sized
        // ctx × slots × kv_type_, so fewer slots frees context headroom — the
        // right trade for one-request-at-a-time delegation). --kv-f16 halves
        // that term; recurrent state is unaffected.
        const auto& srv_meta = model_.get_metadata();
        std::cout << "KV cache type: "
                  << (kv_type_ == GGML_TYPE_F32 ? "f32 (default)"
                      : (std::string(kv_type_name(kv_type_)) + " (--kv-type)"))
                  << std::endl;
        forward_pass_ = create_forward_pass(
            model_, &srv_meta, max_ctx_per_slot_, max_slots_, kv_type_);
        slot_checkpoint_ids_.assign(max_slots_, {});
        slot_checkpoint_resid_.assign(max_slots_, {});
        
        scheduler_ = model_.get_scheduler();

        // The drafter's taps add graph nodes, so they go on before any reserve.
        if (draft_config) load_drafter(draft_model_path, *draft_config);
        // --speculative mtp on a qwen4exp file: the head's caches and residual ring
        // also add graph nodes, so they go on before the reserve too. Any other
        // architecture keeps its own MTP path (enable_speculative).
        if (want_mtp_head && model_.get_metadata().architecture == "qwen4exp") {
            if (!prefix_cache_dir.empty())
                throw std::runtime_error("--speculative mtp: expected no --prefix-cache (its blobs do not carry the "
                                         "head's rows), actual: " + prefix_cache_dir);
            load_mtp_head();
        }

        // Reserve memory for the maximum batch size to prevent reallocation
        // errors.
        reserve_max_batch();

        // Vision projector (image input). Stays null for a text-only server; a
        // successful construction is what `vision_enabled()` reports. Fail-loud
        // ctor (no image hook / missing markers) propagates out of here.
        if (!mmproj_path.empty()) {
            vision_ = std::make_unique<ServerVision>(
                model_, *forward_pass_, *tokenizer_, model_mutex_,
                max_ctx_per_slot_, mmproj_path, image_embed_cache_dir,
                image_prefix_cache_dir);
        }

        // Text prefix cache (--prefix-cache): opt-in, version-gated, transparent.
        // Requires a recipe that exposes its KV cache(s); refuse loudly at setup
        // if not (opt-in explicit, the F9 rule). Null => no text prefix caching.
        if (!prefix_cache_dir.empty()) {
            if (forward_pass_->snapshot_kv_caches().empty())
                throw std::runtime_error(
                    "QweniumServerIntegration: parameter '--prefix-cache': expected a "
                    "recipe that exposes its KV cache(s) (snapshot_kv_caches "
                    "non-empty), actual: a recipe without L2 snapshot support (" +
                    model_label() + ")");
            text_prefix_lib_ = std::make_unique<PrefixLibrary>(
                prefix_cache_dir,
                qinf::snapshot::make_snapshot_header(
                    model_.get_metadata(), forward_pass_->snapshot_kv_caches()));
            std::cout << "Text: prefix cache '" << prefix_cache_dir
                      << "' (skip recurring system-prompt prefill)" << std::endl;
        }

        std::cout << "Model loaded successfully" << std::endl;
    }

    // --speculative mtp on qwen4exp: the recipe's own head (IMtpHead).
    void load_mtp_head() {
        head_ = dynamic_cast<IMtpHead*>(forward_pass_.get());
        if (!head_)
            throw std::runtime_error("--speculative mtp: architecture '" + model_.get_metadata().architecture +
                                     "' expected to offer an MTP head (IMtpHead), actual: it does not");
        if (!head_->has_mtp_head())
            throw std::runtime_error("--speculative mtp: field '" + model_.get_metadata().architecture +
                                     ".nextn_predict_layers' expected >= 1, actual 0 -- this GGUF carries no "
                                     "NextN head");
        head_->enable_mtp_head(kMtpRingRows);
        std::cout << "MTP head ON (--speculative mtp): " << (head_->mtp_head_bytes() >> 20) << " MiB for "
                  << max_slots_ << " slot(s) at " << max_ctx_per_slot_ << " tokens (caches and a residual ring of "
                  << kMtpRingRows << " rows a slot); the head follows every prefill chunk." << std::endl;
    }
    bool head_enabled() const { return head_ != nullptr; }

    // --draft-model: the DFlash2 drafter and the target's feature taps.
    void load_drafter(const std::string& path, const Dflash2Config& config) {
        auto* taps = dynamic_cast<IFeatureTaps*>(forward_pass_.get());
        if (!taps || !taps->supports_feature_tap(config.tap))
            throw std::runtime_error("--draft-model: architecture '" + model_.get_metadata().architecture +
                                     "' expected to offer the attn_input feature tap, actual: it does not");
        drafter_ = std::make_unique<Dflash2Drafter>(path, model_, static_cast<uint32_t>(max_slots_));
        taps->enable_feature_taps(config.tap, config.target_layers, drafter_->ring_rows());
        features_ = taps->feature_ring();
        drafter_->reserve(*features_);
        const auto mib = [](size_t bytes) { return static_cast<size_t>((bytes + (1u << 19)) >> 20); };
        std::cout << "Drafter (--draft-model " << path << "): " << config.n_layers << " layers, taps on layers ";
        for (size_t i = 0; i < config.target_layers.size(); ++i)
            std::cout << (i ? "," : "") << config.target_layers[i];
        std::cout << ". Memory: weights " << mib(drafter_->weight_bytes()) << " MiB, compute "
                  << mib(drafter_->compute_bytes()) << " MiB, K/V " << mib(drafter_->kv_bytes())
                  << " MiB and feature rings " << mib(features_->bytes()) << " MiB for " << max_slots_
                  << " slot(s)" << std::endl;
    }

    // --expert-cache-gb: once everything the server allocates at start exists (every slot, the
    // main scheduler's reserve, the persistent graph's scheduler, copy drafting's staging), refuse
    // to serve when a scheduler that can run a MoE graph was not attached to the store, or when
    // the real total is over the cap. Call after enable_persistent_graph and enable_speculative.
    // False = print was done, the caller exits. True without a store.
    bool check_expert_streaming() {
        qinf::engine::ExpertStore* store = model_.expert_store();
        if (!store) return true;
        std::vector<ggml_backend_sched_t> scheds{scheduler_};
        if (graph_cache_) scheds.push_back(graph_cache_->scheduler());
        // Every scheduler that can run a MoE graph over the banks must be attached; one that is not
        // would read past the cache. Two schedulers are NOT attached, on purpose, because none of
        // their graphs reads a streamed tensor: the DFlash2 drafter's (dense weights, no experts;
        // its graph builders refuse a moe_slot node) and the MTP head's (its experts are loaded
        // resident and its MoE build gets no banks; its graph builder refuses a moe_slot node).
        // --mmproj is still refused with the flag.
        std::string unattached;
        if (drafter_) unattached += "DFlash2 drafter (dense)";
        if (head_) {
            const uint32_t n_main = model_.get_metadata().block_count - model_.get_metadata().nextn_predict_layers();
            const ggml_tensor* e = model_.find_tensor("blk." + std::to_string(n_main) + ".ffn_gate_exps.weight");
            if (!e || !e->buffer) {
                std::cerr << "--expert-cache-gb: expected the MTP head's experts resident (blk." << n_main
                          << ".ffn_gate_exps.weight in a buffer), actual: " << (e ? "a stub" : "absent") << std::endl;
                return false;
            }
            unattached += std::string(unattached.empty() ? "" : ", ") + "MTP head (experts resident)";
        }
        if (!unattached.empty())
            std::cout << "[expert-cache] schedulers not attached to the store (no streamed tensor in their graphs): "
                      << unattached << std::endl;
        for (ggml_backend_sched_t sc : scheds)
            if (!store->is_attached(sc)) {
                std::cerr << "--expert-cache-gb: expected every scheduler that runs a MoE graph attached to the "
                             "expert store, actual: one is not (refusing to serve)" << std::endl;
                return false;
            }
        if (copy_speculation_) forward_pass_->reserve_verify_staging();   // counted now, not at the first verify
        qinf::engine::ExpertStreamingTotals totals;
        totals.ctx_per_slot = static_cast<uint32_t>(max_ctx_per_slot_);
        totals.slots = static_cast<uint32_t>(max_slots_);
        totals.kv_type = kv_type_;
        totals.schedulers = scheds;
        if (drafter_) totals.extra_bytes += drafter_->weight_bytes() + drafter_->kv_bytes() + drafter_->compute_bytes() +
                                            (features_ ? features_->bytes() : 0);
        if (head_) totals.extra_bytes += head_->mtp_head_bytes() + head_->mtp_compute_bytes();
        if (const std::string over = qinf::engine::expert_streaming_check_total(model_, totals); !over.empty()) {
            std::cerr << over << std::endl;
            return false;
        }
        std::cout << qinf::engine::expert_streaming_start_line(model_) << std::endl;
        return true;
    }

    // --expert-cache-gb: after a prefill pass the store fills each layer's cache with the experts
    // the pass used (the next turn of that conversation then starts warm). While ANOTHER slot is
    // busy those caches belong to its decode: a long prompt's pass would replace the experts it
    // decodes with. Fill only when this prefill is the only busy slot. Under model_mutex_.
    void apply_expert_fill_rule() {
        qinf::engine::ExpertStore* store = model_.expert_store();
        if (!store) return;
        const bool others_busy = active_slots_ && active_slots_->load() > 1;
        store->set_fill_from_passes(!others_busy);
    }

    // The store's counters, for the log (the stats line of --persistent-graph's kind).
    void log_expert_stats() {
        std::lock_guard<std::mutex> lock(model_mutex_);
        std::string line;
        const std::string bad = qinf::engine::expert_streaming_report(model_, &line);
        if (!line.empty()) std::cout << line << std::endl;
        if (!bad.empty()) std::cerr << bad << std::endl;
    }

    // --fast-compaction (fast_compaction.h). Qwen4 only: its compaction replay is
    // the one measured. Refused by name otherwise.
    bool enable_fast_compaction() {
        const auto& md = model_.get_metadata();
        if (md.architecture != "qwen4exp") {
            std::cerr << "--fast-compaction: expected a qwen4exp model (the one whose compaction "
                         "replies were measured), actual: " << md.architecture << std::endl;
            return false;
        }
        turn_start_id_ = special_token_id("<|im_start|>");
        if (turn_start_id_ < 0) {
            std::cerr << "--fast-compaction: expected '<|im_start|>' as a special token, actual: not in "
                         "the vocabulary" << std::endl;
            return false;
        }
        std::cout << "Fast compaction ON (--fast-compaction): Qwen Code's compaction requests are "
                     "answered without a think block, the later ones from the slot that holds the "
                     "conversation (--request-trace route compaction-shared / compaction-warm)."
                  << std::endl;
        return true;
    }
    bool fast_compaction() const { return turn_start_id_ >= 0; }

    // Only owns a raw resource when --speculative mtp built a dedicated
    // scheduler for the NextN head (mirrors cli/complete.cpp's own
    // ggml_backend_sched_free at end of run_complete; the server's instance
    // lives for the process, so this is the equivalent teardown point).
    // --conv-store: slot state on disk, restored instead of re-prefilled.
    // Qwen4 only (the one recipe whose restore is gated); refused by name
    // otherwise. Call before configure_server.
    bool enable_conv_store(const std::string& dir, uint64_t max_bytes, uint32_t max_age_days) {
        const auto& md = model_.get_metadata();
        if (md.architecture != "qwen4exp") {
            std::cerr << "--conv-store: expected a qwen4exp model (the one recipe whose restore from "
                         "disk is gated), actual " << md.architecture << std::endl;
            return false;
        }
        qinf::session::ConvStore::Options opt;
        opt.dir = dir;
        opt.max_bytes = max_bytes;
        opt.max_age_days = max_age_days;
        opt.identity = qinf::snapshot::make_snapshot_header(md, forward_pass_->snapshot_kv_caches());
        // A ggml or kernel-patch change can change the rows' bits.
        opt.identity.qwenium_version = std::hash<std::string>{}(
            std::string(ggml_version()) + "/" + ggml_commit());
        conv_store_ = std::make_shared<qinf::session::ConvStore>(opt);
        const auto st = conv_store_->stats();
        std::cout << "Conversation store ON (--conv-store " << dir << "): cap "
                  << (max_bytes >> 30) << " GiB (--conv-store-max-gb), " << max_age_days
                  << " days (--conv-store-max-age-days), " << st.nodes
                  << " nodes for this model, " << (st.bytes >> 20) << " MiB on disk in all. Files hold "
                     "token ids -- treat the directory as sensitive." << std::endl;
        return true;
    }

    ~QweniumServerIntegration() {
        log_persistent_graph_stats();
        log_expert_stats();
        if (mtp_sched_) ggml_backend_sched_free(mtp_sched_);
    }

    // The worst-case scheduler reservation — engine/worst_case_reserve (one copy
    // for every server since 2026-10-05; the reason it reserves at MAXIMUM KV
    // depth is written there).
    void reserve_max_batch() {
        qinf::engine::reserve_worst_case(*forward_pass_, scheduler_, max_slots_, max_ctx_per_slot_);
    }

    // ── Flash attention (--flash-attn) ───────────────────────────────────────
    // Refused fail-loud on a recipe that does not thread it through, rather
    // than accepting the flag and silently running the materialized path the
    // operator asked to replace.
    bool enable_flash_attn() {
        if (!forward_pass_->supports_flash_attn()) {
            std::cerr << "--flash-attn: architecture '"
                      << model_.get_metadata().architecture
                      << "' does not support flash attention "
                      << "(supported: qwen2/qwen3/qwen35/qwen36/gemma1/gemma2/gemma3/gemma4)" << std::endl;
            return false;
        }
        forward_pass_->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
        std::cout << "Flash attention ON (--flash-attn): prefill and decode, one "
                     "fused kernel per attention layer. Token-stable, NOT "
                     "byte-identical; attention receipts unavailable."
                  << std::endl;
        return true;
    }

    // ── Persistent decode graph (--persistent-graph) ─────────────────────────
    // Reuses one built+allocated batched decode graph across steps on a
    // dedicated scheduler (engine/decode_graph_cache). Qwen4 reuses at exact
    // width, so its output is bit-identical to the per-step rebuild; Qwen
    // 3.5/3.6 and Gemma 3 pad n_kv to a bucket (token-stable only). Refused
    // fail-loud on a recipe without a value-driven decode graph. Anything else
    // that builds a graph on the forward pass (prefill chunks, feed_tokens,
    // speculative verify) resets its arena; the cache sees that through the
    // arena generation and rebuilds, so nothing here has to invalidate by hand.
    bool enable_persistent_graph() {
        if (!forward_pass_->supports_persistent_decode()) {
            std::cerr << "--persistent-graph: architecture '"
                      << model_.get_metadata().architecture
                      << "' is not persistent-capable (supported: qwen35/qwen36/qwen4exp/gemma3)"
                      << std::endl;
            return false;
        }
        enable_persistent_decode(forward_pass_.get());
        graph_cache_ = std::make_unique<DecodeGraphCache>(model_, forward_pass_.get());
        // Size its scheduler for the deepest batched decode now, like the main
        // one, plus headroom for the plans of near-worst graphs: a miss then never
        // reallocates the buffer mid-request (it did on ~half of them without).
        qinf::engine::reserve_decode_headroom(*forward_pass_, graph_cache_->scheduler(),
                                           static_cast<int>(max_slots_), static_cast<int>(max_ctx_per_slot_));
        graph_cache_->invalidate();   // the reserve built a graph on the forward pass
        std::cout << "Persistent decode graph: dedicated scheduler reserved, "
                  << graph_cache_->compute_buffer_bytes() / (1024.0 * 1024.0) << " MiB compute buffer" << std::endl;
        std::cout << "Persistent decode graph ON (--persistent-graph): one batched decode graph "
                     "reused while the slot set and its shape key hold; rebuilt after any prefill "
                     "chunk or feed_tokens."
                  << (forward_pass_->decode_kv_bucket() != 0 &&
                      model_.get_metadata().architecture != "qwen4exp"
                          ? " n_kv padded to a bucket: token-stable, NOT byte-identical."
                          : " Exact width: bit-identical to the per-step rebuild.")
                  << std::endl;
        return true;
    }

    // Reuse counters for the server log (0/0 when the flag is off).
    void log_persistent_graph_stats() const {
        if (!graph_cache_) return;
        const uint64_t hits = graph_cache_->reuses(), misses = graph_cache_->rebuilds();
        std::cout << "[persistent-graph] rebuilds=" << misses << " reuses=" << hits
                  << " hit_rate=" << (hits + misses ? 100.0 * hits / (hits + misses) : 0.0)
                  << "% compute_buffer_MiB=" << graph_cache_->compute_buffer_bytes() / (1024.0 * 1024.0)
                  << std::endl;
    }

    // ── Speculative decoding (--speculative [pld|mtp|suffix|dflash]) ───────────────
    // Builds the CLI's own draft source + SpeculativeDecoder (sampling/
    // speculative.h, sampling/draft_source.h) — same construction as
    // cli/main.cpp and cli/complete.cpp, just at server startup instead of
    // per-run. Engages only when exactly one slot is active (decode_step()
    // in inference_server.h); off (spec_ null) is the default and leaves the
    // decode path byte-identical. Returns false with a printed reason on any
    // failure (bad --suffix-* value, or an MTP GGUF/recipe mismatch) — same
    // shape as enable_flash_attn, so main() can just `return 1`.
    // True when --speculative runs as copy speculation (a recipe with
    // verify/commit): interleaved prefill stays on for it.
    bool copy_speculation() const { return copy_speculation_; }
    // --no-multi-speculation: copy speculation on a sole decoding slot only.
    void set_multi_speculation(bool on) { multi_speculation_ = on; }

    bool enable_speculative(const std::string& mode, int pld_ngram, int pld_max_draft,
                            int suffix_max_match, int suffix_min_match,
                            int suffix_max_draft, size_t suffix_max_indexed,
                            int mtp_max_draft, const std::string& suffix_length,
                            const std::string& draft_sampling = "") {
        const auto& meta = model_.get_metadata();
        if (forward_pass_->supports_copy_speculation()) {
            if (mode != "suffix" && mode != "dflash" && mode != "mtp") {
                std::cerr << "--speculative: architecture '" << meta.architecture
                          << "' speculates by copy drafting only: expected 'suffix', 'dflash' or 'mtp', actual '"
                          << mode << "'" << std::endl;
                return false;
            }
            if (mode == "mtp" && !head_) {
                std::cerr << "--speculative mtp: expected the MTP head loaded for architecture '" << meta.architecture
                          << "', actual: not loaded" << std::endl;
                return false;
            }
            if (!draft_sampling.empty() && mode != "dflash" && mode != "mtp") {
                std::cerr << "--draft-sampling: expected --speculative dflash or mtp, actual --speculative " << mode
                          << std::endl;
                return false;
            }
            const int depth = mtp_max_draft < 0 ? 2 : mtp_max_draft;   // qwen4exp: 2, from the gate's tuning
            if (mode == "mtp" && (depth < 1 || depth > 4)) {
                std::cerr << "--mtp-max-draft: expected 1..4 for qwen4exp, actual " << depth << std::endl;
                return false;
            }
            try {
                qinf::SuffixPathConfig cfg = qinf::suffix_path_config_from_flags(
                    suffix_max_match, suffix_min_match, suffix_max_draft, suffix_max_indexed,
                    forward_pass_->max_verify_tokens() - 1, meta.stop_token_ids);
                qinf::set_suffix_length(cfg, suffix_length, meta.id_to_token);
                const bool dflash = mode == "dflash", mtp = mode == "mtp";
                if ((dflash || mtp) && !cfg.by_value)
                    throw std::runtime_error("--suffix-length: expected 'value' with --speculative " + mode +
                                             " (it chooses between copy and the drafter by value), actual 'tau'");
                if (dflash && !drafter_)
                    throw std::runtime_error("--speculative dflash: expected --draft-model, actual: not given");
                const std::string length = cfg.by_value
                    ? std::string(", length by expected value per region (--suffix-length value)")
                    : ", tau " + std::to_string(cfg.tau) + " (--suffix-length tau)";
                std::cout << "Copy speculation ON (--speculative " << mode << "): suffix match "
                          << cfg.min_match << ".." << cfg.max_match << ", draft <= " << cfg.max_draft
                          << length << ". One pass per step; batched decode when no draft is "
                             "worth verifying. Token-stable, not byte-identical, vs speculation off."
                          << std::endl;
                // Several slots need lengths chosen by value (--suffix-length value).
                multi_speculation_ = multi_speculation_ && cfg.by_value &&
                                     forward_pass_->max_verify_slots() > 1;
                std::cout << "Copy speculation over several decoding slots: "
                          << (multi_speculation_
                                  ? "ON, one pass for 2.." + std::to_string(forward_pass_->max_verify_slots()) +
                                    " slots (--no-multi-speculation turns it off)"
                                  : std::string("OFF, a sole decoding slot only")) << std::endl;
                std::unique_ptr<qinf::IDraftSource> source =
                    std::make_unique<qinf::SuffixPathDraft>(std::move(cfg));
                if (dflash || mtp) {
                    const bool sampled = draft_sampling == "sampled";
                    qinf::HybridDraftConfig hc = dflash ? qinf::HybridDraftConfig::for_dflash(sampled)
                                                        : qinf::HybridDraftConfig::for_mtp_head(sampled);
                    if (mtp) {
                        mtp_drafter_ = std::make_unique<MtpHeadDrafter>(*head_, MtpDrafterConfig{
                            static_cast<uint32_t>(depth), 0.85f, 20});
                        if (depth == 1) hc.drafter_cost = 0.127;   // one pass of 2.3 ms in 17.6
                    }
                    auto hybrid = std::make_unique<qinf::HybridDraft>(
                        std::move(source),
                        [this](uint32_t slot, int32_t pending) { return draft_guess(slot, pending); }, hc);
                    if (sampled) {
                        hybrid->enable_sampled_guesses(
                            [this](uint32_t slot, int32_t pending, float temperature, std::mt19937_64& rng) {
                                return draft_guess_drawn(slot, pending, temperature, rng);
                            }, std::random_device{}());
                        draft_sampled_ = true;
                    }
                    hybrid_ = hybrid.get();
                    source = std::move(hybrid);
                    std::cout << (mtp ? "MTP head drafter" : "Drafter") << " ON: it drafts when the copy draft is worth "
                              << "under " << hc.theta << " plain steps, on a sole decoding slot only; grammar and "
                                 "banned-token slots do not speculate. Guesses: "
                              << (sampled ? "drawn from the drafter's spread and kept with probability min(1, p/q) "
                                            "(--draft-sampling sampled; the output distribution is the same, the "
                                            "text for a seed is not)"
                                          : "the drafter's best, kept when the sampler draws them (--draft-sampling "
                                            "match)")
                              << (mtp ? ", depth " + std::to_string(depth) : std::string()) << "." << std::endl;
                }
                spec_ = std::make_unique<qinf::SpeculativeDecoder>(std::move(source), (int)meta.vocab_size);
            } catch (const std::exception& e) {
                std::cerr << "--speculative " << mode << ": " << e.what() << std::endl;
                return false;
            }
            copy_speculation_ = true;
            speculative_mode_ = mode;
            return true;
        }
        if (mode == "dflash") {
            std::cerr << "--speculative dflash: expected an architecture that speculates by copy drafting, "
                         "actual '" << meta.architecture << "'" << std::endl;
            return false;
        }
        if (!draft_sampling.empty()) {
            std::cerr << "--draft-sampling: expected --speculative dflash, or mtp on qwen4exp; actual --speculative "
                      << mode << " on '" << meta.architecture << "'" << std::endl;
            return false;
        }
        if (mtp_max_draft < 0) mtp_max_draft = 1;
        if (!suffix_length.empty()) {
            std::cerr << "--suffix-length: expected an architecture that speculates by copy drafting, "
                         "actual '" << meta.architecture << "'" << std::endl;
            return false;
        }
        if (mode == "pld") {
            qinf::PromptLookupConfig cfg;
            cfg.ngram_size = pld_ngram;
            cfg.max_draft = pld_max_draft;
            spec_ = std::make_unique<qinf::SpeculativeDecoder>(cfg, (int)meta.vocab_size);
        } else if (mode == "suffix") {
            try {
                qinf::SuffixDecodingConfig cfg = qinf::suffix_decoding_config_from_flags(
                    suffix_max_match, suffix_min_match, suffix_max_draft, suffix_max_indexed);
                spec_ = std::make_unique<qinf::SpeculativeDecoder>(
                    std::make_unique<qinf::SuffixDecodingDraft>(cfg), (int)meta.vocab_size);
            } catch (const std::exception& e) {
                std::cerr << "--speculative suffix: " << e.what() << std::endl;
                return false;
            }
        } else if (mode == "mtp") {
            // Same two-failure split as cli/complete.cpp: the recipe never
            // implements IMtpDraftable, vs. it does but this GGUF carries no
            // head (nextn_predict_layers == 0).
            auto* mtp_cap = dynamic_cast<IMtpDraftable*>(forward_pass_.get());
            const uint32_t nextn = meta.nextn_predict_layers();
            if (!mtp_cap) {
                std::cerr << "--speculative mtp: MTP drafting expected implemented "
                             "by the recipe for architecture '" << meta.architecture
                          << "', actual not implemented (no IMtpDraftable)";
                if (nextn > 0) {
                    std::cerr << " -- note this GGUF does carry a NextN head ("
                              << meta.architecture << ".nextn_predict_layers=" << nextn
                              << "): the head is loaded and held out of the decode "
                                 "stack, but no recipe-side draft path exists to use it";
                }
                std::cerr << std::endl;
                return false;
            }
            if (!mtp_cap->mtp_supported()) {
                std::cerr << "--speculative mtp: field '" << meta.architecture
                          << ".nextn_predict_layers' expected > 0, actual " << nextn
                          << " -- this GGUF carries no NextN head; use an "
                             "MTP-converted GGUF for architecture '"
                          << meta.architecture << "'" << std::endl;
                return false;
            }
            forward_pass_->set_output_hidden(true);
            // Dedicated scheduler: the head's graph shape must not share
            // galloc state with the main graphs (server-image-multirequest-
            // bug.md precedent, same reasoning cli/complete.cpp applies).
            if (model_.has_metal_backend()) {
                ggml_backend_t backends[] = {model_.get_backend_metal(),
                                             model_.get_backend_cpu()};
                mtp_sched_ = ggml_backend_sched_new(backends, nullptr, 2,
                                                    FP_GRAPH_SIZE, true, false);
            } else {
                ggml_backend_t backends[] = {model_.get_backend_cpu()};
                mtp_sched_ = ggml_backend_sched_new(backends, nullptr, 1,
                                                    FP_GRAPH_SIZE, false, false);
            }
            auto bridge_fn = [mtp_cap, sched = mtp_sched_](
                    uint32_t slot, const std::vector<float>& h, int32_t t, int p,
                    uint32_t k) {
                return mtp_cap->mtp_draft(slot, h, t, p, k, sched);
            };
            spec_ = std::make_unique<qinf::SpeculativeDecoder>(
                std::make_unique<qinf::MtpDraft>(bridge_fn, mtp_max_draft),
                (int)meta.vocab_size);
        } else {
            std::cerr << "--speculative: expected one of pld|mtp|suffix, got '"
                      << mode << "'" << std::endl;
            return false;
        }
        speculative_mode_ = mode;
        std::cout << "Speculative decoding ON (--speculative " << mode << "): "
                     "engages only when exactly one slot is active (server's "
                     "batch axis is slots, speculation's is draft positions -- "
                     "they don't compose under the decode-graph node-count "
                     "ceiling); falls back to batched decode otherwise, and on "
                     "any slot running a per-request grammar (matches the CLI, "
                     "which disables speculative decoding outright under "
                     "--grammar-file). Token-stable, not byte-identical, vs "
                     "speculation off." << std::endl;
        return true;
    }
    bool speculative_enabled() const { return spec_ != nullptr; }
    bool drafter_enabled() const { return hybrid_ != nullptr; }

    void configure_server(qinf::InferenceServer& server) {
        active_slots_ = &server.stats().active_slots;   // the expert fill rule reads it (apply_expert_fill_rule)
        server.set_tokenize([this](const std::string& text) {
            // Model-aware single user-turn template (F6). System prompt is
            // handled separately via caching.
            return tokenizer_->encode(wrap_user_turn(text));
        });

        server.set_raw_tokenize([this](const std::string& text) {
            // No chat template: the /v1/chat/completions route has already
            // rendered the full <|im_start|> conversation. Encode verbatim.
            return tokenizer_->encode(text);
        });

        // --fast-compaction: a cold compaction request is compared with the
        // slots' turns as text, special tokens kept (normalize_output drops them).
        if (fast_compaction())
            server.set_turn_text(
                [this](const int32_t* ids, size_t n) {
                    return tokenizer_->decode(std::vector<int32_t>(ids, ids + n));
                },
                turn_start_id_);

        server.set_detokenize([this](int token_id) {
            std::string text = tokenizer_->decode(token_id);
            return normalize_output(text);
        });

        server.set_prefill([this](int slot_id, const std::vector<int32_t>& tokens, int start_pos) {
            return run_prefill(slot_id, tokens, start_pos);
        });

        // Build this slot's sampler (+ grammar) from the request before prefill.
        server.set_prepare_slot([this](int slot_id, const qinf::InferenceRequest& req) {
            prepare_slot(slot_id, req);
            if (copy_speculation_) log_speculative_stats();
            if (model_.expert_store()) log_expert_stats();   // totals since start, as above
        });

        // A slot with a constrained-output grammar is done once that grammar
        // reaches an accepting state (the engine stops it after that token).
        server.set_slot_complete([this](int slot_id) {
            return slot_grammars_[slot_id] != nullptr &&
                   slot_grammars_[slot_id]->is_accepting_state();
        });

        // Image input: only registered when a vision projector is loaded, so a
        // text-only server leaves this callback null and rejects image requests.
        // Delegated wholesale to ServerVision.
        if (vision_) {
            server.set_multimodal_prefill(
                [this](int slot_id, const qinf::InferenceRequest& req, int start_pos,
                       std::vector<int32_t>& out_tokens) {
                    return vision_->run_multimodal_prefill(slot_id, req, start_pos,
                                                           out_tokens, *slot_samplers_[slot_id]);
                });
        }

        // Text prefix cache: only registered when --prefix-cache is set, so a
        // server without it always prefills text prompts whole (the stateless
        // default). The engine routes a text request here only when its
        // cacheable_prefix_text is non-empty.
        if (text_prefix_lib_) {
            server.set_cached_text_prefill(
                [this](int slot_id, const qinf::InferenceRequest& req, int start_pos,
                       std::vector<int32_t>& out_tokens) {
                    return run_cached_text_prefill(slot_id, req, start_pos, out_tokens);
                });
        }

        server.set_batched_decode([this](const std::vector<int32_t>& tokens,
                                         const std::vector<int>& slot_ids) {
            return run_batched_decode(tokens, slot_ids);
        });

        // Speculative decoding (--speculative): only registered when spec_ was
        // built (enable_speculative succeeded), so a server started without
        // the flag leaves both callbacks unset — decode_step() never takes
        // the speculative branch and the batched path above is untouched.
        if (spec_) {
            if (copy_speculation_) {
                server.set_copy_speculate(
                    [this](int slot_id, const std::vector<int32_t>& prompt_tokens,
                           const std::vector<int32_t>& generated_tokens,
                           const std::function<bool(int32_t)>& emit) {
                        return run_copy_step(slot_id, prompt_tokens, generated_tokens, emit);
                    });
                server.set_draft_count([this](int slot_id) {
                    std::lock_guard<std::mutex> lock(model_mutex_);
                    const auto d = spec_->last_draft(static_cast<uint32_t>(slot_id));
                    const uint32_t slot = static_cast<uint32_t>(slot_id);
                    const bool drafter = slot < from_drafter_.size() && from_drafter_[slot];
                    return qinf::InferenceServer::DraftCount{d.drafted, d.accepted, drafter};
                });
                if (multi_speculation_)
                    server.set_copy_speculate_batch(
                        [this](const std::vector<qinf::InferenceServer::CopySlot>& slots) {
                            return run_copy_step_batch(slots);
                        },
                        forward_pass_->max_verify_slots());
            } else
            server.set_speculative_decode(
                [this](int slot_id, int32_t last_token,
                       const std::vector<int32_t>& prompt_tokens,
                       const std::vector<int32_t>& generated_tokens) {
                    return run_speculative_step(slot_id, last_token,
                                                prompt_tokens, generated_tokens);
                });
            // A per-request GBNF grammar excludes speculative decoding on
            // that slot, matching the CLI (--speculative + --grammar-file
            // disables speculation outright): draft tokens are never checked
            // against the grammar, so accepting one could emit something the
            // grammar would have masked out.
            // Banned tokens likewise: on the legacy path a draft is accepted by
            // comparing it with the model's argmax, never through the slot's
            // sampler, so a ban would not hold. Nothing sets a ban today
            // (docs/architecture.md §12).
            server.set_speculative_eligible([this](int slot_id) {
                return slot_grammars_[slot_id] == nullptr &&
                       slot_samplers_[slot_id]->banned_tokens().empty();
            });
        }

        server.set_clear_slot([this](int slot_id) {
            release_all_checkpoints(slot_id);
            forward_pass_->clear_slot(slot_id);
        });

        // Slot fork (--chat-prefix-cache, 2026-12-10): copy a decoding slot's
        // state up to one of its checkpoints into a free slot. The scheduler
        // decides when and where; this only moves state. Wired unconditionally;
        // consulted only with the cache on and --no-slot-fork absent.
        server.set_slot_fork(
            [this](int src, int dst, int rows, qinf::InferenceServer::ForkFrom from, size_t pos) {
                std::lock_guard<std::mutex> lock(model_mutex_);
                // KV rows [0, rows) of every cache (and, on a hybrid, the source's
                // CURRENT recurrent state, which is mid-decode and wrong: it is
                // overwritten just below by the checkpointed one).
                forward_pass_->clone_slot(static_cast<uint32_t>(src),
                                          static_cast<uint32_t>(dst),
                                          static_cast<uint32_t>(rows));
                if (from != qinf::InferenceServer::ForkFrom::KvOnly) {
                    const std::vector<DeltaNetState*> states = forward_pass_->recurrent_states();
                    const std::vector<CheckpointId>& ids = checkpoint_ids(src, pos, "fork");
                    if (ids.size() != states.size())
                        throw std::runtime_error(
                            "slot " + std::to_string(src) + ": fork expected " +
                            std::to_string(states.size()) + " recurrent checkpoints at position " +
                            std::to_string(pos) + ", actual " + std::to_string(ids.size()));
                    for (size_t i = 0; i < states.size(); ++i)
                        states[i]->restore_into(ids[i], static_cast<uint32_t>(dst));
                }
                forward_pass_->set_cache_pos(static_cast<uint32_t>(rows), static_cast<uint32_t>(dst));
                forward_pass_->reset_rope_pos(static_cast<uint32_t>(dst));
                if (from != qinf::InferenceServer::ForkFrom::KvOnly)
                    restore_checkpoint_residual(src, pos, dst, static_cast<uint32_t>(rows));
            },
            [this](int slot_id, size_t pos) {
                std::lock_guard<std::mutex> lock(model_mutex_);
                save_checkpoint(slot_id, pos);
            },
            /*kv_only=*/forward_pass_->recurrent_states().empty());

        // Prompt-end rewind for --chat-prefix-cache (P5, 2026-12-06): save every
        // recurrent state of the slot after a prompt's prefill; a later turn
        // that extends that prompt restores them and cuts the KV back to it.
        // Wired unconditionally; the server consults it only with the cache on.
        server.set_prompt_checkpoint(
            [this](int slot_id, const std::vector<int32_t>& tokens, int start_pos,
                   size_t base, const std::vector<size_t>& cuts) {
                qinf::InferenceServer::CheckpointedPrefill r{};
                r.first_token = run_prefill(slot_id, tokens, start_pos, &cuts, base, &r.saved_at);
                return r;
            },
            [this](int slot_id, int rows, size_t pos) {
                std::lock_guard<std::mutex> lock(model_mutex_);
                const std::vector<DeltaNetState*> states = forward_pass_->recurrent_states();
                const std::vector<CheckpointId>& ids = checkpoint_ids(slot_id, pos, "rewind");
                if (ids.size() != states.size())
                    throw std::runtime_error(
                        "slot " + std::to_string(slot_id) +
                        ": rewind expected " + std::to_string(states.size()) +
                        " recurrent checkpoints at position " + std::to_string(pos) +
                        ", actual " + std::to_string(ids.size()));
                for (size_t i = 0; i < states.size(); ++i) states[i]->restore(ids[i]);
                forward_pass_->set_cache_pos(static_cast<uint32_t>(rows), slot_id);
                restore_checkpoint_residual(slot_id, pos, slot_id, static_cast<uint32_t>(rows));
            },
            [this](int slot_id, size_t pos) {
                std::lock_guard<std::mutex> lock(model_mutex_);
                release_checkpoint(slot_id, pos);
            });

        // Prefill interleaved with decode (2026-12-11): a text prefill as a job
        // the scheduler steps one chunk at a time. Wired unconditionally;
        // consulted only with Config::prefill_interleave on and no --speculative.
        server.set_prefill_interleave(
            [this](int slot_id, const std::vector<int32_t>& tokens, int start_pos, size_t base,
                   const std::vector<size_t>& cuts) {
                return begin_prefill_job(slot_id, tokens, start_pos, base, cuts);
            });

        // Engine KV append position for a slot (= bos_count + materialized
        // tokens). The warm chat-prefix path (--chat-prefix-cache) appends a
        // turn's suffix here, so the leading BOS this integration prepends at
        // pos 0 is accounted for without the (engine-agnostic) server reasoning
        // about it. Wired unconditionally; consulted only when the cache is on.
        if (conv_store_)
            server.set_conv_store(
                conv_store_,
                [this](int slot_id, size_t begin, size_t end) { return conv_capture(slot_id, begin, end); },
                [this](int slot_id, size_t begin, const std::vector<int32_t>& tokens,
                       const std::vector<uint8_t>& rows, const std::vector<uint8_t>* state) {
                    conv_load(slot_id, begin, tokens, rows, state);
                });

        server.set_get_cache_pos([this](int slot_id) {
            return static_cast<int>(forward_pass_->get_cache_pos(slot_id));
        });

        // Stop on ANY of the model's end tokens, not just the primary EOS. The
        // loader collects the family's end-of-turn markers (e.g. Gemma 4 IT's
        // <turn|>, Qwen's <|im_end|>) into stop_token_ids; checking only
        // eos_token_id let the model emit its turn-ender, have it ignored, and
        // run past the turn boundary to the max_tokens cap (runaway generation).
        server.set_is_stop_token([this](int token_id) {
            const auto& ids = model_.get_metadata().stop_token_ids;
            return std::find(ids.begin(), ids.end(), token_id) != ids.end();
        });
    }
    
    int max_ctx_per_slot() const { return max_ctx_per_slot_; }
    const qinf::SamplingDefaults& sampling_defaults() const { return sampling_defaults_; }
    int max_slots() const { return max_slots_; }
    // What one recurrent checkpoint costs in host RAM (all recurrent states of
    // one slot); 0 for a KV-only recipe, which saves positions but no state.
    size_t recurrent_checkpoint_bytes() const {
        size_t cp_bytes = 0;
        for (DeltaNetState* st : forward_pass_->recurrent_states())
            cp_bytes += st->checkpoint_bytes();
        return cp_bytes;
    }
    bool kv_only_recipe() const { return forward_pass_->recurrent_states().empty(); }
    const ChatTemplate* chat_template() const { return chat_template_; }

    // Tool calling: null when the model's chat template was never measured.
    const qinf::tools::ToolFormat* tool_format() const { return tool_format_; }
    // The id of the special token spelled `text`, or -1 when it is not one.
    int32_t special_token_id(const std::string& text) const {
        const int32_t id = tokenizer_->get_special_token_id(text);
        const auto& vocab = model_.get_metadata().id_to_token;
        return (id >= 0 && static_cast<size_t>(id) < vocab.size() && vocab[id] == text) ? id : -1;
    }
    const std::string& tool_template_sha16() const { return tool_template_sha16_; }

    // ── Vision (image input) capability surface, read by the chat route ──────
    // All delegate to ServerVision; the accessors below image_marker_prefix /
    // image_wants_thinking are only called after vision_enabled() gates true.
    bool vision_enabled() const { return vision_ != nullptr; }
    // The projector's image-marker string the route prepends to the user turn
    // (e.g. "\n\n<start_of_image>\n\n" / "<|image>").
    const std::string& image_marker_prefix() const { return vision_->image_marker_prefix(); }
    // True when the image path must use the thinking branch (Gemma 4): a leading
    // system <|think|> turn + a generation prompt ending at "model\n". Gemma 3
    // keeps its no-think image path. See docs/server-image-multirequest-bug.md §5.
    bool image_wants_thinking() const { return vision_->image_wants_thinking(); }
    size_t max_image_bytes() const { return qinf::kDefaultMaxImageBytes; }
    // Human-readable identity for the fail-loud capability-gate error: the
    // loaded model's architecture + name.
    std::string model_label() const {
        const auto& m = model_.get_metadata();
        return "arch='" + m.architecture + "', name='" + m.model_name + "'";
    }

    // ── F6: model-aware chat templating via the registered ChatTemplate ──────
    // A single user turn = a 1-message history with the assistant prompt opened.
    std::string wrap_user_turn(const std::string& text) const {
        return chat_template_->render({ChatMessage{"user", text}},
                                      /*add_assistant_prompt=*/true);
    }
    // A full (system, user) turn rendered together into one prompt — the
    // stateless replacement for the deleted system-prompt prefix cache. The
    // ChatTemplate maps the system role per family (e.g. Gemma → user turn).
    std::string render_system_user_turn(const std::string& system, const std::string& user) const {
        return chat_template_->render({ChatMessage{"system", system}, ChatMessage{"user", user}},
                                      /*add_assistant_prompt=*/true);
    }

    // ── Text prefix cache capability surface, read by both routes ────────────
    // True when --prefix-cache is wired. The route only populates a request's
    // cacheable_prefix_text when this holds (no cost otherwise).
    bool text_prefix_cache_enabled() const { return text_prefix_lib_ != nullptr; }
    // Render JUST the leading system-turn block (no user turn, NO assistant
    // prompt) — the cacheable prefix. It is a token-prefix of the matching
    // render_system_user_turn / render_chat output because every family delimits
    // each message as its own special-token-bounded turn. `enable_thinking` must
    // match the full render's so the prefix stays byte-aligned (Gemma 4 injects
    // <|think|> into the system turn when thinking is on).
    std::string render_system_prefix(const std::string& system,
                                     std::optional<bool> enable_thinking = std::nullopt) const {
        return chat_template_->render({ChatMessage{"system", system}},
                                      /*add_assistant_prompt=*/false, enable_thinking);
    }

private:
    // Build the per-slot sampler for a freshly assigned request. temperature 0
    // (or negative) => GreedySampler, a true argmax — which is what
    // inference_server.h has always promised this path does. (It did not until
    // GreedySampler's 1.2 repetition-penalty default was removed; a
    // temperature-0 request is now genuinely the model's argmax, and no longer
    // matches the pre-2026-08 server byte-for-byte.) temperature > 0 =>
    // TemperatureSampler honoring
    // top_p/top_k; a non-negative `seed` makes the draw stream reproducible.
    // Runs on the inference thread before this slot's prefill (no model_mutex_
    // needed: pure object construction, single-threaded with all sampling).
    void prepare_slot(int slot_id, const qinf::InferenceRequest& req) {
        // Sampler from temperature/top_k/top_p/min_p/seed. The repetition
        // penalty is the request's own (default 1 = off). NB: the server's
        // decode loop passes no token history to sample(), so a penalty acts
        // only on the first generated token (over the last 64 prompt tokens).
        // The drafter's draws (--draft-sampling sampled) get their own generator per slot,
        // seeded by the request's seed (mixed, so it is not the request's stream) or at random.
        if (hybrid_ && draft_sampled_)
            hybrid_->seed_slot(static_cast<uint32_t>(slot_id),
                               req.seed >= 0 ? (static_cast<uint64_t>(req.seed) * 0x9E3779B97F4A7C15ull) ^ 0xD1B54A32D192ED03ull
                                             : static_cast<uint64_t>(std::random_device{}()));
        std::unique_ptr<qinf::Sampler> sampler;
        if (req.temperature > 0.0f) {
            auto ts = std::make_unique<qinf::TemperatureSampler>(
                req.temperature, req.repetition_penalty,
                /*repetition_lookback=*/64, req.top_k, req.top_p, req.min_p);
            if (req.seed >= 0)
                ts->seed(static_cast<uint32_t>(req.seed));
            sampler = std::move(ts);
        } else {
            sampler = std::make_unique<qinf::GreedySampler>(req.repetition_penalty);
        }

        // Optional GBNF grammar for constrained output (text requests only).
        // Fail-loud (caught by the engine → named request error): a bad GBNF, or
        // the unsupported grammar+image combo, rejects the request cleanly.
        std::unique_ptr<qinf::GrammarVocab> grammar;
        if (!req.grammar.empty()) {
            if (!req.image_bytes.empty())
                throw std::runtime_error(
                    "slot " + std::to_string(slot_id) + ": parameter 'grammar': "
                    "structured output is not supported with image input (v1)");
            grammar = qinf::GrammarVocab::parse_impl(req.grammar);
            if (!grammar)
                throw std::runtime_error(
                    "slot " + std::to_string(slot_id) + ": parameter 'grammar': "
                    "failed to parse GBNF grammar");
            sampler->set_grammar(grammar.get());
            sampler->build_token_trie(vocab_);  // trie + cached vocab for accept_token
            if (req.grammar_gate_closer >= 0)   // the reasoning block runs unconstrained
                sampler->set_grammar_gate(req.grammar_gate_opener, req.grammar_gate_closer,
                                          req.grammar_gate_start_inside);
            // Let the grammar terminate: an accepting state adds these to the
            // valid set so the model may emit a stop token.
            for (int32_t id : model_.get_metadata().stop_token_ids)
                sampler->add_eos_token_id(id);
        }

        // tool_choice "none": the call opener can never be sampled.
        sampler->set_banned_tokens(req.banned_tokens);

        slot_openers_[slot_id].reset();
        if (req.compaction != qinf::compaction::Kind::None)
            slot_openers_[slot_id] = std::make_unique<qinf::compaction::SnapshotOpener>(
                [this](const std::string& text) { return tokenizer_->encode(text); },
                [this](int32_t id) { return tokenizer_->decode({id}); });

        slot_samplers_[slot_id] = std::move(sampler);
        slot_grammars_[slot_id] = std::move(grammar);  // null clears any prior grammar
    }

    // A slot's next token: its sampler's, which a grammar then follows. In a
    // compaction reply the snapshot's opening tag replaces what was sampled
    // where it belongs (fast_compaction.h). Every decode path but the legacy
    // speculative one (not Qwen4) comes through here, so a draft is verified
    // against the token really used.
    int32_t pick_token(int slot_id, std::vector<float>& logits, const std::vector<int32_t>& context) {
        auto& sampler = *slot_samplers_[slot_id];
        int32_t tok = sampler.sample(logits, context, vocab_);
        if (auto& opener = slot_openers_[slot_id]) {
            tok = opener->next(tok);
            if (opener->opened()) {
                std::cout << "[fast-compaction] slot=" << slot_id << " reply opens its <state_snapshot>"
                          << (opener->changed() ? ": written by the server, the model wrote something else"
                                                : " by itself")
                          << std::endl;
                opener.reset();
            }
        }
        sampler.accept_token(tok);
        return tok;
    }

    // Caller holds model_mutex_.
    void check_fresh_slot(int slot_id, int start_pos) {
        // ── Slot-hygiene invariant (fail-loud) ───────────────────────────────
        // start_pos == 0 means "this slot begins a fresh sequence", so its KV
        // must already be empty. Nothing here clears it: in the default
        // stateless config InferenceServer::clear_retained_if_any is a no-op (it
        // fires only when a conversation or retained warm prefix owns the slot),
        // so a pos-0 prefill is clean ONLY because the PREVIOUS request's release
        // cleared it. A path that drives a slot outside that lifecycle leaves it
        // dirty, and since advance_cache() ADDS rather than sets, the corruption
        // is silent: the decode runs with an inflated n_kv and attends over the
        // previous occupant's KV, giving a plausible but different answer.
        //
        // Not hypothetical — it shipped: the lens's /v1/extract (then served
        // here, now in qemmi-lens-server) drove slot 0 directly and left
        // cache_pos at 138, so the next 24-token request decoded at n_kv 162
        // (ledger D8). This makes the class loud.
        // Safe to throw only because the caller now wraps this: the stateless
        // prefill_ call in inference_server.h had NO try/catch until 2026-09-02,
        // and an escaping throw hung the client on pop_blocking instead of
        // failing the request.
        if (start_pos == 0) {
            const uint32_t pos = forward_pass_->get_cache_pos(slot_id);
            if (pos != 0)
                throw std::runtime_error(
                    "slot " + std::to_string(slot_id) +
                    ": prefill at start_pos 0 expected cache_pos 0 (a fresh slot), "
                    "actual cache_pos " + std::to_string(pos) +
                    " — the slot was left dirty by a path that bypassed the slot "
                    "lifecycle; advance_cache() adds rather than sets, so this "
                    "decode would silently attend over the previous occupant's KV");
        }
    }

    // The first token from a prefill's logits, through the slot's sampler (and
    // grammar). `seq` is the prompt as the engine saw it, BOS included.
    // Caller holds model_mutex_.
    int sample_first_token(int slot_id, const std::vector<float>& logits,
                           const std::vector<int32_t>& seq) {
        const auto& md = model_.get_metadata();
        size_t vocab_size = md.vocab_size;
        std::vector<float> last_token_logits(logits.end() - vocab_size, logits.end());

        std::vector<int32_t> context(seq);
        // Pass the vocab so a slot grammar can mask logits (no-op for non-grammar
        // slots — sample() requires grammar_ AND non-empty token_strs, so this
        // stays byte-identical to greedy). accept_token advances the grammar
        // cursor (no-op when no grammar) so the next step and the accepting-state
        // stop check see this token.
        const int tok = pick_token(slot_id, last_token_logits, context);
        return tok;
    }

    // ── Interleaved prefill (Config::prefill_interleave) ──────────────────────
    // One text prefill as a resumable job: prefill_plan.h lists the engine calls
    // the monolithic run_prefill makes (head-less feed_tokens spans split at the
    // checkpoint cuts, checkpoint saves, the last span with the head); step()
    // makes the next one under the model lock and releases it, so the scheduler
    // can decode other slots, or run another request's chunk, in between.
    class ChunkedPrefill final : public qinf::PrefillJob {
    public:
        // `base` is the BOS-free position of the first prompt token in `seq`,
        // `shift` the leading BOS tokens in it (as in prefill_plan::Inputs).
        ChunkedPrefill(QweniumServerIntegration* owner, int slot_id, std::vector<int32_t> seq,
                       int start_pos, size_t base, size_t shift,
                       std::vector<qinf::prefill_plan::Action> plan)
            : owner_(owner), slot_(slot_id), seq_(std::move(seq)), start_pos_(start_pos),
              base_(base), shift_(shift), plan_(std::move(plan)) {}

        bool step() override {
            namespace pp = qinf::prefill_plan;
            if (next_ >= plan_.size())
                throw std::runtime_error("slot " + std::to_string(slot_) +
                    ": prefill step expected a pending action, actual: the job already finished");
            std::lock_guard<std::mutex> lock(owner_->model_mutex_);
            owner_->apply_expert_fill_rule();
            run_saves();
            const pp::Action a = plan_[next_++];
            ForwardPassBase& fp = *owner_->forward_pass_;
            if (a.kind == pp::Kind::Feed) {
                fp.feed_tokens(std::vector<int32_t>(seq_.begin() + static_cast<long>(a.begin),
                                                    seq_.begin() + static_cast<long>(a.end)),
                               slot_, owner_->scheduler_, start_pos_ + static_cast<int>(a.begin));
            } else if (a.kind == pp::Kind::Final) {
                const std::vector<float> logits = fp.run_prefill(
                    std::vector<int32_t>(seq_.begin() + static_cast<long>(a.begin),
                                         seq_.begin() + static_cast<long>(a.end)),
                    start_pos_ + static_cast<int>(a.begin), slot_, owner_->scheduler_);
                first_ = owner_->sample_first_token(slot_, logits, seq_);
                run_saves();   // a recipe that cannot split saves once, after the head
            }
            return next_ >= plan_.size();
        }
        int first_token() const override { return first_; }
        std::vector<size_t> saved_at() const override { return saved_; }
        size_t resident_tokens() const override {
            size_t fed = 0;   // seq_ index just past the last span run
            for (size_t i = 0; i < next_; ++i)
                if (plan_[i].kind != qinf::prefill_plan::Kind::Save) fed = plan_[i].end;
            return fed > shift_ ? base_ + fed - shift_ : base_;
        }
        size_t remaining_tokens() const override {
            size_t n = 0;
            for (size_t i = next_; i < plan_.size(); ++i)
                if (plan_[i].kind != qinf::prefill_plan::Kind::Save) n += plan_[i].end - plan_[i].begin;
            return n;
        }

    private:
        void run_saves() {
            while (next_ < plan_.size() && plan_[next_].kind == qinf::prefill_plan::Kind::Save) {
                owner_->save_checkpoint(slot_, plan_[next_].pos);
                saved_.push_back(plan_[next_].pos);
                ++next_;
            }
        }
        QweniumServerIntegration* owner_;
        int slot_;
        std::vector<int32_t> seq_;
        int start_pos_;
        size_t base_, shift_;
        std::vector<qinf::prefill_plan::Action> plan_;
        size_t next_ = 0;
        int first_ = -1;
        std::vector<size_t> saved_;
    };

    // Start a prefill as a job; the same arguments as run_prefill with cuts.
    std::unique_ptr<qinf::PrefillJob> begin_prefill_job(
            int slot_id, const std::vector<int32_t>& tokens, int start_pos, size_t base,
            const std::vector<size_t>& cuts) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        check_fresh_slot(slot_id, start_pos);
        const auto& md = model_.get_metadata();
        const bool prepend_bos = start_pos == 0 && md.add_bos_token && md.bos_token_id >= 0;
        std::vector<int32_t> seq;
        seq.reserve(tokens.size() + 1);
        if (prepend_bos) seq.push_back(md.bos_token_id);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        size_t prev = base;
        for (size_t pos : cuts) {
            if (pos < prev || pos - base >= tokens.size())
                throw std::runtime_error(
                    "slot " + std::to_string(slot_id) + ": checkpoint cut expected an ascending position in [" +
                    std::to_string(base) + ", " + std::to_string(base + tokens.size()) +
                    "), actual " + std::to_string(pos));
            prev = pos;
        }
        qinf::prefill_plan::Inputs in;
        in.n = seq.size();
        in.base = base;
        in.shift = prepend_bos ? 1 : 0;
        in.cuts = cuts;
        in.feed_chunk = forward_pass_->feed_chunk_size();
        in.head_chunk = forward_pass_->head_chunk_size();
        in.feed_supported = forward_pass_->feed_tokens_supported();
        return std::make_unique<ChunkedPrefill>(this, slot_id, std::move(seq), start_pos, base,
                                                in.shift, qinf::prefill_plan::make_plan(in));
    }

    // cuts != nullptr (the --chat-prefix-cache checkpoints, P5 and the set):
    // `cuts` are ascending BOS-free positions, `base` the position of tokens[0].
    // For each: feed the tokens up to it head-less, save every recurrent state of
    // the slot as the checkpoint at that position; then prefill the rest with the
    // head. *saved lists the positions saved. A recipe without feed_tokens saves
    // once, at the end (*saved = {base + tokens.size()}).
    int run_prefill(int slot_id, const std::vector<int32_t>& tokens, int start_pos,
                    const std::vector<size_t>* cuts = nullptr, size_t base = 0,
                    std::vector<size_t>* saved = nullptr) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        apply_expert_fill_rule();

        check_fresh_slot(slot_id, start_pos);

        // Gemma-family -it models go DEGENERATE (greedy repeats one token) when
        // the sequence does not start with BOS — and encode() does not prepend
        // it. Honor the model's add_bos_token contract at this single text-
        // prefill entry point (both /v1/completions and /v1/chat/completions
        // route here), gated on start_pos==0 so a user turn appended after a
        // cached system prompt is not given a SECOND BOS. Mirrors the CLI
        // (cli/complete.cpp) and the image path (run_multimodal_prefill). Qwen
        // (add_bos_token=false) is unaffected.
        const auto& md = model_.get_metadata();
        const bool prepend_bos =
            start_pos == 0 && md.add_bos_token && md.bos_token_id >= 0;
        std::vector<int32_t> with_bos;
        if (prepend_bos) {
            with_bos.reserve(tokens.size() + 1);
            with_bos.push_back(md.bos_token_id);
            with_bos.insert(with_bos.end(), tokens.begin(), tokens.end());
        }
        const std::vector<int32_t>& seq = prepend_bos ? with_bos : tokens;

        // The engine's run_prefill, like the prefix-cache path below: the same
        // build → alloc → inputs → compute → advance sequence this function used
        // to spell out (byte-identical), plus chunked prefill for recipes that
        // opt in (E2) — without it a 60 K Qwen4 prompt built one graph and
        // aborted on GGML_ASSERT(n_nodes < size) (2026-12-06).
        std::vector<float> logits;
        if (!cuts) {
            logits = forward_pass_->run_prefill(seq, start_pos, slot_id, scheduler_);
        } else if (!forward_pass_->feed_tokens_supported()) {
            // Cannot split the prefill: one checkpoint, at the end.
            logits = forward_pass_->run_prefill(seq, start_pos, slot_id, scheduler_);
            save_checkpoint(slot_id, base + tokens.size());
            if (saved) saved->push_back(base + tokens.size());
        } else {
            // seq carries the BOS tokens does not, so each cut shifts with it.
            const size_t shift = prepend_bos ? 1 : 0;
            size_t fed = 0;  // seq[0, fed) is in the slot's KV
            for (size_t pos : *cuts) {
                if (pos < base || pos - base >= tokens.size())
                    throw std::runtime_error(
                        "slot " + std::to_string(slot_id) + ": checkpoint cut expected a position in [" +
                        std::to_string(base) + ", " + std::to_string(base + tokens.size()) +
                        "), actual " + std::to_string(pos));
                const size_t cut = pos - base + shift;
                if (cut < fed)
                    throw std::runtime_error(
                        "slot " + std::to_string(slot_id) + ": checkpoint cuts expected ascending "
                        "positions, actual " + std::to_string(pos) + " after one at " +
                        std::to_string(base + fed - shift));
                if (cut > fed)
                    forward_pass_->feed_tokens(
                        std::vector<int32_t>(seq.begin() + static_cast<long>(fed),
                                             seq.begin() + static_cast<long>(cut)),
                        slot_id, scheduler_, start_pos + static_cast<int>(fed));
                fed = cut;
                save_checkpoint(slot_id, pos);
                if (saved) saved->push_back(pos);
            }
            logits = forward_pass_->run_prefill(
                std::vector<int32_t>(seq.begin() + static_cast<long>(fed), seq.end()),
                start_pos + static_cast<int>(fed), slot_id, scheduler_);
        }

        return sample_first_token(slot_id, logits, seq);
    }

    // Text prefix-cache prefill (the CachedTextPrefillFunc body). Splits the
    // prompt into [cacheable system-prefix | variable suffix]; on a cache HIT the
    // prefix KV is restored (its prefill skipped) and only the suffix is
    // prefilled; on a MISS the prefix is prefilled, captured, and stored. Either
    // way the suffix prefill yields the first-token logits, so the result is
    // byte-identical to a full cold prefill (transparent). Mirrors the vision V2
    // image-prefix split and the CLI --prefix-cache path. Fail-loud: a foreign /
    // stale cached blob is refused (never silently re-used — the F9 rule).
    int run_cached_text_prefill(int slot_id, const qinf::InferenceRequest& req,
                                int start_pos, std::vector<int32_t>& out_tokens) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        const auto& md = model_.get_metadata();

        // Tokenize the full (already-templated) prompt and the cacheable prefix.
        // Both get the same BOS treatment at pos 0 (Gemma -it needs it; mirrors
        // run_prefill), so the prefix stays a true token-prefix of the full seq.
        const bool prepend_bos =
            start_pos == 0 && md.add_bos_token && md.bos_token_id >= 0;
        auto encode_seq = [&](const std::string& text) {
            std::vector<int32_t> ids = tokenizer_->encode(text);
            if (prepend_bos) ids.insert(ids.begin(), md.bos_token_id);
            return ids;
        };
        std::vector<int32_t> full   = encode_seq(req.prompt);
        std::vector<int32_t> prefix = encode_seq(req.cacheable_prefix_text);
        out_tokens = full;

        // Fail-loud ceiling guard (same shape as the text path), BEFORE touching
        // the KV cache — an over-ceiling prompt would overflow it.
        if (max_ctx_per_slot_ > 0 &&
            static_cast<int>(full.size()) >= max_ctx_per_slot_)
            throw std::runtime_error(
                "slot " + std::to_string(slot_id) + ": prompt too large; expected: "
                "<= " + std::to_string(max_ctx_per_slot_ - 1) + " tokens, actual: " +
                std::to_string(full.size()));

        const uint32_t slot = static_cast<uint32_t>(slot_id);
        ggml_backend_sched_t sched = model_.get_scheduler();
        std::vector<float> logits;

        // Self-protecting alignment check: the prefix must be a proper token-
        // prefix of the full seq (it is, for every current family — each turn is
        // special-token delimited). If a future template ever fused turns it
        // would not be, and restoring its KV would corrupt the result; so fall
        // back to a plain full prefill (transparent no-op, never a wrong restore).
        const bool aligned =
            !prefix.empty() && prefix.size() < full.size() &&
            std::equal(prefix.begin(), prefix.end(), full.begin());
        if (!aligned) {
            logits = forward_pass_->run_prefill(full, start_pos, slot, sched);
        } else {
            const std::vector<int32_t> suffix(full.begin() + prefix.size(), full.end());
            const int suffix_pos = start_pos + static_cast<int>(prefix.size());
            const uint64_t pkey = PrefixLibrary::key_for(prefix);
            const auto header = qinf::snapshot::make_snapshot_header(
                md, forward_pass_->snapshot_kv_caches());

            std::vector<uint8_t> blob;
            bool hit = false;
            try {
                hit = text_prefix_lib_->try_load(pkey, blob);
            } catch (const std::exception& e) {
                throw std::runtime_error(
                    "slot " + std::to_string(slot_id) + ": '--prefix-cache': a "
                    "stored blob for this system prefix was built under a different "
                    "model / quant / backend and is refused (" + e.what() +
                    "). Clear or re-point the prefix cache dir.");
            }
            if (hit) {
                qinf::snapshot::restore_slot(*forward_pass_, slot, blob, header);
                std::cout << "[prefix-cache] HIT: skipped prefill of "
                          << prefix.size() << " system tokens" << std::endl;
            } else {
                forward_pass_->run_prefill(prefix, start_pos, slot, sched);
                text_prefix_lib_->store(
                    pkey, qinf::snapshot::capture_slot(*forward_pass_, slot, header));
                std::cout << "[prefix-cache] MISS: prefilled + stored "
                          << prefix.size() << " system tokens" << std::endl;
            }
            // The variable suffix rides the plain text path and yields logits.
            logits = forward_pass_->run_prefill(suffix, suffix_pos, slot, sched);
        }

        const size_t vocab_size = md.vocab_size;
        std::vector<float> last_token_logits(logits.end() - vocab_size, logits.end());
        std::vector<int32_t> context(out_tokens);
        const int tok = pick_token(slot_id, last_token_logits, context);  // advances a grammar too
        return tok;
    }

    // TODO: migrate to decode_step (src/engine/decode_step.h) once the server
    // gains per-slot grammar support.  Today this path uses GreedySampler with
    // no grammar, so the sparse LM head can never fire; migrating now would add
    // dead code.  The batched nature (n > 1 slots per call) also needs a
    // batch-aware variant of decode_step that doesn't exist yet.
    std::vector<int> run_batched_decode(const std::vector<int32_t>& tokens,
                                        const std::vector<int>& slot_ids) {
        std::lock_guard<std::mutex> lock(model_mutex_);

        // With --persistent-graph the decode graph lives on its own scheduler;
        // the main one is left alone (prefill resets it itself).
        if (!graph_cache_) ggml_backend_sched_reset(scheduler_);
        
        size_t n_batch = slot_ids.size();
        std::vector<uint32_t> slot_ids_u32;
        std::vector<int32_t> positions;
        slot_ids_u32.reserve(n_batch);
        positions.reserve(n_batch);

        for (int slot_id : slot_ids) {
            slot_ids_u32.push_back(static_cast<uint32_t>(slot_id));
            // Rope position, not the KV row count (they diverge after an image).
            positions.push_back(forward_pass_->get_rope_pos(slot_id));
        }

        ggml_cgraph* gf = nullptr;
        if (graph_cache_) {
            // Hit: refill inputs + recompute. Miss (new slot set, new shape key,
            // or any other graph built on the forward pass since): rebuild.
            gf = graph_cache_->step(tokens, slot_ids_u32, positions);
            if (((graph_cache_->rebuilds() + graph_cache_->reuses()) & 0x3FF) == 0)
                log_persistent_graph_stats();
        } else {
            gf = forward_pass_->build_decoding_graph(tokens, slot_ids_u32, positions);
            ggml_backend_sched_alloc_graph(scheduler_, gf);
            forward_pass_->set_decode_inputs(gf, tokens, slot_ids_u32, positions);
            qinf::engine::require_compute_success(
                ggml_backend_sched_graph_compute(scheduler_, gf), "server_decode");
        }

        std::vector<int> next_tokens;
        next_tokens.reserve(n_batch);
        for (size_t i = 0; i < n_batch; ++i) mtp_keep_up(static_cast<uint32_t>(slot_ids[i]));
        
        for (size_t i = 0; i < n_batch; ++i) {
            std::vector<float> slot_logits = forward_pass_->get_output_logits_for_slot(gf, i);
            // Each slot decodes through its OWN sampler (per-request temperature/
            // RNG/grammar). last_tokens stays empty here, exactly as before —
            // enabling the decode-time repetition penalty would change greedy
            // output and is a separate, deliberate behavior change. The vocab is
            // passed so a slot grammar can mask logits (no-op otherwise);
            // accept_token then advances that grammar's cursor.
            next_tokens.push_back(pick_token(slot_ids[i], slot_logits, {}));

            // Advance cache for each slot in the batch
            forward_pass_->advance_cache(1, slot_ids[i]);
        }

        return next_tokens;
    }

    // ── Speculative decoding: verify/rewind adapters ─────────────────────────
    // Turn forward_pass_ + scheduler_ into the two callables SpeculativeDecoder
    // needs (sampling/speculative.h). Same shape as cli/speculative_bridge.h's
    // SpeculativeBridge, reimplemented here rather than included across the
    // cli/<->server front-end boundary — see the include-site comment.
    qinf::SpeculativeDecoder::VerifyFunc make_speculative_verify(uint32_t slot) {
        return [this, slot](int /*slot_id*/, const std::vector<int32_t>& draft,
                            int start_pos) -> std::vector<float> {
            // Verification needs logits at ALL K draft positions, not just the
            // last — the prefill head slice (default ON for a plain decode
            // step) must be off for this call.
            const bool prev = forward_pass_->slice_prefill_head();
            forward_pass_->set_slice_prefill_head(false);
            std::vector<float> logits =
                forward_pass_->run_prefill(draft, start_pos, slot, scheduler_);
            forward_pass_->set_slice_prefill_head(prev);
            return logits;
        };
    }
    qinf::SpeculativeDecoder::RewindCacheFunc make_speculative_rewind(uint32_t slot) {
        return [this, slot](int /*slot_id*/, int new_pos) {
            forward_pass_->set_cache_pos(static_cast<uint32_t>(new_pos), slot);
        };
    }

    // One copy-speculation step for slot_id (the CopySpeculateFunc body).
    bool run_copy_step(int slot_id, const std::vector<int32_t>& prompt_tokens,
                       const std::vector<int32_t>& generated_tokens,
                       const std::function<bool(int32_t)>& emit) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        const uint32_t slot = static_cast<uint32_t>(slot_id);
        const uint32_t rows = forward_pass_->get_cache_pos(slot);
        const uint32_t ctx  = static_cast<uint32_t>(max_ctx_per_slot_);
        if (slot >= from_drafter_.size()) from_drafter_.resize(slot + 1, false);
        from_drafter_[slot] = false;
        if (rows + 1 >= ctx) return false;   // no room for a draft
        mtp_keep_up(slot);
        // Sampled guesses: the slot's sampler gives p and the draws; the opener is
        // advanced once per emitted token there (sampled_verify.h).
        std::optional<qinf::SpeculativeDecoder::SampledVerify> sv;
        if (draft_sampled_ && slot_samplers_[slot_id]->temperature() > 0.0f)
            sv = qinf::make_sampled_verify(*slot_samplers_[slot_id], slot_openers_[slot_id].get(), vocab_,
                [slot_id](const qinf::compaction::SnapshotOpener&) {
                    // The opener is handed the token it forced, so it cannot tell whether the
                    // model would have written it: say so rather than "by itself".
                    std::cout << "[fast-compaction] slot=" << slot_id << " reply opens its <state_snapshot> "
                                 "(sampled guesses on: whether the model wrote it itself is not known)"
                              << std::endl;
                });
        const bool stepped = spec_->copy_step(
            prompt_tokens, generated_tokens, std::min(forward_pass_->max_verify_tokens(), ctx - rows) - 1,
            [&](const std::vector<int32_t>& tokens) {
                return forward_pass_->verify_tokens(tokens, slot, scheduler_);
            },
            [&](uint32_t keep) { forward_pass_->commit_verified(keep, slot, scheduler_); },
            [&](std::vector<float>& row) { return pick_token(slot_id, row, {}); },   // as run_batched_decode
            emit, slot, sv ? &*sv : nullptr);
        if (slot_openers_[slot_id] && slot_openers_[slot_id]->opened()) slot_openers_[slot_id].reset();
        if (stepped && hybrid_ && hybrid_->last_source(slot) == qinf::HybridDraft::Source::Drafter) {
            const auto d = spec_->last_draft(slot);
            from_drafter_[slot] = true;
            drafter_steps_++;
            drafter_drafted_ += d.drafted;
            drafter_accepted_ += d.accepted;
        }
        return stepped;
    }

    // The hybrid source's bridge to the drafter. Runs inside copy_step, under
    // model_mutex_.
    qinf::DrafterGuess draft_guess(uint32_t slot, int32_t pending) {
        const auto t0 = std::chrono::steady_clock::now();
        DraftGuess g = mtp_drafter_
            ? mtp_drafter_->draft(slot, pending)
            : drafter_->draft(slot, pending, forward_pass_->get_cache_pos(slot), *features_);
        drafter_calls_++;
        drafter_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return {std::move(g.tokens), std::move(g.probs), std::move(g.spread), std::move(g.plan)};
    }
    // The same, drawn from the drafter's spread at the request's temperature.
    qinf::DrafterGuess draft_guess_drawn(uint32_t slot, int32_t pending, float temperature, std::mt19937_64& rng) {
        const SelectorDraw draw{&rng, temperature};
        const auto t0 = std::chrono::steady_clock::now();
        DraftGuess g = mtp_drafter_
            ? mtp_drafter_->draft(slot, pending, &draw)
            : drafter_->draft(slot, pending, forward_pass_->get_cache_pos(slot), *features_, &draw);
        drafter_calls_++;
        drafter_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return {std::move(g.tokens), std::move(g.probs), std::move(g.spread), std::move(g.plan)};
    }
    // A head that lags too far would lose rows to the ring: catch up now and then.
    void mtp_keep_up(uint32_t slot) {
        if (head_ && head_->mtp_lag(slot) >= kMtpLagLimit) head_->mtp_catch_up(slot);
    }

    // One copy-speculation pass over several slots (the CopySpeculateBatchFunc
    // body). The rows of the pass are bounded in total, not per slot.
    bool run_copy_step_batch(const std::vector<qinf::InferenceServer::CopySlot>& slots) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        const uint32_t ctx = static_cast<uint32_t>(max_ctx_per_slot_);
        const uint32_t max_rows = forward_pass_->max_verify_tokens();
        std::vector<qinf::SpeculativeDecoder::BatchSlot> batch;
        batch.reserve(slots.size());
        for (const auto& s : slots) {
            const uint32_t slot = static_cast<uint32_t>(s.slot_id);
            const uint32_t rows = forward_pass_->get_cache_pos(slot);
            if (slot < from_drafter_.size()) from_drafter_[slot] = false;
            if (rows >= ctx) return false;   // the batched step reports it
            mtp_keep_up(slot);
            qinf::SpeculativeDecoder::BatchSlot b;
            b.slot      = slot;
            b.prompt    = &s.prompt_tokens;
            b.generated = &s.generated_tokens;
            b.max_draft = s.draft ? std::min(max_rows, ctx - rows) - 1 : 0;
            b.sample    = [this, id = s.slot_id](std::vector<float>& row) {
                return pick_token(id, row, {});   // as run_batched_decode
            };
            b.emit      = s.emit;
            batch.push_back(std::move(b));
        }
        return spec_->copy_step_batch(
            batch, max_rows,
            [&](const std::vector<qinf::SpeculativeDecoder::Rows>& rows) {
                std::vector<ForwardPassBase::VerifyRequest> requests;
                for (const auto& [slot, tokens] : rows) requests.push_back({slot, tokens});
                return forward_pass_->verify_batch(requests, scheduler_);
            },
            [&](const std::vector<uint32_t>& keep) { forward_pass_->commit_batch(keep, scheduler_); });
    }

    // Totals since the server started; printed when the next request arrives.
    void log_speculative_stats() {
        std::lock_guard<std::mutex> lock(model_mutex_);
        const auto& s = spec_->stats();
        std::cout << "[speculative] drafted_steps=" << s.drafts_found
                  << " undrafted_steps=" << s.normal_decodes
                  << " tokens_drafted=" << s.tokens_drafted
                  << " tokens_accepted=" << s.tokens_accepted
                  << " wasted=" << (s.tokens_drafted - s.tokens_accepted)
                  << " tokens_per_step=" << s.tokens_per_step()
                  << " multi_slot_passes=" << spec_->batch_passes();
        if (hybrid_)
            std::cout << " drafter_steps=" << drafter_steps_ << " drafter_drafted=" << drafter_drafted_
                      << " drafter_accepted=" << drafter_accepted_ << " drafter_calls=" << drafter_calls_
                      << " drafter_ms_per_call=" << (drafter_calls_ ? 1e3 * drafter_seconds_ / static_cast<double>(drafter_calls_) : 0.0);
        std::cout << std::endl;
    }

    // One speculative decode step for slot_id (the SpeculativeDecodeFunc body
    // registered in configure_server). Mirrors cli/complete.cpp's per-
    // iteration speculative block exactly: feed last_token, sample the
    // fallback/first-token-guard candidate `y`, checkpoint recurrent state on
    // hybrids, draft + verify, then restore + feed_tokens on a partial reject.
    // Locked like every other model-touching call on this integration
    // (ServerVision takes the same model_mutex_), so no two model operations
    // ever overlap.
    qinf::InferenceServer::SpeculativeStepResult run_speculative_step(
            int slot_id, int32_t last_token,
            const std::vector<int32_t>& prompt_tokens,
            const std::vector<int32_t>& generated_tokens) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        const uint32_t slot = static_cast<uint32_t>(slot_id);
        const auto& md = model_.get_metadata();
        const int32_t eos_token_id = md.eos_token_id;
        const size_t vocab_size = md.vocab_size;
        const bool mtp_mode = (speculative_mode_ == "mtp");

        std::vector<int32_t> current_token_vec{last_token};
        const int decode_pos = forward_pass_->get_rope_pos(slot);

        std::vector<float> last_hidden;
        std::vector<float> decode_logits = forward_pass_->run_prefill(
            current_token_vec, decode_pos, slot, scheduler_,
            mtp_mode ? &last_hidden : nullptr);

        // Two different numbers once M-RoPE lands on a slot (an image span
        // writes nx*ny KV rows while advancing the rope position by only
        // max(nx, ny)) -- verify/feed_tokens need the POSITION, rewind needs
        // the ROW COUNT. Mirrors cli/complete.cpp exactly.
        const int after_decode_pos  = forward_pass_->get_rope_pos(slot);
        const int after_decode_rows =
            static_cast<int>(forward_pass_->get_cache_pos(slot));

        std::vector<float> last_token_logits(
            decode_logits.begin(), decode_logits.begin() + vocab_size);
        // Empty history: matches run_batched_decode's own convention above
        // (no decode-time repetition penalty on this server path). No
        // accept_token() call either -- this slot is grammar-free by
        // construction (speculative_eligible_ excludes grammar slots), so
        // there is no grammar cursor to advance, matching the CLI's own
        // "grammar is mutually exclusive with speculative" comment.
        const int y = slot_samplers_[slot_id]->sample(last_token_logits, {}, vocab_);

        // Hybrid safety: verify advances the recurrent state over ALL draft
        // tokens, and overwrite semantics can't rewind -- checkpoint before,
        // restore + refeed the accepted prefix on partial reject. dn ==
        // nullptr on pure-attention recipes, so all of this is skipped there.
        DeltaNetState* dn = forward_pass_->snapshot_recurrent();
        CheckpointId dn_cp = kInvalidCheckpoint;
        if (dn) dn_cp = dn->checkpoint((int)slot);

        auto result = spec_->try_speculative_step(
            prompt_tokens, generated_tokens, slot_id, after_decode_pos,
            make_speculative_verify(slot), make_speculative_rewind(slot),
            eos_token_id, last_hidden, /*expected_first=*/y,
            /*current_rows=*/after_decode_rows);

        qinf::InferenceServer::SpeculativeStepResult out;
        if (result.attempted() && result.total_tokens() > 0) {
            const int accepted_n = (int)result.accepted_tokens.size();
            if (dn) {
                if (accepted_n < result.draft_length) {
                    forward_pass_->set_cache_pos(after_decode_rows, slot);
                    dn->restore(dn_cp);
                    if (accepted_n > 0)
                        forward_pass_->feed_tokens(result.accepted_tokens, slot,
                                                   scheduler_, after_decode_pos);
                }
                dn->release(dn_cp);
            }
            out.delivered_tokens = result.accepted_tokens;
            if (result.has_bonus) {
                out.has_next = true;
                out.next_token = result.bonus_token;
            } else {
                // Generation ended on eos. try_speculative_step never puts
                // eos IN accepted_tokens (it's excluded by construction, both
                // on a mismatch-produces-eos and an all-accepted-then-eos
                // verify row) -- append it so the engine's is_stop_token_
                // check fires this same step, the same as it would for an
                // eos produced by a plain (non-speculative) decode step.
                out.delivered_tokens.push_back(eos_token_id);
            }
        } else {
            // No draft (none found, or it contradicted the sampled y): a
            // plain single-token step. The checkpoint above was never used.
            if (dn) dn->release(dn_cp);
            out.has_next = true;
            out.next_token = y;
        }
        return out;
    }

    Model model_;
    std::unique_ptr<ForwardPassBase> forward_pass_;
    // --draft-model: null when not given. features_ is the forward pass's ring;
    // hybrid_ points into spec_'s draft source (--speculative dflash).
    std::unique_ptr<Dflash2Drafter> drafter_;
    FeatureRing*       features_ = nullptr;
    qinf::HybridDraft* hybrid_ = nullptr;
    // --speculative mtp on qwen4exp: the recipe's head and its drafter; null otherwise.
    IMtpHead* head_ = nullptr;
    std::unique_ptr<MtpHeadDrafter> mtp_drafter_;
    bool draft_sampled_ = false;   // --draft-sampling sampled
    static constexpr uint32_t kMtpRingRows = 4096;   // a prefill chunk (2048) + kMtpLagLimit + a verify pass, with room
    static constexpr uint32_t kMtpLagLimit = 1024;
    // Per slot and checkpoint position: the KV rows then, and the trunk's residual of the
    // last of them (the head's next input), so a rewind or a fork goes on without a gap.
    std::vector<std::map<size_t, std::pair<uint32_t, std::vector<float>>>> slot_checkpoint_resid_;
    std::vector<bool>  from_drafter_;   // per slot: the last step's draft was the drafter's
    uint64_t drafter_steps_ = 0, drafter_drafted_ = 0, drafter_accepted_ = 0, drafter_calls_ = 0;
    double drafter_seconds_ = 0.0;   // wall time inside the drafter's draft() (head catch-up included)
    std::unique_ptr<Tokenizer> tokenizer_;
    // Per-slot samplers (index = slot_id). Greedy by default; rebuilt per request
    // by prepare_slot(). Each slot's TemperatureSampler owns its own RNG, so a
    // seeded request is reproducible and concurrent slots never interleave draws.
    std::vector<std::unique_ptr<qinf::Sampler>> slot_samplers_;
    // --fast-compaction: set while the slot's compaction reply has not opened
    // its <state_snapshot>; null for every other request.
    std::vector<std::unique_ptr<qinf::compaction::SnapshotOpener>> slot_openers_;
    // Per-slot grammars (index = slot_id; null unless the request set a GBNF
    // grammar). Owns the cursor the slot's sampler points at via set_grammar; its
    // accepting state drives the engine's grammar-completion stop. Text-only.
    std::vector<std::unique_ptr<qinf::GrammarVocab>> slot_grammars_;
    // Cached vocabulary (id -> token string), built once. Passed to sample() as
    // token_strs and used to build each grammar slot's trie.
    std::vector<std::string> vocab_;
    ggml_backend_sched_t scheduler_;
    const std::atomic<uint64_t>* active_slots_ = nullptr;   // InferenceServer's busy-slot count (null before configure_server)
    std::mutex model_mutex_;  // Protects all model operations
    // --persistent-graph: the retained batched decode graph (null = per-step rebuild).
    // Declared after forward_pass_ and model_, destroyed before them.
    std::unique_ptr<DecodeGraphCache> graph_cache_;

    // Per slot: the saved recurrent checkpoints, by BOS-free position (the
    // server's slot_checkpoints.h set names the same positions). Each holds one
    // id per recurrent_states() entry in order; a KV-only recipe has no ids but
    // still has the position (its rewind is set_cache_pos alone). Host RAM:
    // checkpoint_bytes() per checkpoint. Caller holds model_mutex_ (the clear-slot
    // callback does not: it runs on the inference thread, the only writer).
    std::vector<std::map<size_t, std::vector<CheckpointId>>> slot_checkpoint_ids_;

    // ── Conversation store (--conv-store) ─────────────────────────────────
    // The server's two callbacks: session/slot_snapshot moves the bytes.
    // Inference thread only.
    int32_t conv_bos_id() const {
        const auto& md = model_.get_metadata();
        return md.add_bos_token ? md.bos_token_id : -1;
    }

    qinf::InferenceServer::ConvPieces conv_capture(int slot_id, size_t begin, size_t end) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        // With the head on, its rows are in the span (snapshot_kv_caches), so it must hold
        // every row; the state then ends with the trunk's last residual (what its next
        // row reads) and a flag byte, which a node written without the head never has.
        if (head_) head_->mtp_catch_up(static_cast<uint32_t>(slot_id));
        qinf::snapshot::SlotSpan span = qinf::snapshot::capture_span(
            *forward_pass_, static_cast<uint32_t>(slot_id), conv_bos_id(), begin, end);
        if (head_ && !span.state.empty()) {
            const uint32_t rows = forward_pass_->get_cache_pos(slot_id);
            std::vector<float> res = rows > 0 ? head_->mtp_residual(slot_id, rows - 1) : std::vector<float>();
            const size_t at = span.state.size();
            span.state.resize(at + head_->mtp_hidden_width() * sizeof(float) + 1, 0);
            if (!res.empty()) {
                std::memcpy(span.state.data() + at, res.data(), res.size() * sizeof(float));
                span.state.back() = 1;
            }
        }
        return {std::move(span.rows), std::move(span.state)};
    }

    void conv_load(int slot_id, size_t begin, const std::vector<int32_t>& tokens,
                   const std::vector<uint8_t>& rows, const std::vector<uint8_t>* state) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        if (!head_ || !state) {
            qinf::snapshot::load_span(*forward_pass_, static_cast<uint32_t>(slot_id), conv_bos_id(),
                                      begin, tokens, rows, state);
            return;
        }
        const size_t tail = head_->mtp_hidden_width() * sizeof(float) + 1;
        if (state->size() < tail)
            throw qinf::session::ConvStoreError("conv store: slot " + std::to_string(slot_id) +
                ": state expected a trailing head residual of " + std::to_string(tail) + " bytes, actual " +
                std::to_string(state->size()) + " bytes in all");
        const std::vector<uint8_t> trimmed(state->begin(), state->end() - static_cast<std::ptrdiff_t>(tail));
        qinf::snapshot::load_span(*forward_pass_, static_cast<uint32_t>(slot_id), conv_bos_id(),
                                  begin, tokens, rows, &trimmed);
        if (state->back() == 1) {
            std::vector<float> res(head_->mtp_hidden_width());
            std::memcpy(res.data(), state->data() + (state->size() - tail), res.size() * sizeof(float));
            const uint32_t pos = forward_pass_->get_cache_pos(slot_id);
            if (pos > 0) head_->mtp_set_residual(static_cast<uint32_t>(slot_id), pos - 1, res);
        }
    }

    // Save every recurrent state of the slot as its checkpoint at `pos`,
    // replacing one already there.
    void save_checkpoint(int slot_id, size_t pos) {
        release_checkpoint(slot_id, pos);
        std::vector<CheckpointId> ids;
        for (DeltaNetState* st : forward_pass_->recurrent_states())
            ids.push_back(st->checkpoint(slot_id));
        slot_checkpoint_ids_.at(slot_id)[pos] = std::move(ids);
        if (head_) {
            const uint32_t rows = forward_pass_->get_cache_pos(slot_id);
            if (rows > 0) slot_checkpoint_resid_.at(slot_id)[pos] = {rows, head_->mtp_residual(slot_id, rows - 1)};
        }
    }

    // After a rewind or a fork to the checkpoint at `pos`: the head's next input.
    void restore_checkpoint_residual(int from_slot, size_t pos, int to_slot, uint32_t rows) {
        if (!head_) return;
        const auto& by_pos = slot_checkpoint_resid_.at(from_slot);
        const auto it = by_pos.find(pos);
        if (it != by_pos.end() && it->second.first == rows && rows > 0)
            head_->mtp_set_residual(to_slot, rows - 1, it->second.second);
    }

    // Free the slot's checkpoint at `pos`; none there is a no-op.
    void release_checkpoint(int slot_id, size_t pos) {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_checkpoint_ids_.size()) return;
        auto& by_pos = slot_checkpoint_ids_[slot_id];
        auto it = by_pos.find(pos);
        if (it == by_pos.end()) return;
        const std::vector<DeltaNetState*> states = forward_pass_->recurrent_states();
        for (size_t i = 0; i < it->second.size() && i < states.size(); ++i)
            states[i]->release(it->second[i]);
        by_pos.erase(it);
        if (slot_id < static_cast<int>(slot_checkpoint_resid_.size())) slot_checkpoint_resid_[slot_id].erase(pos);
    }

    void release_all_checkpoints(int slot_id) {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_checkpoint_ids_.size()) return;
        std::vector<size_t> positions;
        for (const auto& kv : slot_checkpoint_ids_[slot_id]) positions.push_back(kv.first);
        for (size_t pos : positions) release_checkpoint(slot_id, pos);
    }

    const std::vector<CheckpointId>& checkpoint_ids(int slot_id, size_t pos, const char* what) {
        auto& by_pos = slot_checkpoint_ids_.at(slot_id);
        auto it = by_pos.find(pos);
        if (it == by_pos.end())
            throw std::runtime_error(
                "slot " + std::to_string(slot_id) + ": " + what +
                " expected a checkpoint at position " + std::to_string(pos) +
                ", actual: none (server bookkeeping error)");
        return it->second;
    }
    const ChatTemplate* chat_template_ = nullptr;  // F6: arch-registered renderer
    const qinf::tools::ToolFormat* tool_format_ = nullptr;  // by the GGUF template's hash; null = no tools
    std::string tool_template_sha16_;
    int max_ctx_per_slot_;
    qinf::SamplingDefaults sampling_defaults_;  // set once at load; read by the routes
    int max_slots_;

    // Vision (image input). Null for a text-only server; non-null after a
    // successful --mmproj load. Owns the entire image pipeline + image caches.
    std::unique_ptr<ServerVision> vision_;

    // Text prefix cache (--prefix-cache). Null unless wired. Opt-in, version-
    // gated, transparent: a recurring system-prompt block skips its prefill on a
    // HIT (content-keyed by the prefix tokens). §1 decision A follow-on.
    std::unique_ptr<PrefixLibrary> text_prefix_lib_;
    int32_t turn_start_id_ = -1;                             // --fast-compaction: <|im_start|>
    std::shared_ptr<qinf::session::ConvStore> conv_store_;   // --conv-store

    ggml_type kv_type_ = GGML_TYPE_F32;  // --kv-type / --kv-f16 select otherwise

    // Speculative decoding (--speculative [pld|mtp|suffix|dflash]). Null (default)
    // ⇒ configure_server registers neither speculative callback, and
    // decode_step() never leaves the batched path — the byte-identical gate.
    std::unique_ptr<qinf::SpeculativeDecoder> spec_;
    std::string speculative_mode_;  // "pld" | "mtp" | "suffix" | "dflash"; empty if off
    bool copy_speculation_ = false; // recipe verify/commit (Qwen4): spec_ drives copy_step
    bool multi_speculation_ = true; // one pass over several slots (--no-multi-speculation)
    // MTP's dedicated scheduler (--speculative mtp only); freed in ~QweniumServerIntegration.
    ggml_backend_sched_t mtp_sched_ = nullptr;
};

// =============================================================================
// Chat-completions helpers
// =============================================================================

// Extract a chat message's text. OpenAI allows `content` to be a string OR an
// array of content parts ({type:"text", text:"..."}); join the text parts.
static std::string chat_content_to_text(const json& content) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string out;
        for (const auto& part : content) {
            if (part.is_string()) out += part.get<std::string>();
            else if (part.is_object() && part.value("type", "") == "text")
                out += part.value("text", "");
        }
        return out;
    }
    return "";  // null / absent (e.g. an assistant tool-call message)
}

// Render an OpenAI messages[] array into the model's chat template (F6) via the
// architecture's registered ChatTemplate — handles Qwen <|im_start|>, Gemma
// <start_of_turn>, and Gemma-4's distinct markers, including per-family role
// mapping (assistant→model, system handling).
static std::string render_chat(const json& messages, const ChatTemplate* tmpl,
                               std::optional<bool> enable_thinking) {
    std::vector<ChatMessage> history;
    history.reserve(messages.size());
    for (const auto& msg : messages) {
        history.push_back(ChatMessage{
            msg.value("role", "user"),
            chat_content_to_text(msg.contains("content") ? msg["content"] : json())});
        // Read only by a template that re-renders past reasoning (Qwen4).
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
            history.back().reasoning = msg["reasoning_content"].get<std::string>();
    }
    return tmpl->render(history, /*add_assistant_prompt=*/true, enable_thinking);
}

// A reply that starts INSIDE the reasoning block (the chat template's
// generation prompt opened it — ChatTemplate::opens_reasoning, Qwen4): the
// text up to the first "</think>" is reasoning_content, the rest the content.
// Fed piece by piece for a stream; a "</think>" split across pieces is held
// back until it resolves. With no closer (the reply hit max_tokens inside its
// reasoning) everything is reasoning.
struct ReasoningSplit {
    bool inside = false;
    std::string held;
    // Appends this piece's reasoning and content parts to the two outputs.
    void feed(const std::string& piece, std::string& reasoning, std::string& content) {
        if (!inside) { content += piece; return; }
        held += piece;
        static const std::string closer = "</think>";
        const size_t at = held.find(closer);
        if (at != std::string::npos) {
            reasoning += held.substr(0, at);
            content += held.substr(at + closer.size());
            held.clear();
            inside = false;
            return;
        }
        size_t keep = 0;   // the longest tail that is a prefix of the closer
        for (size_t k = std::min(held.size(), closer.size() - 1); k > 0; --k)
            if (held.compare(held.size() - k, k, closer, 0, k) == 0) { keep = k; break; }
        reasoning += held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
    }
    void finish(std::string& reasoning) { reasoning += held; held.clear(); }
};

// The non-streamed plain chat message: Gemma 4 channel framing stripped; a
// reply that started inside its reasoning split into reasoning_content and
// content, each trimmed (the template trims both when it re-renders them).
static json plain_message(const std::string& output, bool reasoning_opened) {
    const std::string text = ChannelFilter::strip(output);
    if (!reasoning_opened) return {{"role", "assistant"}, {"content", text}};
    const auto trim = [](const std::string& t) {
        const size_t b = t.find_first_not_of(" \t\n\r");
        return b == std::string::npos ? std::string() : t.substr(b, t.find_last_not_of(" \t\n\r") - b + 1);
    };
    ReasoningSplit split{true, {}};
    std::string reasoning, content;
    split.feed(text, reasoning, content);
    split.finish(reasoning);
    json m = {{"role", "assistant"}, {"content", trim(content)}};
    if (!trim(reasoning).empty()) m["reasoning_content"] = trim(reasoning);
    return m;
}

// Image-aware variant of render_chat. For every message carrying an image_url
// content part, the projector's image marker (`image_marker_prefix`, e.g.
// "\n\n<start_of_image>\n\n") is prepended to that turn's text and the decoded
// image bytes are appended to `out_images` in order — the marker is what the
// integration's expand_image_markers later turns into the soft-token span.
// Throws (named param) via extract_images_from_content on a malformed image part.
static std::string render_chat_with_images(
    const json& messages, const ChatTemplate* tmpl,
    std::optional<bool> enable_thinking, const std::string& image_marker_prefix,
    size_t max_image_bytes, std::vector<std::vector<uint8_t>>& out_images,
    bool wants_thinking) {
    std::vector<ChatMessage> history;
    history.reserve(messages.size() + 1);
    // Gemma 4 image input requires the thinking branch: force it on and ensure a
    // leading system turn exists (the template injects <|think|> into it). Gemma 3
    // image input is unaffected (its template ignores enable_thinking and emits no
    // <|think|>). See docs/server-image-multirequest-bug.md §5.
    bool has_system = !messages.empty() &&
                      messages.front().value("role", "user") == "system";
    if (wants_thinking) {
        enable_thinking = true;
        if (!has_system) history.push_back(ChatMessage{"system", ""});
    }
    for (const auto& msg : messages) {
        const json content = msg.contains("content") ? msg["content"] : json();
        std::string text = chat_content_to_text(content);
        if (qinf::content_has_image(content)) {
            for (auto& img :
                 qinf::extract_images_from_content(content, max_image_bytes))
                out_images.push_back(std::move(img.bytes));
            text = image_marker_prefix + text;  // marker before the user's text
        }
        history.push_back(ChatMessage{msg.value("role", "user"), std::move(text)});
    }
    return tmpl->render(history, /*add_assistant_prompt=*/true, enable_thinking);
}

// Extract an explicit thinking toggle from an OpenAI-style request body.
// Honors a top-level "enable_thinking" and the vLLM/Qwen
// "chat_template_kwargs": {"enable_thinking": bool} convention; nullopt means
// the caller did not specify, so the template's family default applies (and
// for Qwen, a "/no_think" soft-switch in the messages can still take effect).
static std::optional<bool> extract_enable_thinking(const json& body) {
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean())
        return body["enable_thinking"].get<bool>();
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto& kw = body["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean())
            return kw["enable_thinking"].get<bool>();
    }
    return std::nullopt;
}

// --fast-compaction: marks a client's compaction request for the scheduler
// (fast_compaction.h). A shared one (the normal prompt plus one instruction)
// also starts its reply after an empty think block, so the reply is parsed as
// one without reasoning.
static void mark_compaction(const json& body, std::optional<qinf::server::ToolRequest>& tool_req,
                            qinf::InferenceRequest& req, bool& reasoning_opened) {
    namespace fc = qinf::compaction;
    std::vector<fc::Message> messages;
    for (const auto& m : body["messages"])
        messages.push_back({m.value("role", "user"),
                            chat_content_to_text(m.contains("content") ? m["content"] : json())});
    static const std::string off = "<|im_start|>assistant\n<think></think>";
    const bool thinking_off = req.prompt.size() >= off.size() &&
                              req.prompt.compare(req.prompt.size() - off.size(), off.size(), off) == 0;
    const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();
    const fc::Kind kind = fc::recognise(messages, has_tools, thinking_off);
    if (kind == fc::Kind::Shared && fc::close_think(req.prompt)) {
        req.compaction = kind;
        reasoning_opened = false;
        if (tool_req) {   // what the reply parser reads; the prompt is already rendered
            tool_req->chat.enable_thinking = false;
            tool_req->chat.reasoning_effort = "off";
        }
        std::cout << "[fast-compaction] shared request: the reply starts after an empty think block"
                  << std::endl;
    } else if (kind == fc::Kind::Cold) {
        req.compaction = kind;
        for (const auto& m : body["messages"]) {
            if (m.value("role", "user") != "user" || !m.contains("content") || !m["content"].is_array())
                continue;
            std::vector<std::string> parts;
            for (const auto& part : m["content"]) {
                std::string text = chat_content_to_text(json::array({part}));
                if (!text.empty()) parts.push_back(std::move(text));
            }
            if (parts.size() > 1) req.compaction_user_parts.push_back(std::move(parts));
        }
    }
}

// =============================================================================
// HTTP Routes
// =============================================================================
// A body field that is absent or null counts as left out (nullopt); a present
// field of the wrong type throws std::invalid_argument naming it.
static std::optional<float> body_opt_float(const json& body, const char* key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (!it->is_number())
        throw std::invalid_argument(std::string("parameter '") + key +
                                    "': expected a number, actual " + it->dump());
    return it->get<float>();
}
static std::optional<int> body_opt_int(const json& body, const char* key) {
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) return std::nullopt;
    if (!it->is_number())
        throw std::invalid_argument(std::string("parameter '") + key +
                                    "': expected a number, actual " + it->dump());
    return it->get<int>();
}

// Fill req's sampling fields from the body: request > GGUF > built-in. On a bad
// value, answers 400 naming the parameter, the expected range and the actual
// value, and returns false.
static bool apply_sampling(const json& body, const qinf::SamplingDefaults& defaults,
                           qinf::InferenceRequest& req, httplib::Response& res) {
    try {
        qinf::SamplingOverrides o;
        o.temperature        = body_opt_float(body, "temperature");
        o.top_k              = body_opt_int(body, "top_k");
        o.top_p              = body_opt_float(body, "top_p");
        o.min_p              = body_opt_float(body, "min_p");
        o.repetition_penalty = body_opt_float(body, "repetition_penalty");
        const qinf::SamplingParams p = qinf::resolve_sampling(o, defaults);
        req.temperature        = p.temperature;
        req.top_k              = p.top_k;
        req.top_p              = p.top_p;
        req.min_p              = p.min_p;
        req.repetition_penalty = p.repetition_penalty;
        return true;
    } catch (const std::invalid_argument& e) {
        res.status = 400;
        res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        return false;
    }
}

void setup_routes(httplib::Server& http, qinf::InferenceServer& inference, QweniumServerIntegration& integration) {

    // Health check
    http.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"active_slots", inference.stats().active_slots.load()},
            {"queue_depth", inference.queue_depth()},
            {"requests_received", inference.stats().requests_received.load()},
            {"requests_completed", inference.stats().requests_completed.load()},
            {"requests_cancelled", inference.stats().requests_cancelled.load()},
            {"requests_timed_out", inference.stats().requests_timed_out.load()},
            {"requests_repetition", inference.stats().requests_repetition.load()},
            {"requests_failed", inference.stats().requests_failed.load()},
            {"tokens_generated", inference.stats().tokens_generated.load()},
            {"tool_calls_unknown", qinf::server::undeclared_call_count()}
        };
        if (const auto* store = inference.conv_store()) {
            const auto st = store->stats();
            response["conv_store"] = {
                {"nodes", st.nodes}, {"bytes", st.bytes}, {"written", st.written},
                {"written_bytes", st.written_bytes}, {"skipped", st.skipped},
                {"write_errors", st.write_errors}, {"evicted", st.evicted}, {"dropped", st.dropped}, {"expired", st.expired},
                {"restores", inference.stats().conv_restores.load()},
                {"restored_tokens", inference.stats().conv_restored_tokens.load()},
                {"load_errors", inference.stats().conv_load_errors.load()},
                {"capture_errors", inference.stats().conv_capture_errors.load()},
                {"skipped_small", inference.stats().conv_skipped_small.load()}};
        }
        qinf::server::set_health_reply(res, std::move(response), inference.failure());
    });

    // OpenAI-compatible completions endpoint
    http.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::parse_error& e) {
            res.status = 400;
            res.set_content(json({{"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }

        // Extract parameters
        std::string prompt = body.value("prompt", "");
        if (prompt.empty()) {
            res.status = 400;
            res.set_content(json({{"error", "Missing 'prompt' field"}}).dump(), "application/json");
            return;
        }


        auto inf_req = std::make_shared<qinf::InferenceRequest>();
        inf_req->prompt = prompt;
        inf_req->max_tokens = body.value("max_tokens", 256);
        // Sampling controls: an absent (or null) field falls back to the GGUF's
        // recommended value, then the built-in (sampling_defaults.h). An
        // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
        // when temperature > 0. `seed` (OpenAI) makes a stochastic run
        // reproducible; omit for non-deterministic sampling.
        if (!apply_sampling(body, integration.sampling_defaults(), *inf_req, res)) return;
        inf_req->seed  = body.value("seed", static_cast<long long>(-1));
        // Optional GBNF grammar for constrained (structured) output.
        inf_req->grammar = body.value("grammar", "");

        // Stop sequences: OpenAI allows a single string or an array of strings.
        if (body.contains("stop")) {
            const auto& stop = body["stop"];
            if (stop.is_string()) {
                inf_req->stop.push_back(stop.get<std::string>());
            } else if (stop.is_array()) {
                for (const auto& s : stop) {
                    if (s.is_string()) inf_req->stop.push_back(s.get<std::string>());
                }
            } else {
                res.status = 400;
                res.set_content(json({{"error", "'stop' must be a string or array of strings"}}).dump(),
                                "application/json");
                return;
            }
        }

        // A top-level system_prompt is rendered together with the user prompt
        // into one fully-templated turn and prefilled whole. Requests without it
        // are unchanged: the bare user prompt goes through set_tokenize's
        // single-user-turn wrap.
        std::string system_prompt = body.value("system_prompt", "");
        if (!system_prompt.empty()) {
            std::cout << "Received system prompt: " << system_prompt << std::endl;
            inf_req->prompt = integration.render_system_user_turn(system_prompt, prompt);
            inf_req->skip_template = true;  // already fully templated
            // Mark the system-turn block as the cacheable prefix (no-op unless
            // --prefix-cache is wired). It is a token-prefix of the full render,
            // so a recurring system_prompt skips its prefill on a cache HIT.
            if (integration.text_prefix_cache_enabled())
                inf_req->cacheable_prefix_text =
                    integration.render_system_prefix(system_prompt);
        }

        bool stream = body.value("stream", false);

        // Submit request
        if (!inference.submit(inf_req)) {
            res.status = 503;
            res.set_content(json({{"error", inf_req->error_message.empty()
                                                ? "Server overloaded, queue full"
                                                : inf_req->error_message}}).dump(),
                            "application/json");
            return;
        }

        if (stream) {
            // SSE streaming response
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");  // Disable nginx buffering

            res.set_chunked_content_provider(
                "text/event-stream",
                [inf_req, &inference](size_t /*offset*/, httplib::DataSink& sink) {
                    // One stateful channel filter per stream (mirrors the CLI's
                    // per-turn instance): the <|channel> thought-channel span lives
                    // across tokens, so it must be fed token-by-token, not stripped
                    // per token. Inert for non-Gemma-4 models.
                    ChannelFilter channel_filter;
                    // Bytes of a character not yet complete: a token can end
                    // inside one (an emoji spans byte tokens), and a JSON string
                    // must not — dump() throws, and uncaught on this HTTP thread
                    // it terminated the server (found 2026-12-06).
                    std::string utf8_carry;
                    qinf::server::StreamPulse pulse;
                    const auto pop = [&](std::chrono::milliseconds wait) {
                        return inf_req->token_queue->pop_for(wait);
                    };
                    const auto alive = [&] { return sink.is_writable(); };
                    const auto beat = [&] {
                        const std::string s = qinf::server::completion_heartbeat();
                        return sink.write(s.c_str(), s.size());
                    };
                    while (true) {
                        const std::optional<int> next =
                            pulse.next(pop, alive, beat, inf_req->cancelled);
                        if (!next) return false;   // the client left
                        const int token_id = *next;

                        if (token_id == qinf::TokenQueue::QUEUE_END) {
                            // The reply's size, not its text (it carries the client's content).
                            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                                      << " chars=" << inf_req->output_text.size() << std::endl;
                            // finish_reason (or the named error), then [DONE]
                            const std::string tail = qinf::server::completion_stream_tail(
                                qinf::client_finish_reason(inf_req->finish_reason),
                                inf_req->error_message, inf_req->error_status);
                            sink.write(tail.c_str(), tail.size());
                            sink.done();
                            return false;  // Stop
                        }

                        utf8_carry += inference.decode_token(token_id);
                        const size_t whole = utf8_carry.size() - qinf::server::utf8_incomplete_tail(utf8_carry);
                        if (whole == 0) continue;
                        std::string token_text = channel_filter.feed(utf8_carry.substr(0, whole));
                        utf8_carry.erase(0, whole);
                        if (token_text.empty()) continue;  // suppressed (thought / marker)

                        json chunk = {
                            {"object", "text_completion"},
                            {"choices", {{
                                {"text", token_text},
                                {"index", 0},
                                {"finish_reason", nullptr}
                            }}}
                        };
                        
                        std::string sse = "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(sse.c_str(), sse.size())) {
                            // Client disconnected
                            inf_req->cancelled = true;
                            return false;
                        }
                        pulse.wrote();
                    }
                    return true;
                },
                [inf_req](bool success) {
                    if (!success) {
                        inf_req->cancelled = true;
                    }
                }
            );
        } else {
            // Non-streaming: block until the inference thread signals completion.
            // The server owns the canonical (stop-truncated) output_text, token
            // counts, and finish_reason; drain the queue only to wait for the end.
            while (inf_req->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
                // tokens are folded into output_text on the inference thread
            }

            // Fail-loud: a named rejection (e.g. oversized prompt) ends the
            // request with no slot and a populated error_message.
            if (!inf_req->error_message.empty()) {
                res.status = inf_req->error_status ? inf_req->error_status : 413;  // Payload Too Large
                res.set_content(json({{"error", inf_req->error_message}}).dump(), "application/json");
                return;
            }
            // The reply's size, not its text (it carries the client's content).
            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                      << " chars=" << inf_req->output_text.size() << std::endl;


            json response = {
                {"object", "text_completion"},
                {"choices", {{
                    // Strip Gemma 4 channel framing once over the full assembled
                    // text (stateful state machine; see normalize_output). Inert
                    // for non-Gemma-4 models.
                    {"text", ChannelFilter::strip(inf_req->output_text)},
                    {"index", 0},
                    {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                }}},
                {"usage", {
                    {"prompt_tokens", inf_req->prompt_tokens},
                    {"completion_tokens", inf_req->completion_tokens},
                    {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                }}
            };
            res.set_content(response.dump(), "application/json");
        }
    });

    // OpenAI-compatible CHAT completions endpoint. Renders messages[] through
    // the Qwen <|im_start|> template and reuses the same generation path as
    // /v1/completions (skip_template=true so it is not re-wrapped). Supports
    // the OpenAI chat.completion (non-stream) and chat.completion.chunk (SSE)
    // response shapes so standard chat clients (e.g. Qwen Code) can connect.
    http.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::parse_error& e) {
            res.status = 400;
            res.set_content(json({{"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array() ||
            body["messages"].empty()) {
            res.status = 400;
            res.set_content(json({{"error", "Missing or empty 'messages' array"}}).dump(),
                            "application/json");
            return;
        }

        // Legacy function calling (functions / function_call / role "function")
        // is refused by name on every request (docs/plan-tool-calling.md §3).
        if (const std::string refusal = qinf::server::refuse_legacy_tool_fields(body); !refusal.empty()) {
            res.status = 400;
            res.set_content(json({{"error", refusal}}).dump(), "application/json");
            return;
        }
        // Structured output by response_format is not served: refused, never
        // ignored (a client would take free text for validated JSON).
        if (const std::string refusal = qinf::server::refuse_response_format(body); !refusal.empty()) {
            res.status = 400;
            res.set_content(json({{"error", refusal}}).dump(), "application/json");
            return;
        }

        // A tool request (tools, or tool calls / results in the history) is
        // rendered in the checkpoint's own trained format and its reply parsed
        // back into tool_calls (docs/plan-tool-calling.md). Validated in full
        // before anything is queued; a model without a measured tool format
        // refuses it by name.
        std::optional<qinf::server::ToolRequest> tool_req;
        if (qinf::server::is_tool_request(body)) {
            if (!integration.tool_format()) {
                res.status = 400;
                std::string measured;
                for (const auto& h : qinf::tools::measured_tool_templates()) measured += (measured.empty() ? "" : ", ") + h;
                res.set_content(json({{"error",
                    "'tools': expected a model with a measured tool format (hermes-json, qwen-xml or gemma4; "
                    "measured chat templates " + measured + "), actual: " + integration.model_label() +
                    ", chat template " + (integration.tool_template_sha16().empty() ? std::string("absent")
                                                                                    : integration.tool_template_sha16())}}).dump(),
                    "application/json");
                return;
            }
            try {
                tool_req = qinf::server::parse_tool_request(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(), "application/json");
                return;
            }
        }

        // Detect image content parts up front so the capability gate fires
        // before we attempt to decode anything.
        bool wants_image = false;
        for (const auto& msg : body["messages"]) {
            if (msg.contains("content") &&
                qinf::content_has_image(msg["content"])) {
                wants_image = true;
                break;
            }
        }

        auto inf_req = std::make_shared<qinf::InferenceRequest>();
        bool reasoning_opened = false;   // plain text chat only (ReasoningSplit)
        if (wants_image) {
            // Capability gate (fail-loud, CLAUDE.md): a text-only model cannot
            // consume image input — name the field, the expected capability, and
            // the actual model rather than silently dropping the image.
            if (!integration.vision_enabled()) {
                res.status = 400;
                res.set_content(json({{"error",
                    "field 'messages[].content[].image_url': image input requires "
                    "a vision-capable model started with --mmproj (Gemma 3/4 "
                    "vision); loaded model is text-only: " +
                    integration.model_label()}}).dump(), "application/json");
                return;
            }
            try {
                inf_req->prompt = render_chat_with_images(
                    body["messages"], integration.chat_template(),
                    extract_enable_thinking(body), integration.image_marker_prefix(),
                    integration.max_image_bytes(), inf_req->image_bytes,
                    integration.image_wants_thinking());
            } catch (const std::exception& e) {
                // Malformed base64 / unsupported mime / oversize / non-data URI.
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(),
                                "application/json");
                return;
            }
            // v1 single-image scope: refuse >1 image fail-loud (the encoder arms
            // one span) rather than encode only the first.
            if (inf_req->image_bytes.size() != 1) {
                res.status = 400;
                res.set_content(json({{"error",
                    "field 'messages[].content[].image_url': expected exactly 1 "
                    "image per request (single-image scope), got: " +
                    std::to_string(inf_req->image_bytes.size())}}).dump(),
                    "application/json");
                return;
            }
        } else if (tool_req) {
            const qinf::tools::ToolFormat* fmt = integration.tool_format();
            try {
                inf_req->prompt = fmt->render(tool_req->chat);
            } catch (const std::invalid_argument& e) {
                res.status = 400;
                res.set_content(json({{"error", std::string(e.what())}}).dump(), "application/json");
                return;
            }
            // "required" / a named function: a grammar for exactly one call,
            // gated off inside the model's reasoning block.
            if (tool_req->choice == qinf::server::ToolChoice::Required ||
                tool_req->choice == qinf::server::ToolChoice::Named) {
                const auto g = fmt->grammar(tool_req->chat,
                                            tool_req->choice == qinf::server::ToolChoice::Named ? &tool_req->named : nullptr);
                inf_req->grammar = g.gbnf;
                if (!g.gate_closer.empty()) {
                    inf_req->grammar_gate_opener = g.gate_opener.empty() ? -1 : integration.special_token_id(g.gate_opener);
                    inf_req->grammar_gate_closer = integration.special_token_id(g.gate_closer);
                    inf_req->grammar_gate_start_inside = g.gate_start_inside;
                    if (inf_req->grammar_gate_closer < 0 || (!g.gate_opener.empty() && inf_req->grammar_gate_opener < 0)) {
                        res.status = 500;
                        res.set_content(json({{"error", "tool grammar gate '" + g.gate_opener + "' / '" + g.gate_closer +
                                               "': expected special tokens, actual: not in the vocabulary"}}).dump(),
                                        "application/json");
                        return;
                    }
                }
            }
            // The system turn carries the tools block: the part an agent re-sends
            // every turn, so it is the cacheable prefix (no-op unless
            // --prefix-cache is wired). A render with the tools undeclared
            // (tool_choice "none") may have no system turn: its first turn is
            // the prefix then.
            if (integration.text_prefix_cache_enabled()) {
                const std::string end = fmt->system_turn_end();
                const size_t at = inf_req->prompt.find(end);
                if (at == std::string::npos) {
                    res.status = 500;
                    res.set_content(json({{"error", std::string("tool render: expected a system turn closed by '") +
                                           end + "', actual: none (a tool_format bug)"}}).dump(), "application/json");
                    return;
                }
                inf_req->cacheable_prefix_text = inf_req->prompt.substr(0, at + end.size());
            }
        } else {
            const std::optional<bool> enable_thinking = extract_enable_thinking(body);
            inf_req->prompt = render_chat(body["messages"],
                                          integration.chat_template(),
                                          enable_thinking);
            reasoning_opened = integration.chat_template()->opens_reasoning(enable_thinking);
            // Mark a LEADING system message as the cacheable prefix (no-op unless
            // --prefix-cache is wired). Rendered with the SAME thinking flag so it
            // stays a byte-aligned token-prefix of the full render. Only a system
            // message that opens the conversation is a clean leading prefix.
            const auto& msgs = body["messages"];
            if (integration.text_prefix_cache_enabled() && !msgs.empty() &&
                msgs.front().value("role", "") == "system") {
                const std::string system_content = chat_content_to_text(
                    msgs.front().contains("content") ? msgs.front()["content"] : json());
                if (!system_content.empty())
                    inf_req->cacheable_prefix_text =
                        integration.render_system_prefix(system_content, enable_thinking);
            }
        }
        inf_req->skip_template = true;  // already fully <|im_start|>-rendered
        inf_req->max_tokens = body.value("max_tokens", 1024);
        // Conversation continuation handle (--conversational). 'new' starts a
        // conversation (server mints + returns a real id); a real id continues;
        // absent/empty stays stateless. The engine rejects it fail-loud unless
        // the server enabled the mode.
        inf_req->conversation_id = body.value("conversation_id", "");
        // Sampling controls: an absent (or null) field falls back to the GGUF's
        // recommended value, then the built-in (sampling_defaults.h). An
        // explicit temperature 0 is greedy. top_k/top_p/min_p are honored only
        // when temperature > 0. `seed` (OpenAI) makes a stochastic run
        // reproducible; omit for non-deterministic sampling.
        if (!apply_sampling(body, integration.sampling_defaults(), *inf_req, res)) return;
        inf_req->seed  = body.value("seed", static_cast<long long>(-1));
        // Optional GBNF grammar for constrained (structured) output. (A tool
        // request refuses a client grammar; its own was set above.)
        if (!tool_req) inf_req->grammar = body.value("grammar", "");

        // Stop sequences: OpenAI allows a single string or an array of strings.
        if (body.contains("stop")) {
            const auto& stop = body["stop"];
            if (stop.is_string()) {
                inf_req->stop.push_back(stop.get<std::string>());
            } else if (stop.is_array()) {
                for (const auto& s : stop) {
                    if (s.is_string()) inf_req->stop.push_back(s.get<std::string>());
                }
            } else {
                res.status = 400;
                res.set_content(json({{"error", "'stop' must be a string or array of strings"}}).dump(),
                                "application/json");
                return;
            }
        }

        // Gemma 4 emits <|tool_response> after a call and must stop there.
        if (tool_req)
            for (const std::string& stop : integration.tool_format()->extra_stops())
                inf_req->stop.push_back(stop);

        const std::string model_name = body.value("model", "qwen-local");
        const long created = static_cast<long>(std::time(nullptr));
        const bool stream = body.value("stream", false);

        // stream_options (docs/plan-streamed-tool-calls.md S4): include_usage
        // adds a final usage chunk; any other key is refused by name, not
        // ignored, and so is stream_options without stream (as OpenAI does).
        bool include_usage = false;
        if (body.contains("stream_options") && !body["stream_options"].is_null()) {
            const json& so = body["stream_options"];
            std::string why;
            if (!stream) {
                why = "'stream_options': expected absent unless stream is true, actual: present";
            } else if (!so.is_object()) {
                why = "'stream_options': expected an object, actual: " + std::string(so.type_name());
            } else {
                for (auto it = so.begin(); it != so.end() && why.empty(); ++it) {
                    if (it.key() != "include_usage")
                        why = "'stream_options." + it.key() +
                              "': expected absent (only include_usage is served), actual: present";
                    else if (!it.value().is_boolean())
                        why = "'stream_options.include_usage': expected a boolean, actual: " +
                              std::string(it.value().type_name());
                    else
                        include_usage = it.value().get<bool>();
                }
            }
            if (!why.empty()) {
                res.status = 400;
                res.set_content(json({{"error", why}}).dump(), "application/json");
                return;
            }
        }

        // --fast-compaction. A grammar (the client's, or a forced tool call's)
        // or a conversation handle keeps the request as it is.
        if (integration.fast_compaction() && !wants_image && inf_req->grammar.empty() &&
            inf_req->conversation_id.empty())
            mark_compaction(body, tool_req, *inf_req, reasoning_opened);

        if (!inference.submit(inf_req)) {
            res.status = 503;
            res.set_content(json({{"error", inf_req->error_message.empty()
                                                ? "Server overloaded, queue full"
                                                : inf_req->error_message}}).dump(),
                            "application/json");
            return;
        }

        if (stream) {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");

            // A streamed tool request (docs/plan-streamed-tool-calls.md):
            // reasoning and content stream live, calls go out whole once the
            // reply is parsed. The request outlives this handler (the provider
            // runs after it returns), so it is held by the lambda.
            std::shared_ptr<qinf::server::ToolRequest> stream_tools;
            if (tool_req) stream_tools = std::make_shared<qinf::server::ToolRequest>(*tool_req);
            const qinf::tools::ToolFormat* fmt = tool_req ? integration.tool_format() : nullptr;

            res.set_chunked_content_provider(
                "text/event-stream",
                [inf_req, &inference, model_name, created, reasoning_opened, include_usage,
                 stream_tools, fmt](size_t /*offset*/, httplib::DataSink& sink) {
                    // One stateful channel filter per stream (mirrors the CLI's
                    // per-turn instance): the <|channel> thought-channel span lives
                    // across tokens, so it must be fed token-by-token. Inert for
                    // non-Gemma-4 models.
                    ChannelFilter channel_filter;
                    // Qwen4: the reply starts inside its reasoning block, streamed
                    // as reasoning_content deltas up to "</think>".
                    ReasoningSplit split{reasoning_opened, {}};
                    std::string utf8_carry;
                    // A tool request instead splits by its format's own parse
                    // (raw text: the parser reads Gemma's channels itself).
                    std::unique_ptr<qinf::server::ToolStream> tool_stream;
                    if (stream_tools)
                        tool_stream = std::make_unique<qinf::server::ToolStream>(*fmt, stream_tools->chat);
                    const auto sse = [&](const json& delta, const json& finish) {
                        const json chunk = {
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", model_name},
                            {"choices", {{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}}}
                        };
                        return "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                    };
                    // A heartbeat goes out when nothing else has for a while:
                    // while queued, prefilling, or a tool call is held back.
                    qinf::server::StreamPulse pulse;
                    const auto send = [&](const std::string& s) {
                        if (s.empty()) return true;
                        if (sink.write(s.c_str(), s.size())) {
                            pulse.wrote();
                            return true;
                        }
                        inf_req->cancelled = true;
                        return false;
                    };
                    const auto pop = [&](std::chrono::milliseconds wait) {
                        return inf_req->token_queue->pop_for(wait);
                    };
                    const auto alive = [&] { return sink.is_writable(); };
                    const auto beat = [&] {
                        return send(qinf::server::chat_heartbeat(model_name, created));
                    };
                    const auto parts = [&](const std::string& reasoning, const std::string& content) {
                        std::string out;
                        if (!reasoning.empty()) out += sse({{"reasoning_content", reasoning}}, nullptr);
                        if (!content.empty()) out += sse({{"content", content}}, nullptr);
                        return out;
                    };

                    // First chunk announces the assistant role (OpenAI convention).
                    if (!send(sse({{"role", "assistant"}}, nullptr))) return false;

                    while (true) {
                        const std::optional<int> next =
                            pulse.next(pop, alive, beat, inf_req->cancelled);
                        if (!next) return false;   // the client left
                        const int token_id = *next;
                        if (token_id == qinf::TokenQueue::QUEUE_END) {
                            std::string payload;
                            if (!inf_req->error_message.empty()) {
                                // Fail-loud: surface the named rejection (e.g.
                                // oversized prompt) in the stream rather than
                                // ending empty — clients otherwise report
                                // "stream ended with empty response text".
                                json err = {{"error", {
                                    {"message", inf_req->error_message},
                                    {"type", inf_req->error_status == 503 ? "server_error"
                                                                          : "invalid_request_error"}
                                }}};
                                payload = "data: " + err.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\ndata: [DONE]\n\n";
                                sink.write(payload.c_str(), payload.size());
                                sink.done();
                                return false;
                            }
                            // The reply's size, not its text (it carries the client's content).
                            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                                      << " chars=" << inf_req->output_text.size() << std::endl;

                            json finish_reason = qinf::client_finish_reason(inf_req->finish_reason);
                            if (tool_stream) {
                                // The non-streamed 502 cases, as one error event
                                // (S3): no tool_calls delta for a failed reply.
                                qinf::server::StreamDelta rest;
                                qinf::tools::ParsedReply reply;
                                std::string why;
                                try {
                                    reply = tool_stream->finish(inf_req->output_text, rest);
                                } catch (const qinf::tools::ToolCallError& e) {
                                    why = e.what() + qinf::server::cut_reply_note(inf_req->finish_reason);
                                }
                                if (why.empty())
                                    why = qinf::server::tool_choice_violation(reply, *stream_tools,
                                                                              inf_req->finish_reason);
                                if (why.empty()) qinf::server::note_undeclared_calls(reply, *stream_tools);
                                if (!why.empty()) {
                                    json err = {{"error", {
                                        {"message", "tool call: " + why},
                                        {"type", "tool_call_error"},
                                        {"raw_output", inf_req->output_text},
                                        {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                                    }}};
                                    payload = "data: " + err.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\ndata: [DONE]\n\n";
                                    sink.write(payload.c_str(), payload.size());
                                    sink.done();
                                    return false;
                                }
                                payload += parts(rest.reasoning, rest.content);
                                for (size_t i = 0; i < reply.calls.size(); ++i) {
                                    json call = qinf::server::tool_call_json(reply.calls[i],
                                                                             qinf::server::new_tool_call_id());
                                    call["index"] = i;
                                    payload += sse({{"tool_calls", json::array({call})}}, nullptr);
                                }
                                if (!reply.calls.empty()) finish_reason = "tool_calls";
                            } else {
                                // Reasoning held back on a possible "</think>" prefix.
                                std::string rest;
                                split.finish(rest);
                                payload += parts(rest, "");
                            }

                            json tail = {
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", model_name},
                                {"choices", {{
                                    {"index", 0},
                                    {"delta", json::object()},
                                    {"finish_reason", finish_reason}
                                }}}
                            };
                            // Echo the conversation handle on the terminal
                            // chunk so a streaming client can continue.
                            if (!inf_req->conversation_id.empty())
                                tail["conversation_id"] = inf_req->conversation_id;
                            payload += "data: " + tail.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            if (include_usage) {
                                const json usage_chunk = {
                                    {"object", "chat.completion.chunk"},
                                    {"created", created},
                                    {"model", model_name},
                                    {"choices", json::array()},
                                    {"usage", {
                                        {"prompt_tokens", inf_req->prompt_tokens},
                                        {"completion_tokens", inf_req->completion_tokens},
                                        {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                                    }}
                                };
                                payload += "data: " + usage_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            }
                            payload += "data: [DONE]\n\n";
                            sink.write(payload.c_str(), payload.size());
                            sink.done();
                            return false;
                        }

                        if (tool_stream) {
                            const qinf::server::StreamDelta d =
                                tool_stream->feed(inference.decode_token(token_id));
                            if (!send(parts(d.reasoning, d.content))) return false;
                            continue;
                        }
                        // A character split across tokens waits for its last byte
                        // (see the completions stream above).
                        utf8_carry += inference.decode_token(token_id);
                        const size_t whole = utf8_carry.size() - qinf::server::utf8_incomplete_tail(utf8_carry);
                        if (whole == 0) continue;
                        std::string token_text = channel_filter.feed(utf8_carry.substr(0, whole));
                        utf8_carry.erase(0, whole);
                        if (token_text.empty()) continue;  // suppressed (thought / marker)
                        std::string reasoning_part, content_part;
                        split.feed(token_text, reasoning_part, content_part);
                        if (!send(parts(reasoning_part, content_part))) return false;
                    }
                    return true;
                },
                [inf_req](bool success) {
                    if (!success) inf_req->cancelled = true;
                }
            );
        } else {
            // Block until the inference thread signals completion.
            while (inf_req->token_queue->pop_blocking() != qinf::TokenQueue::QUEUE_END) {
                // tokens are folded into output_text on the inference thread
            }

            if (!inf_req->error_message.empty()) {
                res.status = inf_req->error_status ? inf_req->error_status : 413;  // Payload Too Large (fail-loud, named reason)
                res.set_content(json({{"error", inf_req->error_message}}).dump(), "application/json");
                return;
            }
            // The reply's size, not its text (it carries the client's content).
            std::cout << "[server-response] completion_tokens=" << inf_req->completion_tokens
                      << " chars=" << inf_req->output_text.size() << std::endl;

            const json usage = {
                {"prompt_tokens", inf_req->prompt_tokens},
                {"completion_tokens", inf_req->completion_tokens},
                {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
            };
            if (tool_req) {
                // The reply parsed back into calls. Output that does not parse as
                // the format, or a call that breaks its schema, is a 502 with the
                // raw text — never an answer (docs/plan-tool-calling.md §4).
                const auto bad_gateway = [&](const std::string& why) {
                    res.status = 502;
                    res.set_content(json({{"error", why},
                                          {"raw_output", inf_req->output_text},
                                          {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)},
                                          {"usage", usage}}).dump(), "application/json");
                };
                qinf::tools::ParsedReply reply;
                try {
                    reply = integration.tool_format()->parse(inf_req->output_text, tool_req->chat);
                } catch (const qinf::tools::ToolCallError& e) {
                    bad_gateway(std::string("tool call: ") + e.what() +
                                qinf::server::cut_reply_note(inf_req->finish_reason));
                    return;
                }
                const std::string violation =
                    qinf::server::tool_choice_violation(reply, *tool_req, inf_req->finish_reason);
                if (!violation.empty()) {
                    bad_gateway("tool call: " + violation);
                    return;
                }
                qinf::server::note_undeclared_calls(reply, *tool_req);
                json response = {
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", model_name},
                    {"choices", {{
                        {"index", 0},
                        {"message", qinf::server::tool_reply_message(reply, qinf::server::new_tool_call_id)},
                        {"finish_reason", reply.calls.empty()
                                              ? qinf::client_finish_reason(inf_req->finish_reason)
                                              : std::string("tool_calls")}
                    }}},
                    {"usage", usage}
                };
                res.set_content(response.dump(), "application/json");
                return;
            }

            json response = {
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_name},
                {"choices", {{
                    {"index", 0},
                    // Strip Gemma 4 channel framing once over the full assembled
                    // text (stateful; see normalize_output). Inert otherwise.
                    {"message", plain_message(inf_req->output_text, reasoning_opened)},
                    {"finish_reason", qinf::client_finish_reason(inf_req->finish_reason)}
                }}},
                {"usage", {
                    {"prompt_tokens", inf_req->prompt_tokens},
                    {"completion_tokens", inf_req->completion_tokens},
                    {"total_tokens", inf_req->prompt_tokens + inf_req->completion_tokens}
                }}
            };
            // Echo the conversation handle (minted on create) so the client can
            // continue; absent for stateless requests (--conversational off / no id).
            if (!inf_req->conversation_id.empty())
                response["conversation_id"] = inf_req->conversation_id;
            res.set_content(response.dump(), "application/json");
        }
    });

    // Conversation management (--conversational): clear one conversation or flush
    // all. The registry lives on the inference thread, so these marshal the op and
    // wait briefly for the result (fail-loud 503 if the engine is unresponsive).
    // Clearing is always safe: a continue against a cleared id fails loud (recover
    // → resend full history), never corruption.
    auto await_clear = [](std::future<int>& fut, httplib::Response& res,
                          const std::function<void(int)>& on_ok) {
        if (fut.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
            res.status = 503;
            res.set_content(json({{"error", "conversation clear timed out"}}).dump(),
                            "application/json");
            return;
        }
        on_ok(fut.get());
    };
    http.Delete(R"(/v1/conversations/([^/]+))",
                [&inference, await_clear](const httplib::Request& req, httplib::Response& res) {
        const std::string id = req.matches[1];
        auto fut = inference.clear_conversation(id);
        await_clear(fut, res, [&](int n) {
            if (n < 0) {
                res.status = 404;
                res.set_content(json({{"error", "unknown conversation_id '" + id + "'"}}).dump(),
                                "application/json");
            } else {
                res.set_content(json({{"deleted", id}, {"cleared", n}}).dump(),
                                "application/json");
            }
        });
    });
    http.Delete("/v1/conversations",
                [&inference, await_clear](const httplib::Request&, httplib::Response& res) {
        auto fut = inference.clear_all_conversations();
        await_clear(fut, res, [&](int n) {
            res.set_content(json({{"flushed", n}}).dump(), "application/json");
        });
    });

    // Models endpoint (for compatibility)
    http.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"object", "list"},
            {"data", {{
                {"id", "qwen-local"},
                {"object", "model"},
                {"owned_by", "local"}
            }}}
        };
        res.set_content(response.dump(), "application/json");
    });
}

// --embed: an embedding model's server. Only these routes exist; the generation
// routes are not registered (404), because the encoder has no generation path.
void setup_embedding_routes(httplib::Server& http, qinf::server::EmbeddingService& service) {
    http.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"status", "ok"},
            {"mode", "embedding"},
            {"requests_completed", service.requests_served()},
        };
        res.set_content(response.dump(), "application/json");
    });
    http.Post("/v1/embeddings", [&](const httplib::Request& req, httplib::Response& res) {
        const qinf::server::HttpReply reply = service.handle(req.body);
        res.status = reply.status;
        res.set_content(reply.body.dump(), "application/json");
    });
    http.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json response = {
            {"object", "list"},
            {"data", {{
                {"id", service.model_id()},
                {"object", "model"},
                {"owned_by", "local"}
            }}}
        };
        res.set_content(response.dump(), "application/json");
    });
}

// =============================================================================
// Main
// =============================================================================
// Fail-loud argument errors, same contract and same history as the CLI's
// (src/cli/main.cpp): name the parameter, then the expectation, then what was
// actually given.  The server's loop had no final else at all and takes no
// positional arguments, so EVERY unrecognized argument was silently dropped --
// a `--ctx 8192` typed as `--context 8192` started a 2048-token server without
// a word.
static void print_missing_value(const std::string& flag, const char* prog) {
    std::cerr << flag << ": expected a value, actual: end of arguments\n"
              << "Run '" << prog << " --help' for the list of options."
              << std::endl;
}

static void print_unknown_option(const std::string& arg, const char* prog) {
    std::cerr << "argument: expected a known flag, actual '" << arg << "'\n"
              << "Run '" << prog << " --help' for the list of options."
              << std::endl;
}

int main(int argc, char* argv[]) {
    // Quiet ggml's INFO/WARN chatter (e.g. the gallocr "cannot reallocate
    // multi buffer graph" / sched "reserving" lines emitted on every image
    // prefill); forward only errors. Same mechanism as the CLI (cli/main.cpp).
    ggml_log_set([](ggml_log_level level, const char* text, void* user_data) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
        (void)user_data;
    }, nullptr);

    // Parse arguments
    int port = 8080;
    std::string listen_on = qinf::server::kAllInterfaces;  // --host
    std::string model_path;
    std::string mmproj_path;  // optional Gemma vision projector GGUF
    std::string image_embed_cache_dir;   // V1: opt-in disk image-embed cache
    std::string image_prefix_cache_dir;  // V2: opt-in disk image-prefix KV cache
    std::string prefix_cache_dir;        // text: opt-in disk system-prefix KV cache
    bool chat_prefix_cache = false;      // text: opt-in warm per-slot KV reuse (chat)
    bool fast_compaction = false;        // --fast-compaction: answer a client's compaction request from the slot
    std::string conv_store_dir;          // --conv-store DIR: slot state on disk (off by default)
    long conv_store_max_gb = 20;         // --conv-store-max-gb N: its size cap
    bool conv_store_max_set = false;
    long conv_store_max_age_days = 3;    // --conv-store-max-age-days N: unused nodes older than this go
    bool conv_store_age_set = false;
    bool slot_fork = true;               // --no-slot-fork clears it: no copy of a decoding slot's prefix
    size_t slot_checkpoints = 8;         // --slot-checkpoints N: recurrent checkpoints kept per slot (1-2 = the legacy pair)
    bool slot_checkpoints_set = false;
    bool prefill_interleave = true;      // --no-prefill-interleave clears it: monolithic text prefill
    size_t prefill_decode_steps = 0;     // --prefill-decode-steps K: fixed decode steps after each prefill chunk (0 = by time share)
    bool prefill_decode_steps_set = false;
    bool conversational = false;         // text: opt-in warm conversational server (explicit handle)
    std::string token_log_path;          // --token-log: append token ids per completed request (off by default)
    std::string request_trace_path;      // --request-trace: append routing/timing per finished request, no content (off by default)
    bool repetition_guard = true;        // --no-repetition-guard clears it: end verbatim-loop generations early
    bool gguf_sampling = true;           // --no-gguf-sampling clears it: ignore the GGUF's general.sampling.* defaults
    bool flash_attn = false;             // opt-in: flash attention on prefill and decode
    bool persistent_graph = false;       // opt-in: reuse one batched decode graph across steps
    double expert_cache_gb = 0.0;        // --expert-cache-gb N: MoE experts on the SSD, N GB of GPU memory for them
    bool expert_cache_set = false;
    // --kv-type <f32|f16|q8_0|q4_0> (--kv-f16 is the kept alias). Quantized
    // types are flash-only; see state/kv_cache_simple.h.
    ggml_type kv_type = GGML_TYPE_F32;
    int max_ctx = 2048;  // per-slot context ceiling (KV cache size + fail-loud
                         // prompt guard). Raise for agent clients (e.g. Qwen
                         // Code) whose system prompt exceeds 2048 tokens.
    int max_slots = 10;  // concurrent slots. KV cache = ctx × slots × F32, so
                         // dropping to 1 frees ~10× context headroom — the right
                         // trade for one-request-at-a-time delegation.
    // Speculative decoding (--speculative [pld|mtp|suffix|dflash]). Off by default;
    // mirrors the CLI's spelling and defaults (cli/main.cpp / cli/cli_args.h).
    bool speculative = false;
    std::string speculative_mode = "pld";  // "pld" | "mtp" | "suffix" | "dflash"
    std::string draft_model_path;          // --draft-model: the DFlash2 drafter
    int pld_ngram_size = 3;
    int pld_max_draft = 5;
    // Default 1, not 2. Measured 2026-09-11 on Qwen3.6-35B-A3B-MTP
    // (docs/note-mtp-step-breakdown.md): depth is self-defeating on a
    // hybrid recipe. Acceptance falls 88%/69%/45% at K=1/2/4 while the
    // recurrent-state rollback (DeltaNet cannot rewind, so a partial
    // reject re-feeds the accepted prefix) fires on 28%/61%/95% of
    // rounds. Measured end-to-end: 28 / 23 / 18 tok/s.
    int mtp_max_draft = -1;                // -1 = the architecture's default (qwen4exp 2, else 1)
    std::string draft_sampling;            // --draft-sampling match|sampled; empty = not given
    // -1 / SIZE_MAX = not given: the draft source's own default.
    int suffix_max_match_len = -1;
    int suffix_min_match_len = -1;
    int suffix_max_draft = -1;
    size_t suffix_max_indexed_tokens = SIZE_MAX;
    std::string suffix_length;   // empty = not given (copy speculation: "value")
    bool multi_speculation = true;
    bool embed = false;      // --embed: serve /v1/embeddings for an embedding model
    bool slots_set = false;  // --slots given explicitly (refused with --embed)

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--port" || arg == "-p") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            port = std::stoi(argv[++i]);
        } else if (arg == "--host") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string host = argv[++i];
            listen_on = qinf::server::listen_address(host);
            if (listen_on.empty()) {
                std::cerr << "--host: expected an IPv4 address or localhost, actual: '" << host
                          << "'" << std::endl;
                return 1;
            }
        } else if (arg == "--model" || arg == "-m") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            model_path = argv[++i];
        } else if (arg == "--mmproj" || arg == "-j") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            mmproj_path = argv[++i];
        } else if (arg == "--ctx" || arg == "-c") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            max_ctx = std::stoi(argv[++i]);
        } else if (arg == "--slots" || arg == "-s") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            max_slots = std::stoi(argv[++i]);
            slots_set = true;
        } else if (arg == "--embed") {
            embed = true;
        } else if (arg == "--image-embed-cache") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            image_embed_cache_dir = argv[++i];
        } else if (arg == "--image-prefix-cache") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            image_prefix_cache_dir = argv[++i];
        } else if (arg == "--prefix-cache") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            prefix_cache_dir = argv[++i];
        } else if (arg == "--chat-prefix-cache") {
            chat_prefix_cache = true;
        } else if (arg == "--fast-compaction") {
            fast_compaction = true;
        } else if (arg == "--conv-store") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            conv_store_dir = argv[++i];
        } else if (arg == "--conv-store-max-gb") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string v = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || errno != 0 || n < 1 || n > 4096) {
                std::cerr << "--conv-store-max-gb: expected an integer in [1, 4096], actual '" << v
                          << "'" << std::endl;
                return 1;
            }
            conv_store_max_gb = n;
            conv_store_max_set = true;
        } else if (arg == "--conv-store-max-age-days") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string v = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || errno != 0 || n < 1 || n > 3650) {
                std::cerr << "--conv-store-max-age-days: expected an integer in [1, 3650], actual '" << v
                          << "'" << std::endl;
                return 1;
            }
            conv_store_max_age_days = n;
            conv_store_age_set = true;
        } else if (arg == "--no-slot-fork") {
            slot_fork = false;
        } else if (arg == "--prefill-decode-steps") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string v = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || errno != 0 || n < 1 ||
                n > static_cast<long>(qinf::InferenceServer::kMaxPrefillDecodeSteps)) {
                std::cerr << "--prefill-decode-steps: expected an integer in [1, "
                          << qinf::InferenceServer::kMaxPrefillDecodeSteps << "], actual '" << v << "'"
                          << std::endl;
                return 1;
            }
            prefill_decode_steps = static_cast<size_t>(n);
            prefill_decode_steps_set = true;
        } else if (arg == "--no-prefill-interleave") {
            prefill_interleave = false;
        } else if (arg == "--slot-checkpoints") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string v = argv[++i];
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || errno != 0 || n < 1 ||
                n > static_cast<long>(qinf::slot_ckpt::Policy::kMaxCap)) {
                std::cerr << "--slot-checkpoints: expected an integer in [1, "
                          << qinf::slot_ckpt::Policy::kMaxCap << "], actual '" << v << "'"
                          << std::endl;
                return 1;
            }
            slot_checkpoints = static_cast<size_t>(n);
            slot_checkpoints_set = true;
        } else if (arg == "--token-log") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            token_log_path = argv[++i];
        } else if (arg == "--request-trace") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            request_trace_path = argv[++i];
        } else if (arg == "--no-repetition-guard") {
            repetition_guard = false;
        } else if (arg == "--no-gguf-sampling") {
            gguf_sampling = false;
        } else if (arg == "--conversational") {
            conversational = true;
        } else if (arg == "--flash-attn") {
            flash_attn = true;
        } else if (arg == "--persistent-graph") {
            persistent_graph = true;
        } else if (arg == "--expert-cache-gb") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string v = argv[++i];
            try {
                size_t used = 0;
                expert_cache_gb = std::stod(v, &used);
                if (used != v.size() || !(expert_cache_gb > 0.0)) throw std::invalid_argument(v);
            } catch (const std::exception&) {
                std::cerr << "--expert-cache-gb: expected a number of GB > 0, actual '" << v << "'" << std::endl;
                return 1;
            }
            expert_cache_set = true;
        } else if (arg == "--kv-f16") {
            kv_type = GGML_TYPE_F16;   // alias, kept so existing invocations work
        } else if (arg == "--kv-type") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            const std::string want = argv[++i];
            if (kv_type_from_string(want, &kv_type) != KvTypeSupport::Ok) {
                std::cerr << "--kv-type: expected one of " << kv_type_choices()
                          << ", actual '" << want << "'" << std::endl;
                return 1;
            }
        } else if (arg == "--speculative") {
            speculative = true;
            // Optional mode argument, mirroring the CLI: bare --speculative
            // == pld (back-compat).
            if (i + 1 < argc && (std::string(argv[i + 1]) == "pld" ||
                                 std::string(argv[i + 1]) == "mtp" ||
                                 std::string(argv[i + 1]) == "suffix" ||
                                 std::string(argv[i + 1]) == "dflash")) {
                speculative_mode = argv[++i];
            }
        } else if (arg == "--draft-model") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            draft_model_path = argv[++i];
        } else if (arg == "--pld-ngram") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            pld_ngram_size = std::stoi(argv[++i]);
        } else if (arg == "--pld-max-draft") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            pld_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--draft-sampling") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            draft_sampling = argv[++i];
            if (draft_sampling != "match" && draft_sampling != "sampled") {
                std::cerr << "--draft-sampling: expected match or sampled, actual '" << draft_sampling << "'" << std::endl;
                return 1;
            }
        } else if (arg == "--mtp-max-draft") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            mtp_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--suffix-max-match") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            suffix_max_match_len = std::stoi(argv[++i]);
        } else if (arg == "--suffix-min-match") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            suffix_min_match_len = std::stoi(argv[++i]);
        } else if (arg == "--suffix-max-draft") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            suffix_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--suffix-max-indexed") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            suffix_max_indexed_tokens = (size_t)std::stoul(argv[++i]);
        } else if (arg == "--suffix-length") {
            if (i + 1 >= argc) { print_missing_value(arg, argv[0]); return 1; }
            suffix_length = argv[++i];
        } else if (arg == "--no-multi-speculation") {
            multi_speculation = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                      << "Options:\n"
                      << "  --port,   -p PORT  Port to listen on (default: 8080)\n"
                      << "  --host ADDR        IPv4 address to listen on (default: 0.0.0.0, every network this machine is on; 127.0.0.1 or localhost: this machine only). There is no authentication\n"
                      << "  --model,  -m PATH  Path to model file\n"
                      << "  --mmproj, -j PATH  Vision projector GGUF (Gemma 3 / "
                         "Gemma 4 / Qwen 3.5-family); enables image input on "
                         "/v1/chat/completions\n"
                      << "  --ctx,    -c N     Per-slot context ceiling in tokens "
                         "(default: 2048)\n"
                      << "  --slots,  -s N     Concurrent slots, 1..10 (default: 10). "
                         "Fewer slots = more context headroom.\n"
                      << "  --image-embed-cache DIR   Opt-in disk cache: encode each "
                         "image once per node (V1, ViT skip)\n"
                      << "  --image-prefix-cache DIR  Opt-in disk cache: skip ViT + "
                         "image-position prefill for a recurring (context,image) (V2). "
                         "Refused on an M-RoPE recipe (Qwen 3.5-family): it places "
                         "the question by KV rows, not M-RoPE positions\n"
                      << "  --prefix-cache DIR        Opt-in disk cache: skip the "
                         "prefill of a recurring system prompt (text path)\n"
                      << "  --kv-f16                  Opt-in: store the attention KV "
                         "cache as F16 instead of F32 (halves KV memory). Token-stable, "
                         "not byte-identical; recurrent state stays F32\n"
                      << "  --chat-prefix-cache       Opt-in: retain each slot's KV "
                         "and prefill only the new turn of a growing conversation "
                         "(transparent, token-identical; text path)\n"
                      << "  --fast-compaction         With --chat-prefix-cache (qwen4exp): "
                         "answer Qwen Code's compaction requests without a think block, and from "
                         "the slot that holds the conversation when it can be told apart\n"
                      << "  --conv-store DIR          With --chat-prefix-cache (qwen4exp): "
                         "keep slot state on disk and restore an evicted or finished "
                         "conversation instead of prefilling it again. Off by default\n"
                      << "  --conv-store-max-gb N     Size cap of --conv-store, least "
                         "recently used out first (default: 20)\n"
                      << "  --conv-store-max-age-days N  A node not used for N days is "
                         "removed with its descendants (default: 3)\n"
                      << "  --no-slot-fork            With --chat-prefix-cache: do not "
                         "copy a still-decoding slot's prefix into a free slot for "
                         "a request that forks its conversation (it is then "
                         "prefilled cold). Default: copy\n"
                      << "  --no-prefill-interleave   Prefill a text prompt in one piece, holding every "
                         "other slot's decode for its whole length. Default: prefill in chunks of "
                         "<= 2048 tokens, batched decode steps for the other slots between "
                         "chunks, concurrent prefills taking turns (same numerics; image prefill, "
                         "conversations and --speculative stay in one piece)\n"
                      << "  --prefill-decode-steps K  While a prefill is in flight: exactly "
                         "K batched decode steps after each prefill chunk (1-64; none when "
                         "nothing decodes). Default: decode steps run until decode has had "
                         "a quarter of the time since the chunk started\n"
                      << "  --slot-checkpoints N      With --chat-prefix-cache: recurrent-"
                         "state checkpoints kept per slot on a hybrid model "
                         "(Qwen 3.5/3.6/4), 1-64. Default 8: the end of the system "
                         "prompt, one every 16384 tokens, the prompt ends and reuse "
                         "boundaries. 1 or 2 = the previous behaviour (the last "
                         "prompt end and the reuse boundary). Each costs one "
                         "recurrent state of host RAM (~63 MB on Qwen4)\n"
                      << "  --request-trace PATH      Opt-in: append one JSON line per "
                         "finished request -- how its prompt was served, queue/prefill/"
                         "total time, prefix hashes. No text, no token ids\n"
                      << "  --no-repetition-guard     Turn off the runaway guard. By "
                         "default a generation whose last tokens are one block "
                         "(<=512 tokens) repeated >=8 times over >=2048 tokens ends "
                         "early with finish_reason \"length\" (logged and traced as "
                         "\"repetition\") instead of running to max_tokens\n"
                      << "  --no-gguf-sampling        Ignore the model's recommended "
                         "sampling (GGUF general.sampling.temp/top_k/top_p/min_p). "
                         "By default a request that leaves a field out gets the "
                         "GGUF's value, then the built-in; with this flag an absent "
                         "temperature is greedy and min_p is off\n"
                      << "  --conversational          Opt-in: warm conversational "
                         "server. A conversation_id ('new' to start) retains KV "
                         "across turns and appends only the new turn (chat.cpp-grade; "
                         "warm != cold). Excludes --chat-prefix-cache; text path\n"
                      << "  --flash-attn              Opt-in: flash attention "
                         "(one fused kernel per attention layer) on prefill and "
                         "decode. Token-stable, not byte-identical. Every recipe.\n"
                      << "  --persistent-graph        Opt-in: reuse one batched decode graph "
                         "across steps (rebuilt when the slot set or its shape changes, "
                         "and after any prefill chunk). Qwen4: exact width, bit-identical "
                         "to the default; Qwen3.5/3.6 + Gemma3: n_kv bucketed, token-"
                         "stable. Costs one extra decode compute buffer on the GPU\n"
                      << "  --expert-cache-gb N       Opt-in: MoE models bigger than RAM. The experts stay on the SSD; "
                         "N GB (2^30 bytes) of GPU memory hold a per-layer expert cache and two whole-layer "
                         "buffers (all slots share it). Same logits as resident, bit for bit; slower the less "
                         "is cached. The whole process is held to 65% of RAM (checked before the load and "
                         "after the reservations). Metal, MoE models only; refused with --speculative mtp/"
                         "dflash, --draft-model, --mmproj, --embed\n"
                      << "  --speculative [pld|mtp|suffix|dflash]  Opt-in: speculative "
                         "decoding; bare/pld = Prompt Lookup, mtp = trained "
                         "NextN head (MTP GGUFs only; qwen4exp: copy first, else the head), suffix = session-scoped "
                         "adaptive-length lookup (qwen4exp: suffix only, run as copy speculation: "
                         "one pass per step, exact at any temperature). Engages only when exactly one "
                         "slot is active (falls back to batched decode otherwise, "
                         "logged once) and never on a slot running a per-request "
                         "grammar. Token-stable, not byte-identical. dflash (qwen4exp): suffix "
                         "plus a drafter model for the steps copying has nothing for; needs "
                         "--draft-model.\n"
                      << "  --draft-model PATH        DFlash2 drafter GGUF for --speculative dflash "
                         "(must carry dflash.target_feature_tap)\n"
                      << "  --pld-ngram N             PLD n-gram match size "
                         "(default: 3)\n"
                      << "  --pld-max-draft K         PLD max draft tokens "
                         "(default: 5)\n"
                      << "  --mtp-max-draft K         MTP head draft depth per "
                         "step (default: 1; qwen4exp: 2, from the gate's tuning)\n"
                      << "  --draft-sampling match|sampled  Guesses of --speculative dflash (any model "
                         "that takes it) or mtp (qwen4exp): match (default) = the drafter's best, kept "
                         "when the sampler draws it; sampled = drawn from its spread, kept with "
                         "probability min(1, p/q). Same output distribution; a seed gives other text\n"
                      << "  --suffix-max-match N      Suffix: longest n-gram "
                         "tried first (default: 12)\n"
                      << "  --suffix-min-match N      Suffix: shortest n-gram "
                         "tried (default: 2)\n"
                      << "  --suffix-max-draft K      Suffix: draft width B "
                         "(default: 4; qwen4exp: 15)\n"
                      << "  --suffix-max-indexed N    Suffix: cap on indexed "
                         "session tokens (default: 8192)\n"
                      << "  --suffix-length value|tau qwen4exp copy drafting: draft length "
                         "by expected value per region (default) or the earlier probability "
                         "cut\n"
                      << "  --no-multi-speculation    qwen4exp copy drafting on a sole decoding "
                         "slot only; by default 2-3 decoding slots are verified in one pass\n"
                      << "  --embed                   Serve an embedding model "
                         "(e.g. EmbeddingGemma-2): POST /v1/embeddings (OpenAI shape, "
                         "float or base64), GET /health, GET /v1/models only. --ctx "
                         "bounds one input in tokens; --flash-attn applies; "
                         "--mmproj (a gemma4v image tower) adds image_url items; "
                         "generation flags are refused\n"
                      << "  --help,   -h       Show this help\n";
            return 0;
        } else {
            // No final else existed here; the server accepts no positional
            // arguments, so anything reaching this point is a typo or a flag
            // this build does not have.  Reject it before the model load.
            print_unknown_option(arg, argv[0]);
            return 1;
        }
    }

    // A quantized KV cache is readable ONLY by the flash attention kernel. The
    // materialized path transposes V (ggml_permute + ggml_cont), which moves the
    // block dimension of a quantized type out of position; Metal's CPY/CONT has
    // no quantized source case, so that node would take ggml's SILENT CPU
    // fallback (architecture.md section 3) rather than fail. Refuse before load —
    // making the operator wait out a multi-GB load to be told their flags
    // conflict is the kind of late failure the fail-loud contract prevents.
    if (kv_type_is_quantized(kv_type) && !flash_attn) {
        std::cerr << kv_type_requires_flash_refusal(kv_type) << std::endl;
        return 1;
    }

    // --embed: refuse every generation-only flag before the load — the
    // embedding server would silently ignore it.
    if (embed) {
        struct Conflict { bool set; const char* flag; };
        const Conflict conflicts[] = {
            {!image_embed_cache_dir.empty(),  "--image-embed-cache"},
            {!image_prefix_cache_dir.empty(), "--image-prefix-cache"},
            {!prefix_cache_dir.empty(),       "--prefix-cache"},
            {chat_prefix_cache,               "--chat-prefix-cache"},
            {fast_compaction,                 "--fast-compaction"},
            {!conv_store_dir.empty(),         "--conv-store"},
            {conversational,                  "--conversational"},
            {!token_log_path.empty(),         "--token-log"},
            {!request_trace_path.empty(),     "--request-trace"},
            {!repetition_guard,               "--no-repetition-guard"},
            {!gguf_sampling,                  "--no-gguf-sampling"},
            {!slot_fork,                      "--no-slot-fork"},
            {slot_checkpoints_set,            "--slot-checkpoints"},
            {!prefill_interleave,             "--no-prefill-interleave"},
            {prefill_decode_steps_set,        "--prefill-decode-steps"},
            {speculative,                     "--speculative"},
            {!draft_model_path.empty(),       "--draft-model"},
            {kv_type != GGML_TYPE_F32,        "--kv-type / --kv-f16"},
            {slots_set,                       "--slots"},
            {persistent_graph,                "--persistent-graph"},
            {expert_cache_set,                "--expert-cache-gb"},
        };
        for (const Conflict& c : conflicts)
            if (c.set) {
                std::cerr << "--embed: expected no " << c.flag
                          << " (the embedding server has no generation path), actual: "
                          << c.flag << " given" << std::endl;
                return 1;
            }
    }

    if (!conv_store_dir.empty() && !chat_prefix_cache) {
        std::cerr << "--conv-store: expected --chat-prefix-cache (the store restores slots of that "
                     "cache), actual: not given" << std::endl;
        return 1;
    }
    if (fast_compaction && !chat_prefix_cache) {
        std::cerr << "--fast-compaction: expected --chat-prefix-cache (it answers from that cache's "
                     "slots), actual: not given" << std::endl;
        return 1;
    }
    if (conv_store_max_set && conv_store_dir.empty()) {
        std::cerr << "--conv-store-max-gb: expected --conv-store, actual: not given" << std::endl;
        return 1;
    }
    if (conv_store_age_set && conv_store_dir.empty()) {
        std::cerr << "--conv-store-max-age-days: expected --conv-store, actual: not given" << std::endl;
        return 1;
    }

    const bool dflash = speculative && speculative_mode == "dflash";
    if (!draft_sampling.empty() && !(speculative && (dflash || speculative_mode == "mtp"))) {
        std::cerr << "--draft-sampling: expected --speculative dflash or mtp, actual "
                  << (speculative ? "--speculative " + speculative_mode : std::string("no --speculative"))
                  << std::endl;
        return 1;
    }
    if (dflash && draft_model_path.empty()) {
        std::cerr << "--speculative dflash: expected --draft-model, actual: not given" << std::endl;
        return 1;
    }
    if (!draft_model_path.empty() && !dflash) {
        std::cerr << "--draft-model: expected --speculative dflash, actual: "
                  << (speculative ? "--speculative " + speculative_mode : std::string("no --speculative"))
                  << std::endl;
        return 1;
    }
    if (dflash && suffix_length == "tau") {
        std::cerr << "--suffix-length: expected 'value' with --speculative dflash (it chooses between copy "
                     "and the drafter by value), actual 'tau'" << std::endl;
        return 1;
    }

    // Checked before the load: a bad trace path fails in a second, not after it.
    if (!request_trace_path.empty()) {
        std::ofstream probe(request_trace_path, std::ios::app);
        if (!probe) {
            std::cerr << "Fatal error: --request-trace: expected an appendable file, "
                         "actual '" << request_trace_path << "' cannot be opened"
                      << std::endl;
            return 1;
        }
        std::cout << "Request trace ON (--request-trace " << request_trace_path
                  << "): one JSON line per finished request, counts and prefix "
                     "hashes only." << std::endl;
    }

    // Setup signal handling
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (embed) {
        try {
            // --mmproj with --embed loads an embedding model's image tower
            // (gemma4v): /v1/embeddings then also takes image_url items.
            httplib::Server http;  // bound before the load, as in the main path
            if (!bind_or_report(http, listen_on, port)) return 1;
            qinf::server::EmbeddingService service(model_path, static_cast<uint32_t>(max_ctx),
                                                   flash_attn, mmproj_path);
            setup_embedding_routes(http, service);
            std::thread shutdown_thread([&http]() {
                while (!g_shutdown_requested)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                std::cout << "\nShutdown requested (signal "
                          << static_cast<int>(g_shutdown_signal) << "), stopping server..."
                          << std::endl;
                http.stop();
            });
            std::cout << "Embedding server (" << service.model_id() << ", dim "
                      << service.dim() << ", up to " << service.max_tokens()
                      << " tokens per input"
                      << (service.serves_images() ? ", images: yes (image_url items)" : ", text only")
                      << ") on http://" << listen_on << ":" << port << std::endl;
            std::cout << "Endpoints:\n  GET  /health\n  POST /v1/embeddings\n  GET  /v1/models"
                      << std::endl;
            http.listen_after_bind();
            g_shutdown_requested = true;
            if (shutdown_thread.joinable()) shutdown_thread.join();
            std::cout << "Server stopped" << std::endl;
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Fatal error: " << e.what() << std::endl;
            return 1;
        }
    }

    try {
        // Bound first, so a busy port fails before a long model load. Declared
        // before the inference server, so it outlives every route it serves.
        httplib::Server http;
        if (!bind_or_report(http, listen_on, port)) return 1;

        // --expert-cache-gb: the refusals that depend on the other flags (the model's own are
        // decided inside, between its metadata and its weights).
        qinf::engine::ExpertStreamingRequest expert_request;
        if (expert_cache_set) {
            expert_request.gb = expert_cache_gb;
            expert_request.flags.speculative = speculative;
            expert_request.flags.speculative_mode = speculative_mode;
            expert_request.flags.draft_model = !draft_model_path.empty();
            expert_request.flags.images = !mmproj_path.empty();
            expert_request.flags.drafters_supported = true;   // DFlash2 and the qwen4exp MTP head (stage 5b)
            // The server has no --mmap-weights flag: the mapped buffer is never asked for.
        }

        // Initialize model integration
        QweniumServerIntegration integration(model_path, max_ctx, max_slots, mmproj_path,
                                          image_embed_cache_dir, image_prefix_cache_dir,
                                          prefix_cache_dir, kv_type, gguf_sampling,
                                          draft_model_path,
                                          speculative && speculative_mode == "mtp",
                                          expert_cache_set ? &expert_request : nullptr);
        if (flash_attn && !integration.enable_flash_attn()) return 1;
        if (persistent_graph && !integration.enable_persistent_graph()) return 1;
        integration.set_multi_speculation(multi_speculation);
        if (fast_compaction && !integration.enable_fast_compaction()) return 1;
        if (!conv_store_dir.empty() &&
            !integration.enable_conv_store(conv_store_dir, static_cast<uint64_t>(conv_store_max_gb) << 30,
                                         static_cast<uint32_t>(conv_store_max_age_days)))
            return 1;
        if (!multi_speculation && !(speculative && (speculative_mode == "suffix" || dflash ||
                                                    (speculative_mode == "mtp" && integration.head_enabled())))) {
            std::cerr << "--no-multi-speculation: expected --speculative suffix, dflash or mtp (qwen4exp), actual "
                      << (speculative ? "--speculative " + speculative_mode : std::string("no --speculative"))
                      << std::endl;
            return 1;
        }
        if (speculative && !integration.enable_speculative(
                speculative_mode, pld_ngram_size, pld_max_draft,
                suffix_max_match_len, suffix_min_match_len, suffix_max_draft,
                suffix_max_indexed_tokens, mtp_max_draft, suffix_length, draft_sampling))
            return 1;
        // Everything the server allocates at start exists now: the real total against the cap.
        if (!integration.check_expert_streaming()) return 1;

        // Create inference server
        qinf::InferenceServer::Config config;
        config.max_slots = integration.max_slots();
        config.max_queue_depth = 100;
        config.max_context = integration.max_ctx_per_slot();  // fail-loud guard on prompt size
        config.request_timeout = std::chrono::seconds(300);
        config.chat_prefix_cache = chat_prefix_cache;  // opt-in warm per-slot KV reuse
        config.slot_fork = slot_fork;                  // on unless --no-slot-fork
        config.slot_checkpoints = slot_checkpoints;    // --slot-checkpoints (default 8)
        config.prefill_interleave = prefill_interleave;  // on unless --no-prefill-interleave
        config.prefill_decode_steps = prefill_decode_steps;  // --prefill-decode-steps (0 = time share)
        if (!prefill_interleave)
            std::cout << "Prefill interleave OFF (--no-prefill-interleave): a text prefill "
                         "holds every other slot's decode until it ends." << std::endl;
        else if (speculative && !integration.copy_speculation())
            std::cout << "Prefill interleave OFF: --speculative drives its own engine calls; "
                         "text prefill stays in one piece (image prefill, --conversational and "
                         "the system-prefix disk cache always do)." << std::endl;
        else
            std::cout << "Prefill interleave ON: chunks of <= " << ForwardPassBase::kPrefillChunk
                      << " tokens, shortest remaining prompt first, "
                      << (prefill_decode_steps
                              ? std::to_string(prefill_decode_steps) + " decode step(s) after each chunk"
                              : std::string("decode steps after each chunk for a quarter of the time"))
                      << " (--prefill-decode-steps; image prefill, "
                         "--conversational and the system-prefix disk cache stay in one piece)."
                      << std::endl;
        config.token_log_path = token_log_path;        // opt-in token-id request log
        config.request_trace_path = request_trace_path; // opt-in routing/timing trace
        config.trace_drafter = integration.drafter_enabled();
        config.repetition_guard = repetition_guard;     // on by default; --no-repetition-guard
        if (!repetition_guard)
            std::cout << "Runaway guard OFF (--no-repetition-guard): a looping "
                         "generation runs to max_tokens or the request timeout."
                      << std::endl;
        if (!token_log_path.empty())
            std::cout << "Token log ON (--token-log " << token_log_path
                      << "): one JSON object per completed request. Token IDS are "
                         "reversible to prompt text -- treat this file as sensitive."
                      << std::endl;
        if (chat_prefix_cache) {
            std::cout << "Text: chat prefix cache ON (--chat-prefix-cache): warm "
                         "per-slot KV reuse for growing conversations"
                      << (slot_fork ? "; slot fork ON" : "; slot fork OFF (--no-slot-fork)")
                      << std::endl;
            // The host-RAM budget of the checkpoint set: every slot can hold up
            // to N states of one checkpoint's size (a KV-only recipe holds none).
            const size_t cp_bytes = integration.recurrent_checkpoint_bytes();
            const bool legacy = slot_checkpoints < qinf::slot_ckpt::Policy::kMinSetCap;
            const size_t per_slot = integration.kv_only_recipe() ? 0 : slot_checkpoints;
            std::cout << "Recurrent checkpoint: " << cp_bytes << " bytes ("
                      << (cp_bytes / (1024.0 * 1024.0)) << " MiB) per checkpoint; "
                      << "--slot-checkpoints " << slot_checkpoints
                      << (legacy ? " (the last prompt end + the reuse boundary)"
                                 : " (system end, every 16384 tokens, prompt ends, reuse boundaries)")
                      << ": up to " << per_slot << " per slot x " << integration.max_slots()
                      << " slots = "
                      << (static_cast<double>(cp_bytes) * static_cast<double>(per_slot) *
                          integration.max_slots() / (1024.0 * 1024.0))
                      << " MiB host RAM" << std::endl;
        } else if (slot_checkpoints_set) {
            std::cerr << "Note: --slot-checkpoints has no effect without --chat-prefix-cache"
                      << std::endl;
        }
        // Warm conversational server (--conversational). Excludes
        // --chat-prefix-cache: both manage warm prefix KV and would race over the
        // same slots — pick one (the doc's consolidation-watch).
        if (conversational && chat_prefix_cache) {
            std::cerr << "Fatal error: --conversational and --chat-prefix-cache are "
                         "mutually exclusive (both manage warm prefix KV; pick one)"
                      << std::endl;
            return 1;
        }
        config.conversational = conversational;
        if (conversational)
            std::cout << "Text: conversational server ON (--conversational): explicit "
                         "conversation_id continuation, chat.cpp-grade reasoning "
                         "retention (warm != cold)" << std::endl;

        qinf::InferenceServer inference(config);
        integration.configure_server(inference);

        // Start inference thread
        std::thread inference_thread([&inference]() {
            inference.run();
        });

        // Setup HTTP server
        setup_routes(http, inference, integration);

        // Shutdown handler thread
        std::thread shutdown_thread([&http, &inference]() {
            while (!g_shutdown_requested) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::cout << "\nShutdown requested (signal "
                      << static_cast<int>(g_shutdown_signal) << "), stopping server..."
                      << std::endl;
            inference.stop();
            http.stop();
        });

        std::cout << "Server starting on http://" << listen_on << ":" << port << std::endl;
        std::cout << "Endpoints:" << std::endl;
        std::cout << "  GET  /health" << std::endl;
        std::cout << "  POST /v1/completions       (text-only)" << std::endl;
        std::cout << "  POST /v1/chat/completions"
                  << (integration.vision_enabled()
                          ? "  (text + image_url image input)"
                          : "  (text-only; start with --mmproj for images)")
                  << std::endl;
        std::cout << "  GET  /v1/models" << std::endl;
        std::cout << "Press Ctrl+C to stop" << std::endl;

        http.listen_after_bind();

        // Cleanup. Release the watcher too: listen can also end without a signal.
        g_shutdown_requested = true;
        inference.stop();
        if (inference_thread.joinable()) {
            inference_thread.join();
        }
        if (shutdown_thread.joinable()) {
            shutdown_thread.join();
        }

        std::cout << "Server stopped" << std::endl;
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }
}