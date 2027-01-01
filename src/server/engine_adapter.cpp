// engine_adapter.cpp — QweniumServerIntegration: load, the engine callbacks
// (prefill, decode, checkpoints, conversation store).

#include "engine_adapter.h"

// Helper to clean up token artifacts
static std::string normalize_output(const std::string& output) {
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

QweniumServerIntegration::QweniumServerIntegration(const std::string& model_path, int max_ctx_per_slot,
                      int max_slots,
                      const std::string& mmproj_path,
                      const std::string& image_embed_cache_dir,
                      const std::string& image_prefix_cache_dir,
                      const std::string& prefix_cache_dir,
                      ggml_type kv_type,
                      bool gguf_sampling,
                      const std::string& draft_model_path,
                      bool want_mtp_head,
                      qinf::engine::ExpertStreamingRequest* expert_streaming,
                      const std::string& short_list_path,
                      bool mmap_weights)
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

    model_.set_load_mtp_head(want_mtp_head);   // before the estimate below, which counts the weights

    // --expert-cache-gb: every refusal, with the numbers, before any weights load.
    if (expert_streaming) {
        expert_streaming->ctx_per_slot = static_cast<uint32_t>(max_ctx_per_slot_);
        expert_streaming->slots = static_cast<uint32_t>(max_slots_);
        const ggml_type stored_kv = stored_kv_type(model_.get_metadata().architecture, kv_type_);
        expert_streaming->kv_type = stored_kv;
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
            const uint64_t elem = ggml_type_size(stored_kv) / ggml_blck_size(stored_kv);   // blck 1 for F32/F16
            // The head's indexer cache is one F16 key a row; the residual ring is F32.
            expert_streaming->drafter_bytes += static_cast<uint64_t>(max_slots_) *
                (n_ctx * 2 * kvd * elem + n_ctx * idx_dim * 2 + uint64_t(kMtpRingRows) * hc * md.embedding_length * 4);
        }
        if (const std::string refusal = qinf::engine::expert_streaming_prepare(model_, *expert_streaming);
            !refusal.empty())
            throw std::runtime_error(refusal);
    }

    model_.set_mmap_weights(mmap_weights);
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
    // TokenTrie of every slot with a grammar. ~vocab_size strings; both built a single time.
    // DECODED text, as GrammarVocab requires ("vocab[i] is the decoded
    // string of token i") and the CLI chat path already does: the raw
    // GGUF strings spell a space "Ġ" / "▁" and a newline "Ċ", so until
    // 2026-10-27 a server grammar with a space or newline in a literal
    // could never match an ordinary token (the tool-call grammars of
    // docs/plan-tool-calling.md P4 are full of both).
    {
        const size_t n = tokenizer_->get_vocabulary().size();
        std::vector<std::string> words;
        words.reserve(n);
        for (size_t i = 0; i < n; ++i) words.push_back(tokenizer_->decode(static_cast<int32_t>(i)));
        auto trie = std::make_shared<qinf::TokenTrie>();
        trie->build(words);
        vocab_ = std::make_shared<const std::vector<std::string>>(std::move(words));
        token_trie_ = std::move(trie);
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
        const std::string opener = tool_format_->vocabulary_marker();
        const int32_t opener_id = tokenizer_->get_special_token_id(opener);
        const auto& vocab = model_.get_metadata().id_to_token;
        if (opener_id < 0 || static_cast<size_t>(opener_id) >= vocab.size() || vocab[opener_id] != opener)
            throw std::runtime_error(
                "QweniumServerIntegration: tool format " + std::string(qinf::tools::to_string(tool_format_->dialect())) +
                " marker '" + opener + "': expected one special token, actual: not in the vocabulary");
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

    // Before anything reserves the kept check graphs or the drafter's passes: both have the list's head.
    if (!short_list_path.empty()) load_short_list(short_list_path);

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

bool QweniumServerIntegration::check_expert_streaming() {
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
    totals.kv_type = stored_kv_type(model_.get_metadata().architecture, kv_type_);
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

void QweniumServerIntegration::apply_expert_fill_rule() {
    qinf::engine::ExpertStore* store = model_.expert_store();
    if (!store) return;
    const bool others_busy = active_slots_ && active_slots_->load() > 1;
    store->set_fill_from_passes(!others_busy);
}

void QweniumServerIntegration::log_expert_stats() {
    std::lock_guard<std::mutex> lock(model_mutex_);
    std::string line;
    const std::string bad = qinf::engine::expert_streaming_report(model_, &line);
    if (!line.empty()) std::cout << line << std::endl;
    if (!bad.empty()) std::cerr << bad << std::endl;
}

bool QweniumServerIntegration::enable_fast_compaction() {
    const auto& md = model_.get_metadata();
    const qinf::compaction::Format* format = md.architecture == "qwen4exp"       ? &qinf::compaction::kChatMl
                                             : md.architecture == "muse-glimmer" ? &qinf::compaction::kAtem
                                                                                 : nullptr;
    if (!format) {
        std::cerr << "--fast-compaction: expected a model whose compaction replies were measured "
                     "(qwen4exp, muse-glimmer), actual: " << md.architecture << std::endl;
        return false;
    }
    turn_start_id_ = special_token_id(std::string(format->turn_start));
    if (turn_start_id_ < 0) {
        std::cerr << "--fast-compaction: expected '" << format->turn_start << "' as a special token, actual: not in "
                     "the vocabulary" << std::endl;
        return false;
    }
    compaction_format_ = format;
    std::cout << "Fast compaction ON (--fast-compaction): Qwen Code's compaction requests are "
                 "answered from the slot that holds the conversation, without thinking first "
                 "(--request-trace route compaction-shared: a session's first, compaction-warm: a later one)."
              << std::endl;
    return true;
}

bool QweniumServerIntegration::enable_conv_store(const std::string& dir, uint64_t max_bytes, uint32_t max_age_days) {
    const auto& md = model_.get_metadata();
    if (!forward_pass_->supports_conversation_store()) {
        std::cerr << "--conv-store: expected a model whose restore from disk is gated (qwen4exp, "
                     "muse-glimmer), actual " << md.architecture << std::endl;
        return false;
    }
    qinf::session::ConvStore::Options opt;
    opt.dir = dir;
    opt.max_bytes = max_bytes;
    opt.max_age_days = max_age_days;
    opt.identity = qinf::snapshot::make_snapshot_header(md, forward_pass_->snapshot_kv_caches());
    opt.identity.build_path_tag = qinf::snapshot::combined_path_tag(forward_pass_->row_stores());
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

bool QweniumServerIntegration::set_reasoning_effort(const std::string& effort) {
    if (!tool_format_ || !tool_format_->plain_chats()) {
        std::cerr << "--reasoning-effort: expected a model that takes a thinking level in every chat "
                     "(muse-glimmer), actual " << model_.get_metadata().architecture << std::endl;
        return false;
    }
    reasoning_effort_ = effort;
    std::cout << "Thinking level of a request that names none: " << effort << " (--reasoning-effort)" << std::endl;
    return true;
}

QweniumServerIntegration::~QweniumServerIntegration() {
    log_persistent_graph_stats();
    log_expert_stats();
    if (mtp_sched_) ggml_backend_sched_free(mtp_sched_);
}

bool QweniumServerIntegration::enable_flash_attn() {
    if (!forward_pass_->supports_flash_attn()) {
        std::cerr << "--flash-attn: architecture '"
                  << model_.get_metadata().architecture
                  << "' does not support flash attention "
                  << "(supported: qwen2/qwen3/qwen35/qwen36/gemma3/gemma4)" << std::endl;
        return false;
    }
    forward_pass_->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
    std::cout << "Flash attention ON (--flash-attn): prefill and decode, one "
                 "fused kernel per attention layer. Token-stable, NOT "
                 "byte-identical; attention receipts unavailable."
              << std::endl;
    return true;
}

bool QweniumServerIntegration::enable_persistent_graph(bool requested) {
    if (!forward_pass_->supports_persistent_decode()) {
        std::cerr << (requested ? "--persistent-graph" : "persistent decode graph (default on qwen4exp)")
                  << ": architecture '"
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
    std::cout << "Persistent decode graph ON ("
              << (requested ? "--persistent-graph" : "default on qwen4exp; --no-persistent-graph turns it off")
              << "): one batched decode graph "
                 "reused while the slot set and its shape key hold; rebuilt after any prefill "
                 "chunk or feed_tokens."
              << (forward_pass_->decode_kv_bucket() != 0 &&
                  model_.get_metadata().architecture != "qwen4exp"
                      ? " n_kv padded to a bucket: token-stable, NOT byte-identical."
                      : " Exact width: bit-identical to the per-step rebuild.")
              << std::endl;
    return true;
}

void QweniumServerIntegration::log_persistent_graph_stats() const {
    if (!graph_cache_) return;
    const uint64_t hits = graph_cache_->reuses(), misses = graph_cache_->rebuilds();
    std::cout << "[persistent-graph] rebuilds=" << misses << " reuses=" << hits
              << " hit_rate=" << (hits + misses ? 100.0 * hits / (hits + misses) : 0.0)
              << "% compute_buffer_MiB=" << graph_cache_->compute_buffer_bytes() / (1024.0 * 1024.0)
              << std::endl;
}

void QweniumServerIntegration::configure_server(qinf::InferenceServer& server) {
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
    if (compaction_format_)
        server.set_turn_text(
            [this](const int32_t* ids, size_t n) {
                return tokenizer_->decode(std::vector<int32_t>(ids, ids + n));
            },
            turn_start_id_, *compaction_format_);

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
    // consulted only with the cache on and --tune no-slot-fork absent.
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
                const std::vector<CheckpointedState*> states = forward_pass_->checkpointed_states();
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
        /*kv_only=*/forward_pass_->checkpointed_states().empty());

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
            const std::vector<CheckpointedState*> states = forward_pass_->checkpointed_states();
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
                   const std::vector<uint8_t>& rows, const std::vector<uint8_t>* state, size_t prompt_tokens) {
                conv_load(slot_id, begin, tokens, rows, state, prompt_tokens);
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

size_t QweniumServerIntegration::recurrent_checkpoint_bytes() const {
    size_t cp_bytes = 0;
    for (CheckpointedState* st : forward_pass_->checkpointed_states())
        cp_bytes += st->checkpoint_bytes();
    return cp_bytes;
}

int32_t QweniumServerIntegration::special_token_id(const std::string& text) const {
    const int32_t id = tokenizer_->get_special_token_id(text);
    const auto& vocab = model_.get_metadata().id_to_token;
    return (id >= 0 && static_cast<size_t>(id) < vocab.size() && vocab[id] == text) ? id : -1;
}

std::string QweniumServerIntegration::model_label() const {
    const auto& m = model_.get_metadata();
    return "arch='" + m.architecture + "', name='" + m.model_name + "'";
}

std::string QweniumServerIntegration::wrap_user_turn(const std::string& text) const {
    return chat_template_->render({ChatMessage{"user", text}},
                                  /*add_assistant_prompt=*/true);
}

std::string QweniumServerIntegration::render_system_user_turn(const std::string& system, const std::string& user) const {
    return chat_template_->render({ChatMessage{"system", system}, ChatMessage{"user", user}},
                                  /*add_assistant_prompt=*/true);
}

std::string QweniumServerIntegration::render_system_prefix(const std::string& system,
                                 std::optional<bool> enable_thinking) const {
    return chat_template_->render({ChatMessage{"system", system}},
                                  /*add_assistant_prompt=*/false, enable_thinking);
}

void QweniumServerIntegration::prepare_slot(int slot_id, const qinf::InferenceRequest& req) {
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
        sampler->share_token_trie(vocab_, token_trie_);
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
            [this](int32_t id) { return tokenizer_->decode({id}); }, *compaction_format_);

    slot_samplers_[slot_id] = std::move(sampler);
    slot_grammars_[slot_id] = std::move(grammar);  // null clears any prior grammar
}

int32_t QweniumServerIntegration::pick_token(int slot_id, std::vector<float>& logits, const std::vector<int32_t>& context) {
    return settle_pick(slot_id, slot_samplers_[slot_id]->sample(logits, context, *vocab_));
}

// What follows every sampled token, whichever way it was sampled.
int32_t QweniumServerIntegration::settle_pick(int slot_id, int32_t tok) {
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
    slot_samplers_[slot_id]->accept_token(tok);
    return tok;
}

qinf::ScoreRows QweniumServerIntegration::verify_rows(int slot_id, const std::vector<int32_t>& tokens) {
    const uint32_t slot = static_cast<uint32_t>(slot_id), n = static_cast<uint32_t>(tokens.size());
    const qinf::Sampler& sampler = *slot_samplers_[slot_id];
    if (!lister_ || !sampler.takes_lists() || !lister_->can_verify_listed(slot, n))
        return forward_pass_->verify_tokens(tokens, slot, scheduler_);
    IShortList::Listed l = lister_->verify_tokens_listed(tokens, slot, scheduler_);
    listed_checks_++;
    const size_t width = l.scores.size() / n;
    for (size_t at = 0; at < l.scores.size(); at += width) {
        const std::vector<float> row(l.scores.begin() + static_cast<std::ptrdiff_t>(at),
                                     l.scores.begin() + static_cast<std::ptrdiff_t>(at + width));
        if (qinf::short_list_holds(row.data(), l.rough.data() + at, width, sampler.lowest_drawable(row))) continue;
        listed_fallbacks_++;
        return lister_->whole_scores(scheduler_);
    }
    return {std::move(l.scores), std::move(l.ids)};
}

void QweniumServerIntegration::check_fresh_slot(int slot_id, int start_pos) {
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

int QweniumServerIntegration::sample_first_token(int slot_id, const std::vector<float>& logits,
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

class QweniumServerIntegration::ChunkedPrefill final : public qinf::PrefillJob {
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
        if (const pp::Action* n = pp::next_read(plan_, next_ - 1))   // read ahead while this chunk is on the GPU
            fp.announce_next_chunk(std::vector<int32_t>(seq_.begin() + static_cast<long>(n->begin),
                                                        seq_.begin() + static_cast<long>(n->end)),
                                   static_cast<uint32_t>(slot_), start_pos_ + static_cast<int>(n->begin));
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

std::unique_ptr<qinf::PrefillJob> QweniumServerIntegration::begin_prefill_job(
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
    make_room_for_prompt(slot_id, forward_pass_->get_cache_pos(slot_id) + seq.size());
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

int QweniumServerIntegration::run_prefill(int slot_id, const std::vector<int32_t>& tokens, int start_pos,
                const std::vector<size_t>* cuts, size_t base,
                std::vector<size_t>* saved) {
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
    make_room_for_prompt(slot_id, forward_pass_->get_cache_pos(slot_id) + seq.size());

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

int QweniumServerIntegration::run_cached_text_prefill(int slot_id, const qinf::InferenceRequest& req,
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

std::vector<int> QweniumServerIntegration::run_batched_decode(const std::vector<int32_t>& tokens,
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

qinf::SpeculativeDecoder::VerifyFunc QweniumServerIntegration::make_speculative_verify(uint32_t slot) {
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

qinf::SpeculativeDecoder::RewindCacheFunc QweniumServerIntegration::make_speculative_rewind(uint32_t slot) {
    return [this, slot](int /*slot_id*/, int new_pos) {
        forward_pass_->set_cache_pos(static_cast<uint32_t>(new_pos), slot);
    };
}

bool QweniumServerIntegration::run_copy_step(int slot_id, const std::vector<int32_t>& prompt_tokens,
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
        sv = qinf::make_sampled_verify(*slot_samplers_[slot_id], slot_openers_[slot_id].get(), *vocab_,
            [slot_id](const qinf::compaction::SnapshotOpener&) {
                // The opener is handed the token it forced, so it cannot tell whether the
                // model would have written it: say so rather than "by itself".
                std::cout << "[fast-compaction] slot=" << slot_id << " reply opens its <state_snapshot> "
                             "(sampled guesses on: whether the model wrote it itself is not known)"
                          << std::endl;
            });
    // Second options (a guess profile with their odds), where the pass can check them.
    const qinf::SpeculativeDecoder::BranchPass branches{
        [&](const std::vector<int32_t>& tokens, const std::vector<int32_t>& parent) {
            return forward_pass_->verify_batch({{slot, tokens, parent}}, scheduler_);
        },
        [&](const std::vector<uint32_t>& path) { forward_pass_->commit_paths({path}, scheduler_); }};
    const bool stepped = spec_->copy_step(
        prompt_tokens, generated_tokens, std::min(forward_pass_->max_verify_tokens(), ctx - rows) - 1,
        [&](const std::vector<int32_t>& tokens) { return verify_rows(slot_id, tokens); },
        [&](uint32_t keep) { forward_pass_->commit_verified(keep, slot, scheduler_); },
        [&](std::vector<float>& row) { return pick_token(slot_id, row, {}); },   // as run_batched_decode
        emit, slot, sv ? &*sv : nullptr,
        [&](std::vector<float>& scores, const std::vector<int32_t>& ids) {
            return settle_pick(slot_id, slot_samplers_[slot_id]->sample_sparse(scores, ids, {}));
        },
        second_options_ && forward_pass_->can_verify_branches(slot) ? &branches : nullptr);
    if (slot_openers_[slot_id] && slot_openers_[slot_id]->opened()) slot_openers_[slot_id].reset();
    if (stepped) note_drafter_step(slot);
    return stepped;
}

qinf::DrafterGuess QweniumServerIntegration::draft_guess(uint32_t slot, int32_t pending) {
    const auto t0 = std::chrono::steady_clock::now();
    DraftGuess g = mtp_drafter_
        ? mtp_drafter_->draft(slot, pending)
        : drafter_->draft(slot, pending, forward_pass_->get_cache_pos(slot), *features_);
    drafter_calls_++;
    drafter_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {std::move(g.tokens), std::move(g.probs), std::move(g.spread), std::move(g.plan), std::move(g.lattice)};
}

qinf::DrafterGuess QweniumServerIntegration::draft_guess_drawn(uint32_t slot, int32_t pending, float temperature, std::mt19937_64& rng) {
    const SelectorDraw draw{&rng, temperature};
    const auto t0 = std::chrono::steady_clock::now();
    DraftGuess g = mtp_drafter_
        ? mtp_drafter_->draft(slot, pending, &draw)
        : drafter_->draft(slot, pending, forward_pass_->get_cache_pos(slot), *features_, &draw);
    drafter_calls_++;
    drafter_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {std::move(g.tokens), std::move(g.probs), std::move(g.spread), std::move(g.plan)};
}

bool QweniumServerIntegration::run_copy_step_batch(const std::vector<qinf::InferenceServer::CopySlot>& slots) {
    std::lock_guard<std::mutex> lock(model_mutex_);
    const uint32_t ctx = static_cast<uint32_t>(max_ctx_per_slot_);
    const uint32_t max_rows = forward_pass_->max_verify_tokens();
    std::vector<qinf::SpeculativeDecoder::BatchSlot> batch;
    batch.reserve(slots.size());
    bool options = second_options_;   // one slot too short for them: rows for all
    for (const auto& s : slots) {
        const uint32_t slot = static_cast<uint32_t>(s.slot_id);
        const uint32_t rows = forward_pass_->get_cache_pos(slot);
        if (slot >= from_drafter_.size()) from_drafter_.resize(slot + 1, false);
        from_drafter_[slot] = false;
        if (rows >= ctx) return false;   // the batched step reports it
        options = options && forward_pass_->can_verify_branches(slot);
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
    const bool stepped = spec_->copy_step_batch(
        batch, max_rows,
        [&](const std::vector<qinf::SpeculativeDecoder::Rows>& rows) {
            std::vector<ForwardPassBase::VerifyRequest> requests;
            for (const auto& r : rows) requests.push_back({r.slot, r.tokens, r.parent});
            return forward_pass_->verify_batch(requests, scheduler_);
        },
        [&](const std::vector<uint32_t>& keep) { forward_pass_->commit_batch(keep, scheduler_); }, guess_prices_,
        options ? qinf::SpeculativeDecoder::CommitPathsFunc([&](const std::vector<std::vector<uint32_t>>& paths) {
                      forward_pass_->commit_paths(paths, scheduler_);
                  })
                : qinf::SpeculativeDecoder::CommitPathsFunc{});
    if (stepped)
        for (const auto& b : batch) note_drafter_step(b.slot);
    return stepped;
}

void QweniumServerIntegration::note_drafter_step(uint32_t slot) {
    const auto d = spec_->last_draft(slot);
    if (d.drafted == 0 || !hybrid_ || hybrid_->last_source(slot) != qinf::HybridDraft::Source::Drafter) return;
    from_drafter_[slot] = true;
    drafter_steps_++;
    drafter_drafted_ += d.drafted;
    drafter_accepted_ += d.accepted;
}

void QweniumServerIntegration::log_speculative_stats() {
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
    if (const auto kept = forward_pass_->kept_verify_stats(); kept.kept > 0)
        std::cout << " kept_check_hits=" << kept.hits << " kept_check_misses=" << kept.misses;
    if (lister_) std::cout << " listed_checks=" << listed_checks_ << " listed_fallbacks=" << listed_fallbacks_;
    std::cout << std::endl;
}

qinf::InferenceServer::SpeculativeStepResult QweniumServerIntegration::run_speculative_step(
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
    const int y = slot_samplers_[slot_id]->sample(last_token_logits, {}, *vocab_);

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

int32_t QweniumServerIntegration::conv_bos_id() const {
    const auto& md = model_.get_metadata();
    return md.add_bos_token ? md.bos_token_id : -1;
}

qinf::InferenceServer::ConvPieces QweniumServerIntegration::conv_capture(int slot_id, size_t begin, size_t end) {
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

void QweniumServerIntegration::make_room_for_prompt(int slot_id, size_t rows) {
    constexpr size_t kReplyRoom = 4096;   // a longer reply makes room for itself
    forward_pass_->make_room(static_cast<uint32_t>(slot_id),
                             static_cast<uint32_t>(std::min(rows + kReplyRoom, static_cast<size_t>(max_ctx_per_slot_))));
}

void QweniumServerIntegration::conv_load(int slot_id, size_t begin, const std::vector<int32_t>& tokens,
               const std::vector<uint8_t>& rows, const std::vector<uint8_t>* state, size_t prompt_tokens) {
    std::lock_guard<std::mutex> lock(model_mutex_);
    if (begin == 0) make_room_for_prompt(slot_id, (conv_bos_id() >= 0 ? 1 : 0) + prompt_tokens);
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

void QweniumServerIntegration::save_checkpoint(int slot_id, size_t pos) {
    release_checkpoint(slot_id, pos);
    std::vector<CheckpointId> ids;
    for (CheckpointedState* st : forward_pass_->checkpointed_states())
        ids.push_back(st->checkpoint(slot_id));
    slot_checkpoint_ids_.at(slot_id)[pos] = std::move(ids);
    if (head_) {
        const uint32_t rows = forward_pass_->get_cache_pos(slot_id);
        if (rows > 0) slot_checkpoint_resid_.at(slot_id)[pos] = {rows, head_->mtp_residual(slot_id, rows - 1)};
    }
}

void QweniumServerIntegration::restore_checkpoint_residual(int from_slot, size_t pos, int to_slot, uint32_t rows) {
    if (!head_) return;
    const auto& by_pos = slot_checkpoint_resid_.at(from_slot);
    const auto it = by_pos.find(pos);
    if (it != by_pos.end() && it->second.first == rows && rows > 0)
        head_->mtp_set_residual(to_slot, rows - 1, it->second.second);
}

void QweniumServerIntegration::release_checkpoint(int slot_id, size_t pos) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_checkpoint_ids_.size()) return;
    auto& by_pos = slot_checkpoint_ids_[slot_id];
    auto it = by_pos.find(pos);
    if (it == by_pos.end()) return;
    const std::vector<CheckpointedState*> states = forward_pass_->checkpointed_states();
    for (size_t i = 0; i < it->second.size() && i < states.size(); ++i)
        states[i]->release(it->second[i]);
    by_pos.erase(it);
    if (slot_id < static_cast<int>(slot_checkpoint_resid_.size())) slot_checkpoint_resid_[slot_id].erase(pos);
}

void QweniumServerIntegration::release_all_checkpoints(int slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slot_checkpoint_ids_.size()) return;
    std::vector<size_t> positions;
    for (const auto& kv : slot_checkpoint_ids_[slot_id]) positions.push_back(kv.first);
    for (size_t pos : positions) release_checkpoint(slot_id, pos);
}

const std::vector<CheckpointId>& QweniumServerIntegration::checkpoint_ids(int slot_id, size_t pos, const char* what) {
    auto& by_pos = slot_checkpoint_ids_.at(slot_id);
    auto it = by_pos.find(pos);
    if (it == by_pos.end())
        throw std::runtime_error(
            "slot " + std::to_string(slot_id) + ": " + what +
            " expected a checkpoint at position " + std::to_string(pos) +
            ", actual: none (server bookkeeping error)");
    return it->second;
}

qinf::InferenceServer::Config make_server_config(const qinf::server::ServerOptions& opt,
                                                 const QweniumServerIntegration& integration) {
    qinf::InferenceServer::Config config;
    config.max_slots = integration.max_slots();
    config.max_queue_depth = 100;
    config.max_context = integration.max_ctx_per_slot();  // fail-loud guard on prompt size
    config.request_timeout = std::chrono::seconds(600);   // a full reply of 32,768 tokens takes ~380 s
    config.chat_prefix_cache = opt.chat_prefix_cache;  // on unless --no-chat-prefix-cache
    config.slot_fork = opt.slot_fork;                  // on unless --tune no-slot-fork
    config.slot_checkpoints = opt.slot_checkpoints;    // --tune slot-checkpoints (default 8)
    config.prefill_interleave = opt.prefill_interleave;  // on unless --tune no-prefill-interleave
    config.prefill_decode_steps = opt.prefill_decode_steps;  // --tune prefill-decode-steps (0 = time share)
    if (!opt.prefill_interleave)
        std::cout << "Prefill interleave OFF (--tune no-prefill-interleave): a text prefill "
                     "holds every other slot's decode until it ends." << std::endl;
    else if (opt.speculative && !integration.copy_speculation())
        std::cout << "Prefill interleave OFF: --speculative drives its own engine calls; "
                     "text prefill stays in one piece (image prefill and "
                     "the system-prefix disk cache always do)." << std::endl;
    else
        std::cout << "Prefill interleave ON: chunks of <= " << integration.prefill_chunk()
                  << " tokens, shortest remaining prompt first, "
                  << (opt.prefill_decode_steps
                          ? std::to_string(opt.prefill_decode_steps) + " decode step(s) after each chunk"
                          : std::string("decode steps after each chunk for a quarter of the time"))
                  << " (--tune prefill-decode-steps; image prefill "
                     "and the system-prefix disk cache stay in one piece)."
                  << std::endl;
    config.token_log_path = opt.token_log_path;        // opt-in token-id request log
    config.request_trace_path = opt.request_trace_path; // opt-in routing/timing trace
    config.trace_drafter = integration.drafter_enabled();
    config.repetition_guard = opt.repetition_guard;     // on by default; --no-repetition-guard
    if (!opt.repetition_guard)
        std::cout << "Runaway guard OFF (--no-repetition-guard): a looping "
                     "generation runs to max_tokens or the request timeout."
                  << std::endl;
    if (!opt.token_log_path.empty())
        std::cout << "Token log ON (--token-log " << opt.token_log_path
                  << "): one JSON object per completed request. Token IDS are "
                     "reversible to prompt text -- treat this file as sensitive."
                  << std::endl;
    if (opt.chat_prefix_cache) {
        std::cout << "Text: chat prefix cache ON (default; --no-chat-prefix-cache turns it off): warm "
                     "per-slot KV reuse for growing conversations"
                  << (opt.slot_fork ? "; slot fork ON" : "; slot fork OFF (--tune no-slot-fork)")
                  << std::endl;
        // The host-RAM budget of the checkpoint set: every slot can hold up
        // to N states of one checkpoint's size (a KV-only recipe holds none).
        const size_t cp_bytes = integration.recurrent_checkpoint_bytes();
        const bool legacy = opt.slot_checkpoints < qinf::slot_ckpt::Policy::kMinSetCap;
        const size_t per_slot = integration.kv_only_recipe() ? 0 : opt.slot_checkpoints;
        std::cout << "Recurrent checkpoint: " << cp_bytes << " bytes ("
                  << (cp_bytes / (1024.0 * 1024.0)) << " MiB) per checkpoint; "
                  << "--tune slot-checkpoints=" << opt.slot_checkpoints
                  << (legacy ? " (the last prompt end + the reuse boundary)"
                             : " (system end, every 16384 tokens, prompt ends, reuse boundaries)")
                  << ": up to " << per_slot << " per slot x " << integration.max_slots()
                  << " slots = "
                  << (static_cast<double>(cp_bytes) * static_cast<double>(per_slot) *
                      integration.max_slots() / (1024.0 * 1024.0))
                  << " MiB host RAM" << std::endl;
    } else if (opt.slot_checkpoints_set) {
        std::cerr << "Note: --tune slot-checkpoints has no effect with --no-chat-prefix-cache"
                  << std::endl;
    }
    return config;
}

void QweniumServerIntegration::enable_slot_room(uint32_t step) {
    if (forward_pass_->grow_slots_by(step))
        std::cout << "Slot room: every slot starts with " << step << " tokens of K/V and grows by as many (--tune slot-room=" << step
                  << "; 0 = all " << max_ctx_per_slot_ << " from the start)" << std::endl;
}

std::unique_ptr<QweniumServerIntegration> load_integration(const qinf::server::ServerOptions& opt) {
    const bool dflash = opt.speculative && opt.speculative_mode == "dflash";

    // --expert-cache-gb: the refusals that depend on the other flags (the model's own are
    // decided inside, between its metadata and its weights).
    qinf::engine::ExpertStreamingRequest expert_request;
    if (opt.expert_cache_set) {
        expert_request.gb = opt.expert_cache_gb;
        expert_request.flags.speculative = opt.speculative;
        expert_request.flags.speculative_mode = opt.speculative_mode;
        expert_request.flags.draft_model = !opt.draft_model_path.empty();
        expert_request.flags.images = !opt.mmproj_path.empty();
        expert_request.flags.drafters_supported = true;   // DFlash2 and the qwen4exp MTP head (stage 5b)
        expert_request.flags.mmap_weights = opt.mmap_weights;
    }

    // Initialize model integration
    auto loaded = std::make_unique<QweniumServerIntegration>(opt.model_path, opt.max_ctx, opt.max_slots, opt.mmproj_path,
                                      opt.image_embed_cache_dir, opt.image_prefix_cache_dir,
                                      opt.prefix_cache_dir, opt.kv_type, opt.gguf_sampling,
                                      opt.draft_model_path,
                                      opt.speculative && opt.speculative_mode == "mtp",
                                      opt.expert_cache_set ? &expert_request : nullptr,
                                      opt.short_list_path, opt.mmap_weights);
    QweniumServerIntegration& integration = *loaded;
    if (opt.flash_attn && !integration.enable_flash_attn()) return nullptr;
    if (opt.use_persistent_graph(integration.architecture()) && !integration.enable_persistent_graph(opt.persistent_graph))
        return nullptr;
    integration.set_multi_speculation(opt.multi_speculation);
    if (opt.fast_compaction && !integration.enable_fast_compaction()) return nullptr;
    if (!opt.reasoning_effort.empty() && !integration.set_reasoning_effort(opt.reasoning_effort)) return nullptr;
    if (!opt.conv_store_dir.empty() &&
        !integration.enable_conv_store(opt.conv_store_dir, static_cast<uint64_t>(opt.conv_store_max_gb) << 30,
                                     static_cast<uint32_t>(opt.conv_store_max_age_days)))
        return nullptr;
    if (!opt.multi_speculation && !(opt.speculative && (opt.speculative_mode == "suffix" || dflash ||
                                                (opt.speculative_mode == "mtp" && integration.head_enabled())))) {
        std::cerr << "--tune no-multi-speculation: expected --speculative suffix, dflash or mtp (qwen4exp), actual "
                  << (opt.speculative ? "--speculative " + opt.speculative_mode : std::string("no --speculative"))
                  << std::endl;
        return nullptr;
    }
    if (opt.speculative && opt.speculative_mode != "pld")
        integration.load_guess_profile(opt.guess_profile_path, opt.model_path, opt.draft_model_path, opt.speculative_mode,
                                       opt.expert_cache_set ? opt.expert_cache_gb : 0.0, !opt.short_list_path.empty());
    if (opt.speculative && !integration.enable_speculative(
            opt.speculative_mode, opt.pld_ngram_size, opt.pld_max_draft,
            opt.suffix_max_match_len, opt.suffix_min_match_len, opt.suffix_max_draft,
            opt.suffix_max_indexed_tokens, opt.mtp_max_draft, opt.suffix_length, opt.draft_sampling))
        return nullptr;
    // Everything the server allocates at start exists now: the real total against the cap.
    if (!integration.check_expert_streaming()) return nullptr;
    // Every graph is reserved for full slots; from here on they hold only what they need. Not with
    // streamed experts: their memory was checked against the total above.
    if (opt.slot_room > 0 && !opt.expert_cache_set) integration.enable_slot_room(static_cast<uint32_t>(opt.slot_room));
    return loaded;
}
