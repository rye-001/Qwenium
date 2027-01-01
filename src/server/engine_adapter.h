#pragma once
// engine_adapter.h — the model adapter of qwenium-server: it loads the model and
// gives the scheduler (inference_server.h) its engine callbacks and the routes
// their IRouteModel. Method bodies: engine_adapter.cpp; the drafter's set-up:
// speculation_setup.cpp.

#include "routes.h"
#include "inference_server.h"
#include "server_options.h"
#include "prefill_plan.h"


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
// text-only request never touches it. The data-URI decode and the capability
// gate that route an image request are in chat_request.cpp.
#include "image_data_uri.h"
#include "server_vision.h"
#include "loader/tool_format.h"
// Text prefix cache (server §1 decision A follow-on): the shipped, transparent,
// content-keyed L2 PrefixLibrary wired into the TEXT prefill path — a recurring
// system-prompt block skips its prefill on a HIT (mirrors the vision V2 move).
#include "session/prefix_library.h"
#include "session/slot_snapshot.h"
#include "session/conv_store.h"
#include "engine/expert_streaming.h"      // --expert-cache-gb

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
#include "models/short_list_file.h"  // --short-list
#include "models/i_short_list.h"
#include "guess_profile.h"           // --tune guess-profile
#include "models/i_mtp_head.h"      // --speculative mtp on qwen4exp
#include "models/mtp_head_drafter.h"
#include "sampled_verify.h"         // --draft-sampling sampled
#include <random>
#include "models/graph_arena.h"     // FP_GRAPH_SIZE (MTP head's dedicated scheduler)
#include "state/deltanet_state.h"   // DeltaNetState::checkpoint/restore/release

#include <iostream>
#include <thread>
#include <cstring>
#include <atomic>
#include <ctime>
#include <cstdint>
#include <optional>
#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>

class QweniumServerIntegration final : public qinf::server::IRouteModel {
    static constexpr int MAX_SLOTS = qinf::server::kMaxServerSlots;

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
                          qinf::engine::ExpertStreamingRequest* expert_streaming = nullptr,
                          const std::string& short_list_path = "",
                          bool mmap_weights = false);

    // --speculative mtp on qwen4exp: the recipe's own head (IMtpHead).
    void load_mtp_head();
    bool head_enabled() const { return head_ != nullptr; }

    // --short-list: the small copy of the output matrix, given to the recipe (IShortList) and to the drafter.
    void load_short_list(const std::string& path);

    // What the prices of guesses depend on, and --tune guess-profile (empty path = the built-in
    // numbers, with a line in the log when they were measured for another setup). Before
    // enable_speculative. Throws when the profile was made for another setup.
    void load_guess_profile(const std::string& path, const std::string& model_path, const std::string& draft_model_path,
                            const std::string& mode, double expert_cache_gb, bool short_list);

    // --draft-model: the DFlash2 drafter and the target's feature taps.
    void load_drafter(const std::string& path, const Dflash2Config& config);

    // --expert-cache-gb: once everything the server allocates at start exists (every slot, the
    // main scheduler's reserve, the persistent graph's scheduler, copy drafting's staging), refuse
    // to serve when a scheduler that can run a MoE graph was not attached to the store, or when
    // the real total is over the cap. Call after enable_persistent_graph and enable_speculative.
    // False = print was done, the caller exits. True without a store.
    bool check_expert_streaming();

    // Slots take K/V memory in steps of `step` tokens as they fill, when the recipe can (Qwen4,
    // ForwardPassBase::grow_slots_by). After everything else that reserves graphs.
    void enable_slot_room(uint32_t step);

    // --expert-cache-gb: after a prefill pass the store fills each layer's cache with the experts
    // the pass used (the next turn of that conversation then starts warm). While ANOTHER slot is
    // busy those caches belong to its decode: a long prompt's pass would replace the experts it
    // decodes with. Fill only when this prefill is the only busy slot. Under model_mutex_.
    void apply_expert_fill_rule();

    // The store's counters, for the log (the stats line of --persistent-graph's kind).
    void log_expert_stats();

    // --fast-compaction (fast_compaction.h). Qwen4 and Muse, whose compaction replies
    // were measured. Refused by name otherwise.
    bool enable_fast_compaction();
    const qinf::compaction::Format* compaction_format() const override { return compaction_format_; }

    // Only owns a raw resource when --speculative mtp built a dedicated
    // scheduler for the NextN head (mirrors cli/complete.cpp's own
    // ggml_backend_sched_free at end of run_complete; the server's instance
    // lives for the process, so this is the equivalent teardown point).
    // --conv-store: slot state on disk, restored instead of re-prefilled.
    // Qwen4 only (the one recipe whose restore is gated); refused by name
    // otherwise. Call before configure_server.
    bool enable_conv_store(const std::string& dir, uint64_t max_bytes, uint32_t max_age_days);
    // --reasoning-effort: refused by name for a model whose chats do not all take one.
    bool set_reasoning_effort(const std::string& effort);

    ~QweniumServerIntegration();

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
    bool enable_flash_attn();

    // ── Persistent decode graph (default on qwen4exp; --persistent-graph elsewhere) ──
    // Reuses one built+allocated batched decode graph across steps on a
    // dedicated scheduler (engine/decode_graph_cache). Qwen4 reuses at exact
    // width, so its output is bit-identical to the per-step rebuild; Qwen
    // 3.5/3.6 and Gemma 3 pad n_kv to a bucket (token-stable only). Refused
    // fail-loud on a recipe without a value-driven decode graph. Anything else
    // that builds a graph on the forward pass (prefill chunks, feed_tokens,
    // speculative verify) resets its arena; the cache sees that through the
    // arena generation and rebuilds, so nothing here has to invalidate by hand.
    // `requested`: --persistent-graph was given (a recipe that cannot refuses it; a
    // default that cannot simply stays off, but only qwen4exp gets the default).
    bool enable_persistent_graph(bool requested);

    // The loaded model's GGUF architecture ("qwen4exp", ...).
    const std::string& architecture() const { return model_.get_metadata().architecture; }

    // Reuse counters for the server log (0/0 when the flag is off).
    void log_persistent_graph_stats() const;

    // ── Speculative decoding (--speculative [pld|mtp|suffix|dflash]) ───────────────
    // Builds the CLI's own draft source + SpeculativeDecoder (sampling/
    // speculative.h, sampling/draft_source.h) — same construction as
    // cli/main.cpp and cli/complete.cpp, just at server startup instead of
    // per-run. Engages only when exactly one slot is active (decode_step()
    // in inference_server.h); off (spec_ null) is the default and leaves the
    // decode path byte-identical. Returns false with a printed reason on any
    // failure (bad --tune suffix-* value, or an MTP GGUF/recipe mismatch) — same
    // shape as enable_flash_attn, so main() can just `return 1`.
    // True when --speculative runs as copy speculation (a recipe with
    // verify/commit): interleaved prefill stays on for it.
    bool copy_speculation() const { return copy_speculation_; }
    // --tune no-multi-speculation: copy speculation on a sole decoding slot only.
    void set_multi_speculation(bool on) { multi_speculation_ = on; }

    bool enable_speculative(const std::string& mode, int pld_ngram, int pld_max_draft,
                            int suffix_max_match, int suffix_min_match,
                            int suffix_max_draft, size_t suffix_max_indexed,
                            int mtp_max_draft, const std::string& suffix_length,
                            const std::string& draft_sampling = "");
    bool speculative_enabled() const { return spec_ != nullptr; }
    bool drafter_enabled() const { return hybrid_ != nullptr; }

    void configure_server(qinf::InferenceServer& server);
    
    int max_ctx_per_slot() const { return max_ctx_per_slot_; }
    size_t prefill_chunk() const { return forward_pass_->prefill_chunk(); }   // for the start log
    const qinf::SamplingDefaults& sampling_defaults() const override { return sampling_defaults_; }
    int max_slots() const { return max_slots_; }
    // What one recurrent checkpoint costs in host RAM (all recurrent states of
    // one slot); 0 for a KV-only recipe, which saves positions but no state.
    size_t recurrent_checkpoint_bytes() const;
    bool kv_only_recipe() const { return forward_pass_->checkpointed_states().empty(); }
    const ChatTemplate* chat_template() const override { return chat_template_; }

    // Tool calling: null when the model's chat template was never measured.
    const qinf::tools::ToolFormat* tool_format() const override { return tool_format_; }
    bool dates_prompts() const override { return !conv_store_; }
    std::string default_reasoning_effort() const override { return reasoning_effort_; }
    // The id of the special token spelled `text`, or -1 when it is not one.
    int32_t special_token_id(const std::string& text) const override;
    const std::string& tool_template_sha16() const override { return tool_template_sha16_; }

    // ── Vision (image input) capability surface, read by the chat route ──────
    // All delegate to ServerVision; the accessors below image_marker_prefix /
    // image_wants_thinking are only called after vision_enabled() gates true.
    bool vision_enabled() const override { return vision_ != nullptr; }
    // The projector's image-marker string the route prepends to the user turn
    // (e.g. "\n\n<start_of_image>\n\n" / "<|image>").
    const std::string& image_marker_prefix() const override { return vision_->image_marker_prefix(); }
    // True when the image path must use the thinking branch (Gemma 4): a leading
    // system <|think|> turn + a generation prompt ending at "model\n". Gemma 3
    // keeps its no-think image path. See docs/server-image-multirequest-bug.md §5.
    bool image_wants_thinking() const override { return vision_->image_wants_thinking(); }
    size_t max_image_bytes() const override { return qinf::kDefaultMaxImageBytes; }
    // Human-readable identity for the fail-loud capability-gate error: the
    // loaded model's architecture + name.
    std::string model_label() const override;

    // ── F6: model-aware chat templating via the registered ChatTemplate ──────
    // A single user turn = a 1-message history with the assistant prompt opened.
    std::string wrap_user_turn(const std::string& text) const;
    // A full (system, user) turn rendered together into one prompt — the
    // stateless replacement for the deleted system-prompt prefix cache. The
    // ChatTemplate maps the system role per family (e.g. Gemma → user turn).
    std::string render_system_user_turn(const std::string& system, const std::string& user) const override;

    // ── Text prefix cache capability surface, read by both routes ────────────
    // True when --prefix-cache is wired. The route only populates a request's
    // cacheable_prefix_text when this holds (no cost otherwise).
    bool text_prefix_cache_enabled() const override { return text_prefix_lib_ != nullptr; }
    // Render JUST the leading system-turn block (no user turn, NO assistant
    // prompt) — the cacheable prefix. It is a token-prefix of the matching
    // render_system_user_turn / render_chat output because every family delimits
    // each message as its own special-token-bounded turn. `enable_thinking` must
    // match the full render's so the prefix stays byte-aligned (Gemma 4 injects
    // <|think|> into the system turn when thinking is on).
    std::string render_system_prefix(const std::string& system,
                                     std::optional<bool> enable_thinking = std::nullopt) const override;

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
    void prepare_slot(int slot_id, const qinf::InferenceRequest& req);

    // A slot's next token: its sampler's, which a grammar then follows. In a
    // compaction reply the snapshot's opening tag replaces what was sampled
    // where it belongs (fast_compaction.h). Every decode path but the legacy
    // speculative one (not Qwen4) comes through here, so a draft is verified
    // against the token really used.
    int32_t pick_token(int slot_id, std::vector<float>& logits, const std::vector<int32_t>& context);
    int32_t settle_pick(int slot_id, int32_t tok);

    // Caller holds model_mutex_.
    void check_fresh_slot(int slot_id, int start_pos);

    // The first token from a prefill's logits, through the slot's sampler (and
    // grammar). `seq` is the prompt as the engine saw it, BOS included.
    // Caller holds model_mutex_.
    int sample_first_token(int slot_id, const std::vector<float>& logits,
                           const std::vector<int32_t>& seq);

    // ── Interleaved prefill (Config::prefill_interleave) ──────────────────────
    // One text prefill as a resumable job: prefill_plan.h lists the engine calls
    // the monolithic run_prefill makes (head-less feed_tokens spans split at the
    // checkpoint cuts, checkpoint saves, the last span with the head); step()
    // makes the next one under the model lock and releases it, so the scheduler
    // can decode other slots, or run another request's chunk, in between.
    class ChunkedPrefill;

    // Start a prefill as a job; the same arguments as run_prefill with cuts.
    std::unique_ptr<qinf::PrefillJob> begin_prefill_job(
            int slot_id, const std::vector<int32_t>& tokens, int start_pos, size_t base,
            const std::vector<size_t>& cuts);

    // cuts != nullptr (the --chat-prefix-cache checkpoints, P5 and the set):
    // `cuts` are ascending BOS-free positions, `base` the position of tokens[0].
    // For each: feed the tokens up to it head-less, save every recurrent state of
    // the slot as the checkpoint at that position; then prefill the rest with the
    // head. *saved lists the positions saved. A recipe without feed_tokens saves
    // once, at the end (*saved = {base + tokens.size()}).
    int run_prefill(int slot_id, const std::vector<int32_t>& tokens, int start_pos,
                    const std::vector<size_t>* cuts = nullptr, size_t base = 0,
                    std::vector<size_t>* saved = nullptr);

    // Text prefix-cache prefill (the CachedTextPrefillFunc body). Splits the
    // prompt into [cacheable system-prefix | variable suffix]; on a cache HIT the
    // prefix KV is restored (its prefill skipped) and only the suffix is
    // prefilled; on a MISS the prefix is prefilled, captured, and stored. Either
    // way the suffix prefill yields the first-token logits, so the result is
    // byte-identical to a full cold prefill (transparent). Mirrors the vision V2
    // image-prefix split and the CLI --prefix-cache path. Fail-loud: a foreign /
    // stale cached blob is refused (never silently re-used — the F9 rule).
    int run_cached_text_prefill(int slot_id, const qinf::InferenceRequest& req,
                                int start_pos, std::vector<int32_t>& out_tokens);

    // TODO: migrate to decode_step (src/engine/decode_step.h) once the server
    // gains per-slot grammar support.  Today this path uses GreedySampler with
    // no grammar, so the sparse LM head can never fire; migrating now would add
    // dead code.  The batched nature (n > 1 slots per call) also needs a
    // batch-aware variant of decode_step that doesn't exist yet.
    std::vector<int> run_batched_decode(const std::vector<int32_t>& tokens,
                                        const std::vector<int>& slot_ids);

    // ── Speculative decoding: verify/rewind adapters ─────────────────────────
    // Turn forward_pass_ + scheduler_ into the two callables SpeculativeDecoder
    // needs (sampling/speculative.h). Same shape as cli/speculative_bridge.h's
    // SpeculativeBridge, reimplemented here rather than included across the
    // cli/<->server front-end boundary — see the include-site comment.
    qinf::SpeculativeDecoder::VerifyFunc make_speculative_verify(uint32_t slot);
    qinf::SpeculativeDecoder::RewindCacheFunc make_speculative_rewind(uint32_t slot);

    // One copy-speculation step for slot_id (the CopySpeculateFunc body).
    bool run_copy_step(int slot_id, const std::vector<int32_t>& prompt_tokens,
                       const std::vector<int32_t>& generated_tokens,
                       const std::function<bool(int32_t)>& emit);

    // The hybrid source's bridge to the drafter. Runs inside copy_step, under
    // model_mutex_.
    qinf::DrafterGuess draft_guess(uint32_t slot, int32_t pending);
    // The same, drawn from the drafter's spread at the request's temperature.
    qinf::DrafterGuess draft_guess_drawn(uint32_t slot, int32_t pending, float temperature, std::mt19937_64& rng);
    // A head that lags too far would lose rows to the ring: catch up now and then.
    void mtp_keep_up(uint32_t slot) {
        if (head_ && head_->mtp_lag(slot) >= kMtpLagLimit) head_->mtp_catch_up(slot);
    }

    // One copy-speculation pass over several slots (the CopySpeculateBatchFunc
    // body). The rows of the pass are bounded in total, not per slot.
    bool run_copy_step_batch(const std::vector<qinf::InferenceServer::CopySlot>& slots);
    // After a step: its draft for `slot` was the drafter's, for the trace and the log.
    void note_drafter_step(uint32_t slot);

    // Totals since the server started; printed when the next request arrives.
    void log_speculative_stats();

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
            const std::vector<int32_t>& generated_tokens);

    Model model_;
    std::unique_ptr<ForwardPassBase> forward_pass_;
    // --short-list: both null when not given. The file owns the tensors lister_'s graphs read.
    std::unique_ptr<ShortListFile> short_list_file_;
    IShortList* lister_ = nullptr;
    uint64_t listed_checks_ = 0, listed_fallbacks_ = 0;   // the second: a list did not hold, every word was scored
    // The pass of one copy step: listed scores when the slot's sampler and the pass allow it and every row holds.
    qinf::ScoreRows verify_rows(int slot_id, const std::vector<int32_t>& tokens);
    // --tune guess-profile: null = built in. The draft sources point at the two.
    std::unique_ptr<qinf::server::GuessProfile> guess_profile_;
    qinf::draft_value::PriceList guess_prices_ = qinf::draft_value::kQwen4Prices;
    // --draft-model: null when not given. features_ is the forward pass's ring;
    // hybrid_ points into spec_'s draft source (--speculative dflash).
    std::unique_ptr<Dflash2Drafter> drafter_;
    FeatureRing*       features_ = nullptr;
    qinf::HybridDraft* hybrid_ = nullptr;
    // --speculative mtp on qwen4exp: the recipe's head and its drafter; null otherwise.
    IMtpHead* head_ = nullptr;
    std::unique_ptr<MtpHeadDrafter> mtp_drafter_;
    bool draft_sampled_ = false;   // --draft-sampling sampled
    bool second_options_ = false;  // the guess profile has their odds (option_odds)
    static constexpr uint32_t kMtpRingRows = 4096;   // a prefill chunk (2048: Qwen4 reads no wider ones with the head on) + kMtpLagLimit + a verify pass, with room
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
    std::shared_ptr<const std::vector<std::string>> vocab_;
    std::shared_ptr<const qinf::TokenTrie> token_trie_;   // over vocab_, shared by every slot's sampler
    ggml_backend_sched_t scheduler_;
    const std::atomic<uint64_t>* active_slots_ = nullptr;   // InferenceServer's busy-slot count (null before configure_server)
    std::mutex model_mutex_;  // Protects all model operations
    // --persistent-graph: the retained batched decode graph (null = per-step rebuild).
    // Declared after forward_pass_ and model_, destroyed before them.
    std::unique_ptr<DecodeGraphCache> graph_cache_;

    // Per slot: the saved recurrent checkpoints, by BOS-free position (the
    // server's slot_checkpoints.h set names the same positions). Each holds one
    // id per checkpointed_states() entry in order; a KV-only recipe has no ids but
    // still has the position (its rewind is set_cache_pos alone). Host RAM:
    // checkpoint_bytes() per checkpoint. Caller holds model_mutex_ (the clear-slot
    // callback does not: it runs on the inference thread, the only writer).
    std::vector<std::map<size_t, std::vector<CheckpointId>>> slot_checkpoint_ids_;

    // ── Conversation store (--conv-store) ─────────────────────────────────
    // The server's two callbacks: session/slot_snapshot moves the bytes.
    // Inference thread only.
    int32_t conv_bos_id() const;

    qinf::InferenceServer::ConvPieces conv_capture(int slot_id, size_t begin, size_t end);

    void conv_load(int slot_id, size_t begin, const std::vector<int32_t>& tokens,
                   const std::vector<uint8_t>& rows, const std::vector<uint8_t>* state, size_t prompt_tokens);

    // Room for a prompt that ends at `rows` rows, and for the first part of its reply, in one go
    // (ForwardPassBase::make_room). Inference thread, model_mutex_ held.
    void make_room_for_prompt(int slot_id, size_t rows);

    // Save every recurrent state of the slot as its checkpoint at `pos`,
    // replacing one already there.
    void save_checkpoint(int slot_id, size_t pos);

    // After a rewind or a fork to the checkpoint at `pos`: the head's next input.
    void restore_checkpoint_residual(int from_slot, size_t pos, int to_slot, uint32_t rows);

    // Free the slot's checkpoint at `pos`; none there is a no-op.
    void release_checkpoint(int slot_id, size_t pos);

    void release_all_checkpoints(int slot_id);

    const std::vector<CheckpointId>& checkpoint_ids(int slot_id, size_t pos, const char* what);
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
    const qinf::compaction::Format* compaction_format_ = nullptr;   // --fast-compaction
    int32_t turn_start_id_ = -1;                             // its turn_start
    std::shared_ptr<qinf::session::ConvStore> conv_store_;   // --conv-store
    std::string reasoning_effort_;                           // --reasoning-effort

    ggml_type kv_type_ = GGML_TYPE_F32;  // --kv-type / --kv-f16 select otherwise

    // Speculative decoding (--speculative [pld|mtp|suffix|dflash]). Null (default)
    // ⇒ configure_server registers neither speculative callback, and
    // decode_step() never leaves the batched path — the byte-identical gate.
    std::unique_ptr<qinf::SpeculativeDecoder> spec_;
    std::string speculative_mode_;  // "pld" | "mtp" | "suffix" | "dflash"; empty if off
    bool copy_speculation_ = false; // recipe verify/commit (Qwen4): spec_ drives copy_step
    bool multi_speculation_ = true; // one pass over several slots (--tune no-multi-speculation)
    // MTP's dedicated scheduler (--speculative mtp only); freed in ~QweniumServerIntegration.
    ggml_backend_sched_t mtp_sched_ = nullptr;
};

// Loads the model and applies every flag that needs it. Null = a flag was
// refused and the reason printed; a load failure throws.
std::unique_ptr<QweniumServerIntegration> load_integration(const qinf::server::ServerOptions& opt);

// The scheduler's settings for these options and this model, with the start
// lines that name what is on.
qinf::InferenceServer::Config make_server_config(const qinf::server::ServerOptions& opt,
                                                 const QweniumServerIntegration& integration);
