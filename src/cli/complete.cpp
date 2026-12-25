
#include "expert_cache_cli.h"
#include <iostream>
#include <chrono>

#include "complete.h"
#include "prompt_budget.h"
#include "engine/decode_step.h"
#include "engine/decode_graph_cache.h"
#include "../models/model_registry.h"
#include "../models/i_mtp_draftable.h"
#include "../sampling/draft_source.h"
#include "../sampling/draft_config.h"
#include "../state/deltanet_state.h"

int run_complete(
    Model& model,
    const CliArgs& args,
    std::unique_ptr<qinf::GrammarVocab>& grammar,
    qinf::SpeculativeDecoder* spec,
    bool use_speculative,
    std::function<void(int32_t)> log_token,
    std::function<void(const std::vector<int32_t>&)> log_tokens
) {
    // Responsibilities:
    //   1. Create sampler + pruned vocab
    //   2. Tokenize args.prompt
    //   3. Create forward pass (1 slot) + scheduler
    //   4. Prefill prompt
    //   5. Decode loop:
    //      a. Normal path: single-token decode, sample, repeat
    //      b. Speculative path: decode + PLD try_speculative_step, handle
    //         accepted/bonus tokens, goto end_single_generation on EOS
    //   6. Print PLD stats if speculative
    //   7. Print "End of Generation"


        // === SINGLE-PROMPT MODE (original code) ===
        std::cout << "\n--- Starting Generation ---" << std::endl;
        std::cout << "Prompt: " << args.prompt << std::endl;
        std::cout << "  Model Name: " << model.get_metadata().model_name << std::endl;

        // 1. Initialize tokenizer and sampler
        Tokenizer* tokenizer = model.get_tokenizer();
        const auto vocab = tokenizer->get_vocabulary();

        std::unique_ptr<qinf::Sampler> sampler;
        if (args.temperature > 0.0f) {
            sampler = std::make_unique<qinf::TemperatureSampler>(
                args.temperature, 
                args.repetition_penalty, 
                64, // lookback window
                args.top_k, 
                args.top_p
            );
        } else {
            // Greedy is a true argmax unless --repeat-penalty was explicitly
            // given. Passing it here is what makes the flag mean something on
            // this path; it used to be silently dropped.
            sampler = std::make_unique<qinf::GreedySampler>(
                args.repetition_penalty_set ? args.repetition_penalty : 1.0f);
        }
        if (grammar) {
            sampler->set_grammar(grammar.get());
        }
        sampler->build_token_trie(vocab);

        for (int32_t id : model.get_metadata().stop_token_ids)
            sampler->add_eos_token_id(id);

        // Load pruned vocabulary if specified
        std::unordered_set<int32_t> pruned_vocab;
        if (!args.vocab_prune_list_path.empty()) {
            pruned_vocab = qinf::load_keep_list(args.vocab_prune_list_path);
            sampler->set_pruned_vocab(&pruned_vocab);
            if (args.verbose) {
                std::cout << "Loaded pruned vocabulary: " << pruned_vocab.size() << " tokens\n";
            }
        }


        // 2. Tokenize the prompt.  encode() does not prepend BOS; honor the
        //    model's add_bos_token contract here (chat.cpp does the same at
        //    its first prefill).  Gemma -it models go degenerate without BOS.
        std::vector<int32_t> tokens = tokenizer->encode(args.prompt);
        {
            const auto& md = model.get_metadata();
            if (md.add_bos_token && md.bos_token_id >= 0)
                tokens.insert(tokens.begin(), md.bos_token_id);
        }
        log_tokens(tokens);

        // Refuse an oversized prompt before the forward pass exists, let alone
        // before prefilling it (see prompt_budget.h).
        require_prompt_fits(tokens.size(), args.context_length);

        if (args.verbose) {
            std::cout << "Tokenized prompt (" << tokens.size() << " tokens): ";
            for (int token_id : tokens) {
                std::cout << token_id << " ";
            }
            std::cout << std::endl;
        }

        ggml_backend_sched_t scheduler = model.get_scheduler();
        const auto& cmp_meta = model.get_metadata();
        register_builtin_models();
        std::unique_ptr<ForwardPassBase> forward_pass = create_forward_pass(
            model, &cmp_meta, args.context_length, 1,
            args.kv_type);

        // Flash attention (opt-in --flash-attn): one ggml_flash_attn_ext per
        // attention layer, replacing kq / soft_max / kqv and the V transpose.
        // Token-stable, not byte-identical. Refused fail-loud on a recipe that
        // does not thread it through, rather than silently running the
        // materialized path the user asked to replace.
        //
        // THIS MUST PRECEDE THE FIRST run_prefill. It used to sit ~40 lines
        // below it, so `-p` prefill silently ran MATERIALIZED attention while
        // only the decode steps got flash — i.e. the flag half-applied, without
        // any diagnostic. architecture.md section 5 says flash covers "both
        // prefill and decode" and that "prefill is where it pays most", so the
        // gap was invisible and contradicted the documented contract. It was
        // found because a quantized KV cache (--kv-type q8_0), which ONLY the
        // flash kernel can read, aborted inside build_prefill_graph's
        // ggml_mul_mat -- the materialized path it should never have reached.
        if (args.flash_attn) {
            if (!forward_pass->supports_flash_attn()) {
                std::cerr << "--flash-attn: architecture '"
                          << model.get_metadata().architecture << "' does not "
                          << "support flash attention (supported: qwen2/qwen3/qwen35/qwen36/gemma1/gemma2/gemma3/gemma4)\n";
                return 1;
            }
            forward_pass->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
        }

        // --speculative mtp: build the MtpDraft-backed decoder here — the head
        // lives on the recipe, which only now exists. Fail-loud if the loaded
        // GGUF has no NextN head (D2). The head graphs run on a DEDICATED
        // scheduler: a new graph shape must not share galloc state with the
        // main graphs (docs/server-image-multirequest-bug.md precedent).
        // --- Speculative step breakdown -------------------------------------
        // Phase 4 measured MTP at 74-92% acceptance and ~3.3 tokens/step yet
        // ~baseline tok/s (architecture.md §"MTP"), which means the tokens are
        // being earned and then spent again somewhere in the round. These
        // accumulators say where. Same spirit and same print style as the
        // [Hybrid rollback] block above: diagnostic, speculative-only, zero
        // cost on the normal decode path.
        double spec_decode_ms = 0.0;   // the redundant 1-token full forward
        double spec_draft_ms  = 0.0;   // MTP head, K drafting passes
        double spec_verify_ms = 0.0;   // one K-token prefill through the model
        double spec_sample_ms = 0.0;   // sampler on the decode logits
        int64_t spec_rounds   = 0;     // speculative rounds entered

        const bool mtp_mode = use_speculative && args.speculative_mode == "mtp";
        std::unique_ptr<qinf::SpeculativeDecoder> mtp_spec;
        ggml_backend_sched_t mtp_sched = nullptr;
        if (mtp_mode) {
            auto* mtp_cap = dynamic_cast<IMtpDraftable*>(forward_pass.get());
            const uint32_t nextn = cmp_meta.nextn_predict_layers();
            // Two distinct failures that used to share one (wrong) message:
            // the recipe cannot draft at all, versus the recipe can draft but
            // this GGUF ships no head. Telling a Qwen3.8 user to go find "an
            // MTP-converted GGUF" sends them after a file they already have --
            // their checkpoint carries the head, the qwen35 recipe just does
            // not implement IMtpDraftable yet.
            if (!mtp_cap) {
                std::string msg =
                    "--speculative mtp: MTP drafting expected implemented by "
                    "the recipe for architecture '" + cmp_meta.architecture +
                    "', actual not implemented (no IMtpDraftable)";
                if (nextn > 0) {
                    msg += " — note this GGUF does carry a NextN head (" +
                           cmp_meta.architecture + ".nextn_predict_layers=" +
                           std::to_string(nextn) + "): the head is loaded and "
                           "held out of the decode stack, but no recipe-side "
                           "draft path exists to use it";
                }
                throw std::runtime_error(msg);
            }
            if (!mtp_cap->mtp_supported()) {
                throw std::runtime_error(
                    "--speculative mtp: field '" + cmp_meta.architecture +
                    ".nextn_predict_layers' expected > 0, actual " +
                    std::to_string(nextn) +
                    " — this GGUF carries no NextN head; use an MTP-converted "
                    "GGUF for architecture '" + cmp_meta.architecture + "'");
            }
            forward_pass->set_output_hidden(true);
            if (model.has_metal_backend()) {
                ggml_backend_t backends[] = {model.get_backend_metal(),
                                             model.get_backend_cpu()};
                mtp_sched = ggml_backend_sched_new(backends, nullptr, 2,
                                                   FP_GRAPH_SIZE, true, false);
            } else {
                ggml_backend_t backends[] = {model.get_backend_cpu()};
                mtp_sched = ggml_backend_sched_new(backends, nullptr, 1,
                                                   FP_GRAPH_SIZE, false, false);
            }
            auto bridge_fn = [mtp_cap, mtp_sched, &spec_draft_ms](
                uint32_t slot, const std::vector<float>& h, int32_t t, int p,
                uint32_t k) {
                auto t0 = std::chrono::steady_clock::now();
                auto r = mtp_cap->mtp_draft(slot, h, t, p, k, mtp_sched);
                spec_draft_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                return r;
            };
            mtp_spec = std::make_unique<qinf::SpeculativeDecoder>(
                std::make_unique<qinf::MtpDraft>(bridge_fn, args.mtp_max_draft),
                (int)cmp_meta.vocab_size);
            spec = mtp_spec.get();
            std::cout << "MTP speculative decoding enabled (head-draft="
                      << args.mtp_max_draft << ")" << std::endl;
        }

        // --speculative on a recipe with verify/commit (Qwen4): copy
        // speculation replaces the decoder built in main(). Same draft source
        // and step as the server's.
        const bool copy_mode = use_speculative && forward_pass->supports_copy_speculation();
        std::unique_ptr<qinf::SpeculativeDecoder> copy_spec;
        if (copy_mode) {
            if (args.speculative_mode != "suffix")
                throw std::runtime_error(
                    "--speculative: architecture '" + cmp_meta.architecture +
                    "' speculates by copy drafting only: expected 'suffix', actual '" +
                    args.speculative_mode + "'");
            qinf::SuffixPathConfig cfg = qinf::suffix_path_config_from_flags(
                args.suffix_max_match_len, args.suffix_min_match_len, args.suffix_max_draft,
                args.suffix_max_indexed_tokens, forward_pass->max_verify_tokens() - 1,
                cmp_meta.stop_token_ids);
            qinf::set_suffix_length(cfg, args.suffix_length, cmp_meta.id_to_token);
            std::cout << "Copy speculation: suffix match " << cfg.min_match << ".." << cfg.max_match
                      << ", draft <= " << cfg.max_draft << ", length "
                      << (cfg.by_value ? "by expected value" : "by tau")
                      << " (replaces the fixed-width suffix decoder)" << std::endl;
            copy_spec = std::make_unique<qinf::SpeculativeDecoder>(
                std::make_unique<qinf::SuffixPathDraft>(std::move(cfg)), (int)cmp_meta.vocab_size);
            spec = copy_spec.get();
        }

        // The most KV rows one verify batch can write on this run, from the same
        // flags the draft sources are built from. copy_mode caps its own draft,
        // so it needs no margin; the other sources are capped inside
        // SpeculativeDecoder, so the loop can only decline to start the step.
        std::size_t widest_draft = 0;
        if (use_speculative && !copy_mode) {
            if (mtp_mode) {
                widest_draft = static_cast<std::size_t>(args.mtp_max_draft) + 1;
            } else if (args.speculative_mode == "suffix") {
                widest_draft = static_cast<std::size_t>(
                    qinf::suffix_decoding_config_from_flags(
                        args.suffix_max_match_len, args.suffix_min_match_len,
                        args.suffix_max_draft, args.suffix_max_indexed_tokens).max_draft);
            } else {
                widest_draft = static_cast<std::size_t>(args.pld_max_draft);
            }
        }

        // The persistent decode graph's cache, built before the first prefill so that
        // --expert-cache-gb can size its scheduler with the main one (decode-only
        // state: prefill does not read the KV write mode).
        std::unique_ptr<DecodeGraphCache> graph_cache;
        if (args.persistent_graph) {
            if (!forward_pass->supports_persistent_decode()) {
                std::cerr << "--persistent-graph: architecture '"
                          << cmp_meta.architecture << "' is not persistent-"
                          << "capable (supported: qwen35/qwen36/qwen4exp/gemma3)\n";
                return 1;
            }
            enable_persistent_decode(forward_pass.get());
            graph_cache = std::make_unique<DecodeGraphCache>(model, forward_pass.get());
        }

        // --expert-cache-gb: reserve the scheduler for the largest graphs, then check
        // the real process total against the cap again (engine/expert_store.h).
        // Before the first prefill: the reservation clears the slots it builds on.
        if (const std::string over = expert_cache_after_reserve(model, *forward_pass, scheduler, args, graph_cache.get()); !over.empty()) {
            std::cerr << over << std::endl;
            return 1;
        }

        // Prefill phase
        using Clock = std::chrono::steady_clock;
        const size_t n_prompt_tokens = tokens.size();
        auto t_prefill_start = Clock::now();
        std::vector<float> logits = forward_pass->run_prefill(tokens, 0, 0, scheduler);
        auto t_prefill_end = Clock::now();
        size_t vocab_size = model.get_metadata().vocab_size;
        std::vector<float> last_token_logits(logits.end() - vocab_size, logits.end());
        int next_token_id = sampler->sample(last_token_logits, tokens, vocab);
        if (grammar) {
            grammar->accept_token(next_token_id, vocab);
        }
        
        // Decode phase
        const int32_t eos_token_id = model.get_metadata().eos_token_id;
        const std::string im_end_str = "<|im_end|>";
        const std::string eos_str = "<|endoftext|>";

        // PLD state for single-prompt mode
        std::vector<int32_t> prompt_tokens_for_pld = tokens;  // Original prompt
        std::vector<int32_t> generated_tokens;

        // "length" when a bound (-n, or a context that is full) cut the reply;
        // empty when it ended on its own (EOS, a stop string, an accepting
        // grammar state). Reported below, so a cut-off reply is not read as a whole one.
        std::string finish_reason;
        int i = 0;   // the plain loop's counter; also its "-n was reached" flag

        // Speculative bridge for single-prompt mode (slot 0)
        SpeculativeBridge bridge{forward_pass.get(), scheduler};

        // Persistent decode graph (opt-in --persistent-graph). Reuses one
        // built and allocated decode graph across steps on a dedicated
        // scheduler (measured 1.32× on Qwen 3.6; token-stable, not
        // byte-identical — docs/plan-persistent-decode-graph.md §0.1). Applies
        // to the normal (non-speculative) decode step below; speculative verify
        // shapes are out of scope for v1. Refused fail-loud on a recipe that is
        // not persistent-capable, so the flag never silently no-ops.


        // Hybrid-safety cost accounting (docs/plan-mtp-decode.md §9:
        // per-draft recurrent-checkpoint cost is a first-class number).
        double dn_checkpoint_ms = 0.0, dn_refeed_ms = 0.0;
        int    dn_restores = 0;


        auto t_decode_start = Clock::now();
        if (copy_mode) {
            // One pass per step: copy_step emits every token it decides; a
            // step without a draft is an ordinary decode_step.
            auto emit_token = [&](int32_t t) -> bool {   // false = generation ended
                const std::string s = tokenizer->decode(t);
                if (t == eos_token_id || s == im_end_str || s == eos_str) return false;
                log_token(t);
                tokens.push_back(t);
                generated_tokens.push_back(t);
                print_token(s);
                // -n is the only non-EOS reason to stop emitting, and it is a
                // bound: the reply is reported as cut, as it is below.
                if (static_cast<int>(generated_tokens.size()) >= args.max_tokens) {
                    finish_reason = "length";
                    return false;
                }
                return true;
            };
            int32_t unfed = next_token_id;
            bool more = args.max_tokens > 0 && emit_token(unfed);
            while (more) {
                // The verify writes one row per draft token on top of the row
                // the anchor token still needs, so the draft is capped to what
                // is left minus one (copy_step resizes it, and returns false at 0).
                const std::size_t room =
                    rows_left(forward_pass->get_cache_pos(0), args.context_length);
                const bool drafted = room >= 2 && spec->copy_step(
                    prompt_tokens_for_pld, generated_tokens,
                    std::min<std::size_t>(forward_pass->max_verify_tokens(), room) - 1,
                    [&](const std::vector<int32_t>& t) { return forward_pass->verify_tokens(t, 0, scheduler); },
                    [&](uint32_t keep) { forward_pass->commit_verified(keep, 0, scheduler); },
                    [&](std::vector<float>& row) { return (int32_t)sampler->sample(row, tokens, vocab); },
                    [&](int32_t t) { unfed = t; more = emit_token(t); return more; });
                if (!drafted) {
                    // No draft, or not enough room for one. A plain step writes
                    // exactly one row, so it needs exactly one row.
                    if (room < 1) {
                        finish_reason = "length";
                        break;
                    }
                    unfed = decode_step(
                        forward_pass.get(), scheduler, sampler.get(), unfed, 0,
                        tokens, vocab, vocab_size,
                        /*force_dense=*/false, /*forced_run=*/nullptr, graph_cache.get());
                    more = emit_token(unfed);
                }
            }
        } else
        for (; i < args.max_tokens; ++i) {
            std::string decoded_token = tokenizer->decode(next_token_id);

            if (next_token_id == eos_token_id || decoded_token == im_end_str || decoded_token == eos_str) {
                break;
            }

            log_token(next_token_id);
            tokens.push_back(next_token_id);
            generated_tokens.push_back(next_token_id);
            print_token(decoded_token);

            // Check for grammar completion *after* printing the token
            if (grammar && grammar->is_accepting_state()) {
                break;
            }

            // The context is full. Everything generated so far has been printed;
            // stop here rather than letting the KV cache throw on the next row.
            if (rows_left(forward_pass->get_cache_pos(0), args.context_length) < 1) {
                finish_reason = "length";
                break;
            }

            // --- Speculative step ---
            // Near the edge of the context the step is a plain one: the draft
            // length is chosen inside the decoder, so it is bounded here, before
            // the step starts, as InferenceServer::any_slot_near_context_edge does.
            if (use_speculative &&
                room_for_speculation(
                    rows_left(forward_pass->get_cache_pos(0), args.context_length),
                    widest_draft)) {
                const uint32_t slot = 0;

                // Normal decode for current token. MTP additionally captures
                // the pre-final-norm hidden (D3) — the head's conditioning.
                std::vector<int32_t> current_token_vec = { next_token_id };
                int decode_pos = forward_pass->get_rope_pos(slot);

                std::vector<float> last_hidden;
                auto t_dec0 = Clock::now();
                std::vector<float> decode_logits = forward_pass->run_prefill(
                    current_token_vec, decode_pos, slot, scheduler,
                    mtp_mode ? &last_hidden : nullptr);
                spec_decode_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_dec0).count();
                spec_rounds++;

                // Two different numbers, and they stopped being equal when
                // M-RoPE landed: an image span writes nx*ny KV rows while
                // advancing the position by only max(nx, ny). Verify/refeed
                // need the ROPE POSITION (they build a graph and rotate);
                // rewind needs the KV ROW COUNT (it truncates the cache). This
                // was one variable serving both, correct only while the two
                // coincided.
                int after_decode_pos  = forward_pass->get_rope_pos(slot);
                int after_decode_rows = static_cast<int>(
                    forward_pass->get_cache_pos(slot));

                // Sample FIRST: y is both the fallback token and the
                // first-token guard — draft[0] occupies y's position, so a
                // draft that disagrees with y must not be accepted. (Grammar
                // is mutually exclusive with speculative, so no accept_token
                // bookkeeping here.)
                last_token_logits.assign(decode_logits.begin(),
                                         decode_logits.begin() + vocab_size);
                auto t_smp0 = Clock::now();
                int32_t y = sampler->sample(last_token_logits, tokens, vocab);
                spec_sample_ms += std::chrono::duration<double, std::milli>(
                    Clock::now() - t_smp0).count();

                // Hybrid safety: verify advances the recurrent state over ALL
                // draft tokens, and overwrite semantics can't rewind — so
                // checkpoint before, restore + refeed the accepted prefix on
                // partial reject (feed_tokens re-advances KV and recurrent
                // together, head-less). Pure-attention recipes: dn == nullptr,
                // all of this is skipped.
                DeltaNetState* dn = forward_pass->snapshot_recurrent();
                CheckpointId dn_cp = kInvalidCheckpoint;
                if (dn) {
                    auto t0 = Clock::now();
                    dn_cp = dn->checkpoint((int)slot);
                    dn_checkpoint_ms += std::chrono::duration<double, std::milli>(
                        Clock::now() - t0).count();
                }

                auto result = spec->try_speculative_step(
                    prompt_tokens_for_pld,
                    generated_tokens,
                    slot,
                    after_decode_pos,
                    [&](int sid, const std::vector<int32_t>& d, int sp) {
                        auto t0 = Clock::now();
                        auto r = bridge.make_verify(slot)(sid, d, sp);
                        spec_verify_ms += std::chrono::duration<double, std::milli>(
                            Clock::now() - t0).count();
                        return r;
                    },
                    bridge.make_rewind(slot),
                    eos_token_id,
                    last_hidden,
                    /*expected_first=*/y,
                    /*current_rows=*/after_decode_rows);

                if (result.attempted() && result.total_tokens() > 0) {
                    const int accepted_n = (int)result.accepted_tokens.size();
                    if (dn) {
                        if (accepted_n < result.draft_length) {
                            // Rejected tokens polluted the recurrent state:
                            // rewind KV to pre-verify, restore the checkpoint,
                            // re-advance over the accepted prefix only.
                            auto t0 = Clock::now();
                            forward_pass->set_cache_pos(after_decode_rows, slot);
                            dn->restore(dn_cp);
                            if (accepted_n > 0)
                                // Explicit position: feed_tokens would otherwise
                                // derive it from the rewound ROW count.
                                forward_pass->feed_tokens(
                                    result.accepted_tokens, slot, scheduler,
                                    after_decode_pos);
                            dn_refeed_ms += std::chrono::duration<double, std::milli>(
                                Clock::now() - t0).count();
                            dn_restores++;
                        }
                        dn->release(dn_cp);
                    }

                    for (int32_t t : result.accepted_tokens) {
                        std::string bonus_str = tokenizer->decode(t);
                        log_token(t);
                        tokens.push_back(t);
                        generated_tokens.push_back(t);
                        print_token(bonus_str);
                        i++;

                        if (t == eos_token_id || bonus_str == im_end_str || bonus_str == eos_str) {
                            goto end_single_generation;
                        }
                    }

                    if (result.has_bonus) {
                        next_token_id = result.bonus_token;
                        continue;
                    }

                    if (!result.has_bonus) {
                        goto end_single_generation;
                    }
                } else {
                    // No draft (or draft contradicted y): normal step. The
                    // verify never ran, so the checkpoint is just dropped.
                    if (dn) dn->release(dn_cp);
                    next_token_id = y;
                }
                continue;
            }

            // --- Normal decode path ---
            next_token_id = decode_step(
                forward_pass.get(), scheduler, sampler.get(),
                next_token_id, 0,
                tokens, vocab, vocab_size,
                /*force_dense=*/false, /*forced_run=*/nullptr,
                graph_cache.get());
        }
        // The loop ran out of -n rather than ending on EOS, a stop string or the
        // grammar: the reply was cut by a bound, so it is reported as one.
        if (finish_reason.empty() && args.max_tokens > 0 && i >= args.max_tokens) {
            finish_reason = "length";
        }
        end_single_generation:
        auto t_decode_end = Clock::now();

        // Print timing
        {
            auto prefill_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                t_prefill_end - t_prefill_start).count();
            auto decode_ms  = std::chrono::duration_cast<std::chrono::milliseconds>(
                t_decode_end - t_decode_start).count();
            const size_t n_decoded = generated_tokens.size();

            double prefill_tps = (prefill_ms > 0)
                ? (n_prompt_tokens * 1000.0 / prefill_ms) : 0.0;
            double decode_tps  = (decode_ms  > 0 && n_decoded > 0)
                ? (n_decoded * 1000.0 / decode_ms) : 0.0;

            std::cout << "\n[Timing]"
                      << " prefill=" << prefill_ms << "ms"
                      << " (" << n_prompt_tokens << " tokens, "
                      << static_cast<int>(prefill_tps) << " t/s)"
                      << "  decode=" << decode_ms << "ms"
                      << " (" << n_decoded << " tokens, "
                      << static_cast<int>(decode_tps) << " t/s)"
                      << std::endl;
        }

        if (graph_cache) {
            const uint64_t hits = graph_cache->reuses(), misses = graph_cache->rebuilds();
            std::cerr << "[persistent-graph] rebuilds=" << misses << " reuses=" << hits
                      << " hit_rate=" << (hits + misses ? 100.0 * hits / (hits + misses) : 0.0) << "%\n";
        }

        // Print speculative stats. Label by source: was a PLD-only "PLD"/"MTP"
        // ternary; SuffixDecoding needs a third label, so this is now an
        // explicit map from args.speculative_mode (PLD's own printed text is
        // unchanged).
        if (use_speculative) {
            auto& s = spec->stats();
            const char* mode_label = mtp_mode ? "MTP"
                : args.speculative_mode == "suffix" ? "Suffix"
                : "PLD";
            std::cout << "\n[Speculative Stats — " << mode_label << "]"
                      << " drafts_attempted=" << s.drafts_attempted
                      << " drafts_found=" << s.drafts_found
                      << " tokens_drafted=" << s.tokens_drafted
                      << " tokens_accepted=" << s.tokens_accepted
                      << " bonus_tokens=" << s.bonus_tokens
                      << " accept_rate=" << (int)(s.acceptance_rate() * 100) << "%"
                      << " tokens_per_step=" << s.tokens_per_step()
                      << std::endl;
            {
                const double wall = std::chrono::duration<double, std::milli>(
                    t_decode_end - t_decode_start).count();
                const double acct = spec_decode_ms + spec_draft_ms
                                  + spec_verify_ms + spec_sample_ms
                                  + dn_checkpoint_ms + dn_refeed_ms;
                auto pct = [wall](double ms) {
                    return wall > 0.0 ? (ms * 100.0 / wall) : 0.0;
                };
                std::cout << "[Step breakdown] rounds=" << spec_rounds
                          << " wall=" << (int)wall << "ms"
                          << "  decode=" << (int)spec_decode_ms << "ms ("
                          << (int)pct(spec_decode_ms) << "%)"
                          << "  draft=" << (int)spec_draft_ms << "ms ("
                          << (int)pct(spec_draft_ms) << "%)"
                          << "  verify=" << (int)spec_verify_ms << "ms ("
                          << (int)pct(spec_verify_ms) << "%)"
                          << "  sample=" << (int)spec_sample_ms << "ms ("
                          << (int)pct(spec_sample_ms) << "%)"
                          << "  checkpoint=" << (int)dn_checkpoint_ms << "ms ("
                          << (int)pct(dn_checkpoint_ms) << "%)"
                          << "  refeed=" << (int)dn_refeed_ms << "ms ("
                          << (int)pct(dn_refeed_ms) << "%)"
                          << "  unaccounted=" << (int)(wall - acct) << "ms ("
                          << (int)pct(wall - acct) << "%)"
                          << std::endl;
                if (spec_rounds > 0) {
                    std::cout << "[Per round] decode="
                              << (spec_decode_ms / spec_rounds) << "ms"
                              << " draft=" << (spec_draft_ms / spec_rounds) << "ms"
                              << " verify=" << (spec_verify_ms / spec_rounds) << "ms"
                              << " total_round=" << (acct / spec_rounds) << "ms"
                              << std::endl;
                }
            }
            if (dn_checkpoint_ms > 0.0 || dn_restores > 0) {
                std::cout << "[Hybrid rollback] checkpoint_total="
                          << (int)dn_checkpoint_ms << "ms"
                          << " restores=" << dn_restores
                          << " refeed_total=" << (int)dn_refeed_ms << "ms"
                          << std::endl;
            }
        }
        if (mtp_sched) ggml_backend_sched_free(mtp_sched);

        if (!finish_reason.empty()) {
            std::cerr << "\n[Finish reason] " << finish_reason << std::endl;
        }
        std::cout << "\n--- End of Generation ---" << std::endl;
        return 0;
    }