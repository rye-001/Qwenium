// speculation_setup.cpp — what --speculative and --draft-model build at start:
// the draft source and verifier, the DFlash2 drafter, the MTP head. These are
// members of the model adapter (engine_adapter.h).

#include "engine_adapter.h"

namespace {

// The draft configs are shared with the CLI, whose errors name its own flags;
// the server's knobs are `--tune name=value`.
std::string server_knob_names(std::string what) {
    for (const char* knob : {"suffix-max-match", "suffix-min-match", "suffix-max-draft",
                             "suffix-max-indexed", "suffix-length"}) {
        const std::string flag = std::string("--") + knob;
        for (size_t at = 0; (at = what.find(flag, at)) != std::string::npos;) {
            what.replace(at, flag.size(), std::string("--tune ") + knob);
            at += flag.size() + 7;
        }
    }
    return what;
}

}  // namespace

void QweniumServerIntegration::load_mtp_head() {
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

void QweniumServerIntegration::load_short_list(const std::string& path) {
    lister_ = dynamic_cast<IShortList*>(forward_pass_.get());
    if (!lister_)
        throw std::runtime_error("--short-list: architecture '" + model_.get_metadata().architecture +
                                 "' expected to verify with a short list (IShortList), actual: it does not");
    if (!model_.has_metal_backend())
        throw std::runtime_error("--short-list: expected the Metal backend, actual: not available");
    short_list_file_ = std::make_unique<ShortListFile>(path, model_.get_backend_metal(), model_.get_output_weight());
    lister_->set_short_list(short_list_file_->head());
    std::cout << "Short list ON (--short-list " << path << "): " << short_list_file_->head().n_list << " of "
              << model_.get_output_weight()->ne[1] << " words a token, picked from " << short_list_file_->head().rough->ne[0]
              << " directions, " << (short_list_file_->bytes() >> 20) << " MiB" << std::endl;
}

void QweniumServerIntegration::load_guess_profile(const std::string& path, const std::string& model_path,
                                                  const std::string& draft_model_path, const std::string& mode,
                                                  double expert_cache_gb, bool short_list) {
    using namespace qinf::server;
    if (!forward_pass_->supports_copy_speculation()) {
        if (!path.empty())
            throw std::runtime_error("--tune guess-profile: architecture '" + model_.get_metadata().architecture +
                                     "' expected to speculate by copy drafting, actual: it does not");
        return;
    }
    GuessSetup here;
    here.chip = chip_name();
    here.expert_cache_gb = expert_cache_gb;
    here.short_list = short_list;
    if (path.empty()) {
        // The model file and the drafter cannot be told from here; the rest can.
        GuessSetup built_in = here;
        built_in.chip = "Apple M5 Pro";
        built_in.expert_cache_gb = 0.0;
        built_in.short_list = true;
        std::string misfit = guess_profile_misfit(built_in, here);
        if (const std::string& arch = model_.get_metadata().architecture; arch != "qwen4exp")
            misfit = "architecture qwen4exp, here " + arch + (misfit.empty() ? "" : "; " + misfit);
        std::cout << "Guess prices: built in (Qwen4 UD-IQ4_XS)";
        if (!misfit.empty())
            std::cout << ", measured for another setup: " << misfit << ". Guesses may be too long or too short; make-guess-profile "
                         "measures this one (--tune guess-profile=FILE)";
        std::cout << std::endl;
        return;
    }
    here.model = gguf_file_fingerprint(model_path);
    here.drafter = mode == "dflash" ? gguf_file_fingerprint(draft_model_path) : mode == "mtp" ? "mtp-head" : "none";
    auto profile = std::make_unique<GuessProfile>(read_guess_profile(path));
    if (const std::string misfit = guess_profile_misfit(profile->made_for, here); !misfit.empty())
        throw std::runtime_error("--tune guess-profile: '" + path + "' was made for another setup: " + misfit);
    guess_prices_ = profile->prices();
    std::cout << "Guess prices: " << path << ", a check of 4 / 8 / 16 tokens costs " << guess_prices_.check_cost(4) << " / "
              << guess_prices_.check_cost(8) << " / " << guess_prices_.check_cost(16) << " plain steps of " << profile->check_ms[0]
              << " ms" << (profile->drafter_accept ? ", with its own table of right guesses" : "") << std::endl;
    guess_profile_ = std::move(profile);
}

void QweniumServerIntegration::load_drafter(const std::string& path, const Dflash2Config& config) {
    auto* taps = dynamic_cast<IFeatureTaps*>(forward_pass_.get());
    if (!taps || !taps->supports_feature_tap(config.tap))
        throw std::runtime_error("--draft-model: architecture '" + model_.get_metadata().architecture +
                                 "' expected to offer the feature tap the drafter reads, " +
                                 (config.tap == FeatureTapKind::AttnInput ? "attn_input" : "layer_input (also meant by a file without "
                                  "'dflash.target_feature_tap')") + ", actual: it does not");
    drafter_ = std::make_unique<Dflash2Drafter>(path, model_, static_cast<uint32_t>(max_slots_));
    if (short_list_file_) drafter_->set_short_list(short_list_file_->head());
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
              << " slot(s)";
    if (short_list_file_) std::cout << ". Its words come from the short list, " << Dflash2Drafter::kListWords << " a blank";
    std::cout << std::endl;
}

bool QweniumServerIntegration::enable_speculative(const std::string& mode, int pld_ngram, int pld_max_draft,
                        int suffix_max_match, int suffix_min_match,
                        int suffix_max_draft, size_t suffix_max_indexed,
                        int mtp_max_draft, const std::string& suffix_length,
                        const std::string& draft_sampling) {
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
            std::cerr << "--tune mtp-max-draft: expected 1..4 for qwen4exp, actual " << depth << std::endl;
            return false;
        }
        try {
            qinf::SuffixPathConfig cfg = qinf::suffix_path_config_from_flags(
                suffix_max_match, suffix_min_match, suffix_max_draft, suffix_max_indexed,
                forward_pass_->max_verify_tokens() - 1, meta.stop_token_ids);
            qinf::set_suffix_length(cfg, suffix_length, meta.id_to_token);
            cfg.prices = &guess_prices_;
            const bool dflash = mode == "dflash", mtp = mode == "mtp";
            if ((dflash || mtp) && !cfg.by_value)
                throw std::runtime_error("--tune suffix-length: expected 'value' with --speculative " + mode +
                                         " (it chooses between copy and the drafter by value), actual 'tau'");
            if (dflash && !drafter_)
                throw std::runtime_error("--speculative dflash: expected --draft-model, actual: not given");
            const std::string length = cfg.by_value
                ? std::string(", length by expected value per region (--tune suffix-length value)")
                : ", tau " + std::to_string(cfg.tau) + " (--tune suffix-length tau)";
            std::cout << "Copy speculation ON (--speculative " << mode << "): suffix match "
                      << cfg.min_match << ".." << cfg.max_match << ", draft <= " << cfg.max_draft
                      << length << ". One pass per step; batched decode when no draft is "
                         "worth verifying. Token-stable, not byte-identical, vs speculation off."
                      << std::endl;
            // Several slots need lengths chosen by value (--tune suffix-length value).
            multi_speculation_ = multi_speculation_ && cfg.by_value &&
                                 forward_pass_->max_verify_slots() > 1;
            std::cout << "Copy speculation over several decoding slots: "
                      << (multi_speculation_
                              ? "ON, one pass for 2.." + std::to_string(forward_pass_->max_verify_slots()) +
                                " slots (--tune no-multi-speculation turns it off)"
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
                hc.prices = &guess_prices_;
                // Where a pass shared by two slots has a measured price; elsewhere they copy only.
                hc.shared = dflash && !sampled && multi_speculation_ && guess_prices_.has_shared();
                if (guess_profile_) {
                    hc.drafter_cost = guess_profile_->drafter_cost();
                    if (guess_profile_->drafter_accept) {
                        if (sampled)
                            throw std::runtime_error("--tune guess-profile: field 'drafter_accept' expected --draft-sampling match "
                                                     "(it was measured under that rule), actual sampled");
                        hc.table = &*guess_profile_->drafter_accept;
                    }
                    if (guess_profile_->option_odds && dflash && !sampled) {
                        hc.options = &*guess_profile_->option_odds;
                        second_options_ = true;
                        std::cout << "Second options for unsure guesses: ON (--tune guess-profile: option_odds), up to "
                                  << hc.tree_guesses << " guesses a check" << std::endl;
                    }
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
                          << "under " << hc.theta << " plain steps, on " << (hc.shared ? "a sole decoding slot or for two at once"
                                                                                    : "a sole decoding slot only")
                          << "; grammar and banned-token slots do not speculate. Guesses: "
                          << (sampled ? "drawn from the drafter's spread and kept with probability min(1, p/q) "
                                        "(--draft-sampling sampled; the output distribution is the same, the "
                                        "text for a seed is not)"
                                      : "the drafter's best, kept when the sampler draws them (--draft-sampling "
                                        "match)")
                          << (mtp ? ", depth " + std::to_string(depth) : std::string()) << "." << std::endl;
            }
            spec_ = std::make_unique<qinf::SpeculativeDecoder>(std::move(source), (int)meta.vocab_size);
        } catch (const std::exception& e) {
            std::cerr << "--speculative " << mode << ": " << server_knob_names(e.what()) << std::endl;
            return false;
        }
        copy_speculation_ = true;
        speculative_mode_ = mode;
        forward_pass_->reserve_verify_staging();   // memory taken at start, not inside the first verify
        if (const auto kept = forward_pass_->kept_verify_stats(); kept.kept > 0)
            std::cout << "Kept check graphs: " << kept.kept << ", run again by shape, " << (kept.bytes >> 20)
                      << " MiB (one-slot verify passes; bit-identical to building each one)" << std::endl;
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
        std::cerr << "--tune suffix-length: expected an architecture that speculates by copy drafting, "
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
            std::cerr << "--speculative suffix: " << server_knob_names(e.what()) << std::endl;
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
