// make_guess_profile.cpp — measures what checking guesses costs on this setup and writes the file that
// qwenium-server takes as --tune guess-profile=FILE (format: server/guess_profile.h).
//
//   make-guess-profile --model M.gguf --draft-model D.gguf --out PROFILE.json [--expert-cache-gb N]
//                      [--short-list L.gguf] [--rounds N] [--note TEXT] TEXT.txt...
//
// Give it the flags the server will run with: they are part of what the profile is made for.
// The model goes through the texts round by round, as the server writes: the drafter guesses, a check of the guesses,
// the kept ones committed. How many guesses a round gets is DRAWN, never chosen: the engine guesses much where text is
// easy, so times taken from its own choices mix the price of a guess with the kind of text (streamed experts: 21 ms a
// guess by such a fit, 9.5 measured this way, 2026-12-26). Two rounds in three check 0 to 7 of the drafter's guesses,
// wrong ones included: with streamed experts it is their experts that are read for nothing. The third checks 8 to 15 of
// the text's own next tokens, as a copied draft would. A price is the MEAN over its rounds, rare slow ones included.
// A recipe that checks two slots in one pass gets those prices too (shared_check_ms), from two chats that split 2 to 16
// tokens at random. Not where a plain step runs a kept graph (Qwen4): its built-in prices were measured that way.
// Where the recipe can check second options, the drafter's candidates are counted against the text's own next words
// (option_odds): how often its first, second, third choice was the word, by how sure it was. Without them, rows only.
// Nothing of the texts goes into the file. Texts like the ones the model will write, 10,000 tokens or more each.
// A model that checks guesses (Qwen4, Muse Glimmer) with its DFlash2 drafter. One model in memory; run it alone and on mains power.
#include "engine/decode_graph_cache.h"
#include "engine/decode_step.h"
#include "engine/expert_streaming.h"
#include "engine/model.h"
#include "engine/worst_case_reserve.h"
#include "loader/tokenizer.h"
#include "models/dflash2_drafter.h"
#include "models/i_feature_taps.h"
#include "models/i_short_list.h"
#include "models/model_registry.h"
#include "models/short_list_file.h"
#include "sampling/sampling.h"
#include "server/guess_profile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<int32_t>;
constexpr int kWidest = qinf::draft_value::kMaxVerifyTokens;
constexpr int kStart  = 4096;      // tokens read before the first round: the row lists of the attention are full
constexpr int kWarm   = 20;        // rounds not counted
constexpr int kLeast  = 5;         // rounds a width needs
constexpr int kChunk  = 2048;
constexpr int kSharedRounds = 12 * (kWidest - 1);

struct Args {
    std::string model, drafter, out, short_list, note;
    double      expert_gb = 0.0;
    int         rounds = 700;
    std::vector<std::string> texts;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0) { a.texts.push_back(name); continue; }
        if (i + 1 >= argc) throw std::runtime_error(name + ": expected a value, actual: end of arguments");
        const std::string value = argv[++i];
        if (name == "--model") a.model = value;
        else if (name == "--draft-model") a.drafter = value;
        else if (name == "--out") a.out = value;
        else if (name == "--short-list") a.short_list = value;
        else if (name == "--note") a.note = value;
        else if (name == "--expert-cache-gb") a.expert_gb = std::atof(value.c_str());
        else if (name == "--rounds") a.rounds = std::atoi(value.c_str());
        else throw std::runtime_error("argument expected one of --model, --draft-model, --out, --expert-cache-gb, --short-list, --rounds, --note, actual '" + name + "'");
    }
    if (a.model.empty() || a.drafter.empty() || a.out.empty() || a.texts.empty())
        throw std::runtime_error("arguments expected --model, --draft-model, --out and a text, actual: one is missing");
    if (!a.short_list.empty() && a.expert_gb > 0.0)
        throw std::runtime_error("--short-list: expected no --expert-cache-gb (the server refuses the two together), actual: given");
    if (a.rounds < 200) throw std::runtime_error("--rounds: expected 200 or more, actual " + std::to_string(a.rounds));
    return a;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Mean {
    double sum = 0.0;
    int    n = 0;
    void   add(double x) { sum += x; ++n; }
    double value() const { return n ? sum / n : 0.0; }
};

// The means of the checks (2 tokens and more) made to rise with the width: neighbours that do not are
// pooled by their number of rounds, which takes the scatter out and leaves a real jump standing.
std::array<double, kWidest> rising(const std::vector<Mean>& of_width) {
    struct Pool { double sum; int n, widths; };
    std::vector<Pool> pools;
    for (int k = 2; k <= kWidest; ++k) {
        pools.push_back({of_width[static_cast<size_t>(k)].sum, of_width[static_cast<size_t>(k)].n, 1});
        while (pools.size() > 1) {
            const Pool b = pools.back(), a = pools[pools.size() - 2];
            if (a.sum / a.n < b.sum / b.n) break;
            pools.pop_back();
            pools.back() = {a.sum + b.sum, a.n + b.n, a.widths + b.widths};
        }
    }
    std::array<double, kWidest> out{};
    out[0] = of_width[1].value();
    size_t at = 1;
    for (const Pool& p : pools)
        for (int i = 0; i < p.widths; ++i, ++at) out[at] = std::max(p.sum / p.n, out[at - 1] + 0.01);
    return out;
}

// How often a candidate was the text's word, walked along the text's own branch as far as the drafter offered it.
struct OddsCount {
    using Odds = qinf::OptionOdds;
    double hit[Odds::kPlaces][Odds::kRanks][Odds::kProbs] = {}, seen[Odds::kPlaces][Odds::kRanks][Odds::kProbs] = {};

    void add(const qinf::GuessLattice& l, const int32_t* next, size_t n) {
        uint32_t before = 0;
        for (size_t place = 0; place < l.places() && place < n; ++place) {
            const size_t a = std::min<size_t>(place, Odds::kPlaces - 1);
            const int32_t* ids = l.tokens.data() + place * l.top_k;
            const auto options = qinf::lattice_options(l, place, before, 8);
            for (size_t rank = 0; rank < options.size(); ++rank) {
                const size_t b = std::min<size_t>(rank, Odds::kRanks - 1);
                const int    c = Odds::prob_bucket(options[rank].first);
                seen[a][b][c] += 1.0;
                hit[a][b][c] += ids[options[rank].second] == next[place] ? 1.0 : 0.0;
            }
            const int32_t* right = std::find(ids, ids + l.top_k, next[place]);
            if (right == ids + l.top_k) return;
            before = static_cast<uint32_t>(right - ids);
        }
    }
    // A cell with few words leans on the same rank and sureness over all places.
    Odds odds() const {
        Odds o{};
        for (int b = 0; b < Odds::kRanks; ++b)
            for (int c = 0; c < Odds::kProbs; ++c) {
                double h = 0.5, n = 1.5;
                for (int a = 0; a < Odds::kPlaces; ++a) h += hit[a][b][c], n += seen[a][b][c];
                for (int a = 0; a < Odds::kPlaces; ++a)
                    o.p[a][b][c] = static_cast<float>((hit[a][b][c] + 8.0 * h / n) / (seen[a][b][c] + 8.0));
            }
        return o;
    }
};

// One pass over two slots, by its tokens in all. The words are the text's own; how many are kept is drawn.
std::vector<Mean> shared_checks(ForwardPassBase& fp, ggml_backend_sched_t sched, const Tokens& text, size_t vocab, qinf::TemperatureSampler& sampler) {
    const std::vector<std::string> no_words;
    const int half = static_cast<int>(text.size()) / 2;
    std::array<int, 2> at = {kStart / 2, half + kStart / 2};   // two chats of 2,048 tokens and more
    for (uint32_t s = 0; s < 2; ++s) {
        const int from = s ? half : 0;
        for (int i = from; i < at[s]; i += kChunk) fp.feed_tokens({text.begin() + i, text.begin() + std::min(at[s], i + kChunk)}, s, sched, i - from);
    }
    std::mt19937 rng(7);
    std::vector<Mean> out(static_cast<size_t>(kWidest) + 1);
    const int rounds = kSharedRounds + kWarm;
    for (int done = 0; done < rounds && at[0] + kWidest < half && at[1] + kWidest < static_cast<int>(text.size()); ++done) {
        const int total = 2 + done % (kWidest - 1);   // every width as often as the others
        const int first = std::uniform_int_distribution<int>(1, total - 1)(rng);
        const std::array<int, 2> n = {first, total - first};
        std::vector<ForwardPassBase::VerifyRequest> ask;
        std::vector<uint32_t> keep;
        for (uint32_t s = 0; s < 2; ++s) {
            ask.push_back({s, {text.begin() + at[s], text.begin() + at[s] + n[s]}});
            keep.push_back(std::uniform_int_distribution<uint32_t>(1, static_cast<uint32_t>(n[s]))(rng));
        }
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> l = fp.verify_batch(ask, sched);
        for (int s = 0, row0 = 0; s < 2; row0 += n[s], ++s)
            for (int i = row0; i < row0 + static_cast<int>(keep[s]); ++i) {
                std::vector<float> row(l.begin() + static_cast<std::ptrdiff_t>(i * vocab), l.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
                sampler.sample(row, {}, no_words);
            }
        fp.commit_batch(keep, sched);
        if (done >= kWarm) out[static_cast<size_t>(total)].add(ms_since(t0));
        for (int s = 0; s < 2; ++s) at[s] += static_cast<int>(keep[s]);
    }
    return out;
}

int run(int argc, char** argv) {
    const Args args = parse(argc, argv);
    const uint32_t ctx = static_cast<uint32_t>(kStart + args.rounds * 8 + 64);

    register_builtin_models();
    Model model;
    model.load_metadata(args.model);
    const ModelMetadata& meta = model.get_metadata();
    if (args.expert_gb > 0.0) {
        qinf::engine::ExpertStreamingRequest q;
        q.gb = args.expert_gb;
        q.ctx_per_slot = ctx;
        q.kv_type = stored_kv_type(meta.architecture, GGML_TYPE_F32);
        q.flags.speculative = q.flags.draft_model = q.flags.drafters_supported = true;
        q.flags.speculative_mode = "dflash";
        if (const std::string refusal = qinf::engine::expert_streaming_prepare(model, q); !refusal.empty()) throw std::runtime_error(refusal);
    }
    model.load_tensors();
    ggml_backend_sched_t sched = model.get_scheduler();

    // As the server holds them: F16 rows where the recipe takes them, fused attention.
    auto fp = create_forward_pass(model, &meta, ctx, 1, stored_kv_type(meta.architecture, GGML_TYPE_F16));
    if (fp->supports_flash_attn()) fp->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
    auto* taps   = dynamic_cast<IFeatureTaps*>(fp.get());
    auto* lister = dynamic_cast<IShortList*>(fp.get());
    if (!fp->supports_copy_speculation() || !taps)
        throw std::runtime_error("--model: architecture expected one that checks a drafter's guesses, actual '" + meta.architecture + "'");
    std::unique_ptr<ShortListFile> list;
    if (!args.short_list.empty()) {
        if (!lister) throw std::runtime_error("--short-list: architecture expected one that checks with a short list, actual '" + meta.architecture + "'");
        list = std::make_unique<ShortListFile>(args.short_list, model.get_backend_metal(), model.get_output_weight());
        lister->set_short_list(list->head());
    }
    Dflash2Drafter drafter(args.drafter, model, 1);
    if (list) drafter.set_short_list(list->head());
    taps->enable_feature_taps(drafter.config().tap, drafter.config().target_layers, drafter.ring_rows());
    qinf::engine::reserve_worst_case(*fp, sched, 1, ctx);
    drafter.reserve(*taps->feature_ring());
    std::unique_ptr<DecodeGraphCache> cache;   // a recipe without kept decode graphs builds each step
    if (fp->supports_persistent_decode()) {
        enable_persistent_decode(fp.get());
        cache = std::make_unique<DecodeGraphCache>(model, fp.get());
        qinf::engine::reserve_decode_headroom(*fp, cache->scheduler(), 1, ctx);
    }
    fp->reserve_verify_staging();

    const Tokenizer tokenizer(&meta);
    const size_t vocab = meta.vocab_size;
    qinf::TemperatureSampler sampler(1.0f, 1.0f, 64, 20, 0.95f, 0.05f);
    sampler.seed(1);
    const std::vector<std::string> no_words;
    std::mt19937 rng(5);
    std::vector<Mean> of_width(static_cast<size_t>(kWidest) + 1);
    Mean drafting;
    OddsCount options;
    bool branches = false;

    const int per_text = (args.rounds + static_cast<int>(args.texts.size()) - 1) / static_cast<int>(args.texts.size());
    for (const std::string& path : args.texts) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("text '" + path + "' expected readable, actual not");
        std::stringstream all;
        all << in.rdbuf();
        const Tokens text = tokenizer.encode(all.str());
        if (static_cast<int>(text.size()) < kStart + 1024)
            throw std::runtime_error("text '" + path + "' expected " + std::to_string(kStart + 1024) + " tokens or more, actual " + std::to_string(text.size()));
        fp->clear_slot(0);
        for (int at = 0; at < kStart; at += kChunk) fp->feed_tokens({text.begin() + at, text.begin() + at + kChunk}, 0, sched, at);
        if (cache) cache->invalidate();
        int at = kStart, done = 0;
        const int end = std::min(static_cast<int>(text.size()), static_cast<int>(ctx)) - kWidest - 1;
        for (; done < per_text && at < end; ++done) {
            const bool counted = done >= kWarm;
            Tokens fed{text[static_cast<size_t>(at)]};
            if (rng() % 3 == 0) {
                const int n = std::uniform_int_distribution<int>(8, kWidest - 1)(rng);
                fed.insert(fed.end(), text.begin() + at + 1, text.begin() + at + 1 + n);
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                const DraftGuess g = drafter.draft(0, fed[0], static_cast<uint32_t>(at), *taps->feature_ring());
                if (counted) drafting.add(ms_since(t0));
                branches = branches || fp->can_verify_branches(0);
                if (!g.lattice.empty()) options.add(g.lattice, text.data() + at + 1, static_cast<size_t>(kWidest));
                const int n = std::uniform_int_distribution<int>(0, static_cast<int>(g.tokens.size()))(rng);
                fed.insert(fed.end(), g.tokens.begin(), g.tokens.begin() + n);
            }
            uint32_t keep = 1;
            while (keep < fed.size() && fed[keep] == text[static_cast<size_t>(at) + keep]) ++keep;

            const auto t0 = std::chrono::steady_clock::now();
            if (fed.size() == 1 && !cache) {
                decode_step(fp.get(), sched, &sampler, fed[0], 0, {}, no_words, static_cast<uint32_t>(vocab), /*force_dense=*/true);
            } else if (fed.size() == 1) {
                ggml_cgraph* gf = cache->step({fed[0]}, {0u}, {at});
                std::vector<float> scores = fp->get_output_logits_for_slot(gf, 0);
                fp->advance_cache(1, 0);
                sampler.sample(scores, {}, no_words);
            } else if (list && lister->can_verify_listed(0, static_cast<uint32_t>(fed.size()))) {
                const auto l = lister->verify_tokens_listed(fed, 0, sched);
                const std::ptrdiff_t w = static_cast<std::ptrdiff_t>(l.scores.size() / fed.size());
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(keep); ++i) {
                    std::vector<float> row(l.scores.begin() + i * w, l.scores.begin() + (i + 1) * w);
                    sampler.sample_sparse(row, {l.ids.begin() + i * w, l.ids.begin() + (i + 1) * w}, {});
                }
                fp->commit_verified(keep, 0, sched);
            } else {
                const std::vector<float> l = fp->verify_tokens(fed, 0, sched);
                for (size_t i = 0; i < keep; ++i) {
                    std::vector<float> row(l.begin() + static_cast<std::ptrdiff_t>(i * vocab), l.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab));
                    sampler.sample(row, {}, no_words);
                }
                fp->commit_verified(keep, 0, sched);
            }
            if (counted) of_width[fed.size()].add(ms_since(t0));
            at += static_cast<int>(keep);
        }
        std::printf("%s: %d rounds, tokens %d to %d\n", path.c_str(), done, kStart, at);
    }
    for (int k = 1; k <= kWidest; ++k)
        if (of_width[static_cast<size_t>(k)].n < kLeast)
            throw std::runtime_error("checks of " + std::to_string(k) + " tokens expected " + std::to_string(kLeast) + " rounds or more, actual " +
                                     std::to_string(of_width[static_cast<size_t>(k)].n) + ": longer texts or more --rounds");

    qinf::server::GuessProfile p;
    p.made_for = {qinf::server::gguf_file_fingerprint(args.model), qinf::server::gguf_file_fingerprint(args.drafter), qinf::server::chip_name(),
                  args.expert_gb, !args.short_list.empty()};
    p.note = args.note;
    p.check_ms = rising(of_width);
    p.drafter_ms = drafting.value();
    if (branches) p.option_odds = options.odds();
    std::vector<Mean> shared;
    if (fp->max_verify_slots() > 1 && !cache) {
        std::ifstream in(args.texts.front());
        std::stringstream all;
        all << in.rdbuf();
        fp.reset();   // its rows first: one pass object in memory
        fp = create_forward_pass(model, &meta, ctx, 2, stored_kv_type(meta.architecture, GGML_TYPE_F16));
        if (fp->supports_flash_attn()) fp->set_attn_impl(ForwardPassBase::AttnImpl::Flash);
        dynamic_cast<IFeatureTaps&>(*fp).enable_feature_taps(drafter.config().tap, drafter.config().target_layers, drafter.ring_rows());
        qinf::engine::reserve_worst_case(*fp, sched, 2, ctx);
        shared = shared_checks(*fp, sched, tokenizer.encode(all.str()), vocab, sampler);
        for (int k = 2; k <= kWidest; ++k)
            if (shared[static_cast<size_t>(k)].n < kLeast)
                throw std::runtime_error("shared checks of " + std::to_string(k) + " tokens expected " + std::to_string(kLeast) +
                                         " rounds or more, actual " + std::to_string(shared[static_cast<size_t>(k)].n) + ": a longer first text");
        const auto by_width = rising(shared);
        std::copy(by_width.begin() + 1, by_width.end(), p.shared_check_ms.emplace().begin());
    }
    qinf::server::write_guess_profile(args.out, p);
    qinf::server::read_guess_profile(args.out);   // what the server will do with it
    const auto prices = p.prices();
    std::printf("tokens   rounds   mean ms   in the profile   plain steps   built in\n");
    for (int k = 1; k <= kWidest; ++k)
        std::printf("%6d %8d %9.1f %16.1f %13.2f %10.2f\n", k, of_width[static_cast<size_t>(k)].n, of_width[static_cast<size_t>(k)].value(),
                    p.check_ms[static_cast<size_t>(k - 1)], prices.check_cost(k), qinf::draft_value::verify_cost(k));
    if (p.shared_check_ms) {
        std::printf("one pass over two chats, tokens in all: ms in the profile\n");
        for (int k = 2; k <= kWidest; ++k) std::printf("%6d %8d %9.1f %16.1f\n", k, shared[static_cast<size_t>(k)].n, shared[static_cast<size_t>(k)].value(), (*p.shared_check_ms)[static_cast<size_t>(k - 2)]);
    }
    std::printf("a drafter pass: %.1f ms = %.2f plain steps\nwritten: %s\n", p.drafter_ms, p.drafter_cost(), args.out.c_str());
    std::fflush(stdout);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "make-guess-profile: %s\n", e.what());
        return 1;
    }
}
