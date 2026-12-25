#include <iostream>
#include <sys/resource.h>
#include <string>
#include <vector>
#include <memory>
#include <sstream>
#include <inttypes.h>
#include <fstream>
#include "ggml-cpu.h"

#include "ggml.h"
#include "ggml-backend.h"

#include "expert_cache_cli.h"
#include "complete.h"
#include "chat.h"
#include "session_mode.h"
#include "embed_mode.h"

#include "engine/model.h"
#include "../loader/gguf_loader.h"
#include "../loader/tokenizer.h"
#include "../sampling/sampling.h"
#include "../sampling/speculative.h"
#include "../sampling/draft_config.h"
#include "../sampling/vocab_utils.h"
#include "../sampling/grammar_vocab.h"
#include "../state/kv_cache_simple.h"

#include "../models/model_registry.h"


// #include "./tensor_tracer.h"

void debug_computed_tensor(ggml_tensor* tensor, const char* name);
size_t calculate_scratch_size(const ModelMetadata& metadata,
                               size_t max_context_length = 2048,
                               size_t batch_size = 512);

void print_usage(const char* program_name) {
    std::cout << "Qwen-3 Specialized Inference Engine\n\n";
    std::cout << "Usage: " << program_name << " [OPTIONS] MODEL_PATH\n\n";
    std::cout << "Arguments:\n";
    std::cout << "  MODEL_PATH              Path to GGUF model file\n\n";
    std::cout << "Options:\n";
    std::cout << "  -h, --help              Show this help message\n";
    std::cout << "  -p, --prompt PROMPT     Text prompt for generation\n";
    std::cout << "  -v, --verbose           Enable verbose output\n";
    std::cout << "  --run-test              Run the RoPE golden value test and exit\n";
    std::cout << "  -n, --max-tokens N      Maximum tokens to generate (default: 100)\n";
    std::cout << "  -t, --temperature F     Sampling temperature (default: 0.7)\n";
    std::cout << "  --top-k K               Top-K sampling (default: 40)\n";
    std::cout << "  --top-p P               Top-P (nucleus) sampling (default: 0.95)\n";
    std::cout << "  --repeat-penalty F      Repetition penalty (default: 1.1 when sampling; greedy/-t 0 is a true argmax unless this is set)\n";
    std::cout << "  --chat                  Enter interactive chat mode\n";
    std::cout << "  --ctx-size N            KV cache context size in tokens (default: 4096)\n";
    std::cout << "  --vocab-prune-list-path FILE Path to keep_list.bin for vocab pruning\n";
    std::cout << "  --system-prompt TEXT    System prompt TEXT to guide the assistant's behavior in chat mode;\n";
    std::cout << "                          to pass a file's contents: \"$(cat FILE)\"\n";
    std::cout << "  --grammar-file FILE     Path to a GBNF grammar file for constrained sampling\n";
    std::cout << "  --hide-thinking         (chat) Suppress the Gemma 4 thought channel (shown dimmed by default)\n";
    std::cout << "  --log-tokens-to FILE    Append all processed token IDs to a file\n";
    std::cout << "  --speculative [pld|mtp|suffix] Speculative decoding; bare/pld = Prompt Lookup,\n";
    std::cout << "                          mtp = trained NextN head (MTP GGUFs only),\n";
    std::cout << "                          suffix = session-scoped adaptive-length lookup\n";
    std::cout << "                          (qwen4exp: suffix only, as copy speculation)\n";
    std::cout << "  --pld-ngram N           PLD n-gram match size (default: 3)\n";
    std::cout << "  --pld-max-draft K       PLD max draft tokens (default: 5)\n";
    std::cout << "  --mtp-max-draft K       MTP head draft depth per step (default: 1; deeper measured worse)\n";
    std::cout << "  --suffix-max-match N    Suffix: longest n-gram tried first (default: 12)\n";
    std::cout << "  --suffix-min-match N    Suffix: shortest n-gram tried (default: 2)\n";
    std::cout << "  --suffix-max-draft K    Suffix: draft width B (default: 4; qwen4exp: 15)\n";
    std::cout << "  --suffix-max-indexed N  Suffix: cap on indexed session tokens (default: 8192)\n";
    std::cout << "  --suffix-length value|tau  qwen4exp copy drafting: length by expected value (default) or probability cut\n";
    std::cout << "  --persistent-graph      Reuse one decode graph across steps (measured 1.32x on Qwen3.6); token-stable, not byte-identical; Qwen3.5/3.6 + Gemma3. Qwen4: exact-width reuse, bit-identical\n";
    std::cout << "  --mmap-weights          Back weights with the GGUF's mmap'd pages instead of copying them in; byte-identical, removes the ~2x load peak\n";
    std::cout << "  --expert-cache-gb N     MoE models bigger than RAM: keep the experts on the SSD and give them N GB (2^30 bytes) of GPU memory\n";
    std::cout << "                          (per-layer caches + two whole-layer buffers; output identical to a resident run). The whole process stays\n";
    std::cout << "                          within 65% of RAM, or the run is refused. Not with --mmap-weights, --speculative mtp, images or a dense model\n";
    std::cout << "  --flash-attn            Flash attention on prefill AND decode (one fused kernel per attention layer); token-stable, not byte-identical; no attention receipts; all recipes\n";
    std::cout << "  --kv-type <t>           Attention KV cache element type: f32|f16|q8_0|q4_0 (default f32); token-stable, not byte-identical. q8_0/q4_0 REQUIRE --flash-attn\n";
    std::cout << "  --kv-f16                Alias for --kv-type f16 (halves KV memory)\n";
    std::cout << "  --image FILE            (chat) Attach an image to the first user turn\n";
    std::cout << "  --mmproj FILE           Vision projector GGUF (required with --image);\n";
    std::cout << "                          gemma3, gemma4uv or qwen3vl_merger\n";
    std::cout << "  --image-embed-cache DIR (chat) Disk cache for image embeddings; encode each image once per node (ViT skip)\n";
    std::cout << "  --prefix-cache DIR      (chat) Opt-in warm-prefix KV cache; skips re-prefilling a recurring system prompt\n";
    std::cout << "  --image-prefix-cache DIR (chat) Opt-in image-prefix KV cache; skips ViT encode + image-position prefill for a recurring image\n";
    std::cout << "  --save-session FILE     Write a portable session snapshot at the end of the run\n";
    std::cout << "  --save-session-at N     Write the snapshot after N generated tokens instead\n";
    std::cout << "  --load-session FILE     Resume from a snapshot (refused fail-loud on a\n";
    std::cout << "                          model/quant/kernel-path or KV-dtype mismatch)\n";
    std::cout << "  --embed                 Embedding model (e.g. EmbeddingGemma-2): print one L2-normalised\n";
    std::cout << "                          vector per text as JSONL instead of generating; input -p TEXT\n";
    std::cout << "                          or --embed-in FILE; works with --flash-attn, --ctx-size\n";
    std::cout << "  --embed-in FILE         (embed) One text per line\n";
    std::cout << "  --embed-out FILE        (embed) Write the JSONL here instead of stdout\n";
    std::cout << "\n";
    std::cout << "Examples:\n";
    std::cout << "  " << program_name << " model.gguf -p \"Hello, how are you?\"\n";
    std::cout << "  " << program_name << " model.gguf --chat\n";
    std::cout << "  " << program_name << " model.gguf --chat --speculative\n";
    std::cout << "  " << program_name << " -v -n 50 -p \"Explain quantum computing\" model.gguf\n";
    std::cout << "  " << program_name << " embeddinggemma-2.gguf --embed --embed-in texts.txt --embed-out vectors.jsonl\n";
}

// Fail-loud argument errors.  The CLI's argument loop is a module boundary:
// every rejection names the parameter, then what was expected, then what was
// actually given (CLAUDE.md error contract, src/qinf_error.h).
//
// Why this exists: the loop used to end at `else if (args.model_path.empty())`
// with no final else, so an argument that matched nothing was SILENTLY
// DROPPED.  Measured cost, 2026-09-10: a verification run passed `--temp 0`
// meaning greedy decoding.  The real flag is `-t` / `--temperature`; `--temp`
// and its `0` were both swallowed, the run sampled at the default 0.7 with a
// random seed, and the resulting text difference was nearly attributed to the
// change under test.  A typo must cost one line of stderr, not one debugging
// session.
static bool missing_value(const std::string& flag, const char* prog) {
    std::cerr << flag << ": expected a value, actual: end of arguments\n"
              << "Run '" << prog << " --help' for the list of options."
              << std::endl;
    return false;
}

static bool unknown_option(const std::string& arg, const char* prog) {
    std::cerr << "argument: expected a known flag or the MODEL_PATH positional, "
              << "actual '" << arg << "'\n"
              << "Run '" << prog << " --help' for the list of options."
              << std::endl;
    return false;
}

bool parse_args(int argc, char** argv, CliArgs& args) {
    if (argc < 2) {
        return false;
    }
    
    int i = 1;
    while (i < argc) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            args.help = true;
            return true;
        } else if (arg == "--run-test") {
            args.run_test = true;
            return true; // No further args needed for test
        } else if (arg == "-v" || arg == "--verbose") {
            args.verbose = true;
        } else if (arg == "-n" || arg == "--max-tokens") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.max_tokens = std::stoi(argv[++i]);
        } else if (arg == "-t" || arg == "--temperature") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.temperature = std::stof(argv[++i]);
        } else if (arg == "--top-k") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.top_k = std::stoi(argv[++i]);
        } else if (arg == "--top-p") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.top_p = std::stof(argv[++i]);
        } else if (arg == "--repeat-penalty") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.repetition_penalty = std::stof(argv[++i]);
            args.repetition_penalty_set = true;
        } else if (arg == "-p" || arg == "--prompt") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.prompt = argv[++i];
        } else if (arg == "--chat") {
            args.chat_mode = true;
        } else if (arg == "--vocab-prune-list-path") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.vocab_prune_list_path = argv[++i];
        } else if (arg == "--system-prompt") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.system_prompt = argv[++i];
        } else if (arg == "--grammar-file") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.grammar_file = argv[++i];
        } else if (arg == "--hide-thinking") {
            args.show_thinking = false;
        } else if (arg == "--log-tokens-to") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.token_log_path = argv[++i];
        } else if (arg == "--ctx-size") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.context_length = std::stoi(argv[++i]);
        } else if (arg == "--speculative") {
            args.speculative = true;
            // Optional mode argument: bare --speculative == pld (back-compat).
            if (i + 1 < argc && (std::string(argv[i + 1]) == "pld" ||
                                 std::string(argv[i + 1]) == "mtp" ||
                                 std::string(argv[i + 1]) == "suffix" ||
                                 std::string(argv[i + 1]) == "dflash")) {
                args.speculative_mode = argv[++i];
            }
            if (args.speculative_mode == "dflash") {
                std::cerr << "--speculative dflash: expected the server (qwenium-server), actual the CLI"
                          << std::endl;
                return false;
            }
        } else if (arg == "--suffix-max-match") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.suffix_max_match_len = std::stoi(argv[++i]);
        } else if (arg == "--suffix-min-match") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.suffix_min_match_len = std::stoi(argv[++i]);
        } else if (arg == "--suffix-max-draft") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.suffix_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--suffix-max-indexed") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.suffix_max_indexed_tokens = (size_t)std::stoul(argv[++i]);
        } else if (arg == "--suffix-length") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.suffix_length = argv[++i];
        } else if (arg == "--mmap-weights") {
            args.mmap_weights = true;
        } else if (arg == "--expert-cache-gb") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.expert_cache_set = true;
            args.expert_cache_gb = std::stod(argv[++i]);
        } else if (arg == "--persistent-graph") {
            args.persistent_graph = true;
        } else if (arg == "--kv-f16") {
            args.kv_type = GGML_TYPE_F16;   // alias, kept so existing invocations work
        } else if (arg == "--kv-type") {
            // The arity check lives INSIDE the branch, not in the condition.
            // As `arg == "--kv-type" && i + 1 < argc` it silently fell through
            // to the positional fallback when given last.
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            const std::string want = argv[++i];
            if (kv_type_from_string(want, &args.kv_type) != KvTypeSupport::Ok) {
                std::cerr << "--kv-type: expected one of " << kv_type_choices()
                          << ", actual '" << want << "'" << std::endl;
                return false;   // parse_args returns bool: `return 1` would mean SUCCESS
            }
        } else if (arg == "--flash-attn") {
            args.flash_attn = true;
        } else if (arg == "--mtp-max-draft") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.mtp_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--pld-ngram") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.pld_ngram_size = std::stoi(argv[++i]);
        } else if (arg == "--pld-max-draft") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.pld_max_draft = std::stoi(argv[++i]);
        } else if (arg == "--image") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.image_path = argv[++i];
        } else if (arg == "--mmproj") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.mmproj_path = argv[++i];
        } else if (arg == "--image-embed-cache") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.image_embed_cache_dir = argv[++i];
        } else if (arg == "--prefix-cache") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.prefix_cache_dir = argv[++i];
        } else if (arg == "--image-prefix-cache") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.image_prefix_cache_dir = argv[++i];
        } else if (arg == "--save-session") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.save_session_path = argv[++i];
        } else if (arg == "--load-session") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.load_session_path = argv[++i];
        } else if (arg == "--save-session-at") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.save_session_at = std::stoi(argv[++i]);
        } else if (arg == "--embed") {
            args.embed = true;
        } else if (arg == "--embed-in") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.embed_in_path = argv[++i];
        } else if (arg == "--embed-out") {
            if (i + 1 >= argc) return missing_value(arg, argv[0]);
            args.embed_out_path = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            // Anything flag-shaped that matched nothing above is a typo or a
            // flag this build does not have.  Checked BEFORE the positional
            // fallback so a mistyped flag can never be taken for MODEL_PATH.
            // No bare "-" or "--" sentinel exists in this parser, so rejecting
            // every leading-dash argument is safe.
            return unknown_option(arg, argv[0]);
        } else if (args.model_path.empty()) {
            args.model_path = arg;
        } else {
            std::cerr << "MODEL_PATH: expected exactly one positional path, "
                      << "actual a second one '" << arg << "' (already have '"
                      << args.model_path << "')\n"
                      << "Run '" << argv[0] << " --help' for the list of options."
                      << std::endl;
            return false;
        }
        i++;
    }
    
    return args.run_test || !args.model_path.empty();
}

void limit_memory(size_t max_bytes) {
    struct rlimit rl;
    rl.rlim_cur = rl.rlim_max = max_bytes;
    if (setrlimit(RLIMIT_AS, &rl) == -1) { // Not working on MacOS
        perror("setrlimit failed (virtual memory)");
        // Continue anyway
    } else {
        std::cout << "Virtual memory limited to " << max_bytes / (1024*1024) << " MB\n";
    }
}

// ============================================================================
// Helper: Build verify/rewind lambdas for speculative decoding
// These wrap the forward pass into the interface SpeculativeDecoder expects.
// ============================================================================

int main(int argc, char** argv) {
    // limit_memory(4L * 1024 * 1024 * 1024);  // 4 GB limit
    std::cout << "Qwen-3 Specialized Inference Engine v0.1.0\n" << std::endl;
    
    CliArgs args;
    if (!parse_args(argc, argv, args) || args.help) {

        print_usage(argv[0]);
        return args.help ? 0 : 1;
    }

    if (args.verbose) {
        std::cout << "Verbose mode enabled" << std::endl;
        std::cout << "Model path: " << args.model_path << std::endl;
        std::cout << "Max tokens: " << args.max_tokens << std::endl;
        std::cout << "Temperature: " << args.temperature << std::endl;
        if (args.speculative) {
            std::cout << "Speculative decoding (PLD): enabled"
                      << " ngram=" << args.pld_ngram_size
                      << " max_draft=" << args.pld_max_draft << std::endl;
        }
    }


    // A quantized KV cache is readable ONLY by the flash attention kernel: the
    // materialized path transposes V (ggml_permute + ggml_cont), which moves the
    // block dimension of a quantized type out of position, and Metal's CPY/CONT
    // has no quantized source case -- so the node would take ggml's silent CPU
    // fallback (docs/architecture.md section 3) instead of failing. Refuse it here,
    // before any weights are loaded, rather than degrade quietly.
    if (kv_type_is_quantized(args.kv_type) && !args.flash_attn) {
        std::cerr << kv_type_requires_flash_refusal(args.kv_type) << std::endl;
        return 1;
    }

    // --embed: refuse a flag the embedding would silently ignore, and an
    // --embed-in / --embed-out without --embed, before any weights load.
    if (args.embed) {
        const std::string refusal = embed_mode_refusal(args);
        if (!refusal.empty()) {
            std::cerr << refusal << std::endl;
            return 1;
        }
    } else if (!args.embed_in_path.empty() || !args.embed_out_path.empty()) {
        std::cerr << (args.embed_in_path.empty() ? "--embed-out" : "--embed-in")
                  << ": expected together with --embed, actual: --embed absent" << std::endl;
        return 1;
    }

 ggml_log_set([](ggml_log_level level, const char * text, void * user_data) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fprintf(stderr, "%s", text);
    }
    (void)user_data;
}, nullptr);

    ggml_backend_load_all();
    
    // Initialize and load model
    Model model;
    // Must precede load_tensors(): it selects the weight-buffer strategy.
    model.set_mmap_weights(args.mmap_weights);
    try {
        register_builtin_models();
        // --mmproj signals the vision pipeline: allow a checkpoint carrying
        // image-placeholder tokens instead of refusing it as multimodal-only.
        model.load_metadata(args.model_path, /*allow_multimodal=*/!args.mmproj_path.empty());
        model.print_metadata();
        model.set_load_mtp_head(args.speculative && args.speculative_mode == "mtp");
        // --expert-cache-gb: every refusal with its numbers, before any weights load.
        if (const std::string refusal = expert_cache_prepare(model, args); !refusal.empty()) {
            std::cerr << refusal << std::endl;
            return 1;
        }
        model.load_tensors();
    } catch (const GGUFLoadError& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "An unexpected error occurred: " << e.what() << std::endl;
        return 1;
    }

    // --- Grammar Setup ---
    std::unique_ptr<qinf::GrammarVocab> grammar;
    if (!args.grammar_file.empty()) {
        std::ifstream file(args.grammar_file);
        if (!file) {
            std::cerr << "Error: Could not open grammar file: " << args.grammar_file << std::endl;
            return 1;
        }
        std::string grammar_str((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

        grammar = qinf::GrammarVocab::parse_impl(grammar_str);
        if (!grammar) {
            std::cerr << "Error: Failed to parse grammar file." << std::endl;
            return 1;
        }
        std::cout << "Successfully loaded and parsed grammar from: " << args.grammar_file << std::endl;
    }

    // --- Token Logging Setup ---
    std::ofstream token_log_file;
    if (!args.token_log_path.empty()) {
        token_log_file.open(args.token_log_path, std::ios::app);
        if (!token_log_file) {
            std::cerr << "Warning: Could not open token log file: " << args.token_log_path << std::endl;
        }
    }

    auto log_token = [&](int32_t id) {
        if (token_log_file.is_open()) {
            token_log_file << id << "\n" << std::flush;
        }
    };

    auto log_tokens = [&](const std::vector<int32_t>& ids) {
        if (token_log_file.is_open()) {
            for (int32_t id : ids) {
                token_log_file << id << "\n";
            }
            token_log_file << std::flush;
        }
    };

    // --- Speculative Decoder Setup (shared by both modes) ---
    // PLD is disabled when grammar is active (grammar needs per-token validation)
    bool use_speculative = args.speculative && !grammar;
    std::unique_ptr<qinf::SpeculativeDecoder> spec;
    if (use_speculative && args.speculative_mode == "pld") {
        qinf::PromptLookupConfig pld_config;
        pld_config.ngram_size = args.pld_ngram_size;
        pld_config.max_draft = args.pld_max_draft;
        spec = std::make_unique<qinf::SpeculativeDecoder>(
            pld_config, (int)model.get_metadata().vocab_size);
        std::cout << "Prompt Lookup Decoding enabled (ngram=" << pld_config.ngram_size
                  << ", max_draft=" << pld_config.max_draft << ")" << std::endl;
    }
    // --speculative suffix: SuffixDecoding is a pure function of token
    // history like PLD (no forward pass needed to build it), so — unlike
    // mtp — it's constructed here rather than deferred to run_complete. This
    // sits above the try{} that wraps generation (below), so a bad
    // --suffix-* value (fail-loud in SuffixDecoding's ctor) must be caught
    // here explicitly, or it would abort the process instead of exiting 1
    // with a message — the MTP validation path gets this for free because
    // its construction lives inside run_complete's try block.
    if (use_speculative && args.speculative_mode == "suffix") {
        try {
            const qinf::SuffixDecodingConfig suffix_config = qinf::suffix_decoding_config_from_flags(
                args.suffix_max_match_len, args.suffix_min_match_len, args.suffix_max_draft,
                args.suffix_max_indexed_tokens);
            spec = std::make_unique<qinf::SpeculativeDecoder>(
                std::make_unique<qinf::SuffixDecodingDraft>(suffix_config),
                (int)model.get_metadata().vocab_size);
            std::cout << "Suffix Decoding enabled (match_len=" << suffix_config.min_match_len
                      << ".." << suffix_config.max_match_len
                      << ", max_draft=" << suffix_config.max_draft
                      << ", indexed_tokens<=" << suffix_config.max_indexed_tokens << ")"
                      << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "Error configuring --speculative suffix: " << e.what() << std::endl;
            return 1;
        }
    }
    // --speculative mtp: the MtpDraft source needs the forward pass (the head
    // lives on the recipe), which run_complete constructs — so the MTP-backed
    // SpeculativeDecoder is built there, not here. spec stays null.
    if (args.speculative && grammar) {
        std::cout << "Note: Speculative decoding disabled (incompatible with grammar constraints)" << std::endl;
    }

    // --- Start of Generation ---
    //
    // The load path above has its own try/catch; this one covers the RUN. A
    // backend compute failure (engine/graph_compute.h — in practice a Metal
    // command-buffer failure, usually GPU OOM) throws from deep inside decode,
    // and without this it would leave main() and std::terminate with no
    // diagnosis. Report it and exit non-zero, so a script can tell a failed run
    // from a short one.
    try {
        // --- L1 portable session: save or resume a snapshot (Phase 2) ---
        if (args.embed) {
            return run_embed(model, args);
        }
        int rc = 0;
        if (!args.load_session_path.empty() || !args.save_session_path.empty()) {
            rc = run_session(model, args, grammar, log_token);
        } else if (args.chat_mode) {
            run_chat(model, args, grammar, spec.get(), use_speculative, log_token, log_tokens);
        } else if (!args.prompt.empty()) {
            rc = run_complete(model, args, grammar, spec.get(), use_speculative, log_token, log_tokens);
        } else {
            std::cout << "\nModel loaded successfully. Provide a prompt to start generation.";
        }
        // --expert-cache-gb: what the store did, and that its memory is what it allocated.
        if (const std::string bad = expert_cache_report(model); !bad.empty()) {
            std::cerr << bad << std::endl;
            return 1;
        }
        return rc;
    } catch (const std::exception& e) {
        std::cerr << "\nError during generation: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}

void llama_log_set(ggml_log_callback log_callback, void * user_data) {
    ggml_log_set(log_callback, user_data);
}



// Calculate scratch buffer size based on model architecture
size_t calculate_scratch_size(const ModelMetadata& metadata, 
                               size_t max_context_length,
                               size_t batch_size) {
    // Base calculation: scales with layers, hidden dimensions, and batch
    size_t hidden = metadata.embedding_length;
    size_t layers = metadata.block_count;
    size_t ffn_intermediate = metadata.feed_forward_length;

    // Estimate intermediate tensor memory (attention + FFN activations)
    // Attention: Q, K, V matrices + attention scores
    size_t attention_mem = hidden * hidden * batch_size * 3; // Q, K, V
    attention_mem += metadata.attention_head_count * batch_size * batch_size; // attention scores
    
    // FFN: intermediate expansion (typically 4x hidden size)
    size_t ffn_mem = 2 * hidden * ffn_intermediate * batch_size; // gate & up
    ffn_mem += ffn_intermediate * hidden * batch_size; // down
    
    // Per-layer memory
    size_t per_layer = (attention_mem + ffn_mem) * sizeof(float);
    
    // Total for all layers
    size_t total = per_layer * layers;
    
    // Add graph overhead and other intermediate tensors (~20% overhead)
    total = (total * 12) / 10;
    
    // Minimum 256MB for small models
    size_t min_scratch = 256ULL * 1024 * 1024;
    
    return std::max(total, min_scratch);
}