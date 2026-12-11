// tf_logits_dump.cpp — teacher-forced logits of one text, every position.
//
// Purpose: compare two builds of the same model that are NOT expected to be
// bit-identical (a graph reshaped for backend fusion, a kernel bump). Run it
// once per build on the same text file, then compare the two outputs with
// top-1 agreement and the mean KL(before || after) per position.
//
// Usage: tf_logits_dump <model.gguf> <text-file> <out.bin> [--max-tokens N] [--chunk N]
//                       [--capture-routing FILE | --replay-routing FILE]
//
// --capture-routing records the MoE expert selection of every layer and
// position into FILE; --replay-routing pins a later run to those selections.
// Capture on build A and replay on build B removes the discrete expert-flip
// channel, so what is left between the two outputs is the arithmetic of the
// weights (a MoE stack is otherwise chaotic: ~1e-7 can flip one selection).
//
// The text is tokenized with the engine tokenizer (no BOS) and prefilled into
// slot 0 in chunks of --chunk tokens (default 256, so one chunk's logits stay
// at chunk x vocab floats). Each chunk is its own prefill graph with the output
// head on every row (set_slice_prefill_head(false)); the slot's KV and
// recurrent state carry across chunks, so row i is the distribution over token
// i+1 given tokens 0..i. The same chunking runs on both builds.
//
// Output file (little-endian):
//   uint64 n_tokens, uint64 vocab_size, then n_tokens rows of vocab_size float32.
//   Row i predicts token i+1; the last row predicts the token after the text.
//
// Not a unit test: it needs a model file and writes ~n_tokens x vocab x 4 bytes.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "engine/model.h"
#include "../../src/models/model_registry.h"
#include "../../src/loader/tokenizer.h"
#include "../../src/layers/routing_trace.h"

namespace {

// FILE: uint32 top_k, uint32 n_layers, uint64 n_positions, then per layer
// int32 il and n_positions x top_k int32 expert ids.
void save_trace(const RoutingTrace& t, const std::string& path, size_t n_positions, int top_k) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::perror("fopen routing"); std::exit(1); }
    const auto layers = t.per_layer();
    const uint32_t k = static_cast<uint32_t>(top_k);
    const uint32_t nl = static_cast<uint32_t>(layers.size());
    const uint64_t np = n_positions;
    std::fwrite(&k, sizeof(k), 1, f);
    std::fwrite(&nl, sizeof(nl), 1, f);
    std::fwrite(&np, sizeof(np), 1, f);
    for (const auto& kv : layers) {
        const int32_t il = kv.first;
        std::fwrite(&il, sizeof(il), 1, f);
        for (size_t pos = 0; pos < n_positions; ++pos)
            std::fwrite(t.at(il, pos), sizeof(int32_t), static_cast<size_t>(top_k), f);
    }
    std::fclose(f);
}

void load_trace(RoutingTrace& t, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "error: --replay-routing: expected a readable file, got '%s'\n", path.c_str()); std::exit(2); }
    uint32_t k = 0, nl = 0; uint64_t np = 0;
    if (std::fread(&k, sizeof(k), 1, f) != 1 || std::fread(&nl, sizeof(nl), 1, f) != 1 ||
        std::fread(&np, sizeof(np), 1, f) != 1) {
        std::fprintf(stderr, "error: --replay-routing: expected a header, got a short file '%s'\n", path.c_str());
        std::exit(2);
    }
    std::vector<int32_t> ids(k);
    for (uint32_t l = 0; l < nl; ++l) {
        int32_t il = 0;
        if (std::fread(&il, sizeof(il), 1, f) != 1) { std::fprintf(stderr, "error: --replay-routing: short file\n"); std::exit(2); }
        for (uint64_t pos = 0; pos < np; ++pos) {
            if (std::fread(ids.data(), sizeof(int32_t), k, f) != k) { std::fprintf(stderr, "error: --replay-routing: short file\n"); std::exit(2); }
            t.write(il, pos, ids.data(), static_cast<int>(k));
        }
    }
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <text-file> <out.bin> [--max-tokens N] [--chunk N]\n", argv[0]);
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string text_path  = argv[2];
    const std::string out_path   = argv[3];
    size_t max_tokens = 2048;
    size_t chunk      = 256;
    std::string capture_path, replay_path;
    for (int a = 4; a < argc; ++a) {
        const std::string opt = argv[a];
        if (opt == "--capture-routing" && a + 1 < argc) {
            capture_path = argv[++a];
        } else if (opt == "--replay-routing" && a + 1 < argc) {
            replay_path = argv[++a];
        } else if ((opt == "--max-tokens" || opt == "--chunk") && a + 1 < argc) {
            const long v = std::atol(argv[++a]);
            if (v < 1) {
                std::fprintf(stderr, "error: %s: expected >= 1, got %ld\n", opt.c_str(), v);
                return 2;
            }
            (opt == "--max-tokens" ? max_tokens : chunk) = static_cast<size_t>(v);
        } else {
            std::fprintf(stderr, "error: argv[%d]: expected --max-tokens N, --chunk N, --capture-routing FILE or --replay-routing FILE, got '%s'\n", a, opt.c_str());
            return 2;
        }
    }

    std::ifstream in(text_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "error: text-file: expected a readable file, got '%s'\n", text_path.c_str());
        return 2;
    }
    std::stringstream ss;
    ss << in.rdbuf();

    ggml_backend_load_all();
    register_builtin_models();

    Model model;
    model.load_metadata(model_path);
    model.load_tensors();
    const auto& meta = model.get_metadata();
    const uint32_t vocab_size = meta.vocab_size;

    std::vector<int32_t> tokens = model.get_tokenizer()->encode(ss.str());
    if (tokens.size() > max_tokens) tokens.resize(max_tokens);
    if (tokens.size() < 2) {
        std::fprintf(stderr, "error: text-file: expected >= 2 tokens, got %zu\n", tokens.size());
        return 2;
    }

    auto fp = create_forward_pass(model, &meta, static_cast<uint32_t>(tokens.size() + 64), 1, GGML_TYPE_F32);
    fp->set_slice_prefill_head(false);
    if (!capture_path.empty() && !replay_path.empty()) {
        std::fprintf(stderr, "error: routing: expected at most one of --capture-routing / --replay-routing, got both\n");
        return 2;
    }
    RoutingTrace trace;
    if (!capture_path.empty()) fp->set_routing_capture(&trace);
    if (!replay_path.empty()) { load_trace(trace, replay_path); fp->set_routing_replay(&trace); }
    ggml_backend_sched_t sched = model.get_scheduler();

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::perror("fopen"); return 1; }
    const uint64_t n = tokens.size();
    const uint64_t v = vocab_size;
    std::fwrite(&n, sizeof(n), 1, f);
    std::fwrite(&v, sizeof(v), 1, f);

    for (size_t off = 0; off < tokens.size(); off += chunk) {
        const size_t len = std::min(chunk, tokens.size() - off);
        const std::vector<int32_t> piece(tokens.begin() + off, tokens.begin() + off + len);
        const std::vector<float> logits = fp->run_prefill(piece, static_cast<int>(off), 0, sched);
        if (logits.size() != len * vocab_size) {
            std::fprintf(stderr, "error: chunk at %zu: expected %zu logits (%zu rows x vocab %u), got %zu\n",
                         off, len * vocab_size, len, vocab_size, logits.size());
            return 1;
        }
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
    }
    std::fclose(f);
    if (!capture_path.empty()) {
        save_trace(trace, capture_path, tokens.size(), trace.top_k());
    }
    std::fprintf(stderr, "wrote %s: %llu tokens x vocab %u\n", out_path.c_str(),
                 static_cast<unsigned long long>(n), vocab_size);
    return 0;
}
