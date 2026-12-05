/**
 * test_tokenizer_qwen4.cpp — the `qwen4` pre-tokenizer: Qwen35 segmentation
 * plus `ignore_merges` (llama-vocab.cpp, tokenizer_pre "qwen4"; Qwen4 is
 * tiktoken-encoded).
 *
 * ignore_merges: a pre-token that is already a vocabulary entry is emitted as
 * that one id, without BPE. A tiktoken vocabulary has whole-word entries the
 * merges list does not reach, and BPE alone splits those words.
 *
 * The first four tests use a toy vocabulary (no model file); the last checks
 * the real Qwen4 vocabulary against llama.cpp.
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/model.h"
#include "../../src/loader/tokenizer.h"
#include "../../src/models/model_registry.h"

namespace {

// GPT-2 byte-level spelling of ' ' (byte 0x20 → U+0120).
const std::string SP = "\xC4\xA0";

// "hello" is a whole-word entry with NO merge path to it: the only merge is
// "h e". "Ġworld" is reachable by merges, so both modes agree on it.
ModelMetadata toy(const std::string& pre) {
    ModelMetadata m;
    m.tokenizer_type = "gpt2";
    m.tokenizer_pre  = pre;
    const std::vector<std::string> vocab = {
        "h", "e", "l", "o", SP, "w", "r", "d",      // 0..7
        "he",                                       // 8
        "hello",                                    // 9
        SP + "w", SP + "wo", SP + "wor", SP + "worl", SP + "world",  // 10..14
        "<|endoftext|>",                            // 15
    };
    m.id_to_token = vocab;
    m.token_types.assign(vocab.size(), TokenType::NORMAL);
    m.token_types[15] = TokenType::CONTROL;
    m.merges = {"h e",
                SP + " w", SP + "w o", SP + "wo r", SP + "wor l", SP + "worl d"};
    m.eos_token_id = 15;
    m.vocab_size   = m.id_to_token.size();
    return m;
}

const int32_t H = 0, E = 1, L = 2, O = 3, HE = 8, HELLO = 9, SP_WORLD = 14, EOT = 15;

} // namespace

// Without ignore_merges ("qwen35"), BPE cannot reach "hello": h+e merge, the
// rest stay bytes. This is the behaviour a Qwen4 vocab must NOT get.
TEST(Qwen4Tokenizer, Qwen35PreRunsBpeOnly) {
    ModelMetadata m = toy("qwen35");
    Tokenizer t(&m);
    EXPECT_EQ(t.encode("hello"), (std::vector<int32_t>{HE, L, L, O}));
}

// "qwen4": the whole pre-token is a vocab entry, so it is one id.
TEST(Qwen4Tokenizer, WholeWordEntryWins) {
    ModelMetadata m = toy("qwen4");
    Tokenizer t(&m);
    EXPECT_EQ(t.encode("hello"), (std::vector<int32_t>{HELLO}));
}

// A pre-token that is not a vocab entry still goes through BPE.
TEST(Qwen4Tokenizer, NonEntryFallsBackToBpe) {
    ModelMetadata m = toy("qwen4");
    Tokenizer t(&m);
    EXPECT_EQ(t.encode("hell"), (std::vector<int32_t>{HE, L, L}));
    EXPECT_EQ(t.encode("oh"), (std::vector<int32_t>{O, H}));
}

// Qwen35 segmentation still applies: " world" is its own pre-token (looked up
// by its byte-level spelling "Ġworld"), and special tokens stay whole.
TEST(Qwen4Tokenizer, SegmentationAndSpecials) {
    ModelMetadata m = toy("qwen4");
    Tokenizer t(&m);
    EXPECT_EQ(t.encode("hello world"), (std::vector<int32_t>{HELLO, SP_WORLD}));
    EXPECT_EQ(t.encode("hello<|endoftext|>"), (std::vector<int32_t>{HELLO, EOT}));
    EXPECT_EQ(t.decode(std::vector<int32_t>{HELLO, SP_WORLD}), "hello world");
}

// ── The real Qwen4 vocabulary against llama.cpp ──────────────────────────────
// tests/fixtures/tokenizer/qwen4_llamacpp.txt: llama-tokenize (b13015, --no-bos
// --ids, specials parsed) on Qwen4-35B-A3B UD-Q2_K_XL — chat markers, tool-call
// XML, long words, multi-byte text, digits. Metadata only: no weights loaded.
// Self-skips without QWEN4_MODEL_PATH (the -00001-of-N shard).
TEST(Qwen4Tokenizer, RealVocabMatchesLlamaCpp) {
    const char* path = std::getenv("QWEN4_MODEL_PATH");
    if (!path || !*path) GTEST_SKIP() << "QWEN4_MODEL_PATH not set";
    register_builtin_models();
    Model model;
    model.load_metadata(path);
    const ModelMetadata& meta = model.get_metadata();
    ASSERT_EQ(meta.tokenizer_pre, "qwen4");
    Tokenizer t(&meta, lookup_tokenizer_config(meta.architecture));

    std::ifstream f(QINF_TEST_FIXTURES_DIR "/tokenizer/qwen4_llamacpp.txt");
    ASSERT_TRUE(f) << "fixture qwen4_llamacpp.txt expected readable";
    std::string line, text;
    int checked = 0;
    while (std::getline(f, line)) {
        if (line.rfind("text ", 0) == 0) {
            text.clear();
            for (size_t i = 5; i < line.size(); ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    text += line[i + 1] == 'n' ? '\n' : line[i + 1];
                    ++i;
                } else {
                    text += line[i];
                }
            }
        } else if (line.rfind("tokens ", 0) == 0) {
            std::istringstream ss(line.substr(7));
            size_t n; ss >> n;
            std::vector<int32_t> want(n);
            for (auto& id : want) ss >> id;
            EXPECT_EQ(t.encode(text), want) << "text: " << text;
            ++checked;
        }
    }
    EXPECT_EQ(checked, 12);
}
