/**
 * test_tokenizer_muse.cpp — the `inkling2` pre-tokenizer of Muse Glimmer:
 * GPT-4o's segmentation (o200k) plus `ignore_merges` (llama-vocab.cpp,
 * tokenizer_pre "inkling2").
 *
 * The toy vocabulary holds single bytes and no merges, except one whole-word
 * entry per expected pre-token: with ignore_merges a pre-token that is an entry
 * comes out as that one id, so the ids show where the text was cut. The last
 * test checks the real vocabulary against llama.cpp.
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

// GPT-2's byte-level spelling, as a vocabulary stores its entries.
std::string mapped(const std::string& raw) {
    std::string out;
    for (const char ch : raw) {
        const unsigned c = static_cast<unsigned char>(ch);
        unsigned u = c;
        const bool same = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174;
        if (!same) u = c <= 32 ? 256 + c : c <= 160 ? 256 + 33 + (c - 127) : 256 + 67;
        if (u < 128) { out += static_cast<char>(u); continue; }
        out += static_cast<char>(0xC0 | (u >> 6));
        out += static_cast<char>(0x80 | (u & 0x3F));
    }
    return out;
}

// Encodes the concatenation of `pieces` and expects exactly these cuts.
void expect_cuts(const std::vector<std::string>& pieces) {
    ModelMetadata m;
    m.tokenizer_type = "gpt2";
    m.tokenizer_pre  = "inkling2";
    std::string text;
    std::vector<int32_t> want;
    for (int b = 0; b < 256; ++b) m.id_to_token.push_back(mapped(std::string(1, static_cast<char>(b))));
    for (const std::string& p : pieces) {
        text += p;
        if (p.size() == 1) { want.push_back(static_cast<unsigned char>(p[0])); continue; }
        want.push_back(static_cast<int32_t>(m.id_to_token.size()));
        m.id_to_token.push_back(mapped(p));
    }
    m.id_to_token.push_back("<|eot|>");
    m.token_types.assign(m.id_to_token.size(), TokenType::NORMAL);
    m.token_types.back() = TokenType::CONTROL;
    m.eos_token_id = static_cast<int32_t>(m.id_to_token.size()) - 1;
    m.vocab_size   = m.id_to_token.size();
    Tokenizer t(&m);
    EXPECT_EQ(t.encode(text), want) << "text: " << text;
    EXPECT_EQ(t.decode(want), text);
}

} // namespace

// Words split where lower case turns to upper; a run of capitals keeps the
// capital that starts the next word ("HTTPResponse" is one pre-token: upper*
// lower+ takes all of it).
TEST(MuseTokenizer, WordsSplitByCase) {
    expect_cuts({"get", "HTTPResponse", "Code"});
    expect_cuts({"SCREAMING", "_SNAKE", " camel", "Case"});
    expect_cuts({"\xC3\x9C" "bergr\xC3\xB6\xC3\x9F" "e", " \xC3\x96" "l"});   // Übergröße Öl
}

// Letters without case (Farsi here) join either side and never split.
TEST(MuseTokenizer, CaselessLettersStayTogether) {
    expect_cuts({"\xD8\xB3\xD8\xAE\xD9\x86", " \xD8\xB1\xD8\xA7"});           // سخن را
}

// Capitals followed by a caseless letter or a mark: upper* gives one back to lower+.
TEST(MuseTokenizer, BacktracksToTheLastCaselessLetter) {
    expect_cuts({"AB\xD8\xB3", "CD"});    // "ABس" then "CD"
    expect_cuts({"X\xCC\x88", "Y"});      // X + combining diaeresis, then Y
}

TEST(MuseTokenizer, ContractionsStayOnTheWord) {
    expect_cuts({"DON'T", " don't", " We'll"});
    expect_cuts({"o", "'clock"});         // not a contraction: ' is the prefix
}

TEST(MuseTokenizer, DigitsInThrees) {
    expect_cuts({"123", "456", "7", ".", "89"});
}

// Punctuation takes one space before it and newlines or slashes after it.
TEST(MuseTokenizer, PunctuationAndSpace) {
    expect_cuts({"x", " ==", " y", ";\n\n//\n", "z"});
    expect_cuts({"a", " ", " b", " \n\n", "  ", " c", " "});
}

TEST(MuseTokenizer, SpecialTokensStayWhole) {
    ModelMetadata m;
    m.tokenizer_type = "gpt2";
    m.tokenizer_pre  = "inkling2";
    m.id_to_token    = {"h", "i", "<", "|", "<|eot|>"};
    m.token_types    = {TokenType::NORMAL, TokenType::NORMAL, TokenType::NORMAL,
                        TokenType::NORMAL, TokenType::CONTROL};
    m.eos_token_id   = 4;
    m.vocab_size     = m.id_to_token.size();
    Tokenizer t(&m);
    EXPECT_EQ(t.encode("hi<|eot|>h<|"), (std::vector<int32_t>{0, 1, 4, 0, 2, 3}));
}

// ── The real vocabulary against llama.cpp ────────────────────────────────────
// Metadata only, no weights. Self-skips without MUSE_MODEL_PATH.
TEST(MuseTokenizer, RealVocabMatchesLlamaCpp) {
    const char* path = std::getenv("MUSE_MODEL_PATH");
    if (!path || !*path) GTEST_SKIP() << "MUSE_MODEL_PATH not set";
    register_builtin_models();
    Model model;
    model.load_metadata(path);
    const ModelMetadata& meta = model.get_metadata();
    ASSERT_EQ(meta.tokenizer_pre, "inkling2");
    Tokenizer t(&meta, lookup_tokenizer_config(meta.architecture));

    std::ifstream f(QINF_TEST_FIXTURES_DIR "/tokenizer/muse_llamacpp.txt");
    ASSERT_TRUE(f) << "fixture muse_llamacpp.txt expected readable";
    std::string line, text;
    int checked = 0;
    while (std::getline(f, line)) {
        if (line.rfind("text ", 0) == 0) {
            text.clear();
            for (size_t i = 5; i < line.size(); ++i) {
                if (line[i] != '\\' || i + 1 == line.size()) { text += line[i]; continue; }
                const char c = line[++i];
                text += c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c;
            }
        } else if (line.rfind("tokens ", 0) == 0) {
            std::istringstream ss(line.substr(7));
            size_t n; ss >> n;
            std::vector<int32_t> want(n);
            for (auto& id : want) ss >> id;
            EXPECT_EQ(t.encode(text), want) << "text: " << text;
            EXPECT_EQ(t.decode(want), text);
            ++checked;
        }
    }
    EXPECT_EQ(checked, 16);
}
