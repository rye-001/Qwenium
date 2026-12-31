// test_gguf_loader.cpp — PR 2.8
//
// Unit tests for src/loader/: GGUFLoader construction, Tokenizer build,
// and known-answer ASCII round-trip.  No model file required.
//
// Memory baseline: calculate_tensors_memory_size() for Qwen3-0.6B-Q8_0 ≈ 620 MB.
// This is recorded for Phase 4 regression detection, not enforced here.
//
// Run: ./qwen3-loader-tests

#include <gtest/gtest.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../src/loader/gguf_loader.h"
#include "../../src/loader/tokenizer.h"
#include "../../src/models/model_registry.h"

// ── Fixture: minimal byte-level vocabulary ────────────────────────────────────
//
// Mirrors Tokenizer::initialize_byte_mapping() exactly so that
// encode(x) → decode() round-trips any ASCII text without a real model file.
// 256 byte tokens (indices 0–255) + one EOS control token at index 256.
static ModelMetadata make_byte_level_metadata() {
    std::map<int, int> b2u;
    std::set<int> printable;
    for (int i = 33;  i <= 126; ++i) { printable.insert(i); b2u[i] = i; }
    for (int i = 161; i <= 172; ++i) { printable.insert(i); b2u[i] = i; }
    for (int i = 174; i <= 255; ++i) { printable.insert(i); b2u[i] = i; }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!printable.count(b)) b2u[b] = 256 + n++;
    }

    auto to_utf8 = [](int u) -> std::string {
        std::string s;
        if (u < 128) {
            s += static_cast<char>(u);
        } else {
            s += static_cast<char>(0xC0 | (u >> 6));
            s += static_cast<char>(0x80 | (u & 0x3F));
        }
        return s;
    };

    ModelMetadata m;
    m.id_to_token.resize(257);
    m.token_types.resize(257, TokenType::NORMAL);
    for (int b = 0; b < 256; ++b) {
        m.id_to_token[b] = to_utf8(b2u[b]);
    }
    m.id_to_token[256]  = "<|endoftext|>";
    m.token_types[256]  = TokenType::CONTROL;
    m.eos_token_id      = 256;
    m.bos_token_id      = -1;
    m.padding_token_id  = -1;
    return m;
}

// ── Inventory schema tests (PR G1.2) ──────────────────────────────────────────

// Build a minimal ModelMetadata with a synthetic tensor inventory for tests.
// Tensor types and shapes are not exercised here — only required-key presence.
static TensorMetadata fake_tensor(const std::string& name) {
    TensorMetadata t;
    t.name = name;
    t.type = GGML_TYPE_F32;
    t.shape = {1};
    t.offset = 0;
    return t;
}

static ModelMetadata make_complete_gemma_inventory(uint32_t blocks = 2) {
    ModelMetadata m;
    m.architecture = "gemma3";
    m.block_count = blocks;
    m.tensor_inventory["token_embd.weight"] = fake_tensor("token_embd.weight");
    m.tensor_inventory["output_norm.weight"] = fake_tensor("output_norm.weight");
    const std::vector<std::string> per_block = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        "attn_norm.weight", "ffn_norm.weight",
        "attn_q_norm.weight", "attn_k_norm.weight",
        "post_attention_norm.weight", "post_ffw_norm.weight"
    };
    for (uint32_t i = 0; i < blocks; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        for (const auto& t : per_block) {
            m.tensor_inventory[p + t] = fake_tensor(p + t);
        }
    }
    return m;
}

static ModelMetadata make_complete_qwen3_inventory(uint32_t blocks = 2) {
    ModelMetadata m;
    m.architecture = "qwen3";
    m.block_count = blocks;
    m.tensor_inventory["token_embd.weight"] = fake_tensor("token_embd.weight");
    m.tensor_inventory["output_norm.weight"] = fake_tensor("output_norm.weight");
    const std::vector<std::string> per_block = {
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight",
        "ffn_up.weight", "ffn_down.weight"
    };
    for (uint32_t i = 0; i < blocks; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        for (const auto& t : per_block) {
            m.tensor_inventory[p + t] = fake_tensor(p + t);
        }
    }
    return m;
}

TEST(InventorySchema, GemmaCompleteInventoryPasses) {
    register_builtin_models();
    auto m = make_complete_gemma_inventory();
    EXPECT_NO_THROW(validate_inventory_for_architecture(m));
}

TEST(InventorySchema, GemmaMissingGlobalTensorFailsLoudly) {
    register_builtin_models();
    auto m = make_complete_gemma_inventory();
    m.tensor_inventory.erase("output_norm.weight");
    try {
        validate_inventory_for_architecture(m);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("gemma"), std::string::npos) << msg;
        EXPECT_NE(msg.find("output_norm.weight"), std::string::npos) << msg;
    }
}

TEST(InventorySchema, GemmaMissingPerBlockTensorFailsLoudly) {
    register_builtin_models();
    auto m = make_complete_gemma_inventory(3);
    m.tensor_inventory.erase("blk.1.ffn_down.weight");
    try {
        validate_inventory_for_architecture(m);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("blk.1.ffn_down.weight"), std::string::npos) << msg;
    }
}

TEST(InventorySchema, GemmaTiedEmbeddingsAcceptedNoSeparateOutput) {
    register_builtin_models();
    // Gemma reuses token_embd.weight for the LM head — no `output.weight`.
    // Validator must NOT require output.weight.
    auto m = make_complete_gemma_inventory();
    EXPECT_TRUE(m.tensor_inventory.find("output.weight") == m.tensor_inventory.end());
    EXPECT_NO_THROW(validate_inventory_for_architecture(m));
}

TEST(InventorySchema, Qwen3InventoryUnaffectedByDispatch) {
    register_builtin_models();
    auto m = make_complete_qwen3_inventory();
    EXPECT_NO_THROW(validate_inventory_for_architecture(m));
}

TEST(InventorySchema, DispatchUnknownArchitectureFailsLoudly) {
    ModelMetadata m;
    m.architecture = "totally_unknown";
    try {
        validate_inventory_for_architecture(m);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("validate_inventory_for_architecture"), std::string::npos) << msg;
        EXPECT_NE(msg.find("got 'totally_unknown'"), std::string::npos) << msg;
    }
}

// ── Architecture allow-list tests (PR G1.1) ───────────────────────────────────

TEST(Loader, ArchitectureAllowListAcceptsQwen3) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "qwen3";
    EXPECT_NO_THROW(loader.validate_architecture(m));
}

TEST(Loader, ArchitectureAllowListAcceptsQwen2) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "qwen2";
    EXPECT_NO_THROW(loader.validate_architecture(m));
}

TEST(Loader, ArchitectureAllowListAcceptsQwen35) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "qwen35";
    EXPECT_NO_THROW(loader.validate_architecture(m));
}

TEST(Loader, ArchitectureAllowListAcceptsQwen35Moe) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "qwen35moe";
    EXPECT_NO_THROW(loader.validate_architecture(m));
}

TEST(Loader, ArchitectureAllowListAcceptsGemma) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "gemma3";
    EXPECT_NO_THROW(loader.validate_architecture(m));
}

// Both left after 0.1.0: refused by name, not run by another Gemma's recipe.
TEST(Loader, ArchitectureAllowListRefusesGemma1And2) {
    register_builtin_models();
    GGUFLoader loader;
    for (const char* arch : {"gemma", "gemma2"}) {
        ModelMetadata m; m.architecture = arch;
        EXPECT_THROW(loader.validate_architecture(m), GGUFLoadError) << arch;
    }
}

TEST(Loader, ArchitectureAllowListRejectsUnknownWithFailLoudFormat) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "unknown_arch_xyz";
    try {
        loader.validate_architecture(m);
        FAIL() << "expected GGUFLoadError for unknown architecture";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("validate_architecture"), std::string::npos) << msg;
        EXPECT_NE(msg.find("expected one of"), std::string::npos) << msg;
        EXPECT_NE(msg.find("got 'unknown_arch_xyz'"), std::string::npos) << msg;
        EXPECT_NE(msg.find("'gemma3'"), std::string::npos) << msg;
        EXPECT_NE(msg.find("'qwen3'"), std::string::npos) << msg;
    }
}

TEST(Loader, ArchitectureAllowListRejectsEmpty) {
    register_builtin_models();
    GGUFLoader loader;
    ModelMetadata m; m.architecture = "";
    EXPECT_THROW(loader.validate_architecture(m), GGUFLoadError);
}

// ── GGUFLoader build tests ────────────────────────────────────────────────────

TEST(Loader, GGUFLoaderDefaultConstructs) {
    GGUFLoader loader;
    EXPECT_FALSE(loader.is_loaded());
}

TEST(Loader, CreateLoaderFactoryReturnsNonNull) {
    auto loader = create_gguf_loader();
    ASSERT_NE(loader, nullptr);
    EXPECT_FALSE(loader->is_loaded());
}

TEST(Loader, LoadNonexistentPathThrows) {
    GGUFLoader loader;
    EXPECT_THROW(
        loader.load_model("/tmp/qwen_inference_test_nonexistent_loader.gguf"),
        std::exception
    );
}

// ── Tokenizer build tests ─────────────────────────────────────────────────────

TEST(Loader, TokenizerVocabSizeMatchesInput) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);
    EXPECT_EQ(tok.get_vocabulary().size(), 257u);
}

TEST(Loader, TokenizerReportsEOSTokenId) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);
    EXPECT_EQ(tok.get_eos_token_id(), 256);
}

TEST(Loader, TokenizerDecodeEOSReturnsControlString) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);
    // EOS is CONTROL type; decode returns the token string verbatim.
    EXPECT_EQ(tok.decode(256), "<|endoftext|>");
}

// ── Known-answer round-trip tests ─────────────────────────────────────────────
//
// No BPE merges in this vocabulary.  Every ASCII char encodes to exactly one
// byte token and decodes back via the GPT-2 byte mapping.

TEST(Loader, TokenizerRoundTripSingleWord) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);

    const std::string text = "Hello";
    auto ids = tok.encode(text);
    ASSERT_EQ(ids.size(), 5u);  // H e l l o → 5 byte tokens (no merges)
    EXPECT_EQ(tok.decode(ids), text);
}

TEST(Loader, TokenizerRoundTripPhraseWithSpace) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);

    const std::string text = "hello world";
    EXPECT_EQ(tok.decode(tok.encode(text)), text);
}

TEST(Loader, TokenizerRoundTripDigitsAndPunctuation) {
    ModelMetadata meta = make_byte_level_metadata();
    Tokenizer tok(&meta);

    const std::string text = "count 42!";
    EXPECT_EQ(tok.decode(tok.encode(text)), text);
}

// ── GGUFKVBag population tests (real model file) ──────────────────────────────
//
// These tests load the Qwen3.5-0.8B GGUF and verify that raw_kv contains a
// representative sample of scalar keys with values that match the corresponding
// typed fields on ModelMetadata.  Self-skip when QWEN35_MODEL_PATH is unset.

static std::string get_qwen35_model_path_for_loader() {
    const char* p = std::getenv("QWEN35_MODEL_PATH");
    return p ? std::string(p) : "";
}

#define SKIP_IF_NO_QWEN35()                                                \
    do {                                                                   \
        if (get_qwen35_model_path_for_loader().empty()) {                  \
            GTEST_SKIP() << "QWEN35_MODEL_PATH not set, skipping";        \
        }                                                                  \
    } while (0)

// Fixture: loads the model once for all bag tests.
class GGUFKVBagLoaderTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        if (get_qwen35_model_path_for_loader().empty()) return;
        loader_ = std::make_unique<GGUFLoader>();
        loader_->load_model(get_qwen35_model_path_for_loader());
        loader_->extract_metadata(meta_);
    }
    static void TearDownTestSuite() {
        loader_.reset();
    }

    static std::unique_ptr<GGUFLoader> loader_;
    static ModelMetadata meta_;
};
std::unique_ptr<GGUFLoader> GGUFKVBagLoaderTest::loader_ = nullptr;
ModelMetadata GGUFKVBagLoaderTest::meta_;

// uint32 — block_count agrees between typed field and bag.
TEST_F(GGUFKVBagLoaderTest, BlockCountInBagMatchesTypedField) {
    SKIP_IF_NO_QWEN35();
    const std::string key = meta_.architecture + ".block_count";
    ASSERT_TRUE(meta_.raw_kv.contains(key)) << "bag missing " << key;
    EXPECT_EQ(meta_.raw_kv.get_uint32(key), meta_.block_count);
}

// float — rope.freq_base agrees between typed field and bag.
TEST_F(GGUFKVBagLoaderTest, RopeFreqBaseInBagMatchesTypedField) {
    SKIP_IF_NO_QWEN35();
    const std::string key = meta_.architecture + ".rope.freq_base";
    ASSERT_TRUE(meta_.raw_kv.contains(key)) << "bag missing " << key;
    EXPECT_FLOAT_EQ(meta_.raw_kv.get_float(key), meta_.rope_freq_base);
}

// string — tokenizer.ggml.model agrees between typed field and bag.
TEST_F(GGUFKVBagLoaderTest, TokenizerModelInBagMatchesTypedField) {
    SKIP_IF_NO_QWEN35();
    ASSERT_TRUE(meta_.raw_kv.contains("tokenizer.ggml.model"))
        << "bag missing tokenizer.ggml.model";
    EXPECT_EQ(meta_.raw_kv.get_string("tokenizer.ggml.model"), meta_.tokenizer_type);
}

// string — tokenizer.ggml.pre agrees between typed field and bag.
TEST_F(GGUFKVBagLoaderTest, TokenizerPreInBagMatchesTypedField) {
    SKIP_IF_NO_QWEN35();
    ASSERT_TRUE(meta_.raw_kv.contains("tokenizer.ggml.pre"))
        << "bag missing tokenizer.ggml.pre";
    EXPECT_EQ(meta_.raw_kv.get_string("tokenizer.ggml.pre"), meta_.tokenizer_pre);
}

// uint32 (family-specific) — full_attention_interval is present and non-zero in the bag.
TEST_F(GGUFKVBagLoaderTest, FullAttentionIntervalInBag) {
    SKIP_IF_NO_QWEN35();
    const std::string key = meta_.architecture + ".full_attention_interval";
    ASSERT_TRUE(meta_.raw_kv.contains(key)) << "bag missing " << key;
    EXPECT_GT(meta_.raw_kv.get_uint32(key), 0u);
}

// bool (optional) — tokenizer.ggml.add_bos_token, if present, agrees.
TEST_F(GGUFKVBagLoaderTest, AddBosTokenInBagMatchesTypedFieldWhenPresent) {
    SKIP_IF_NO_QWEN35();
    auto v = meta_.raw_kv.get_bool_opt("tokenizer.ggml.add_bos_token");
    if (v.has_value()) {
        EXPECT_EQ(*v, meta_.add_bos_token);
    }
    // Not present in every GGUF — test passes either way.
}

// Tokenizer array keys are NOT in the bag (arrays are excluded by design).
TEST_F(GGUFKVBagLoaderTest, TokenizerArraysNotInBag) {
    SKIP_IF_NO_QWEN35();
    EXPECT_FALSE(meta_.raw_kv.contains("tokenizer.ggml.tokens"))
        << "tokenizer.ggml.tokens is an array and must not be in raw_kv";
    EXPECT_FALSE(meta_.raw_kv.contains("tokenizer.ggml.merges"))
        << "tokenizer.ggml.merges is an array and must not be in raw_kv";
}

// Wrong-type access on a bag entry throws with the correct message shape.
TEST_F(GGUFKVBagLoaderTest, WrongTypeAccessOnBagKeyThrows) {
    SKIP_IF_NO_QWEN35();
    const std::string key = meta_.architecture + ".block_count"; // uint32 in bag
    ASSERT_TRUE(meta_.raw_kv.contains(key));
    try {
        meta_.raw_kv.get_string(key);   // asks for string from a uint32 entry
        FAIL() << "expected std::runtime_error";
    } catch (const std::runtime_error& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("string"), std::string::npos) << msg;
        EXPECT_NE(msg.find("uint32"), std::string::npos) << msg;
    }
}

// ── Unknown tensor type is refused, fail-loud ────────────────────────────────
//
// Regression: Ternary-Bonsai-2-27B-PTQ1_0.gguf declares ggml type 143. Before
// this gate existed, calculate_tensor_bytes() called ggml_type_size(143), whose
// bounds asserts NDEBUG removes, read type_traits[] out of bounds, and reported
// "567 MB" for a 5.9 GB file. ggml aborted later in ggml_new_tensor_impl, but
// only after we had sized memory off that number.

TEST(GGUFTensorTypeGuard, KnownTypesAreAccepted) {
    for (uint32_t t = 0; t < static_cast<uint32_t>(GGML_TYPE_COUNT); ++t) {
        EXPECT_NO_THROW(validate_tensor_type("blk.0.ffn_down.weight", t))
            << "type id " << t << " is inside GGML_TYPE_COUNT and must be accepted";
    }
}

TEST(GGUFTensorTypeGuard, TypeIdAtOrAboveCountIsRefused) {
    EXPECT_THROW(validate_tensor_type("blk.0.ffn_down.weight",
                                      static_cast<uint32_t>(GGML_TYPE_COUNT)),
                 GGUFLoadError);
    EXPECT_THROW(validate_tensor_type("blk.0.ffn_down.weight", 142u), GGUFLoadError);
    EXPECT_THROW(validate_tensor_type("blk.0.ffn_down.weight", 143u), GGUFLoadError);
    EXPECT_THROW(validate_tensor_type("blk.0.ffn_down.weight", 0xFFFFFFFFu),
                 GGUFLoadError);
}

// The message names the slot, the expected range, then the actual value —
// the order the fail-loud contract fixes (CLAUDE.md).
TEST(GGUFTensorTypeGuard, RefusalNamesSlotExpectedActualInThatOrder) {
    try {
        validate_tensor_type("blk.7.attn_qkv.weight", 143u);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        const size_t slot     = msg.find("blk.7.attn_qkv.weight");
        const size_t expected = msg.find("expected");
        const size_t actual   = msg.find("actual");
        ASSERT_NE(slot,     std::string::npos) << msg;
        ASSERT_NE(expected, std::string::npos) << msg;
        ASSERT_NE(actual,   std::string::npos) << msg;
        EXPECT_LT(slot, expected) << msg;
        EXPECT_LT(expected, actual) << msg;
        // Says what it found, not only that it refused.
        EXPECT_NE(msg.find("143"),     std::string::npos) << msg;
        EXPECT_NE(msg.find("PTQ1_0"),  std::string::npos) << msg;
    }
}

// ── Split GGUFs (llama.cpp gguf-split layout) ─────────────────────────────────
//
// Tiny synthetic shards: general.architecture + split.count/split.no (UINT16,
// as llama-gguf-split writes them) and one 4-float F32 tensor each. Loaded
// with validate_as_text_model=false, so no recipe inventory is involved — the
// subject is the shard plumbing. End-to-end (a real model split by
// llama-gguf-split, logits byte-identical to the single file) was gated by hand
// on Qwen3.5-0.8B, 2026-12-05.
namespace {

struct ShardTensor { std::string name; float base; };

void put_u32(std::string& b, uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
void put_u64(std::string& b, uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
void put_u16(std::string& b, uint16_t v) { b.append(reinterpret_cast<const char*>(&v), 2); }
void put_str(std::string& b, const std::string& s) { put_u64(b, s.size()); b += s; }

// `extra_kv` / `extra_kv_count` append further metadata KVs after the three
// above; only the rotation-refusal test uses them.
void write_shard(const std::string& path, uint16_t split_no, uint16_t split_count,
                 const std::vector<ShardTensor>& tensors,
                 const std::string& extra_kv = "", uint64_t extra_kv_count = 0) {
    std::string b;
    put_u32(b, 0x46554747);              // "GGUF"
    put_u32(b, 3);
    put_u64(b, tensors.size());
    put_u64(b, 3 + extra_kv_count);      // KV count
    put_str(b, "general.architecture"); put_u32(b, 8);  put_str(b, "splittest");
    put_str(b, "split.no");             put_u32(b, 2);  put_u16(b, split_no);
    put_str(b, "split.count");          put_u32(b, 2);  put_u16(b, split_count);
    b += extra_kv;
    for (size_t i = 0; i < tensors.size(); ++i) {
        put_str(b, tensors[i].name);
        put_u32(b, 1); put_u64(b, 4);    // 1-D, 4 elements
        put_u32(b, 0);                   // GGML_TYPE_F32
        put_u64(b, i * 32);              // 16 bytes of data, 32-aligned slots
    }
    while (b.size() % 32) b += '\0';
    for (const ShardTensor& t : tensors) {
        for (int k = 0; k < 4; ++k) { float f = t.base + k; b.append(reinterpret_cast<const char*>(&f), 4); }
        b.append(16, '\0');
    }
    std::ofstream(path, std::ios::binary).write(b.data(), static_cast<std::streamsize>(b.size()));
}

std::string shard_path(const std::string& dir, int i, int n) {
    char buf[64];
    snprintf(buf, sizeof(buf), "/split-%05d-of-%05d.gguf", i, n);
    return dir + buf;
}

class SplitGGUF : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = ::testing::TempDir() + "qinf_split_" +
               ::testing::UnitTest::GetInstance()->current_test_info()->name();
        std::filesystem::create_directories(dir_);
        write_shard(shard_path(dir_, 1, 2), 0, 2, {{"a.weight", 1.0f}});
        write_shard(shard_path(dir_, 2, 2), 1, 2, {{"b.weight", 10.0f}});
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }

    std::string load_error(const std::string& path) {
        GGUFLoader l;
        try { l.load_model(path, /*validate_as_text_model=*/false); }
        catch (const GGUFLoadError& e) { return e.what(); }
        return "";
    }
    std::string dir_;
};

float first_float(const void* p) { float f; memcpy(&f, p, 4); return f; }

}  // namespace

TEST_F(SplitGGUF, MergesShardsAndReadsEachFromItsOwnFile) {
    GGUFLoader l;
    l.load_model(shard_path(dir_, 1, 2), false);
    EXPECT_EQ(l.split_count(), 2u);
    EXPECT_EQ(l.get_tensor_metadata("a.weight").split_idx, 0u);
    EXPECT_EQ(l.get_tensor_metadata("b.weight").split_idx, 1u);
    EXPECT_EQ(first_float(l.get_tensor_data("a.weight")), 1.0f);
    EXPECT_EQ(first_float(l.get_tensor_data("b.weight")), 10.0f);
}

TEST_F(SplitGGUF, SingleFileIsUnchanged) {
    const std::string single = dir_ + "/single.gguf";
    write_shard(single, 0, 1, {{"a.weight", 3.0f}});
    GGUFLoader l;
    l.load_model(single, false);
    EXPECT_EQ(l.split_count(), 1u);
    EXPECT_EQ(first_float(l.get_tensor_data("a.weight")), 3.0f);
}

TEST_F(SplitGGUF, MissingShardFailsLoudNamingIt) {
    std::filesystem::remove(shard_path(dir_, 2, 2));
    const std::string msg = load_error(shard_path(dir_, 1, 2));
    EXPECT_NE(msg.find("shard 2 of 2"), std::string::npos) << msg;
    EXPECT_NE(msg.find("-00002-of-00002.gguf"), std::string::npos) << msg;
}

TEST_F(SplitGGUF, NotTheFirstShardFailsLoud) {
    const std::string msg = load_error(shard_path(dir_, 2, 2));
    EXPECT_NE(msg.find("expected to be the first shard"), std::string::npos) << msg;
}

TEST_F(SplitGGUF, MisnumberedShardFailsLoud) {
    write_shard(shard_path(dir_, 2, 2), 0, 2, {{"b.weight", 10.0f}});   // claims split.no 0
    const std::string msg = load_error(shard_path(dir_, 1, 2));
    EXPECT_NE(msg.find("expected split.no 1"), std::string::npos) << msg;
}

TEST_F(SplitGGUF, TensorInTwoShardsFailsLoud) {
    write_shard(shard_path(dir_, 2, 2), 1, 2, {{"a.weight", 10.0f}});
    const std::string msg = load_error(shard_path(dir_, 1, 2));
    EXPECT_NE(msg.find("\"a.weight\" expected in exactly one shard"), std::string::npos) << msg;
}

// A shard's own metadata is read by read_split_keys, which keeps only
// split.count / split.no — so the rotation refusal has to run there too, or a
// file that declares it outside shard 1 would slip through.
TEST_F(SplitGGUF, ARotationKeyInASiblingShardIsRefused) {
    std::string kv;
    put_str(kv, "prism.hadamard.0.scale"); put_u32(kv, 6);   // FLOAT32
    { float f = 1.0f; kv.append(reinterpret_cast<const char*>(&f), 4); }
    write_shard(shard_path(dir_, 2, 2), 1, 2, {{"b.weight", 10.0f}}, kv, 1);
    const std::string msg = load_error(shard_path(dir_, 1, 2));
    EXPECT_NE(msg.find("prism.hadamard.0.scale"), std::string::npos) << msg;
    EXPECT_NE(msg.find("-00002-of-00002.gguf"), std::string::npos) << msg;
}

TEST_F(SplitGGUF, PinnedMappingOutlivesRelease) {
    GGUFLoader l;
    l.load_model(shard_path(dir_, 1, 2), false);
    l.pin_mapping_for("b.weight");
    l.release_file_mapping();
    EXPECT_EQ(first_float(l.get_tensor_data("b.weight")), 10.0f);   // shard 2 pinned
    EXPECT_THROW(l.get_tensor_data("a.weight"), GGUFLoadError);     // shard 1 released
}

TEST_F(SplitGGUF, EveryShardGivesItsOwnMappedBase) {
    GGUFLoader l;
    l.load_model(shard_path(dir_, 1, 2), false);
    for (const auto& [name, file, value] : {std::tuple{"a.weight", 0u, 1.0f}, std::tuple{"b.weight", 1u, 10.0f}}) {
        const auto* base = static_cast<const std::byte*>(l.mapped_base(file));
        EXPECT_EQ(memcmp(base, "GGUF", 4), 0) << name;
        const ptrdiff_t at = static_cast<const std::byte*>(l.get_tensor_data(name)) - base;
        EXPECT_EQ(static_cast<uint64_t>(at), l.tensor_file_location(name).offset) << name;
        EXPECT_EQ(first_float(base + at), value) << name;
    }
    try { l.mapped_base(2); FAIL() << "a shard past the last was given a base"; }
    catch (const GGUFLoadError& e) {
        EXPECT_NE(std::string(e.what()).find("'split_idx' expected in [0, 2), actual 2"), std::string::npos) << e.what();
    }
    l.release_file_mapping();
    EXPECT_THROW(l.mapped_base(0), GGUFLoadError);
    EXPECT_THROW(l.mapped_base(1), GGUFLoadError);
}

// ── general.sampling.* (the server's recommended-sampling defaults) ───────────
//
// A float temp / int32 top_k reach raw_kv with their types; a type the bag
// cannot hold (FLOAT64) is refused at load rather than skipped into "key
// absent", which would silently turn a recommended temperature into greedy.
namespace {

// A one-tensor F32 GGUF carrying `general.architecture` plus the KVs in
// `kv_bytes`. Shared by the sampling-defaults and rotation-refusal tests below.
void write_kv_gguf(const std::string& path, const std::string& kv_bytes, uint64_t kv_count) {
    std::string b;
    put_u32(b, 0x46554747);              // "GGUF"
    put_u32(b, 3);
    put_u64(b, 1);                       // one tensor
    put_u64(b, kv_count + 1);
    put_str(b, "general.architecture"); put_u32(b, 8); put_str(b, "samplingtest");
    b += kv_bytes;
    put_str(b, "a.weight");
    put_u32(b, 1); put_u64(b, 4);
    put_u32(b, 0);                       // GGML_TYPE_F32
    put_u64(b, 0);
    while (b.size() % 32) b += '\0';
    b.append(32, '\0');
    std::ofstream(path, std::ios::binary).write(b.data(), static_cast<std::streamsize>(b.size()));
}

}  // namespace

TEST(SamplingKeys, FloatAndInt32ReachRawKvWithTheirTypes) {
    const std::string path = ::testing::TempDir() + "qinf_sampling_ok.gguf";
    std::string kv;
    put_str(kv, "general.sampling.temp");  put_u32(kv, 6);  { float f = 1.0f;  kv.append(reinterpret_cast<const char*>(&f), 4); }
    put_str(kv, "general.sampling.top_k"); put_u32(kv, 5);  { int32_t k = 20;  kv.append(reinterpret_cast<const char*>(&k), 4); }
    put_str(kv, "general.sampling.top_p"); put_u32(kv, 6);  { float f = 0.95f; kv.append(reinterpret_cast<const char*>(&f), 4); }
    write_kv_gguf(path, kv, 3);
    GGUFLoader l;
    l.load_model(path, /*validate_as_text_model=*/false);
    ModelMetadata m;
    l.extract_metadata(m);
    EXPECT_FLOAT_EQ(*m.raw_kv.get_float_opt("general.sampling.temp"), 1.0f);
    EXPECT_EQ(*m.raw_kv.get_int32_opt("general.sampling.top_k"), 20);
    EXPECT_FLOAT_EQ(*m.raw_kv.get_float_opt("general.sampling.top_p"), 0.95f);
    EXPECT_FALSE(m.raw_kv.get_float_opt("general.sampling.min_p").has_value());
    std::remove(path.c_str());
}

TEST(SamplingKeys, AWrongTypedKeyIsRefusedNamingItAndItsType) {
    const std::string path = ::testing::TempDir() + "qinf_sampling_f64.gguf";
    std::string kv;
    put_str(kv, "general.sampling.temp"); put_u32(kv, 12);  // FLOAT64
    { double d = 1.0; kv.append(reinterpret_cast<const char*>(&d), 8); }
    write_kv_gguf(path, kv, 1);
    GGUFLoader l;
    try {
        l.load_model(path, /*validate_as_text_model=*/false);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("general.sampling.temp"), std::string::npos) << msg;
        EXPECT_NE(msg.find("FLOAT32"), std::string::npos) << msg;
        EXPECT_LT(msg.find("expected"), msg.find("actual")) << msg;
    }
    std::remove(path.c_str());
}

// ── prism.hadamard.* — a weight rotation we cannot mirror ────────────────────
//
// Such a file (LoyalAI/loyal-6gb, arch qwen35, tensor type 34) passed every
// check before this gate: the type id was known, the architecture registered,
// the inventory complete. The engine never applies the rotation, so it would
// have produced gibberish rather than failing.

TEST(HadamardRotationGuard, KeyIsRefusedNamingItAndWhatIsMissing) {
    const std::string path = ::testing::TempDir() + "qinf_hadamard.gguf";
    std::string kv;
    put_str(kv, "prism.hadamard.0.scale"); put_u32(kv, 6);   // FLOAT32
    { float f = 1.0f; kv.append(reinterpret_cast<const char*>(&f), 4); }
    write_kv_gguf(path, kv, 1);
    GGUFLoader l;
    try {
        l.load_model(path, /*validate_as_text_model=*/false);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("prism.hadamard.0.scale"), std::string::npos) << msg;
        EXPECT_NE(msg.find("activation transform"), std::string::npos) << msg;
        EXPECT_NE(msg.find("Hadamard"), std::string::npos) << msg;
    }
    std::remove(path.c_str());
}

// The message names the slot, the expected value, then the actual one.
TEST(HadamardRotationGuard, RefusalNamesSlotExpectedActualInThatOrder) {
    const std::string path = ::testing::TempDir() + "qinf_hadamard_order.gguf";
    std::string kv;
    put_str(kv, "prism.hadamard.0.scale"); put_u32(kv, 6);
    { float f = 1.0f; kv.append(reinterpret_cast<const char*>(&f), 4); }
    write_kv_gguf(path, kv, 1);
    GGUFLoader l;
    try {
        l.load_model(path, /*validate_as_text_model=*/false);
        FAIL() << "expected GGUFLoadError";
    } catch (const GGUFLoadError& e) {
        const std::string msg(e.what());
        const size_t slot     = msg.find("prism.hadamard.0.scale");
        const size_t expected = msg.find("expected");
        const size_t actual   = msg.find("actual");
        ASSERT_NE(slot,     std::string::npos) << msg;
        ASSERT_NE(expected, std::string::npos) << msg;
        ASSERT_NE(actual,   std::string::npos) << msg;
        EXPECT_LT(slot, expected) << msg;
        EXPECT_LT(expected, actual) << msg;
    }
    std::remove(path.c_str());
}

// The refusal is on the key, not on the value: an array of an element type the
// bag does not model would otherwise be skipped in silence, turning the file
// back into "loads".
TEST(HadamardRotationGuard, RefusedWhateverTheValueType) {
    const std::string path = ::testing::TempDir() + "qinf_hadamard_array.gguf";
    std::string kv;
    put_str(kv, "prism.hadamard.0.perm"); put_u32(kv, 9);   // ARRAY
    put_u32(kv, 0);                                          // element type UINT8
    put_u64(kv, 3);
    kv.append(3, '\0');
    write_kv_gguf(path, kv, 1);
    GGUFLoader l;
    EXPECT_THROW(l.load_model(path, /*validate_as_text_model=*/false), GGUFLoadError);
    std::remove(path.c_str());
}

// The same file without the key loads exactly as before — the gate refuses one
// key, it does not disturb the file.
TEST(HadamardRotationGuard, SameFileWithoutTheKeyStillLoads) {
    const std::string path = ::testing::TempDir() + "qinf_no_hadamard.gguf";
    std::string kv;
    put_str(kv, "qinf.hadamard.lookalike"); put_u32(kv, 6);
    { float f = 1.0f; kv.append(reinterpret_cast<const char*>(&f), 4); }
    write_kv_gguf(path, kv, 1);
    GGUFLoader l;
    l.load_model(path, /*validate_as_text_model=*/false);
    ModelMetadata m;
    l.extract_metadata(m);
    EXPECT_EQ(m.architecture, "samplingtest");   // the architecture write_kv_gguf writes
    EXPECT_FLOAT_EQ(first_float(l.get_tensor_data("a.weight")), 0.0f);
    EXPECT_TRUE(m.raw_kv.contains("qinf.hadamard.lookalike"));
    std::remove(path.c_str());
}
