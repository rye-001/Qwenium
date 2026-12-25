#include "gguf_loader.h"
#include "../models/model_registry.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#include <cstring> // For memcpy
#include <string_view> 
#include <functional>  
#include <unordered_map>

// GGUF constants
static const uint32_t GGUF_MAGIC = 0x46554747; // "GGUF"
static const uint32_t GGUF_VERSION = 3;

// Metadata key constants
static constexpr std::string_view KEY_GENERAL_ARCHITECTURE = "general.architecture";
static constexpr std::string_view KEY_GENERAL_NAME = "general.name";

// Tokenizer metadata keys
static constexpr std::string_view KEY_TOKENIZER_MODEL = "tokenizer.ggml.model";
static constexpr std::string_view KEY_TOKENIZER_PRE = "tokenizer.ggml.pre";
static constexpr std::string_view KEY_TOKENIZER_TOKENS = "tokenizer.ggml.tokens";
static constexpr std::string_view KEY_TOKENIZER_TOKEN_TYPE = "tokenizer.ggml.token_type";
static constexpr std::string_view KEY_TOKENIZER_MERGES = "tokenizer.ggml.merges";
static constexpr std::string_view KEY_TOKENIZER_EOS_TOKEN_ID = "tokenizer.ggml.eos_token_id";
static constexpr std::string_view KEY_TOKENIZER_EOT_TOKEN_ID = "tokenizer.ggml.eot_token_id";
static constexpr std::string_view KEY_TOKENIZER_BOS_TOKEN_ID = "tokenizer.ggml.bos_token_id";
static constexpr std::string_view KEY_TOKENIZER_PADDING_TOKEN_ID = "tokenizer.ggml.padding_token_id";
static constexpr std::string_view KEY_TOKENIZER_ADD_BOS_TOKEN = "tokenizer.ggml.add_bos_token";
static constexpr std::string_view KEY_TOKENIZER_UNK_TOKEN_ID = "tokenizer.ggml.unknown_token_id";
static constexpr std::string_view KEY_TOKENIZER_SCORES = "tokenizer.ggml.scores";

struct GGUFHeader
{
    uint32_t magic;
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_kv_count;
};

namespace {
// FNV-1a fold of one 64-bit word's little-endian bytes into the running hash.
inline void fnv_fold_u64(uint64_t& h, uint64_t v) {
    for (int b = 0; b < 8; ++b) {
        h ^= static_cast<uint8_t>(v >> (8 * b));
        h *= 1099511628211ull;
    }
}

// Content identity of the model weights from the (already-parsed) tensor
// inventory + architecture. Deterministic across processes/hosts: tensors are
// folded in NAME ORDER (the inventory map is unordered), each contributing its
// name bytes + ggml_type + shape dims + byte offset — so arch, shape, quant
// (per-tensor type), and layout all change the hash. Pure metadata; no
// weight-data read. See ModelMetadata::weights_hash for the finetune caveat.
uint64_t compute_weights_hash(const ModelMetadata& m) {
    std::vector<const TensorMetadata*> tensors;
    tensors.reserve(m.tensor_inventory.size());
    for (const auto& kv : m.tensor_inventory) tensors.push_back(&kv.second);
    std::sort(tensors.begin(), tensors.end(),
              [](const TensorMetadata* a, const TensorMetadata* b) {
                  return a->name < b->name;
              });

    uint64_t h = 1469598103934665603ull;  // FNV-1a offset basis
    for (char c : m.architecture) {
        h ^= static_cast<uint8_t>(c);
        h *= 1099511628211ull;
    }
    for (const TensorMetadata* t : tensors) {
        for (char c : t->name) {
            h ^= static_cast<uint8_t>(c);
            h *= 1099511628211ull;
        }
        fnv_fold_u64(h, static_cast<uint64_t>(t->type));
        fnv_fold_u64(h, static_cast<uint64_t>(t->shape.size()));
        for (uint64_t d : t->shape) fnv_fold_u64(h, d);
        fnv_fold_u64(h, t->offset);
        // Only split files fold the shard index, so a single-file GGUF keeps
        // the hash it had before split support existed.
        if (t->split_idx != 0) fnv_fold_u64(h, t->split_idx);
    }
    return h == 0 ? 1 : h;  // reserve 0 for "not computed"
}

// A bounds-checked reader over one mapped GGUF, for the shards of a split
// file. The member read helpers are bound to the first shard's mapping; this
// one takes the mapping it reads, so a shard is parsed without touching it.
struct GGUFCursor {
    const std::byte* base;
    size_t           size;
    size_t           off = 0;
    std::string      what;   // file path, for error messages

    void need(size_t n) const {
        if (off + n > size)
            throw GGUFLoadError("GGUF shard '" + what + "': read of " + std::to_string(n) +
                                " bytes at offset " + std::to_string(off) +
                                " expected inside the file (size " + std::to_string(size) +
                                "), actual past its end");
    }
    template <typename T> T read() {
        need(sizeof(T));
        T v;
        memcpy(&v, base + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    std::string read_string() {
        const uint64_t n = read<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char*>(base + off), n);
        off += n;
        return s;
    }
    static size_t scalar_size(GGUFValueType t) {
        switch (t) {
            case GGUFValueType::UINT8: case GGUFValueType::INT8: case GGUFValueType::BOOL: return 1;
            case GGUFValueType::UINT16: case GGUFValueType::INT16: return 2;
            case GGUFValueType::UINT32: case GGUFValueType::INT32: case GGUFValueType::FLOAT32: return 4;
            case GGUFValueType::UINT64: case GGUFValueType::INT64: case GGUFValueType::FLOAT64: return 8;
            default: return 0;
        }
    }
    void skip_value(GGUFValueType t) {
        if (t == GGUFValueType::STRING) { (void)read_string(); return; }
        if (t == GGUFValueType::ARRAY) {
            const GGUFValueType et = read<GGUFValueType>();
            const uint64_t n = read<uint64_t>();
            if (et == GGUFValueType::STRING) { for (uint64_t i = 0; i < n; ++i) (void)read_string(); return; }
            const size_t es = scalar_size(et);
            if (es == 0) throw GGUFLoadError("GGUF shard '" + what + "': array element type expected scalar or string, actual " +
                                             std::to_string(static_cast<uint32_t>(et)));
            need(es * n);
            off += es * n;
            return;
        }
        const size_t sz = scalar_size(t);
        if (sz == 0) throw GGUFLoadError("GGUF shard '" + what + "': value type expected known, actual " +
                                         std::to_string(static_cast<uint32_t>(t)));
        need(sz);
        off += sz;
    }
    // An integer KV of any width, as llama.cpp writes split.* (UINT16).
    uint64_t read_int(GGUFValueType t, const std::string& key) {
        switch (t) {
            case GGUFValueType::UINT8:  return read<uint8_t>();
            case GGUFValueType::UINT16: return read<uint16_t>();
            case GGUFValueType::UINT32: return read<uint32_t>();
            case GGUFValueType::UINT64: return read<uint64_t>();
            case GGUFValueType::INT32:  return static_cast<uint64_t>(read<int32_t>());
            default:
                throw GGUFLoadError("GGUF shard '" + what + "': key '" + key +
                                    "' expected an integer type, actual " + std::to_string(static_cast<uint32_t>(t)));
        }
    }
};

// Metadata keys of a weight rotation applied at export time: a Hadamard matrix
// is folded into the weights, so a run must apply the SAME rotation to the
// activations, or every dot product it computes is the wrong one.
constexpr std::string_view HADAMARD_KEY_PREFIX = "prism.hadamard.";

// Fail-loud gate on a metadata key that declares such a rotation. Runs on the
// keys of every GGUF this loader parses, text model or mmproj, shard 1 or a
// sibling: the rotation is a property of the file, not of the recipe.
void validate_weight_rotation(const std::string& key, const std::string& where) {
    if (key.compare(0, HADAMARD_KEY_PREFIX.size(), HADAMARD_KEY_PREFIX) != 0) return;
    throw GGUFLoadError(
        "validate_weight_rotation: '" + where + "' metadata key '" + key +
        "' expected absent, actual present. The file stores its weights "
        "Hadamard-rotated, so running it needs the matching activation "
        "transform — the same rotation applied to activations at run time — "
        "which this engine does not have. Loading it anyway would emit "
        "gibberish; convert the weights back to unrotated form first.");
}

// split.count / split.no of one GGUF (1 / 0 when the file is not split), and
// where its tensor table starts.
struct SplitKeys { uint64_t count = 1; uint64_t no = 0; uint64_t tensor_count = 0; };
SplitKeys read_split_keys(GGUFCursor& c) {
    if (c.read<uint32_t>() != GGUF_MAGIC)
        throw GGUFLoadError("GGUF shard '" + c.what + "': magic expected 'GGUF', actual other");
    const uint32_t version = c.read<uint32_t>();
    if (version > GGUF_VERSION)
        throw GGUFLoadError("GGUF shard '" + c.what + "': version expected <= " + std::to_string(GGUF_VERSION) +
                            ", actual " + std::to_string(version));
    SplitKeys k;
    k.tensor_count = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.read_string();
        validate_weight_rotation(key, c.what);
        const GGUFValueType t = c.read<GGUFValueType>();
        if (key == "split.count")   k.count = c.read_int(t, key);
        else if (key == "split.no") k.no    = c.read_int(t, key);
        else c.skip_value(t);
    }
    return k;
}
}  // namespace

GGUFLoader::GGUFLoader() : is_loaded_(false), tensor_data_offset_(0) {}

GGUFLoader::~GGUFLoader() { cleanup_resources(); }

void GGUFLoader::load_model(const std::string &path, bool validate_as_text_model)
{
    model_path_ = path;
    validate_as_text_model_ = validate_as_text_model;
    std::cout << "Loading GGUF model: " << path
              << (validate_as_text_model ? "" : " [non-text-model: skipping arch+inventory validation]")
              << std::endl;

    file_mapper_ = std::make_unique<FileMapper>(path);
    if (!file_mapper_->is_open()) {
        throw GGUFLoadError("Failed to map file: " + model_path_);
    }

    size_t offset = 0;

    // 1. Read and validate header
    if (offset + sizeof(GGUFHeader) > file_mapper_->size()) {
        throw GGUFLoadError("File is too small for GGUF header");
    }
    const GGUFHeader* header = reinterpret_cast<const GGUFHeader*>(file_mapper_->data() + offset);
    offset += sizeof(GGUFHeader);

    if (header->magic != GGUF_MAGIC) {
        throw GGUFLoadError("Invalid GGUF magic number");
    }

    if (header->version > GGUF_VERSION) {
        throw GGUFLoadError("Unsupported GGUF version: " + std::to_string(header->version));
    }

    std::cout << "Valid GGUF header found. Tensor count: " << header->tensor_count
              << ", Metadata KV count: " << header->metadata_kv_count << std::endl;

    // 2. Parse metadata
    parse_and_validate_metadata(offset);

    // 3. Parse tensor inventory
    parse_tensor_inventory(offset, header->tensor_count);

    // 4. Calculate tensor data offset
    const long alignment = 32;
    tensor_data_offset_ = (offset + alignment - 1) / alignment * alignment;

    // 4b. Split GGUF: map shards 2..N and merge their tensor tables, so the
    //     inventory validation and the weights hash below see the whole model.
    load_extra_shards();

    // 5. Validate tensor inventory (text-model only; mmproj/vision GGUFs
    //    declare their own tensor namespace that the text-arch validators
    //    don't know about).
    if (validate_as_text_model_) {
        validate_tensor_inventory();
    }

    // 6. Content identity of the weights (cheap, metadata-only). Load-bearing for
    //    session / prefix-blob compatibility gating (CompatHeader::weights_hash).
    metadata_.weights_hash = compute_weights_hash(metadata_);

    is_loaded_ = true;
}

void GGUFLoader::extract_metadata(ModelMetadata &metadata) const
{
    if (!is_loaded_)
    {
        throw GGUFLoadError("Model is not loaded, cannot extract metadata.");
    }
    metadata = metadata_;
}

size_t GGUFLoader::calculate_tensors_memory_size() const
{
    size_t total_bytes = 0;

    // This calculation must match how ggml allocates memory for a context:
    // For each tensor, it allocates a ggml_tensor struct and its data.
    // Both allocations are padded to GGML_MEM_ALIGN boundaries.
    const size_t ggml_tensor_struct_size = sizeof(ggml_tensor);

    for (const auto &[name, meta] : metadata_.tensor_inventory)
    {
        // 1. Align for ggml_tensor struct
        total_bytes = GGML_PAD(total_bytes, GGML_MEM_ALIGN);
        total_bytes += ggml_tensor_struct_size;

        // 2. Align for tensor data
        const size_t tensor_data_size = calculate_tensor_bytes(meta);
        total_bytes = GGML_PAD(total_bytes, GGML_MEM_ALIGN);
        total_bytes += tensor_data_size;
    }

    // Add a large scratch buffer for computation graph, KV cache, and intermediate tensors.
    // 512 MB is a generous buffer for a small model and typical sequence lengths.
    // For a production system, this should be calculated more precisely based on
    // batch size, sequence length, and KV cache size.
    const size_t scratch_buffer_size = 512 * 1024 * 1024;
    total_bytes += scratch_buffer_size;

    return total_bytes;
}

void GGUFLoader::load_all_tensors(ggml_context *ctx, std::unordered_map<std::string, ggml_tensor *> &tensors)
{
    if (!file_mapper_) {
        throw GGUFLoadError("Model not loaded or mapped.");
    }

    for (const auto &[name, meta] : metadata_.tensor_inventory)
    {
        // Standard wholesale copy for non-vocabulary tensors
        std::vector<int64_t> shape(meta.shape.begin(), meta.shape.end());
        ggml_tensor *tensor = ggml_new_tensor(ctx, meta.type, shape.size(), shape.data());
        if (!tensor) {
            throw GGUFLoadError("Failed to create tensor: " + name);
        }
        ggml_set_name(tensor, name.c_str());

        const size_t tensor_size = ggml_nbytes(tensor);
        memcpy(tensor->data, tensor_bytes(meta, tensor_size), tensor_size);
        tensors[name] = tensor;
    }
    std::cout << "Successfully loaded " << tensors.size() << " tensors." << std::endl;
}

const TensorMetadata& GGUFLoader::get_tensor_metadata(const std::string& name) const
{
    auto it = metadata_.tensor_inventory.find(name);
    if (it == metadata_.tensor_inventory.end()) {
        throw GGUFLoadError("Tensor metadata not found for: " + name);
    }
    return it->second;
}




void GGUFLoader::validate_tensor_shape(struct ggml_tensor *tensor,
                                           const std::vector<int64_t> &expected)
{
    if (!tensor) {
        throw GGUFLoadError("Tensor is null during shape validation.");
    }

    int actual_dims = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] > 0) actual_dims++;
    }

    if (actual_dims < (int)expected.size()) {
        throw GGUFLoadError("Tensor shape validation failed: tensor has fewer dimensions than expected. "
                            "Expected at least " + std::to_string(expected.size()) + ", got " + std::to_string(actual_dims));
    }

    for (size_t i = 0; i < expected.size(); ++i) {
        if (tensor->ne[i] != expected[i]) {
            throw GGUFLoadError("Tensor shape validation failed for dimension " + std::to_string(i) + ". "
                                "Expected " + std::to_string(expected[i]) + ", got " + std::to_string(tensor->ne[i]));
        }
    }

    for (int i = expected.size(); i < actual_dims; ++i) {
        if (tensor->ne[i] != 1) {
            throw GGUFLoadError("Tensor shape validation failed: trailing dimension " + std::to_string(i) + " is not 1. "
                                "Expected 1, got " + std::to_string(tensor->ne[i]));
        }
    }
}

size_t GGUFLoader::calculate_tensor_bytes(const TensorMetadata &meta) const
{
    // parse_tensor_inventory already vetted every type it read, so this cannot
    // fire for a parsed file. It is here because THIS is the function that
    // dereferences type_traits[], and a TensorMetadata can also be built by
    // hand (tests do). Cheap, and it keeps the OOB read impossible rather than
    // merely unreachable-by-inspection.
    validate_tensor_type(meta.name, static_cast<uint32_t>(meta.type));

    size_t elements = 1;
    for (uint64_t dim : meta.shape)
    {
        elements *= dim;
    }
    return ggml_type_size(meta.type) * elements / ggml_blck_size(meta.type);
}

void GGUFLoader::validate_architecture(const ModelMetadata& meta) const
{
    if (is_architecture_registered(meta.architecture)) {
        std::cout << "Validated model architecture: " << meta.architecture << std::endl;
        return;
    }
    std::string allow_list;
    for (const auto& a : registered_architectures()) {
        if (!allow_list.empty()) allow_list += ", ";
        allow_list += "'" + a + "'";
    }
    throw GGUFLoadError(
        "validate_architecture: expected one of: " + allow_list +
        ", got '" + meta.architecture + "'");
}

void GGUFLoader::unload_model()
{
    cleanup_resources();
    is_loaded_ = false;
}

void GGUFLoader::parse_and_validate_metadata(size_t& offset)
{
    const GGUFHeader* header = reinterpret_cast<const GGUFHeader*>(file_mapper_->data());

    // First pass: get architecture
    size_t initial_offset = offset;
    for (uint64_t i = 0; i < header->metadata_kv_count; ++i) {
        const std::string key = read_string_from_mem(initial_offset);
        const GGUFValueType type = read_value_from_mem<GGUFValueType>(initial_offset);
        if (key == KEY_GENERAL_ARCHITECTURE) {
            if (type != GGUFValueType::STRING) throw GGUFLoadError("general.architecture has unexpected type.");
            size_t arch_offset = initial_offset;
            metadata_.architecture = read_string_from_mem(arch_offset);
            break;
        }
        skip_gguf_value_from_mem(initial_offset, type);
    }

    if (metadata_.architecture.empty()) {
        throw GGUFLoadError("general.architecture not found in metadata");
    }
    if (validate_as_text_model_) {
        validate_architecture(metadata_);
    }
    const std::string prefix = metadata_.architecture + ".";

    // Second pass: parse all metadata using the correct prefix
    int32_t eot_token_id = -1; // populated if GGUF carries tokenizer.ggml.eot_token_id
    for (uint64_t i = 0; i < header->metadata_kv_count; ++i)
    {
        const std::string key = read_string_from_mem(offset);
        const GGUFValueType type = read_value_from_mem<GGUFValueType>(offset);

        // Before the key chain, and independent of `validate_as_text_model_`:
        // a rotation declared by any key is fatal for a non-text-model GGUF
        // (mmproj, drafter) exactly as for a text model, and a value type the
        // bag cannot hold must not turn into "key absent".
        validate_weight_rotation(key, model_path_);

        if (key == KEY_GENERAL_NAME) {
            if (type != GGUFValueType::STRING) throw GGUFLoadError("general.name has unexpected type.");
            metadata_.model_name = read_string_from_mem(offset);
            metadata_.raw_kv.set(key, metadata_.model_name);
        } else if (key == prefix + "block_count") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.block_count = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.block_count);
        } else if (key == prefix + "embedding_length") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.embedding_length = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.embedding_length);
        } else if (key == prefix + "feed_forward_length") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.feed_forward_length = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.feed_forward_length);
        } else if (key == prefix + "context_length") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.context_length = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.context_length);
        } else if (key == prefix + "attention.head_count") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.attention_head_count = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.attention_head_count);
        } else if (key == prefix + "attention.head_count_kv") {
            // Gemma 4 stores this as a per-layer ARRAY of UINT32 (one entry
            // per block) because global vs sliding layers have different KV
            // head counts.  Existing architectures (Qwen, Gemma 1/2/3) keep
            // it as a scalar UINT32 — accept both.
            //
            // Array form: skip the bytes; leave the typed scalar member at
            // its default (0) and don't populate raw_kv.  The recipe is
            // responsible for deriving per-layer values (Gemma4Config does
            // this from blk.<il>.attn_k.weight shapes — no GGUFKVBag array
            // support required).  Storing only the first element here would
            // be a foot-gun: any consumer treating it as the uniform value
            // would silently get wrong results.
            if (type == GGUFValueType::UINT32) {
                metadata_.attention_head_count_kv = read_value_from_mem<uint32_t>(offset);
                metadata_.raw_kv.set(key, metadata_.attention_head_count_kv);
            } else if (type == GGUFValueType::ARRAY) {
                const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
                if (array_type != GGUFValueType::UINT32 && array_type != GGUFValueType::INT32) {
                    throw GGUFLoadError(
                        key + ": expected ARRAY<UINT32> or UINT32, "
                              "got ARRAY of element-type " +
                        std::to_string(static_cast<int>(array_type)));
                }
                const uint64_t n = read_value_from_mem<uint64_t>(offset);
                for (uint64_t i = 0; i < n; ++i) {
                    (void)read_value_from_mem<uint32_t>(offset);
                }
            } else {
                throw GGUFLoadError(
                    key + ": expected UINT32 or ARRAY<UINT32>, got type " +
                    std::to_string(static_cast<int>(type)));
            }
        } else if (key == prefix + "attention.key_length") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.attention_key_length = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.attention_key_length);
        } else if (key == prefix + "attention.value_length") {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.attention_value_length = read_value_from_mem<uint32_t>(offset);
            metadata_.raw_kv.set(key, metadata_.attention_value_length);
        } else if (key == prefix + "rope.freq_base") {
            if (type != GGUFValueType::FLOAT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.rope_freq_base = read_value_from_mem<float>(offset);
            metadata_.raw_kv.set(key, metadata_.rope_freq_base);
        } else if (key == prefix + "attention.layer_norm_rms_epsilon") {
            if (type != GGUFValueType::FLOAT32) throw GGUFLoadError(key + " has unexpected type.");
            metadata_.rms_norm_eps = read_value_from_mem<float>(offset);
            metadata_.raw_kv.set(key, metadata_.rms_norm_eps);
        } else if (key == KEY_TOKENIZER_MODEL) {
            if (type != GGUFValueType::STRING) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_MODEL) + " has unexpected type.");
            metadata_.tokenizer_type = read_string_from_mem(offset);
            metadata_.raw_kv.set(key, metadata_.tokenizer_type);
        } else if (key == KEY_TOKENIZER_PRE) {
            if (type != GGUFValueType::STRING) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_PRE) + " has unexpected type.");
            metadata_.tokenizer_pre = read_string_from_mem(offset);
            metadata_.raw_kv.set(key, metadata_.tokenizer_pre);
        } else if (key == KEY_TOKENIZER_TOKENS) {
            // Array — populates typed member only; arrays not stored in raw_kv.
            if (type != GGUFValueType::ARRAY) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_TOKENS) + " has unexpected type.");
            const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
            if (array_type != GGUFValueType::STRING) throw GGUFLoadError("Tokenizer tokens array has unexpected element type.");

            const uint64_t num_tokens = read_value_from_mem<uint64_t>(offset);
            metadata_.vocab_size = num_tokens;
            metadata_.id_to_token.resize(num_tokens);
            for (uint64_t i = 0; i < num_tokens; ++i) {
                metadata_.id_to_token[i] = read_string_from_mem(offset);
                is_valid_utf8(metadata_.id_to_token[i]);
            }
        } else if (key == KEY_TOKENIZER_TOKEN_TYPE) {
            // Array — populates typed member only; arrays not stored in raw_kv.
            if (type != GGUFValueType::ARRAY) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_TOKEN_TYPE) + " has unexpected type.");
            const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
            if (array_type != GGUFValueType::INT32) throw GGUFLoadError("Tokenizer token_type array has unexpected element type.");

            const uint64_t num_tokens = read_value_from_mem<uint64_t>(offset);
            metadata_.token_types.resize(num_tokens);
            for (uint64_t i = 0; i < num_tokens; ++i) {
                metadata_.token_types[i] = static_cast<TokenType>(read_value_from_mem<int32_t>(offset));
            }
        } else if (key == KEY_TOKENIZER_MERGES) {
            // Array — populates typed member only; arrays not stored in raw_kv.
            if (type != GGUFValueType::ARRAY) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_MERGES) + " has unexpected type.");
            const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
            if (array_type != GGUFValueType::STRING) throw GGUFLoadError("Tokenizer merges array has unexpected element type.");

            const uint64_t num_merges = read_value_from_mem<uint64_t>(offset);
            metadata_.merges.resize(num_merges);
            for (uint64_t i = 0; i < num_merges; ++i) {
                metadata_.merges[i] = read_string_from_mem(offset);
            }
        } else if (key == KEY_TOKENIZER_EOS_TOKEN_ID) {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_EOS_TOKEN_ID) + " has unexpected type.");
            const uint32_t v = read_value_from_mem<uint32_t>(offset);
            metadata_.eos_token_id = static_cast<int32_t>(v);
            metadata_.raw_kv.set(key, v);
        } else if (key == KEY_TOKENIZER_EOT_TOKEN_ID) {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_EOT_TOKEN_ID) + " has unexpected type.");
            const uint32_t v = read_value_from_mem<uint32_t>(offset);
            eot_token_id = static_cast<int32_t>(v);
            metadata_.raw_kv.set(key, v);
        } else if (key == KEY_TOKENIZER_BOS_TOKEN_ID) {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_BOS_TOKEN_ID) + " has unexpected type.");
            const uint32_t v = read_value_from_mem<uint32_t>(offset);
            metadata_.bos_token_id = static_cast<int32_t>(v);
            metadata_.raw_kv.set(key, v);
        } else if (key == KEY_TOKENIZER_PADDING_TOKEN_ID) {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_PADDING_TOKEN_ID) + " has unexpected type.");
            const uint32_t v = read_value_from_mem<uint32_t>(offset);
            metadata_.padding_token_id = static_cast<int32_t>(v);
            metadata_.raw_kv.set(key, v);
        } else if (key == KEY_TOKENIZER_ADD_BOS_TOKEN) {
            if (type != GGUFValueType::BOOL) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_ADD_BOS_TOKEN) + " has unexpected type.");
            metadata_.add_bos_token = read_value_from_mem<bool>(offset);
            metadata_.raw_kv.set(key, metadata_.add_bos_token);
        } else if (key == KEY_TOKENIZER_UNK_TOKEN_ID) {
            if (type != GGUFValueType::UINT32) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_UNK_TOKEN_ID) + " has unexpected type.");
            const uint32_t v = read_value_from_mem<uint32_t>(offset);
            metadata_.unknown_token_id = static_cast<int32_t>(v);
            metadata_.raw_kv.set(key, v);
        } else if (key == KEY_TOKENIZER_SCORES) {
            // Array — populates typed member only; arrays not stored in raw_kv.
            if (type != GGUFValueType::ARRAY) throw GGUFLoadError("Metadata key " + std::string(KEY_TOKENIZER_SCORES) + " has unexpected type.");
            const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
            if (array_type != GGUFValueType::FLOAT32) throw GGUFLoadError("Tokenizer scores array must be FLOAT32.");
            const uint64_t n = read_value_from_mem<uint64_t>(offset);
            metadata_.scores.resize(n);
            for (uint64_t i = 0; i < n; ++i) {
                metadata_.scores[i] = read_value_from_mem<float>(offset);
            }
        } else {
            // Unknown key: store supported types in raw_kv so recipe
            // from_metadata factories can read family-specific fields from there.
            switch (type) {
                case GGUFValueType::UINT32:
                    metadata_.raw_kv.set(key, read_value_from_mem<uint32_t>(offset));
                    break;
                case GGUFValueType::INT32:
                    metadata_.raw_kv.set(key, read_value_from_mem<int32_t>(offset));
                    break;
                case GGUFValueType::FLOAT32:
                    metadata_.raw_kv.set(key, read_value_from_mem<float>(offset));
                    break;
                case GGUFValueType::BOOL:
                    metadata_.raw_kv.set(key, read_value_from_mem<bool>(offset));
                    break;
                case GGUFValueType::STRING:
                    metadata_.raw_kv.set(key, read_string_from_mem(offset));
                    break;
                case GGUFValueType::ARRAY:
                    // Arrays of the five element types GGUFValue models are read
                    // into raw_kv (rope.dimension_sections, clip.vision.image_mean
                    // / image_std / is_deepstack_layers — see gguf_value.h).
                    //
                    // The tokenizer's large arrays never arrive here; they are
                    // intercepted by key above and live on typed members.
                    //
                    // An array of any OTHER element type is skipped, exactly as
                    // before. That is deliberately permissive rather than
                    // fail-loud: refusing would turn "we don't model this
                    // metadata key" into "this model will not load", a
                    // regression for every existing checkpoint carrying an
                    // array we have no consumer for. The fail-loud contract
                    // applies when a consumer ASKS for a key — GGUFKVBag then
                    // reports it missing or wrong-typed by name.
                    read_array_into_kv(offset, key);
                    break;
                default:
                    // The server adopts these four keys as its sampling defaults
                    // (sampling/sampling_defaults.h). A type the bag cannot hold
                    // (FLOAT64, UINT64, ...) must not be skipped into "key
                    // absent" -- that would silently turn a recommended
                    // temperature into greedy decoding.
                    if (key == "general.sampling.temp" || key == "general.sampling.top_k" ||
                        key == "general.sampling.top_p" || key == "general.sampling.min_p")
                        throw GGUFLoadError("Metadata key " + key + " has unexpected type: expected " +
                                            (key == "general.sampling.top_k" ? "INT32" : "FLOAT32") +
                                            ", actual GGUF value type " +
                                            std::to_string(static_cast<uint32_t>(type)));
                    // Narrower integer types, UINT64, INT64, FLOAT64 — skip.
                    skip_gguf_value_from_mem(offset, type);
                    break;
            }
        }
    }

    // Populate stop_token_ids: primary EOS, then explicit EOT from GGUF if
    // present, then a name-based fallback scan for known end-of-turn tokens
    // (same strategy llama.cpp uses).  Strings live here in the loader, not
    // in sampling code.
    auto add_stop = [this](int32_t id) {
        if (id >= 0 && std::find(metadata_.stop_token_ids.begin(),
                                  metadata_.stop_token_ids.end(), id)
                        == metadata_.stop_token_ids.end())
            metadata_.stop_token_ids.push_back(id);
    };

    add_stop(metadata_.eos_token_id);

    if (eot_token_id >= 0) {
        add_stop(eot_token_id);
    } else {
        // Fallback: scan token names for well-known EOT strings.
        static constexpr std::string_view kEotNames[] = {
            "<|im_end|>", "<end_of_turn>", "<|eot_id|>",
            // Gemma 4 IT native end-of-turn marker.
            "<turn|>",
            // MedGemma 1.5 ships generation_config.eos_token_id = [1, 106]
            "<eos>",
        };
        for (size_t i = 0; i < metadata_.id_to_token.size(); ++i) {
            for (const auto& name : kEotNames) {
                if (metadata_.id_to_token[i] == name) {
                    add_stop(static_cast<int32_t>(i));
                    break;
                }
            }
        }
    }
}

void GGUFLoader::cleanup_resources()
{
    file_mapper_.reset();
    extra_shards_.clear();
}

void GGUFLoader::release_file_mapping()
{
    // A pinned mapping backs a tensor the model reads in place (host-mapped);
    // releasing it would leave that tensor pointing at unmapped memory.
    if (!shard0_pinned_) file_mapper_.reset();
    for (Shard& sh : extra_shards_)
        if (!sh.pinned) sh.map.reset();
}

void GGUFLoader::pin_mapping_for(const std::string& tensor_name)
{
    const TensorMetadata& meta = get_tensor_metadata(tensor_name);
    if (meta.split_idx == 0) {
        if (!file_mapper_)
            throw GGUFLoadError("pin_mapping_for: mapping of shard 1 expected live for tensor \"" +
                                tensor_name + "\", actual released");
        shard0_pinned_ = true;
        return;
    }
    Shard& sh = extra_shards_.at(meta.split_idx - 1);
    if (!sh.map)
        throw GGUFLoadError("pin_mapping_for: mapping of shard " + std::to_string(meta.split_idx + 1) +
                            " expected live for tensor \"" + tensor_name + "\", actual released");
    sh.pinned = true;
}

GGUFLoader::TensorFileLocation GGUFLoader::tensor_file_location(const std::string& tensor_name) const
{
    if (!is_loaded_)
        throw GGUFLoadError("tensor_file_location: model expected loaded, actual not loaded (tensor \"" +
                            tensor_name + "\")");
    const auto it = metadata_.tensor_inventory.find(tensor_name);
    if (it == metadata_.tensor_inventory.end())
        throw GGUFLoadError("tensor_file_location: tensor \"" + tensor_name + "\" expected in the GGUF, actual absent");
    const TensorMetadata& meta = it->second;
    TensorFileLocation loc;
    if (meta.split_idx == 0) {
        loc.path   = model_path_;
        loc.offset = tensor_data_offset_ + meta.offset;
    } else {
        const Shard& sh = extra_shards_.at(meta.split_idx - 1);
        loc.path   = sh.path;
        loc.offset = sh.data_offset + meta.offset;
    }
    return loc;
}

const std::byte* GGUFLoader::tensor_bytes(const TensorMetadata& meta, size_t nbytes) const
{
    const FileMapper* map = nullptr;
    uint64_t data_offset = 0;
    if (meta.split_idx == 0) {
        map = file_mapper_.get();
        data_offset = tensor_data_offset_;
    } else {
        const Shard& sh = extra_shards_.at(meta.split_idx - 1);
        map = sh.map.get();
        data_offset = sh.data_offset;
    }
    if (!map)
        throw GGUFLoadError(
            "tensor data: file mapping of shard " + std::to_string(meta.split_idx + 1) +
            " expected to be live, got released (release_file_mapping() already ran) for tensor \"" +
            meta.name + "\"");
    const uint64_t at = data_offset + meta.offset;
    if (at + nbytes > map->size())
        throw GGUFLoadError("tensor data for \"" + meta.name + "\": bytes [" + std::to_string(at) + ", " +
                            std::to_string(at + nbytes) + ") expected inside shard " +
                            std::to_string(meta.split_idx + 1) + " (size " + std::to_string(map->size()) +
                            "), actual past its end");
    return map->data() + at;
}

void GGUFLoader::load_extra_shards()
{
    GGUFCursor c0{file_mapper_->data(), file_mapper_->size(), 0, model_path_};
    const SplitKeys k0 = read_split_keys(c0);
    if (k0.count <= 1) return;   // single-file GGUF: nothing to do

    if (k0.no != 0)
        throw GGUFLoadError("split GGUF: '" + model_path_ + "' expected to be the first shard (split.no 0), actual split.no " +
                            std::to_string(k0.no) + " — pass the -00001-of-N file");
    split_count_ = static_cast<uint32_t>(k0.count);

    // llama.cpp names shards "<prefix>-%05d-of-%05d.gguf" (llama_split_path).
    char suffix[64];
    snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", 1, static_cast<int>(split_count_));
    const std::string sfx(suffix);
    if (model_path_.size() < sfx.size() ||
        model_path_.compare(model_path_.size() - sfx.size(), sfx.size(), sfx) != 0)
        throw GGUFLoadError("split GGUF: path expected to end in '" + sfx + "', actual '" + model_path_ + "'");
    const std::string prefix = model_path_.substr(0, model_path_.size() - sfx.size());

    for (uint32_t i = 1; i < split_count_; ++i) {
        snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", static_cast<int>(i + 1),
                 static_cast<int>(split_count_));
        Shard sh;
        sh.path = prefix + suffix;
        sh.map  = std::make_unique<FileMapper>(sh.path);
        if (!sh.map->is_open())
            throw GGUFLoadError("split GGUF: shard " + std::to_string(i + 1) + " of " +
                                std::to_string(split_count_) + " expected at '" + sh.path +
                                "', actual missing or unreadable");

        GGUFCursor c{sh.map->data(), sh.map->size(), 0, sh.path};
        const SplitKeys k = read_split_keys(c);
        if (k.count != split_count_ || k.no != i)
            throw GGUFLoadError("split GGUF: shard '" + sh.path + "' expected split.no " + std::to_string(i) +
                                " of split.count " + std::to_string(split_count_) + ", actual split.no " +
                                std::to_string(k.no) + " of " + std::to_string(k.count));

        for (uint64_t t = 0; t < k.tensor_count; ++t) {
            TensorMetadata tm;
            tm.name = c.read_string();
            const uint32_t n_dims = c.read<uint32_t>();
            tm.shape.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) tm.shape[d] = c.read<uint64_t>();
            const uint32_t type_id = c.read<uint32_t>();
            validate_tensor_type(tm.name, type_id);
            tm.type      = static_cast<ggml_type>(type_id);
            tm.offset    = c.read<uint64_t>();
            tm.split_idx = i;
            if (metadata_.tensor_inventory.count(tm.name))
                throw GGUFLoadError("split GGUF: tensor \"" + tm.name +
                                    "\" expected in exactly one shard, actual also in shard " +
                                    std::to_string(i + 1));
            metadata_.tensor_inventory[tm.name] = tm;
        }
        const uint64_t alignment = 32;
        sh.data_offset = (c.off + alignment - 1) / alignment * alignment;
        std::cout << "Split GGUF: shard " << (i + 1) << "/" << split_count_ << " '" << sh.path << "': "
                  << k.tensor_count << " tensors" << std::endl;
        extra_shards_.push_back(std::move(sh));
    }
}


void GGUFLoader::is_valid_utf8(const std::string &str) const
{
    int i = 0;
    while (i < (int)str.length()) {
        int len = 1;
        unsigned char c = str[i];
        if ((c & 0x80) == 0x00) { len = 1; } 
        else if ((c & 0xE0) == 0xC0) { len = 2; } 
        else if ((c & 0xF0) == 0xE0) { len = 3; } 
        else if ((c & 0xF8) == 0xF0) { len = 4; } 
        else { throw GGUFLoadError("Invalid UTF-8 sequence encountered."); } 

        if (i + len > (int)str.length()) throw GGUFLoadError("Invalid UTF-8 sequence: incomplete character at end of string.");

        for (int j = 1; j < len; ++j) {
            if ((str[i + j] & 0xC0) != 0x80) throw GGUFLoadError("Invalid UTF-8 sequence: continuation byte expected.");
        }
        i += len;
    }
}

void GGUFLoader::parse_tensor_inventory(size_t& offset, uint64_t tensor_count)
{
    std::cout << "Parsing tensor inventory..." << std::endl;
    for (uint64_t i = 0; i < tensor_count; ++i)
    {
        TensorMetadata tensor_meta;
        tensor_meta.name = read_string_from_mem(offset);

        const uint32_t n_dims = read_value_from_mem<uint32_t>(offset);
        tensor_meta.shape.resize(n_dims);
        if (offset + n_dims * sizeof(uint64_t) > file_mapper_->size()) {
            throw GGUFLoadError("Attempt to read past end of file while parsing tensor shape for " + tensor_meta.name);
        }
        memcpy(tensor_meta.shape.data(), file_mapper_->data() + offset, n_dims * sizeof(uint64_t));
        offset += n_dims * sizeof(uint64_t);

        // Read the type as the uint32 it is on disk and vet it BEFORE it
        // becomes a ggml_type. Past this line every consumer is free to call
        // ggml_type_size()/ggml_blck_size() on it, which a Release build will
        // not check for them.
        const uint32_t type_id = read_value_from_mem<uint32_t>(offset);
        validate_tensor_type(tensor_meta.name, type_id);
        tensor_meta.type = static_cast<ggml_type>(type_id);
        tensor_meta.offset = read_value_from_mem<uint64_t>(offset);

        metadata_.tensor_inventory[tensor_meta.name] = tensor_meta;
    }
    std::cout << "Successfully parsed " << metadata_.tensor_inventory.size()
              << " tensor metadata entries." << std::endl;
}

// Fail-loud gate on the tensor type id. Contract and rationale: gguf_loader.h.
void validate_tensor_type(const std::string& tensor_name, uint32_t type_id)
{
    if (type_id < static_cast<uint32_t>(GGML_TYPE_COUNT)) {
        return;
    }
    // Name the fork types we have actually identified, so the message says
    // what the file is rather than only that we refused it. Anything else
    // gets the range and the number.
    std::string what;
    if (type_id == 142) what = " (PrismML PQ2_0, 2.13 bpw)";
    if (type_id == 143) what = " (PrismML PTQ1_0, 1.75 bpw)";
    throw GGUFLoadError(
        "validate_tensor_type: tensor '" + tensor_name +
        "' expected a ggml type id in [0, " + std::to_string(GGML_TYPE_COUNT) +
        "), actual " + std::to_string(type_id) + what +
        ". This build cannot read that weight format. A type id at or above "
        "GGML_TYPE_COUNT means the file was written by a ggml fork with its own "
        "quantization types; running it needs those types ported, not just "
        "admitted here.");
}

// Dispatch inventory validation via the model registry.
// The validator for each architecture lives in its recipe file.
// Re-wraps std::runtime_error as GGUFLoadError so callers see a consistent type.
void validate_inventory_for_architecture(const ModelMetadata& meta)
{
    if (!is_architecture_registered(meta.architecture)) {
        std::string allow_list;
        for (const auto& a : registered_architectures()) {
            if (!allow_list.empty()) allow_list += ", ";
            allow_list += "'" + a + "'";
        }
        throw GGUFLoadError(
            "validate_inventory_for_architecture: expected one of: " + allow_list +
            ", got '" + meta.architecture + "'");
    }
    try {
        lookup_inventory_validator(meta.architecture)(meta);
    } catch (const std::runtime_error& e) {
        throw GGUFLoadError(e.what());
    }
}

void GGUFLoader::validate_tensor_inventory() const
{
    std::cout << "Validating tensor inventory..." << std::endl;
    validate_inventory_for_architecture(metadata_);
    std::cout << "Tensor inventory validation passed." << std::endl;
}

std::string GGUFLoader::read_string_from_mem(size_t& offset)
{
    const uint64_t len = read_value_from_mem<uint64_t>(offset);
    if (offset + len > file_mapper_->size()) {
        throw GGUFLoadError("Read past end of file while reading string.");
    }
    std::string s(reinterpret_cast<const char*>(file_mapper_->data() + offset), len);
    offset += len;
    return s;
}

// Read an ARRAY value into raw_kv. The caller has already consumed the key and
// the ARRAY type tag; `offset` points at the element-type tag.
//
// Fail-loud applies to the SHAPE of the file (a truncated or malformed array is
// an error) but not to our coverage of it: an element type GGUFValue does not
// model is skipped silently, because refusing would break checkpoints that
// merely carry metadata we have no consumer for.
void GGUFLoader::read_array_into_kv(size_t& offset, const std::string& key)
{
    const GGUFValueType elem = read_value_from_mem<GGUFValueType>(offset);
    const uint64_t      n    = read_value_from_mem<uint64_t>(offset);

    switch (elem) {
        case GGUFValueType::UINT32: {
            std::vector<uint32_t> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_value_from_mem<uint32_t>(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        case GGUFValueType::INT32: {
            std::vector<int32_t> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_value_from_mem<int32_t>(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        case GGUFValueType::FLOAT32: {
            std::vector<float> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_value_from_mem<float>(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        case GGUFValueType::BOOL: {
            std::vector<bool> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_value_from_mem<bool>(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        case GGUFValueType::STRING: {
            std::vector<std::string> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_string_from_mem(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        case GGUFValueType::UINT64: {
            std::vector<uint64_t> v;
            v.reserve(n);
            for (uint64_t i = 0; i < n; ++i) v.push_back(read_value_from_mem<uint64_t>(offset));
            metadata_.raw_kv.set(key, std::move(v));
            return;
        }
        default:
            break;
    }

    // Element type we do not model — advance past it without storing. Mirrors
    // the sizing table in skip_gguf_value_from_mem.
    size_t element_size = 0;
    switch (elem) {
        case GGUFValueType::UINT8:   element_size = sizeof(uint8_t);  break;
        case GGUFValueType::INT8:    element_size = sizeof(int8_t);   break;
        case GGUFValueType::UINT16:  element_size = sizeof(uint16_t); break;
        case GGUFValueType::INT16:   element_size = sizeof(int16_t);  break;
        case GGUFValueType::UINT64:  element_size = sizeof(uint64_t); break;
        case GGUFValueType::INT64:   element_size = sizeof(int64_t);  break;
        case GGUFValueType::FLOAT64: element_size = sizeof(double);   break;
        default:
            throw GGUFLoadError(
                "GGUFLoader: key '" + key + "': expected a known GGUF array "
                "element type, actual: type tag " +
                std::to_string(static_cast<int>(elem)));
    }
    offset += n * element_size;
    if (offset > file_mapper_->size())
        throw GGUFLoadError(
            "GGUFLoader: key '" + key + "': expected an array ending inside the "
            "file, actual: end offset " + std::to_string(offset) +
            " past file size " + std::to_string(file_mapper_->size()));
}

void GGUFLoader::skip_gguf_value_from_mem(size_t& offset, GGUFValueType type)
{
    switch (type)
    {
        case GGUFValueType::UINT8: offset += sizeof(uint8_t); break;
        case GGUFValueType::INT8: offset += sizeof(int8_t); break;
        case GGUFValueType::UINT16: offset += sizeof(uint16_t); break;
        case GGUFValueType::INT16: offset += sizeof(int16_t); break;
        case GGUFValueType::UINT32: offset += sizeof(uint32_t); break;
        case GGUFValueType::INT32: offset += sizeof(int32_t); break;
        case GGUFValueType::FLOAT32: offset += sizeof(float); break;
        case GGUFValueType::BOOL: offset += sizeof(bool); break;
        case GGUFValueType::UINT64: offset += sizeof(uint64_t); break;
        case GGUFValueType::INT64: offset += sizeof(int64_t); break;
        case GGUFValueType::FLOAT64: offset += sizeof(double); break;
        case GGUFValueType::STRING: {
            const uint64_t len = read_value_from_mem<uint64_t>(offset);
            offset += len;
            break;
        }
        case GGUFValueType::ARRAY: {
            const GGUFValueType array_type = read_value_from_mem<GGUFValueType>(offset);
            const uint64_t array_len = read_value_from_mem<uint64_t>(offset);
            if (array_type == GGUFValueType::STRING) {
                for (uint64_t i = 0; i < array_len; ++i) {
                    skip_gguf_value_from_mem(offset, GGUFValueType::STRING);
                }
            } else {
                size_t element_size = 0;
                switch (array_type) {
                    case GGUFValueType::UINT8: element_size = sizeof(uint8_t); break;
                    case GGUFValueType::INT8: element_size = sizeof(int8_t); break;
                    case GGUFValueType::UINT16: element_size = sizeof(uint16_t); break;
                    case GGUFValueType::INT16: element_size = sizeof(int16_t); break;
                    case GGUFValueType::UINT32: element_size = sizeof(uint32_t); break;
                    case GGUFValueType::INT32: element_size = sizeof(int32_t); break;
                    case GGUFValueType::FLOAT32: element_size = sizeof(float); break;
                    case GGUFValueType::BOOL: element_size = sizeof(bool); break;
                    case GGUFValueType::UINT64: element_size = sizeof(uint64_t); break;
                    case GGUFValueType::INT64: element_size = sizeof(int64_t); break;
                    case GGUFValueType::FLOAT64: element_size = sizeof(double); break;
                    default:
                        throw GGUFLoadError("Unknown array type in GGUF metadata.");
                }
                offset += array_len * element_size;
            }
            break;
        }
    }
    if (offset > file_mapper_->size()) {
        throw GGUFLoadError("Read past end of file during skip.");
    }
}

std::unique_ptr<GGUFLoader> create_gguf_loader() { return std::make_unique<GGUFLoader>(); }

namespace {
// True iff `name` is a per-block tensor ("blk.<i>.<rest>") whose index is
// >= max_blocks — i.e. a block the caller asked to skip. Anything that is
// not "blk.<i>." at all (token_embd.weight, output_norm.weight, ...) is
// never skipped by THIS predicate; the block-count-vs-partial decision for
// those lives at the call site, which knows whether this is a partial load
// at all (max_blocks == UINT32_MAX must be a pure no-op, byte-identical to
// the loader before this parameter existed — a std::stoul on every name
// would be wasted work on the hot default path, so callers short-circuit).
bool is_skipped_block_tensor(const std::string& name, uint32_t max_blocks) {
    static const std::string kPrefix = "blk.";
    if (name.rfind(kPrefix, 0) != 0) return false;  // not a block tensor at all
    const size_t idx_start = kPrefix.size();
    const size_t dot = name.find('.', idx_start);
    if (dot == std::string::npos) return false;  // malformed name; let it through, require() below will judge it
    const uint32_t block_index = static_cast<uint32_t>(std::stoul(name.substr(idx_start, dot - idx_start)));
    return block_index >= max_blocks;
}
}  // namespace

// Load tensor metadata only (no data copying)
void GGUFLoader::load_tensor_metadata(ggml_context *ctx, std::unordered_map<std::string, ggml_tensor *> &tensors,
                                       uint32_t max_blocks, bool keep_output_head,
                                       const std::unordered_set<std::string>* exclude)
{
    if (!file_mapper_) {
        throw GGUFLoadError("Model not loaded or mapped.");
    }

    // Partial iff the caller asked for fewer blocks than the file carries.
    // Kept as one bool rather than re-comparing per tensor so the ordinary
    // (full-load) path never evaluates the skip predicate at all.
    const bool partial = max_blocks < metadata_.block_count;

    for (const auto &[name, meta] : metadata_.tensor_inventory)
    {
        if (exclude && exclude->count(name)) continue;
        if (partial) {
            // The output head and final norm are never read by a forward pass
            // truncated after any block < block_count — verify never decodes,
            // so there is no logit to compute and nothing reads them — unless
            // the caller reads logits after its last loaded block
            // (keep_output_head: --lens-verdict).
            if (!keep_output_head && (name == "output_norm.weight" || name == "output.weight")) continue;
            if (is_skipped_block_tensor(name, max_blocks)) continue;
        }
        std::vector<int64_t> shape(meta.shape.begin(), meta.shape.end());
        ggml_tensor *tensor = ggml_new_tensor(ctx, meta.type, shape.size(), shape.data());
        if (!tensor)
        {
            throw GGUFLoadError("Failed to create tensor: " + name);
        }
        ggml_set_name(tensor, name.c_str());

        // NOTE: tensor->data is NOT set here.
        // Caller must use get_tensor_data() and ggml_backend_tensor_set()

        tensors[name] = tensor;
    }
    std::cout << "Successfully created " << tensors.size() << " tensor metadata entries."
              << (partial ? " (partial load: max_blocks=" + std::to_string(max_blocks) + ")" : "")
              << std::endl;
}

// Get raw pointer to tensor data in mmap'd file
const void* GGUFLoader::mapped_base() const
{
    if (!file_mapper_) {
        throw GGUFLoadError(
            "mapped_base: file mapping expected to be live, got released "
            "(release_file_mapping() already ran)");
    }
    if (split_count_ > 1) {
        throw GGUFLoadError(
            "mapped_base: a single-file GGUF expected (the mapping covers one file), actual a split GGUF of " +
            std::to_string(split_count_) + " shards");
    }
    return static_cast<const void*>(file_mapper_->data());
}

size_t GGUFLoader::mapped_size() const
{
    if (!file_mapper_) {
        throw GGUFLoadError(
            "mapped_size: file mapping expected to be live, got released "
            "(release_file_mapping() already ran)");
    }
    if (split_count_ > 1) {
        throw GGUFLoadError(
            "mapped_size: a single-file GGUF expected (the mapping covers one file), actual a split GGUF of " +
            std::to_string(split_count_) + " shards");
    }
    return file_mapper_->size();
}

const void* GGUFLoader::get_tensor_data(const std::string& name) const
{
    if (!is_loaded_) {
        throw GGUFLoadError("Model not loaded");
    }
    auto it = metadata_.tensor_inventory.find(name);
    if (it == metadata_.tensor_inventory.end()) {
        throw GGUFLoadError("Tensor not found: " + name);
    }
    return tensor_bytes(it->second, 0);
}
