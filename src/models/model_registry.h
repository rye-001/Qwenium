#pragma once
// model_registry.h — architecture → ForwardPass factory + tokenizer config
// + chat template dispatch.
//
// Each model recipe registers itself once at startup.  CLI dispatch becomes
// single-lookup calls into this registry — no architecture string literals
// outside src/models/.
//
// Fail-loud contract: looking up an unregistered architecture throws
// std::runtime_error naming the function, the expected list, and the actual
// architecture string.

#include "forward_pass_base.h"
#include "../loader/tokenizer_config.h"
#include "../loader/chat_template.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

using ForwardPassFactory = std::function<std::unique_ptr<ForwardPassBase>(
    const Model&        model,
    const ModelMetadata*     metadata,
    uint32_t                 context_len,
    uint32_t                 max_batch_size,
    ggml_type                kv_type)>;

// Per-architecture tensor-inventory validator.
// Throws std::runtime_error (naming slot, expected, actual) on failure.
using InventoryValidator = std::function<void(const ModelMetadata&)>;

// Register a factory + inventory validator + tokenizer config + chat template
// for an architecture string.  Overwrites if already present.
//
// tokenizer_config and chat_template default to {} / nullptr so existing
// three-argument call sites (e.g. unit-test fake registrations) keep working.
void register_model(const std::string& architecture,
                    ForwardPassFactory  factory,
                    InventoryValidator  validator,
                    TokenizerConfig     tokenizer_config = {},
                    std::unique_ptr<ChatTemplate> chat_template = nullptr);

// Unregister a factory (used in tests to clean up after registering fakes).
void unregister_model(const std::string& architecture);

// Returns true iff `architecture` is registered.
bool is_architecture_registered(const std::string& architecture);

// List currently registered architecture strings (for diagnostics).
std::vector<std::string> registered_architectures();

// Return the registered InventoryValidator for `architecture`.
// Throws std::runtime_error if the architecture is not registered.
InventoryValidator lookup_inventory_validator(const std::string& architecture);

// Return the TokenizerConfig registered for `architecture`.
// Throws std::runtime_error if the architecture is not registered.
TokenizerConfig lookup_tokenizer_config(const std::string& architecture);

// Return a non-owning pointer to the ChatTemplate registered for
// `architecture`.  Returns nullptr if the architecture was registered without
// a template (e.g. fake test registrations).
// Throws std::runtime_error if the architecture is not registered at all.
const ChatTemplate* lookup_chat_template(const std::string& architecture);

// Create a forward pass for the architecture in `metadata`. Throws
// std::runtime_error if the architecture is not registered.
// `kv_type` selects the attention KV cache element type (GGML_TYPE_F32 or
// GGML_TYPE_F16). It defaults to F32, which is byte-identical to the
// behaviour before the type became selectable; F16 halves KV memory and is
// opt-in per --kv-f16. Recurrent (DeltaNet/SSM) state is unaffected.
std::unique_ptr<ForwardPassBase> create_forward_pass(
    const Model&    model,
    const ModelMetadata* metadata,
    uint32_t             context_len,
    uint32_t             max_batch_size,
    ggml_type            kv_type = GGML_TYPE_F32);

// Host-mapped tensors: weights the model reads in place from the mapped GGUF
// (a CPU backend buffer over the file's pages) instead of copying them into
// the Metal weights buffer. For a tensor too large to belong on the GPU that
// is only ever row-gathered — Qwen4's 11.5 GB n-gram embedding table, of which
// a step touches 16 rows per token. ggml's scheduler runs the gather on the
// CPU (Metal claims only its own buffer types), so only the touched pages are
// ever read from disk. Empty for every architecture that does not register a
// list. Model::set_host_mapped_tensors overrides it per model.
void register_host_mapped_tensors(const std::string& architecture,
                                  std::vector<std::string> tensor_names);
std::vector<std::string> lookup_host_mapped_tensors(const std::string& architecture);

// Ready scales: the model's Q4_K matrices are written out as Q4_1 at load (engine/ready_scales.h),
// 11 % more memory for faster checks of guesses. For a dense model that writes with guesses. Off for
// every architecture that does not register it; Model::set_ready_scales overrides it per model.
void register_ready_scales(const std::string& architecture);
bool lookup_ready_scales(const std::string& architecture);

// The K/V type a recipe stores when `requested` is asked for. Most store what they are asked for;
// a recipe that does not (Qwen4: F32 becomes F16) registers its rule here and applies the same one
// itself. For whoever counts K/V memory before the recipe exists: the expert cache's checks.
using StoredKvTypeRule = ggml_type (*)(ggml_type requested);
void register_stored_kv_type(const std::string& architecture, StoredKvTypeRule rule);
ggml_type stored_kv_type(const std::string& architecture, ggml_type requested);

// Register all built-in model recipes (qwen2/3, qwen35, qwen35moe, gemma).
// Idempotent — safe to call multiple times. Call once from CLI startup.
void register_builtin_models();
