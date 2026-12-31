#include "model_registry.h"

#include "qwen3.h"
#include "qwen35.h"
#include "qwen36.h"
#include "qwen4.h"
#include "gemma3.h"
#include "gemma4.h"
#include "gemma_embedding2.h"
#include "muse_glimmer.h"

#include <map>
#include <set>
#include <mutex>
#include <stdexcept>

namespace {

struct ModelEntry {
    ForwardPassFactory              factory;
    InventoryValidator              validator;
    TokenizerConfig                 tokenizer_config;
    std::unique_ptr<ChatTemplate>   chat_template;
};

std::map<std::string, ModelEntry>& registry()
{
    static std::map<std::string, ModelEntry> r;
    return r;
}

std::mutex& registry_mu()
{
    static std::mutex m;
    return m;
}

// Kept apart from ModelEntry: register_model overwrites its entry, and a
// host-mapped list must survive a re-registration of the recipe.
std::map<std::string, std::vector<std::string>>& host_mapped()
{
    static std::map<std::string, std::vector<std::string>> r;
    return r;
}

// Apart from ModelEntry for the same reason.
std::set<std::string>& ready_scales()
{
    static std::set<std::string> r;
    return r;
}

std::map<std::string, StoredKvTypeRule>& stored_kv_rules()
{
    static std::map<std::string, StoredKvTypeRule> r;
    return r;
}
} // namespace

void register_host_mapped_tensors(const std::string& architecture,
                                  std::vector<std::string> tensor_names)
{
    std::lock_guard<std::mutex> g(registry_mu());
    host_mapped()[architecture] = std::move(tensor_names);
}

std::vector<std::string> lookup_host_mapped_tensors(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    auto it = host_mapped().find(architecture);
    return it == host_mapped().end() ? std::vector<std::string>{} : it->second;
}

void register_ready_scales(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    ready_scales().insert(architecture);
}

bool lookup_ready_scales(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    return ready_scales().count(architecture) > 0;
}

void register_stored_kv_type(const std::string& architecture, StoredKvTypeRule rule)
{
    std::lock_guard<std::mutex> g(registry_mu());
    stored_kv_rules()[architecture] = rule;
}

ggml_type stored_kv_type(const std::string& architecture, ggml_type requested)
{
    std::lock_guard<std::mutex> g(registry_mu());
    auto it = stored_kv_rules().find(architecture);
    return it == stored_kv_rules().end() ? requested : it->second(requested);
}

void register_model(const std::string& architecture,
                    ForwardPassFactory  factory,
                    InventoryValidator  validator,
                    TokenizerConfig     tokenizer_config,
                    std::unique_ptr<ChatTemplate> chat_template)
{
    std::lock_guard<std::mutex> g(registry_mu());
    registry()[architecture] = ModelEntry{
        std::move(factory),
        std::move(validator),
        std::move(tokenizer_config),
        std::move(chat_template),
    };
}

void unregister_model(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    registry().erase(architecture);
}

bool is_architecture_registered(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    return registry().count(architecture) > 0;
}

std::vector<std::string> registered_architectures()
{
    std::lock_guard<std::mutex> g(registry_mu());
    std::vector<std::string> out;
    out.reserve(registry().size());
    for (const auto& [k, _] : registry()) out.push_back(k);
    return out;
}

InventoryValidator lookup_inventory_validator(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    auto it = registry().find(architecture);
    if (it == registry().end()) {
        std::string registered;
        for (const auto& [k, _] : registry()) {
            if (!registered.empty()) registered += ", ";
            registered += "'" + k + "'";
        }
        throw std::runtime_error(
            "lookup_inventory_validator: expected one of: " + registered +
            ", got '" + architecture + "'");
    }
    return it->second.validator;
}

TokenizerConfig lookup_tokenizer_config(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    auto it = registry().find(architecture);
    if (it == registry().end()) {
        std::string registered;
        for (const auto& [k, _] : registry()) {
            if (!registered.empty()) registered += ", ";
            registered += "'" + k + "'";
        }
        throw std::runtime_error(
            "lookup_tokenizer_config: expected one of: " + registered +
            ", got '" + architecture + "'");
    }
    return it->second.tokenizer_config;
}

const ChatTemplate* lookup_chat_template(const std::string& architecture)
{
    std::lock_guard<std::mutex> g(registry_mu());
    auto it = registry().find(architecture);
    if (it == registry().end()) {
        std::string registered;
        for (const auto& [k, _] : registry()) {
            if (!registered.empty()) registered += ", ";
            registered += "'" + k + "'";
        }
        throw std::runtime_error(
            "lookup_chat_template: expected one of: " + registered +
            ", got '" + architecture + "'");
    }
    // An encoder (gemma-embedding2) registers no template: it has no turns to
    // render. Refuse here rather than hand a caller a null to dereference.
    if (!it->second.chat_template)
        throw std::runtime_error(
            "lookup_chat_template: architecture '" + architecture +
            "' chat template: expected one, got none (an embedding model has no chat; "
            "serve it with qwenium-server --embed, or run qwenium --embed)");
    return it->second.chat_template.get();
}

std::unique_ptr<ForwardPassBase> create_forward_pass(
    const Model&    model,
    const ModelMetadata* metadata,
    uint32_t             context_len,
    uint32_t             max_batch_size,
    ggml_type            kv_type)
{
    ForwardPassFactory factory;
    {
        std::lock_guard<std::mutex> g(registry_mu());
        auto it = registry().find(metadata->architecture);
        if (it == registry().end()) {
            std::string registered;
            for (const auto& [k, _] : registry()) {
                if (!registered.empty()) registered += ", ";
                registered += "'" + k + "'";
            }
            throw std::runtime_error(
                "create_forward_pass: expected one of: " + registered +
                ", got '" + metadata->architecture + "'");
        }
        factory = it->second.factory;
    }
    std::unique_ptr<ForwardPassBase> fp = factory(model, metadata, context_len, max_batch_size, kv_type);
    // Expert streaming (--expert-cache-gb): null unless the model was loaded with
    // an expert store, in which case every MoE builder asks it for its operands.
    fp->set_expert_banks(model.expert_banks());
    return fp;
}

void register_builtin_models()
{
    auto qwen3_factory = [](const Model& m, const ModelMetadata* meta,
                            uint32_t ctx, uint32_t bs, ggml_type kvt) {
        return std::make_unique<Qwen3ForwardPass>(m, meta, ctx, bs, kvt);
    };
    register_model("qwen2", qwen3_factory, validate_qwen3_inventory,
                   qwen_tokenizer_config(), std::make_unique<QwenChatTemplate>());
    register_model("qwen3", qwen3_factory, validate_qwen3_inventory,
                   qwen_tokenizer_config(), std::make_unique<QwenChatTemplate>());

    register_model("qwen35",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<Qwen35ForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_qwen35_inventory,
        qwen_tokenizer_config(), std::make_unique<QwenChatTemplate>());

    register_model("qwen35moe",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<Qwen36ForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_qwen36_inventory,
        qwen_tokenizer_config(), std::make_unique<QwenChatTemplate>());

    // Qwen4 (Qwen4-35B-A3B): the Qwen 3.5-family blocks under hyper-connections
    // and QSA sparse attention — models/qwen4.h. Its own chat format (the
    // effort system turn, "<think>" opened by the generation prompt).
    register_model("qwen4exp",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<Qwen4ForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_qwen4_inventory,
        qwen_tokenizer_config(), std::make_unique<Qwen4ChatTemplate>());
    // The 11.5 GB n-gram table is only ever row-gathered: read in place.
    register_host_mapped_tensors("qwen4exp", {"per_layer_token_embd.weight"});
    register_stored_kv_type("qwen4exp", &Qwen4ForwardPass::stored_kv_type);

    register_model("gemma3",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<Gemma3ForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_gemma3_inventory,
        gemma3_tokenizer_config(), std::make_unique<GemmaChatTemplate>());

    // Gemma 4 (26B-A4B-It text-only).
    // Tokenizer config and chat template are wired now so loader-side
    // metadata dispatch can resolve "gemma4".  The forward-pass factory
    // produces a stub that throws on construction; PR G4.8 replaces it.
    // Reuses GemmaChatTemplate (basic <start_of_turn>/<end_of_turn>
    // rendering — the IT model's tool-calling Jinja is out of scope; see
    // docs/plan-gemma-impl.md → Phase G4 → "Out of scope for G4").
    register_model("gemma4",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<Gemma4ForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_gemma4_inventory,
        gemma4_tokenizer_config(),
        // Gemma 4 IT uses native <|turn>...<turn|> markers — not the
        // <start_of_turn>/<end_of_turn> shape Gemma 3 has.  Using
        // GemmaChatTemplate here makes the IT model hallucinate
        // <tool_call|> because the prompt structure doesn't match its
        // training distribution.
        std::make_unique<Gemma4ChatTemplate>());

    // Muse Glimmer 1.5 (Meta, dense 30B). Its chat and tool format is one thing
    // (loader/tool_format, Atem); the template here is a view of it.
    register_model("muse-glimmer",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t bs, ggml_type kvt) {
            return std::make_unique<MuseGlimmerForwardPass>(m, meta, ctx, bs, kvt);
        },
        validate_muse_glimmer_inventory,
        muse_glimmer_tokenizer_config(), std::make_unique<MuseChatTemplate>());
    register_ready_scales("muse-glimmer");   // dense, writes with guesses

    // EmbeddingGemma-2 — an encoder (2026-10-07). No chat template; batch size
    // and KV type have nothing to size (no slots, no cache). Driven through
    // engine/embed, never through prefill/decode.
    register_model("gemma-embedding2",
        [](const Model& m, const ModelMetadata* meta, uint32_t ctx, uint32_t, ggml_type) {
            return std::make_unique<GemmaEmbedding2ForwardPass>(m, meta, ctx);
        },
        validate_gemma_embedding2_inventory,
        gemma_embedding2_tokenizer_config(),
        nullptr);
}
