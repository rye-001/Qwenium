#pragma once
// model.h — the loaded model: metadata, tokenizer vocabulary, and weights.
//
// Responsibility: hold everything a GGUF file turns into — ModelMetadata (arch
//   hyperparameters, the tokenizer's vocab/merges/scores, special-token ids, the
//   raw KV bag for family-specific keys, the weights hash) and the bound
//   ggml_tensor* weights, laid out per layer in TransformerBlock. Owns the
//   backend and the load path; does NOT build graphs — recipes in src/models/
//   do that, reading their weights from here.
// State owned: the backend buffer holding all weights, and the metadata.
// Invariants:
//   - The file mapping is RELEASED after the weights are copied into the backend
//     buffer (release_file_mapping). Not tidiness: the copy faults in every page,
//     so holding the mapping keeps a second full copy of the weights resident for
//     the process lifetime — measured 5.31 -> 1.75 GB steady-state RSS on
//     Qwen3.5-0.8B. Afterwards the loader's tensor-data accessors throw rather
//     than dereference a released mapping. Load-time PEAK is unaffected (source
//     and destination are both live during the copy): plan loading against 2x
//     model size, serving against 1x.
//   - TransformerBlock is a union of every family's slots; a recipe reads only
//     the ones its architecture defines, and nullptr means "this family has no
//     such tensor", not "missing".
// Fail-loud gap (architecture.md §12): assign_tensor_pointers' newer branches
//   use require(), which names the architecture and the tensor; the older ones
//   still use tensors.at() and throw an unnamed std::out_of_range.
// Unit tests: tests/unit/test_gguf_loader.cpp, tests/unit/test_gguf_kv_bag.cpp

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <optional>
#include "ggml.h"
#include "ggml-backend.h"
#include "loader/gguf_value.h"

class GGUFLoader;
class Tokenizer;
namespace qinf::engine { class ExpertStore; struct ExpertDiscovery; }
namespace qinf::layers { class IExpertBanks; }

struct TensorMetadata {
    std::string name;
    ggml_type type;
    std::vector<uint64_t> shape;
    uint64_t offset;
    // Which file of a split GGUF holds the data (0 = the file passed to the
    // loader, i.e. "-00001-of-N"). Always 0 for a single-file GGUF.
    uint32_t split_idx = 0;
};

// Tokenizer-specific structures
enum class TokenType : uint8_t {
    NORMAL = 1,
    UNKNOWN = 2,
    CONTROL = 3,
    USER_DEFINED = 4,
    UNUSED = 5,
    BYTE = 6
};

struct ModelMetadata {
    // Model metadata
    std::string model_name;
    std::string architecture;
    uint32_t block_count;
    uint32_t attention_head_count;
    uint32_t attention_head_count_kv;
    uint32_t embedding_length;
    uint32_t feed_forward_length;
    uint32_t context_length;
    uint32_t vocab_size;
    uint32_t attention_key_length;
    uint32_t attention_value_length;
    float rope_freq_base = 0.0f;
    float rms_norm_eps   = 0.0f;

    // Tokenizer metadata (from GGUF)
    std::string tokenizer_type;              // "gpt2" tokenizer.ggml.model
    std::string tokenizer_pre;               // "qwen2" tokenizer.ggml.pre
    std::vector<std::string> id_to_token;    // tokenizer.ggml.tokens [151936 elements]
    std::vector<TokenType> token_types;      // tokenizer.ggml.token_type [151936 elements]
    std::vector<std::string> merges;         // tokenizer.ggml.merges [151387 elements]
    std::vector<float>      scores;          // tokenizer.ggml.scores (llama/sentencepiece)

    // Special token IDs (from GGUF)
    int32_t eos_token_id = -1;       // 151645
    int32_t bos_token_id = -1;       // 151643
    int32_t padding_token_id = -1;   // 151643
    int32_t unknown_token_id = -1;   // tokenizer.ggml.unknown_token_id
    bool add_bos_token = false;

    // All token IDs that signal end-of-generation: primary EOS plus any
    // end-of-turn token (e.g. <|im_end|> for Qwen, <end_of_turn> for Gemma).
    // Populated by the loader; callers should iterate this instead of
    // hard-coding token strings.
    std::vector<int32_t> stop_token_ids;
    
    std::unordered_map<std::string, TensorMetadata> tensor_inventory;

    // Content identity of the model weights: a hash of the tensor inventory
    // (name + ggml_type + shape + offset, name-sorted) folded with the
    // architecture string. Captures arch + shape + quant + layout cheaply (no
    // weight-data read). Feeds CompatHeader::weights_hash so a session / prefix
    // blob built against different weights is refused fail-loud. NOTE: two
    // finetunes with a byte-identical inventory hash the same — sufficient for
    // the single-node local prefix library (same file reused); a sampled-byte
    // digest is the cross-node hardening if ever needed. 0 = not computed.
    uint64_t weights_hash = 0;

    // Raw GGUF KVs; family-specific fields read from here (typed members are universal-only).
    GGUFKVBag raw_kv;

    // How many trailing blocks are an MTP draft head rather than real decode
    // layers (docs/plan-mtp-decode.md §4).  Qwen3.8 ships one — block_count 65
    // is 64 layers plus the head; Qwen3.5 ships none, and 0 just means "decode
    // all block_count blocks".  Validators reject a head bigger than the model.
    //
    // Each family spells the key with its own arch prefix, so compose it
    // ("qwen35.nextn_predict_layers", "qwen35moe.nextn_predict_layers", ...).
    uint32_t nextn_predict_layers() const {
        return raw_kv.get_uint32_opt(architecture + ".nextn_predict_layers").value_or(0);
    }
};

// Structs to hold the model's tensors
struct TransformerBlock {
    // Attention (used by full attention layers in all architectures)
    struct ggml_tensor* attn_norm_weight = nullptr;
    struct ggml_tensor* attn_q_weight = nullptr;
    struct ggml_tensor* attn_k_weight = nullptr;
    struct ggml_tensor* attn_v_weight = nullptr;
    struct ggml_tensor* attn_output_weight = nullptr;

    // Qwen3/Qwen35 full-attention-specific
    struct ggml_tensor* attn_q_norm_weight = nullptr;
    struct ggml_tensor* attn_k_norm_weight = nullptr;

    // Qwen2-specific
    struct ggml_tensor* attn_q_bias = nullptr;
    struct ggml_tensor* attn_k_bias = nullptr;
    struct ggml_tensor* attn_v_bias = nullptr;

    // Feed-forward (shared by all layer types)
    struct ggml_tensor* ffn_norm_weight = nullptr;   // "ffn_norm" for qwen2/3, "post_attention_norm" for qwen35
    struct ggml_tensor* ffn_gate_weight = nullptr;
    struct ggml_tensor* ffn_up_weight = nullptr;
    struct ggml_tensor* ffn_down_weight = nullptr;

    // === SSM/DeltaNet tensors (qwen35 and qwen35moe DeltaNet layers) ===
    struct ggml_tensor* ssm_a = nullptr;             // learned log-decay
    struct ggml_tensor* ssm_conv1d_weight = nullptr; // causal conv
    struct ggml_tensor* ssm_dt_bias = nullptr;       // timestep bias
    struct ggml_tensor* ssm_alpha_weight = nullptr;  // gate projection (decay)
    struct ggml_tensor* ssm_beta_weight = nullptr;   // gate projection (update)
    struct ggml_tensor* attn_qkv_weight = nullptr;   // fused QKV
    struct ggml_tensor* attn_gate_weight = nullptr;  // output gate
    struct ggml_tensor* ssm_norm_weight = nullptr;   // RMS norm on SSM output
    struct ggml_tensor* ssm_out_weight = nullptr;    // output projection

    // === Qwen4 (qwen4exp) only: the DeltaNet projections as the merged GGUF
    // tensors, so the recipe can run one matmul each (see DeltaNetShape). The
    // split views above stay set; every other recipe leaves these null.
    struct ggml_tensor* attn_qkv_gate_merged  = nullptr; // [n_embd, qkv + z]
    struct ggml_tensor* ssm_beta_alpha_merged = nullptr; // [n_embd, beta + alpha]

    // === MoE FFN tensors (qwen35moe — all layers) ===
    // Tensor name → GGUF key
    struct ggml_tensor* moe_router_weight     = nullptr; // ffn_gate_inp.weight       [n_embd, n_experts]
    struct ggml_tensor* moe_shexp_gate        = nullptr; // ffn_gate_inp_shexp.weight [n_embd]
    struct ggml_tensor* moe_exp_gate_weight   = nullptr; // ffn_gate_exps.weight      [n_embd, d_ffn, n_experts]
    struct ggml_tensor* moe_exp_up_weight     = nullptr; // ffn_up_exps.weight        [n_embd, d_ffn, n_experts]
    struct ggml_tensor* moe_exp_down_weight   = nullptr; // ffn_down_exps.weight      [d_ffn, n_embd, n_experts]
    struct ggml_tensor* moe_shexp_gate_w      = nullptr; // ffn_gate_shexp.weight     [n_embd, d_ffn]
    struct ggml_tensor* moe_shexp_up_weight   = nullptr; // ffn_up_shexp.weight       [n_embd, d_ffn]
    struct ggml_tensor* moe_shexp_down_weight = nullptr; // ffn_down_shexp.weight     [d_ffn, n_embd]

    // === NextN / MTP head tensors (MTP GGUFs only — qwen35moe, qwen35) ===
    // Present on the last `nextn_predict_layers` blocks. A NextN block is an
    // ordinary full-attention block (the fields above — with MoE FFN on
    // qwen35moe, dense FFN on qwen35) *plus* these four.
    // The head predicts token t+1 from the main model's last hidden state; see
    // docs/plan-mtp-decode.md §4. enorm/hnorm are Gemma-style (1+w) RMSNorms.
    struct ggml_tensor* nextn_eh_proj           = nullptr; // nextn.eh_proj.weight          [2*n_embd, n_embd]
    struct ggml_tensor* nextn_enorm             = nullptr; // nextn.enorm.weight            [n_embd]
    struct ggml_tensor* nextn_hnorm             = nullptr; // nextn.hnorm.weight            [n_embd]
    struct ggml_tensor* nextn_shared_head_norm  = nullptr; // nextn.shared_head_norm.weight [n_embd]
};

namespace qinf::engine {
// Every tensor of the file's NextN (MTP) head blocks, the last `nextn_predict_layers` ones; empty
// for a file without a head.
std::vector<std::string> mtp_head_tensors(const ModelMetadata& meta);
}  // namespace qinf::engine

class Model {
public:
    Model();
    ~Model();

    // `allow_multimodal=true` opts out of the load-time multimodal-only
    // refusal — the caller is supplying a vision projector (mmproj) and will
    // run the vision pipeline, so a checkpoint carrying image-placeholder
    // tokens is expected, not a misuse. Default false keeps the fail-loud
    // guard for the text-only path.
    void load_metadata(const std::string& model_path, bool allow_multimodal = false);
    // `max_blocks` (default: every block — byte-for-byte the pre-existing
    // behavior): when finite, loads token_embd.weight plus blk.{0..max_blocks-1}.*
    // only, skipping output_norm.weight, output.weight, and every block from
    // max_blocks on. This is --lens-verify-only's mechanism (server_lens.h,
    // http_server.cpp): a /v1/verify pass truncated at
    // DecodePolicy::truncate_after_layer == max_blocks-1 never reads a block
    // at or past max_blocks (causality — an attention layer cannot depend on
    // one above it), so the omitted weights are provably unreachable, not a
    // guess. Blocks beyond max_blocks stay in `blocks_` (sized block_count,
    // for index validity) as default-constructed — every pointer nullptr.
    //
    // Metal-only: the copy-avoiding filter lives in the backend-buffer load
    // path (Path B below); the CPU-only path (Path A) still loads every
    // tensor regardless of max_blocks, so a partial request without a Metal
    // backend is refused fail-loud rather than silently loading (and paying
    // for) the full model while claiming a saving that did not happen.
    //
    // `keep_output_head` (default false): on a partial load, also load
    // output_norm.weight and output.weight (when the file has one; a tied model
    // reads token_embd), so logits can be read after the last loaded block —
    // --lens-verdict on a --lens-verify-only server. No effect on a full load.
    void load_tensors(uint32_t max_blocks = UINT32_MAX, bool keep_output_head = false);

    // Opt-in: back the weights buffer with the GGUF's mmap'd pages
    // (ggml_backend_dev_buffer_from_host_ptr) instead of allocating a fresh
    // backend buffer and copying every tensor into it. Removes the load-time
    // 2x peak (the copy needs source mapping and destination buffer live at
    // the same instant) and leaves weight pages clean/file-backed rather than
    // dirty. Byte-identical by construction: same bytes, different provenance.
    // Takes split GGUFs; large stretches of a file the model does not load are
    // left out (engine/mapped_weights.h). The files must not change while the
    // model lives. Must be set BEFORE load_tensors(). Metal path only: without
    // Metal load_tensors() throws.
    void set_mmap_weights(bool on) { mmap_weights_ = on; }
    bool mmap_weights() const { return mmap_weights_; }

    // Host-mapped tensors (model_registry.h, lookup_host_mapped_tensors): these
    // are NOT copied into the Metal weights buffer. Each gets a CPU backend
    // buffer over its bytes in the mapped GGUF, and that file's mapping stays
    // open for the model's lifetime. Every name must be in the file (fail-loud).
    // The override replaces the architecture's registered list — a test uses
    // it to host-map a tensor of a model whose recipe registers none. Must be
    // set BEFORE load_tensors(). Metal path (Path B) only.
    void set_host_mapped_tensors(std::vector<std::string> names) {
        host_mapped_override_ = std::move(names);
        has_host_mapped_override_ = true;
    }
    // Ready scales (engine/ready_scales.h, lookup_ready_scales): the Q4_K matrices are written out as
    // Q4_1. Overrides the architecture's registered choice; set BEFORE load_tensors(). Whatever was
    // chosen, only on a GPU that reads prompts from Q4_1, and never with mmap-weights or streamed experts.
    void set_ready_scales(bool on) { ready_scales_override_ = on; }
    // Did the last load_tensors() do it? A drafter for this model follows.
    bool ready_scales() const { return ready_scales_; }

    // Names actually host-mapped by the last load_tensors().
    const std::vector<std::string>& host_mapped_tensors() const { return host_mapped_; }


    // Expert streaming (--expert-cache-gb, engine/expert_store.h). Both must be
    // called/decided BEFORE load_tensors(). set_expert_cache_bytes(N > 0): the
    // expert weight tensors of the file are NOT loaded — the model keeps
    // shape-only stubs for them — and an ExpertStore of N bytes (caches + the
    // whole-layer buffers) is allocated instead and attached to the model's
    // scheduler. Metal path only; refused together with --mmap-weights.
    // discover_experts() (after load_metadata) lists the expert tensors with
    // their files and offsets, so the caller can plan and check memory before
    // anything loads. expert_banks() is null when streaming is off.
    void set_expert_cache_bytes(size_t bytes) { expert_cache_bytes_ = bytes; }
    size_t expert_cache_bytes() const { return expert_cache_bytes_; }
    // --speculative mtp on qwen4exp with an expert cache: the NextN block's experts load as ordinary
    // resident weights (the head's graph reads them directly, never the banks). Decide before
    // discover_experts() / load_tensors(); off = they are stubs, never loaded.
    void set_expert_nextn_resident(bool on) { expert_nextn_resident_ = on; }
    // The NextN (MTP) head's blocks: every recipe holds them out of its stack, only --speculative mtp
    // reads them. false = load_tensors() leaves them in the file (Qwen4: 566 MiB of GPU memory less).
    // Decide before load_tensors(); no effect on a file without a head, nor on the CPU-only load path,
    // which has no filter. Default true: whoever loads a model without saying gets all of it.
    void set_load_mtp_head(bool on) { load_mtp_head_ = on; }
    qinf::engine::ExpertDiscovery discover_experts() const;
    qinf::engine::ExpertStore* expert_store() const { return expert_store_.get(); }
    const qinf::layers::IExpertBanks* expert_banks() const;
    // Bytes of the weights buffers (0 before load_tensors).
    size_t weights_buffer_bytes() const;
    // Those of them that lie in the mapped files (set_mmap_weights); 0 for a copy.
    size_t mapped_weight_bytes() const { return mmap_weights_ ? weights_buffer_bytes() : 0; }
    // Weights this model will hold resident, in bytes: every tensor except the
    // ones left to the store (when expert streaming is requested), an MTP head
    // left out (set_load_mtp_head) and the host-mapped ones, from the
    // inventory — callable before load_tensors().
    size_t resident_weight_bytes() const;

    // Total trainable parameters, summed from the tensor inventory (every
    // tensor the GGUF ships, MoE experts and any NextN head included). This is
    // the real count for whatever file was loaded -- it does not guess from
    // block_count, and it needs no per-model table to keep current.
    uint64_t parameter_count() const;
    // parameter_count() rendered as a human label ("9.0B", "595M"). Returns
    // "unknown" only when the inventory is empty, which cannot happen after a
    // successful load.
    std::string get_parameter_count_string() const;
    void print_metadata() const;
    
    const ModelMetadata& get_metadata() const { return metadata_; }
    struct ggml_tensor* get_token_embedding_weight() const { return token_embd_weight_; }
    struct ggml_tensor* get_output_norm_weight() const { return output_norm_weight_; }
    struct ggml_tensor* get_output_weight() const { return output_weight_; }
    // Any loaded weight by its GGUF name; nullptr when absent. For a recipe
    // that binds its own per-layer weights instead of growing TransformerBlock
    // (Qwen4: hyper-connection and n-gram tensors no other recipe has).
    struct ggml_tensor* find_tensor(const std::string& name) const {
        auto it = tensors_by_name_.find(name);
        return it == tensors_by_name_.end() ? nullptr : it->second;
    }
    struct ggml_context* get_context() const { return model_context_; }
    const TransformerBlock& get_block(int i) const { return blocks_[i]; }
    const ggml_backend_t& get_backend_metal() const { return backend_metal_;}
    const ggml_backend_t& get_backend_cpu() const { return backend_cpu_;}
    
    // Phase 1: Backend getters (for future use in Phase 2/3)
    ggml_backend_sched_t get_scheduler() const { return sched_; }
    bool has_metal_backend() const { return backend_metal_ != nullptr; }

private:
    ModelMetadata metadata_;
    bool is_loaded_;
    std::unique_ptr<GGUFLoader> loader_;
    ggml_context* model_context_;

    // Phase 1: Backend infrastructure
    ggml_backend_t backend_cpu_;
    ggml_backend_t backend_metal_;
    ggml_backend_sched_t sched_;
    std::vector<ggml_backend_buffer_t> weights_buffers_;   // one copy, or one per mapped piece (mmap_weights_)
    bool mmap_weights_ = false;

    // Host-mapped tensors: their own no_alloc context, one CPU buffer each
    // over the mapped file (never copied).
    std::vector<std::string>           host_mapped_override_;
    bool                               has_host_mapped_override_ = false;
    std::vector<std::string>           host_mapped_;
    std::optional<bool>                ready_scales_override_;
    bool                               ready_scales_ = false;
    ggml_context*                      host_context_ = nullptr;
    std::vector<ggml_backend_buffer_t> host_buffers_;

    // Expert streaming: shape-only stubs for the expert tensors (own no_alloc
    // context, never given a buffer) and the store that serves them.
    size_t                                   expert_cache_bytes_ = 0;
    bool                                     expert_nextn_resident_ = false;
    bool                                     load_mtp_head_ = true;
    ggml_context*                            expert_stub_context_ = nullptr;
    std::unique_ptr<qinf::engine::ExpertStore> expert_store_;

    // Every loaded weight by name (find_tensor).
    std::unordered_map<std::string, ggml_tensor*> tensors_by_name_;

    // Tensors
    struct ggml_tensor* token_embd_weight_;
    struct ggml_tensor* output_norm_weight_;
    struct ggml_tensor* output_weight_;

    std::vector<TransformerBlock> blocks_;
    
    // Helper method for tensor assignment (reduces code duplication).
    // `loaded_blocks`: how many leading blocks actually have tensors in
    // `tensors` (see load_tensors' max_blocks). Blocks [loaded_blocks,
    // block_count) are left default-constructed (all-nullptr) instead of
    // require()'d — a partial load's whole point is that those tensors were
    // never read off disk. output_norm.weight / output.weight are require()'d
    // only when loaded_blocks == block_count (an ordinary full load): a real
    // GGUF always carries them, so this is not a softened guarantee on the
    // path that matters; on a partial load they are known-absent by
    // construction and read as optional instead.
    void assign_tensor_pointers(const std::unordered_map<std::string, ggml_tensor*>& tensors,
                                 uint32_t loaded_blocks);

    // Tokenizer
    std::unique_ptr<Tokenizer> tokenizer_;
public:
    Tokenizer* get_tokenizer() const { return tokenizer_.get(); }
};