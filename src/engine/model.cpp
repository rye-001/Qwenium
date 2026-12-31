#include "model.h"
#include "../loader/gguf_loader.h"
#include "../loader/tokenizer.h"
#include "../loader/multimodal_check.h"
#include "../models/model_registry.h"
#include "expert_store.h"
#include "mapped_weights.h"
#include "ready_scales.h"
#include "../loader/platform.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#ifndef QWEN_DEFAULT_GRAPH_SIZE
#define QWEN_DEFAULT_GRAPH_SIZE 16384
#endif

namespace qinf::engine {
std::vector<std::string> mtp_head_tensors(const ModelMetadata& meta)
{
    std::vector<std::string> names;
    const uint32_t nextn = meta.nextn_predict_layers();
    for (uint32_t il = meta.block_count - std::min(nextn, meta.block_count); il < meta.block_count; ++il) {
        const std::string prefix = "blk." + std::to_string(il) + ".";
        for (const auto& [name, tm] : meta.tensor_inventory)
            if (name.compare(0, prefix.size(), prefix) == 0) names.push_back(name);
    }
    return names;
}
}  // namespace qinf::engine

namespace {
size_t inventory_bytes(const TensorMetadata& tm)
{
    size_t elems = 1;
    for (uint64_t d : tm.shape) elems *= static_cast<size_t>(d);
    const size_t ne0 = static_cast<size_t>(tm.shape.empty() ? 1 : tm.shape[0]);
    return ggml_row_size(tm.type, static_cast<int64_t>(ne0)) * (elems / ne0);
}
}  // namespace

Model::Model()
    : is_loaded_(false),
      model_context_(nullptr),
      token_embd_weight_(nullptr),
      output_norm_weight_(nullptr),
      output_weight_(nullptr),
      backend_cpu_(nullptr),
      backend_metal_(nullptr),
      sched_(nullptr)
{
    loader_ = std::make_unique<GGUFLoader>();

    // Phase 1: Initialize backend infrastructure
    std::cout << "[Phase 1] Initializing backends..." << std::endl;
    
    // Initialize CPU backend (always available)
    backend_cpu_ = ggml_backend_cpu_init();
    if (!backend_cpu_) {
        throw std::runtime_error("Failed to initialize CPU backend");
    }
    std::cout << "[Phase 1] CPU backend initialized" << std::endl;

#ifdef GGML_USE_METAL
    // Try to initialize Metal backend (optional)
    backend_metal_ = ggml_backend_metal_init();
    if (backend_metal_) {
        std::cout << "[Phase 1] Metal backend initialized - GPU acceleration available" << std::endl;
    } else {
        std::cout << "[Phase 1] Metal backend not available - using CPU only" << std::endl;
    }
#else
    std::cout << "[Phase 1] Metal support not compiled - using CPU only" << std::endl;
#endif

    // Create scheduler with available backends
    // NOTE: Scheduler will be used in Phase 3 for graph execution
    if (backend_metal_) {
        ggml_backend_t backends[] = {backend_metal_, backend_cpu_};
        sched_ = ggml_backend_sched_new(backends, nullptr, 2, QWEN_DEFAULT_GRAPH_SIZE, true, false);
        std::cout << "[Phase 1] Scheduler created with Metal + CPU backends" << std::endl;
    } else {
        ggml_backend_t backends[] = {backend_cpu_};
        sched_ = ggml_backend_sched_new(backends, nullptr, 1, QWEN_DEFAULT_GRAPH_SIZE, false, false);
        std::cout << "[Phase 1] Scheduler created with CPU backend only" << std::endl;
    }
    
    if (!sched_) {
        throw std::runtime_error("Failed to create backend scheduler");
    }
}

Model::~Model()
{
    // Free resources in reverse order of creation
    expert_store_.reset();   // its buffers belong to backend_metal_
    if (expert_stub_context_) {
        ggml_free(expert_stub_context_);
    }
    if (model_context_) {
        ggml_free(model_context_);
    }
    for (ggml_backend_buffer_t b : weights_buffers_) {
        ggml_backend_buffer_free(b);
    }
    for (ggml_backend_buffer_t b : host_buffers_) {
        ggml_backend_buffer_free(b);
    }
    if (host_context_) {
        ggml_free(host_context_);
    }
    if (sched_) {
        ggml_backend_sched_free(sched_);
    }
    if (backend_metal_) {
        ggml_backend_free(backend_metal_);
    }
    if (backend_cpu_) {
        ggml_backend_free(backend_cpu_);
    }
}

void Model::load_metadata(const std::string &model_path, bool allow_multimodal)
{
    loader_->load_model(model_path);
    loader_->extract_metadata(metadata_);

    // Refuse multimodal-only checkpoints at load time rather than at
    // generation time — UNLESS the caller is supplying a vision projector and
    // will drive the vision pipeline (allow_multimodal). This is the
    // "recognize if present" branch the detect/enforce split was built for
    // (multimodal_check.h): same metadata, opposite decision.
    if (!allow_multimodal)
        multimodal_check::enforce_text_only_or_throw(metadata_, model_path);

    is_loaded_ = true;
}

void Model::load_tensors(uint32_t max_blocks, bool keep_output_head)
{
    if (!is_loaded_) {
        throw GGUFLoadError("Metadata must be loaded before loading tensors.");
    }

    // Clamp: a caller passing block_count (or anything >=) means "everything",
    // same as the UINT32_MAX default -- both take the ordinary full-load path
    // below byte-for-byte. `partial` is the one flag every later branch reads.
    const uint32_t loaded_blocks = std::min(max_blocks, metadata_.block_count);
    const bool partial = loaded_blocks < metadata_.block_count;

    // Partial loading skips the copy for most weights, so it is Metal-only:
    // Path A (CPU-only, below) has no filtering and would silently load —
    // and pay to copy — every tensor while claiming a saving that never
    // happened. Refuse rather than lie about what ran.
    if (partial && !backend_metal_) {
        throw GGUFLoadError(
            "Model::load_tensors: parameter 'max_blocks' expected block_count (" +
            std::to_string(metadata_.block_count) + ", i.e. a full load) when no Metal "
            "backend is available, actual " + std::to_string(max_blocks) +
            " — partial loading is implemented only for the Metal backend-buffer "
            "load path (Path B); the CPU-only path loads every tensor unconditionally");
    }

    // Calculate memory needed for model weights
    size_t weights_size = loader_->calculate_tensors_memory_size();
    std::cout << "Calculated weights size: " << weights_size / (1024 * 1024) << " MB" << std::endl;

    // Choose loading path based on backend availability
    // Path A: CPU-only (backward compatible, original behavior)
    // Path B: Backend-based (new, for GPU offloading preparation)

    if (!backend_metal_) {
        if (expert_cache_bytes_ > 0)
            throw GGUFLoadError("Model::load_tensors: expert streaming expected a Metal backend (the caches live in GPU "
                                "memory), actual CPU only — refusing rather than loading every expert resident");
        if (mmap_weights_)
            throw GGUFLoadError("Model::load_tensors: mmap-weights expected a Metal backend (its buffers wrap the mapped "
                                "file), actual CPU only — refusing rather than copying every tensor");
        // ===== PATH A: CPU-ONLY (Original behavior) =====
        std::cout << "[Load Path] Using CPU-only mode (original)" << std::endl;
        
        struct ggml_init_params params = {
            .mem_size   = weights_size,
            .mem_buffer = NULL,
            .no_alloc   = false,
        };
        model_context_ = ggml_init(params);
        if (!model_context_) {
            throw GGUFLoadError("Failed to allocate model context.");
        }

        // Load tensors with data (original method). Path A never sees a
        // partial request (refused above), so this is always a full load.
        std::unordered_map<std::string, ggml_tensor *> tensors;
        loader_->load_all_tensors(model_context_, tensors);

        // Assign tensor pointers
        assign_tensor_pointers(tensors, metadata_.block_count);

    } else {
        // ===== PATH B: BACKEND-BASED (New for Metal GPU) =====
        std::cout << "[Load Path] Using backend-based loading (Metal available)" << std::endl;
        
        // Step 1: Create context for tensor metadata only (no data allocation yet)
        size_t metadata_size = 128 * 1024 * 1024; // 128MB for tensor structs
        struct ggml_init_params params = {
            .mem_size   = metadata_size,
            .mem_buffer = NULL,
            .no_alloc   = true,  // Don't allocate tensor data in context
        };
        model_context_ = ggml_init(params);
        if (!model_context_) {
            throw GGUFLoadError("Failed to create ggml context.");
        }

        // Step 2: Load tensor metadata (creates ggml_tensor structs without data).
        // `loaded_blocks` filters this to token_embd.weight + blk.{0..loaded_blocks-1}.*
        // when partial -- everything downstream (the copy loop and the mmap
        // wiring loop below both just iterate `tensors`) shrinks for free.
        // Host-mapped tensors stay out of the Metal weights buffer (Step 5b).
        host_mapped_ = has_host_mapped_override_ ? host_mapped_override_
                                                 : lookup_host_mapped_tensors(metadata_.architecture);
        const std::unordered_set<std::string> host_set(host_mapped_.begin(), host_mapped_.end());
        for (const std::string& name : host_mapped_) {
            if (!metadata_.tensor_inventory.count(name))
                throw GGUFLoadError(metadata_.architecture + ": host-mapped tensor \"" + name +
                                    "\" expected in the GGUF, actual absent");
        }

        // Expert streaming: the expert tensors stay out of the weights buffer
        // too (they are left to the ExpertStore); the model keeps stubs.
        qinf::engine::ExpertDiscovery experts;
        std::unordered_set<std::string> exclude_set = host_set;
        if (expert_cache_bytes_ > 0) {
            if (mmap_weights_)
                throw GGUFLoadError("Model::load_tensors: expert streaming expected no mmap-weights, actual both set");
            if (partial)
                throw GGUFLoadError("Model::load_tensors: expert streaming expected a full load, actual a partial load");
            experts = discover_experts();
            if (experts.layers.empty())
                throw GGUFLoadError(metadata_.architecture + ": expert streaming expected a MoE model "
                                    "(expert tensors in the GGUF), actual none");
            exclude_set.insert(experts.stub_names.begin(), experts.stub_names.end());
        }

        // The MTP head nobody will read stays in the file.
        if (!load_mtp_head_) {
            size_t n = 0, bytes = 0;
            for (const std::string& name : qinf::engine::mtp_head_tensors(metadata_)) {
                if (!exclude_set.insert(name).second) continue;   // already left to the expert store
                ++n;
                bytes += inventory_bytes(metadata_.tensor_inventory.at(name));
            }
            if (n > 0)
                std::cout << "MTP head left out: " << n << " tensors, " << bytes / (1024 * 1024)
                          << " MB (only --speculative mtp reads them)" << std::endl;
        }

        std::unordered_map<std::string, ggml_tensor *> tensors;
        loader_->load_tensor_metadata(model_context_, tensors, loaded_blocks, keep_output_head,
                                      exclude_set.empty() ? nullptr : &exclude_set);
        std::cout << "Loaded metadata for " << tensors.size() << " tensors"
                  << (partial ? " (partial load: " + std::to_string(loaded_blocks) + "/" +
                                std::to_string(metadata_.block_count) + " blocks)" : "")
                  << std::endl;

        if (mmap_weights_) {
            // ── mmap-backed weights ────────────────────────────────────────
            // Wrap the GGUF's already-mapped pages in backend buffers and
            // point every tensor into them. No copy, so no 2x load-time peak
            // (the copy path needs source mapping and destination buffer live
            // at the same instant) and the weight pages stay clean/file-backed
            // rather than dirty-anonymous: once the GPU has let go of them (ggml
            // keeps them wired for 3 minutes after the last graph) macOS can
            // drop them and read them again. Byte-identical by construction:
            // identical bytes, different provenance. The mappings are NOT
            // released afterwards -- the tensors address them for the process
            // lifetime.
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_metal_);
            if (!dev) {
                throw GGUFLoadError(
                    "mmap-weights: ggml_backend_get_device expected a device for "
                    "the Metal backend, got null");
            }

            // Where each loaded tensor lies (loader_->get_tensor_data checks the
            // file's bounds), then the stretches of the files worth a buffer.
            std::unordered_map<std::string, qinf::engine::MappedTensor> places;
            std::vector<qinf::engine::MappedTensor> all;
            for (const auto& [name, tensor] : tensors) {
                const uint32_t file = loader_->get_tensor_metadata(name).split_idx;
                const auto* src = static_cast<const std::byte*>(loader_->get_tensor_data(name));
                const auto* base = static_cast<const std::byte*>(loader_->mapped_base(file));
                all.push_back({file, static_cast<uint64_t>(src - base), ggml_nbytes(tensor)});
                places[name] = all.back();
            }
            const std::vector<qinf::engine::MappedPiece> pieces =
                qinf::engine::plan_mapped_pieces(all, FileMapper::page_size());

            const size_t first = weights_buffers_.size();
            for (const qinf::engine::MappedPiece& p : pieces) {
                auto* base = const_cast<std::byte*>(static_cast<const std::byte*>(loader_->mapped_base(p.file)));
                ggml_backend_buffer_t buffer = ggml_backend_dev_buffer_from_host_ptr(
                    dev, base + p.begin, p.end - p.begin, p.largest_tensor);
                if (!buffer) {
                    throw GGUFLoadError(
                        "mmap-weights: ggml_backend_dev_buffer_from_host_ptr expected "
                        "a buffer for bytes [" + std::to_string(p.begin) + ", " + std::to_string(p.end) +
                        ") of file " + std::to_string(p.file + 1) + ", got null (device reports "
                        "buffer_from_host_ptr unsupported?)");
                }
                weights_buffers_.push_back(buffer);
            }

            for (const auto& [name, tensor] : tensors) {
                const qinf::engine::MappedTensor& at = places.at(name);
                tensor->data   = const_cast<void*>(loader_->get_tensor_data(name));
                tensor->buffer = weights_buffers_[first + qinf::engine::mapped_piece_of(pieces, at)];
            }
            std::cout << "Mapped " << tensors.size() << " tensors onto the GGUF's own pages: " << pieces.size()
                      << " piece(s), " << weights_buffer_bytes() / (1024 * 1024) << " MB (0 bytes copied)" << std::endl;
        } else {
            // Step 3: Allocate backend buffer and associate all tensors with it
            // CRITICAL: ggml_backend_alloc_ctx_tensors allocates buffer AND sets tensor->buffer
            // On Apple Silicon with Metal, this uses unified memory that both CPU and GPU can access
            ready_scales_ = ready_scales_override_.value_or(lookup_ready_scales(metadata_.architecture)) &&
                            expert_cache_bytes_ == 0 && qinf::engine::ready_scales_supported(backend_metal_);
            std::unordered_set<std::string> written_out;
            if (ready_scales_) {
                size_t before = 0, after = 0;
                for (const auto& [name, tensor] : tensors) {
                    if (!qinf::engine::takes_ready_scales(tensor)) continue;
                    before += ggml_nbytes(tensor);
                    qinf::engine::retype_for_ready_scales(tensor);
                    after += ggml_nbytes(tensor);
                    written_out.insert(name);
                }
                std::cout << "Ready scales: " << written_out.size() << " Q4_K matrices written out as Q4_1 for faster checks of guesses, "
                          << before / (1024 * 1024) << " -> " << after / (1024 * 1024) << " MB (--mmap-weights keeps the file's own)" << std::endl;
            }
            std::cout << "Allocating Metal backend buffer and associating tensors..." << std::endl;
            ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(model_context_, backend_metal_);
            if (!buffer) {
                throw GGUFLoadError("Failed to allocate Metal backend buffer for tensors");
            }
            weights_buffers_.push_back(buffer);
        
            // Verify buffer allocation
            size_t buffer_size = weights_buffer_bytes();
            std::cout << "Metal buffer allocated: " << buffer_size / (1024 * 1024) << " MB" << std::endl;

            // Step 4: Copy tensor data from GGUF file into backend buffer
            // Now tensor->buffer is properly set, so ggml_backend_tensor_set() will work
            std::cout << "Copying tensor data to Metal backend buffer..." << std::endl;
            size_t tensors_copied = 0;
            size_t total_bytes_copied = 0;
        
            for (const auto& [name, tensor] : tensors) {
                // Verify tensor buffer was set by ggml_backend_alloc_ctx_tensors
                if (!tensor->buffer) {
                    throw GGUFLoadError("Tensor buffer not set after allocation for: " + name);
                }
                bool is_vocab_tensor = (name == "token_embd.weight" || name == "output.weight");

                // For all other tensors, do a direct wholesale copy.
                const void* src_data = loader_->get_tensor_data(name);
                if (!src_data) {
                    throw GGUFLoadError("Failed to get data for tensor: " + name);
                }
                size_t data_size = ggml_nbytes(tensor);
        
                // Copy data to backend buffer
                // On Metal with unified memory, this copies to memory accessible by both CPU and GPU
                if (written_out.count(name)) qinf::engine::set_with_ready_scales(tensor, src_data);
                else                         ggml_backend_tensor_set(tensor, src_data, 0, data_size);
                tensors_copied++;
                total_bytes_copied += data_size;
            
                // Progress indicator every 50 tensors
                if (tensors_copied % 50 == 0) {
                    std::cout << "  Progress: " << tensors_copied << "/" << tensors.size() 
                                << " tensors (" << (total_bytes_copied / (1024 * 1024)) << " MB)\r" 
                                << std::flush;
                }
            }
            std::cout << std::endl;
            std::cout << "Successfully copied " << tensors_copied << " tensors ("
                      << (total_bytes_copied / (1024 * 1024)) << " MB) to Metal backend buffer" << std::endl;
        
            // Assign tensor pointers
        }
        // Step 5b: host-mapped tensors. A CPU backend buffer over the tensor's
        // own bytes in the mapped GGUF — no copy, and only the pages a step
        // gathers are ever faulted in. The scheduler places ops that read it on
        // the CPU (Metal's supports_buft claims only Metal buffer types). Its
        // file's mapping is pinned so release_file_mapping() below keeps it.
        if (!host_set.empty()) {
            struct ggml_init_params hp = {
                .mem_size   = host_set.size() * ggml_tensor_overhead() + 1024,
                .mem_buffer = NULL,
                .no_alloc   = true,
            };
            host_context_ = ggml_init(hp);
            if (!host_context_)
                throw GGUFLoadError("host-mapped tensors: ggml_init expected a context, got null");
            size_t host_bytes = 0;
            for (const std::string& name : host_mapped_) {
                const TensorMetadata& meta = loader_->get_tensor_metadata(name);
                std::vector<int64_t> shape(meta.shape.begin(), meta.shape.end());
                ggml_tensor* t = ggml_new_tensor(host_context_, meta.type,
                                                 static_cast<int>(shape.size()), shape.data());
                ggml_set_name(t, name.c_str());
                void* src = const_cast<void*>(loader_->get_tensor_data(name));
                if (reinterpret_cast<uintptr_t>(src) % 32 != 0)
                    throw GGUFLoadError("host-mapped tensor \"" + name + "\": data address expected "
                                        "32-byte aligned (ggml CPU buffer), actual misaligned");
                ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(src, ggml_nbytes(t));
                if (!buf)
                    throw GGUFLoadError("host-mapped tensor \"" + name + "\": "
                                        "ggml_backend_cpu_buffer_from_ptr expected a buffer, got null");
                // WEIGHTS, not the default ANY: ggml's scheduler pins an op to
                // the backend of a WEIGHTS-buffer operand. With ANY the tensor is
                // an ordinary input, so a get_rows on it is placed on Metal and the
                // WHOLE tensor is copied into the compute buffer every graph —
                // 11 GB for Qwen4's table, a GPU out-of-memory (2026-12-05).
                ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                host_buffers_.push_back(buf);
                t->data   = src;
                t->buffer = buf;
                loader_->pin_mapping_for(name);
                tensors[name] = t;
                host_bytes += ggml_nbytes(t);
            }
            std::cout << "Host-mapped " << host_mapped_.size() << " tensor(s) in place, "
                      << host_bytes / (1024 * 1024) << " MB (not copied to Metal)" << std::endl;
        }

        // Expert stubs: tensors with shape and type but no buffer and no data. A
        // graph that read one would fail at scheduling, never decode garbage;
        // MoE builders replace them by the store's operands.
        if (expert_cache_bytes_ > 0) {
            struct ggml_init_params sp = {
                .mem_size   = experts.stub_names.size() * ggml_tensor_overhead() + 1024,
                .mem_buffer = NULL,
                .no_alloc   = true,
            };
            expert_stub_context_ = ggml_init(sp);
            if (!expert_stub_context_)
                throw GGUFLoadError("expert streaming: ggml_init expected a context, got null");
            for (const std::string& name : experts.stub_names) {
                const TensorMetadata& meta = loader_->get_tensor_metadata(name);
                std::vector<int64_t> shape(meta.shape.begin(), meta.shape.end());
                ggml_tensor* t = ggml_new_tensor(expert_stub_context_, meta.type,
                                                 static_cast<int>(shape.size()), shape.data());
                ggml_set_name(t, name.c_str());
                tensors[name] = t;
                for (auto& L : experts.layers)
                    for (auto& et : L.tensors)
                        if (et.name == name) et.stub = t;
            }
            std::cout << "Expert streaming: " << experts.stub_names.size()
                      << " expert tensor(s) left on disk (shape-only stubs, not loaded)" << std::endl;
        }

        assign_tensor_pointers(tensors, loaded_blocks);
        if (expert_cache_bytes_ > 0) {
            const qinf::engine::ExpertPlan plan =
                qinf::engine::plan_expert_memory(experts.layers, expert_cache_bytes_);
            expert_store_ = std::make_unique<qinf::engine::ExpertStore>(
                backend_metal_, std::move(experts.layers), plan);
            expert_store_->attach(sched_);
            std::cout << "Expert store: " << plan.places << " experts per layer cached, "
                      << expert_store_->allocated_bytes() / (1024 * 1024) << " MB allocated ("
                      << plan.cache_bytes / (1024 * 1024) << " MB caches + "
                      << plan.layer_buffer_bytes * qinf::engine::kExpertLayerBuffers / (1024 * 1024) << " MB two layer buffers)" << std::endl;
        }
        // keep_output_head asked for the final norm on a partial load; the
        // optional lookup above must then have found it (the output weight
        // itself may legitimately be absent — a tied model reads token_embd).
        if (partial && keep_output_head && !output_norm_weight_)
            throw GGUFLoadError(metadata_.architecture + ": parameter 'keep_output_head' expected "
                                "output_norm.weight loaded on the partial load, actual absent");
    }

    std::cout << "All tensors loaded and assigned successfully." << std::endl;

    // Weights now live in the backend buffer (Metal unified memory, or the
    // CPU-path ggml context). The GGUF mapping has been fully faulted in by
    // the copy above, so leaving it open costs a second resident copy of every
    // weight for the life of the process -- measured 1.4 GB on Qwen3.5-0.8B,
    // and ~13 GB on a 27B. Nothing reads it after this point: metadata was
    // extracted into owning structures, tensor pointers address the backend
    // buffer, and the tokenizer builds from metadata_. Release it.
    if (!mmap_weights_) {
        loader_->release_file_mapping();
    }

    // Tokenizer config comes from the model registry, not the GGUF.  The
    // architecture knows its invariants (e.g. Gemma always needs BOS); GGUF
    // fields like tokenizer.ggml.add_bos_token can disagree (Unsloth exports
    // ship Gemma GGUFs with add_bos_token=false because their Jinja template
    // emits {{ bos_token }} as text
    std::cout << "Initializing tokenizer..." << std::endl;
    TokenizerConfig tok_cfg = lookup_tokenizer_config(metadata_.architecture);
    tokenizer_ = std::make_unique<Tokenizer>(&metadata_, tok_cfg);
    std::cout << "Tokenizer initialized." << std::endl;
}

qinf::engine::ExpertDiscovery Model::discover_experts() const
{
    if (!is_loaded_)
        throw GGUFLoadError("Model::discover_experts: metadata expected loaded, actual not loaded");
    qinf::engine::ExpertDiscovery d = qinf::engine::discover_expert_tensors(metadata_, expert_nextn_resident_);
    for (auto& L : d.layers) {
        for (auto& t : L.tensors) {
            const GGUFLoader::TensorFileLocation loc = loader_->tensor_file_location(t.name);
            t.file = loc.path;
            t.file_offset = loc.offset;
        }
    }
    return d;
}

const qinf::layers::IExpertBanks* Model::expert_banks() const
{
    return expert_store_.get();
}

size_t Model::weights_buffer_bytes() const
{
    size_t bytes = 0;
    for (ggml_backend_buffer_t b : weights_buffers_) bytes += ggml_backend_buffer_get_size(b);
    return bytes;
}

size_t Model::resident_weight_bytes() const
{
    if (!is_loaded_)
        throw GGUFLoadError("Model::resident_weight_bytes: metadata expected loaded, actual not loaded");
    // Not resident: the experts left to the store, and the host-mapped tensors
    // (read in place from the mapped file, evictable page cache; Qwen4's n-gram table).
    std::unordered_set<std::string> left_out;
    {
        const std::vector<std::string> hm = has_host_mapped_override_ ? host_mapped_override_
                                                                      : lookup_host_mapped_tensors(metadata_.architecture);
        left_out.insert(hm.begin(), hm.end());
    }
    if (expert_cache_bytes_ > 0) {
        const auto d = qinf::engine::discover_expert_tensors(metadata_, expert_nextn_resident_);
        left_out.insert(d.stub_names.begin(), d.stub_names.end());
    }
    if (!load_mtp_head_) {
        const std::vector<std::string> head = qinf::engine::mtp_head_tensors(metadata_);
        left_out.insert(head.begin(), head.end());
    }
    size_t total = 0;
    for (const auto& [name, tm] : metadata_.tensor_inventory)
        if (!left_out.count(name)) total += inventory_bytes(tm);
    return total;
}

void Model::assign_tensor_pointers(const std::unordered_map<std::string, ggml_tensor*>& tensors,
                                    uint32_t loaded_blocks)
{
    const bool partial = loaded_blocks < metadata_.block_count;
    try {
        // Fail-loud tensor lookup: names the architecture and the missing tensor.
        // Every REQUIRED tensor goes through this. It used to serve only the
        // qwen35-family branches while the older ones called require(), which
        // throws an unnamed std::out_of_range — the caller learned that A tensor
        // was missing but not WHICH, on the one path where the answer is most
        // mechanical to give. Unified 2026-08-29 (architecture.md §12).
        // Genuinely OPTIONAL tensors still use tensors.find() and a null check;
        // absent is a legitimate state for those, not an error.
        auto require = [&](const std::string& key) -> ggml_tensor* {
            auto it = tensors.find(key);
            if (it == tensors.end()) {
                throw GGUFLoadError(
                    metadata_.architecture + ": missing tensor '" + key +
                    "': expected in block weights, got absent");
            }
            return it->second;
        };

        tensors_by_name_ = tensors;
        token_embd_weight_ = require("token_embd.weight");

        // Qwen4 binds its own blocks (Qwen4ForwardPass, via find_tensor): it has
        // no attn_norm / post_attention_norm / output_norm — hyper-connection
        // mixers replace every norm — and a dozen tensors TransformerBlock has
        // no field for. The registry's inventory validator already checked them.
        if (metadata_.architecture == "qwen4exp") {
            output_norm_weight_ = nullptr;
            auto out_it = tensors.find("output.weight");
            if (out_it != tensors.end()) output_weight_ = out_it->second;
            blocks_.resize(metadata_.block_count);
            return;
        }
        // A real GGUF always carries output_norm.weight, so on an ordinary
        // full load this stays require()'d -- no softened guarantee there.
        // A partial load (--lens-verify-only) never asked the loader for it
        // (GGUFLoader::load_tensor_metadata skips it whenever max_blocks <
        // block_count) -- it is known-absent by construction, not a load
        // failure, so read it optionally and leave it nullptr. Nothing
        // dereferences it on this path: verify always calls
        // build_prefill_graph(..., want_logits=false), and the output head is
        // the only reader.
        if (partial) {
            auto norm_it = tensors.find("output_norm.weight");
            output_norm_weight_ = (norm_it != tensors.end()) ? norm_it->second : nullptr;
        } else {
            output_norm_weight_ = require("output_norm.weight");
        }

        auto it = tensors.find("output.weight");
        if (it != tensors.end()) {
            output_weight_ = it->second;
        }

        blocks_.resize(metadata_.block_count);

        for (uint32_t i = 0; i < metadata_.block_count; ++i) {
            // Partial load: block i's tensors were never asked of the loader
            // (see GGUFLoader::load_tensor_metadata's max_blocks filter), so
            // there is nothing in `tensors` to require() here -- leave
            // blocks_[i] default-constructed (every TransformerBlock pointer
            // nullptr) and move on. Safe because the only reader of blocks_[i]
            // is a recipe's build_prefill_graph layer loop, and every recipe
            // bounds that loop with DecodePolicy::effective_layer_count() --
            // for i >= loaded_blocks that loop never runs (architecture.md
            // §6/§11: causality means a truncated pass cannot depend on a
            // layer at or past its cutoff, so it never needs to).
            if (i >= loaded_blocks) continue;
            // An MTP head left in the file (set_load_mtp_head): likewise nothing to bind.
            // The CPU-only path has no filter and loads it all the same.
            const bool head_block = i >= metadata_.block_count - metadata_.nextn_predict_layers();
            if (head_block && !load_mtp_head_ && backend_metal_) continue;

            std::string prefix = "blk." + std::to_string(i) + ".";

            // Shared: attention norm (pre-attention RMS norm)
            blocks_[i].attn_norm_weight = require(prefix + "attn_norm.weight");

            if (metadata_.architecture == "qwen35moe") {
                // Pre-FFN norm (called post_attention_norm in this family)
                blocks_[i].ffn_norm_weight = require(prefix + "post_attention_norm.weight");

                // MoE FFN tensors present in every layer
                blocks_[i].moe_router_weight     = require(prefix + "ffn_gate_inp.weight");
                blocks_[i].moe_shexp_gate        = require(prefix + "ffn_gate_inp_shexp.weight");
                blocks_[i].moe_exp_gate_weight   = require(prefix + "ffn_gate_exps.weight");
                blocks_[i].moe_exp_up_weight     = require(prefix + "ffn_up_exps.weight");
                blocks_[i].moe_exp_down_weight   = require(prefix + "ffn_down_exps.weight");
                blocks_[i].moe_shexp_gate_w      = require(prefix + "ffn_gate_shexp.weight");
                blocks_[i].moe_shexp_up_weight   = require(prefix + "ffn_up_shexp.weight");
                blocks_[i].moe_shexp_down_weight = require(prefix + "ffn_down_shexp.weight");

                // Inline arithmetic: tensor binding runs at load time, before any recipe exists.
                // Typed configs (Qwen35MoEConfig) are constructed by recipes after this runs —
                // chicken/egg. Use the same one-line formula the recipe and validators use.
                const uint32_t fai = metadata_.raw_kv.get_uint32("qwen35moe.full_attention_interval");
                // The last `nextn_predict_layers` blocks are the MTP/NextN head
                // (docs/plan-mtp-decode.md §4): a full attention+MoE block plus the
                // four nextn.* tensors, held out of the main decode stack by the
                // recipe. 0 for a standard (non-MTP) GGUF ⇒ n_main == block_count.
                const uint32_t nextn  = metadata_.nextn_predict_layers();
                const uint32_t n_main = metadata_.block_count - nextn;
                const bool is_nextn = (i >= n_main);
                // NextN blocks are attention-typed regardless of position.
                const bool is_full = is_nextn || ((fai > 0) && ((i % fai) == (fai - 1)));
                if (is_full) {
                    blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                    blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                    blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                    blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
                    blocks_[i].attn_q_norm_weight = require(prefix + "attn_q_norm.weight");
                    blocks_[i].attn_k_norm_weight = require(prefix + "attn_k_norm.weight");
                } else {
                    blocks_[i].ssm_a             = require(prefix + "ssm_a");
                    blocks_[i].ssm_conv1d_weight  = require(prefix + "ssm_conv1d.weight");
                    blocks_[i].ssm_dt_bias        = require(prefix + "ssm_dt.bias");
                    blocks_[i].ssm_alpha_weight   = require(prefix + "ssm_alpha.weight");
                    blocks_[i].ssm_beta_weight    = require(prefix + "ssm_beta.weight");
                    blocks_[i].attn_qkv_weight    = require(prefix + "attn_qkv.weight");
                    blocks_[i].attn_gate_weight   = require(prefix + "attn_gate.weight");
                    blocks_[i].ssm_norm_weight    = require(prefix + "ssm_norm.weight");
                    blocks_[i].ssm_out_weight     = require(prefix + "ssm_out.weight");
                }
                if (is_nextn) {
                    blocks_[i].nextn_eh_proj          = require(prefix + "nextn.eh_proj.weight");
                    blocks_[i].nextn_enorm            = require(prefix + "nextn.enorm.weight");
                    blocks_[i].nextn_hnorm            = require(prefix + "nextn.hnorm.weight");
                    blocks_[i].nextn_shared_head_norm = require(prefix + "nextn.shared_head_norm.weight");
                }
                continue;
            }

            // FFN (shared by qwen2/qwen3/qwen35)
            blocks_[i].ffn_gate_weight = require(prefix + "ffn_gate.weight");
            blocks_[i].ffn_up_weight   = require(prefix + "ffn_up.weight");
            blocks_[i].ffn_down_weight = require(prefix + "ffn_down.weight");

            if (metadata_.architecture == "qwen35") {
                // qwen35: FFN norm is called "post_attention_norm"
                blocks_[i].ffn_norm_weight = require(prefix + "post_attention_norm.weight");

                // Inline arithmetic: tensor binding runs at load time, before any recipe
                // exists.  Typed configs (Qwen35Config) are constructed by recipes after
                // this runs — chicken/egg.  Use the same formula the recipe and validator use.
                const uint32_t fai = metadata_.raw_kv.get_uint32("qwen35.full_attention_interval");
                // The last `nextn_predict_layers` blocks are the MTP/NextN head
                // (docs/plan-mtp-decode.md §4): a full gated-attention + dense-FFN block
                // plus the four nextn.* tensors, held out of the main decode stack by the
                // recipe.  0 for a standard (non-MTP) GGUF ⇒ n_main == block_count.
                // Qwen3.8-27B ships one (block_count 65 = 64 main + 1 NextN).
                const uint32_t nextn  = metadata_.nextn_predict_layers();
                const uint32_t n_main = metadata_.block_count - nextn;
                const bool is_nextn = (i >= n_main);
                // NextN blocks are attention-typed regardless of position.
                const bool is_full = is_nextn || ((fai > 0) && ((i % fai) == (fai - 1)));
                if (is_full) {
                    // Full softmax attention layer (every fai-th layer), or a NextN head block
                    blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                    blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                    blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                    blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
                    blocks_[i].attn_q_norm_weight = require(prefix + "attn_q_norm.weight");
                    blocks_[i].attn_k_norm_weight = require(prefix + "attn_k_norm.weight");
                } else {
                    // SSM (GatedDeltaNet) layer
                    blocks_[i].ssm_a              = require(prefix + "ssm_a");
                    blocks_[i].ssm_conv1d_weight  = require(prefix + "ssm_conv1d.weight");
                    blocks_[i].ssm_dt_bias        = require(prefix + "ssm_dt.bias");
                    blocks_[i].ssm_alpha_weight   = require(prefix + "ssm_alpha.weight");
                    blocks_[i].ssm_beta_weight    = require(prefix + "ssm_beta.weight");
                    blocks_[i].attn_qkv_weight    = require(prefix + "attn_qkv.weight");
                    blocks_[i].attn_gate_weight   = require(prefix + "attn_gate.weight");
                    blocks_[i].ssm_norm_weight    = require(prefix + "ssm_norm.weight");
                    blocks_[i].ssm_out_weight     = require(prefix + "ssm_out.weight");
                }
                if (is_nextn) {
                    blocks_[i].nextn_eh_proj          = require(prefix + "nextn.eh_proj.weight");
                    blocks_[i].nextn_enorm            = require(prefix + "nextn.enorm.weight");
                    blocks_[i].nextn_hnorm            = require(prefix + "nextn.hnorm.weight");
                    blocks_[i].nextn_shared_head_norm = require(prefix + "nextn.shared_head_norm.weight");
                }

            } else if (metadata_.architecture == "qwen3") {
                blocks_[i].ffn_norm_weight    = require(prefix + "ffn_norm.weight");
                blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
                blocks_[i].attn_q_norm_weight = require(prefix + "attn_q_norm.weight");
                blocks_[i].attn_k_norm_weight = require(prefix + "attn_k_norm.weight");

            } else if (metadata_.architecture == "qwen2") {
                blocks_[i].ffn_norm_weight    = require(prefix + "ffn_norm.weight");
                blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
                blocks_[i].attn_q_bias        = require(prefix + "attn_q.bias");
                blocks_[i].attn_k_bias        = require(prefix + "attn_k.bias");
                blocks_[i].attn_v_bias        = require(prefix + "attn_v.bias");
            } else if (metadata_.architecture == "gemma3") {
                // Gemma 3: GQA without biases, GeGLU FFN, QK-norm weights.
                // post_attention_norm / post_ffw_norm / attn_q_norm / attn_k_norm
                // are fetched by the recipe via ggml_get_tensor (G3-specific, not
                // in the generic TransformerBlock struct).
                blocks_[i].ffn_norm_weight    = require(prefix + "ffn_norm.weight");
                blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
            } else if (metadata_.architecture == "muse-glimmer") {
                // Muse Glimmer: QK norm and a gate on the attention output in
                // every layer. The two norms after the halves are fetched by
                // the recipe, like Gemma 3's.
                blocks_[i].ffn_norm_weight    = require(prefix + "ffn_norm.weight");
                blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                blocks_[i].attn_v_weight      = require(prefix + "attn_v.weight");
                blocks_[i].attn_q_norm_weight = require(prefix + "attn_q_norm.weight");
                blocks_[i].attn_k_norm_weight = require(prefix + "attn_k_norm.weight");
                blocks_[i].attn_gate_weight   = require(prefix + "attn_gate.weight");
                blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
            } else if (metadata_.architecture == "gemma4") {
                // Gemma 4 (G4.8):
                //   - QK-norm weights ARE bound to the block (q_norm/k_norm slots)
                //     because every layer uses them — unlike G3 which fetch
                //     them via ggml_get_tensor.
                //   - attn_v.weight is CONDITIONAL: present only on sliding
                //     layers; global layers reuse K as V (no attn_v in GGUF).
                //     Bind nullptr on global layers; the recipe checks
                //     `w.attn_v == nullptr` and aliases V == K accordingly.
                //   - Dual-FFN, MoE expert weights, sandwich norms, and
                //     layer_output_scale live outside the generic
                //     TransformerBlock struct and are resolved by the recipe
                //     via ggml_get_tensor (Gemma4ForwardPass::require_tensor).
                blocks_[i].ffn_norm_weight    = require(prefix + "ffn_norm.weight");
                blocks_[i].attn_q_weight      = require(prefix + "attn_q.weight");
                blocks_[i].attn_k_weight      = require(prefix + "attn_k.weight");
                blocks_[i].attn_output_weight = require(prefix + "attn_output.weight");
                blocks_[i].attn_q_norm_weight = require(prefix + "attn_q_norm.weight");
                blocks_[i].attn_k_norm_weight = require(prefix + "attn_k_norm.weight");
                {
                    // attn_v conditional — sliding-only.
                    auto v_it = tensors.find(prefix + "attn_v.weight");
                    blocks_[i].attn_v_weight =
                        (v_it != tensors.end()) ? v_it->second : nullptr;
                }
            }
        }
    }
    // Backstop, unreachable today: every required lookup goes through require(),
    // which throws a named GGUFLoadError. Kept so that if a bare .at() ever comes
    // back it still surfaces as a load error rather than an opaque std::exception
    // — but the named path above is the one that should fire.
    catch (const std::out_of_range &e) {
        throw GGUFLoadError("Error assigning tensor: " + std::string(e.what()));
    }
}

uint64_t Model::parameter_count() const
{
    uint64_t total = 0;
    for (const auto& [name, meta] : metadata_.tensor_inventory) {
        uint64_t elements = 1;
        for (uint64_t dim : meta.shape) {
            elements *= dim;
        }
        total += elements;
    }
    return total;
}

std::string Model::get_parameter_count_string() const
{
    const uint64_t params = parameter_count();
    if (params == 0) {
        return "unknown";
    }

    // Switch to "B" at the point where the "M" rendering would round to 1000
    // or more, so a 999.9M-parameter Gemma 3 1B reads "1.0B" and not "1000M".
    char buf[32];
    if (params >= 999500000ull) {
        std::snprintf(buf, sizeof(buf), "%.1fB", params / 1e9);
    } else if (params >= 1000ull * 1000) {
        std::snprintf(buf, sizeof(buf), "%.0fM", params / 1e6);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(params));
    }
    return std::string(buf);
}

void Model::print_metadata() const
{
    if (!is_loaded_) {
        std::cout << "Model not loaded." << std::endl;
        return;
    }

    std::cout << "Model Metadata:" << std::endl;
    std::cout << "  Architecture: " << metadata_.architecture << std::endl;
    std::cout << "  Model Name: " << metadata_.model_name << std::endl;

    // general.basename / general.finetune identify base vs instruct variants.
    if (auto v = metadata_.raw_kv.get_string_opt("general.basename"); v)
        std::cout << "  Basename: " << *v << std::endl;
    if (auto v = metadata_.raw_kv.get_string_opt("general.finetune"); v)
        std::cout << "  Finetune: " << *v << std::endl;
    if (auto v = metadata_.raw_kv.get_string_opt("general.size_label"); v)
        std::cout << "  Size Label: " << *v << std::endl;

    std::cout << "  Block Count: " << metadata_.block_count << std::endl;
    std::cout << "  Embedding Length: " << metadata_.embedding_length << std::endl;
    std::cout << "  Attention Heads: " << metadata_.attention_head_count << std::endl;
    std::cout << "  KV Heads: " << metadata_.attention_head_count_kv << std::endl;
    std::cout << "  Attn Key Length (n_embd_head): " << metadata_.attention_key_length << std::endl;
    std::cout << "  Rope Freq Base: " << metadata_.rope_freq_base << std::endl;
    std::cout << "  RMS Norm Epsilon: " << metadata_.rms_norm_eps << std::endl;
    std::cout << "  BOS token id: " << metadata_.bos_token_id
              << "  add_bos_token: " << (metadata_.add_bos_token ? "true" : "false") << std::endl;
    std::cout << "  EOS token id: " << metadata_.eos_token_id << std::endl;
    std::cout << "  Parameters: " << get_parameter_count_string()
              << " (" << parameter_count() << ")" << std::endl;
}