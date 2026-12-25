#include "deltanet_state.h"
#include "snapshot_io.h"

#include "ggml-backend.h"

#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// ── Construction ──────────────────────────────────────────────────────────────

DeltaNetState::DeltaNetState(const Hparams& hp)
    : hp_(hp)
    , rec_slot_floats_(static_cast<size_t>(hp.head_v_dim) * hp.head_k_dim * hp.num_v_heads)
    , conv_slot_floats_(static_cast<size_t>(hp.conv_kernel > 0 ? hp.conv_kernel - 1 : 0) * hp.conv_channels)
    , ctx_(nullptr, ggml_free)
    , buf_(nullptr, ggml_backend_buffer_free)
{
    if (hp_.n_dn_layers == 0)
        throw std::runtime_error("deltanet_state: n_dn_layers must be > 0");
    if (hp_.n_slots == 0)
        throw std::runtime_error("deltanet_state: n_slots must be > 0");

    init_storage();
}

void DeltaNetState::init_storage() {
    // 2 tensors per DeltaNet layer (recurrent + conv) + small headroom
    const size_t ctx_size = (static_cast<size_t>(hp_.n_dn_layers) * 2 + 64)
                             * ggml_tensor_overhead();

    struct ggml_init_params params = {
        /* .mem_size   = */ ctx_size,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ctx_.reset(ggml_init(params));
    if (!ctx_)
        throw std::runtime_error("deltanet_state: ggml_init failed");

    rec_tensors_.resize(hp_.n_dn_layers);
    conv_tensors_.resize(hp_.n_dn_layers);

    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        rec_tensors_[il] = ggml_new_tensor_2d(
            ctx_.get(), GGML_TYPE_F32,
            static_cast<int64_t>(rec_slot_floats_),
            static_cast<int64_t>(hp_.n_slots));

        conv_tensors_[il] = ggml_new_tensor_2d(
            ctx_.get(), GGML_TYPE_F32,
            static_cast<int64_t>(conv_slot_floats_),
            static_cast<int64_t>(hp_.n_slots));
    }

    if (!hp_.backend)
        throw std::runtime_error("deltanet_state: backend must be non-null");
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(hp_.backend);

    buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_.get(), buft));
    if (!buf_)
        throw std::runtime_error("deltanet_state: failed to allocate backend buffer");

    // Zero-initialise all tensors
    {
        std::vector<uint8_t> zr(rec_slot_floats_  * hp_.n_slots * sizeof(float), 0);
        std::vector<uint8_t> zc(conv_slot_floats_ * hp_.n_slots * sizeof(float), 0);
        for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
            ggml_backend_tensor_set(rec_tensors_[il],  zr.data(), 0, zr.size());
            if (conv_slot_floats_ > 0)
                ggml_backend_tensor_set(conv_tensors_[il], zc.data(), 0, zc.size());
        }
    }
}

// ── LayerState ────────────────────────────────────────────────────────────────

void DeltaNetState::reset_sequence(int seq_id) {
    validate_slot(static_cast<uint32_t>(seq_id), "reset_sequence");
    clear_slot(static_cast<uint32_t>(seq_id));
}

size_t DeltaNetState::memory_bytes() const {
    if (!buf_) return 0;
    return ggml_backend_buffer_get_size(buf_.get());
}

// ── Tensor accessors ──────────────────────────────────────────────────────────

ggml_tensor* DeltaNetState::recurrent_tensor(uint32_t dn_idx) {
    if (dn_idx >= hp_.n_dn_layers) {
        std::ostringstream ss;
        ss << "deltanet_state: recurrent_tensor: dn_idx=" << dn_idx
           << " >= n_dn_layers=" << hp_.n_dn_layers;
        throw std::runtime_error(ss.str());
    }
    return rec_tensors_[dn_idx];
}

ggml_tensor* DeltaNetState::conv_tensor(uint32_t dn_idx) {
    if (dn_idx >= hp_.n_dn_layers) {
        std::ostringstream ss;
        ss << "deltanet_state: conv_tensor: dn_idx=" << dn_idx
           << " >= n_dn_layers=" << hp_.n_dn_layers;
        throw std::runtime_error(ss.str());
    }
    return conv_tensors_[dn_idx];
}

// ── Staging (deferred recurrent write) ────────────────────────────────────────

void DeltaNetState::enable_staging(uint32_t max_tokens, uint32_t max_slots) {
    if (max_tokens == 0 || max_slots == 0)
        throw std::runtime_error("deltanet_state: enable_staging: max_tokens and max_slots expected > 0, actual " +
            std::to_string(max_tokens) + " and " + std::to_string(max_slots));
    if (staging_max_ != 0) {
        if (staging_max_ == max_tokens && staging_slots_ == max_slots) return;
        throw std::runtime_error("deltanet_state: enable_staging: max_tokens/max_slots expected " +
            std::to_string(staging_max_) + "/" + std::to_string(staging_slots_) + " (already enabled), actual " +
            std::to_string(max_tokens) + "/" + std::to_string(max_slots));
    }
    struct ggml_init_params params = {
        /* .mem_size   = */ (static_cast<size_t>(hp_.n_dn_layers) * 5 + 8) * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    stage_ctx_.reset(ggml_init(params));
    if (!stage_ctx_)
        throw std::runtime_error("deltanet_state: enable_staging: ggml_init failed");

    const int64_t conv_floats = static_cast<int64_t>(conv_slot_floats_) * max_slots +
                                static_cast<int64_t>(max_tokens) * hp_.conv_channels;
    stages_.resize(hp_.n_dn_layers);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        DeltaNetStage& s = stages_[il];
        ggml_context* c = stage_ctx_.get();
        s.k    = ggml_new_tensor_3d(c, GGML_TYPE_F32, hp_.head_k_dim, hp_.num_v_heads, max_tokens);
        s.v    = ggml_new_tensor_3d(c, GGML_TYPE_F32, hp_.head_v_dim, hp_.num_v_heads, max_tokens);
        s.g    = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, hp_.num_v_heads, max_tokens);
        s.beta = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, hp_.num_v_heads, max_tokens);
        s.conv = ggml_new_tensor_1d(c, GGML_TYPE_F32, conv_floats);
        s.max_tokens = max_tokens;
    }
    stage_buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(
        stage_ctx_.get(), ggml_backend_get_default_buffer_type(hp_.backend)));
    if (!stage_buf_)
        throw std::runtime_error("deltanet_state: enable_staging: failed to allocate backend buffer");
    staging_max_ = max_tokens;
    staging_slots_ = max_slots;
}

DeltaNetStage DeltaNetState::stage(uint32_t dn_idx, uint32_t group, uint32_t row0) const {
    if (staging_max_ == 0)
        throw std::runtime_error("deltanet_state: stage: staging expected enabled, actual not enabled");
    if (dn_idx >= hp_.n_dn_layers)
        throw std::runtime_error("deltanet_state: stage: dn_idx=" + std::to_string(dn_idx) +
            " >= n_dn_layers=" + std::to_string(hp_.n_dn_layers));
    if (group >= staging_slots_ || row0 >= staging_max_)
        throw std::runtime_error("deltanet_state: stage: group/row0 expected < " + std::to_string(staging_slots_) +
            "/" + std::to_string(staging_max_) + ", actual " + std::to_string(group) + "/" + std::to_string(row0));
    DeltaNetStage s = stages_[dn_idx];
    s.row0 = row0;
    s.max_tokens = staging_max_ - row0;
    // Earlier slots used row0 new columns plus one history each.
    s.conv0 = static_cast<size_t>(group) * conv_slot_floats_ + static_cast<size_t>(row0) * hp_.conv_channels;
    return s;
}

// ── Replay (a check's accepted words run at the start of the next check) ──────

void DeltaNetState::enable_replay(uint32_t max_tokens) {
    if (max_tokens == 0)
        throw std::runtime_error("deltanet_state: enable_replay: max_tokens expected > 0, actual 0");
    if (!replays_.empty()) {
        if (replays_[0].max_tokens == max_tokens) return;
        throw std::runtime_error("deltanet_state: enable_replay: max_tokens expected " +
            std::to_string(replays_[0].max_tokens) + " (already enabled), actual " + std::to_string(max_tokens));
    }
    if (hp_.head_k_dim != hp_.head_v_dim || hp_.conv_kernel < 2)
        throw std::runtime_error("deltanet_state: enable_replay: expected head_k_dim == head_v_dim and conv_kernel >= 2, actual " +
            std::to_string(hp_.head_k_dim) + " / " + std::to_string(hp_.head_v_dim) + " and " + std::to_string(hp_.conv_kernel));
    struct ggml_init_params params = {
        /* .mem_size   = */ (static_cast<size_t>(hp_.n_dn_layers) * 4 + 8) * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    std::unique_ptr<ggml_context, void(*)(ggml_context*)> ctx(ggml_init(params), ggml_free);
    if (!ctx) throw std::runtime_error("deltanet_state: enable_replay: ggml_init failed");
    std::vector<DeltaNetReplay> all(hp_.n_dn_layers);
    for (DeltaNetReplay& r : all) {
        r.k    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hp_.head_k_dim, hp_.num_v_heads, max_tokens);
        r.v    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, hp_.head_v_dim, hp_.num_v_heads, max_tokens);
        r.gb   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, hp_.num_v_heads, 2 * static_cast<int64_t>(max_tokens));
        r.conv = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, hp_.conv_channels, hp_.conv_kernel - 1 + max_tokens);
        r.max_tokens = max_tokens;
    }
    replay_buf_.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_get_default_buffer_type(hp_.backend)));
    if (!replay_buf_) throw std::runtime_error("deltanet_state: enable_replay: failed to allocate backend buffer");
    ggml_backend_buffer_clear(replay_buf_.get(), 0);
    replay_ctx_ = std::move(ctx);
    replays_ = std::move(all);
}

DeltaNetReplay DeltaNetState::replay(uint32_t dn_idx) const {
    if (dn_idx >= replays_.size())
        throw std::runtime_error("deltanet_state: replay: dn_idx expected < " + std::to_string(replays_.size()) +
            " (0: enable_replay did not run), actual " + std::to_string(dn_idx));
    return replays_[dn_idx];
}

void DeltaNetState::seed_replay(uint32_t slot) {
    validate_slot(slot, "seed_replay");
    const size_t hist = hp_.conv_kernel - 1, cc = hp_.conv_channels;
    std::vector<float> state(conv_slot_floats_), cols(conv_slot_floats_);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        const DeltaNetReplay r = replay(il);
        get_conv(il, slot, state.data());
        for (size_t c = 0; c < cc; ++c)
            for (size_t t = 0; t < hist; ++t) cols[t * cc + c] = state[c * hist + t];
        ggml_backend_tensor_set(r.conv, cols.data(), 0, cols.size() * sizeof(float));
    }
}

// ── Direct read / write ───────────────────────────────────────────────────────

void DeltaNetState::get_recurrent(uint32_t dn_idx, uint32_t slot, float* dst) const {
    if (before_access_) before_access_();
    GGML_ASSERT(dn_idx < hp_.n_dn_layers);
    GGML_ASSERT(slot   < hp_.n_slots);
    ggml_backend_tensor_get(rec_tensors_[dn_idx], dst,
        slot * rec_slot_floats_ * sizeof(float),
        rec_slot_floats_ * sizeof(float));
}

void DeltaNetState::set_recurrent(uint32_t dn_idx, uint32_t slot, const float* src) {
    if (before_access_) before_access_();
    GGML_ASSERT(dn_idx < hp_.n_dn_layers);
    GGML_ASSERT(slot   < hp_.n_slots);
    ggml_backend_tensor_set(rec_tensors_[dn_idx], src,
        slot * rec_slot_floats_ * sizeof(float),
        rec_slot_floats_ * sizeof(float));
}

void DeltaNetState::get_conv(uint32_t dn_idx, uint32_t slot, float* dst) const {
    if (before_access_) before_access_();
    GGML_ASSERT(dn_idx < hp_.n_dn_layers);
    GGML_ASSERT(slot   < hp_.n_slots);
    if (conv_slot_floats_ == 0) return;
    ggml_backend_tensor_get(conv_tensors_[dn_idx], dst,
        slot * conv_slot_floats_ * sizeof(float),
        conv_slot_floats_ * sizeof(float));
}

void DeltaNetState::set_conv(uint32_t dn_idx, uint32_t slot, const float* src) {
    if (before_access_) before_access_();
    GGML_ASSERT(dn_idx < hp_.n_dn_layers);
    GGML_ASSERT(slot   < hp_.n_slots);
    if (conv_slot_floats_ == 0) return;
    ggml_backend_tensor_set(conv_tensors_[dn_idx], src,
        slot * conv_slot_floats_ * sizeof(float),
        conv_slot_floats_ * sizeof(float));
}

// ── clear_slot / clone_slot ───────────────────────────────────────────────────

// --- L2 session snapshot (OverwriteRecurrent lane) -------------------------

void DeltaNetState::serialize_slot(qinf::session::SnapshotWriter& w,
                                   uint32_t slot) const {
    validate_slot(slot, "serialize_slot");
    w.put_u32(hp_.n_dn_layers);
    w.put_u32(static_cast<uint32_t>(rec_slot_floats_));
    w.put_u32(static_cast<uint32_t>(conv_slot_floats_));

    std::vector<float> rec(rec_slot_floats_);
    std::vector<float> conv(conv_slot_floats_);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        get_recurrent(il, slot, rec.data());
        w.put_bytes(rec.data(), rec_slot_floats_ * sizeof(float));
        if (conv_slot_floats_ > 0) {
            get_conv(il, slot, conv.data());
            w.put_bytes(conv.data(), conv_slot_floats_ * sizeof(float));
        }
    }
}

void DeltaNetState::deserialize_slot(qinf::session::SnapshotReader& r,
                                     uint32_t slot) {
    validate_slot(slot, "deserialize_slot");
    auto require = [](const char* field, uint64_t expected, uint64_t actual) {
        if (expected != actual) {
            throw std::runtime_error(
                std::string("deltanet_state: field \"") + field + "\" expected " +
                std::to_string(expected) + ", got " + std::to_string(actual));
        }
    };
    require("n_dn_layers", hp_.n_dn_layers, r.get_u32());
    require("rec_slot_floats", rec_slot_floats_, r.get_u32());
    require("conv_slot_floats", conv_slot_floats_, r.get_u32());

    std::vector<uint8_t> rec, conv;
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        r.get_bytes(rec);
        require("rec_block_bytes", rec_slot_floats_ * sizeof(float), rec.size());
        set_recurrent(il, slot, reinterpret_cast<const float*>(rec.data()));
        if (conv_slot_floats_ > 0) {
            r.get_bytes(conv);
            require("conv_block_bytes", conv_slot_floats_ * sizeof(float),
                    conv.size());
            set_conv(il, slot, reinterpret_cast<const float*>(conv.data()));
        }
    }
}

void DeltaNetState::clear_slot(uint32_t slot) {
    validate_slot(slot, "clear_slot");
    const std::vector<float> zr(rec_slot_floats_,  0.0f);
    const std::vector<float> zc(conv_slot_floats_, 0.0f);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        set_recurrent(il, slot, zr.data());
        if (conv_slot_floats_ > 0) set_conv(il, slot, zc.data());
    }
}

void DeltaNetState::clone_slot(uint32_t src_slot, uint32_t dst_slot) {
    validate_slot(src_slot, "clone_slot src");
    validate_slot(dst_slot, "clone_slot dst");
    std::vector<float> buf_r(rec_slot_floats_);
    std::vector<float> buf_c(conv_slot_floats_);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        get_recurrent(il, src_slot, buf_r.data());
        set_recurrent(il, dst_slot, buf_r.data());
        if (conv_slot_floats_ > 0) {
            get_conv(il, src_slot, buf_c.data());
            set_conv(il, dst_slot, buf_c.data());
        }
    }
}

// ── Checkpoint / restore / release ───────────────────────────────────────────

CheckpointId DeltaNetState::checkpoint(int seq_id) {
    validate_slot(static_cast<uint32_t>(seq_id), "checkpoint");

    CheckpointId id;
    if (!free_ids_.empty()) {
        id = free_ids_.back();
        free_ids_.pop_back();
    } else {
        id = static_cast<CheckpointId>(checkpoints_.size());
        checkpoints_.emplace_back();
        checkpoints_.back().rec.resize(hp_.n_dn_layers,
            std::vector<float>(rec_slot_floats_));
        checkpoints_.back().conv.resize(hp_.n_dn_layers,
            std::vector<float>(conv_slot_floats_));
    }

    Checkpoint& cp = checkpoints_[id];
    cp.seq_id = seq_id;
    cp.valid  = true;

    const uint32_t slot = static_cast<uint32_t>(seq_id);
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        get_recurrent(il, slot, cp.rec[il].data());
        if (conv_slot_floats_ > 0)
            get_conv(il, slot, cp.conv[il].data());
    }

    return id;
}

void DeltaNetState::restore(CheckpointId id) {
    validate_checkpoint(id, "restore");
    restore_into(id, static_cast<uint32_t>(checkpoints_[id].seq_id));
}

void DeltaNetState::restore_into(CheckpointId id, uint32_t slot) {
    validate_checkpoint(id, "restore_into");
    validate_slot(slot, "restore_into dst");
    const Checkpoint& cp = checkpoints_[id];
    for (uint32_t il = 0; il < hp_.n_dn_layers; ++il) {
        set_recurrent(il, slot, cp.rec[il].data());
        if (conv_slot_floats_ > 0)
            set_conv(il, slot, cp.conv[il].data());
    }
}

void DeltaNetState::release(CheckpointId id) {
    validate_checkpoint(id, "release");
    checkpoints_[id].valid = false;
    free_ids_.push_back(id);
}

// ── Internal validation ───────────────────────────────────────────────────────

void DeltaNetState::validate_slot(uint32_t slot, const char* caller) const {
    if (slot >= hp_.n_slots) {
        std::ostringstream ss;
        ss << "deltanet_state::" << caller << ": slot=" << slot
           << " >= n_slots=" << hp_.n_slots;
        throw std::runtime_error(ss.str());
    }
}

void DeltaNetState::validate_checkpoint(CheckpointId id, const char* caller) const {
    if (id == kInvalidCheckpoint || id >= checkpoints_.size() || !checkpoints_[id].valid) {
        std::ostringstream ss;
        ss << "deltanet_state::" << caller << ": invalid or already-released CheckpointId=" << id;
        throw std::runtime_error(ss.str());
    }
}
