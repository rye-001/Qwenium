// qwen4_rows.cpp — Qwen4's slots take memory as their conversations grow.
//
// Every slot may hold up to the context ceiling (192 K rows, 22.5 KB each), few do.
// After grow_slots_by(step) a slot has room for a whole number of steps, and
// make_room() gives it more before a pass writes past its end. All tables that are
// addressed by the same row numbers (K, V, indexer keys, the MTP head's) change
// together, in one layout (state/slot_rows). A change moves the rows of all slots,
// ~0.1 s for 60 K of them, and voids every graph built before: the layout's version
// is part of the shape keys, and QsaPlanInput refuses a graph of an older one.
//
// Who calls make_room: every function here that builds or reuses a graph over the
// tables (build_prefill_graph, build_decoding_graph, decode_shape_key,
// run_kept_check, verify_batch, mtp_run), clone_slot, and load_span for rows from the
// disk. A pass that forgets is stopped by QsaPlanInput before it computes. The server
// calls it once more with the whole prompt, so that a long one moves only once.
//
// Metal memory is wired: a table the machine has no room for can hang it. So growing
// asks first and refuses with the numbers, changing nothing; the request fails, the
// slots stay as they were.
//
// Unit tests: tests/unit/test_slot_rows.cpp (layout, tables, plan),
//   tests/unit/test_qwen4_slot_room.cpp (real model).

#include "qwen4.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../engine/expert_store.h"   // query_expert_memory_limits: what this Mac can still give

namespace {
// Memory that must stay available after a slot has grown.
constexpr uint64_t kSpareBytes = uint64_t(1) << 30;
// A slot that starts anew gives room back from this many steps on. Every change moves
// the other slots' rows too, so a step more or less is not worth it.
constexpr uint32_t kShrinkSteps = 2;
}  // namespace

std::string Qwen4ForwardPass::slot_room_refusal(uint32_t slot, uint32_t have, uint32_t want, uint64_t need_bytes, uint64_t available_bytes)
{
    if (available_bytes >= need_bytes + kSpareBytes) return "";
    return "qwen4exp: slot " + std::to_string(slot) + ": room for " + std::to_string(want) + " tokens expected " +
           std::to_string((need_bytes + kSpareBytes) >> 20) + " MiB of available memory, actual " + std::to_string(available_bytes >> 20) +
           " MiB (the slot has room for " + std::to_string(have) + ")";
}

uint64_t Qwen4ForwardPass::available_beside_weights(uint64_t available_bytes, uint64_t wired_bytes, uint64_t mapped_weight_bytes)
{
    if (wired_bytes >= mapped_weight_bytes) return available_bytes;   // the GPU holds them: not counted as available
    return available_bytes - std::min(available_bytes, mapped_weight_bytes);
}

std::vector<simple_kv_cache*> Qwen4ForwardPass::row_tables() const
{
    std::vector<simple_kv_cache*> t{kv_cache_.get(), idx_cache_.get()};
    if (mtp_ring_) { t.push_back(mtp_kv_.get()); t.push_back(mtp_idx_.get()); }
    return t;
}

void Qwen4ForwardPass::set_slot_rows(const SlotRows& next, bool keep)
{
    rows_broken_ = true;    // until every table has moved
    for (simple_kv_cache* t : row_tables()) t->move_rows(next, keep);
    slot_rows_ = next;
    rows_broken_ = false;
}

bool Qwen4ForwardPass::grow_slots_by(uint32_t step)
{
    if (step == 0 || step % cfg_.kpool != 0)
        throw std::runtime_error("qwen4exp grow_slots_by: parameter 'step' expected a multiple of " + std::to_string(cfg_.kpool) +
                                 ", actual " + std::to_string(step));
    if (row_step_ != 0) throw std::runtime_error("qwen4exp grow_slots_by: expected once, actual twice");
    for (uint32_t s = 0; s < n_slots_; ++s)
        if (get_cache_pos(s) != 0)
            throw std::runtime_error("qwen4exp grow_slots_by: slot " + std::to_string(s) + " expected empty, actual " +
                                     std::to_string(get_cache_pos(s)) + " rows");
    if (slot_rows_.n_ctx_max <= step) return false;   // nothing to save
    SlotRows next = SlotRows::equal(n_slots_, step, slot_rows_.n_ctx_max);
    next.version = slot_rows_.version + 1;
    set_slot_rows(next, /*keep=*/false);
    row_step_ = step;
    fresh_.assign(n_slots_, true);
    return true;
}

void Qwen4ForwardPass::make_room(uint32_t slot, uint32_t rows)
{
    if (rows_broken_)
        throw std::runtime_error("qwen4exp make_room: expected whole row tables, actual: a change of the slots' room failed half-way; "
                                 "restart the server");
    if (row_step_ == 0 || reserving_) return;
    const uint32_t have = slot_rows_.room.at(slot), most = slot_rows_.n_ctx_max;
    rows = std::max(1u, std::min(rows, most));
    const uint32_t want = std::min(most, (rows + row_step_ - 1) / row_step_ * row_step_);
    const bool fresh = fresh_.at(slot);
    fresh_[slot] = false;
    if (want == have || (want < have && !(fresh && have - want >= kShrinkSteps * row_step_))) return;

    const SlotRows next = slot_rows_.with_room(slot, want);
    size_t row_bytes = 0;
    for (const simple_kv_cache* t : row_tables()) row_bytes += t->row_bytes();
    if (want > have) {
        // The new rows, and for a moment one layer twice.
        const uint64_t need = static_cast<uint64_t>(next.total() - slot_rows_.total()) * row_bytes +
                              static_cast<uint64_t>(next.total()) * (row_bytes / kv_cache_->get_n_layers());
        const qinf::engine::ExpertMemoryLimits mac = qinf::engine::query_expert_memory_limits();
        const std::string no = slot_room_refusal(slot, have, want, need,
                                                 available_beside_weights(mac.available_bytes, mac.wired_bytes, model_.mapped_weight_bytes()));
        if (!no.empty()) {
            fresh_[slot] = fresh;
            throw std::runtime_error(no);
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    set_slot_rows(next, /*keep=*/true);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "[slot-room] slot=" << slot << " " << have << " -> " << want << " tokens, all slots "
              << ((static_cast<uint64_t>(next.total()) * row_bytes) >> 20) << " MiB, " << ms << " ms" << std::endl;
}
