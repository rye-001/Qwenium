#include "kv_cache_window.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>

namespace {

[[noreturn]] void refuse(const std::string& what, const std::string& expected, const std::string& actual) {
    throw std::runtime_error("WindowKvCache: " + what + ": expected " + expected + ", actual " + actual);
}

uint32_t rows_for(uint32_t window, uint32_t max_pass, uint32_t n_ctx_max) {
    if (window < 2) refuse("parameter 'window'", "2 or more", std::to_string(window));
    if (max_pass < 1) refuse("parameter 'max_pass'", "1 or more", "0");
    const uint64_t rows = 2ull * (window - 1) + max_pass;   // the two halves of a move never overlap
    return static_cast<uint32_t>(std::min<uint64_t>(rows, n_ctx_max));
}

}  // namespace

WindowKvCache::WindowKvCache(uint32_t n_layers, uint32_t window, uint32_t max_pass, uint32_t n_ctx_max, uint32_t n_slots,
                             uint32_t n_embd_k, uint32_t n_embd_v, ggml_type type, ggml_backend_t backend)
    : reach_(window - 1),
      cache_(n_layers, rows_for(window, max_pass, n_ctx_max), n_slots, n_embd_k, n_embd_v, type, type, backend),
      slots_(n_slots) {}

void WindowKvCache::slide(uint32_t slot) {
    const uint32_t used = cache_.get_pos(slot), keep = std::min(used, reach_);
    if (keep == used) return;
    scratch_.resize(cache_.row_bytes() * keep);
    cache_.read_rows(slot, used - keep, used, scratch_.data());
    cache_.write_rows(slot, 0, keep, scratch_.data());
    cache_.set_pos(keep, slot);
    slots_[slot].first += used - keep;
}

void WindowKvCache::make_room(uint32_t slot, uint32_t n) {
    if (cache_.get_pos(slot) + n <= rows_per_slot()) return;
    if (std::min(cache_.get_pos(slot), reach_) + n > rows_per_slot())
        refuse("slot " + std::to_string(slot) + ": tokens of one pass",
               "at most " + std::to_string(rows_per_slot() - std::min(cache_.get_pos(slot), reach_)), std::to_string(n));
    slide(slot);
}

void WindowKvCache::advance(uint32_t n, uint32_t slot) {
    const uint32_t used = cache_.get_pos(slot);
    if (used + n <= rows_per_slot()) {
        cache_.advance(n, slot);
        return;
    }
    // Only a memory plan steps over rows that no pass wrote (engine/worst_case_reserve).
    const uint32_t end = slots_[slot].first + used + n;
    slots_[slot] = {needs_from(end), true};
    cache_.set_pos(end - slots_[slot].first, slot);
}

void WindowKvCache::set_pos(uint32_t p, uint32_t slot) {
    const uint32_t first = first_row(slot), end = pos(slot);
    if (p > end || slots_[slot].void_)
        refuse("slot " + std::to_string(slot) + ": position " + std::to_string(p), "rows up to it",
               slots_[slot].void_ ? "none" : "rows up to " + std::to_string(end));
    if (needs_from(p) < first)
        refuse("slot " + std::to_string(slot) + ": rewind to " + std::to_string(p),
               "rows from " + std::to_string(needs_from(p)) + " on (or a checkpoint restored first)",
               "rows from " + std::to_string(first) + " on");
    cache_.set_pos(p - first, slot);
}

void WindowKvCache::clear_slot(uint32_t slot) {
    slots_.at(slot) = {};
    cache_.clear_slot(slot);
}

void WindowKvCache::copy_row(uint32_t slot, uint32_t from, uint32_t to) {
    const uint32_t first = first_row(slot), end = pos(slot);
    if (slots_[slot].void_ || std::min(from, to) < first || std::max(from, to) >= end)
        refuse("slot " + std::to_string(slot) + ": copy of row " + std::to_string(from) + " to " + std::to_string(to),
               "rows it holds", slots_[slot].void_ ? "none" : std::to_string(first) + ".." + std::to_string(end));
    cache_.copy_row(slot, from - first, to - first);
}

void WindowKvCache::clone_slot(uint32_t src, uint32_t dst, uint32_t n) {
    const uint32_t from = needs_from(n);
    if (slots_.at(src).void_ || n > pos(src) || from < first_row(src)) {
        slots_.at(dst) = {n, true};
        cache_.set_pos(0, dst);
        return;
    }
    scratch_.resize(cache_.row_bytes() * (n - from));
    cache_.read_rows(src, from - first_row(src), n - first_row(src), scratch_.data());
    cache_.write_rows(dst, 0, n - from, scratch_.data());
    slots_.at(dst) = {from, false};
    cache_.set_pos(n - from, dst);
}

// ── Checkpoints ──────────────────────────────────────────────────────────────

CheckpointId WindowKvCache::checkpoint(int slot) {
    const uint32_t s = static_cast<uint32_t>(slot);
    if (slots_.at(s).void_) refuse("checkpoint of slot " + std::to_string(slot), "its rows", "none");
    CheckpointId id = static_cast<CheckpointId>(checkpoints_.size());
    if (free_ids_.empty()) checkpoints_.emplace_back();
    else { id = free_ids_.back(); free_ids_.pop_back(); }
    Checkpoint& c = checkpoints_[id];
    c.valid = true;
    c.slot  = s;
    c.end   = pos(s);
    c.first = needs_from(c.end);
    c.rows.resize(cache_.row_bytes() * (c.end - c.first));
    cache_.read_rows(s, c.first - first_row(s), c.end - first_row(s), c.rows.data());
    return id;
}

const WindowKvCache::Checkpoint& WindowKvCache::valid(CheckpointId id, const char* what) const {
    if (id >= checkpoints_.size() || !checkpoints_[id].valid)
        refuse(std::string(what) + ": checkpoint id " + std::to_string(id), "a valid one", "released or never taken");
    return checkpoints_[id];
}

void WindowKvCache::restore(CheckpointId id) { restore_into(id, valid(id, "restore").slot); }

void WindowKvCache::restore_into(CheckpointId id, uint32_t dst) {
    const Checkpoint& c = valid(id, "restore");
    cache_.write_rows(dst, 0, c.end - c.first, c.rows.data());
    slots_.at(dst) = {c.first, false};
    cache_.set_pos(c.end - c.first, dst);
}

void WindowKvCache::release(CheckpointId id) {
    valid(id, "release");
    checkpoints_[id] = {};
    free_ids_.push_back(id);
}

// ── Rows for the conversation store ──────────────────────────────────────────

size_t WindowKvCache::span_bytes(uint32_t r0, uint32_t r1) const {
    return cache_.row_bytes() * std::min(r1 - r0, reach_);
}

void WindowKvCache::read_rows(uint32_t slot, uint32_t r0, uint32_t r1, uint8_t* out) const {
    const uint32_t from = r1 - std::min(r1 - r0, reach_), first = first_row(slot);
    if (slots_[slot].void_ || r0 > r1 || from < first || r1 > pos(slot))
        refuse("slot " + std::to_string(slot) + ": rows [" + std::to_string(from) + ", " + std::to_string(r1) + ")",
               "held", "[" + std::to_string(first) + ", " + std::to_string(pos(slot)) + ") held");
    cache_.read_rows(slot, from - first, r1 - first, out);
}

void WindowKvCache::write_rows(uint32_t slot, uint32_t r0, uint32_t r1, const uint8_t* in) {
    const uint32_t n = std::min(r1 - r0, reach_), from = r1 - n;
    Slot& s = slots_.at(slot);
    if (s.void_ || from < s.first || from > pos(slot)) {   // nothing before it that belongs to it
        s = {from, false};
        cache_.set_pos(0, slot);
    } else {
        cache_.set_pos(from - s.first, slot);
        make_room(slot, n);
    }
    const uint32_t at = from - s.first;
    cache_.write_rows(slot, at, at + n, in);
    cache_.set_pos(at + n, slot);
}

uint64_t WindowKvCache::path_tag() const {
    return (cache_.path_tag() * 1099511628211ull) ^ std::hash<std::string>{}("window " + std::to_string(reach_ + 1));
}
