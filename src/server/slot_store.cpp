// slot_store.cpp — see slot_store.h.

#include "slot_store.h"

#include <algorithm>
#include <iostream>

#include "engine/backend_latch.h"
#include "engine/expert_read_latch.h"

namespace qinf {

void SlotStore::save(int slot_id, const std::vector<int32_t>& tokens, size_t end, bool request_end,
               bool shared) {
    // A failed server writes no new node (held ones: write).
    if (server_failed_()) return;
    if (end < opt_.min_gain) {
        stats_.conv_skipped_small++;
        return;
    }
    bool exists = false;
    const size_t begin = store_->parent_end(tokens, end, exists);
    if (exists || begin >= end) return;
    if (!request_end && end - begin < opt_.min_new) {
        stats_.conv_skipped_small++;
        return;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        HeldNode node;
        node.pieces = capture_(slot_id, begin, end);
        node.copy_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        node.tokens.assign(tokens.begin(), tokens.begin() + static_cast<long>(end));
        node.begin = begin;
        node.since = opt_.awake_clock();
        // The older held node: covered by this one if this stream contains
        // it (this node starts at or below it), else it is written now.
        std::optional<HeldNode>& held = held_[slot_id];
        if (held && !extends(node.tokens, held->tokens)) write_held(slot_id, "new stream");
        if (!shared && end - begin < opt_.hold_tokens)
            held = std::move(node);
        else if (write(slot_id, node, ""))
            held.reset();   // the written node covers it
    } catch (const std::exception& e) {
        stats_.conv_capture_errors++;
        std::cerr << "[conv-store] error: slot " << slot_id << ": node at " << end
                  << ": expected a copy of the slot, actual: " << e.what() << std::endl;
    }
}

bool SlotStore::write(int slot_id, HeldNode& node, const char* why) {
    const size_t end = node.tokens.size();
    // A failed GPU step is noticed one compute late (engine/graph_compute.h),
    // so a node copied just before may hold its damaged state.
    if (engine::backend_latched_cause() || engine::expert_read_error()) {
        std::cerr << "[conv-store] warning: slot " << slot_id << ": node at " << end
                  << " dropped, not written: the GPU backend or an expert read has failed" << std::endl;
        return false;
    }
    const double mb = static_cast<double>(node.pieces.rows.size() + node.pieces.state.size()) / 1e6;
    if (!store_->save(node.tokens, node.begin, end, std::move(node.pieces.rows),
                           std::move(node.pieces.state)))
        return false;
    std::cout << "[conv-store] SAVE slot=" << slot_id << ": [" << node.begin << ", " << end
              << "), " << mb << " MB, copied in " << node.copy_ms << " ms";
    if (*why) std::cout << ", held until " << why;
    std::cout << std::endl;
    return true;
}

void SlotStore::write_held(int slot_id, const char* why) {
    std::optional<HeldNode>& held = held_[slot_id];
    if (!held) return;
    write(slot_id, *held, why);
    held.reset();
}

void SlotStore::release_held(int slot_id, const std::vector<int32_t>* tokens) {
    const std::optional<HeldNode>& held = held_[slot_id];
    if (held && (!tokens || !extends(*tokens, held->tokens)))
        write_held(slot_id, "reuse");
}

void SlotStore::flush_idle(const std::function<bool(int)>& busy) {
    const auto now = opt_.awake_clock();
    for (size_t i = 0; i < held_.size(); ++i)
        if (held_[i] && !busy(static_cast<int>(i)) &&
            now - held_[i]->since >= opt_.hold_idle)
            write_held(static_cast<int>(i), "idle");
}

void SlotStore::flush_all() {
    for (size_t i = 0; i < held_.size(); ++i) {
        if (!held_[i]) continue;
        try {
            store_->drain();
            write_held(static_cast<int>(i), "shutdown");
        } catch (const std::exception& e) {
            std::cerr << "[conv-store] error: slot " << i
                      << ": expected the held node to be written, actual: " << e.what() << std::endl;
        }
    }
}

void SlotStore::load_failed(int slot_id, const std::string& why) {
    stats_.conv_load_errors++;
    std::cerr << "[conv-store] error: slot " << slot_id << ": restore expected a readable node, actual: "
              << why << "; dropped, prefilling instead" << std::endl;
    if (!failed_node_.hash && !failed_node_.end) return;
    store_->drop(failed_node_);
    failed_node_ = {};
}

void SlotStore::load_node(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t i,
                    const std::vector<int32_t>& prompt) {
    const session::ConvStore::Node& node = chain[i];
    const bool last = i + 1 == chain.size();
    failed_node_ = node.key;
    const session::ConvStore::Loaded data = store_->load(node, /*want_state=*/last);
    // The stored ids are compared: a hash collision must not restore.
    if (node.key.end > prompt.size() ||
        !std::equal(data.tokens.begin(), data.tokens.end(),
                    prompt.begin() + static_cast<long>(node.begin)))
        throw session::ConvStoreError("conv store: node [" + std::to_string(node.begin) + ", " +
            std::to_string(node.key.end) + "): token ids expected to be the prompt's, actual differ");
    load_(slot_id, node.begin, data.tokens, data.rows, last ? &data.state : nullptr, prompt.size());
    failed_node_ = {};
}

void SlotStore::restored(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t offered,
                   double ms) {
    uint64_t bytes = 0;
    for (const auto& n : chain) bytes += n.bytes;
    stats_.conv_restores++;
    stats_.conv_restored_tokens += chain.back().key.end;
    std::cout << "[conv-store] RESTORE slot=" << slot_id << ": " << chain.back().key.end
              << " tokens from " << chain.size() << " nodes, " << bytes / 1e6 << " MB in " << ms
              << " ms (memory offered " << offered << ")" << std::endl;
}

}  // namespace qinf
