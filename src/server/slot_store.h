#pragma once
// slot_store.h — the server's side of the conversation store (--conv-store): what
// is copied from a slot and when it is written, and the restore of a chain into
// a slot. session/conv_store.h holds the files. Inference thread only.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "inference_request.h"
#include "session/conv_store.h"

namespace qinf {

class SlotStore {
public:
    // The engine's callbacks: the bytes of [begin, end) of a slot, and back.
    struct Pieces { std::vector<uint8_t> rows, state; };
    using CaptureFunc = std::function<Pieces(int slot_id, size_t begin, size_t end)>;
    using LoadFunc = std::function<void(int slot_id, size_t begin,
                                        const std::vector<int32_t>& tokens,
                                        const std::vector<uint8_t>& rows,
                                        const std::vector<uint8_t>* state,
                                        size_t prompt_tokens)>;   // of the request the restore is for: the slot will hold them all
    // InferenceServer::Config's conv_store_* values (documented there).
    struct Options {
        size_t min_gain, min_new, hold_tokens;
        std::chrono::nanoseconds hold_idle;
        std::function<std::chrono::nanoseconds()> awake_clock;
    };

    // `stats` must outlive this; `server_failed` = the server writes no new node.
    SlotStore(std::shared_ptr<session::ConvStore> store, CaptureFunc capture, LoadFunc load,
              size_t n_slots, Options options, ServerStats& stats,
              std::function<bool()> server_failed)
        : store_(std::move(store)), capture_(std::move(capture)), load_(std::move(load)),
          opt_(std::move(options)), stats_(stats), server_failed_(std::move(server_failed)),
          held_(n_slots) {}

    session::ConvStore& files() { return *store_; }
    const session::ConvStore& files() const { return *store_; }
    const std::shared_ptr<session::ConvStore>& shared_files() const { return store_; }

    // Copy the store's node that ends at `end` of the slot's stream `tokens`;
    // the slot's state must be exactly that of tokens[0, end). The node is
    // written at once or held (Config::conv_store_hold_tokens); `shared` = the
    // system end or opening end, written at once. A failure to copy costs the
    // node, not the request. Two copies are not made, and a restart restores
    // nothing less for it:
    //  - end < conv_store_min_gain: a restore needs a chain that reaches that
    //    far, and a later node on this slot copies these rows again;
    //  - not a request end, and fewer than conv_store_min_new tokens over the
    //    chain's last node: the next save covers them (at most that many tokens
    //    are lost when a request fails before its end).
    void save(int slot_id, const std::vector<int32_t>& tokens, size_t end, bool request_end,
                   bool shared = false);

    void write_held(int slot_id, const char* why);

    // The slot takes a request whose prompt is `tokens` (null = not a warm text
    // request). A held node waits on only while that stream contains it.
    void release_held(int slot_id, const std::vector<int32_t>* tokens);

    // Write the held nodes of slots idle for conv_store_hold_idle. A busy slot's
    // stream contains its held node: the request's own save will cover it.
    void flush_idle(const std::function<bool(int)>& busy);

    // Shutdown: write every held node. The writer queue is emptied before each,
    // so its bound never drops one; the store's destructor writes the last.
    void flush_all();

    void load_failed(int slot_id, const std::string& why);

    // Load node `i` of `chain` into the (cleared) slot; the last one brings the
    // recurrent state. Names the node in failed_node_ before anything can throw.
    void load_node(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t i,
                        const std::vector<int32_t>& prompt);

    void restored(int slot_id, const std::vector<session::ConvStore::Node>& chain, size_t offered,
                       double ms);

private:
    // ── Conversation store (--conv-store) ────────────────────────────────────
    // A node copied from a slot and not yet written (Config::
    // conv_store_hold_tokens). It owns its bytes and token ids, so nothing done
    // to the slot afterwards can change what gets written.
    struct HeldNode {
        std::vector<int32_t> tokens;   // the slot's stream [0, end)
        size_t begin = 0;              // the parent: the last written node's end
        Pieces pieces;
        double copy_ms = 0.0;
        std::chrono::nanoseconds since{0};   // awake_clock at the copy
    };

    // True iff `tokens` begins with all of `prefix`.
    static bool extends(const std::vector<int32_t>& tokens, const std::vector<int32_t>& prefix) {
        return tokens.size() >= prefix.size() &&
               std::equal(prefix.begin(), prefix.end(), tokens.begin());
    }

    // Queue a copied node for the store's writer (the node's bytes are
    // consumed). False = not queued: the store says why on stderr when it is an
    // error (a full queue).
    bool write(int slot_id, HeldNode& node, const char* why);

    std::shared_ptr<session::ConvStore> store_;
    CaptureFunc capture_;
    LoadFunc load_;
    Options opt_;
    ServerStats& stats_;
    std::function<bool()> server_failed_;
    session::ConvStore::Key failed_node_;              // the node a failing load was on
    std::vector<std::optional<HeldNode>> held_;        // per slot: copied, not yet written
};

// The interleaved restore: one node per step, then the prompt's suffix as an
// ordinary warm prefill job.
class RestoreJob final : public PrefillJob {
public:
    // `start_suffix(at)`: the slot holds tokens [0, at) of `prompt`; the job
    // that prefills the rest.
    using StartSuffix = std::function<std::unique_ptr<PrefillJob>(size_t at, const std::vector<int32_t>& prompt)>;
    RestoreJob(SlotStore& store, int slot_id, std::vector<session::ConvStore::Node> chain,
               std::vector<int32_t> prompt, size_t offered, StartSuffix start_suffix)
        : owner_(store), store_(store.shared_files()), slot_(slot_id), chain_(std::move(chain)),
          prompt_(std::move(prompt)), offered_(offered), start_suffix_(std::move(start_suffix)) {}
    ~RestoreJob() override { unpin(); }

    bool step() override {
        if (suffix_) return suffix_->step();
        const auto t0 = std::chrono::steady_clock::now();
        owner_.load_node(slot_, chain_, next_, prompt_);
        ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (++next_ == chain_.size()) {
            owner_.restored(slot_, chain_, offered_, ms_);
            unpin();
            suffix_ = start_suffix_(chain_.back().key.end, prompt_);
        }
        return false;
    }
    int first_token() const override { return suffix_ ? suffix_->first_token() : -1; }
    std::vector<size_t> saved_at() const override {
        return suffix_ ? suffix_->saved_at() : std::vector<size_t>{};
    }
    size_t remaining_tokens() const override {
        return suffix_ ? suffix_->remaining_tokens() : prompt_.size() - chain_.back().key.end;
    }
    // Nothing is keepable while rows are still being loaded.
    size_t resident_tokens() const override { return suffix_ ? suffix_->resident_tokens() : 0; }

private:
    void unpin() {
        if (pinned_) store_->unpin(chain_);
        pinned_ = false;
    }
    SlotStore& owner_;
    std::shared_ptr<session::ConvStore> store_;
    int slot_;
    std::vector<session::ConvStore::Node> chain_;
    std::vector<int32_t> prompt_;
    size_t offered_;
    size_t next_ = 0;
    double ms_ = 0.0;
    bool pinned_ = true;
    std::unique_ptr<PrefillJob> suffix_;
    StartSuffix start_suffix_;
};

}  // namespace qinf
