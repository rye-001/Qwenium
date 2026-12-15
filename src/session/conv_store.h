#pragma once
// conv_store.h — the conversation store: slot state on disk (--conv-store).
//
// A tree of NODES. A node covers BOS-free token positions [begin, end): the
// token ids, the append-only rows the slot wrote there (opaque bytes: KV and
// indexer rows) and the whole recurrent state at `end` (opaque bytes). Its
// parent is the node that ends at `begin` (none when begin == 0). A node is
// keyed by (FNV-1a of tokens[0, end), end), so a request finds the deepest
// stored prefix of its prompt in one pass over its tokens.
//
// Pure std: no ggml, no model. The server decides when to save and restore
// (server/inference_server.h); the integration turns a slot into bytes and back.
//
// Disk: <dir>/<identity hash>/<key>.node, one namespace per producer identity
// (CompatHeader: model, shape, KV path and dtype, ggml build), so a different
// model or build never reads another's nodes. Writes go to a temp file and are
// renamed into place by one writer thread, parents before children, uncached
// (F_NOCACHE: tens of GB a day must not push the host-mapped weights out of the
// page cache). The size cap evicts least recently used LEAVES, across all
// namespaces; a use touches the whole chain.
//
// Fail-loud: a node whose header, size or checksum is wrong makes load() throw,
// naming the file, expected and actual. The caller drops it and prefills.
//
// Age: a node not used (saved, looked up or pinned) for max_age_days is removed
// with its descendants, at startup and about once an hour. "Last used" is the
// file's mtime, touched on every use, so it survives a restart.
//
// Unit test: tests/unit/test_conv_store.cpp

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "session/compat_header.h"

namespace qinf::session {

// Thrown by load(): the node is unreadable or does not match its header.
struct ConvStoreError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class ConvStore {
public:
    struct Key {
        uint64_t hash = 0;   // FNV-1a over tokens[0, end), 4 LE bytes a token
        uint64_t end = 0;    // BOS-free token count
        bool operator<(const Key& o) const { return end != o.end ? end < o.end : hash < o.hash; }
        bool operator==(const Key& o) const { return end == o.end && hash == o.hash; }
    };

    // One node of a chain, as lookup() returns it.
    struct Node {
        Key key;
        uint64_t begin = 0;
        uint64_t bytes = 0;   // file size
    };

    struct Loaded {
        std::vector<int32_t> tokens;   // [begin, end)
        std::vector<uint8_t> rows;
        std::vector<uint8_t> state;    // empty unless asked for
    };

    struct Options {
        std::string dir;
        CompatHeader identity;
        uint64_t max_bytes = 20ull << 30;
        uint64_t max_queue_bytes = 512ull << 20;   // pieces waiting for the writer
        uint32_t max_age_days = 0;                 // 0 = no age limit
    };

    struct Stats {
        uint64_t nodes = 0;          // this identity's
        uint64_t bytes = 0;          // all namespaces (what the cap bounds)
        uint64_t written = 0;        // nodes written by this process
        uint64_t written_bytes = 0;
        uint64_t skipped = 0;        // not written: queue full
        uint64_t write_errors = 0;
        uint64_t evicted = 0;
        uint64_t dropped = 0;        // removed as damaged (and their descendants)
        uint64_t expired = 0;        // removed as older than max_age_days
    };

    // Creates the directory (0700), removes leftover temp files and indexes the
    // nodes (headers only). Throws if the directory cannot be used.
    explicit ConvStore(Options opt);
    ~ConvStore();   // writes what is queued, then stops

    ConvStore(const ConvStore&) = delete;
    ConvStore& operator=(const ConvStore&) = delete;

    // Hash of tokens[0, n).
    static uint64_t prefix_hash(const std::vector<int32_t>& tokens, size_t n);

    // The chain (root first) of the deepest stored, readable prefix of `tokens`
    // that leaves at least one token over (end < tokens.size()). Empty = none.
    // The chain is pinned against eviction until unpin(); it counts as used.
    std::vector<Node> lookup(const std::vector<int32_t>& tokens);
    void unpin(const std::vector<Node>& chain);

    // Where a node ending at `end` of `tokens` would start: the end of the
    // deepest node (written or queued, chain complete) below `end`; 0 = none.
    // `exists` is set when a node at `end` is already there (nothing to save).
    uint64_t parent_end(const std::vector<int32_t>& tokens, uint64_t end, bool& exists);

    // Queue the node [begin, end) of `tokens`; begin must be what parent_end
    // returned. False = not queued (queue full: counted and logged; or the
    // node exists).
    bool save(const std::vector<int32_t>& tokens, uint64_t begin, uint64_t end,
              std::vector<uint8_t> rows, std::vector<uint8_t> state);

    // Read one node, verifying header, sizes and checksums. `want_state` = also
    // the recurrent state (only the chain's last node needs it). Throws
    // ConvStoreError.
    Loaded load(const Node& node, bool want_state);

    // Remove a node and every descendant (a damaged node).
    void drop(const Key& key);

    // Remove every node not used since `now_s` - max_age_days (seconds since
    // the epoch), descendants with it; a pinned or queued node is kept. Returns
    // the number removed. Runs by itself at startup and about hourly; public so
    // a test can pass a time.
    uint64_t expire(int64_t now_s);

    void drain();   // wait until the queue is written
    Stats stats() const;
    const std::string& namespace_dir() const { return ns_dir_; }
    std::string path_of(const Key& key) const;

private:
    struct Entry {
        Key parent;              // end == 0: none
        uint64_t begin = 0;
        uint64_t bytes = 0;
        uint64_t use = 0;        // larger = used later
        int64_t used_at = 0;     // seconds since the epoch, as the file's mtime
        uint32_t pins = 0;
        uint32_t children = 0;
        bool ready = false;      // written
    };
    struct Foreign {             // a node of another identity: only its size and age
        uint64_t bytes = 0;
        uint64_t use = 0;
        int64_t used_at = 0;
    };
    struct Pending {
        Key key, parent;
        uint64_t begin = 0;
        std::vector<int32_t> tokens;
        std::vector<uint8_t> rows, state;
    };

    void scan();
    void writer_loop();
    bool write_node(const Pending& p, uint64_t& file_bytes);
    // Both hold mu_.
    bool chain_complete(const Key& key, bool allow_pending) const;
    void erase_locked(const Key& key);
    void evict_locked();
    void touch_locked(const Key& key);
    uint64_t expire_locked(int64_t now_s);
    void maybe_expire_locked();

    Options opt_;
    std::string ns_dir_;
    std::vector<uint8_t> identity_bytes_;

    mutable std::mutex mu_;
    std::condition_variable cv_;        // work for the writer
    std::condition_variable idle_cv_;   // drain()
    std::map<Key, Entry> index_;
    std::map<std::string, Foreign> foreign_;   // by path
    std::deque<std::unique_ptr<Pending>> queue_;
    uint64_t queue_bytes_ = 0;
    uint64_t clock_ = 0;
    int64_t last_expire_s_ = 0;
    bool writing_ = false;
    bool stop_ = false;
    Stats stats_;
    std::thread writer_;
};

}  // namespace qinf::session
