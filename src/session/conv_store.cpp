#include "session/conv_store.h"

#include "session/snapshot_io.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace qinf::session {
namespace {

constexpr uint32_t kMagic = 0x534E4351u;   // "QCNS"
constexpr uint32_t kFormat = 1;
constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t fnv_token(uint64_t h, int32_t token) {
    const uint32_t v = static_cast<uint32_t>(token);
    for (int b = 0; b < 4; ++b) {
        h ^= (v >> (8 * b)) & 0xffu;
        h *= kFnvPrime;
    }
    return h;
}

// FNV-style over 64-bit words: a byte-wise hash is too slow for hundreds of MB.
// Detects damage and truncation; it is not a cryptographic check.
uint64_t word_sum(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = kFnvOffset ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * kFnvPrime;
    }
    for (; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

std::string hex16(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

void put_key(SnapshotWriter& w, const ConvStore::Key& k) { w.put_u64(k.hash); w.put_u64(k.end); }

struct Header {
    ConvStore::Key key, parent;
    uint64_t begin = 0;
    uint64_t tokens_len = 0, rows_len = 0, state_len = 0;
    uint64_t tokens_sum = 0, rows_sum = 0, state_sum = 0;
    uint64_t payload_off = 0;   // file offset of the tokens
};

// File: [u32 magic][u32 header_len][header][u64 header_sum][tokens][rows][state]
class File {
public:
    explicit File(int fd) : fd_(fd) {}
    ~File() { if (fd_ >= 0) ::close(fd_); }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    int fd() const { return fd_; }

    void uncached() {
#ifdef F_NOCACHE
        ::fcntl(fd_, F_NOCACHE, 1);
#endif
    }
    bool write_all(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        while (n > 0) {
            const ssize_t k = ::write(fd_, p, std::min<size_t>(n, 64u << 20));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) return false;
            p += k;
            n -= static_cast<size_t>(k);
        }
        return true;
    }
    bool read_at(void* data, size_t n, uint64_t off) {
        uint8_t* p = static_cast<uint8_t*>(data);
        while (n > 0) {
            const ssize_t k = ::pread(fd_, p, std::min<size_t>(n, 64u << 20),
                                      static_cast<off_t>(off));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) return false;
            p += k;
            off += static_cast<uint64_t>(k);
            n -= static_cast<size_t>(k);
        }
        return true;
    }

private:
    int fd_;
};

// Reads and checks the header of `path`. `identity` = the bytes every node of
// this namespace starts its header with. Returns false and fills `why`.
bool read_header(File& f, const std::vector<uint8_t>& identity, Header& h, std::string& why) {
    uint32_t lead[2];
    if (!f.read_at(lead, sizeof(lead), 0)) { why = "header expected 8 bytes, actual short file"; return false; }
    if (lead[0] != kMagic) { why = "magic expected " + std::to_string(kMagic) + ", actual " + std::to_string(lead[0]); return false; }
    if (lead[1] > 4096) { why = "header length expected <= 4096, actual " + std::to_string(lead[1]); return false; }
    std::vector<uint8_t> raw(lead[1]);
    uint64_t sum = 0;
    if (!f.read_at(raw.data(), raw.size(), sizeof(lead)) || !f.read_at(&sum, 8, sizeof(lead) + raw.size())) {
        why = "header expected " + std::to_string(lead[1] + 8) + " bytes, actual short file";
        return false;
    }
    if (sum != word_sum(raw.data(), raw.size())) {
        why = "header checksum expected " + hex16(sum) + ", actual " + hex16(word_sum(raw.data(), raw.size()));
        return false;
    }
    if (raw.size() < identity.size() || std::memcmp(raw.data(), identity.data(), identity.size()) != 0) {
        why = "identity expected this model and build, actual another";
        return false;
    }
    try {
        SnapshotReader r(raw.data() + identity.size(), raw.size() - identity.size());
        h.key.hash = r.get_u64();
        h.key.end = r.get_u64();
        h.parent.hash = r.get_u64();
        h.parent.end = r.get_u64();
        h.begin = r.get_u64();
        h.tokens_len = r.get_u64();
        h.rows_len = r.get_u64();
        h.state_len = r.get_u64();
        h.tokens_sum = r.get_u64();
        h.rows_sum = r.get_u64();
        h.state_sum = r.get_u64();
    } catch (const std::exception& e) {
        why = std::string("header fields expected, actual ") + e.what();
        return false;
    }
    h.payload_off = sizeof(lead) + raw.size() + 8;
    if (h.begin >= h.key.end || h.tokens_len != (h.key.end - h.begin) * 4) {
        why = "token bytes expected " + std::to_string((h.key.end - h.begin) * 4) +
              ", actual " + std::to_string(h.tokens_len);
        return false;
    }
    return true;
}

}  // namespace

uint64_t ConvStore::prefix_hash(const std::vector<int32_t>& tokens, size_t n) {
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < n && i < tokens.size(); ++i) h = fnv_token(h, tokens[i]);
    return h;
}

ConvStore::ConvStore(Options opt) : opt_(std::move(opt)) {
    SnapshotWriter w;
    w.put_u32(kFormat);
    opt_.identity.write(w);
    identity_bytes_ = w.buffer();
    ns_dir_ = opt_.dir + "/" + hex16(word_sum(identity_bytes_.data(), identity_bytes_.size()));
    std::error_code ec;
    fs::create_directories(ns_dir_, ec);
    if (ec)
        throw std::runtime_error("conv store: parameter '--conv-store': expected a usable directory, actual '" +
                                 opt_.dir + "': " + ec.message());
    // The nodes hold token ids, which are the client's text.
    ::chmod(opt_.dir.c_str(), 0700);
    ::chmod(ns_dir_.c_str(), 0700);
    scan();
    writer_ = std::thread([this] { writer_loop(); });
}

ConvStore::~ConvStore() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
}

std::string ConvStore::path_of(const Key& key) const {
    return ns_dir_ + "/" + hex16(key.hash) + "-" + std::to_string(key.end) + ".node";
}

void ConvStore::scan() {
    struct Found { std::string path; uint64_t bytes; int64_t mtime; bool ours; };
    std::vector<Found> found;
    std::error_code ec;
    for (const auto& ns : fs::directory_iterator(opt_.dir, ec)) {
        if (!ns.is_directory()) continue;
        const std::string ns_path = ns.path().string();
        std::error_code ec2;
        for (const auto& e : fs::directory_iterator(ns_path, ec2)) {
            const std::string p = e.path().string();
            const std::string ext = e.path().extension().string();
            if (ext == ".tmp") { std::error_code rm; fs::remove(p, rm); continue; }
            if (ext != ".node") continue;
            struct stat st{};
            if (::stat(p.c_str(), &st) != 0) continue;
            found.push_back({p, static_cast<uint64_t>(st.st_size), static_cast<int64_t>(st.st_mtime),
                             ns_path == ns_dir_});
        }
    }
    // Oldest first, so the use clock keeps the order across restarts. Children
    // are written after their parents but touched together: same order holds.
    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) {
        return a.mtime != b.mtime ? a.mtime < b.mtime : a.path < b.path;
    });
    for (const Found& f : found) {
        stats_.bytes += f.bytes;
        if (!f.ours) { foreign_[f.path] = Foreign{f.bytes, ++clock_, f.mtime}; continue; }
        const int fd = ::open(f.path.c_str(), O_RDONLY);
        File file(fd);
        Header h;
        std::string why = "open expected to succeed, actual failed";
        if (fd < 0 || !read_header(file, identity_bytes_, h, why) || f.path != path_of(h.key) ||
            f.bytes != h.payload_off + h.tokens_len + h.rows_len + h.state_len) {
            std::cerr << "[conv-store] error: " << f.path << ": "
                      << (why.empty() ? "size or name expected to match the header, actual not" : why)
                      << "; removed" << std::endl;
            stats_.bytes -= f.bytes;
            stats_.dropped++;
            std::error_code rm;
            fs::remove(f.path, rm);
            continue;
        }
        Entry en;
        en.parent = h.parent;
        en.begin = h.begin;
        en.bytes = f.bytes;
        en.use = ++clock_;
        en.used_at = f.mtime;
        en.ready = true;
        index_[h.key] = en;
        stats_.nodes++;
    }
    for (auto& kv : index_) {
        if (kv.second.parent.end == 0) continue;
        auto p = index_.find(kv.second.parent);
        if (p != index_.end()) p->second.children++;
    }
    std::lock_guard<std::mutex> lock(mu_);
    last_expire_s_ = static_cast<int64_t>(std::time(nullptr));
    expire_locked(last_expire_s_);
    evict_locked();
}

bool ConvStore::chain_complete(const Key& key, bool allow_pending) const {
    Key k = key;
    for (;;) {
        auto it = index_.find(k);
        if (it == index_.end() || (!allow_pending && !it->second.ready)) return false;
        if (it->second.parent.end == 0) return it->second.begin == 0;
        if (it->second.parent.end != it->second.begin || it->second.parent.end >= k.end) return false;
        k = it->second.parent;
    }
}

void ConvStore::touch_locked(const Key& key) {
    const uint64_t now = ++clock_;
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    Key k = key;
    for (;;) {
        auto it = index_.find(k);
        if (it == index_.end()) return;
        it->second.use = now;
        it->second.used_at = now_s;
        if (it->second.ready) ::utimes(path_of(k).c_str(), nullptr);
        if (it->second.parent.end == 0) return;
        k = it->second.parent;
    }
}

std::vector<ConvStore::Node> ConvStore::lookup(const std::vector<int32_t>& tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    maybe_expire_locked();
    std::vector<Node> chain;
    if (index_.empty()) return chain;
    Key best;
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        h = fnv_token(h, tokens[i]);
        const Key k{h, i + 1};
        if (index_.count(k) && chain_complete(k, /*allow_pending=*/false)) best = k;
    }
    if (best.end == 0) return chain;
    touch_locked(best);
    for (Key k = best;;) {
        Entry& e = index_.at(k);
        e.pins++;
        chain.push_back(Node{k, e.begin, e.bytes});
        if (e.parent.end == 0) break;
        k = e.parent;
    }
    std::reverse(chain.begin(), chain.end());
    return chain;
}

void ConvStore::unpin(const std::vector<Node>& chain) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const Node& n : chain) {
        auto it = index_.find(n.key);
        if (it != index_.end() && it->second.pins > 0) it->second.pins--;
    }
}

uint64_t ConvStore::parent_end(const std::vector<int32_t>& tokens, uint64_t end, bool& exists) {
    std::lock_guard<std::mutex> lock(mu_);
    exists = false;
    uint64_t best = 0;
    uint64_t h = kFnvOffset;
    for (size_t i = 0; i < tokens.size() && i < end; ++i) {
        h = fnv_token(h, tokens[i]);
        const Key k{h, i + 1};
        if (!index_.count(k) || !chain_complete(k, /*allow_pending=*/true)) continue;
        if (k.end == end) {
            exists = true;
            touch_locked(k);
        } else {
            best = k.end;
        }
    }
    return best;
}

bool ConvStore::save(const std::vector<int32_t>& tokens, uint64_t begin, uint64_t end,
                     std::vector<uint8_t> rows, std::vector<uint8_t> state) {
    if (begin >= end || end > tokens.size())
        throw std::runtime_error("conv store: save range expected begin < end <= " +
                                 std::to_string(tokens.size()) + ", actual [" + std::to_string(begin) +
                                 ", " + std::to_string(end) + ")");
    auto p = std::make_unique<Pending>();
    p->key = Key{prefix_hash(tokens, end), end};
    p->begin = begin;
    if (begin > 0) p->parent = Key{prefix_hash(tokens, begin), begin};
    p->tokens.assign(tokens.begin() + static_cast<long>(begin), tokens.begin() + static_cast<long>(end));
    p->rows = std::move(rows);
    p->state = std::move(state);
    const uint64_t bytes = p->tokens.size() * 4 + p->rows.size() + p->state.size();
    {
        std::lock_guard<std::mutex> lock(mu_);
        maybe_expire_locked();
        if (index_.count(p->key)) return false;
        auto parent = index_.find(p->parent);
        if (begin > 0 && parent == index_.end()) return false;   // evicted meanwhile
        // A single node larger than the queue bound is still taken when the queue is empty.
        if (queue_bytes_ > 0 && queue_bytes_ + bytes > opt_.max_queue_bytes) {
            stats_.skipped++;
            std::cerr << "[conv-store] warning: write queue full: expected <= " << opt_.max_queue_bytes
                      << " bytes, actual " << queue_bytes_ + bytes << "; node at " << end
                      << " not written" << std::endl;
            return false;
        }
        Entry en;
        en.parent = p->parent;
        en.begin = begin;
        en.bytes = bytes;
        en.use = ++clock_;
        en.used_at = static_cast<int64_t>(std::time(nullptr));
        index_[p->key] = en;
        if (begin > 0) {
            index_[p->parent].children++;
            touch_locked(p->parent);
        }
        queue_bytes_ += bytes;
        queue_.push_back(std::move(p));
    }
    cv_.notify_one();
    return true;
}

bool ConvStore::write_node(const Pending& p, uint64_t& file_bytes) {
    SnapshotWriter w;
    put_key(w, p.key);
    put_key(w, p.parent);
    w.put_u64(p.begin);
    w.put_u64(p.tokens.size() * 4);
    w.put_u64(p.rows.size());
    w.put_u64(p.state.size());
    w.put_u64(word_sum(p.tokens.data(), p.tokens.size() * 4));
    w.put_u64(word_sum(p.rows.data(), p.rows.size()));
    w.put_u64(word_sum(p.state.data(), p.state.size()));
    std::vector<uint8_t> header = identity_bytes_;
    header.insert(header.end(), w.buffer().begin(), w.buffer().end());

    const std::string path = path_of(p.key);
    const std::string tmp = path + ".tmp";
    {
        File f(::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600));
        if (f.fd() < 0) return false;
        f.uncached();
        const uint32_t lead[2] = {kMagic, static_cast<uint32_t>(header.size())};
        const uint64_t sum = word_sum(header.data(), header.size());
        if (!f.write_all(lead, sizeof(lead)) || !f.write_all(header.data(), header.size()) ||
            !f.write_all(&sum, 8) || !f.write_all(p.tokens.data(), p.tokens.size() * 4) ||
            !f.write_all(p.rows.data(), p.rows.size()) ||
            !f.write_all(p.state.data(), p.state.size()) || ::fsync(f.fd()) != 0) {
            ::unlink(tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    file_bytes = 8 + header.size() + 8 + p.tokens.size() * 4 + p.rows.size() + p.state.size();
    return true;
}

void ConvStore::writer_loop() {
    for (;;) {
        std::unique_ptr<Pending> p;
        bool orphan = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;   // stop_, and everything is written
            p = std::move(queue_.front());
            queue_.pop_front();
            writing_ = true;
            // Dropped meanwhile, or its parent never made it to disk.
            auto parent = index_.find(p->parent);
            orphan = !index_.count(p->key) ||
                     (p->begin > 0 && (parent == index_.end() || !parent->second.ready));
        }
        uint64_t file_bytes = 0;
        const bool ok = !orphan && write_node(*p, file_bytes);
        const int err = errno;
        {
            std::lock_guard<std::mutex> lock(mu_);
            queue_bytes_ -= p->tokens.size() * 4 + p->rows.size() + p->state.size();
            auto it = index_.find(p->key);
            if (ok && it != index_.end()) {
                it->second.ready = true;
                it->second.bytes = file_bytes;
                stats_.bytes += file_bytes;
                stats_.nodes++;
                stats_.written++;
                stats_.written_bytes += file_bytes;
                evict_locked();
            } else {
                if (ok) ::unlink(path_of(p->key).c_str());   // dropped while it was written
                if (!ok && !orphan) {
                    stats_.write_errors++;
                    std::cerr << "[conv-store] error: write of " << path_of(p->key)
                              << " expected to succeed, actual: " << std::strerror(err) << std::endl;
                }
                if (it != index_.end()) erase_locked(p->key);
            }
            writing_ = false;
        }
        idle_cv_.notify_all();
    }
}

void ConvStore::erase_locked(const Key& key) {
    auto it = index_.find(key);
    if (it == index_.end()) return;
    if (it->second.parent.end != 0) {
        auto p = index_.find(it->second.parent);
        if (p != index_.end() && p->second.children > 0) p->second.children--;
    }
    if (it->second.ready) {
        ::unlink(path_of(key).c_str());
        stats_.bytes -= it->second.bytes;
        stats_.nodes--;
    }
    index_.erase(it);
}

void ConvStore::maybe_expire_locked() {
    if (opt_.max_age_days == 0) return;
    const int64_t now_s = static_cast<int64_t>(std::time(nullptr));
    if (now_s - last_expire_s_ < 3600) return;
    last_expire_s_ = now_s;
    expire_locked(now_s);
}

uint64_t ConvStore::expire(int64_t now_s) {
    std::lock_guard<std::mutex> lock(mu_);
    return expire_locked(now_s);
}

uint64_t ConvStore::expire_locked(int64_t now_s) {
    if (opt_.max_age_days == 0) return 0;
    const int64_t cutoff = now_s - static_cast<int64_t>(opt_.max_age_days) * 86400;
    uint64_t removed = 0;
    // A use touches the whole chain, so a parent is never older than its
    // children; the descendants are collected anyway.
    std::map<Key, std::vector<Key>> kids;
    for (const auto& kv : index_)
        if (kv.second.parent.end != 0) kids[kv.second.parent].push_back(kv.first);
    std::vector<Key> roots;
    for (const auto& kv : index_) {
        if (!kv.second.ready || kv.second.used_at >= cutoff) continue;
        auto p = index_.find(kv.second.parent);
        if (kv.second.parent.end != 0 && p != index_.end() && p->second.ready && p->second.used_at < cutoff)
            continue;   // its parent goes first and takes it along
        roots.push_back(kv.first);
    }
    for (const Key& root : roots) {
        std::vector<Key> doomed{root};
        bool keep = false;
        for (size_t i = 0; i < doomed.size(); ++i) {
            const Entry& e = index_.at(doomed[i]);
            if (e.pins > 0 || !e.ready) keep = true;
            auto k = kids.find(doomed[i]);
            if (k != kids.end()) doomed.insert(doomed.end(), k->second.begin(), k->second.end());
        }
        if (keep) continue;
        for (auto it = doomed.rbegin(); it != doomed.rend(); ++it) {
            erase_locked(*it);
            stats_.expired++;
            removed++;
        }
    }
    for (auto it = foreign_.begin(); it != foreign_.end();) {
        if (it->second.used_at >= cutoff) { ++it; continue; }
        stats_.bytes -= it->second.bytes;
        ::unlink(it->first.c_str());
        it = foreign_.erase(it);
        stats_.expired++;
        removed++;
    }
    return removed;
}

void ConvStore::evict_locked() {
    while (stats_.bytes > opt_.max_bytes) {
        // The least recently used leaf; among equals the deepest.
        const Key* victim = nullptr;
        uint64_t use = 0;
        for (const auto& kv : index_) {
            const Entry& e = kv.second;
            if (!e.ready || e.pins > 0 || e.children > 0) continue;
            if (!victim || e.use <= use) { victim = &kv.first; use = e.use; }
        }
        const std::string* other = nullptr;
        for (const auto& kv : foreign_)
            if ((!victim && !other) || kv.second.use < use) { other = &kv.first; use = kv.second.use; }
        if (other) {
            const std::string path = *other;
            stats_.bytes -= foreign_.at(path).bytes;
            ::unlink(path.c_str());
            foreign_.erase(path);
        } else if (victim) {
            erase_locked(Key(*victim));
        } else {
            return;   // everything left is pinned or queued
        }
        stats_.evicted++;
    }
}

ConvStore::Loaded ConvStore::load(const Node& node, bool want_state) {
    const std::string path = path_of(node.key);
    auto fail = [&](const std::string& why) -> ConvStoreError {
        return ConvStoreError("conv store: " + path + ": " + why);
    };
    File f(::open(path.c_str(), O_RDONLY));
    if (f.fd() < 0) throw fail(std::string("open expected to succeed, actual ") + std::strerror(errno));
    f.uncached();
    Header h;
    std::string why;
    if (!read_header(f, identity_bytes_, h, why)) throw fail(why);
    if (!(h.key == node.key) || h.begin != node.begin)
        throw fail("node range expected [" + std::to_string(node.begin) + ", " + std::to_string(node.key.end) +
                   "), actual [" + std::to_string(h.begin) + ", " + std::to_string(h.key.end) + ")");
    Loaded out;
    out.tokens.resize(h.tokens_len / 4);
    out.rows.resize(h.rows_len);
    auto read_part = [&](const char* what, void* dst, uint64_t len, uint64_t off, uint64_t sum) {
        if (!f.read_at(dst, len, off))
            throw fail(std::string(what) + " expected " + std::to_string(len) + " bytes, actual short file");
        if (word_sum(dst, len) != sum)
            throw fail(std::string(what) + " checksum expected " + hex16(sum) + ", actual " + hex16(word_sum(dst, len)));
    };
    read_part("tokens", out.tokens.data(), h.tokens_len, h.payload_off, h.tokens_sum);
    read_part("rows", out.rows.data(), h.rows_len, h.payload_off + h.tokens_len, h.rows_sum);
    if (want_state) {
        out.state.resize(h.state_len);
        read_part("state", out.state.data(), h.state_len, h.payload_off + h.tokens_len + h.rows_len, h.state_sum);
    }
    return out;
}

void ConvStore::drop(const Key& key) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<Key> doomed{key};
    for (size_t i = 0; i < doomed.size(); ++i)
        for (const auto& kv : index_)
            if (kv.second.parent == doomed[i]) doomed.push_back(kv.first);
    for (auto it = doomed.rbegin(); it != doomed.rend(); ++it) {
        if (!index_.count(*it)) continue;
        erase_locked(*it);
        stats_.dropped++;
    }
}

void ConvStore::drain() {
    std::unique_lock<std::mutex> lock(mu_);
    idle_cv_.wait(lock, [this] { return queue_.empty() && !writing_; });
}

ConvStore::Stats ConvStore::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

}  // namespace qinf::session
