// Unit tests for session/conv_store: the conversation store's tree of nodes on
// disk. Model-free: rows and state are arbitrary bytes.

#include "session/conv_store.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

using qinf::session::ConvStore;
using qinf::session::ConvStoreError;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    std::string path;
    TempDir() {
        static std::atomic<int> serial{0};
        path = testing::TempDir() + "conv_store_" + std::to_string(::getpid()) + "_" +
               std::to_string(serial++);
        fs::remove_all(path);
    }
    ~TempDir() { fs::remove_all(path); }
};

std::vector<int32_t> tokens(int32_t base, size_t n) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = base + static_cast<int32_t>(i);
    return t;
}

ConvStore::Options options(const std::string& dir, uint64_t max_bytes = 1ull << 30) {
    ConvStore::Options o;
    o.dir = dir;
    o.max_bytes = max_bytes;
    o.identity.weights_hash = 42;
    return o;
}

// Save [begin, end) of `t` with `rows` bytes of value `fill`.
bool put(ConvStore& s, const std::vector<int32_t>& t, size_t end, size_t rows = 100, uint8_t fill = 7) {
    bool exists = false;
    const uint64_t begin = s.parent_end(t, end, exists);
    if (exists) return false;
    return s.save(t, begin, end, std::vector<uint8_t>(rows, fill), std::vector<uint8_t>(16, fill + 1));
}

std::vector<uint64_t> ends(const std::vector<ConvStore::Node>& chain) {
    std::vector<uint64_t> out;
    for (const auto& n : chain) out.push_back(n.key.end);
    return out;
}

}  // namespace

TEST(ConvStore, AChainIsFoundAtItsDeepestEndAndLoadsBack) {
    TempDir d;
    ConvStore s(options(d.path));
    const auto t = tokens(100, 3000);
    ASSERT_TRUE(put(s, t, 1000, 100, 1));
    ASSERT_TRUE(put(s, t, 2000, 200, 2));
    s.drain();

    const auto chain = s.lookup(t);
    ASSERT_EQ(ends(chain), (std::vector<uint64_t>{1000, 2000}));
    EXPECT_EQ(chain[1].begin, 1000u);
    const auto first = s.load(chain[0], false);
    EXPECT_EQ(first.tokens, std::vector<int32_t>(t.begin(), t.begin() + 1000));
    EXPECT_EQ(first.rows, std::vector<uint8_t>(100, 1));
    EXPECT_TRUE(first.state.empty());
    const auto last = s.load(chain[1], true);
    EXPECT_EQ(last.tokens, std::vector<int32_t>(t.begin() + 1000, t.begin() + 2000));
    EXPECT_EQ(last.rows, std::vector<uint8_t>(200, 2));
    EXPECT_EQ(last.state, std::vector<uint8_t>(16, 3));
    s.unpin(chain);
}

TEST(ConvStore, LookupLeavesAtLeastOneTokenToPrefill) {
    TempDir d;
    ConvStore s(options(d.path));
    const auto t = tokens(100, 2000);
    put(s, t, 1000);
    put(s, t, 2000);
    s.drain();
    EXPECT_EQ(ends(s.lookup(t)), (std::vector<uint64_t>{1000}));
}

TEST(ConvStore, ADifferentStreamSharesOnlyItsCommonPrefix) {
    TempDir d;
    ConvStore s(options(d.path));
    const auto a = tokens(100, 3000);
    auto b = a;
    b[1500] = -5;
    put(s, a, 1000);
    put(s, a, 2000);
    s.drain();
    EXPECT_EQ(ends(s.lookup(b)), (std::vector<uint64_t>{1000}));
    // The branch's node hangs from the shared one, and is stored once.
    ASSERT_TRUE(put(s, b, 2000));
    EXPECT_FALSE(put(s, b, 1000));
    s.drain();
    EXPECT_EQ(ends(s.lookup(b)), (std::vector<uint64_t>{1000, 2000}));
    EXPECT_EQ(s.stats().nodes, 3u);
}

TEST(ConvStore, TheNodesSurviveARestartAndAnotherIdentityDoesNotSeeThem) {
    TempDir d;
    const auto t = tokens(100, 3000);
    {
        ConvStore s(options(d.path));
        put(s, t, 1000);
        put(s, t, 2000);
    }   // the destructor writes what is queued
    {
        ConvStore s(options(d.path));
        EXPECT_EQ(s.stats().nodes, 2u);
        EXPECT_EQ(ends(s.lookup(t)), (std::vector<uint64_t>{1000, 2000}));
    }
    auto other = options(d.path);
    other.identity.weights_hash = 43;
    ConvStore s(other);
    EXPECT_EQ(s.stats().nodes, 0u);
    EXPECT_TRUE(s.lookup(t).empty());
    EXPECT_GT(s.stats().bytes, 0u);   // the other model's files count against the cap
}

TEST(ConvStore, TheCapEvictsTheLeastRecentlyUsedLeafAndNeverAParent) {
    TempDir d;
    const auto a = tokens(100, 3000);
    const auto b = tokens(900000, 3000);
    ConvStore s(options(d.path, 3 * 4700));   // about three of these nodes
    put(s, a, 1000, 500);                     // ~4.6 KB each with tokens
    put(s, a, 2000, 500);
    put(s, b, 1000, 500);
    s.drain();
    EXPECT_EQ(s.stats().nodes, 3u);
    s.unpin(s.lookup(a));                     // a is now the newer conversation
    put(s, a, 2500, 500);
    s.drain();
    // b is the oldest leaf; a's parents stay although they are older than a's tip.
    EXPECT_TRUE(s.lookup(b).empty());
    EXPECT_EQ(ends(s.lookup(a)), (std::vector<uint64_t>{1000, 2000, 2500}));
    EXPECT_EQ(s.stats().evicted, 1u);
}

TEST(ConvStore, APinnedChainIsNotEvicted) {
    TempDir d;
    const auto a = tokens(100, 3000);
    const auto b = tokens(900000, 3000);
    ConvStore s(options(d.path, 4700));
    put(s, a, 1000, 500);
    s.drain();
    const auto chain = s.lookup(a);
    ASSERT_EQ(chain.size(), 1u);
    put(s, b, 1000, 500);
    s.drain();
    EXPECT_NO_THROW(s.load(chain[0], true));
    s.unpin(chain);
}

TEST(ConvStore, ADamagedFileThrowsNamingExpectedAndActualAndDropTakesItsChildren) {
    TempDir d;
    ConvStore s(options(d.path));
    const auto t = tokens(100, 4000);
    put(s, t, 1000, 500);
    put(s, t, 2000, 500);
    put(s, t, 3000, 500);
    s.drain();
    const auto chain = s.lookup(t);
    ASSERT_EQ(chain.size(), 3u);
    {
        std::fstream f(s.path_of(chain[1].key), std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(-20, std::ios::end);   // inside the rows
        const char x = 0x55;
        f.write(&x, 1);
    }
    try {
        s.load(chain[1], true);
        FAIL() << "a damaged node was read";
    } catch (const ConvStoreError& e) {
        EXPECT_NE(std::string(e.what()).find("checksum expected"), std::string::npos) << e.what();
    }
    s.drop(chain[1].key);
    s.unpin(chain);
    EXPECT_EQ(s.stats().dropped, 2u);
    EXPECT_EQ(ends(s.lookup(t)), (std::vector<uint64_t>{1000}));
}

TEST(ConvStore, ATruncatedFileIsRemovedAtStartupWithItsTempLeftovers) {
    TempDir d;
    const auto t = tokens(100, 3000);
    std::string path, ns;
    {
        ConvStore s(options(d.path));
        put(s, t, 1000, 500);
        s.drain();
        ns = s.namespace_dir();
        const auto chain = s.lookup(t);
        path = s.path_of(chain.at(0).key);
        s.unpin(chain);
    }
    fs::resize_file(path, fs::file_size(path) - 3);
    std::ofstream(ns + "/x.node.tmp") << "half";
    testing::internal::CaptureStderr();
    ConvStore s(options(d.path));
    EXPECT_NE(testing::internal::GetCapturedStderr().find("removed"), std::string::npos);
    EXPECT_EQ(s.stats().nodes, 0u);
    EXPECT_FALSE(fs::exists(path));
    EXPECT_FALSE(fs::exists(ns + "/x.node.tmp"));
}

TEST(ConvStore, AFullWriteQueueSkipsTheNodeAndSaysSo) {
    TempDir d;
    auto o = options(d.path);
    o.max_queue_bytes = 1;   // only a node into an empty queue is taken
    ConvStore s(o);
    const auto t = tokens(100, 100000);
    testing::internal::CaptureStderr();
    size_t taken = 0;
    for (size_t end = 1000; end <= 20000; end += 1000)
        taken += put(s, t, end, 1 << 20) ? 1 : 0;
    s.drain();
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(s.stats().written, taken);
    EXPECT_EQ(s.stats().skipped, 20u - taken);
    if (taken < 20) EXPECT_NE(err.find("write queue full"), std::string::npos) << err;
}

// ── Age limit (max_age_days) ─────────────────────────────────────────────

namespace {

constexpr int64_t kDay = 86400;

int64_t file_mtime(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 ? static_cast<int64_t>(st.st_mtime) : -1;
}

void set_age(const ConvStore& s, const std::vector<int32_t>& t, size_t end, int64_t days) {
    const ConvStore::Key k{ConvStore::prefix_hash(t, end), end};
    const time_t when = std::time(nullptr) - days * kDay;
    struct utimbuf u{when, when};
    ASSERT_EQ(::utime(s.path_of(k).c_str(), &u), 0) << s.path_of(k);
}

ConvStore::Options aged(const std::string& dir, uint32_t days) {
    auto o = options(dir);
    o.max_age_days = days;
    return o;
}

}  // namespace

TEST(ConvStoreAge, ANodeOlderThanTheLimitIsRemovedAtStartupWithItsDescendants) {
    TempDir d;
    const auto a = tokens(100, 3000);
    const auto b = tokens(900000, 3000);
    std::string old_path;
    {
        ConvStore s(aged(d.path, 3));
        put(s, a, 1000);
        put(s, a, 2000);
        put(s, a, 3000 - 1);
        put(s, b, 1000);
        s.drain();
        old_path = s.path_of({ConvStore::prefix_hash(a, 1000), 1000});
        // Only the root of a's chain is old: its children are fresh, and go with it.
        set_age(s, a, 1000, 4);
        set_age(s, b, 1000, 2);
    }
    ConvStore s(aged(d.path, 3));
    EXPECT_EQ(s.stats().expired, 3u);
    EXPECT_EQ(s.stats().nodes, 1u);
    EXPECT_TRUE(s.lookup(a).empty());
    EXPECT_EQ(ends(s.lookup(b)), (std::vector<uint64_t>{1000}));
    EXPECT_EQ(file_mtime(old_path), -1);
}

TEST(ConvStoreAge, LastUsedSurvivesARestartAndAUseKeepsAChainAlive) {
    TempDir d;
    const auto a = tokens(100, 3000);
    const auto b = tokens(900000, 3000);
    {
        ConvStore s(aged(d.path, 3));
        put(s, a, 1000);
        put(s, a, 2000);
        put(s, b, 1000);
        s.drain();
        set_age(s, a, 1000, 2);
        set_age(s, a, 2000, 2);
        set_age(s, b, 1000, 2);
    }
    {
        ConvStore s(aged(d.path, 3));
        EXPECT_EQ(s.stats().expired, 0u);
        auto chain = s.lookup(a);   // used now: both of its nodes are touched
        EXPECT_EQ(ends(chain), (std::vector<uint64_t>{1000, 2000}));
        s.unpin(chain);
    }
    // 2.5 days on: a is 2.5 days old, b is 4.5.
    ConvStore s(aged(d.path, 3));
    EXPECT_EQ(s.expire(std::time(nullptr) + kDay * 5 / 2), 1u);
    EXPECT_EQ(s.stats().expired, 1u);
    EXPECT_EQ(ends(s.lookup(a)), (std::vector<uint64_t>{1000, 2000}));
    EXPECT_TRUE(s.lookup(b).empty());
}

TEST(ConvStoreAge, APinnedChainIsKeptUntilItIsReleased) {
    TempDir d;
    const auto a = tokens(100, 3000);
    ConvStore s(aged(d.path, 3));
    put(s, a, 1000);
    put(s, a, 2000);
    s.drain();
    auto chain = s.lookup(a);
    ASSERT_EQ(chain.size(), 2u);
    const int64_t later = std::time(nullptr) + 10 * kDay;
    EXPECT_EQ(s.expire(later), 0u);
    s.unpin(chain);
    EXPECT_EQ(s.expire(later), 2u);
    EXPECT_EQ(s.stats().nodes, 0u);
    EXPECT_EQ(s.stats().expired, 2u);
}

TEST(ConvStoreAge, NoLimitKeepsEverythingAndAnotherIdentitysNodeAgesToo) {
    TempDir d;
    const auto a = tokens(100, 3000);
    {
        ConvStore s(options(d.path));
        put(s, a, 1000);
        s.drain();
        set_age(s, a, 1000, 30);
    }
    {
        ConvStore s(options(d.path));   // no limit
        EXPECT_EQ(s.stats().nodes, 1u);
        EXPECT_EQ(s.expire(std::time(nullptr) + 100 * kDay), 0u);
    }
    // Another identity (another model) reads the directory: the file is foreign
    // to it, and still goes by age.
    auto other = aged(d.path, 3);
    other.identity.weights_hash = 43;
    ConvStore s(other);
    EXPECT_EQ(s.stats().expired, 1u);
    EXPECT_EQ(s.stats().bytes, 0u);
}
