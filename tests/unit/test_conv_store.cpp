// Unit tests for session/conv_store: the conversation store's tree of nodes on
// disk. Model-free: rows and state are arbitrary bytes.

#include "session/conv_store.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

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
