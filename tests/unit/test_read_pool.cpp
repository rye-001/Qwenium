// test_read_pool.cpp — uncached multi-threaded pread (engine/read_pool.h).

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "../../src/engine/read_pool.h"

using namespace qinf::engine;

namespace {
std::string temp_file(const std::string& tag, size_t bytes) {
    std::string path = std::string(::testing::TempDir()) + "read_pool_" + tag + "_" + std::to_string(::getpid());
    std::ofstream f(path, std::ios::binary);
    std::vector<unsigned char> d(bytes);
    for (size_t i = 0; i < bytes; ++i) d[i] = static_cast<unsigned char>((i * 131 + i / 251) & 0xff);
    f.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(bytes));
    return path;
}
unsigned char expect(size_t i) { return static_cast<unsigned char>((i * 131 + i / 251) & 0xff); }
}  // namespace

TEST(ReadPool, ReadsEveryJobToItsPlace) {
    const std::string path = temp_file("ok", 1 << 20);
    const int fd = open_uncached(path);
    ReadPool pool(8);
    std::vector<std::vector<unsigned char>> bufs(64, std::vector<unsigned char>(4000));
    std::vector<ReadJob> jobs;
    for (size_t i = 0; i < bufs.size(); ++i) {
        ReadJob j;
        j.fd = fd; j.offset = 12345 + i * 9000; j.dest = bufs[i].data(); j.bytes = bufs[i].size(); j.what = path.c_str();
        jobs.push_back(j);
    }
    const ReadResult r = pool.run(jobs);
    ASSERT_TRUE(r.ok) << r.error;
    for (size_t i = 0; i < bufs.size(); ++i)
        for (size_t k = 0; k < bufs[i].size(); k += 331)
            ASSERT_EQ(bufs[i][k], expect(12345 + i * 9000 + k)) << "job " << i << " byte " << k;
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPool, TheSameBatchTwiceAndAnEmptyBatchWork) {
    const std::string path = temp_file("twice", 70000);
    const int fd = open_uncached(path);
    ReadPool pool(3);
    EXPECT_TRUE(pool.run({}).ok);
    std::vector<unsigned char> a(60000);
    ReadJob j; j.fd = fd; j.offset = 100; j.dest = a.data(); j.bytes = a.size(); j.what = path.c_str();
    for (int round = 0; round < 3; ++round) {
        std::fill(a.begin(), a.end(), 0);
        ASSERT_TRUE(pool.run({j}).ok);
        EXPECT_EQ(a[59999], expect(100 + 59999));
    }
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPool, ATruncatedFileIsAnErrorNamingFileOffsetExpectedAndActual) {
    const std::string path = temp_file("trunc", 5000);
    const int fd = open_uncached(path);
    ReadPool pool(4);
    std::vector<unsigned char> a(4000);
    ReadJob j; j.fd = fd; j.offset = 3000; j.dest = a.data(); j.bytes = a.size(); j.what = path.c_str();
    const ReadResult r = pool.run({j});
    ASSERT_FALSE(r.ok);
    EXPECT_NE(r.error.find(path), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("offset 3000"), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("expected 4000"), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("actual 2000"), std::string::npos) << r.error;
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPool, AnErrnoIsAnError) {
    ReadPool pool(2);
    std::vector<unsigned char> a(16);
    ReadJob j; j.fd = 987654; j.offset = 0; j.dest = a.data(); j.bytes = a.size(); j.what = "no-such-fd";
    const ReadResult r = pool.run({j});
    ASSERT_FALSE(r.ok);
    EXPECT_NE(r.error.find("pread() failed"), std::string::npos) << r.error;
}

TEST(ReadPool, OpenUncachedRefusesAMissingFileByName) {
    try {
        open_uncached("/no/such/dir/file.gguf");
        FAIL() << "expected a throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("/no/such/dir/file.gguf"), std::string::npos) << e.what();
    }
}

// ── asynchronous batches ─────────────────────────────────────────────────────

TEST(ReadPoolAsync, StartReturnsAtOnceAndWaitDeliversEveryJobIncludingCopies) {
    const std::string path = temp_file("async", 1 << 20);
    const int fd = open_uncached(path);
    ReadPool pool(4);
    std::vector<unsigned char> a(300000), b(300000), c(300000);
    std::vector<unsigned char> src(300000, 0x5a);
    std::vector<ReadJob> jobs(3);
    jobs[0].fd = fd; jobs[0].offset = 4096; jobs[0].dest = a.data(); jobs[0].bytes = a.size(); jobs[0].what = path.c_str();
    jobs[1].fd = fd; jobs[1].offset = 400000; jobs[1].dest = b.data(); jobs[1].bytes = b.size(); jobs[1].what = path.c_str();
    jobs[2].src = src.data(); jobs[2].dest = c.data(); jobs[2].bytes = c.size();
    pool.start(jobs);
    EXPECT_TRUE(pool.busy());
    const ReadResult r = pool.wait();
    EXPECT_FALSE(pool.busy());
    ASSERT_TRUE(r.ok) << r.error;
    EXPECT_EQ(a[299999], expect(4096 + 299999));
    EXPECT_EQ(b[1000], expect(400000 + 1000));
    EXPECT_EQ(c[123456], 0x5a);
    EXPECT_TRUE(pool.wait().ok);   // nothing outstanding: ok
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPoolAsync, ASecondStartWhileOneIsOutstandingIsRefused) {
    const std::string path = temp_file("async2", 1 << 20);
    const int fd = open_uncached(path);
    ReadPool pool(2);
    std::vector<unsigned char> a(500000);
    ReadJob j; j.fd = fd; j.offset = 0; j.dest = a.data(); j.bytes = a.size(); j.what = path.c_str();
    pool.start({j});
    EXPECT_THROW(pool.start({j}), std::runtime_error);
    EXPECT_TRUE(pool.wait().ok);
    pool.start({j});   // fine again
    EXPECT_TRUE(pool.wait().ok);
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPoolAsync, AFailureInTheBackgroundIsReportedByWaitWithTheJobsFile) {
    const std::string path = temp_file("async3", 10000);
    const int fd = open_uncached(path);
    ReadPool pool(3);
    std::vector<unsigned char> a(4000), b(4000);
    std::vector<ReadJob> jobs(2);
    jobs[0].fd = fd; jobs[0].offset = 0; jobs[0].dest = a.data(); jobs[0].bytes = a.size(); jobs[0].what = path.c_str();
    jobs[1].fd = fd; jobs[1].offset = 9000; jobs[1].dest = b.data(); jobs[1].bytes = b.size(); jobs[1].what = path.c_str();
    pool.start(jobs);
    const ReadResult r = pool.wait();
    ASSERT_FALSE(r.ok);
    EXPECT_NE(r.error.find("offset 9000"), std::string::npos) << r.error;
    EXPECT_NE(r.error.find("truncated"), std::string::npos) << r.error;
    ::close(fd);
    std::remove(path.c_str());
}

TEST(ReadPoolAsync, DestroyingThePoolWithABatchOutstandingFinishesTheBatchFirst) {
    const std::string path = temp_file("async4", 4 << 20);
    const int fd = open_uncached(path);
    std::vector<unsigned char> a(3 << 20);
    {
        ReadPool pool(4);
        ReadJob j; j.fd = fd; j.offset = 0; j.dest = a.data(); j.bytes = a.size(); j.what = path.c_str();
        pool.start({j});
    }   // no wait(): the destructor must not leave a thread writing into `a` after this scope
    EXPECT_EQ(a[(3 << 20) - 1], expect((3 << 20) - 1));
    ::close(fd);
    std::remove(path.c_str());
}
