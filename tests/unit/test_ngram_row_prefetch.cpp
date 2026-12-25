// test_ngram_row_prefetch.cpp — the n-gram row prefetch pool: it reads every
// requested row exactly once per start, skips an exact repeat, stands down on a warm table for small jobs only,
// runs rows read ahead behind the running job, refuses a row
// outside the table, and joins its threads on destruction. A mapped scratch
// file stands in for the table; no model file.

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <numeric>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "../../src/graph_inputs/ngram_row_prefetch.h"

namespace {

// A read-only mapping over a scratch file of n_rows rows of row_bytes bytes.
struct MappedTable {
    void*  addr = nullptr;
    size_t bytes = 0;
    MappedTable(int64_t n_rows, size_t row_bytes) : bytes(static_cast<size_t>(n_rows) * row_bytes) {
        char path[] = "/tmp/qinf-ngram-prefetch-XXXXXX";
        const int fd = mkstemp(path);
        if (fd < 0) throw std::runtime_error("MappedTable: mkstemp failed");
        unlink(path);
        if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) throw std::runtime_error("MappedTable: ftruncate failed");
        addr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) throw std::runtime_error("MappedTable: mmap failed");
    }
    ~MappedTable() { munmap(addr, bytes); }
};

}  // namespace

TEST(NgramRowPrefetch, TouchesEveryRowOnce) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/0.0);
    std::vector<int32_t> rows(1000);
    std::iota(rows.begin(), rows.end(), 0);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<int32_t>((i * 37) % 5000);
    pf.start(rows.data(), rows.size());
    pf.wait();
    const auto s = pf.stats();
    EXPECT_EQ(s.starts, 1u);
    EXPECT_EQ(s.rows_touched, rows.size());
}

TEST(NgramRowPrefetch, SkipsAnExactRepeatOnly) {
    MappedTable table(100, 72);
    NgramRowPrefetch pf(table.addr, 72, 100, 3, /*warm_ns_per_row=*/0.0);
    const std::vector<int32_t> a = {1, 2, 3, 4, 5, 6, 7};
    std::vector<int32_t> b = a;
    b.back() = 8;
    pf.start(a.data(), a.size());
    pf.start(a.data(), a.size());   // same rows right after: skipped
    pf.start(b.data(), b.size());   // one row differs: runs
    pf.start(a.data(), a.size());   // not the immediately preceding list: runs
    const auto s = pf.stats();
    EXPECT_EQ(s.starts, 3u);
    EXPECT_EQ(s.skipped, 1u);
    EXPECT_EQ(s.rows_touched, 3 * a.size());
}

TEST(NgramRowPrefetch, FewerRowsThanThreads) {
    MappedTable table(100, 72);
    NgramRowPrefetch pf(table.addr, 72, 100, 8, /*warm_ns_per_row=*/0.0);
    const int32_t rows[2] = {3, 99};
    pf.start(rows, 2);
    EXPECT_EQ(pf.stats().rows_touched, 2u);
}

TEST(NgramRowPrefetch, RowOutsideTheTableIsRefused) {
    MappedTable table(100, 72);
    NgramRowPrefetch pf(table.addr, 72, 100, 2, /*warm_ns_per_row=*/0.0);
    const int32_t high[1] = {100};
    const int32_t low[1]  = {-1};
    EXPECT_THROW(pf.start(high, 1), std::runtime_error);
    EXPECT_THROW(pf.start(low, 1), std::runtime_error);
    EXPECT_EQ(pf.stats().starts, 0u);   // a refused call starts nothing
}

TEST(NgramRowPrefetch, RowThatCrossesAPageIsReadAtBothEnds) {
    // 72-byte rows do not align to 16 KB pages: some straddle one. Reading must not fault outside the mapping.
    const int64_t n = (16384 * 4) / 72;
    MappedTable table(n, 72);
    NgramRowPrefetch pf(table.addr, 72, n, 2, /*warm_ns_per_row=*/0.0);
    std::vector<int32_t> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    pf.start(rows.data(), rows.size());
    EXPECT_EQ(pf.stats().rows_touched, static_cast<uint64_t>(n));
}

TEST(NgramRowPrefetch, ManyStartsBackToBack) {
    MappedTable table(2000, 72);
    NgramRowPrefetch pf(table.addr, 72, 2000, 4, /*warm_ns_per_row=*/0.0);
    uint64_t expect = 0;
    for (int k = 0; k < 200; ++k) {
        std::vector<int32_t> rows(50 + k % 7);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<int32_t>((k * 131 + i * 17) % 2000);
        pf.start(rows.data(), rows.size());
        expect += rows.size();
    }
    EXPECT_EQ(pf.stats().rows_touched, expect);
}

TEST(NgramRowPrefetch, ParametersAreChecked) {
    MappedTable table(10, 72);
    EXPECT_THROW(NgramRowPrefetch(nullptr, 72, 10, 1), std::runtime_error);
    EXPECT_THROW(NgramRowPrefetch(table.addr, 0, 10, 1), std::runtime_error);
    EXPECT_THROW(NgramRowPrefetch(table.addr, 72, 0, 1), std::runtime_error);
    EXPECT_THROW(NgramRowPrefetch(table.addr, 72, 10, 0), std::runtime_error);
}

// A table whose touches are all cheap counts as warm: after kWarmStreak jobs the next kWarmSkip offers are skipped,
// then one job runs as a probe.
TEST(NgramRowPrefetch, WarmTableStandsDownAndProbes) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/1e12);   // every job is warm
    auto offer = [&](int k) {
        std::vector<int32_t> rows(40);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<int32_t>((k * 97 + i * 13) % 5000);
        pf.start(rows.data(), rows.size());
        pf.wait();
    };
    const int total = NgramRowPrefetch::kWarmStreak + NgramRowPrefetch::kWarmSkip + 1;
    for (int k = 0; k < total; ++k) offer(k);
    const auto s = pf.stats();
    EXPECT_EQ(s.starts, static_cast<uint64_t>(NgramRowPrefetch::kWarmStreak + 1));   // two warm jobs, then the probe
    EXPECT_EQ(s.skipped_warm, static_cast<uint64_t>(NgramRowPrefetch::kWarmSkip));
    EXPECT_EQ(s.rows_touched, 40u * s.starts);
}

// A cold table (every job slower than the bar) never stands down.
TEST(NgramRowPrefetch, ColdTableKeepsPrefetching) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/0.0);   // no job is warm
    for (int k = 0; k < 40; ++k) {
        std::vector<int32_t> rows(40);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<int32_t>((k * 97 + i * 13) % 5000);
        pf.start(rows.data(), rows.size());
    }
    const auto s = pf.stats();
    EXPECT_EQ(s.starts, 40u);
    EXPECT_EQ(s.skipped_warm, 0u);
}

// The repeat of an offer that was itself skipped as warm is still a repeat, not a second skip.
TEST(NgramRowPrefetch, RepeatOfASkippedOfferIsNotCountedTwice) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 2, /*warm_ns_per_row=*/1e12);
    std::vector<int32_t> a(30), b(30);
    for (size_t i = 0; i < 30; ++i) { a[i] = static_cast<int32_t>(i * 7); b[i] = static_cast<int32_t>(i * 7 + 1); }
    for (int k = 0; k < NgramRowPrefetch::kWarmStreak; ++k) { pf.start(k % 2 ? a.data() : b.data(), 30); pf.wait(); }
    const std::vector<int32_t> c = {100, 200, 300};
    pf.start(c.data(), c.size());    // skipped: the table is warm
    pf.start(c.data(), c.size());    // the same offer again: a repeat
    const auto s = pf.stats();
    EXPECT_EQ(s.skipped_warm, 1u);
    EXPECT_EQ(s.skipped, 1u);
}

namespace {
std::vector<int32_t> some_rows(size_t n, int seed) {
    std::vector<int32_t> r(n);
    for (size_t i = 0; i < n; ++i) r[i] = static_cast<int32_t>((seed * 1009 + i * 13) % 5000);
    return r;
}
}  // namespace

// Warm decode steps switch the page-in off for more decode steps, never for a prompt chunk (the bug of 2026-12-24).
TEST(NgramRowPrefetch, WarmDecodeStepsDoNotStandAPromptChunkDown) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/1e12);   // every job is warm
    for (int k = 0; k < NgramRowPrefetch::kWarmStreak; ++k) { const auto r = some_rows(80, k); pf.start(r.data(), r.size()); pf.wait(); }
    const auto small = some_rows(80, 7);
    pf.start(small.data(), small.size());
    EXPECT_EQ(pf.stats().skipped_warm, 1u);
    const auto edge = some_rows(NgramRowPrefetch::kSmallJobRows, 8), chunk = some_rows(NgramRowPrefetch::kSmallJobRows + 1, 9);
    pf.start(edge.data(), edge.size());       // the largest small job: stands down
    EXPECT_EQ(pf.stats().skipped_warm, 2u);
    pf.start(chunk.data(), chunk.size());     // one row more: runs
    const auto s = pf.stats();
    EXPECT_EQ(s.skipped_warm, 2u);
    EXPECT_EQ(s.starts, static_cast<uint64_t>(NgramRowPrefetch::kWarmStreak + 1));
}

// The chunk loop's order: own rows, the next chunk's rows behind them, then the next step offers those rows itself.
TEST(NgramRowPrefetch, RowsReadAheadRunOnceBehindTheRunningJob) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/0.0);
    const auto a = some_rows(3000, 1), b = some_rows(3000, 2), c = some_rows(500, 3);
    pf.start(a.data(), a.size());
    pf.start_ahead(b.data(), b.size());
    pf.start(a.data(), a.size());             // set_input repeats chunk a: known, although b was offered since
    pf.wait();
    EXPECT_EQ(pf.stats().skipped, 1u);
    pf.start(b.data(), b.size());             // chunk b's own offer: already read
    pf.start_ahead(c.data(), c.size());
    pf.start(b.data(), b.size());             // and its set_input
    const auto s = pf.stats();
    EXPECT_EQ(s.starts, 1u);
    EXPECT_EQ(s.ahead, 2u);
    EXPECT_EQ(s.skipped, 3u);
    EXPECT_EQ(s.skipped_busy, 0u);
    EXPECT_EQ(s.rows_touched, a.size() + b.size() + c.size());
}

// Rows read ahead never stand down, and with nothing running they start at once.
TEST(NgramRowPrefetch, RowsReadAheadIgnoreTheWarmRule) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 2, /*warm_ns_per_row=*/1e12);
    for (int k = 0; k < 5; ++k) { const auto r = some_rows(40, k); pf.start_ahead(r.data(), r.size()); pf.wait(); }
    const auto s = pf.stats();
    EXPECT_EQ(s.ahead, 5u);
    EXPECT_EQ(s.starts, 0u);
    EXPECT_EQ(s.rows_touched, 200u);
}

// A step that comes while rows read ahead are being touched is skipped and counted, never made to wait; one that
// comes after them runs.
TEST(NgramRowPrefetch, AnotherStepNeverWaitsForRowsReadAhead) {
    MappedTable table(5000, 72);
    NgramRowPrefetch pf(table.addr, 72, 5000, 4, /*warm_ns_per_row=*/0.0);
    uint64_t touched = 0;
    for (int k = 0; k < 200; ++k) {
        const auto ahead = some_rows(4000, k), step = some_rows(64, 1000 + k);
        const auto before = pf.stats();
        pf.start_ahead(ahead.data(), ahead.size());
        pf.start(step.data(), step.size());
        const auto after = pf.stats();
        EXPECT_EQ(after.ahead, before.ahead + 1);
        EXPECT_EQ((after.starts - before.starts) + (after.skipped_busy - before.skipped_busy), 1u);
        touched += ahead.size() + (after.starts - before.starts) * step.size();
    }
    EXPECT_EQ(pf.stats().rows_touched, touched);
}

TEST(NgramRowPrefetch, RowsReadAheadOutsideTheTableAreRefused) {
    MappedTable table(100, 72);
    NgramRowPrefetch pf(table.addr, 72, 100, 2);
    const int32_t high[1] = {100};
    EXPECT_THROW(pf.start_ahead(high, 1), std::runtime_error);
    EXPECT_EQ(pf.stats().ahead, 0u);
}

// Destruction with a job still queued: joins, never hangs.
TEST(NgramRowPrefetch, DestructionWithRowsStillQueued) {
    MappedTable table(5000, 72);
    for (int k = 0; k < 50; ++k) {
        NgramRowPrefetch pf(table.addr, 72, 5000, 3, /*warm_ns_per_row=*/0.0);
        const auto a = some_rows(4000, k), b = some_rows(4000, k + 1);
        pf.start(a.data(), a.size());
        pf.start_ahead(b.data(), b.size());
    }
}
