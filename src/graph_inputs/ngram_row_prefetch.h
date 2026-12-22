#pragma once
// ngram_row_prefetch.h — page-in of the n-gram table rows a step is about to gather.
//
// Qwen4's n-gram table is host-mapped: 11.5 GB read in place from the GGUF, so a
// row's first read takes a page fault, and a cold table makes the gather wait on
// the SSD one fault per CPU gather thread (4). The rows of a step are known as
// soon as its tokens are. This pool touches their pages on its own threads, so
// the faults overlap with each other and with the work before the gather.
//
// It only reads. It never copies the table and never changes what a gather
// reads, so results are bit-identical with or without it.
//
// A warm table needs no help, and the touches would only compete with the
// gather threads for cores (measured: -3..-5% prefill on a warm table). So each
// job times its touches: after two jobs whose mean cost per row is below
// `warm_ns_per_row` (rows already in memory) the next kWarmSkip offers are
// skipped, then one job runs as a probe. A cold stretch shows up in the probe,
// and every offer prefetches again until two jobs are warm.
//
// Unit test: tests/unit/test_ngram_row_prefetch.cpp

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

class NgramRowPrefetch {
public:
    static constexpr int kWarmStreak = 2;    // warm jobs in a row before offers are skipped
    static constexpr int kWarmSkip   = 15;   // offers skipped between probes of a warm table

    // base: the table's first byte; row_bytes: the stride of one row; n_rows: rows in the table.
    // The mapping must outlive this object. n_threads >= 1. warm_ns_per_row: a job whose mean touch
    // time per row is below this counts as warm (a resident page costs ~1.5 us, one read from the SSD ~100 us).
    NgramRowPrefetch(const void* base, size_t row_bytes, int64_t n_rows, int n_threads,
                     double warm_ns_per_row = 8000.0);
    ~NgramRowPrefetch();
    NgramRowPrefetch(const NgramRowPrefetch&) = delete;
    NgramRowPrefetch& operator=(const NgramRowPrefetch&) = delete;

    // Starts touching the pages of rows[0..n) on the worker threads and returns.
    // A call with exactly the rows of the one before is skipped at once, even
    // while that one still runs (the step's own set_input repeats what an
    // earlier hook started); any other call waits for the running one first.
    // Throws on a row outside [0, n_rows).
    void start(const int32_t* rows, size_t n);
    // Returns when the last start() has finished.
    void wait();

    struct Stats {
        uint64_t starts = 0;         // calls that ran
        uint64_t skipped = 0;        // calls skipped as a repeat
        uint64_t skipped_warm = 0;   // calls skipped because the table is warm
        uint64_t rows_touched = 0;   // rows the workers have read
    };
    Stats stats();   // waits for the running job first

private:
    void worker(int index);

    const unsigned char*     base_;
    size_t                   row_bytes_;
    int64_t                  n_rows_;
    size_t                   page_;
    int                      n_workers_;    // fixed before the first thread starts
    std::vector<std::thread> threads_;

    std::mutex              mu_;
    std::condition_variable cv_work_, cv_done_;
    std::vector<int32_t>    rows_;         // the running (or last) job
    uint64_t                generation_ = 0;
    int                     pending_ = 0;  // workers still on the running job
    bool                    stop_ = false;
    Stats                   stats_;

    double   warm_ns_per_row_;
    uint64_t offered_hash_ = 0;            // the last offered list (run or skipped), to tell a repeat
    size_t   offered_n_ = 0;
    uint64_t job_ns_ = 0;                  // touch time summed over the workers of the running job
    int      warm_streak_ = 0;
    int      skip_left_ = 0;
};
