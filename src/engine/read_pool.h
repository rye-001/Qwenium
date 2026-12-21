#pragma once
// read_pool.h — threads that read byte ranges of files into memory, uncached.
//
// Responsibility: run a batch of pread() jobs on a fixed set of threads and
//   say whether every byte arrived. Used by ExpertStore to pull expert weights
//   from the GGUF straight into GPU-visible memory. A job may instead be a
//   memcpy (ReadJob::src), so the store can move bytes between its buffers on
//   the same threads.
// Invariants:
//   - Files are opened with open_uncached(): F_NOCACHE asks the kernel not to
//     keep what it reads. An expert read once is read again only after
//     eviction, so caching it would duplicate what the GPU cache already holds.
//     Measured: expert-sized reads barely leak into the page cache, but LARGE
//     reads at an UNALIGNED file offset do fill it. Those pages are clean and
//     reclaimable (the memory check counts file-backed pages as available), so
//     this is not a leak that can sink the process; whole layers are read
//     page-aligned (the store places them so).
//   - A short read is not an error: pread() is repeated until the job is
//     complete. EOF before the end, or an errno, IS an error and names the
//     job's file offset, the bytes expected and the bytes actually read.
//   - run() returns when every job has finished or failed; it never throws
//     for a failed read (it reports it), so callers can latch the error.
//   - One batch at a time. run() is start() + wait(). start() hands the batch to
//     the threads and returns at once; wait() returns when every job has
//     finished or failed. start() while a batch is outstanding throws (a logic
//     error: the caller must wait() first). The destructor waits for an
//     outstanding batch, so no thread writes into memory that was freed.
// Unit test: tests/unit/test_read_pool.cpp

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace qinf::engine {

struct ReadJob {
    int      fd = -1;
    uint64_t offset = 0;        // file offset of the first byte
    void*    dest = nullptr;
    size_t   bytes = 0;
    const char* what = "";      // file name, for the error message (must outlive the batch)
    const void* src = nullptr;  // non-null: copy `bytes` from here to `dest` (fd/offset unused)
};

struct ReadResult {
    bool        ok = true;
    std::string error;          // first failure: file, offset, expected, actual
};

// Open `path` read-only with F_NOCACHE. Throws (named) when it cannot.
int open_uncached(const std::string& path);

class ReadPool {
public:
    explicit ReadPool(int n_threads = 8);
    ~ReadPool();
    ReadPool(const ReadPool&) = delete;
    ReadPool& operator=(const ReadPool&) = delete;

    int n_threads() const { return static_cast<int>(threads_.size()); }

    // Hand `jobs` to the threads (the pool keeps them) and return. Throws when a
    // batch is already outstanding.
    void start(std::vector<ReadJob> jobs);
    // Block until the outstanding batch is done; the first failure, if any. With
    // nothing outstanding: ok.
    ReadResult wait();
    bool busy() const;

    ReadResult run(const std::vector<ReadJob>& jobs);

private:
    void worker();
    static bool read_one(const ReadJob& job, std::string& error);

    std::vector<std::thread> threads_;
    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<ReadJob> jobs_;
    bool   outstanding_ = false;
    size_t next_ = 0;
    size_t pending_ = 0;
    bool   failed_ = false;
    std::string error_;
    bool   stop_ = false;
};

}  // namespace qinf::engine
