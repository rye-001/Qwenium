#include "read_pool.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace qinf::engine {

int open_uncached(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        throw std::runtime_error("read_pool: file '" + path + "' expected readable, actual open() failed: " +
                                 std::strerror(errno));
#ifdef F_NOCACHE
    if (::fcntl(fd, F_NOCACHE, 1) == -1) {
        const int e = errno;
        ::close(fd);
        throw std::runtime_error("read_pool: file '" + path + "' expected F_NOCACHE set, actual fcntl() failed: " +
                                 std::strerror(e));
    }
#endif
    return fd;
}

ReadPool::ReadPool(int n_threads) {
    if (n_threads < 1)
        throw std::runtime_error("ReadPool: parameter 'n_threads' expected >= 1, actual " + std::to_string(n_threads));
    for (int i = 0; i < n_threads; ++i) threads_.emplace_back([this] { worker(); });
}

ReadPool::~ReadPool() {
    {
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this] { return pending_ == 0; });   // an outstanding batch finishes first
        stop_ = true;
    }
    cv_work_.notify_all();
    for (std::thread& t : threads_) t.join();
}

bool ReadPool::read_one(const ReadJob& job, std::string& error) {
    if (job.src) {
        std::memcpy(job.dest, job.src, job.bytes);
        return true;
    }
    size_t done = 0;
    char* dst = static_cast<char*>(job.dest);
    while (done < job.bytes) {
        const ssize_t n = ::pread(job.fd, dst + done, job.bytes - done, static_cast<off_t>(job.offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            error = std::string("read_pool: file '") + job.what + "' offset " + std::to_string(job.offset) +
                    ": expected " + std::to_string(job.bytes) + " bytes, actual " + std::to_string(done) +
                    " then pread() failed: " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            error = std::string("read_pool: file '") + job.what + "' offset " + std::to_string(job.offset) +
                    ": expected " + std::to_string(job.bytes) + " bytes, actual " + std::to_string(done) +
                    " (end of file; the file is truncated)";
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

void ReadPool::worker() {
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
        cv_work_.wait(lock, [this] { return stop_ || next_ < jobs_.size(); });
        if (stop_) return;
        const ReadJob job = jobs_[next_++];
        const bool skip = failed_;   // after a failure the rest is not worth reading
        lock.unlock();
        std::string err;
        const bool ok = skip ? true : read_one(job, err);
        lock.lock();
        if (!ok && !failed_) {
            failed_ = true;
            error_ = err;
        }
        if (--pending_ == 0) cv_done_.notify_all();
    }
}

void ReadPool::start(std::vector<ReadJob> jobs) {
    if (jobs.empty()) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (outstanding_)
        throw std::runtime_error("ReadPool::start: slot 'batch' expected none outstanding, actual one still running (wait() first)");
    jobs_ = std::move(jobs);
    next_ = 0;
    pending_ = jobs_.size();
    failed_ = false;
    error_.clear();
    outstanding_ = true;
    cv_work_.notify_all();
}

ReadResult ReadPool::wait() {
    ReadResult res;
    std::unique_lock<std::mutex> lock(mu_);
    if (!outstanding_) return res;
    cv_done_.wait(lock, [this] { return pending_ == 0; });
    outstanding_ = false;
    jobs_.clear();
    next_ = 0;
    if (failed_) {
        res.ok = false;
        res.error = error_;
    }
    return res;
}

bool ReadPool::busy() const {
    std::lock_guard<std::mutex> lock(mu_);
    return outstanding_;
}

ReadResult ReadPool::run(const std::vector<ReadJob>& jobs) {
    start(jobs);
    return wait();
}

}  // namespace qinf::engine
