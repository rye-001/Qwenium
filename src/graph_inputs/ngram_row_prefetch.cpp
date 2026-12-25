#include "ngram_row_prefetch.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>

namespace {
// FNV-1a over the row ids: tells a repeated offer from a new one without keeping a second copy.
uint64_t fingerprint(const int32_t* rows, size_t n)
{
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint32_t>(rows[i]);
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace

NgramRowPrefetch::NgramRowPrefetch(const void* base, size_t row_bytes, int64_t n_rows, int n_threads,
                                   double warm_ns_per_row)
    : base_(static_cast<const unsigned char*>(base)), row_bytes_(row_bytes), n_rows_(n_rows),
      page_(static_cast<size_t>(getpagesize())), n_workers_(n_threads), warm_ns_per_row_(warm_ns_per_row)
{
    if (!base_) throw std::runtime_error("NgramRowPrefetch: parameter 'base' expected a table address, actual null");
    if (row_bytes_ == 0) throw std::runtime_error("NgramRowPrefetch: parameter 'row_bytes' expected > 0, actual 0");
    if (n_rows_ <= 0) throw std::runtime_error("NgramRowPrefetch: parameter 'n_rows' expected > 0, actual " + std::to_string(n_rows_));
    if (n_threads < 1) throw std::runtime_error("NgramRowPrefetch: parameter 'n_threads' expected >= 1, actual " + std::to_string(n_threads));
    for (int i = 0; i < n_threads; ++i) threads_.emplace_back([this, i] { worker(i); });
}

NgramRowPrefetch::~NgramRowPrefetch()
{
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void NgramRowPrefetch::require_rows(const char* who, const int32_t* rows, size_t n) const
{
    for (size_t i = 0; i < n; ++i)
        if (rows[i] < 0 || rows[i] >= n_rows_)
            throw std::runtime_error(std::string("NgramRowPrefetch::") + who + ": row " + std::to_string(i) +
                                     " expected in [0, " + std::to_string(n_rows_) + "), actual " +
                                     std::to_string(rows[i]));
}

void NgramRowPrefetch::launch(std::vector<int32_t> rows, bool ahead)
{
    rows_ = std::move(rows);
    running_ahead_ = ahead;
    pending_ = n_workers_;
    job_ns_ = 0;
    generation_++;
    (ahead ? stats_.ahead : stats_.starts)++;
    cv_work_.notify_all();
}

void NgramRowPrefetch::start(const int32_t* rows, size_t n)
{
    if (n == 0) return;
    require_rows("start", rows, n);
    const uint64_t h = fingerprint(rows, n);
    std::unique_lock<std::mutex> lock(mu_);
    // A repeat of the last offer is skipped even while its first run is still going: the caller
    // is the only writer of the offer, and the workers only read rows_. So is the chunk read ahead.
    const bool repeat = (n == offered_n_ && h == offered_hash_) || (n == ahead_n_ && h == ahead_hash_);
    offered_n_ = n;
    offered_hash_ = h;
    if (repeat) {
        stats_.skipped++;
        return;
    }
    if (skip_left_ > 0 && n <= kSmallJobRows) {   // a warm table: no touches until the next probe
        skip_left_--;
        stats_.skipped_warm++;
        return;
    }
    if (pending_ > 0 && (running_ahead_ || !queued_.empty())) {   // never wait for another step's rows
        stats_.skipped_busy++;
        return;
    }
    cv_done_.wait(lock, [this] { return pending_ == 0; });
    launch(std::vector<int32_t>(rows, rows + n), /*ahead=*/false);
}

void NgramRowPrefetch::start_ahead(const int32_t* rows, size_t n)
{
    if (n == 0) return;
    require_rows("start_ahead", rows, n);
    const uint64_t h = fingerprint(rows, n);
    std::lock_guard<std::mutex> lock(mu_);
    ahead_n_ = n;
    ahead_hash_ = h;
    if (pending_ > 0) queued_.assign(rows, rows + n);   // the last worker of the running job launches it
    else launch(std::vector<int32_t>(rows, rows + n), /*ahead=*/true);
}

void NgramRowPrefetch::wait()
{
    std::unique_lock<std::mutex> lock(mu_);
    cv_done_.wait(lock, [this] { return pending_ == 0; });
}

NgramRowPrefetch::Stats NgramRowPrefetch::stats()
{
    wait();
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void NgramRowPrefetch::worker(int index)
{
    uint64_t seen = 0;
    const size_t n_workers = static_cast<size_t>(n_workers_);
    for (;;) {
        std::vector<int32_t>* job = nullptr;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_work_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            job = &rows_;   // not modified until pending_ reaches 0
        }
        // Rows are dealt round-robin so that a sorted-by-position list still spreads over the workers.
        uint64_t touched = 0;
        unsigned char sink = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = static_cast<size_t>(index); i < job->size(); i += n_workers) {
            const size_t first = static_cast<size_t>((*job)[i]) * row_bytes_;
            const size_t last  = first + row_bytes_ - 1;
            sink ^= *static_cast<const volatile unsigned char*>(base_ + first);
            if (last / page_ != first / page_) sink ^= *static_cast<const volatile unsigned char*>(base_ + last);
            touched++;
        }
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        (void)sink;
        {
            std::lock_guard<std::mutex> lock(mu_);
            stats_.rows_touched += touched;
            job_ns_ += ns;
            if (--pending_ == 0) {
                // Mean touch time per row over the whole job: resident pages cost ~1.5 us, a read from the SSD ~100 us.
                const bool warm = static_cast<double>(job_ns_) < warm_ns_per_row_ * static_cast<double>(job->size());
                warm_streak_ = warm ? warm_streak_ + 1 : 0;
                skip_left_ = warm_streak_ >= kWarmStreak ? kWarmSkip : 0;
                if (queued_.empty()) {
                    cv_done_.notify_all();
                } else {
                    std::vector<int32_t> next;
                    next.swap(queued_);
                    launch(std::move(next), /*ahead=*/true);
                }
            }
        }
    }
}
