#pragma once

#include <chrono>
#include <cstdint>

namespace hvs_update::concurrent {

  inline uint64_t steady_now_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  struct LockWaitStats {
    uint64_t epoch_read_wait_ns = 0;
    uint64_t epoch_read_calls = 0;
    uint64_t epoch_write_wait_ns = 0;
    uint64_t epoch_write_calls = 0;
    uint64_t slot_publish_wait_ns = 0;
    uint64_t slot_publish_calls = 0;
    uint64_t deletion_wait_ns = 0;
    uint64_t deletion_calls = 0;
    uint64_t incoming_wait_ns = 0;
    uint64_t incoming_calls = 0;
    uint64_t query_total_ns = 0;
    uint64_t query_count = 0;
    uint64_t page_version_rejects = 0;

    void add(const LockWaitStats &other) noexcept {
      epoch_read_wait_ns += other.epoch_read_wait_ns;
      epoch_read_calls += other.epoch_read_calls;
      epoch_write_wait_ns += other.epoch_write_wait_ns;
      epoch_write_calls += other.epoch_write_calls;
      slot_publish_wait_ns += other.slot_publish_wait_ns;
      slot_publish_calls += other.slot_publish_calls;
      deletion_wait_ns += other.deletion_wait_ns;
      deletion_calls += other.deletion_calls;
      incoming_wait_ns += other.incoming_wait_ns;
      incoming_calls += other.incoming_calls;
      query_total_ns += other.query_total_ns;
      query_count += other.query_count;
      page_version_rejects += other.page_version_rejects;
    }
  };

  inline LockWaitStats *&tls_lock_stats() noexcept {
    static thread_local LockWaitStats *sink = nullptr;
    return sink;
  }

  class LockStatsScope {
   public:
    explicit LockStatsScope(LockWaitStats *sink) noexcept : previous_(tls_lock_stats()) {
      tls_lock_stats() = sink;
    }
    ~LockStatsScope() noexcept {
      tls_lock_stats() = previous_;
    }
    LockStatsScope(const LockStatsScope &) = delete;
    LockStatsScope &operator=(const LockStatsScope &) = delete;

   private:
    LockWaitStats *previous_;
  };

}  // namespace hvs_update::concurrent
