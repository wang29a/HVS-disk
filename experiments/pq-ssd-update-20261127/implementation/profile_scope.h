#pragma once

#ifdef HVS_CYCLE_SYMBOLS
#define HVS_CYCLE_BOUNDARY [[gnu::noinline]]
#else
#define HVS_CYCLE_BOUNDARY
#endif
#include "update_store.h"
#include <chrono>
namespace hvs_update {
  inline uint64_t profile_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
#ifdef HVS_PROFILE_PHASES
  struct ProfileScope {
    uint64_t *total;
    uint64_t start;
    explicit ProfileScope(uint64_t *counter) : total(counter), start(total ? profile_now() : 0) {
    }
    void stop() {
      if (total)
        *total += profile_now() - start;
      total = nullptr;
    }
    ~ProfileScope() {
      stop();
    }
  };

  struct ProfileFinish {
    IOStats &stats;
    uint64_t start;
    uint64_t &last;
    ~ProfileFinish() {
      auto end = profile_now();
      stats.phase_ns[6] += end - last;
      stats.insert_total_ns += end - start;
    }
  };
#endif
}  // namespace hvs_update
