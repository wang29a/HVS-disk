#pragma once

#include "direct_aio.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace hvs_update::concurrent {

  // Fixed thread pool that registers and deregisters a per-thread libaio
  // context for each worker and optionally pins workers to specified CPUs.
  class FixedThreadPool {
   public:
    explicit FixedThreadPool(unsigned thread_count, const std::vector<int> &cpu_affinity = {},
                             unsigned aio_events = 256)
        : stop_(false) {
      if (thread_count == 0)
        throw std::invalid_argument("FixedThreadPool requires at least one thread");
      workers_.reserve(thread_count);
      struct InitState {
        std::mutex mutex;
        std::condition_variable cv;
        unsigned ready = 0;
        std::exception_ptr error;
      };
      auto init = std::make_shared<InitState>();

      for (unsigned i = 0; i < thread_count; ++i) {
        const int pinned_cpu = i < cpu_affinity.size() ? cpu_affinity[i] : -1;
        workers_.emplace_back([this, i, pinned_cpu, aio_events, init] {
          try {
#ifdef __linux__
            if (pinned_cpu >= 0) {
              cpu_set_t set;
              CPU_ZERO(&set);
              CPU_SET(pinned_cpu, &set);
              (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
#else
            (void) pinned_cpu;
#endif
            AioContextGuard aio_guard(aio_events);
            {
              std::lock_guard<std::mutex> lock(init->mutex);
              ++init->ready;
              init->cv.notify_all();
            }
            worker_loop(i);
          } catch (...) {
            std::lock_guard<std::mutex> lock(init->mutex);
            if (!init->error)
              init->error = std::current_exception();
            ++init->ready;
            init->cv.notify_all();
          }
        });
      }

      {
        std::unique_lock<std::mutex> lock(init->mutex);
        init->cv.wait(lock, [&] { return init->ready == thread_count; });
      }
      if (init->error) {
        shutdown();
        std::rethrow_exception(init->error);
      }
    }

    ~FixedThreadPool() {
      shutdown();
    }

    FixedThreadPool(const FixedThreadPool &) = delete;
    FixedThreadPool &operator=(const FixedThreadPool &) = delete;

    unsigned size() const noexcept {
      return static_cast<unsigned>(workers_.size());
    }

    template<typename Fn>
    auto submit(Fn &&fn) -> std::future<std::invoke_result_t<Fn, unsigned>> {
      using Result = std::invoke_result_t<Fn, unsigned>;
      auto task = std::make_shared<std::packaged_task<Result(unsigned)>>(std::forward<Fn>(fn));
      auto future = task->get_future();
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_)
          throw std::runtime_error("cannot submit to stopped FixedThreadPool");
        tasks_.emplace([task = std::move(task)](unsigned worker_id) { (*task)(worker_id); });
      }
      cv_.notify_one();
      return future;
    }

    void shutdown() {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_)
          return;
        stop_ = true;
      }
      cv_.notify_all();
      for (auto &worker : workers_)
        if (worker.joinable())
          worker.join();
    }

   private:
    void worker_loop(unsigned worker_id) {
      for (;;) {
        std::function<void(unsigned)> task;
        {
          std::unique_lock<std::mutex> lock(queue_mutex_);
          cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
          if (stop_ && tasks_.empty())
            return;
          task = std::move(tasks_.front());
          tasks_.pop();
        }
        task(worker_id);
      }
    }

    std::vector<std::thread> workers_;
    std::queue<std::function<void(unsigned)>> tasks_;
    std::mutex queue_mutex_;
    std::condition_variable cv_;
    bool stop_;
  };

}  // namespace hvs_update::concurrent
