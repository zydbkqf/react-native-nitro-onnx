#include "nitro_onnx/core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace nitro_onnx::core {
namespace {

constexpr auto kIdleTimeout = std::chrono::seconds(5);

// Per-thread nesting depth. A nested parallelFor runs serially: the inner loop
// would otherwise queue work behind the loop that is already waiting on the
// pool, which deadlocks as soon as every worker is inside a nested call.
thread_local std::int32_t tlsDepth = 0;

struct Batch {
  const std::function<void(std::size_t)>* fn = nullptr;
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t grain = 1;
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex errorMutex;
};

class Pool {
public:
  static Pool& shared() {
    // Intentionally leaked: workers may still be running while static
    // destructors execute, and a torn-down pool would be worse than a leak of
    // one mutex and a handful of joined threads.
    static Pool* instance = new Pool();
    return *instance;
  }

  std::size_t workerCount() {
    std::unique_lock<std::mutex> lock(mutex_);
    ensureWorkers();
    return liveWorkers_;
  }

  void run(std::size_t begin, std::size_t end, std::size_t grain,
           const std::function<void(std::size_t)>& fn) {
    if (begin >= end) {
      return;
    }

    std::unique_lock<std::mutex> lock(mutex_);
    ensureWorkers();
    if (liveWorkers_ == 0 || end - begin <= 1) {
      lock.unlock();
      runSerial(fn, begin, end);
      return;
    }

    Batch batch;
    batch.fn = &fn;
    batch.begin = begin;
    batch.end = end;
    batch.grain = grain == 0 ? 1 : grain;

    batch_ = &batch;
    acknowledged_ = 0;
    expected_ = liveWorkers_;
    busy_ = 0;
    ++generation_;
    lock.unlock();

    wake_.notify_all();

    // The calling thread takes a share as well; a single-core host or a very
    // small loop then finishes without waiting for anybody.
    runBatch(batch);

    lock.lock();
    finished_.wait(lock, [&] { return acknowledged_ == expected_ && busy_ == 0; });
    batch_ = nullptr;

    std::exception_ptr error = batch.error;
    if (error != nullptr) {
      std::rethrow_exception(error);
    }
  }

private:
  Pool() = default;

  void ensureWorkers() {
    const std::size_t hardware = std::thread::hardware_concurrency();
    const std::size_t desired = hardware > 1 ? hardware - 1 : 0;
    if (desired == 0) {
      return;
    }
    if (liveWorkers_ >= desired) {
      return;
    }
    while (liveWorkers_ < desired) {
      ++liveWorkers_;
      workers_.emplace_back([this, generation = generation_] { workerLoop(generation); });
      workers_.back().detach();
    }
  }

  void workerLoop(std::uint64_t seen) {
    for (;;) {
      Batch* batch = nullptr;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait_for(lock, kIdleTimeout, [&] { return seen != generation_ || shutdown_; });
        if (shutdown_) {
          --liveWorkers_;
          return;
        }
        if (seen == generation_) {
          // Timed out while idle. Re-check under the lock: a job may have
          // arrived between the timeout and this acquisition.
          --liveWorkers_;
          return;
        }
        seen = generation_;
        batch = batch_;
        ++acknowledged_;
        ++busy_;
      }

      // Workers must be marked as nested too, otherwise a parallel loop called
      // from inside a task would try to queue onto the pool that is waiting on
      // it and deadlock.
      ++tlsDepth;
      runBatch(*batch);
      --tlsDepth;

      {
        std::unique_lock<std::mutex> lock(mutex_);
        --busy_;
        if (busy_ == 0) {
          finished_.notify_all();
        } else {
          finished_.notify_one();
        }
      }
    }
  }

  static void runBatch(Batch& batch) {
    const std::size_t tasks = (batch.end - batch.begin + batch.grain - 1) / batch.grain;
    while (!batch.failed.load(std::memory_order_relaxed)) {
      const std::size_t task = batch.next.fetch_add(1, std::memory_order_relaxed);
      if (task >= tasks) {
        return;
      }
      const std::size_t first = batch.begin + task * batch.grain;
      const std::size_t last = std::min(batch.end, first + batch.grain);
      try {
        for (std::size_t i = first; i < last; ++i) {
          (*batch.fn)(i);
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> guard(batch.errorMutex);
          if (batch.error == nullptr) {
            batch.error = std::current_exception();
          }
        }
        batch.failed.store(true, std::memory_order_relaxed);
        return;
      }
    }
  }

  static void runSerial(const std::function<void(std::size_t)>& fn, std::size_t begin,
                        std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      fn(i);
    }
  }

  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable finished_;
  std::vector<std::thread> workers_;
  Batch* batch_ = nullptr;
  std::uint64_t generation_ = 0;
  std::size_t liveWorkers_ = 0;
  std::size_t acknowledged_ = 0;
  std::size_t expected_ = 0;
  std::size_t busy_ = 0;
  bool shutdown_ = false;
};

class DepthGuard {
public:
  DepthGuard() { ++tlsDepth; }
  ~DepthGuard() { --tlsDepth; }
};

}  // namespace

std::size_t parallelWorkerCount() { return Pool::shared().workerCount(); }

void parallelFor(std::size_t n, const std::function<void(std::size_t)>& fn) {
  if (n == 0) {
    return;
  }
  const std::size_t workers = parallelWorkerCount();
  const std::size_t grain =
      workers == 0 ? n : std::max<std::size_t>(1, (n + workers - 1) / workers);
  parallelFor(0, n, grain, fn);
}

void parallelFor(std::size_t begin, std::size_t end, std::size_t grain,
                 const std::function<void(std::size_t)>& fn) {
  if (begin >= end) {
    return;
  }
  DepthGuard guard;
  if (tlsDepth > 1) {
    for (std::size_t i = begin; i < end; ++i) {
      fn(i);
    }
    return;
  }
  Pool::shared().run(begin, end, grain, fn);
}

}  // namespace nitro_onnx::core
