#include "nitro_onnx/core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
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

// One batch of work. Only one batch is in flight at a time (see the dispatch
// mutex in Pool::run), so a single current_ pointer in the pool is enough; the
// function is still stored by value so a worker that finishes its share after
// the caller has returned has nothing left to read from the caller's stack.
struct Job {
  std::function<void(std::size_t)> fn;
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t grain = 1;
  std::size_t tasks = 0;

  std::atomic<std::size_t> next{0};
  // Number of participants currently inside drain(). Completion is "nobody is
  // running this batch any more", not "all tasks were run": after the first
  // exception the remaining tasks are deliberately abandoned, and a counter
  // based on them would never reach zero.
  std::atomic<std::size_t> active{0};
  std::atomic<bool> failed{false};

  std::mutex mutex;
  std::condition_variable done;
  std::exception_ptr error;  // guarded by mutex
};

class Pool {
public:
  static Pool& shared() {
    static Pool* instance = [] {
      sInstance = new Pool();
      // Join every worker at exit. The pool lives for the whole process, but
      // retired workers still hold joinable thread objects, and tearing them
      // down from atexit is cheaper than leaking them.
      std::atexit([] {
        delete sInstance;
        sInstance = nullptr;
      });
      return sInstance;
    }();
    return *instance;
  }

  void run(std::size_t begin, std::size_t end, std::size_t grain,
           const std::function<void(std::size_t)>& fn) {
    if (begin >= end) {
      return;
    }

    // One external batch owns the pool at a time. Vision and Text both submit
    // here, so serialising batches keeps the process-wide thread and CPU budget
    // under control; the batch itself still runs in parallel on every worker.
    // Nested calls never reach this lock, see parallelFor().
    std::unique_lock<std::mutex> dispatch(dispatchMutex_);

    std::shared_ptr<Job> job;
    bool serial;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      reapLocked();
      ensureWorkersLocked();
      serial = liveWorkers_ == 0 || end - begin <= 1;
      if (!serial) {
        job = std::make_shared<Job>();
        job->fn = fn;
        job->begin = begin;
        job->end = end;
        job->grain = grain == 0 ? 1 : grain;
        job->tasks = (end - begin + job->grain - 1) / job->grain;
        job->active.store(1, std::memory_order_relaxed);
        // Bumping the generation under the pool mutex is what tells idle
        // workers to take exactly one share of this batch and then stop.
        current_ = job;
        ++generation_;
      }
    }

    if (serial) {
      runSerial(fn, begin, end);
      return;
    }

    wake_.notify_all();

    // The calling thread takes a share as well; a single-core host or a very
    // small loop then finishes without waiting for anybody.
    drain(*job);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      current_.reset();
    }
    detach(*job);

    {
      std::unique_lock<std::mutex> lock(job->mutex);
      job->done.wait(lock, [&] {
        return job->active.load(std::memory_order_acquire) == 0;
      });
    }
    std::exception_ptr error = job->error;

    if (error != nullptr) {
      std::rethrow_exception(error);
    }
  }

private:
  Pool() = default;

  ~Pool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      shuttingDown_ = true;
    }
    wake_.notify_all();
    // Join without holding mutex_: a woken worker has to reacquire it to see
    // the shutdown flag, so holding it here would deadlock the join.
    for (auto& worker : workers_) {
      if (worker.thread.joinable()) {
        worker.thread.join();
      }
    }
    workers_.clear();
  }

  struct Worker {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> finished;
  };

  static std::size_t desiredWorkers() {
    const std::size_t hardware = std::thread::hardware_concurrency();
    return hardware > 1 ? hardware - 1 : 0;
  }

  void reapLocked() {
    for (auto it = workers_.begin(); it != workers_.end();) {
      if (it->finished->load(std::memory_order_acquire)) {
        it->thread.join();
        it = workers_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void ensureWorkersLocked() {
    const std::size_t desired = desiredWorkers();
    while (liveWorkers_ < desired) {
      auto finished = std::make_shared<std::atomic<bool>>(false);
      ++liveWorkers_;
      workers_.push_back(Worker{std::thread([this, finished] { workerLoop(*finished); }),
                                std::move(finished)});
    }
  }

  void retireLocked(std::atomic<bool>& finished) {
    finished.store(true, std::memory_order_release);
    --liveWorkers_;
  }

  void workerLoop(std::atomic<bool>& finished) {
    std::size_t seen = 0;
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto ready = [&] {
          return !shuttingDown_ && current_ != nullptr && generation_ != seen;
        };
        wake_.wait_for(lock, kIdleTimeout, ready);
        if (!ready()) {
          retireLocked(finished);
          return;
        }
        // Attach while still holding the pool mutex; the caller clears
        // current_ under the same mutex before it starts waiting, so a worker
        // can never attach to a batch the caller already called finished.
        job = current_;
        seen = generation_;
        job->active.fetch_add(1, std::memory_order_relaxed);
      }

      // Workers must be marked as nested too, otherwise a parallel loop called
      // from inside a task would try to queue onto the pool that is waiting on
      // it and deadlock.
      ++tlsDepth;
      drain(*job);
      --tlsDepth;
      detach(*job);
    }
  }

  static void detach(Job& job) {
    if (job.active.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> guard(job.mutex);
      job.done.notify_all();
    }
  }

  static void drain(Job& job) {
    while (!job.failed.load(std::memory_order_relaxed)) {
      const std::size_t task = job.next.fetch_add(1, std::memory_order_relaxed);
      if (task >= job.tasks) {
        return;
      }
      const std::size_t first = job.begin + task * job.grain;
      const std::size_t last = std::min(job.end, first + job.grain);
      try {
        for (std::size_t i = first; i < last; ++i) {
          job.fn(i);
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> guard(job.mutex);
          if (job.error == nullptr) {
            job.error = std::current_exception();
          }
        }
        job.failed.store(true, std::memory_order_relaxed);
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

  // Held for the whole duration of one batch, so a second caller that arrives
  // while a batch is running waits instead of splitting the pool.
  static inline Pool* sInstance = nullptr;

  std::mutex dispatchMutex_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::shared_ptr<Job> current_;
  std::size_t generation_ = 0;
  std::vector<Worker> workers_;
  std::size_t liveWorkers_ = 0;
  bool shuttingDown_ = false;
};

class DepthGuard {
public:
  DepthGuard() { ++tlsDepth; }
  ~DepthGuard() { --tlsDepth; }
};

}  // namespace

std::size_t parallelWorkerCount() {
  const std::size_t hardware = std::thread::hardware_concurrency();
  return hardware > 1 ? hardware - 1 : 0;
}

void parallelFor(std::size_t n, const std::function<void(std::size_t)>& fn) {
  if (n == 0) {
    return;
  }
  // The calling thread participates, so the useful degree of parallelism is
  // workers + 1.
  const std::size_t participants = parallelWorkerCount() + 1;
  const std::size_t grain = std::max<std::size_t>(1, (n + participants - 1) / participants);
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
