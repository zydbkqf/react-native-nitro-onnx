#include "nitro_onnx/core/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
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

// One call to parallelFor. Calls are independent: several threads may run()
// concurrently, and each owns its own Job, so no shared pointer to a batch is
// overwritten. The function is stored by value, which also makes it safe for a
// worker to outlive the caller: a worker that pops a finished job has nothing
// left to read.
struct Job {
  std::function<void(std::size_t)> fn;
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t grain = 1;
  std::size_t tasks = 0;

  std::atomic<std::size_t> next{0};
  // Number of participants currently inside drain(). Completion is "nobody is
  // running this job any more", not "all tasks were run": after the first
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
    // Intentionally leaked: workers may still be running while static
    // destructors execute, and a torn-down pool would be worse than a leak of
    // one queue and a handful of threads.
    static Pool* instance = new Pool();
    return *instance;
  }

  void run(std::size_t begin, std::size_t end, std::size_t grain,
           const std::function<void(std::size_t)>& fn) {
    if (begin >= end) {
      return;
    }

    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      reapLocked();
      ensureWorkersLocked();
      if (liveWorkers_ == 0 || end - begin <= 1) {
        lock.unlock();
        runSerial(fn, begin, end);
        return;
      }

      job = std::make_shared<Job>();
      job->fn = fn;
      job->begin = begin;
      job->end = end;
      job->grain = grain == 0 ? 1 : grain;
      job->tasks = (end - begin + job->grain - 1) / job->grain;
      // Attach under the pool mutex so that a worker can never attach after the
      // caller has decided the job is finished.
      job->active.store(1, std::memory_order_relaxed);
      jobs_.push_back(job);
    }
    wake_.notify_all();

    // The calling thread takes a share as well; a single-core host or a very
    // small loop then finishes without waiting for anybody.
    drain(*job);
    detach(*job);

    {
      // The job may still be queued if no worker ever picked it up. Removing it
      // under the pool mutex, together with the attach rule above, is what
      // makes it impossible for a late worker to start work after this call has
      // finished.
      std::lock_guard<std::mutex> lock(mutex_);
      jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(),
                                 [&](const std::shared_ptr<Job>& candidate) {
                                   return candidate == job;
                                 }),
                  jobs_.end());
    }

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
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        wake_.wait_for(lock, kIdleTimeout, [&] { return !jobs_.empty(); });
        if (jobs_.empty()) {
          retireLocked(finished);
          return;
        }
        job = std::move(jobs_.front());
        jobs_.pop_front();
        // Attach while still holding the pool mutex; see run() for why.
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

  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::shared_ptr<Job>> jobs_;
  std::vector<Worker> workers_;
  std::size_t liveWorkers_ = 0;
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
