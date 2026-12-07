// ------------------------------------------------------------------------------
// LoadOrder.hpp
// Runs async load / unload in the order the caller issued them.
// ------------------------------------------------------------------------------
#pragma once

#include <NitroModules/Promise.hpp>

#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

namespace margelo::nitro::onnx::speech {

/**
 * A load that builds a model takes seconds, and Nitro runs every async call on
 * its thread pool: a load and an unload issued back to back may execute in
 * either order. When the unload goes first it resolves while the load is still
 * building, and the load then installs its engine — the object reports "not
 * loaded" and holds a live engine anyway.
 *
 * A serial queue turns call order into execution order. `submit()` runs on the
 * caller's thread — JS, so jobs follow the order the host asked for — and only
 * enqueues; one pool worker then drains the queue, so the jobs run one after
 * another. Ordering must not park a worker per waiting call: with four workers
 * that happens to start tickets 1..4 first, all four block on ticket 0, which
 * still sits in the queue, and nothing can ever run.
 *
 * The queue lives in shared state rather than in this object: a drain that was
 * already scheduled must not touch a LoadOrder whose owner is gone. The jobs
 * keep their owner alive through their own captures.
 */
class LoadOrder final {
 public:
  /**
   * Hands a task to whatever runs it: the Nitro pool in production, a fake in
   * tests. It may throw — the pool stops at process teardown and refuses new
   * tasks, and starting a worker thread can fail — which is why `submit` treats
   * a throwing scheduler as "these jobs will never run" instead of assuming the
   * drain started.
   */
  using Scheduler = std::function<void(std::function<void()>&&)>;

  LoadOrder() : schedule_([](std::function<void()>&& task) { ThreadPool::shared().run(std::move(task)); }) {}

  explicit LoadOrder(Scheduler schedule) : schedule_(std::move(schedule)) {}

  /**
   * Queues `work` behind everything submitted before it. The returned promise
   * settles when the work has finished, on whichever thread is draining.
   */
  std::shared_ptr<Promise<void>> submit(std::function<void()> work) {
    auto promise = Promise<void>::create();
    bool startDrain = false;
    {
      std::lock_guard<std::mutex> guard(queue_->mutex);
      queue_->jobs.push_back(Job{std::move(work), promise});
      if (!queue_->draining) {
        queue_->draining = true;
        startDrain = true;
      }
    }
    if (!startDrain) return promise;
    // Off this thread: submit() is called on JS, and a model load must not block
    // it. The drain keeps its worker until the queue empties, which is what
    // makes the jobs serial.
    const auto queue = queue_;
    try {
      schedule_([queue]() { drain(queue); });
    } catch (...) {
      // The pool refused the drain: it is already stopped, or it could not start
      // another thread. Nobody will ever pick these jobs up, so settle them here
      // — leaving `draining` set would park every later submit behind a drain
      // that never runs, and the caller would wait on a promise forever.
      fail(queue, std::current_exception());
    }
    return promise;
  }

 private:
  struct Job {
    std::function<void()> work;
    std::shared_ptr<Promise<void>> promise;
  };

  struct Queue {
    std::mutex mutex;
    std::deque<Job> jobs;
    /** True while a worker owns the queue; later submits must not start one. */
    bool draining = false;
  };

  static void drain(const std::shared_ptr<Queue>& queue) {
    while (true) {
      Job job;
      {
        std::lock_guard<std::mutex> guard(queue->mutex);
        if (queue->jobs.empty()) {
          queue->draining = false;
          return;
        }
        job = std::move(queue->jobs.front());
        queue->jobs.pop_front();
      }
      // Each job settles its own promise and swallows its own exception.
      try {
        job.work();
      } catch (...) {
        job.promise->reject(std::current_exception());
        continue;
      }
      job.promise->resolve();
    }
  }

  /** Rejects every queued job: only reached when no drain could be scheduled. */
  static void fail(const std::shared_ptr<Queue>& queue, std::exception_ptr error) {
    std::deque<Job> pending;
    {
      std::lock_guard<std::mutex> guard(queue->mutex);
      pending.swap(queue->jobs);
      queue->draining = false;
    }
    // Outside the lock: a listener may submit again from its own callback.
    for (const auto& job : pending) {
      job.promise->reject(error);
    }
  }

  std::shared_ptr<Queue> queue_ = std::make_shared<Queue>();
  Scheduler schedule_;
};

}  // namespace margelo::nitro::onnx::speech
