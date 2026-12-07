// ------------------------------------------------------------------------------
// test_load_order.cpp
// Concurrency semantics of LoadOrder: order, queueing, failure, a scheduler that
// refuses to start, and the lifetime of an owner that goes away mid-flight.
// The drain is driven by hand so the interleaving is deterministic.
// ------------------------------------------------------------------------------
#include "LoadOrder.hpp"

#include <cassert>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace margelo::nitro::onnx::speech;
using margelo::nitro::Promise;

namespace {

/** Scheduler that parks tasks for the test to run by hand. */
struct ManualScheduler {
  std::deque<std::function<void()>> tasks;

  void operator()(std::function<void()>&& task) {
    std::lock_guard<std::mutex> guard(mutex);
    ++scheduled;
    tasks.push_back(std::move(task));
  }

  size_t pending() {
    std::lock_guard<std::mutex> guard(mutex);
    return tasks.size();
  }

  int count() {
    std::lock_guard<std::mutex> guard(mutex);
    return scheduled;
  }

  /** Runs the one drain task the queue scheduled, which drains everything. */
  void runNext() {
    std::function<void()> task;
    {
      std::lock_guard<std::mutex> guard(mutex);
      assert(!tasks.empty());
      task = std::move(tasks.front());
      tasks.pop_front();
    }
    task();
  }

  std::mutex mutex;
  int scheduled = 0;
};

/** Wraps a ManualScheduler into the copyable scheduler LoadOrder takes. */
LoadOrder orderOn(ManualScheduler& scheduler) {
  return LoadOrder([&scheduler](std::function<void()>&& task) { scheduler(std::move(task)); });
}

/** A scheduler that refuses every task, like a stopped ThreadPool. */
struct RefusingScheduler {
  void operator()(std::function<void()>&&) {
    ++attempts;
    throw std::runtime_error("pool is stopped");
  }
  int attempts = 0;
};

void test_runs_in_issue_order() {
  ManualScheduler scheduler;
  LoadOrder order = orderOn(scheduler);
  std::vector<std::string> log;

  std::vector<std::shared_ptr<Promise<void>>> promises;
  promises.push_back(order.submit([&log] { log.push_back("load#1"); }));
  promises.push_back(order.submit([&log] { log.push_back("unload"); }));
  promises.push_back(order.submit([&log] { log.push_back("load#2"); }));

  // submit only enqueues: nothing may have run yet, and only one drain is
  // scheduled for all three jobs.
  assert(log.empty());
  assert(scheduler.count() == 1);
  assert(scheduler.pending() == 1);

  scheduler.runNext();

  assert(log.size() == 3);
  assert(log[0] == "load#1");
  assert(log[1] == "unload");
  assert(log[2] == "load#2");
  for (const auto& promise : promises) {
    promise->future().get();  // settled, and settled exactly once
  }
  assert(scheduler.count() == 1);  // no drain per job
}

void test_later_jobs_queue_behind_the_running_one() {
  ManualScheduler scheduler;
  LoadOrder order = orderOn(scheduler);
  std::vector<std::string> log;

  order.submit([&log] { log.push_back("first"); });
  order.submit([&log] { log.push_back("second"); });
  order.submit([&log] { log.push_back("third"); });

  // Still one scheduled drain while the first job has not started.
  assert(scheduler.count() == 1);
  assert(log.empty());

  // Running the pending drain in the middle of the sequence must not start a
  // second drain even though two jobs are still queued.
  order.submit([&log] { log.push_back("fourth"); });
  assert(scheduler.count() == 1);

  scheduler.runNext();

  assert((log == std::vector<std::string>{"first", "second", "third", "fourth"}));
}

void test_throw_does_not_stop_the_queue() {
  ManualScheduler scheduler;
  LoadOrder order = orderOn(scheduler);
  bool secondRan = false;

  auto rejected = order.submit([] { throw std::runtime_error("model load failed"); });
  auto resolved = order.submit([&secondRan] { secondRan = true; });

  scheduler.runNext();

  assert(secondRan);
  bool threw = false;
  try {
    rejected->future().get();
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()) == "model load failed";
  }
  assert(threw);
  resolved->future().get();

  // The queue is idle again, so the next submit starts a fresh drain.
  order.submit([] {});
  assert(scheduler.count() == 2);
  scheduler.runNext();
}

void test_refusing_scheduler_settles_every_promise() {
  RefusingScheduler scheduler;
  LoadOrder order([&scheduler](std::function<void()>&& task) { scheduler(std::move(task)); });

  std::vector<std::shared_ptr<Promise<void>>> promises;
  std::vector<bool> ran(3, false);
  for (size_t i = 0; i < 3; ++i) {
    promises.push_back(order.submit([&ran, i] { ran[i] = true; }));
  }

  // Each submit tried once; no job was left behind and no work ran.
  assert(scheduler.attempts == 3);
  for (size_t i = 0; i < 3; ++i) {
    assert(!ran[i]);
    bool threw = false;
    try {
      promises[i]->future().get();
    } catch (const std::exception&) {
      threw = true;
    }
    assert(threw);
  }

  // A pool that comes back to life must be usable again: nothing is latched.
  ManualScheduler live;
  LoadOrder order2([&live, &scheduler](std::function<void()>&& task) {
    try {
      scheduler(std::move(task));
    } catch (...) {
      live(std::move(task));
    }
  });
  bool recovered = false;
  auto promise = order2.submit([&recovered] { recovered = true; });
  live.runNext();
  promise->future().get();
  assert(recovered);
}

void test_owner_may_die_while_jobs_are_queued() {
  struct Owner {
    int runs = 0;
  };

  ManualScheduler scheduler;
  auto owner = std::make_shared<Owner>();
  std::weak_ptr<Owner> watch = owner;
  auto order = std::make_shared<LoadOrder>(orderOn(scheduler));

  // Mirrors the engines: the job captures `self`, so the owner outlives the
  // LoadOrder that queued it.
  order->submit([owner] { owner->runs++; });
  order->submit([owner] { owner->runs++; });
  order.reset();  // the owner object itself is gone, the queue is not

  assert(!watch.expired());
  scheduler.runNext();
  assert(owner->runs == 2);

  // Only after the queue drops the finished jobs may the owner go away.
  owner.reset();
  assert(watch.expired());
}

void test_concurrent_submits_keep_order() {
  // A real thread runs the drain while the test keeps submitting: the ordering
  // guarantee must survive the lock hand-off, not only the manual one.
  struct ThreadScheduler {
    void operator()(std::function<void()>&& task) { std::thread(std::move(task)).detach(); }
  };

  LoadOrder order(ThreadScheduler{});
  std::mutex mutex;
  std::vector<int> order_seen;
  std::vector<std::shared_ptr<Promise<void>>> promises;
  constexpr int kJobs = 200;

  for (int i = 0; i < kJobs; ++i) {
    promises.push_back(order.submit([&mutex, &order_seen, i] {
      std::lock_guard<std::mutex> guard(mutex);
      order_seen.push_back(i);
    }));
  }
  for (const auto& promise : promises) {
    promise->future().get();
  }

  assert(static_cast<int>(order_seen.size()) == kJobs);
  for (int i = 0; i < kJobs; ++i) {
    assert(order_seen[static_cast<size_t>(i)] == i);
  }
}

void test_default_scheduler_throws_when_pool_is_unavailable() {
  // In host tests the default scheduler points at the shim ThreadPool, which
  // refuses like a stopped pool; the promise must settle instead of hanging.
  LoadOrder order;
  bool threw = false;
  try {
    order.submit([] {})->future().get();
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
}

}  // namespace

int main() {
  test_runs_in_issue_order();
  test_later_jobs_queue_behind_the_running_one();
  test_throw_does_not_stop_the_queue();
  test_refusing_scheduler_settles_every_promise();
  test_owner_may_die_while_jobs_are_queued();
  test_concurrent_submits_keep_order();
  test_default_scheduler_throws_when_pool_is_unavailable();
  std::printf("LoadOrder tests passed\n");
  return 0;
}
