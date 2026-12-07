// ------------------------------------------------------------------------------
// LoadOrder.hpp
// Runs async load / unload in the order the caller issued them.
// ------------------------------------------------------------------------------
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <unordered_set>
#include <utility>

namespace margelo::nitro::onnx::speech {

/**
 * A load that builds a model takes seconds, and Nitro runs every async call on
 * its thread pool: a load and an unload issued back to back may execute in
 * either order. When the unload goes first it resolves while the load is still
 * building, and the load then installs its engine — the object reports "not
 * loaded" and holds a live engine anyway.
 *
 * Tickets turn call order into execution order. `next()` is called on the
 * caller's thread — JS, so the numbers follow the order the host asked for —
 * and `wait()` holds the work until every earlier ticket has finished. A load
 * can therefore never overtake an unload that was issued before it.
 */
class LoadOrder final {
 public:
  /** Reserves the next turn; call on the caller's thread, before scheduling. */
  std::uint64_t next() {
    std::lock_guard<std::mutex> guard(mutex_);
    return issued_++;
  }

  /** Ends the turn on scope exit, including when the work throws. */
  class Turn {
   public:
    Turn(LoadOrder* order, std::uint64_t ticket) : order_(order), ticket_(ticket) {}
    Turn(Turn&& other) noexcept : order_(other.order_), ticket_(other.ticket_) {
      other.order_ = nullptr;
    }
    Turn(const Turn&) = delete;
    Turn& operator=(const Turn&) = delete;
    ~Turn() {
      if (order_ != nullptr) order_->finish(ticket_);
    }

   private:
    LoadOrder* order_;
    std::uint64_t ticket_;
  };

  /** Blocks until this ticket is the oldest unfinished one. */
  Turn wait(std::uint64_t ticket) {
    std::unique_lock<std::mutex> lock(mutex_);
    turn_.wait(lock, [this, ticket] { return served_ == ticket; });
    return Turn(this, ticket);
  }

  /**
   * Ends a turn that will never run: the work was issued but never reached the
   * pool (a rejection, a throw between `next()` and the schedule). Without this,
   * every later ticket waits for a turn that cannot finish.
   */
  void skip(std::uint64_t ticket) {
    std::lock_guard<std::mutex> guard(mutex_);
    skipped_.insert(ticket);
    advance();
  }

 private:
  void finish(std::uint64_t ticket) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (ticket == served_) {
      ++served_;
    }
    advance();
  }

  /** Moves `served_` past tickets that finished or were skipped, in order. */
  void advance() {
    while (skipped_.find(served_) != skipped_.end()) {
      skipped_.erase(served_);
      ++served_;
    }
    turn_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable turn_;
  /** Handed out, in call order. */
  std::uint64_t issued_ = 0;
  /** The next ticket allowed to run. */
  std::uint64_t served_ = 0;
  /** Tickets whose work will never run; `served_` steps over them. */
  std::unordered_set<std::uint64_t> skipped_;
};

}  // namespace margelo::nitro::onnx::speech
