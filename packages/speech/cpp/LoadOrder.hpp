// ------------------------------------------------------------------------------
// LoadOrder.hpp
// Runs async load / unload in the order the caller issued them.
// ------------------------------------------------------------------------------
#pragma once

#include <condition_variable>
#include <cstdint>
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
    explicit Turn(LoadOrder* order) : order_(order) {}
    Turn(Turn&& other) noexcept : order_(other.order_) { other.order_ = nullptr; }
    Turn(const Turn&) = delete;
    Turn& operator=(const Turn&) = delete;
    ~Turn() {
      if (order_ != nullptr) order_->finish();
    }

   private:
    LoadOrder* order_;
  };

  /** Blocks until this ticket is the oldest unfinished one. */
  Turn wait(std::uint64_t ticket) {
    std::unique_lock<std::mutex> lock(mutex_);
    turn_.wait(lock, [this, ticket] { return served_ == ticket; });
    return Turn(this);
  }

 private:
  void finish() {
    std::lock_guard<std::mutex> guard(mutex_);
    ++served_;
    turn_.notify_all();
  }

  std::mutex mutex_;
  std::condition_variable turn_;
  /** Handed out, in call order. */
  std::uint64_t issued_ = 0;
  /** The next ticket allowed to run. */
  std::uint64_t served_ = 0;
};

}  // namespace margelo::nitro::onnx::speech
