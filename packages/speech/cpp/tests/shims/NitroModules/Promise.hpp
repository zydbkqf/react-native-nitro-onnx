// ------------------------------------------------------------------------------
// shims/NitroModules/Promise.hpp
// Host-test stand-in for NitroModules/Promise.hpp. The real header carries a
// jsi::Runtime and cannot link outside an app, but LoadOrder only needs a void
// promise that settles once. Include order puts this directory first, so
// `#include <NitroModules/Promise.hpp>` picks it up in tests only.
// ------------------------------------------------------------------------------
#pragma once

#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

namespace margelo::nitro {

template <typename TResult>
class Promise {
 public:
  static std::shared_ptr<Promise<TResult>> create() {
    return std::make_shared<Promise<TResult>>();
  }

  void resolve(TResult&& value) {
    markSettled();
    _state.set_value(std::move(value));
  }

  void resolve(const TResult& value) {
    markSettled();
    _state.set_value(value);
  }

  void reject(const std::exception_ptr& error) {
    if (error == nullptr) {
      throw std::runtime_error("Cannot reject Promise with a null exception_ptr!");
    }
    markSettled();
    _state.set_exception(error);
  }

  /** Test-only: block until the promise settles, like a JS await would. */
  std::future<TResult> future() { return _state.get_future(); }

 private:
  // The real promise overwrites its state silently in release builds; tests
  // want a second settle to fail loudly instead of hiding a bug.
  void markSettled() {
    if (_settled) {
      throw std::runtime_error("Promise is already settled");
    }
    _settled = true;
  }

  std::promise<TResult> _state;
  bool _settled = false;
};

template <>
class Promise<void> {
 public:
  static std::shared_ptr<Promise<void>> create() { return std::make_shared<Promise<void>>(); }

  void resolve() {
    markSettled();
    _state.set_value();
  }

  void reject(const std::exception_ptr& error) {
    if (error == nullptr) {
      throw std::runtime_error("Cannot reject Promise with a null exception_ptr!");
    }
    markSettled();
    _state.set_exception(error);
  }

  std::future<void> future() { return _state.get_future(); }

 private:
  void markSettled() {
    if (_settled) {
      throw std::runtime_error("Promise is already settled");
    }
    _settled = true;
  }

  std::promise<void> _state;
  bool _settled = false;
};

/**
 * The production pool is not available in host tests: LoadOrder's default
 * scheduler throws, which is exactly the "pool refused the drain" case the
 * tests need to be able to construct. Tests that want work to run inject a
 * scheduler of their own.
 */
class ThreadPool final {
 public:
  static ThreadPool& shared() {
    static ThreadPool pool;
    return pool;
  }

  void run(std::function<void()>&&) {
    throw std::runtime_error("ThreadPool is not available in host tests");
  }
};

}  // namespace margelo::nitro
