// ------------------------------------------------------------------------------
// ModelSingleton.hpp
// Heavy AI models are expensive to initialize. This template keeps at most one
// instance of a model per configuration key so repeated create/load calls reuse
// the same native object.
// ------------------------------------------------------------------------------
#pragma once

#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace margelo::nitro::onnx::speech {

/**
 * Thread-safe cache for heavy model instances.
 * The cache key must cover every config field that changes model identity
 * (paths, provider, thread count, language, ...), otherwise a later load with
 * different options would incorrectly reuse the first instance.
 * @tparam T The native model type (e.g. SherpaOnnxOfflineRecognizer).
 */
template <typename T>
class ModelSingleton final {
 public:
  using Factory = std::function<std::shared_ptr<T>(const std::string& key)>;

  /**
   * Return a cached instance or create one using factory.
   *
   * The factory runs outside the cache lock: loading a model takes seconds, and
   * holding the mutex would serialize unrelated keys (a punctuation model
   * waiting behind an ASR model) for no reason. Concurrent callers for the same
   * key wait on one creation instead of starting a second load, and a failed
   * load propagates its exception to every waiter rather than being retried N
   * times.
   */
  std::shared_ptr<T> getOrCreate(const std::string& key, const Factory& factory) {
    std::shared_ptr<std::shared_future<std::shared_ptr<T>>> pending;
    std::shared_ptr<std::promise<std::shared_ptr<T>>> promise;
    bool reentrant = false;
    const std::thread::id self = std::this_thread::get_id();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pruneExpiredLocked();
      auto it = instances_.find(key);
      if (it != instances_.end()) {
        if (auto alive = it->second.lock()) {
          return alive;
        }
      }
      auto creating = creating_.find(key);
      if (creating != creating_.end()) {
        pending = creating->second;
        // A factory that asks for its own key would wait on the promise only it
        // can settle: the load thread would block on itself forever. Let it
        // build a private instance instead and leave the cache entry to the
        // outer call.
        auto owner = owners_.find(key);
        reentrant = owner != owners_.end() && owner->second == self;
      } else {
        promise = std::make_shared<std::promise<std::shared_ptr<T>>>();
        pending = std::make_shared<std::shared_future<std::shared_ptr<T>>>(
            promise->get_future().share());
        creating_.emplace(key, pending);
        creatingPromises_.emplace(key, promise);
        owners_[key] = self;
      }
    }

    if (reentrant) {
      return factory(key);
    }

    // Someone else is already loading this key: wait rather than load a second
    // copy of a model that can be hundreds of megabytes.
    if (promise == nullptr) {
      return pending->get();
    }

    std::shared_ptr<T> created;
    try {
      created = factory(key);
    } catch (...) {
      finishCreation(key, nullptr, std::current_exception());
      throw;
    }
    finishCreation(key, created, nullptr);
    return created;
  }

  /** Invalidate all cached instances. In-flight creations still complete. */
  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    instances_.clear();
  }

 private:
  using Pending = std::shared_ptr<std::shared_future<std::shared_ptr<T>>>;

  void finishCreation(const std::string& key, const std::shared_ptr<T>& instance,
                      std::exception_ptr failure) {
    std::shared_ptr<std::promise<std::shared_ptr<T>>> promise;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (instance != nullptr) instances_[key] = instance;
      auto it = creatingPromises_.find(key);
      if (it != creatingPromises_.end()) {
        promise = it->second;
        creatingPromises_.erase(it);
      }
      creating_.erase(key);
      owners_.erase(key);
    }
    // Settle outside the lock: a waiter may wake up and call back into the cache.
    if (promise != nullptr) {
      if (failure != nullptr) {
        promise->set_exception(failure);
      } else {
        promise->set_value(instance);
      }
    }
  }

  void pruneExpiredLocked() {
    for (auto it = instances_.begin(); it != instances_.end();) {
      if (it->second.expired()) {
        it = instances_.erase(it);
      } else {
        ++it;
      }
    }
  }

  std::mutex mutex_;
  std::unordered_map<std::string, std::weak_ptr<T>> instances_;
  // One creation in flight per key: readers wait on the shared future, the
  // creator settles it. The promise is kept in its own map so it outlives the
  // lock and can still be settled after a factory failure.
  std::unordered_map<std::string, Pending> creating_;
  std::unordered_map<std::string, std::shared_ptr<std::promise<std::shared_ptr<T>>>>
      creatingPromises_;
  /** The thread running the factory for a key, to detect a re-entrant request. */
  std::unordered_map<std::string, std::thread::id> owners_;
};

}  // namespace margelo::nitro::onnx::speech
