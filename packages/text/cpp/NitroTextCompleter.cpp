#include "NitroTextCompleter.hpp"

#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "completion/trie_completer.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::CompleterError;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::TrieCompleter;
using ::nitro::onnx::text::platform::readModelBytes;

std::exception_ptr fail(TextErrorCode code, const std::string& detail) {
  return std::make_exception_ptr(TextException(code, detail));
}

}  // namespace

NitroTextCompleter::NitroTextCompleter() : HybridObject(TAG) {}
NitroTextCompleter::~NitroTextCompleter() = default;

void NitroTextCompleter::assertLoaded() {
  if (state_ == State::Idle) {
    throw TextException(TextErrorCode::NotLoaded, "complete() needs a loaded dictionary");
  }
  if (state_ == State::Loading || state_ == State::Unloading) {
    throw TextException(TextErrorCode::UnloadInFlight, "the dictionary is being (un)loaded");
  }
}

std::shared_ptr<Promise<void>> NitroTextCompleter::load(const CompleterConfig& config) {
  size_t maxCandidates = 10;
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == State::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == State::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    if (config.maxCandidates.has_value()) {
      const double value = config.maxCandidates.value();
      if (!std::isfinite(value) || value < 1 || value != static_cast<double>(static_cast<size_t>(value))) {
        throw TextException(TextErrorCode::ConfigInvalid, "maxCandidates must be a positive integer");
      }
      maxCandidates = static_cast<size_t>(value);
    }
    if (config.contextWindow.has_value()) {
      const double value = config.contextWindow.value();
      if (!std::isfinite(value) || value < 0) {
        throw TextException(TextErrorCode::ConfigInvalid, "contextWindow must be a non-negative number");
      }
    }
    state_ = State::Loading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this()),
                               path = config.dictionary, maxCandidates]() mutable {
    auto trie = std::make_unique<TrieCompleter>();
    try {
      const std::string bytes = ::nitro::onnx::text::platform::readModelBytes(path);
      switch (trie->build(bytes)) {
        case CompleterError::None: break;
        case CompleterError::EmptyDictionary:
          throw TextException(TextErrorCode::ModelLoadFailed, "dictionary holds no usable entries");
        case CompleterError::InvalidLine:
          throw TextException(TextErrorCode::ModelLoadFailed, "dictionary line is not valid UTF-8 or has no word");
      }
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->completer_ = std::move(trie);
    self->maxCandidates_ = maxCandidates;
    self->state_ = State::Loaded;
  });
}

bool NitroTextCompleter::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<CompletionCandidate>>> NitroTextCompleter::complete(
    const std::string& prefix, const std::optional<CompleteOptions>& options) {
  size_t limit = 0;
  {
    std::unique_lock lock(mutex_);
    assertLoaded();
    limit = maxCandidates_;
    if (options.has_value() && options->limit.has_value()) {
      const double value = options->limit.value();
      if (!std::isfinite(value) || value < 1 || value != static_cast<double>(static_cast<size_t>(value))) {
        throw TextException(TextErrorCode::ConfigInvalid, "limit must be a positive integer");
      }
      limit = static_cast<size_t>(value);
    }
  }

  return Promise<std::vector<CompletionCandidate>>::async(
      [self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this()), prefix, limit]() mutable {
        if (::nitro::onnx::text::validateUtf8(prefix) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "prefix is not well-formed UTF-8");
        }

        std::vector<CompletionCandidate> candidates;
        std::unique_lock lock(self->mutex_);
        self->assertLoaded();
        if (self->completer_ == nullptr) {
          return candidates;
        }
        const std::vector<::nitro::onnx::text::CompletionHit> hits = self->completer_->complete(prefix, limit);
        candidates.reserve(hits.size());
        for (const auto& hit : hits) {
          CompletionCandidate candidate;
          candidate.text = hit.text;
          candidate.score = hit.score;
          candidates.push_back(std::move(candidate));
        }
        return candidates;
      });
}

std::shared_ptr<Promise<void>> NitroTextCompleter::unload() {
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Idle) {
      return Promise<void>::async([]() {});
    }
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
    }
    state_ = State::Unloading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this())]() mutable {
    std::unique_lock lock(self->mutex_);
    self->completer_.reset();
    self->state_ = State::Idle;
  });
}

}  // namespace margelo::nitro::onnx::text
