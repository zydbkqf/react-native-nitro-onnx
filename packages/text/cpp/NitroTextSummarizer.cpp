#include "NitroTextSummarizer.hpp"

#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "model/ScalarConfig.hpp"
#include "base/utf8_offset.hpp"
#include "summarize/TextRankEngine.hpp"

namespace margelo::nitro::onnx::text {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;

NitroTextSummarizer::NitroTextSummarizer() : HybridObject(TAG) {}
NitroTextSummarizer::~NitroTextSummarizer() = default;

std::shared_ptr<Promise<void>> NitroTextSummarizer::load(const SummarizerConfig& config) {
  std::size_t maxSentences = 3;
  if (config.maxSentences.has_value()) {
    maxSentences = ::nitro::onnx::text::requireCount(config.maxSentences.value(), "maxSentences", true,
                                                     TextErrorCode::ConfigInvalid);
  }

  std::size_t maxLength = 0;
  if (config.maxLength.has_value()) {
    maxLength = ::nitro::onnx::text::requireCount(config.maxLength.value(), "maxLength", false,
                                                  TextErrorCode::ConfigInvalid);
  }

  // The one text object with no Loading phase: summarize() reads nothing, so the
  // config is committed synchronously. Scheduling is still the one thing that can
  // throw, and it goes first: a throw then leaves the object exactly as it was
  // instead of "loaded" behind a caller that was handed an exception.
  auto task = Promise<void>::async([]() {});
  {
    std::unique_lock lock(mutex_);
    maxSentences_ = maxSentences;
    maxLength_ = maxLength;
    state_ = State::Loaded;
  }
  return task;
}

bool NitroTextSummarizer::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<SummaryResult>> NitroTextSummarizer::summarize(
    const std::string& text, const std::optional<SummaryOptions>& options) {
  {
    std::unique_lock lock(mutex_);
    if (state_ != State::Loaded) {
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
    }
    if (inFlight_.load() != 0) {
      throw TextException(TextErrorCode::RunInProgress, "another task is still running");
    }
    inFlight_.fetch_add(1);
  }

  return Promise<SummaryResult>::async([self = std::dynamic_pointer_cast<NitroTextSummarizer>(shared_from_this()),
                                       text, options]() {
    struct Guard {
      std::atomic<int>& counter;
      ~Guard() { counter.fetch_sub(1); }
    } guard{self->inFlight_};

    if (::nitro::onnx::text::validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
      throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
    }
    size_t maxSentences;
    size_t maxLength;
    {
      std::unique_lock lock(self->mutex_);
      maxSentences = self->maxSentences_;
      maxLength = self->maxLength_;
    }
    if (options.has_value()) {
      if (options->maxSentences.has_value()) {
        maxSentences = ::nitro::onnx::text::requireCount(options->maxSentences.value(), "maxSentences", true,
                                                        TextErrorCode::InvalidInput);
      }
      if (options->maxLength.has_value()) {
        maxLength = ::nitro::onnx::text::requireCount(options->maxLength.value(), "maxLength", false,
                                                      TextErrorCode::InvalidInput);
      }
    }

    ::nitro::onnx::text::TextRankOptions rankOptions;
    rankOptions.maxSentences = maxSentences;
    rankOptions.maxLength = maxLength;
    const auto ranked = ::nitro::onnx::text::rankSentences(text, rankOptions);

    // A scalar API with nothing to summarise is EMPTY_TEXT (§8.10): an empty
    // result would look like "no sentences ranked", which is a different thing.
    if (ranked.empty()) {
      throw TextException(TextErrorCode::EmptyText, "text has no sentences to rank");
    }

    SummaryResult result;
    result.sentences.reserve(ranked.size());
    for (const auto& sentence : ranked) {
      SummarySentence out;
      out.text = sentence.text;
      out.score = static_cast<double>(sentence.score);
      out.start = static_cast<double>(sentence.start);
      out.end = static_cast<double>(sentence.end);
      result.sentences.push_back(std::move(out));
    }
    return result;
  });
}

std::shared_ptr<Promise<void>> NitroTextSummarizer::unload() {
  // No async-owned resource here: resetting the two scalars and the state under
  // one lock closes the window where a deferred clear could wipe a config that a
  // concurrent load() just recommitted.
  std::unique_lock lock(mutex_);
  if (state_ == State::Idle) {
    return Promise<void>::resolved();
  }
  if (inFlight_.load() != 0) {
    // inFlight_ is the inference task counter (same as the summarize path); an
    // in-flight run blocks unload, so this is RUN_IN_PROGRESS, not UNLOAD_IN_FLIGHT.
    throw TextException(TextErrorCode::RunInProgress, "a task is still running");
  }
  maxSentences_ = 3;
  maxLength_ = 0;
  state_ = State::Idle;
  return Promise<void>::resolved();
}

}  // namespace margelo::nitro::onnx::text
