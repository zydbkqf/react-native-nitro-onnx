#include "GrammarEngine.hpp"

#include <algorithm>

#include "TextErrors.hpp"
#include "base/sentence_break.hpp"
#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"
#include "model/TextModelEngines.hpp"

namespace nitro::onnx::text {

std::shared_ptr<GrammarEngine> GrammarEngine::create(std::shared_ptr<TextClassifierEngine> classifier,
                                                     std::vector<std::string> id2label,
                                                     size_t maxBatchSize) {
  if (classifier == nullptr) return nullptr;
  return std::shared_ptr<GrammarEngine>(
      new GrammarEngine(std::move(classifier), std::move(id2label), maxBatchSize));
}

GrammarEngine::GrammarEngine(std::shared_ptr<TextClassifierEngine> classifier,
                             std::vector<std::string> id2label, size_t maxBatchSize)
    : classifier_(std::move(classifier)),
      id2label_(std::move(id2label)),
      maxBatchSize_(maxBatchSize == 0 ? 1 : maxBatchSize) {}

GrammarOutcome GrammarEngine::check(std::string_view utf8) {
  if (validateUtf8(utf8) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (isBlankText(utf8)) {
    throw TextException(TextErrorCode::EmptyText, "check() needs some text");
  }

  const SentenceBreakResult split = splitSentences(utf8);
  if (split.status != SentenceBreakStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "sentence split failed");
  }

  // One index for the whole text: both loops below slice every sentence, and
  // rebuilding the boundary table per sentence would be O(S × T).
  const Utf16ByteIndex units(utf8);

  // §5.8: a span with no word tokens (pure punctuation or symbols) is not a
  // sentence, so it never reaches the classifier.
  std::vector<SentenceSpan> spans;
  spans.reserve(split.spans.size());
  for (const SentenceSpan& span : split.spans) {
    WordSplitResult words = splitWords(units.slice(span.start, span.end));
    if (words.status != WordSplitStatus::Ok) {
      throw TextException(TextErrorCode::InvalidUnicodeInput, "sentence split failed");
    }
    if (!words.tokens.empty()) spans.push_back(span);
  }

  GrammarOutcome outcome;
  if (spans.empty()) return outcome;

  std::vector<GrammarRuleSuggestion> rules = applyGrammarRules(utf8, spans);

  for (size_t offset = 0; offset < spans.size(); offset += maxBatchSize_) {
    const size_t count = std::min(maxBatchSize_, spans.size() - offset);
    std::vector<std::string> texts;
    texts.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      const SentenceSpan& span = spans[offset + i];
      texts.emplace_back(units.slice(span.start, span.end));
    }
    ClassifyOutcome batch = classifier_->classify(texts, 1, false);
    if (batch.rows.size() != count) {
      throw TextException(TextErrorCode::InferenceFailed, "classifier returned a mismatched batch");
    }
    for (size_t i = 0; i < count; ++i) {
      if (batch.rows[i].empty()) {
        throw TextException(TextErrorCode::InferenceFailed, "classifier returned no label");
      }
      const SentenceSpan& span = spans[offset + i];
      GrammarSentenceOutcome sentence;
      sentence.start = span.start;
      sentence.end = span.end;
      const std::int32_t id = batch.rows[i].front().id;
      if (id < 0 || static_cast<size_t>(id) >= id2label_.size()) {
        throw TextException(TextErrorCode::InferenceFailed, "classifier returned an unknown label id");
      }
      sentence.label = id2label_[static_cast<size_t>(id)];
      sentence.score = batch.rows[i].front().score;
      sentence.isProbability = batch.isProbability;
      for (const GrammarRuleSuggestion& suggestion : rules) {
        if (suggestion.start >= span.start && suggestion.end <= span.end) {
          sentence.suggestions.push_back(suggestion);
        }
      }
      outcome.sentences.push_back(std::move(sentence));
    }
    outcome.isProbability = batch.isProbability;
  }
  return outcome;
}

std::vector<::nitro_onnx::core::ExecutionEvidence> GrammarEngine::executionEvidence() const {
  if (!classifier_) return {};
  return classifier_->executionEvidence();
}

}
