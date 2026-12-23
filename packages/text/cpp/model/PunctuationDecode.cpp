#include "model/PunctuationDecode.hpp"

#include <cmath>
#include <algorithm>
#include <utility>

#include "PoolingEngine.hpp"
#include "TextErrors.hpp"
#include "WordId.hpp"
#include "base/word_splitter.hpp"

namespace nitro::onnx::text {

namespace {

struct PunctWordRun {
  std::int32_t wordId = -1;
  size_t first = 0;
  size_t last = 0;
  size_t count = 0;
};

}  // namespace

std::vector<WordPrediction> aggregatePunctRow(
    const float* logits, size_t sequence, size_t classes,
    const std::vector<std::int32_t>& wordIds, const std::vector<Utf16Span>& offsets,
    const std::vector<std::uint8_t>* specialMask, const std::vector<std::int32_t>& incompleteIds,
    const std::string& text, Activation activation, NerAggregation aggregation,
    const std::vector<std::string>& id2label, const std::vector<std::int32_t>& labelMap) {
  if (classes == 0) {
    throw TextException(TextErrorCode::InferenceFailed, "punctuation logits have an empty class axis");
  }
  if (labelMap.size() != classes) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "punctuation labelMap size does not match the class axis");
  }

  std::vector<WordPrediction> words;
  Utf16ByteIndex units(text);

  PunctWordRun run;
  std::vector<float> aggregate(classes, 0.0f);

  auto flushRun = [&]() {
    if (run.count == 0) return;
    finishSimpleAggregate(aggregate, aggregation, run.count);
    // Catch a NaN that survived the run or a Simple sum that overflowed before
    // activation, argmax and the public score ever see it.
    requireFinite(aggregate.data(), classes, "punctuation aggregate");
    const std::vector<float> scores = activate(aggregate.data(), classes, activation);
    requireFinite(scores.data(), classes, "punctuation scores");
    const std::optional<size_t> best = argmaxClass(scores.data(), classes);
    if (!best.has_value()) {
      throw TextException(TextErrorCode::InferenceFailed, "punctuation logits have no winner");
    }
    const std::int32_t contractId = labelMap[*best];
    WordPrediction word;
    word.labelId = contractId;
    if (contractId >= 0 && static_cast<size_t>(contractId) < id2label.size()) {
      word.label = id2label[static_cast<size_t>(contractId)];
    }
    word.start = offsets[run.first].start;
    word.end = offsets[run.last].end;
    word.text = std::string(units.slice(word.start, word.end));
    word.score = scores[*best];
    words.push_back(std::move(word));
    run = PunctWordRun();
  };

  for (size_t position = 0; position < sequence; ++position) {
    const std::int32_t wordId = wordIds[position];
    const Utf16Span& span = offsets[position];
    const bool special = specialMask != nullptr && (*specialMask)[position] != 0;
    const bool incomplete =
        std::find(incompleteIds.begin(), incompleteIds.end(), wordId) != incompleteIds.end();
    const bool valid = isWordPosition(wordId, special, span, incomplete);
    if (!valid) {
      flushRun();
      continue;
    }
    // Pure punctuation / whitespace tokens are existing text structure, not
    // words to recover a mark after; skip them so a preserved mark is never
    // doubled by a new insertion.
    const std::string_view slice = units.slice(span.start, span.end);
    if (!containsWordChar(slice)) {
      flushRun();
      continue;
    }

    const float* tokenLogits = logits + position * classes;
    if (run.count == 0 || run.wordId != wordId) {
      flushRun();
      run.wordId = wordId;
      run.first = position;
      run.last = position;
    }
    accumulateSubword(aggregate, std::span<const float>(tokenLogits, classes), aggregation, run.count);
    run.last = position;
    ++run.count;
  }
  flushRun();
  return words;
}

}  // namespace nitro::onnx::text
