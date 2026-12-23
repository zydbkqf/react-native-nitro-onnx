#include "punctuation/PunctuationWordEngine.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "model/CheckedSize.hpp"
#include "model/CoreErrorMapping.hpp"
#include "model/PunctuationDecode.hpp"
#include "model/SessionFeeder.hpp"
#include "model/TextBatchBuilder.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

// Frozen contract insertion table, indexed by contract label id.
const char* kPunctMark[] = {"", ",", ".", "?", "!"};

const core::Tensor& selectOutput(const std::vector<core::Tensor>& outputs,
                                 const std::vector<core::TensorInfo>& metadata, const std::string& name) {
  for (size_t i = 0; i < metadata.size() && i < outputs.size(); ++i) {
    if (metadata[i].name == name) return outputs[i];
  }
  throw TextException(TextErrorCode::InferenceFailed, "the session did not return output '" + name + "'");
}

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
[[noreturn]] void tokenizerFailed(TokenizerError error, const char* stage) {
  if (error == TokenizerError::InvalidUtf8Input) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  throw TextException(TextErrorCode::InferenceFailed,
                      std::string("tokenizer could not encode the text (") + stage + ")");
}
#endif

}  // namespace

PunctuationWordEngine::PunctuationWordEngine(std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter,
                                             ModelContract contract, ModelConfig config,
                                             NerAggregation aggregation)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)),
      aggregation_(aggregation) {}

std::shared_ptr<PunctuationWordEngine> PunctuationWordEngine::create(
    std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter, ModelContract contract,
    ModelConfig config, NerAggregation aggregation) {
  return std::shared_ptr<PunctuationWordEngine>(new PunctuationWordEngine(
      std::move(session), std::move(adapter), std::move(contract), std::move(config), aggregation));
}

PunctuationOutput PunctuationWordEngine::restore(std::string_view utf8) {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  (void)utf8;
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; the WordPiece punctuator needs it");
#else
  const std::string input(utf8);

  // Truncation stays off: a sequence over the declared window is rejected with
  // INPUT_TOO_LONG, never decoded on a truncated window.
  if (adapter_->setTruncation(0) != TokenizerError::None) {
    throw TextException(TextErrorCode::ConfigInvalid, "truncation could not be disabled");
  }
  TokenizedSequence sequence;
  if (const auto error = adapter_->encode(input, true, sequence); error != TokenizerError::None) {
    tokenizerFailed(error, "punctuation pass");
  }

  const TextBatch batch = buildTextBatchFromSequences(contract_, {sequence}, config_.padTokenId,
                                                      config_.hasPadToken, !contract_.typeIds.empty());

  SessionFeeder feeder(batch, contract_);
  const auto result = session_->run(feeder.names(), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throwCoreRunError(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);

  const std::vector<std::int64_t>& shape = logits.shape();
  if (shape.size() != 3) {
    throw TextException(TextErrorCode::InferenceFailed, "punctuation logits are not rank 3");
  }
  const size_t rows = static_cast<size_t>(shape[0]);
  const size_t sequenceLength = static_cast<size_t>(shape[1]);
  const size_t classes = static_cast<size_t>(shape[2]);
  if (classes != 5) {
    throw TextException(TextErrorCode::ModelContractMismatch, "punctuation logits must have exactly 5 raw classes");
  }
  if (rows != batch.textCount || sequenceLength != batch.sequenceLength) {
    throw TextException(TextErrorCode::InferenceFailed, "punctuation logits do not match the batch rectangle");
  }
  if (logits.byteSize() !=
      checkedTensorBytes("punctuation logits", checkedProduct("punctuation logits", rows, sequenceLength,
                                                              TextErrorCode::InferenceFailed),
                         classes, sizeof(float), TextErrorCode::InferenceFailed)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }

  const size_t length = static_cast<size_t>(batch.lengths[0]);
  const float* data = static_cast<const float*>(logits.data());
  requireFinite(data, rows * sequenceLength * classes, "punctuation logits");
  const std::vector<WordPrediction> words = aggregatePunctRow(
      data, length, classes, sequence.wordIds, sequence.offsets, &sequence.specialMask,
      /*incompleteIds=*/{}, input, contract_.activation, aggregation_, contract_.id2label,
      contract_.punctLabelMap);

  PunctuationOutput out;
  for (const WordPrediction& word : words) {
    if (word.labelId <= 0) continue;  // none carries no punctuation
    if (static_cast<size_t>(word.labelId) >= 5) continue;
    out.edits.push_back(PunctuationEditText{word.end, kPunctMark[word.labelId], word.labelId, word.label});
  }

  std::stable_sort(out.edits.begin(), out.edits.end(),
                   [](const PunctuationEditText& left, const PunctuationEditText& right) {
                     return left.position < right.position;
                   });

  // Edit positions are UTF-16 code unit offsets, so the original text is sliced
  // in those units as well; slicing UTF-8 bytes would split a code point as soon
  // as the input leaves ASCII.
  const int64_t utf16End = utf16Length(input);
  out.text.reserve(input.size() + out.edits.size());
  const Utf16ByteIndex units(input);
  int32_t cursor = 0;
  size_t i = 0;
  while (i < out.edits.size()) {
    const int32_t position = out.edits[i].position;
    const std::string_view before = units.slice(cursor, position);
    if (!before.empty()) out.text.append(before.data(), before.size());
    while (i < out.edits.size() && out.edits[i].position == position) {
      out.text.append(out.edits[i].text);
      ++i;
    }
    cursor = position;
  }
  const std::string_view tail = units.slice(cursor, static_cast<int32_t>(utf16End));
  if (!tail.empty()) out.text.append(tail.data(), tail.size());
  return out;
#endif
}

}  // namespace nitro::onnx::text
