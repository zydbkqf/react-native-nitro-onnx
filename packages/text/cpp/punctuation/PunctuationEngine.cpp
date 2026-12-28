#include "punctuation/PunctuationEngine.hpp"

#include <algorithm>
#include <cstdlib>
#include <utility>

#include "base/grapheme.hpp"
#include "base/utf8_offset.hpp"
#include "punctuation/PunctuationChunker.hpp"
#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "utf8proc.h"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

constexpr size_t kLabelCount = 4;
const char kPunctuation[4][2] = {"", ",", ".", "?"};

std::vector<std::string> inputNames(const ModelContract& contract) {
  std::vector<std::string> names{contract.inputIds};
  if (!contract.attentionMask.empty()) names.push_back(contract.attentionMask);
  if (!contract.typeIds.empty()) names.push_back(contract.typeIds);
  return names;
}

/** Integer storage matching one declared input dtype. */
struct IntStorage {
  std::vector<std::int64_t> wide;
  std::vector<std::int32_t> narrow;

  void assign(const std::vector<std::int32_t>& source, core::DType dtype) {
    if (dtype == core::DType::Int64) {
      wide.assign(source.begin(), source.end());
    } else {
      narrow = source;
    }
  }

  const void* data() const { return wide.empty() ? static_cast<const void*>(narrow.data())
                                                : static_cast<const void*>(wide.data()); }
};

const core::Tensor& selectOutput(const std::vector<core::Tensor>& outputs,
                                 const std::vector<core::TensorInfo>& metadata, const std::string& name) {
  for (size_t i = 0; i < metadata.size() && i < outputs.size(); ++i) {
    if (metadata[i].name == name) return outputs[i];
  }
  throw TextException(TextErrorCode::InferenceFailed, "the session did not return output '" + name + "'");
}

/** Byte / UTF-16 boundary per code point inside one chunk. */
struct ChunkTable {
  std::vector<std::int32_t> utf16;
  std::vector<size_t> bytes;
};

bool buildChunkTable(std::string_view chunk, ChunkTable* table) {
  table->utf16.assign(1, 0);
  table->bytes.assign(1, 0);
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(chunk.data());
  const auto total = static_cast<utf8proc_ssize_t>(chunk.size());
  size_t pos = 0;
  std::int32_t utf16 = 0;
  while (pos < chunk.size()) {
    utf8proc_int32_t cp = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + pos, total - static_cast<utf8proc_ssize_t>(pos), &cp);
    if (step < 0) return false;
    pos += static_cast<size_t>(step);
    utf16 += cp >= 0x10000 ? 2 : 1;
    table->bytes.push_back(pos);
    table->utf16.push_back(utf16);
  }
  return true;
}

}  // namespace

PunctuationEngine::PunctuationEngine(LoadedModelSession loaded, ModelContract contract,
                                     PunctuationVocab vocab, size_t maxChars)
    : session_(std::move(loaded.session)),
      contract_(std::move(contract)),
      vocab_(std::move(vocab)),
      maxChars_(maxChars) {}

std::unique_ptr<PunctuationEngine> PunctuationEngine::create(LoadedModelSession loaded, ModelConfig config,
                                                             PunctuationVocab vocab, size_t maxChars) {
  if (maxChars == 0) {
    throw TextException(TextErrorCode::ConfigInvalid, "maxChars must be positive");
  }

  // The sequence axis is decided by the model, not by the caller: a symbolic
  // axis runs on maxChars, a fixed one pads up to the declared extent (§3.15).
  config.dynamicSequence = true;
  config.dynamicBatch = true;
  config.maxSequenceLength = maxChars;
  config.maxBatchSize = 1;
  for (const core::TensorInfo& info : loaded.metadata.inputs) {
    if (info.name != config.inputIds) continue;
    if (info.shape.size() == 2) {
      if (info.shape[0] > 0) config.dynamicBatch = false;
      if (info.shape[1] > 0) {
        config.dynamicSequence = false;
        config.maxSequenceLength = 0;
      }
    }
    break;
  }
  ModelContract contract = resolveContract(config, loaded.metadata);
  if (!contract.dynamicSequence && vocab.padId < 0) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "a fixed-sequence model needs a [PAD] token in the vocabulary");
  }
  return std::unique_ptr<PunctuationEngine>(
      new PunctuationEngine(std::move(loaded), std::move(contract), std::move(vocab), maxChars));
}

std::vector<int32_t> PunctuationEngine::predict(std::string_view chunk, std::size_t codePoints) const {
  ChunkTable table;
  if (!buildChunkTable(chunk, &table)) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "a chunk is not well-formed UTF-8");
  }
  if (table.utf16.size() - 1 != codePoints) {
    throw TextException(TextErrorCode::InferenceFailed, "chunk code point count disagrees with its text");
  }

  const size_t sequence = contract_.dynamicSequence ? codePoints : contract_.sequenceLength;
  if (codePoints > sequence) {
    throw TextException(TextErrorCode::InferenceFailed, "chunk is longer than the model window");
  }

  std::vector<std::int32_t> ids(sequence, 0);
  std::vector<std::int32_t> mask(sequence, 0);
  for (size_t i = 0; i < codePoints; ++i) {
    utf8proc_int32_t cp = 0;
    utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(chunk.data()) + table.bytes[i],
                     static_cast<utf8proc_ssize_t>(table.bytes[i + 1] - table.bytes[i]), &cp);
    int32_t id = vocab_.idFor(cp);
    if (id < 0) {
      // No [UNK] in the table: positional mapping still holds, so any in-range
      // id keeps the model fed; the prediction for that position is whatever
      // the model says about it.
      id = vocab_.padId >= 0 ? vocab_.padId : 0;
    }
    ids[i] = id;
    mask[i] = 1;
  }
  for (size_t i = codePoints; i < sequence; ++i) {
    ids[i] = vocab_.padId >= 0 ? vocab_.padId : 0;
  }

  IntStorage idStorage;
  idStorage.assign(ids, contract_.inputIdsDtype);
  IntStorage maskStorage;
  if (!contract_.attentionMask.empty()) maskStorage.assign(mask, contract_.attentionMaskDtype);
  IntStorage typeStorage;
  if (!contract_.typeIds.empty()) {
    typeStorage.assign(std::vector<std::int32_t>(sequence, 0), contract_.typeIdsDtype);
  }

  const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(sequence)};
  std::vector<core::TensorView> views;
  views.push_back(core::TensorView{idStorage.data(), sequence * (contract_.inputIdsDtype == core::DType::Int64
                                                                     ? sizeof(std::int64_t)
                                                                     : sizeof(std::int32_t)),
                                   shape, contract_.inputIdsDtype});
  if (!contract_.attentionMask.empty()) {
    views.push_back(core::TensorView{maskStorage.data(),
                                     sequence * (contract_.attentionMaskDtype == core::DType::Int64
                                                     ? sizeof(std::int64_t)
                                                     : sizeof(std::int32_t)),
                                     shape, contract_.attentionMaskDtype});
  }
  if (!contract_.typeIds.empty()) {
    views.push_back(core::TensorView{typeStorage.data(),
                                     sequence * (contract_.typeIdsDtype == core::DType::Int64
                                                     ? sizeof(std::int64_t)
                                                     : sizeof(std::int32_t)),
                                     shape, contract_.typeIdsDtype});
  }

  const auto result = session_->run(inputNames(contract_), views, {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throwCoreRunError(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);
  const std::vector<std::int64_t>& logitsShape = logits.shape();
  if (logitsShape.size() != 3 || logitsShape[0] != 1 || logitsShape[1] != static_cast<std::int64_t>(sequence) ||
      logitsShape[2] != static_cast<std::int64_t>(kLabelCount)) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "punctuation logits must be [1, sequence, 4] at run time");
  }
  if (logits.byteSize() != sequence * kLabelCount * sizeof(float)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }

  const float* data = static_cast<const float*>(logits.data());
  std::vector<std::int32_t> labels(codePoints);
  for (size_t t = 0; t < codePoints; ++t) {
    const float* row = data + t * kLabelCount;
    size_t best = 0;
    for (size_t c = 1; c < kLabelCount; ++c) {
      if (row[c] > row[best]) best = c;
    }
    labels[t] = static_cast<std::int32_t>(best);
  }
  return labels;
}

PunctuationOutput PunctuationEngine::restore(std::string_view utf8, JiebaSegmenter& jieba) {
  const JiebaResult segmented = jieba.segment(utf8, true);
  if (segmented.status == JiebaStatus::InvalidUtf8Input) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (segmented.status != JiebaStatus::Ok) {
    throw TextException(TextErrorCode::InvalidInput, "jieba could not segment the input");
  }

  std::vector<Utf16Span> wordSpans;
  wordSpans.reserve(segmented.tokens.size());
  for (const SegToken& token : segmented.tokens) {
    if (token.span.start < 0 || token.span.end <= token.span.start) continue;
    wordSpans.push_back(token.span);
  }

  size_t budget = maxChars_;
  if (!contract_.dynamicSequence) budget = std::min(budget, contract_.sequenceLength);
  const PunctuationChunkResult chunked = chunkPunctuationInput(utf8, wordSpans, budget);
  switch (chunked.status) {
    case PunctuationChunkStatus::Ok:
      break;
    case PunctuationChunkStatus::InvalidUtf8:
      throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
    case PunctuationChunkStatus::InvalidSpan:
      throw TextException(TextErrorCode::InvalidInput, "jieba word spans do not match the text");
    case PunctuationChunkStatus::TokenTooLong:
      throw TextException(TextErrorCode::InputTooLong, "a single word exceeds maxChars");
  }

  const GraphemeBoundaries boundaries = graphemeBoundaries(utf8);
  if (boundaries.status != GraphemeStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }

  PunctuationOutput out;
  for (const PunctuationChunk& chunk : chunked.chunks) {
    const std::string_view chunkText = utf8.substr(chunk.byteStart, chunk.byteEnd - chunk.byteStart);
    const std::vector<std::int32_t> labels = predict(chunkText, chunk.codePoints);

    ChunkTable table;
    if (!buildChunkTable(chunkText, &table)) {
      throw TextException(TextErrorCode::InferenceFailed, "chunk boundary table is inconsistent");
    }

    for (size_t t = 0; t < labels.size(); ++t) {
      const std::int32_t label = labels[t];
      if (label <= 0 || static_cast<size_t>(label) >= kLabelCount) continue;
      const size_t boundary = t + 1;  // punctuation follows the t-th code point
      const std::int32_t position = chunk.utf16Start + table.utf16[boundary];
      if (!isGraphemeBoundary(boundaries, position)) continue;
      out.edits.push_back(PunctuationEditText{position, kPunctuation[label]});
    }
  }

  // Stable: same position keeps generation order, which the merge rule needs.
  std::stable_sort(out.edits.begin(), out.edits.end(),
                   [](const PunctuationEditText& left, const PunctuationEditText& right) {
                     return left.position < right.position;
                   });

  // Edit positions are UTF-16 code unit offsets, so the original text has to be
  // sliced in those units as well; slicing the UTF-8 bytes would cut a code
  // point in half as soon as the input leaves ASCII.
  const int64_t utf16End = utf16Length(utf8);
  out.text.reserve(utf8.size() + out.edits.size());
  // One index for the whole text: one slice per edit plus the tail.
  const Utf16ByteIndex units(utf8);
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
}

std::vector<core::ExecutionEvidence> PunctuationEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}  // namespace nitro::onnx::text
