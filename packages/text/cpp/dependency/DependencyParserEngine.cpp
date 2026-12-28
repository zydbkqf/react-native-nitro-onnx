#include "dependency/DependencyParserEngine.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "base/sentence_break.hpp"
#include "base/utf8_offset.hpp"
#include "dependency/DependencyAligner.hpp"
#include "dependency/DependencyBatcher.hpp"
#include "dependency/DependencyDecoder.hpp"

#include "nitro_onnx/core/tensor_view.hpp"

namespace nitro::onnx::text {

namespace {

namespace core = ::nitro_onnx::core;

constexpr const char* kInputName = "subwords";
constexpr const char* kArcName = "s_arc";
constexpr const char* kRelName = "s_rel";
constexpr const char* kPosName = "s_pos";
/** The graph's `fix_len`: fixed subword slots per word, ROOT included. */
constexpr size_t kSubwordsPerWord = 20;
/** `[CLS]` id in the DeBERTa tokenizer the model was exported with. */
constexpr std::int64_t kRootSlotToken = 1;

const core::TensorInfo* findInfo(const std::vector<core::TensorInfo>& infos, const std::string& name) {
  for (const auto& info : infos) {
    if (info.name == name) return &info;
  }
  return nullptr;
}

const core::Tensor* selectOutput(const std::vector<core::Tensor>& outputs,
                                 const std::vector<core::TensorInfo>& metadata,
                                 const std::string& name) {
  for (size_t i = 0; i < metadata.size() && i < outputs.size(); ++i) {
    if (metadata[i].name == name) return &outputs[i];
  }
  return nullptr;
}

size_t dimension(const core::TensorInfo& info, size_t index) {
  if (index >= info.shape.size() || info.shape[index] < 0) return 0;
  return static_cast<size_t>(info.shape[index]);
}

void requireRank(const core::TensorInfo& info, size_t rank, const char* name) {
  if (info.shape.size() != rank) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        std::string(name) + " must be rank " + std::to_string(rank));
  }
}

}  // namespace

DependencyParserEngine::DependencyParserEngine(
    std::shared_ptr<::nitro_onnx::session::NativeSession> session,
    std::unique_ptr<TokenizerAdapter> tokenizer, DependencyLabelSet labels,
    DependencyParserOptions options)
    : session_(std::move(session)),
      tokenizer_(std::move(tokenizer)),
      labels_(std::move(labels)),
      options_(options) {}

std::shared_ptr<DependencyParserEngine> DependencyParserEngine::create(
    std::shared_ptr<::nitro_onnx::session::NativeSession> session,
    std::unique_ptr<TokenizerAdapter> tokenizer, DependencyLabelSet labels,
    DependencyParserOptions options) {
  if (session == nullptr || tokenizer == nullptr) {
    throw TextException(TextErrorCode::ConfigInvalid, "dependency parser needs a session and a tokenizer");
  }
  if (options.maxBatchSize == 0) {
    throw TextException(TextErrorCode::ConfigInvalid, "maxBatchSize must be positive");
  }
  if (options.maxTokens == 0) {
    throw TextException(TextErrorCode::ConfigInvalid, "maxTokens must be positive");
  }
  if (labels.deprel.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "labels carry no dependency relations");
  }

  const core::TensorInfo* input = findInfo(session->inputs(), kInputName);
  if (input == nullptr) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the graph has no 'subwords' input");
  }
  requireRank(*input, 3, kInputName);
  if (input->dtype != core::DType::Int64) {
    throw TextException(TextErrorCode::ModelContractMismatch, "subwords must be int64");
  }
  if (input->shape[2] >= 0 && static_cast<size_t>(input->shape[2]) != kSubwordsPerWord) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "subwords must hold exactly " + std::to_string(kSubwordsPerWord) + " slots per word");
  }

  const core::TensorInfo* arc = findInfo(session->outputs(), kArcName);
  const core::TensorInfo* rel = findInfo(session->outputs(), kRelName);
  const core::TensorInfo* pos = findInfo(session->outputs(), kPosName);
  if (arc == nullptr || rel == nullptr) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the graph must expose s_arc and s_rel");
  }
  requireRank(*arc, 3, kArcName);
  requireRank(*rel, 4, kRelName);
  if (arc->dtype != core::DType::Float32 || rel->dtype != core::DType::Float32) {
    throw TextException(TextErrorCode::ModelContractMismatch, "s_arc and s_rel must be float32");
  }

  auto engine = std::shared_ptr<DependencyParserEngine>(
      new DependencyParserEngine(std::move(session), std::move(tokenizer), std::move(labels), options));

  const size_t declaredRel = dimension(*rel, 3);
  if (declaredRel != 0 && declaredRel != engine->labels_.deprel.size()) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "s_rel has " + std::to_string(declaredRel) + " classes but labels carry " +
                            std::to_string(engine->labels_.deprel.size()));
  }
  engine->relClasses_ = engine->labels_.deprel.size();
  engine->relDeclared_ = declaredRel != 0;

  if (pos != nullptr) {
    requireRank(*pos, 3, kPosName);
    if (pos->dtype != core::DType::Float32) {
      throw TextException(TextErrorCode::ModelContractMismatch, "s_pos must be float32");
    }
    const size_t declaredUpos = dimension(*pos, 2);
    if (declaredUpos != 0 && declaredUpos != engine->labels_.upos.size()) {
      throw TextException(TextErrorCode::ModelContractMismatch,
                          "s_pos has " + std::to_string(declaredUpos) + " classes but labels carry " +
                              std::to_string(engine->labels_.upos.size()));
    }
    engine->uposClasses_ = engine->labels_.upos.size();
    engine->uposDeclared_ = declaredUpos != 0;
  }

  return engine;
}

std::vector<std::vector<DependencyTree>> DependencyParserEngine::parse(
    const std::vector<std::string>& texts) const {
  std::vector<std::vector<DependencyTree>> out(texts.size());
  std::vector<FlatSentence> flat;

  for (size_t text = 0; text < texts.size(); ++text) {
    const std::string& input = texts[text];
    if (input.empty()) continue;

    SentenceBreakOptions breakOptions;
    breakOptions.language = options_.language;
    const SentenceBreakResult spans = splitSentences(input, breakOptions);
    if (spans.status == SentenceBreakStatus::InvalidUtf8) {
      throw TextException(TextErrorCode::InvalidUnicodeInput,
                          "text " + std::to_string(text) + " is not well-formed UTF-8");
    }
    if (spans.status != SentenceBreakStatus::Ok) {
      throw TextException(TextErrorCode::InferenceFailed, "sentence splitting overflowed offsets");
    }

    const DependencyAlignResult aligned = alignDependencyTokens(input, spans.spans);
    if (aligned.status == DependencyAlignStatus::InvalidUtf8) {
      throw TextException(TextErrorCode::InvalidUnicodeInput,
                          "text " + std::to_string(text) + " is not well-formed UTF-8");
    }
    if (aligned.status != DependencyAlignStatus::Ok) {
      throw TextException(TextErrorCode::InferenceFailed, "dependency token alignment failed");
    }

    for (const DependencySentence& sentence : aligned.sentences) {
      if (sentence.tokens.size() > options_.maxTokens) {
        throw TextException(TextErrorCode::InputTooLong,
                            "sentence at " + std::to_string(sentence.start) + " has " +
                                std::to_string(sentence.tokens.size()) + " tokens, maxTokens is " +
                                std::to_string(options_.maxTokens));
      }
      flat.push_back(FlatSentence{text, sentence});
    }
  }

  if (flat.empty()) return out;

  std::vector<size_t> counts;
  counts.reserve(flat.size());
  for (const FlatSentence& item : flat) counts.push_back(item.sentence.tokens.size());

  const DependencyBatchPlan plan = planDependencyBatches(counts, options_.maxBatchSize);
  for (const std::vector<size_t>& indices : plan.batches) {
    std::vector<FlatSentence> batch;
    batch.reserve(indices.size());
    for (size_t index : indices) batch.push_back(flat[index]);
    runBatch(batch, out);
  }
  return out;
}

void DependencyParserEngine::runBatch(const std::vector<FlatSentence>& batch,
                                      std::vector<std::vector<DependencyTree>>& out) const {
  size_t words = 0;
  for (const FlatSentence& item : batch) words = std::max(words, item.sentence.tokens.size());
  const size_t width = words + 1;  // ROOT slot at index 0
  const size_t rows = batch.size() * width;

  std::vector<std::int64_t> grid(rows * kSubwordsPerWord, 0);
  for (size_t b = 0; b < batch.size(); ++b) {
    const size_t base = b * width;
    grid[base * kSubwordsPerWord] = kRootSlotToken;
    const auto& tokens = batch[b].sentence.tokens;
    for (size_t i = 0; i < tokens.size(); ++i) {
      TokenizedSequence encoded;
      const TokenizerError error = tokenizer_->encode(tokens[i].text, false, encoded);
      if (error != TokenizerError::None) {
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "tokenizer failed on dependency token '" + tokens[i].text + "'");
      }
      if (encoded.ids.empty()) {
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "tokenizer produced no ids for dependency token '" + tokens[i].text + "'");
      }
      if (encoded.ids.size() > kSubwordsPerWord) {
        throw TextException(TextErrorCode::InputTooLong,
                            "dependency token '" + tokens[i].text + "' needs " +
                                std::to_string(encoded.ids.size()) + " subwords, the model accepts " +
                                std::to_string(kSubwordsPerWord));
      }
      const size_t row = (base + i + 1) * kSubwordsPerWord;
      for (size_t s = 0; s < encoded.ids.size(); ++s) {
        grid[row + s] = static_cast<std::int64_t>(encoded.ids[s]);
      }
    }
  }

  const std::vector<std::int64_t> shape{static_cast<std::int64_t>(batch.size()),
                                        static_cast<std::int64_t>(width),
                                        static_cast<std::int64_t>(kSubwordsPerWord)};
  const core::TensorView view{grid.data(), grid.size() * sizeof(std::int64_t), shape, core::DType::Int64};

  std::vector<std::string> outputNames{kArcName, kRelName};
  if (uposClasses_ != 0) outputNames.push_back(kPosName);

  const auto result = session_->run({kInputName}, {view}, outputNames);
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    throwCoreRunError(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);

  const core::Tensor* arc = selectOutput(outputs, session_->outputs(), kArcName);
  const core::Tensor* rel = selectOutput(outputs, session_->outputs(), kRelName);
  if (arc == nullptr || rel == nullptr) {
    throw TextException(TextErrorCode::InferenceFailed, "the run returned no arc/relation scores");
  }
  if (arc->shape().size() != 3 || static_cast<size_t>(arc->shape()[0]) != batch.size() ||
      static_cast<size_t>(arc->shape()[1]) != width || static_cast<size_t>(arc->shape()[2]) != width) {
    throw TextException(TextErrorCode::InferenceFailed, "s_arc shape does not match the batch");
  }
  if (arc->byteSize() != rows * width * sizeof(float)) {
    throw TextException(TextErrorCode::InferenceFailed, "s_arc size disagrees with its shape");
  }
  if (rel->shape().size() != 4 || static_cast<size_t>(rel->shape()[0]) != batch.size() ||
      static_cast<size_t>(rel->shape()[1]) != width || static_cast<size_t>(rel->shape()[2]) != width ||
      static_cast<size_t>(rel->shape()[3]) != relClasses_) {
    // A symbolic dimension means load() could not compare the count against
    // vocabs.json; this run is that comparison, so report the cause rather than
    // blaming the graph shape.
    if (rel->shape().size() == 4 && static_cast<size_t>(rel->shape()[3]) != relClasses_ && !relDeclared_) {
      throw TextException(TextErrorCode::ModelContractMismatch,
                          "s_rel returned " + std::to_string(rel->shape()[3]) + " relation classes but vocabs.json "
                              "declares " + std::to_string(relClasses_) +
                              "; the graph left this dimension symbolic, so it could not be checked at load");
    }
    throw TextException(TextErrorCode::InferenceFailed, "s_rel shape does not match the batch");
  }
  const size_t relStride = width * relClasses_;

  const core::Tensor* pos = nullptr;
  if (uposClasses_ != 0) {
    pos = selectOutput(outputs, session_->outputs(), kPosName);
    if (pos == nullptr || pos->shape().size() != 3 ||
        static_cast<size_t>(pos->shape()[0]) != batch.size() ||
        static_cast<size_t>(pos->shape()[1]) != width ||
        static_cast<size_t>(pos->shape()[2]) != uposClasses_) {
      if (pos != nullptr && pos->shape().size() == 3 && static_cast<size_t>(pos->shape()[2]) != uposClasses_ &&
          !uposDeclared_) {
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "s_pos returned " + std::to_string(pos->shape()[2]) + " UPOS classes but vocabs.json "
                                "declares " + std::to_string(uposClasses_) +
                                "; the graph left this dimension symbolic, so it could not be checked at load");
      }
      throw TextException(TextErrorCode::InferenceFailed, "s_pos shape does not match the batch");
    }
  }

  const float* arcData = static_cast<const float*>(arc->data());
  const float* relData = static_cast<const float*>(rel->data());
  const float* posData = pos != nullptr ? static_cast<const float*>(pos->data()) : nullptr;

  for (size_t b = 0; b < batch.size(); ++b) {
    const DependencySentence& sentence = batch[b].sentence;
    const size_t n = sentence.tokens.size();

    std::vector<float> arcScores(n * (n + 1));
    std::vector<float> relScores(n * (n + 1) * relClasses_);
    std::vector<std::int32_t> uposIds;
    uposIds.reserve(n);

    for (size_t i = 0; i < n; ++i) {
      const float* source = arcData + (b * width + i + 1) * width;
      std::copy(source, source + n + 1, arcScores.begin() + static_cast<std::ptrdiff_t>(i * (n + 1)));
      const float* relSource = relData + (b * width + i + 1) * relStride;
      std::copy(relSource, relSource + (n + 1) * relClasses_,
                relScores.begin() + static_cast<std::ptrdiff_t>(i * (n + 1) * relClasses_));
      if (posData != nullptr) {
        const float* posRow = posData + (b * width + i + 1) * uposClasses_;
        uposIds.push_back(static_cast<std::int32_t>(
            std::max_element(posRow, posRow + uposClasses_) - posRow));
      }
    }

    DependencyDecodeResult decoded =
        decodeDependencySentence(sentence, arcScores, {}, posData != nullptr ? &uposIds : nullptr,
                                 labels_, options_.maxTokens,
                                 relClasses_ != 0 ? &relScores : nullptr);
    switch (decoded.status) {
      case DependencyDecodeStatus::Ok:
        break;
      case DependencyDecodeStatus::LabelOutOfRange:
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "the model emitted a label id outside the label resource");
      case DependencyDecodeStatus::TokenLimitExceeded:
        throw TextException(TextErrorCode::InputTooLong, "sentence exceeds maxTokens");
      case DependencyDecodeStatus::EmptySentence:
        continue;
      case DependencyDecodeStatus::ShapeMismatch:
      case DependencyDecodeStatus::NoValidHead:
        throw TextException(TextErrorCode::InferenceFailed, "dependency decoding failed");
    }
    out[batch[b].text].push_back(std::move(decoded.tree));
  }
}

std::vector<core::ExecutionEvidence> DependencyParserEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}
