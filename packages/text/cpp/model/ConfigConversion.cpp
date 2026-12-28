#include "ConfigConversion.hpp"

#include <cmath>
#include <limits>

#include "EpTextGuard.hpp"
#include "TextErrors.hpp"

namespace nitro::onnx::text {

namespace spec = ::margelo::nitro::onnx::text;

namespace {

[[noreturn]] void invalid(const std::string& detail) {
  throw TextException(TextErrorCode::ConfigInvalid, detail);
}

size_t positiveInteger(double value, const char* name) {
  if (!std::isfinite(value) || value < 1.0 || value > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
      value != std::trunc(value)) {
    invalid(std::string(name) + " must be a positive integer");
  }
  return static_cast<size_t>(value);
}

int threadCount(const std::optional<double>& value, const char* name) {
  if (!value.has_value()) return 0;
  const double v = value.value();
  if (!std::isfinite(v) || v < 0.0 || v > static_cast<double>(std::numeric_limits<int>::max()) ||
      v != std::trunc(v)) {
    invalid(std::string(name) + " must be a non-negative integer");
  }
  return static_cast<int>(v);
}

TaskKind taskFromSpec(spec::TextTask task) {
  switch (task) {
    case spec::TextTask::EMBEDDING: return TaskKind::Embedding;
    case spec::TextTask::CLASSIFICATION: return TaskKind::Classification;
    case spec::TextTask::NER: return TaskKind::Ner;
    case spec::TextTask::POS: return TaskKind::Pos;
    case spec::TextTask::RERANK: return TaskKind::Rerank;
    case spec::TextTask::NLI: return TaskKind::Nli;
  }
  invalid("unknown task");
}

Pooling poolingFromSpec(const std::optional<spec::PoolingKind>& pooling) {
  if (!pooling.has_value()) return Pooling::None;
  switch (pooling.value()) {
    case spec::PoolingKind::NONE: return Pooling::None;
    case spec::PoolingKind::CLS: return Pooling::Cls;
    case spec::PoolingKind::MEAN: return Pooling::Mean;
    case spec::PoolingKind::MAX: return Pooling::Max;
  }
  invalid("unknown pooling");
}

Activation activationFromSpec(const std::optional<spec::ActivationKind>& activation) {
  if (!activation.has_value()) return Activation::Softmax;
  switch (activation.value()) {
    case spec::ActivationKind::NONE: return Activation::None;
    case spec::ActivationKind::SOFTMAX: return Activation::Softmax;
    case spec::ActivationKind::SIGMOID: return Activation::Sigmoid;
  }
  invalid("unknown activation");
}

ScoreMode scoreModeFromSpec(spec::ScoreMode mode) {
  switch (mode) {
    case spec::ScoreMode::LOGIT: return ScoreMode::Logit;
    case spec::ScoreMode::SIGMOID: return ScoreMode::Sigmoid;
    case spec::ScoreMode::SOFTMAX1: return ScoreMode::Softmax1;
  }
  invalid("unknown scoreMode");
}

TypeIdsMode typeIdsModeFromSpec(const std::optional<spec::TypeIdsMode>& mode) {
  if (!mode.has_value()) return TypeIdsMode::None;
  switch (mode.value()) {
    case spec::TypeIdsMode::NONE: return TypeIdsMode::None;
    case spec::TypeIdsMode::ZEROS: return TypeIdsMode::Zeros;
    case spec::TypeIdsMode::AUTO: return TypeIdsMode::Auto;
  }
  invalid("unknown typeIds mode");
}

::nitro_onnx::core::DType dtypeFromSpec(spec::ModelDType dtype) {
  switch (dtype) {
    case spec::ModelDType::FLOAT32: return ::nitro_onnx::core::DType::Float32;
    case spec::ModelDType::FLOAT16: return ::nitro_onnx::core::DType::Float16;
    case spec::ModelDType::INT8: return ::nitro_onnx::core::DType::Int8;
    case spec::ModelDType::INT32: return ::nitro_onnx::core::DType::Int32;
    case spec::ModelDType::INT64: return ::nitro_onnx::core::DType::Int64;
  }
  invalid("unknown dtype");
}

::nitro_onnx::core::EpPreference epPreferenceFromSpec(const spec::EpPreference& source) {
  if (source.name.empty()) invalid("executionProviders entry has an empty provider name");
  ::nitro_onnx::core::EpPreference native;
  native.name = source.name;
  native.required = source.required.value_or(false);
  for (const auto& option : source.options.value_or(std::vector<spec::ProviderOption>{})) {
    if (option.key.empty()) invalid("provider option has an empty key");
    native.options.push_back({option.key, option.value});
  }
  return native;
}

std::vector<::nitro_onnx::core::EpPreference> convertEpPreferences(
    const std::optional<std::vector<spec::EpPreference>>& list,
    const std::optional<std::string>& provider,
    std::vector<ExcludedProvider>* excluded) {
  std::vector<::nitro_onnx::core::EpPreference> result;
  // A non-empty list was supplied, even if the guard strips every entry: the
  // shorthand must not take over in that case. Only an absent or explicitly
  // empty list falls back to the `provider` shorthand.
  const bool listSupplied = list.has_value() && !list->empty();
  if (list.has_value()) {
    for (const spec::EpPreference& preference : list.value()) {
      if (isXnnpackEp(preference.name)) {
        if (excluded != nullptr) excluded->push_back(excludedEntry(preference.name));
        continue;
      }
      result.push_back(epPreferenceFromSpec(preference));
    }
  }
  if (!listSupplied && provider.has_value() && !provider->empty()) {
    if (isXnnpackEp(*provider)) {
      if (excluded != nullptr) excluded->push_back(excludedEntry(*provider));
    } else {
      result.push_back(::nitro_onnx::core::EpPreference{*provider, false, {}});
    }
  }
  return result;
}

}  // namespace

std::vector<::nitro_onnx::core::EpPreference> epPreferencesFromSpec(
    const std::optional<std::vector<spec::EpPreference>>& list,
    const std::optional<std::string>& provider,
    std::vector<ExcludedProvider>* excluded) {
  return convertEpPreferences(list, provider, excluded);
}

std::pair<int, int> threadCountsFromSpec(
    const std::optional<double>& intraOpThreads,
    const std::optional<double>& interOpThreads) {
  return {threadCount(intraOpThreads, "intraOpThreads"),
          threadCount(interOpThreads, "interOpThreads")};
}

ModelConfig modelConfigFromSpec(const spec::TextModelConfig& source) {
  ModelConfig config;
  config.task = taskFromSpec(source.task);

  config.inputIds = source.inputs.inputIds;
  config.attentionMask = source.inputs.attentionMask.value_or("");
  config.typeIds = source.inputs.typeIds.value_or("");
  config.tokenEmbeddings = source.outputs.tokenEmbeddings.value_or("");
  config.pooledEmbedding = source.outputs.pooledEmbedding.value_or("");
  config.logits = source.outputs.logits.value_or("");

  config.pooling = poolingFromSpec(source.pooling);
  config.normalize = source.normalize.value_or(true);
  config.activation = activationFromSpec(source.activation);

  if (source.prefix.has_value()) {
    config.prefixDefault = source.prefix->common.value_or("");
    config.prefixQuery = source.prefix->query.value_or("");
    config.prefixPassage = source.prefix->passage.value_or("");
  }

  if (source.scoreMode.has_value()) {
    config.hasScoreMode = true;
    config.scoreMode = scoreModeFromSpec(source.scoreMode.value());
  }
  if (source.tokenizer.has_value()) {
    config.typeIdsMode = typeIdsModeFromSpec(source.tokenizer.value().typeIds);
  }

  config.id2label = source.id2label.value_or(std::vector<std::string>{});
  if (source.labelScheme.has_value()) {
    config.labelScheme = source.labelScheme.value() == spec::NerLabelScheme::BIOES ? NerLabelScheme::Bioes
                                                                                   : NerLabelScheme::Bio;
  }
  if (source.tagset.has_value()) {
    config.tagset = source.tagset.value() == spec::PosScheme::PENN ? PosScheme::Penn : PosScheme::Ud;
  }
  if (source.premiseSide.has_value()) {
    config.premiseSide = source.premiseSide.value() == spec::PremiseSide::SECOND ? PremiseSide::Second
                                                                                : PremiseSide::First;
  }
  if (source.truncation.has_value()) {
    config.truncate = source.truncation.value() == spec::Truncation::LONGEST;
  }

  config.maxBatchSize = positiveInteger(source.maxBatchSize, "maxBatchSize");
  if (source.maxSequenceLength.has_value()) {
    config.maxSequenceLength = positiveInteger(source.maxSequenceLength.value(), "maxSequenceLength");
  } else {
    config.maxSequenceLength = 0;
  }
  config.dynamicBatch = source.dynamicBatch;
  config.dynamicSequence = source.dynamicSequence;

  if (source.dtypeOverride.has_value()) {
    for (const spec::DtypeOverrideEntry& entry : source.dtypeOverride.value()) {
      if (entry.name.empty()) invalid("dtypeOverride entry has an empty tensor name");
      config.dtypeOverride[entry.name] = dtypeFromSpec(entry.dtype);
    }
  }

  // The executionProviders list wins; the `provider` shorthand fills in only
  // when no list was supplied. Mirrors vision's toCoreOptions precedence.
  config.executionProviders =
      convertEpPreferences(source.executionProviders, source.provider, &config.excludedProviders);

  config.intraOpThreads = threadCount(source.intraOpThreads, "intraOpThreads");
  config.interOpThreads = threadCount(source.interOpThreads, "interOpThreads");
  config.profilingFilePrefix = source.profilingFilePrefix;

  // Padding id comes from the tokenizer half of the config: the model task
  // pads, but the id is a tokenizer fact.
  if (source.tokenizer.has_value() && source.tokenizer.value().padding.tokenId.has_value()) {
    const double value = source.tokenizer.value().padding.tokenId.value();
    if (!std::isfinite(value) || value < 0.0 || value > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
        value != std::trunc(value)) {
      invalid("padding.tokenId must be a non-negative integer");
    }
    config.hasPadToken = true;
    config.padTokenId = static_cast<std::int32_t>(value);
  }

  return config;
}

}  // namespace nitro::onnx::text
