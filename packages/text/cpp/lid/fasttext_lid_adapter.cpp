#include "lid/fasttext_lid_adapter.hpp"

#include <cmath>
#include <sstream>
#include <utility>

#include "TextErrors.hpp"
#include "fasttext.h"

namespace nitro::onnx::text {

namespace {

const char* const kLabelPrefix = "__label__";

// fastText ships `__label__<iso639>` labels; the part after the prefix is
// already the BCP-47 primary subtag (`zh`, `en`, `als`, ...), so no table is
// needed. Anything that is not 2–3 lowercase letters falls back to the unknown
// code instead of pretending to know it (design §8.9).
std::string normalizeLabel(const std::string& label) {
  if (label.size() < 9 || label.compare(0, 9, kLabelPrefix) != 0) {
    return "und";
  }
  std::string code = label.substr(9);
  // Primary subtags never carry a script/region suffix here, but cutting at the
  // first separator keeps `en_GB`-style labels usable.
  const size_t separator = code.find('_');
  if (separator != std::string::npos) {
    code.resize(separator);
  }
  if (code.size() < 2 || code.size() > 3) {
    return "und";
  }
  for (char character : code) {
    if (character < 'a' || character > 'z') {
      return "und";
    }
  }
  return code;
}

}  // namespace

struct FasttextLidAdapter::Impl {
  fasttext::FastText model;
};

FasttextLidAdapter::~FasttextLidAdapter() = default;

std::unique_ptr<FasttextLidAdapter> FasttextLidAdapter::create(const std::string& modelBytes) {
  auto adapter = std::unique_ptr<FasttextLidAdapter>(new FasttextLidAdapter());
  adapter->impl_ = std::make_unique<Impl>();

  std::istringstream stream(modelBytes);
  try {
    // loadModel(std::istream&) starts right after the file signature, so the
    // magic/version header is consumed through the (locally public) check.
    if (!adapter->impl_->model.checkModel(stream)) {
      throw TextException(TextErrorCode::ModelLoadFailed, "model signature is not fastText");
    }
    adapter->impl_->model.loadModel(stream);
  } catch (const std::exception& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, std::string("fastText model rejected: ") + error.what());
  }
  // A supervised model is the only shape that can answer "which language"; a
  // word-vector model would load fine but predict nothing useful.
  const fasttext::Args args = adapter->impl_->model.getArgs();
  if (args.model != fasttext::model_name::sup) {
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "language detection needs a supervised fastText model (lid.176.ftz)");
  }
  return adapter;
}

std::vector<LanguagePrediction> FasttextLidAdapter::predict(const std::string& text, size_t topK) const {
  std::vector<LanguagePrediction> results;
  if (topK == 0) {
    return results;
  }

  std::unique_lock lock(mutex_);
  // predictLine consumes one line from the stream, so the text is handed over
  // with a trailing newline; the tokenizer treats it as an ordinary document.
  std::istringstream stream(text + "\n");
  std::vector<std::pair<fasttext::real, std::string>> raw;
  if (!impl_->model.predictLine(stream, raw, static_cast<int32_t>(topK), 0.0)) {
    return results;
  }

  results.reserve(raw.size());
  for (const auto& entry : raw) {
    LanguagePrediction prediction;
    prediction.code = normalizeLabel(entry.second);
    prediction.score = static_cast<double>(entry.first);
    results.push_back(std::move(prediction));
  }
  return results;
}

}  // namespace nitro::onnx::text
