#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "NgramTypes.hpp"

namespace nitro::onnx::text {

class NgramTokenizer;

/**
 * Runtime scorer over an NGM1 file (§5.9). Backoff is strict ARPA: look up the
 * longest suffix, add the n-gram log10 when present, otherwise add the suffix's
 * bow and shorten; interpolation is explicitly out of contract.
 */
class NgramScoringEngine {
 public:
  static NgramStatus create(std::string_view bytes, const NgramTokenizer& tokenizer,
                            std::unique_ptr<NgramScoringEngine>& out, std::string* error);

  /** `score(history, next)` with OOV normalisation applied to both sides. */
  float score(const std::vector<std::string>& history, const std::string& next) const;

  /** Convenience for multi-token candidates: `h` advances token by token. */
  float scoreSequence(const std::vector<std::string>& history,
                      const std::vector<std::string>& tokens) const;

  std::vector<float> scoreMany(const std::vector<std::vector<std::string>>& histories,
                               const std::vector<std::string>& next) const;

  int order() const { return model_.order; }
  std::size_t vocabSize() const { return model_.vocabSize; }
  const NgramModel& model() const { return model_; }

 private:
  std::uint32_t idOf(const std::string& token) const;
  float unigramLog10(std::uint32_t id) const;
  bool unigramBow(std::uint32_t id, float& bow) const;
  bool bigram(std::uint32_t ctx0, std::uint32_t id, float& log10, float& bow, bool& hasBow) const;
  bool trigram(std::uint32_t ctx0, std::uint32_t ctx1, std::uint32_t id, float& log10) const;

  NgramModel model_;
  std::unordered_map<std::string, std::uint32_t> ids_;
};

}
