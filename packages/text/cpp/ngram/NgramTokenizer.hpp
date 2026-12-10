#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "NgramTypes.hpp"

namespace nitro::onnx::text {

class JiebaSegmenter;

struct NgramJiebaPaths {
  std::string dict;
  std::string hmm;
  std::string userDict;
};

/**
 * Turns text into the token unit the model was built for (§3.10). The
 * fingerprint is derived from the same declaration, so a model and a tokenizer
 * only match when both the unit and the splitter/version agree.
 */
class NgramTokenizer {
 public:
  static NgramStatus create(NgramTokenization tokenization, const std::string& language,
                            JiebaSegmenter* jieba, const NgramJiebaPaths& paths,
                            std::unique_ptr<NgramTokenizer>& out, std::string* error);

  /** `word:en` / `word:zh` / `char` / `jieba-word`, exactly as metadata spells it. */
  const std::string& declared() const { return declared_; }
  const std::string& fingerprint() const { return fingerprint_; }
  NgramTokenization tokenization() const { return tokenization_; }

  NgramStatus tokenize(std::string_view text, std::vector<std::string>& out, std::string* error);

 private:
  NgramTokenization tokenization_ = NgramTokenization::Word;
  std::string declared_;
  std::string fingerprint_;
  JiebaSegmenter* jieba_ = nullptr;
};

}
