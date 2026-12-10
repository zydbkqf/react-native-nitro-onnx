#pragma once

// Bridge between the nitrogen-generated n-gram enums and the internal engine.
// Only Nitro objects include this: the pure ngram library never sees generated
// headers, so desktop tests stay independent of NitroModules.

#include "NgramTokenization.hpp"
#include "TextErrors.hpp"
#include "ngram/NgramTypes.hpp"

namespace nitro::onnx::text {

inline bool isJiebaTokenization(::margelo::nitro::onnx::text::NgramTokenization value) {
  return value == ::margelo::nitro::onnx::text::NgramTokenization::JIEBA_WORD;
}

inline bool isWordTokenization(::margelo::nitro::onnx::text::NgramTokenization value) {
  return value == ::margelo::nitro::onnx::text::NgramTokenization::WORD_EN ||
         value == ::margelo::nitro::onnx::text::NgramTokenization::WORD_ZH;
}

inline NgramTokenization toInternalTokenization(::margelo::nitro::onnx::text::NgramTokenization value) {
  using Public = ::margelo::nitro::onnx::text::NgramTokenization;
  switch (value) {
    case Public::WORD_EN:
    case Public::WORD_ZH:
      return NgramTokenization::Word;
    case Public::CHAR:
      return NgramTokenization::Char;
    case Public::JIEBA_WORD:
      return NgramTokenization::JiebaWord;
  }
  return NgramTokenization::Word;
}

inline const char* tokenizationLanguage(::margelo::nitro::onnx::text::NgramTokenization value) {
  return value == ::margelo::nitro::onnx::text::NgramTokenization::WORD_ZH ? "zh" : "en";
}

inline const char* tokenizationDeclared(::margelo::nitro::onnx::text::NgramTokenization value) {
  using Public = ::margelo::nitro::onnx::text::NgramTokenization;
  switch (value) {
    case Public::WORD_EN:
      return "word:en";
    case Public::WORD_ZH:
      return "word:zh";
    case Public::CHAR:
      return "char";
    case Public::JIEBA_WORD:
      return "jieba-word";
  }
  return "word:en";
}

/** Maps an engine status to the public code; `detail` is the engine message. */
inline TextErrorCode ngramErrorCode(NgramStatus status) {
  switch (status) {
    case NgramStatus::Ok:
      return TextErrorCode::InvalidInput;
    case NgramStatus::ModelLoadFailed:
      return TextErrorCode::ModelLoadFailed;
    case NgramStatus::ContractMismatch:
      return TextErrorCode::ModelContractMismatch;
    case NgramStatus::FeatureUnavailable:
      return TextErrorCode::FeatureUnavailable;
    case NgramStatus::InvalidInput:
      return TextErrorCode::InvalidInput;
  }
  return TextErrorCode::InferenceFailed;
}

}
