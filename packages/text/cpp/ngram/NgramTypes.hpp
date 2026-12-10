#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nitro::onnx::text {

/** §3.10 / §5.9: the unit a token covers, not a model family. */
enum class NgramTokenization { Word, Char, JiebaWord };

enum class NgramStatus {
  Ok,
  /** The file is not a valid NGM1 v1 document. */
  ModelLoadFailed,
  /** Structurally valid, but the caller's declaration disagrees with metadata. */
  ContractMismatch,
  /** The build lacks the component the declaration needs. */
  FeatureUnavailable,
  InvalidInput,
};

const char* ngramTokenizationName(NgramTokenization value);
/** `word:en` / `word:zh` / `char` / `jieba-word`; false for unknown strings. */
bool parseNgramTokenization(const std::string& value, NgramTokenization& out);

struct NgramUnigram {
  std::uint32_t id = 0;
  float log10 = 0.0f;
  float bow = 0.0f;
  bool hasBow = false;
};

struct NgramBigram {
  std::uint32_t ctx0 = 0;
  std::uint32_t id = 0;
  float log10 = 0.0f;
  float bow = 0.0f;
  bool hasBow = false;
};

struct NgramTrigram {
  std::uint32_t ctx0 = 0;
  std::uint32_t ctx1 = 0;
  std::uint32_t id = 0;
  float log10 = 0.0f;
  float bow = 0.0f;
  bool hasBow = false;
};

/**
 * NGM1 v1 in memory (§5.9). `vocab` is indexed by id; each n-gram table is
 * sorted by `(ctx…, id)` so lookups are binary searches, exactly as the format
 * requires.
 */
struct NgramModel {
  std::uint8_t order = 0;
  std::uint32_t vocabSize = 0;
  float unkLog10 = 0.0f;
  std::uint32_t unkId = 0;

  std::string tokenization;
  std::string fingerprint;
  std::string fingerprintAlgo;

  std::vector<std::string> vocab;
  std::vector<NgramUnigram> unigrams;
  std::vector<NgramBigram> bigrams;
  std::vector<NgramTrigram> trigrams;
};

/** 16 lowercase hex digits (FNV-1a 64), the only fingerprint encoding v1 uses. */
std::string ngramFnv1a64Hex(const std::string& bytes);
/** §5.9 canonical string; `dictHash` and friends are only read for jieba. */
std::string ngramFingerprintCanonical(NgramTokenization tokenization, const std::string& language,
                                      const std::string& splitterVersion,
                                      const std::string& jiebaVersion,
                                      const std::string& dictHash,
                                      const std::string& hmmHash,
                                      const std::string& userDictHash);
const char* ngramFingerprintAlgo();

}
