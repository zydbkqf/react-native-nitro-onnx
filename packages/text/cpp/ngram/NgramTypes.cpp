#include "NgramTypes.hpp"

#include <iomanip>
#include <sstream>

namespace nitro::onnx::text {

const char* ngramTokenizationName(NgramTokenization value) {
  switch (value) {
    case NgramTokenization::Word:
      return "word";
    case NgramTokenization::Char:
      return "char";
    case NgramTokenization::JiebaWord:
      return "jieba-word";
  }
  return "word";
}

bool parseNgramTokenization(const std::string& value, NgramTokenization& out) {
  if (value == "char") {
    out = NgramTokenization::Char;
    return true;
  }
  if (value == "jieba-word") {
    out = NgramTokenization::JiebaWord;
    return true;
  }
  if (value == "word:en" || value == "word:zh") {
    out = NgramTokenization::Word;
    return true;
  }
  return false;
}

const char* ngramFingerprintAlgo() { return "ngram-tokenizer-fingerprint-v1"; }

std::string ngramFnv1a64Hex(const std::string& bytes) {
  std::uint64_t hash = 0xcbf29ce484222325ull;
  for (char c : bytes) {
    hash ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));
    hash *= 0x100000001b3ull;
  }
  std::ostringstream out;
  out << std::hex << std::noshowbase << std::nouppercase << std::setw(16) << std::setfill('0') << hash;
  return out.str();
}

std::string ngramFingerprintCanonical(NgramTokenization tokenization, const std::string& language,
                                      const std::string& splitterVersion,
                                      const std::string& jiebaVersion,
                                      const std::string& dictHash,
                                      const std::string& hmmHash,
                                      const std::string& userDictHash) {
  std::ostringstream out;
  out << ngramFingerprintAlgo() << '\n';
  if (tokenization == NgramTokenization::Word) {
    out << "word:" << language << '\n';
    out << "splitter=" << splitterVersion << '\n';
  } else if (tokenization == NgramTokenization::Char) {
    out << "char\n";
    out << "char=" << splitterVersion << '\n';
  } else {
    out << "jieba-word\n";
    out << "jieba=" << jiebaVersion << '\n';
    out << "dict=" << dictHash << '\n';
    out << "hmm=" << hmmHash << '\n';
    out << "userDict=" << (userDictHash.empty() ? "-" : userDictHash) << '\n';
  }
  return out.str();
}

}
