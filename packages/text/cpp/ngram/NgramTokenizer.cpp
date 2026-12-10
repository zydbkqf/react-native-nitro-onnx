#include "NgramTokenizer.hpp"

#include <fstream>
#include <sstream>

#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"
#if NITRO_ONNX_TEXT_HAS_JIEBA
#include "jieba/jieba_adapter.hpp"
#endif

namespace nitro::onnx::text {
namespace {

constexpr const char* kSplitterVersion = "word-splitter-v1";
constexpr const char* kCharVersion = "v1";
constexpr const char* kJiebaVersion = "cppjieba-vendored-1";

std::string readAll(const std::string& path, bool& ok) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    ok = false;
    return std::string();
  }
  std::ostringstream buffer;
  buffer << in.rdbuf();
  ok = true;
  return buffer.str();
}

NgramStatus fail(NgramStatus status, std::string* error, const std::string& detail) {
  if (error) *error = detail;
  return status;
}

void splitCodePoints(std::string_view text, std::vector<std::string>& out) {
  size_t pos = 0;
  while (pos < text.size()) {
    const unsigned char lead = static_cast<unsigned char>(text[pos]);
    size_t length = 1;
    if (lead < 0x80) {
      length = 1;
    } else if ((lead & 0xe0) == 0xc0) {
      length = 2;
    } else if ((lead & 0xf0) == 0xe0) {
      length = 3;
    } else {
      length = 4;
    }
    out.emplace_back(text.substr(pos, length));
    pos += length;
  }
}

}  // namespace

NgramStatus NgramTokenizer::create(NgramTokenization tokenization, const std::string& language,
                                   JiebaSegmenter* jieba, const NgramJiebaPaths& paths,
                                   std::unique_ptr<NgramTokenizer>& out, std::string* error) {
  auto tokenizer = std::make_unique<NgramTokenizer>();
  tokenizer->tokenization_ = tokenization;
  tokenizer->jieba_ = jieba;

  switch (tokenization) {
    case NgramTokenization::Word:
      tokenizer->declared_ = "word:" + language;
      tokenizer->fingerprint_ =
          ngramFnv1a64Hex(ngramFingerprintCanonical(tokenization, language, kSplitterVersion, "", "", "", ""));
      break;
    case NgramTokenization::Char:
      tokenizer->declared_ = "char";
      tokenizer->fingerprint_ =
          ngramFnv1a64Hex(ngramFingerprintCanonical(tokenization, "", kCharVersion, "", "", "", ""));
      break;
    case NgramTokenization::JiebaWord: {
#if NITRO_ONNX_TEXT_HAS_JIEBA
      if (jieba == nullptr || !jieba->loaded()) {
        return fail(NgramStatus::FeatureUnavailable, error,
                    "tokenization 'jieba-word' needs the jieba component and a dictionary");
      }
      bool ok = false;
      std::string dict = readAll(paths.dict, ok);
      if (!ok) return fail(NgramStatus::FeatureUnavailable, error, "jieba dictionary is not readable");
      std::string hmm = readAll(paths.hmm, ok);
      if (!ok) return fail(NgramStatus::FeatureUnavailable, error, "jieba HMM model is not readable");
      std::string user = paths.userDict.empty() ? std::string() : readAll(paths.userDict, ok);
      if (!paths.userDict.empty() && !ok) {
        return fail(NgramStatus::FeatureUnavailable, error, "jieba user dictionary is not readable");
      }
      tokenizer->declared_ = "jieba-word";
      tokenizer->fingerprint_ =
          ngramFnv1a64Hex(ngramFingerprintCanonical(tokenization, "", "", kJiebaVersion, ngramFnv1a64Hex(dict),
                                                   ngramFnv1a64Hex(hmm),
                                                   paths.userDict.empty() ? std::string() : ngramFnv1a64Hex(user)));
#else
      return fail(NgramStatus::FeatureUnavailable, error,
                  "tokenization 'jieba-word' needs a build with NITRO_ONNX_TEXT_WITH_JIEBA");
#endif
      break;
    }
  }
  out = std::move(tokenizer);
  return NgramStatus::Ok;
}

NgramStatus NgramTokenizer::tokenize(std::string_view text, std::vector<std::string>& out,
                                     std::string* error) {
  out.clear();
  if (validateUtf8(text) != OffsetMapStatus::Ok) {
    return fail(NgramStatus::InvalidInput, error, "text is not valid UTF-8");
  }
  if (tokenization_ == NgramTokenization::Char) {
    splitCodePoints(text, out);
    return NgramStatus::Ok;
  }
  if (tokenization_ == NgramTokenization::Word) {
    WordSplitResult split = splitWords(text);
    if (split.status != WordSplitStatus::Ok) {
      return fail(NgramStatus::InvalidInput, error, "word splitter rejected the text");
    }
    out.reserve(split.tokens.size());
    for (const WordToken& token : split.tokens) out.push_back(token.text);
    return NgramStatus::Ok;
  }
#if NITRO_ONNX_TEXT_HAS_JIEBA
  if (jieba_ == nullptr) return fail(NgramStatus::FeatureUnavailable, error, "jieba is not available");
  JiebaResult segmented = jieba_->segment(text, true);
  if (segmented.status != JiebaStatus::Ok) {
    return fail(NgramStatus::InvalidInput, error, "jieba segmentation failed");
  }
  out.reserve(segmented.tokens.size());
  for (const SegToken& token : segmented.tokens) out.push_back(token.text);
  return NgramStatus::Ok;
#else
  return fail(NgramStatus::FeatureUnavailable, error, "jieba is not available");
#endif
}

}
