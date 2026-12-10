#include "jieba/jieba_adapter.hpp"

#include <fstream>
#include <optional>
#include <utility>

#include "cppjieba/DictTrie.hpp"
#include "cppjieba/HMMModel.hpp"
#include "cppjieba/MixSegment.hpp"

namespace nitro::onnx::text {
namespace {

// cppjieba speaks std::string and throws nothing: an unreadable dictionary is
// fatal inside the library (limonp XCHECK exits the process), so every path is
// checked here before the loader ever sees it.
bool readable(const std::string& path) {
  if (path.empty()) return false;
  std::ifstream probe(path, std::ios::binary);
  return probe.good();
}

}  // namespace

struct JiebaSegmenter::Impl {
  std::optional<cppjieba::DictTrie> dict;
  std::optional<cppjieba::HMMModel> model;
  std::optional<cppjieba::MixSegment> segmenter;
};

JiebaSegmenter::JiebaSegmenter() : impl_(std::make_unique<Impl>()) {}
JiebaSegmenter::~JiebaSegmenter() = default;

bool JiebaSegmenter::loaded() const { return impl_->segmenter.has_value(); }

JiebaResult JiebaSegmenter::load(const std::string& dictPath,
                                const std::string& hmmPath,
                                const std::string& userDictPath) {
  JiebaResult result;
  impl_->segmenter.reset();
  impl_->model.reset();
  impl_->dict.reset();

  if (!readable(dictPath)) {
    result.status = JiebaStatus::DictLoadFailed;
    return result;
  }
  if (!readable(hmmPath)) {
    result.status = JiebaStatus::HmmLoadFailed;
    return result;
  }
  if (!userDictPath.empty() && !readable(userDictPath)) {
    result.status = JiebaStatus::UserDictLoadFailed;
    return result;
  }

  impl_->dict.emplace(dictPath, userDictPath);
  impl_->model.emplace(hmmPath);
  impl_->segmenter.emplace(&*impl_->dict, &*impl_->model);
  return result;
}

JiebaResult JiebaSegmenter::segment(std::string_view input, bool hmm) {
  JiebaResult result;
  if (!loaded()) {
    // Callers gate this on `loaded()`; reaching here is a binding bug.
    result.status = JiebaStatus::DictLoadFailed;
    return result;
  }

  std::vector<std::pair<std::string, std::string>> tagged;
  impl_->segmenter->Tag(std::string(input), tagged);

  std::vector<ByteSpan> spans;
  spans.reserve(tagged.size());
  size_t cursor = 0;
  for (const auto& entry : tagged) {
    const std::string& word = entry.first;
    size_t at = input.find(word, cursor);
    if (at == std::string_view::npos) {
      result.status = JiebaStatus::InvalidUtf8Input;
      result.errorByte = cursor;
      result.tokens.clear();
      return result;
    }
    // cppjieba may drop separator runs it filtered out; the gap is not a word,
    // so the cursor jumps over it instead of inventing a token.
    cursor = at + word.size();
    spans.push_back(ByteSpan{at, cursor});
  }

  OffsetMapResult mapped = mapUtf8SpansToUtf16(input, spans);
  if (mapped.status != OffsetMapStatus::Ok) {
    result.status =
        mapped.status == OffsetMapStatus::InvalidUtf8
            ? JiebaStatus::InvalidUtf8Input
            : JiebaStatus::OffsetMismatch;
    result.errorByte = mapped.errorByte;
    result.tokens.clear();
    return result;
  }

  result.tokens.reserve(tagged.size());
  for (size_t i = 0; i < tagged.size(); ++i) {
    SegToken token;
    token.span = mapped.spans[i];
    token.text = std::move(tagged[i].first);
    token.tag = std::move(tagged[i].second);
    result.tokens.push_back(std::move(token));
  }
  return result;
}

}  // namespace nitro::onnx::text
