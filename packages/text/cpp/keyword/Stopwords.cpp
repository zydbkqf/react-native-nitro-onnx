#include "keyword/Stopwords.hpp"

#include <cctype>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

namespace {

std::string lowerAscii(std::string_view value) {
  std::string lower;
  lower.reserve(value.size());
  for (char c : value) {
    lower.push_back(c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c);
  }
  return lower;
}

}  // namespace

const std::unordered_set<std::string>& builtinStopwords() {
  static const std::unordered_set<std::string> kStopwords = {
      "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from",
      "had", "has", "have", "he", "her", "his", "i", "in", "is", "it", "its", "of",
      "on", "or", "she", "that", "the", "their", "them", "they", "this", "to", "was",
      "we", "were", "which", "will", "with", "you",
      "的", "了", "和", "是", "在", "就", "都", "而", "及", "与", "着", "或", "也", "不",
      "有", "这", "那", "我", "你", "他", "她", "它", "们", "个", "上", "中", "下", "人",
  };
  return kStopwords;
}

bool parseStopwords(std::string_view bytes, std::unordered_set<std::string>& out,
                    size_t* errorByte) {
  if (validateUtf8(bytes, errorByte) != OffsetMapStatus::Ok) return false;

  out.clear();
  size_t pos = 0;
  while (pos <= bytes.size()) {
    const size_t newline = bytes.find('\n', pos);
    const size_t end = newline == std::string_view::npos ? bytes.size() : newline;
    std::string_view line = bytes.substr(pos, end - pos);
    pos = end + 1;

    size_t start = 0;
    size_t stop = line.size();
    while (start < stop && std::isspace(static_cast<unsigned char>(line[start])) != 0) ++start;
    while (stop > start && std::isspace(static_cast<unsigned char>(line[stop - 1])) != 0) --stop;
    line = line.substr(start, stop - start);
    if (line.empty() || line[0] == '#') continue;

    std::string term = lowerAscii(line);
    out.insert(std::move(term));
  }
  return true;
}

}  // namespace nitro::onnx::text
