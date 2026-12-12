#include "morph/DicWordLexicon.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace nitro::onnx::text::morph {
namespace {

bool isAsciiLetter(char ch) { return ch >= 'a' && ch <= 'z'; }

/** Lowercased ASCII letters and inner hyphens; anything else is not a headword we can use. */
std::string normalizeHeadword(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (const char ch : raw) {
    if (ch >= 'A' && ch <= 'Z') {
      out.push_back(static_cast<char>(ch - 'A' + 'a'));
    } else if (isAsciiLetter(ch) || ch == '-') {
      out.push_back(ch);
    } else {
      // "0th", "12/..." and the flag block of "word/FL" all stop here.
      return {};
    }
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  if (out.empty() || out.front() == '-') return {};
  return out;
}

}  // namespace

std::shared_ptr<const DicWordLexicon> DicWordLexicon::fromDicBytes(std::string_view bytes) {
  auto lexicon = std::shared_ptr<DicWordLexicon>(new DicWordLexicon());
  // The file is one word per line and the first line is a count we do not need:
  // en_US declares 49,568 and carries 49,133 entries this build can use.
  lexicon->words_.reserve(bytes.size() / 11);

  size_t cursor = 0;
  bool firstLine = true;
  while (cursor < bytes.size()) {
    size_t end = bytes.find('\n', cursor);
    if (end == std::string_view::npos) end = bytes.size();
    std::string_view line = bytes.substr(cursor, end - cursor);
    cursor = end + 1;

    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) continue;
    if (firstLine) {
      firstLine = false;
      // A count line is all digits; treating a real word as the count would drop it.
      bool digitsOnly = true;
      for (const char ch : line) {
        if (ch < '0' || ch > '9') {
          digitsOnly = false;
          break;
        }
      }
      if (digitsOnly) continue;
    }

    // "word/FLAGS" - the slash and everything after it is affix data.
    const size_t slash = line.find('/');
    if (slash != std::string_view::npos) line = line.substr(0, slash);

    std::string word = normalizeHeadword(line);
    if (!word.empty()) lexicon->words_.insert(std::move(word));
  }

  if (lexicon->words_.empty()) return nullptr;
  return lexicon;
}

}  // namespace nitro::onnx::text::morph