#include "rewrite/RewriteGuard.hpp"

namespace nitro::onnx::text {

namespace {

constexpr std::string_view kUtf8Ellipsis = "\xE2\x80\xA6";
constexpr std::size_t kNone = std::string_view::npos;

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Where a trailing ellipsis starts, or npos. Accepts U+2026 and a run of three or
// more ASCII dots, with or without spaces between them: `. . .` is how an author
// writes an ellipsis in running prose, and `...   ` is how a tokenizer emits one.
// Trailing whitespace is not part of the answer either way.
std::size_t trailingEllipsisStart(std::string_view text) {
  std::size_t end = text.size();
  while (end > 0 && isSpace(text[end - 1])) --end;
  if (end == 0) return kNone;

  if (end >= kUtf8Ellipsis.size() &&
      text.compare(end - kUtf8Ellipsis.size(), kUtf8Ellipsis.size(), kUtf8Ellipsis) == 0) {
    return end - kUtf8Ellipsis.size();
  }

  std::size_t index = end;
  std::size_t dots = 0;
  std::size_t start = kNone;
  while (index > 0) {
    if (text[index - 1] == '.') {
      ++dots;
      --index;
      start = index;
    } else if (dots > 0 && isSpace(text[index - 1])) {
      // Spaces between dots belong to the ellipsis; a space before the first dot
      // does not, so the loop stops at the word.
      --index;
    } else {
      break;
    }
  }
  return dots >= 3 ? start : kNone;
}

bool endsWithEllipsis(std::string_view text) { return trailingEllipsisStart(text) != kNone; }

// The source's sentence-final character, if it has one. Used to put back the
// punctuation the ellipsis stood in for: dropping the dots and nothing else
// would turn `him...` into `him`, which is a new defect rather than a fix.
char terminalPunctuation(std::string_view text) {
  for (std::size_t index = text.size(); index > 0; --index) {
    const char last = text[index - 1];
    if (isSpace(last)) continue;
    return (last == '.' || last == '!' || last == '?') ? last : '\0';
  }
  return '\0';
}

std::string stripTrailingEllipsis(std::string_view text, char sourceTerminal) {
  const std::size_t start = trailingEllipsisStart(text);
  std::string_view body = start == kNone ? text : text.substr(0, start);
  while (!body.empty() && isSpace(body.back())) body.remove_suffix(1);

  std::string result(body);
  // The ellipsis replaced the sentence's punctuation, so restore it unless the
  // remainder already ends in one.
  if (sourceTerminal != '\0' && !result.empty()) {
    const char last = result.back();
    if (last != '.' && last != '!' && last != '?') result.push_back(sourceTerminal);
  }
  return result;
}

}  // namespace

GuardedSentence guardRewriteOutput(std::string_view source, std::string candidate) {
  // The source ended in an ellipsis itself, so an ellipsis in the output is not
  // evidence of the artifact's defect.
  if (endsWithEllipsis(source) || !endsWithEllipsis(candidate)) {
    return GuardedSentence{std::move(candidate), RewriteOutputGuard::None};
  }

  std::string stripped = stripTrailingEllipsis(candidate, terminalPunctuation(source));
  // The model produced nothing but an ellipsis: there is no correction to show,
  // and an empty string is not an answer. Return the source, and still report the
  // guard so the caller is not told the model had nothing to change.
  if (stripped.empty()) {
    return GuardedSentence{std::string(source), RewriteOutputGuard::TrailingEllipsis};
  }
  return GuardedSentence{std::move(stripped), RewriteOutputGuard::TrailingEllipsis};
}

}  // namespace nitro::onnx::text