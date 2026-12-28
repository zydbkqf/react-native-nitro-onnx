#include "base/sentence_break.hpp"

#include <utf8proc.h>

#include <limits>

namespace nitro::onnx::text {
namespace {

enum class Cls { Other, Upper, Lower, Numeric, ATerm, STerm, SContinue, Close, Sp, ParaSep, Extend, Format };

struct Char {
  int32_t cp = 0;
  int32_t utf16Start = 0;
  int32_t utf16End = 0;
  Cls cls = Cls::Other;
  bool isCr = false;
  bool isLf = false;
};

constexpr bool isSat(Cls c) { return c == Cls::STerm || c == Cls::ATerm; }

// Deterministic sets from §4.7; no \p{Sentence_Break} table, no isspace().
Cls explicitClass(int32_t cp) {
  switch (cp) {
    case 0x002E: case 0xFF0E: return Cls::ATerm;
    case 0x0021: case 0x003F: case 0x3002: case 0xFF01: case 0xFF1F: case 0x2026: return Cls::STerm;
    case 0x002C: case 0x003A: case 0x003B: case 0x3001:
    case 0xFF0C: case 0xFF1A: case 0xFF1B: return Cls::SContinue;
    case 0x0022: case 0x0027: case 0x0029: case 0x005D: case 0x007D: case 0x00BB:
    case 0x2019: case 0x201D: case 0x203A: case 0x3009: case 0x300B: case 0x300D:
    case 0x300F: case 0x3011: case 0x3015: case 0x3017: case 0x3019: case 0x301B:
    case 0xFF09: case 0xFF3D: case 0xFF5D: case 0xFF60: return Cls::Close;
    case 0x000A: return Cls::ParaSep;
    case 0x000D: return Cls::ParaSep;
    case 0x0085: case 0x2028: case 0x2029: return Cls::ParaSep;
    // U+0009 TAB, U+000B VT, U+000C FF, U+0020 SP, U+00A0 NBSP, U+1680,
    // U+2000..U+200A, U+202F, U+205F, U+3000. U+200B is deliberately absent.
    case 0x0009: case 0x000B: case 0x000C: case 0x0020: case 0x00A0: case 0x1680:
    case 0x202F: case 0x205F: case 0x3000: return Cls::Sp;
    default: break;
  }
  if (cp >= 0x2000 && cp <= 0x200A) return Cls::Sp;
  return Cls::Other;
}

Cls classify(int32_t cp) {
  Cls explicitOne = explicitClass(cp);
  if (explicitOne != Cls::Other) return explicitOne;

  const utf8proc_property_t* p = utf8proc_get_property(cp);
  if (p->boundclass == UTF8PROC_BOUNDCLASS_EXTEND ||
      p->category == UTF8PROC_CATEGORY_MN || p->category == UTF8PROC_CATEGORY_ME) {
    return Cls::Extend;
  }
  if (p->category == UTF8PROC_CATEGORY_CF) {
    // ZWNJ / ZWJ stay unknown so emoji sequences are not swallowed.
    if (cp == 0x200C || cp == 0x200D) return Cls::Other;
    return Cls::Format;
  }
  switch (p->category) {
    case UTF8PROC_CATEGORY_LU: return Cls::Upper;
    case UTF8PROC_CATEGORY_LL: return Cls::Lower;
    case UTF8PROC_CATEGORY_ND: return Cls::Numeric;
    default: return Cls::Other;
  }
}

bool decodeUtf8(std::string_view text, std::vector<Char>& out, size_t& errorByte) {
  out.clear();
  int32_t utf16Pos = 0;
  size_t i = 0;
  const size_t n = text.size();

  while (i < n) {
    const unsigned char b0 = static_cast<unsigned char>(text[i]);
    size_t len = 0;
    int32_t cp = 0;

    if (b0 < 0x80) {
      len = 1;
      cp = b0;
    } else if (b0 >= 0xC2 && b0 <= 0xDF) {
      len = 2;
      cp = b0 & 0x1F;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
      len = 3;
      cp = b0 & 0x0F;
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
      len = 4;
      cp = b0 & 0x07;
    } else {
      errorByte = i;
      return false;
    }
    if (i + len > n) {
      errorByte = i;
      return false;
    }
    for (size_t k = 1; k < len; ++k) {
      const unsigned char bk = static_cast<unsigned char>(text[i + k]);
      if ((bk & 0xC0) != 0x80) {
        errorByte = i;
        return false;
      }
      cp = (cp << 6) | (bk & 0x3F);
    }
    // Reject overlong forms, encoded surrogates and > U+10FFFF.
    if ((len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
        (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
      errorByte = i;
      return false;
    }
    if (cp > std::numeric_limits<int32_t>::max()) {
      errorByte = i;
      return false;
    }

    Char c;
    c.cp = cp;
    c.isCr = cp == 0x000D;
    c.isLf = cp == 0x000A;
    c.cls = classify(cp);
    c.utf16Start = utf16Pos;
    const int32_t unitWidth = (cp > 0xFFFF) ? 2 : 1;
    // Guard before the add: a multi-gigabyte input would otherwise wrap the
    // signed counter negative and only be caught after the overflow.
    if (utf16Pos > std::numeric_limits<int32_t>::max() - unitWidth) {
      errorByte = i;
      return false;
    }
    utf16Pos += unitWidth;
    c.utf16End = utf16Pos;
    out.push_back(c);
    i += len;
  }
  return true;
}

// SB6 / SB7 / SB8 / SB8a / SB9 / SB10 / SB11 evaluated on significant chars.
bool breakBetween(const std::vector<Char>& cps, const std::vector<size_t>& sig, size_t k) {
  const Cls prev = cps[sig[k - 1]].cls;
  const Cls cur = cps[sig[k]].cls;

  // SB6
  if (prev == Cls::ATerm && cur == Cls::Numeric) return false;
  // SB7: (Upper | Lower) ATerm x Upper
  if (prev == Cls::ATerm && cur == Cls::Upper && k >= 2) {
    const Cls before = cps[sig[k - 2]].cls;
    if (before == Cls::Upper || before == Cls::Lower) return false;
  }
  // SB8: ATerm Close* Sp* x (not-OLetter/Upper/Lower/ParaSep/SATerm)* Lower
  if (cur == Cls::Lower) {
    size_t j = k - 1;
    bool stoppedByOther = false;
    for (;;) {
      const Cls c = cps[sig[j]].cls;
      if (c == Cls::Upper || c == Cls::Lower || c == Cls::ParaSep || isSat(c) || c == Cls::Other) {
        stoppedByOther = true;
        break;
      }
      if (j == 0) break;
      --j;
    }
    if (stoppedByOther && cps[sig[j]].cls == Cls::ATerm) return false;
  }
  // SB8a: SATerm Close* Sp* x (SContinue | SATerm). Right-to-left the gap is
  // Sp* then Close*, so the two runs are walked as ordered phases rather than
  // an arbitrary Close/Sp mix.
  if (cur == Cls::SContinue || isSat(cur)) {
    size_t j = k - 1;
    while (cps[sig[j]].cls == Cls::Sp) {
      if (j == 0) break;
      --j;
    }
    while (cps[sig[j]].cls == Cls::Close) {
      if (j == 0) break;
      --j;
    }
    if (isSat(cps[sig[j]].cls)) return false;
  }
  // SB9: SATerm Close* x (Close | Sp | ParaSep)
  if (cur == Cls::Close || cur == Cls::Sp || cur == Cls::ParaSep) {
    size_t j = k - 1;
    while (cps[sig[j]].cls == Cls::Close) {
      if (j == 0) break;
      --j;
    }
    if (isSat(cps[sig[j]].cls)) return false;
  }
  // SB10: SATerm Close* Sp* x (Sp | ParaSep). Right-to-left the gap is Sp* then
  // Close*, walked as ordered phases like SB8a rather than an arbitrary mix.
  if (cur == Cls::Sp || cur == Cls::ParaSep) {
    size_t j = k - 1;
    while (cps[sig[j]].cls == Cls::Sp) {
      if (j == 0) break;
      --j;
    }
    while (cps[sig[j]].cls == Cls::Close) {
      if (j == 0) break;
      --j;
    }
    if (isSat(cps[sig[j]].cls)) return false;
  }
  // SB11: SATerm Close* Sp* ParaSep? divide.
  size_t j = k - 1;
  while (cps[sig[j]].cls == Cls::ParaSep) {
    if (j == 0) break;
    --j;
  }
  while (cps[sig[j]].cls == Cls::Sp) {
    if (j == 0) break;
    --j;
  }
  while (cps[sig[j]].cls == Cls::Close) {
    if (j == 0) break;
    --j;
  }
  if (isSat(cps[sig[j]].cls)) return true;

  // SB998: otherwise do not break.
  return false;
}

// P1-E7: a period that UAX #29 would break on is suppressed when the word right
// before it is a listed abbreviation. Only '.' entries are supported in v1;
// matching is case-insensitive and ignores trailing periods.
bool abbreviationSuppresses(const std::vector<Char>& cps, const std::vector<size_t>& sig, size_t k,
                            const AbbreviationDictionary& dict, std::string_view language) {
  size_t j = k - 1;
  while (j > 0) {
    const Cls c = cps[sig[j]].cls;
    if (c == Cls::Sp || c == Cls::Close) {
      --j;
      continue;
    }
    break;
  }
  if (cps[sig[j]].cls != Cls::ATerm) return false;

  std::vector<int32_t> wordCps;
  size_t t = j;
  while (t > 0) {
    const Char& ch = cps[sig[t - 1]];
    const bool wordChar = ch.cls == Cls::Upper || ch.cls == Cls::Lower || ch.cls == Cls::Numeric;
    if (!wordChar && ch.cp != '.' && ch.cp != '\'') break;
    wordCps.push_back(ch.cp);
    --t;
  }
  if (wordCps.empty()) return false;

  std::string token;
  token.reserve(wordCps.size() * 3);
  for (auto it = wordCps.rbegin(); it != wordCps.rend(); ++it) {
    const int32_t cp = *it;
    if (cp < 0x80) {
      token.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      token.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      token.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      token.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      token.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      token.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      token.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      token.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      token.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      token.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return dict.shouldSuppress(token, language);
}

}  // namespace

SentenceBreakResult splitSentences(std::string_view utf8) {
  return splitSentences(utf8, SentenceBreakOptions{});
}

SentenceBreakResult splitSentences(std::string_view utf8, const SentenceBreakOptions& options) {
  SentenceBreakResult result;

  std::vector<Char> cps;
  size_t errorByte = 0;
  if (!decodeUtf8(utf8, cps, errorByte)) {
    result.status = SentenceBreakStatus::InvalidUtf8;
    result.errorByte = errorByte;
    return result;
  }
  if (cps.empty()) return result;

  for (const Char& c : cps) {
    if (c.utf16End < c.utf16Start) {
      result.status = SentenceBreakStatus::OffsetOverflow;
      return result;
    }
  }

  std::vector<size_t> sig;
  sig.reserve(cps.size());
  for (size_t i = 0; i < cps.size(); ++i) {
    if (cps[i].cls != Cls::Extend && cps[i].cls != Cls::Format) sig.push_back(i);
  }
  if (sig.empty()) return result;

  std::vector<size_t> breakCp;  // first code point index of each new sentence
  const bool useAbbreviations =
      options.abbreviations != nullptr && !options.abbreviations->empty();
  for (size_t k = 1; k < sig.size(); ++k) {
    const Char& prev = cps[sig[k - 1]];
    const Char& cur = cps[sig[k]];
    bool doBreak;
    if (prev.isCr && cur.isLf) {
      doBreak = false;  // SB3
    } else if (prev.cls == Cls::ParaSep) {
      doBreak = true;  // SB4
    } else {
      doBreak = breakBetween(cps, sig, k);
    }
    if (doBreak && useAbbreviations && prev.cls != Cls::ParaSep &&
        abbreviationSuppresses(cps, sig, k, *options.abbreviations, options.language)) {
      doBreak = false;
    }
    if (doBreak) breakCp.push_back(sig[k]);
  }

  // Emit spans, trimming inter-sentence whitespace.
  auto emit = [&](size_t begin, size_t end) {
    while (begin < end && (cps[begin].cls == Cls::Sp || cps[begin].cls == Cls::ParaSep)) ++begin;
    while (end > begin && (cps[end - 1].cls == Cls::Sp || cps[end - 1].cls == Cls::ParaSep)) --end;
    if (begin >= end) return;
    SentenceSpan s;
    s.start = cps[begin].utf16Start;
    s.end = cps[end - 1].utf16End;
    result.spans.push_back(s);
  };

  size_t begin = 0;
  for (const size_t b : breakCp) {
    emit(begin, b);
    begin = b;
  }
  emit(begin, cps.size());
  return result;
}

}  // namespace nitro::onnx::text
