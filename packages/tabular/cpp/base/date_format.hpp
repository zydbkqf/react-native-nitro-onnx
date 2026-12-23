#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace nitro::onnx::tabular::base {

// Tokens of the frozen minimal dateFormat dialect (design §5.6). The dialect
// is our own; there is no strftime compatibility layer.
enum class DateToken { Year, Month, Day, Hour, Minute, Second, Millis };

struct CompiledDateFormat {
  std::string format;
  std::vector<DateToken> tokens;
  // Literal segments, size = tokens.size() + 1, between/around the tokens.
  std::vector<std::string> literals;
  bool hasYear = false;
  bool hasMonth = false;
  bool hasDay = false;
  bool hasHour = false;
  bool hasMinute = false;
  bool hasSecond = false;
  bool hasMillis = false;
};

namespace detail {

constexpr int tokenWidth(DateToken t) {
  switch (t) {
    case DateToken::Year: return 4;
    case DateToken::Millis: return 3;
    default: return 2;
  }
}

constexpr bool digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace detail

// Compile and validate a dateFormat template. Returns nullopt when the template
// uses an unknown token, repeats a field, omits a required date field, or mixes
// time fields out of their group (§5.6 rules 2-4).
inline std::optional<CompiledDateFormat> compileDateFormat(std::string_view format) {
  CompiledDateFormat out;
  out.format = std::string(format);
  out.literals.emplace_back();

  auto mark = [&](DateToken t, bool& flag) -> bool {
    if (flag) return false;  // duplicated field
    flag = true;
    out.tokens.push_back(t);
    out.literals.emplace_back();
    return true;
  };

  size_t i = 0;
  while (i < format.size()) {
    if (format.substr(i, 4) == "YYYY") {
      if (!mark(DateToken::Year, out.hasYear)) return std::nullopt;
      i += 4;
    } else if (format.substr(i, 3) == "SSS") {
      if (!mark(DateToken::Millis, out.hasMillis)) return std::nullopt;
      i += 3;
    } else if (format.substr(i, 2) == "MM") {
      if (!mark(DateToken::Month, out.hasMonth)) return std::nullopt;
      i += 2;
    } else if (format.substr(i, 2) == "DD") {
      if (!mark(DateToken::Day, out.hasDay)) return std::nullopt;
      i += 2;
    } else if (format.substr(i, 2) == "HH") {
      if (!mark(DateToken::Hour, out.hasHour)) return std::nullopt;
      i += 2;
    } else if (format.substr(i, 2) == "mm") {
      if (!mark(DateToken::Minute, out.hasMinute)) return std::nullopt;
      i += 2;
    } else if (format.substr(i, 2) == "ss") {
      if (!mark(DateToken::Second, out.hasSecond)) return std::nullopt;
      i += 2;
    } else {
      const char c = format[i];
      // A lone letter that does not form a two-letter token is an unknown token.
      if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return std::nullopt;
      out.literals.back().push_back(c);
      ++i;
    }
  }

  if (out.tokens.empty()) return std::nullopt;
  if (!out.hasYear || !out.hasMonth || !out.hasDay) return std::nullopt;

  const bool hasTime = out.hasHour || out.hasMinute || out.hasSecond;
  if (out.hasHour != out.hasMinute || out.hasMinute != out.hasSecond) return std::nullopt;
  if (out.hasMillis && !hasTime) return std::nullopt;

  return out;
}

// Strictly match `input` against a compiled template: fixed digit widths,
// literal separators equal, no trailing characters. Fills the extracted
// wall-clock fields; date validity (leap days, month length) is checked by the
// calendar layer. Returns false on any mismatch.
inline bool matchDateFormat(const CompiledDateFormat& tpl, std::string_view input,
                            int& year, int& month, int& day, int& hour, int& minute,
                            int& second, int& millis) {
  year = month = day = hour = minute = second = millis = 0;
  size_t pos = 0;

  for (size_t k = 0; k < tpl.tokens.size(); ++k) {
    const std::string& lit = tpl.literals[k];
    if (input.substr(pos, lit.size()) != lit) return false;
    pos += lit.size();

    const int width = detail::tokenWidth(tpl.tokens[k]);
    if (pos + width > input.size()) return false;
    for (int w = 0; w < width; ++w) {
      if (!detail::digit(input[pos + w])) return false;
    }
    int value = 0;
    for (int w = 0; w < width; ++w) value = value * 10 + (input[pos + w] - '0');
    pos += width;

    switch (tpl.tokens[k]) {
      case DateToken::Year: year = value; break;
      case DateToken::Month: month = value; break;
      case DateToken::Day: day = value; break;
      case DateToken::Hour: hour = value; break;
      case DateToken::Minute: minute = value; break;
      case DateToken::Second: second = value; break;
      case DateToken::Millis: millis = value; break;
    }
  }

  return input.substr(pos) == tpl.literals.back();
}

}  // namespace nitro::onnx::tabular::base
