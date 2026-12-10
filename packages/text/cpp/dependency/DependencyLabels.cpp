#include "dependency/DependencyLabels.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <vector>

namespace nitro::onnx::text {

namespace {

struct Scanner {
  std::string_view text;
  size_t pos = 0;
  bool ok = true;

  void skipSpace() {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) ++pos;
  }

  bool peek(char expected) {
    skipSpace();
    return pos < text.size() && text[pos] == expected;
  }

  bool take(char expected) {
    if (!peek(expected)) {
      ok = false;
      return false;
    }
    ++pos;
    return true;
  }

  void appendCodePoint(std::uint32_t cp, std::string& out) {
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  bool readHex4(std::uint32_t& value) {
    if (pos + 4 > text.size()) return false;
    value = 0;
    for (size_t i = 0; i < 4; ++i) {
      const char c = text[pos + i];
      value <<= 4;
      if (c >= '0' && c <= '9') {
        value |= static_cast<std::uint32_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        value |= static_cast<std::uint32_t>(c - 'a' + 10);
      } else if (c >= 'A' && c <= 'F') {
        value |= static_cast<std::uint32_t>(c - 'A' + 10);
      } else {
        return false;
      }
    }
    pos += 4;
    return true;
  }

  bool readString(std::string& out) {
    if (!take('"')) return false;
    out.clear();
    while (pos < text.size()) {
      const char c = text[pos++];
      if (c == '"') return true;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos >= text.size()) return false;
      const char escape = text[pos++];
      switch (escape) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t cp = 0;
          if (!readHex4(cp)) return false;
          appendCodePoint(cp, out);
          break;
        }
        default: return false;
      }
    }
    return false;
  }

  bool readInt(std::int64_t& out) {
    skipSpace();
    bool negative = false;
    if (pos < text.size() && text[pos] == '-') {
      negative = true;
      ++pos;
    }
    if (pos >= text.size() || std::isdigit(static_cast<unsigned char>(text[pos])) == 0) return false;
    std::int64_t value = 0;
    while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos])) != 0) {
      value = value * 10 + (text[pos] - '0');
      if (value > 1'000'000) return false;
      ++pos;
    }
    out = negative ? -value : value;
    return true;
  }
};

/** Position of the `{` that opens the object stored under `key`, if any. */
std::optional<size_t> findObjectStart(std::string_view json, std::string_view key) {
  const std::string needle = "\"" + std::string(key) + "\"";
  size_t search = 0;
  while ((search = json.find(needle, search)) != std::string_view::npos) {
    size_t cursor = search + needle.size();
    while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor])) != 0) ++cursor;
    if (cursor < json.size() && json[cursor] == ':') {
      ++cursor;
      while (cursor < json.size() && std::isspace(static_cast<unsigned char>(json[cursor])) != 0) ++cursor;
      if (cursor < json.size() && json[cursor] == '{') return cursor;
    }
    search += needle.size();
  }
  return std::nullopt;
}

DependencyLabelStatus readLabelledObject(std::string_view json, std::string_view key,
                                         DependencyLabelStatus missingStatus,
                                         std::vector<std::string>& out) {
  const auto start = findObjectStart(json, key);
  if (!start.has_value()) return missingStatus;

  Scanner scanner{json, start.value()};
  if (!scanner.take('{')) return DependencyLabelStatus::InvalidJson;

  std::vector<std::int64_t> ids;
  std::vector<std::string> names;
  if (scanner.peek('}')) {
    scanner.take('}');
  } else {
    for (;;) {
      std::string name;
      std::int64_t id = 0;
      if (!scanner.readString(name) || !scanner.take(':') || !scanner.readInt(id)) {
        return DependencyLabelStatus::InvalidJson;
      }
      if (id < 0) return DependencyLabelStatus::InvalidJson;
      ids.push_back(id);
      names.push_back(std::move(name));
      if (scanner.peek(',')) {
        scanner.take(',');
        continue;
      }
      if (scanner.take('}')) break;
      return DependencyLabelStatus::InvalidJson;
    }
  }
  if (!scanner.ok || ids.empty()) return DependencyLabelStatus::InvalidJson;

  std::int64_t maxId = -1;
  for (std::int64_t id : ids) maxId = std::max(maxId, id);

  // Duplicates are reported before density: {0, 0} is both non-dense and a
  // repeat, and the repeat is the more specific diagnosis.
  std::vector<uint8_t> seen(static_cast<size_t>(maxId) + 1, 0);
  for (std::int64_t id : ids) {
    const size_t slot = static_cast<size_t>(id);
    if (seen[slot] != 0) return DependencyLabelStatus::DuplicateId;
    seen[slot] = 1;
  }
  if (maxId + 1 != static_cast<std::int64_t>(ids.size())) {
    return DependencyLabelStatus::NonDenseIds;
  }
  out.assign(static_cast<size_t>(maxId) + 1, std::string());
  for (size_t i = 0; i < ids.size(); ++i) {
    out[static_cast<size_t>(ids[i])] = std::move(names[i]);
  }
  return DependencyLabelStatus::Ok;
}

}  // namespace

DependencyLabelStatus parseDependencyLabels(std::string_view json, DependencyLabelSet& out) {
  DependencyLabelSet parsed;
  auto status = readLabelledObject(json, "rel_vocab", DependencyLabelStatus::MissingRelVocab, parsed.deprel);
  if (status != DependencyLabelStatus::Ok) return status;
  status = readLabelledObject(json, "pos_vocab", DependencyLabelStatus::MissingPosVocab, parsed.upos);
  if (status != DependencyLabelStatus::Ok) return status;
  out = std::move(parsed);
  return DependencyLabelStatus::Ok;
}

}
