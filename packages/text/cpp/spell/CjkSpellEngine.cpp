#include "CjkSpellEngine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <tuple>
#include <utility>

#include "base/utf8_offset.hpp"

#include <utf8proc.h>

namespace nitro::onnx::text {

namespace {

// Span widths the homophone-substitution rule rewrites. Four only, measured: at
// two and three characters the rule fires on every cross-word boundary that
// happens to have a homophone twin (地把 -> 地霸, 是一个 -> 十一个), 517 hits on
// 431 KB of correct prose; at four it caught 按步就般 and produced four
// suggestions on the same text. Narrow on purpose - a wider net needs a context
// model, not more combinations.
constexpr size_t kMinHomophoneSpan = 4;
constexpr size_t kMaxHomophoneSpan = 4;

bool isAsciiDigit(char character) { return character >= '0' && character <= '9'; }

bool parsePositiveDouble(std::string_view field, double* out) {
  if (field.empty()) return false;
  char* end = nullptr;
  const std::string copy(field);
  const double value = std::strtod(copy.c_str(), &end);
  if (end == nullptr || *end != '\0') return false;
  if (!std::isfinite(value) || value <= 0) return false;
  *out = value;
  return true;
}

size_t codePointCount(std::string_view utf8) {
  size_t count = 0;
  size_t byte = 0;
  while (byte < utf8.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(utf8.data() + byte),
                                       static_cast<utf8proc_ssize_t>(utf8.size() - byte), &cp);
    if (read <= 0) return 0;
    byte += static_cast<size_t>(read);
    ++count;
  }
  return count;
}

std::string toneFree(std::string_view syllable) {
  std::string out;
  for (char character : syllable) {
    if (!isAsciiDigit(character)) out.push_back(character);
  }
  return out;
}

struct CodePoint {
  std::string utf8;
  int32_t start = 0;
  int32_t end = 0;
};

std::vector<CodePoint> splitCodePoints(std::string_view text, bool* valid) {
  std::vector<CodePoint> out;
  size_t byte = 0;
  int32_t utf16 = 0;
  *valid = true;
  while (byte < text.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + byte),
                                       static_cast<utf8proc_ssize_t>(text.size() - byte), &cp);
    if (read <= 0) {
      *valid = false;
      return {};
    }
    CodePoint point;
    point.utf8 = std::string(text.substr(byte, static_cast<size_t>(read)));
    point.start = utf16;
    utf16 += cp > 0xFFFF ? 2 : 1;
    point.end = utf16;
    out.push_back(std::move(point));
    byte += static_cast<size_t>(read);
  }
  return out;
}



// One raw hit before filtering: the replacement and where it came from.
struct Hit {
  std::string text;
  SpellErrorType type = SpellErrorType::Homophone;
  /** Weight inside its category; word-level rows add no confusion term. */
  double weight = 1;
};

}  // namespace

int spellErrorPriority(SpellErrorType type) {
  switch (type) {
    case SpellErrorType::Homophone: return 0;
    case SpellErrorType::Shape: return 1;
    case SpellErrorType::Word: return 2;
  }
  return 3;
}

bool spellTypeFromName(std::string_view name, SpellErrorType* out) {
  if (name == "homophone") {
    *out = SpellErrorType::Homophone;
    return true;
  }
  if (name == "shape") {
    *out = SpellErrorType::Shape;
    return true;
  }
  if (name == "word") {
    *out = SpellErrorType::Word;
    return true;
  }
  return false;
}

const char* spellTypeName(SpellErrorType type) {
  switch (type) {
    case SpellErrorType::Homophone: return "homophone";
    case SpellErrorType::Shape: return "shape";
    case SpellErrorType::Word: return "word";
  }
  return "word";
}

SpellDatasetStatus SpellLexicon::load(std::string_view bytes) {
  if (validateUtf8(bytes) != OffsetMapStatus::Ok) return SpellDatasetStatus::InvalidUtf8;

  frequency.clear();
  total = 0;
  size_t lineStart = 0;
  while (lineStart <= bytes.size()) {
    size_t lineEnd = bytes.find('\n', lineStart);
    if (lineEnd == std::string_view::npos) lineEnd = bytes.size();
    std::string_view line = bytes.substr(lineStart, lineEnd - lineStart);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lineStart = lineEnd + 1;

    if (line.empty() || line.front() == '#') continue;

    // Two or three fields, separated by a run of spaces or tabs: the third one
    // is a part-of-speech tag that a dictionary file may carry and this reader
    // has no use for. jieba's dictionary is `word freq tag` space-separated, and
    // reusing it as the bundled lexicon is why the separator is not fixed to a
    // tab; a word never contains whitespace, so splitting on any run is exact.
    std::string_view fields[3];
    size_t fieldCount = 0;
    size_t cursor = 0;
    while (cursor < line.size()) {
      while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t')) ++cursor;
      if (cursor >= line.size()) break;
      const size_t start = cursor;
      while (cursor < line.size() && line[cursor] != ' ' && line[cursor] != '\t') ++cursor;
      if (fieldCount == 3) return SpellDatasetStatus::InvalidLine;
      fields[fieldCount++] = line.substr(start, cursor - start);
    }
    if (fieldCount != 2 && fieldCount != 3) return SpellDatasetStatus::InvalidLine;

    std::string_view word = fields[0];
    double freq = 0;
    if (word.empty() || !parsePositiveDouble(fields[1], &freq)) return SpellDatasetStatus::InvalidLine;

    if (!frequency.emplace(std::string(word), freq).second) return SpellDatasetStatus::DuplicateEntry;
    total += freq;
  }
  return SpellDatasetStatus::Ok;
}

SpellDatasetStatus SpellConfusion::load(std::string_view bytes) {
  if (validateUtf8(bytes) != OffsetMapStatus::Ok) return SpellDatasetStatus::InvalidUtf8;

  bySource.clear();
  for (double& value : maxWeight) value = 0;

  std::map<std::tuple<std::string, std::string, int>, bool> seen;
  size_t lineStart = 0;
  while (lineStart <= bytes.size()) {
    size_t lineEnd = bytes.find('\n', lineStart);
    if (lineEnd == std::string_view::npos) lineEnd = bytes.size();
    std::string_view line = bytes.substr(lineStart, lineEnd - lineStart);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lineStart = lineEnd + 1;

    if (line.empty() || line.front() == '#') continue;
    std::vector<std::string_view> fields;
    size_t fieldStart = 0;
    while (true) {
      const size_t tab = line.find('\t', fieldStart);
      fields.push_back(line.substr(fieldStart, tab == std::string_view::npos ? std::string_view::npos
                                                                              : tab - fieldStart));
      if (tab == std::string_view::npos) break;
      fieldStart = tab + 1;
    }
    if (fields.size() != 4) return SpellDatasetStatus::InvalidLine;

    SpellErrorType type = SpellErrorType::Homophone;
    if (!spellTypeFromName(fields[0], &type)) return SpellDatasetStatus::InvalidLine;
    if (fields[1].empty() || fields[2].empty()) return SpellDatasetStatus::InvalidLine;

    double weight = 0;
    if (!parsePositiveDouble(fields[3], &weight)) return SpellDatasetStatus::InvalidLine;

    const size_t width = codePointCount(fields[1]);
    if (width == 0 || codePointCount(fields[2]) != width) {
      // §5.7: a replacement must keep the span length; otherwise offsets lie.
      return SpellDatasetStatus::InvalidLine;
    }

    const auto key = std::make_tuple(std::string(fields[1]), std::string(fields[2]),
                                     static_cast<int>(type));
    if (!seen.emplace(key, true).second) return SpellDatasetStatus::DuplicateEntry;

    Entry entry;
    entry.from = std::string(fields[1]);
    entry.to = std::string(fields[2]);
    entry.type = type;
    entry.weight = weight;
    entry.width = width;
    bySource[entry.from].push_back(std::move(entry));
    maxWeight[static_cast<int>(type)] =
        std::max(maxWeight[static_cast<int>(type)], weight);
  }
  return SpellDatasetStatus::Ok;
}

SpellDatasetStatus SpellPinyin::load(std::string_view bytes) {
  if (validateUtf8(bytes) != OffsetMapStatus::Ok) return SpellDatasetStatus::InvalidUtf8;

  byChar.clear();
  byToneFree.clear();
  groups.clear();
  size_t lineStart = 0;
  while (lineStart <= bytes.size()) {
    size_t lineEnd = bytes.find('\n', lineStart);
    if (lineEnd == std::string_view::npos) lineEnd = bytes.size();
    std::string_view line = bytes.substr(lineStart, lineEnd - lineStart);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lineStart = lineEnd + 1;

    if (line.empty() || line.front() == '#') continue;
    const size_t tab = line.find('\t');
    if (tab == std::string_view::npos) return SpellDatasetStatus::InvalidLine;
    std::string_view character = line.substr(0, tab);
    std::string_view syllable = line.substr(tab + 1);
    if (character.empty() || syllable.empty() || syllable.find('\t') != std::string_view::npos) {
      return SpellDatasetStatus::InvalidLine;
    }
    if (codePointCount(character) != 1) return SpellDatasetStatus::InvalidLine;
    for (char c : syllable) {
      if (!((c >= 'a' && c <= 'z') || isAsciiDigit(c))) return SpellDatasetStatus::InvalidLine;
    }

    const std::string key(character);
    if (!byChar.emplace(key, std::string(syllable)).second) {
      return SpellDatasetStatus::DuplicateEntry;
    }
    const std::string free = toneFree(syllable);
    byToneFree[key] = free;
    groups[free].push_back(key);
  }
  return SpellDatasetStatus::Ok;
}

const std::vector<std::string>* SpellPinyin::groupOf(const std::string& character) const {
  const auto entry = byToneFree.find(character);
  if (entry == byToneFree.end()) return nullptr;
  const auto group = groups.find(entry->second);
  return group == groups.end() ? nullptr : &group->second;
}

SpellResult checkCjkSpell(const SpellLexicon& lexicon, const SpellConfusion& confusion,
                          const SpellPinyin* pinyin, std::string_view utf8,
                          size_t maxCandidates, const SpellNgramScorer* ngram,
                          CjkSpellOptions options) {
  SpellResult result;
  if (validateUtf8(utf8) != OffsetMapStatus::Ok) {
    result.status = SpellStatus::InvalidUtf8;
    return result;
  }
  if (isBlankText(utf8)) {
    result.status = SpellStatus::EmptyText;
    return result;
  }
  if (maxCandidates == 0) {
    // §5.7: `maxCandidates == 0` short-circuits before any generation.
    return result;
  }

  bool valid = true;
  const std::vector<CodePoint> points = splitCodePoints(utf8, &valid);
  if (!valid) {
    result.status = SpellStatus::InvalidUtf8;
    return result;
  }

  // Group hits by the exact span they replace: §5.7 freezes `(start, end)` as
  // the suggestion key, so overlapping spans stay separate suggestions.
  std::map<std::pair<int32_t, int32_t>, std::vector<Hit>> hits;

  for (size_t index = 0; index < points.size(); ++index) {
    const CodePoint& point = points[index];
    const std::string& character = point.utf8;

    // A homophone is only a candidate for a span that is itself suspect. Almost
    // every character has a homophone, so proposing them unconditionally would
    // report ordinary prose once per character - "他们按步就班地推进项目" would
    // come back with eleven suggestions, none of them an error. Two rules
    // instead: a wider span that is not a word but becomes one after a single
    // homophone swap (the classic 别字 case), and - only when the caller asks -
    // a character the lexicon does not know, whose homophone family is offered as
    // a guess at what was meant.
    if (options.unknownCharacterCandidates && pinyin != nullptr &&
        lexicon.frequency.find(character) == lexicon.frequency.end()) {
      const std::vector<std::string>* group = pinyin->groupOf(character);
      if (group != nullptr) {
        for (const std::string& homophone : *group) {
          if (homophone != character) {
            hits[{point.start, point.end}].push_back(Hit{homophone, SpellErrorType::Homophone, 1});
          }
        }
      }
    }

    const auto charEntry = confusion.bySource.find(character);
    if (charEntry != confusion.bySource.end()) {
      for (const auto& entry : charEntry->second) {
        if (entry.width != 1) continue;
        hits[{point.start, point.end}].push_back(Hit{entry.to, entry.type, entry.weight});
      }
    }

    // Word-level rows are matched as a whole span starting here; the last
    // code point of the span decides `end`.
    for (const auto& [source, entries] : confusion.bySource) {
      if (entries.empty() || entries.front().width < 2) continue;
      const size_t width = entries.front().width;
      if (index + width > points.size()) continue;

      std::string span;
      for (size_t offset = 0; offset < width; ++offset) span += points[index + offset].utf8;
      if (span != source) continue;

      const int32_t start = points[index].start;
      const int32_t end = points[index + width - 1].end;
      for (const auto& entry : entries) {
        hits[{start, end}].push_back(Hit{entry.to, entry.type, entry.weight});
      }
    }

    // Homophone substitution across a wider span: one character swapped for a
    // homophone must turn a non-word into a word. The width is unchanged, so
    // the replacement rule in stage 2 still holds.
    if (pinyin == nullptr) continue;
    for (size_t width = kMinHomophoneSpan; width <= kMaxHomophoneSpan; ++width) {
      if (index + width > points.size()) break;

      std::string span;
      std::vector<size_t> offsets;
      offsets.reserve(width);
      for (size_t offset = 0; offset < width; ++offset) {
        offsets.push_back(span.size());
        span += points[index + offset].utf8;
      }
      if (lexicon.frequency.find(span) != lexicon.frequency.end()) continue;

      const int32_t start = points[index].start;
      const int32_t end = points[index + width - 1].end;
      for (size_t position = 0; position < width; ++position) {
        const std::string& original = points[index + position].utf8;
        const std::vector<std::string>* group = pinyin->groupOf(original);
        if (group == nullptr) continue;
        for (const std::string& homophone : *group) {
          if (homophone == original) continue;
          std::string candidate = span;
          candidate.replace(offsets[position], original.size(), homophone);
          if (lexicon.frequency.find(candidate) != lexicon.frequency.end()) {
            hits[{start, end}].push_back(Hit{std::move(candidate), SpellErrorType::Homophone, 1});
          }
        }
      }
    }
  }

  // One index for the whole text: every hit slices its own span plus the prefix
  // before it, so per-hit rebuilding would be O(H × T).
  const Utf16ByteIndex units(utf8);

  for (auto& [span, raw] : hits) {
    const std::string original(units.slice(span.first, span.second));

    // Only left context counts (§5.7): the tokens before this span, trimmed to
    // the model order. The right side never participates.
    std::vector<std::string> contextTokens;
    if (ngram != nullptr && ngram->tokenize && ngram->score) {
      // No copy: tokenize() takes a view of the prefix. The prefix is still
      // tokenized once per hit, which is O(H × T) over the document; reusing the
      // prefix tokens or a windowed tokenizer would be a separate change.
      contextTokens = ngram->tokenize(units.slice(0, span.first));
      if (ngram->window > 0 && contextTokens.size() > ngram->window) {
        contextTokens.erase(contextTokens.begin(),
                            contextTokens.end() - static_cast<std::ptrdiff_t>(ngram->window));
      }
    }

    // Stage 2: lexicon validity. A missing or zero-frequency candidate is
    // dropped, never given a default score.
    std::map<std::string, std::pair<double, SpellErrorType>> merged;
    for (const Hit& hit : raw) {
      const auto freq = lexicon.frequency.find(hit.text);
      if (freq == lexicon.frequency.end() || freq->second <= 0 || lexicon.total <= 0) continue;
      if (hit.text == original) continue;
      if (codePointCount(hit.text) != codePointCount(original)) continue;

      double score = std::log10(freq->second / lexicon.total);
      if (hit.type != SpellErrorType::Word) {
        const double maxWeight = confusion.maxWeight[static_cast<int>(hit.type)];
        const double denominator = maxWeight > 0 ? maxWeight : 1;
        if (hit.weight > 0) score += std::log10(hit.weight / denominator);
      }
      if (ngram != nullptr && ngram->tokenize && ngram->score) {
        const std::vector<std::string> tokens = ngram->tokenize(hit.text);
        if (!tokens.empty()) score += ngram->score(contextTokens, tokens);
      }

      const auto existing = merged.find(hit.text);
      if (existing == merged.end()) {
        merged.emplace(hit.text, std::make_pair(score, hit.type));
      } else {
        // Same text from several paths: max score, highest-priority source.
        existing->second.first = std::max(existing->second.first, score);
        if (spellErrorPriority(hit.type) < spellErrorPriority(existing->second.second)) {
          existing->second.second = hit.type;
        }
      }
    }
    if (merged.empty()) continue;

    // Stage 3: rank inside one suggestion, then truncate to maxCandidates.
    std::vector<std::pair<std::string, std::pair<double, SpellErrorType>>> ranked(merged.begin(),
                                                                                  merged.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
      if (left.second.first != right.second.first) {
        return left.second.first > right.second.first;
      }
      return left.first < right.first;  // UTF-8 byte order
    });

    CjkSpellSuggestion suggestion;
    suggestion.start = span.first;
    suggestion.end = span.second;
    suggestion.original = original;
    suggestion.score = ranked.front().second.first;
    suggestion.candidates.reserve(std::min(maxCandidates, ranked.size()));
    for (size_t i = 0; i < ranked.size() && i < maxCandidates; ++i) {
      suggestion.candidates.push_back(SpellCandidate{ranked[i].first, ranked[i].second.first});
    }
    // The suggestion reports the highest-priority source among its candidates.
    SpellErrorType top = ranked.front().second.second;
    for (const auto& entry : ranked) {
      if (spellErrorPriority(entry.second.second) < spellErrorPriority(top)) {
        top = entry.second.second;
      }
    }
    suggestion.errorType = top;
    result.suggestions.push_back(std::move(suggestion));
  }

  // §5.7 four-level tie-break: start -> errorType -> end -> original bytes.
  std::sort(result.suggestions.begin(), result.suggestions.end(),
            [](const CjkSpellSuggestion& left, const CjkSpellSuggestion& right) {
              if (left.start != right.start) return left.start < right.start;
              const int leftPriority = spellErrorPriority(left.errorType);
              const int rightPriority = spellErrorPriority(right.errorType);
              if (leftPriority != rightPriority) return leftPriority < rightPriority;
              if (left.end != right.end) return left.end < right.end;
              return left.original < right.original;
            });
  return result;
}

}  // namespace nitro::onnx::text
