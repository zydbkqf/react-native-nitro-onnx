#include "TokenDecoding.hpp"

#include <utility>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

namespace {

// "B-PER" → Begin + "PER"; a label without a recognised prefix behaves like a
// begin tag so a plain single-tag model still yields entities.
enum class TagKind { Outside, Begin, Inside, End, Single };

struct ParsedTag {
  TagKind kind = TagKind::Outside;
  std::string type;
};

ParsedTag parseTag(const std::string& label) {
  ParsedTag parsed;
  if (label.empty() || label == "O" || label == "o") return parsed;
  const size_t dash = label.find('-');
  if (dash == std::string::npos) {
    parsed.kind = TagKind::Begin;
    parsed.type = label;
    return parsed;
  }
  const std::string prefix = label.substr(0, dash);
  parsed.type = label.substr(dash + 1);
  if (prefix == "B") parsed.kind = TagKind::Begin;
  else if (prefix == "I") parsed.kind = TagKind::Inside;
  else if (prefix == "E") parsed.kind = TagKind::End;
  else if (prefix == "S") parsed.kind = TagKind::Single;
  else {
    parsed.kind = TagKind::Begin;
    parsed.type = label;
  }
  if (parsed.type.empty()) parsed.kind = TagKind::Outside;
  return parsed;
}

class EntityBuilder {
 public:
  EntityBuilder(std::vector<DecodedEntity>& out, const std::string& input)
      : out_(out), input_(input), index_(input) {}

  void begin(const WordPrediction& word, const std::string& type) {
    flush();
    open_ = true;
    type_ = type;
    push(word);
  }

  void extend(const WordPrediction& word) { push(word); }

  void single(const WordPrediction& word, const std::string& type) {
    flush();
    open_ = true;
    type_ = type;
    push(word);
    flush();
  }

  void flush() {
    if (!open_) return;
    DecodedEntity entity;
    entity.label = type_;
    // Slice the original input instead of stitching words together: the gaps
    // between words (spaces, punctuation) belong to the span.
    entity.text = std::string(index_.slice(firstStart_, lastEnd_));
    entity.start = firstStart_;
    entity.end = lastEnd_;
    entity.score = scoreSum_ / static_cast<float>(words_);
    out_.push_back(std::move(entity));
    open_ = false;
    words_ = 0;
    scoreSum_ = 0;
  }

 private:
  void push(const WordPrediction& word) {
    const int32_t total = index_.unitCount();
    if (word.start < 0 || word.end < 0 || word.start > word.end || word.end > total) {
      throw TextException(TextErrorCode::InvalidInput, "entity span offsets are out of range");
    }
    if (words_ == 0) firstStart_ = word.start;
    lastEnd_ = word.end;
    ++words_;
    scoreSum_ += word.score;
  }

  std::vector<DecodedEntity>& out_;
  const std::string& input_;
  /** Built once: one entity per flush would otherwise rescan the whole input. */
  Utf16ByteIndex index_;
  bool open_ = false;
  std::string type_;
  std::int32_t firstStart_ = 0;
  std::int32_t lastEnd_ = 0;
  size_t words_ = 0;
  float scoreSum_ = 0;
};

}  // namespace

std::vector<DecodedEntity> decodeEntities(const std::vector<WordPrediction>& words, const std::string& input,
                                          NerLabelScheme scheme) {
  std::vector<DecodedEntity> out;
  EntityBuilder builder{out, input};
  std::string openType;

  for (const WordPrediction& word : words) {
    const ParsedTag tag = parseTag(word.label);
    switch (tag.kind) {
      case TagKind::Outside:
        builder.flush();
        openType.clear();
        break;
      case TagKind::Begin:
        builder.begin(word, tag.type);
        openType = tag.type;
        break;
      case TagKind::Inside:
        // `O → I-X` and a type switch both open a new entity (§8.11).
        if (!openType.empty() && openType == tag.type) {
          builder.extend(word);
        } else {
          builder.begin(word, tag.type);
          openType = tag.type;
        }
        break;
      case TagKind::End:
        if (!openType.empty() && openType == tag.type) {
          builder.extend(word);
          builder.flush();
        } else {
          // Unmatched `E-` closes on its own instead of being dropped.
          builder.single(word, tag.type);
        }
        openType.clear();
        break;
      case TagKind::Single:
        builder.single(word, tag.type);
        openType.clear();
        break;
    }
  }
  builder.flush();
  return out;
}

}  // namespace nitro::onnx::text
