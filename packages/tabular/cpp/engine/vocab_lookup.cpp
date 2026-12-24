#include "engine/vocab_lookup.hpp"

#include <utility>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::engine {

namespace {

[[noreturn]] void reject(TabularErrorCode code, const std::string& message, ErrorContext context = {}) {
  throw TabularException(code, message, std::move(context));
}

// Upper bound on category ids per vocab, so a malformed package cannot drive an
// oversized index. 65536 entries keep the int id comfortably within range.
constexpr std::size_t kMaxVocabEntries = 1u << 16;

}  // namespace

VocabLookup VocabLookup::parse(const assets::JsonValue& root) {
  if (!root.isObject()) reject(TabularErrorCode::ConfigInvalid, "vocab must be an object");
  for (const auto& [key, _] : root.members()) {
    if (key != "values") {
      reject(TabularErrorCode::ConfigInvalid, "vocab has unsupported field \"" + key + "\"");
    }
  }
  const auto* values = root.find("values");
  if (values == nullptr) reject(TabularErrorCode::ConfigInvalid, "vocab requires a \"values\" array");
  if (!values->isArray()) reject(TabularErrorCode::ConfigInvalid, "vocab \"values\" must be an array");
  if (values->items().size() > kMaxVocabEntries) {
    reject(TabularErrorCode::ConfigInvalid, "vocab exceeds the entry limit");
  }

  VocabLookup vocab;
  int id = 0;
  for (const auto& item : values->items()) {
    if (!item.isString()) {
      reject(TabularErrorCode::ConfigInvalid, "vocab values must be strings");
    }
    const std::string& value = item.string();
    if (!vocab.index_.emplace(value, id).second) {
      reject(TabularErrorCode::ConfigInvalid, "vocab contains duplicate value \"" + value + "\"");
    }
    ++id;
  }
  return vocab;
}

int VocabLookup::lookup(const CellValue& cell, int unknownId, int missingId, ErrorContext context) const {
  switch (cell.index()) {
    case 0:  // null
      return missingId;
    case 3:  // boolean
      reject(TabularErrorCode::SchemaTypeMismatch, "categorical cell must be a string",
             std::move(context));
    case 1:  // number
      reject(TabularErrorCode::SchemaTypeMismatch, "categorical cell must be a string",
             std::move(context));
    case 2: {  // string
      const std::string& text = std::get<std::string>(cell);
      if (text.empty() || isBlankString(text)) return missingId;
      const auto it = index_.find(text);
      return it == index_.end() ? unknownId : it->second;
    }
  }
  reject(TabularErrorCode::SchemaTypeMismatch, "categorical cell has an unknown type",
         std::move(context));
}

}  // namespace nitro::onnx::tabular::engine
