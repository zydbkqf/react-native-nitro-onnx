#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>

namespace nitro::onnx::text {

// Minimal builtin table shared by the English and Chinese branches. CJK
// candidates are single ideographs, so the Chinese half only holds single
// characters; a provided file fully replaces this table (P1 §5.5).
const std::unordered_set<std::string>& builtinStopwords();

// UTF-8, `#` comments, one term per line, empty lines ignored, ASCII lowercased.
// An empty file is a valid empty table.
bool parseStopwords(std::string_view bytes, std::unordered_set<std::string>& out,
                    size_t* errorByte = nullptr);

}  // namespace nitro::onnx::text
