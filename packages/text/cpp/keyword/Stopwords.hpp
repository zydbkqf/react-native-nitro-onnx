#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>

namespace nitro::onnx::text {

// Minimal builtin table shared by the English and Chinese branches. The Chinese
// half holds single ideographs; multi-ideograph terms are matched as spans over
// the CJK run, so a table may carry both. Two things consume it differently:
//   - a caller-supplied file (KeywordConfig.stopwords) fully replaces it (P1 §5.5);
//   - the packaged dict-zh-stopwords table is merged into it, because the English
//     half exists nowhere else and replacing would change English behaviour
//     between a device (which has the bundle) and a desktop build (which does not).
const std::unordered_set<std::string>& builtinStopwords();

// UTF-8, `#` comments, one term per line, empty lines ignored, ASCII lowercased.
// An empty file is a valid empty table. NOTE: this **clears** `out` first, so a
// caller that means to extend an existing set must parse into a scratch set and
// insert afterwards - passing `builtinStopwords()` here deletes the builtin table.
bool parseStopwords(std::string_view bytes, std::unordered_set<std::string>& out,
                    size_t* errorByte = nullptr);

}  // namespace nitro::onnx::text
