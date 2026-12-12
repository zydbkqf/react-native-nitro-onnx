#pragma once

#include <cstddef>
#include <string_view>

namespace nitro::onnx::text {

// ONNX Runtime answers an artifact that keeps its weights in sibling files with
// "External data path validation failed ... escapes working directory" when the
// model arrives as a byte buffer: a buffer has no file name, so there is no
// directory to resolve the initializers' `location` against. The sentence reads
// like a path bug, so loaders that take bytes ask this before forwarding the
// runtime's own message to the caller.
//
// It is a message test, not a contract check: nothing here proves the model is
// single-file, it only turns one known failure into an actionable sentence. A
// model that fails for another reason keeps the runtime's wording.
inline bool mentionsExternalData(std::string_view message) {
  constexpr std::string_view needle = "external data";
  if (message.size() < needle.size()) {
    return false;
  }
  const auto lower = [](char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
  };
  for (std::size_t start = 0; start + needle.size() <= message.size(); ++start) {
    std::size_t matched = 0;
    while (matched < needle.size() && lower(message[start + matched]) == needle[matched]) {
      ++matched;
    }
    if (matched == needle.size()) {
      return true;
    }
  }
  return false;
}

}  // namespace nitro::onnx::text