#pragma once

#include <cctype>
#include <string>

namespace nitro::onnx::text {

// EPs the text layer refuses to route to. XNNPACK is dropped because on
// Transformer/quantized text models its only claimed nodes are attention
// Softmax, and that path segfaults on the real BERT-NER (P3-end §6.3).
//
// The normalization mirrors core's canonical matching: separators are removed,
// the name is lower-cased, then compared against the exact short and full
// aliases - "notxnnpack" must not match.
inline bool isXnnpackEp(const std::string& name) {
  std::string compact;
  compact.reserve(name.size());
  for (char character : name) {
    if (character == '_' || character == '-' || character == ' ') continue;
    compact.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
  }
  return compact == "xnnpack" || compact == "xnnpackexecutionprovider";
}

}  // namespace nitro::onnx::text
