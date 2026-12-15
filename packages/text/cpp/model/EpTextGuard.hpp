#pragma once

#include <cctype>
#include <string>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

// Stable tag recorded for an EP the text guard dropped. It identifies the
// policy, not the underlying ORT message; a future provider-info report or
// diagnostic can surface "requested: <name>, excluded: <reason>".
inline constexpr const char* kXnnpackTextGuardReason = "text-model-safety-policy";

// EPs the text layer refuses to route to. XNNPACK is dropped because on
// Transformer/quantized text models its only claimed nodes are attention
// Softmax, and that path segfaults on the real BERT-NER (P3-end §6.3).
//
// This guard is text-only: core and vision keep their own EP selection and may
// still use XNNPACK independently.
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

// Records a rejected EP together with the policy reason, so the excluded entry
// stays observable to a future provider-info report or diagnostic instead of
// being silently dropped.
inline ExcludedProvider excludedEntry(const std::string& requestedName) {
  return ExcludedProvider{requestedName, kXnnpackTextGuardReason};
}

}  // namespace nitro::onnx::text
