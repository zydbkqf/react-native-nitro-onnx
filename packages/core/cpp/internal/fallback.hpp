#pragma once

#include <functional>
#include <string>
#include <vector>

#include "nitro_onnx/core/session_options.hpp"

namespace nitro_onnx::core::detail {

// Pure fallback policy. ONNX Runtime exposes no structured classification, so
// the decision is taken from the error text (best effort) and is kept separate
// from the ORT calls so it can be tested without a provider that fails.
struct FallbackPlan {
  bool retry = false;
  // Canonical names to skip. Specific provider first; when only a generic
  // "provider" mention is found, every remaining optional provider is skipped.
  std::vector<std::string> skip;
};

struct FallbackAttemptResult {
  bool succeeded = false;
  std::string error;
};

struct FallbackOutcome {
  bool succeeded = false;
  std::string finalError;
  std::vector<std::string> skipped;
  int attempts = 0;
};

using FallbackAttempt = std::function<FallbackAttemptResult(const std::vector<std::string>& skipped)>;

FallbackPlan planFallback(const std::string& error, const SessionOptions& options,
                          const std::vector<std::string>& alreadySkipped);

// Attempt with no skips first, then apply planFallback after each failure.
// Required providers are never added to the skip list.
FallbackOutcome runFallbackLoop(const SessionOptions& options, const FallbackAttempt& attempt);

}  // namespace nitro_onnx::core::detail
