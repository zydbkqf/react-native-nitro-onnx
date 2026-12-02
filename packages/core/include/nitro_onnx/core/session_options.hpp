#pragma once

#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/ep.hpp"

namespace nitro_onnx::core {

// Numeric values match ONNX Runtime's OrtLoggingLevel.
enum class LogSeverity {
  Verbose = 0,
  Info = 1,
  Warning = 2,
  Error = 3,
  Fatal = 4,
};

enum class Optimization {
  Disabled,
  Basic,
  Extended,
  All,
};

// Session-wide ONNX Runtime config entries (AddSessionConfigEntry), e.g.
// "session.intra_op.allow_spinning". Provider options do not belong here.
struct ConfigEntry {
  std::string key;
  std::string value;
};

struct SessionOptions {
  // 0 keeps the ONNX Runtime default. Negative values are rejected.
  int intraOpThreads = 0;
  int interOpThreads = 0;

  Optimization optimization = Optimization::All;

  // Per-session log level. The environment's own level is fixed when it is
  // first created and cannot be changed later.
  std::optional<LogSeverity> logSeverity;

  // Preference order, first entry wins. CPU is appended last when the list
  // does not name it, so an unavailable accelerator degrades instead of
  // failing. An empty list means CPU only.
  std::vector<EpPreference> executionProviders;

  std::vector<ConfigEntry> sessionConfigEntries;
};

}  // namespace nitro_onnx::core
