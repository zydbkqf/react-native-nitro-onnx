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

  // Session-wide ONNX Runtime config entries (AddSessionConfigEntry), e.g.
  // "session.intra_op.allow_spinning". Provider options do not belong here.
  // Setting "session.disable_cpu_ep_fallback"="1" enables strict mode: CPU is not
  // appended as a fallback and a failed session is not retried in relaxed mode.
  std::vector<ConfigEntry> sessionConfigEntries;

  // Optional prefix for the ONNX Runtime profiling trace file. Set only to
  // collect node-level execution evidence: ONNX Runtime writes a Chrome trace
  // JSON under this prefix, which the session reads back on destruction to
  // build the node partition. Empty/nullopt keeps profiling off. Core does not
  // resolve or create a directory here; the caller supplies a writable prefix.
  std::optional<std::string> profilingFilePrefix;

  // True when the caller requested a profiling prefix but the platform could
  // not resolve a writable root for it. Profiling stays off; evidence is
  // reported NotCollected with a distinct `profiling_path_unavailable` reason,
  // so "profiling was left off" stays distinguishable from "it was requested
  // but the trace path could not be created". Ignored when the prefix is empty.
  bool profilingPathUnavailable = false;
};

// ORT rejects an explicit CPU EP together with `session.disable_cpu_ep_fallback=1`
// ("Conflicting session configuration"). Strict mode therefore keeps CPU off the
// EP list and lets any unsupported node fail session creation instead of being
// handed to the CPU EP. Detected from the config entry so no extra public field
// is needed.
inline bool cpuFallbackDisabled(const SessionOptions& options) {
  for (const auto& entry : options.sessionConfigEntries) {
    if (entry.key == "session.disable_cpu_ep_fallback" && entry.value == "1") {
      return true;
    }
  }
  return false;
}

}  // namespace nitro_onnx::core
