#pragma once

#include <cstdint>

namespace nitro::onnx::tabular::platform {

// Process-wide resident memory reading, observation-only. This is a different
// unit than the external `dumpsys meminfo` PSS / HeapAlloc baseline: on Linux
// it is `/proc/self/status` VmRSS, on Apple it is `mach_task_basic_info`
// resident_size. Do not mix the two readings in one baseline table.
struct ProcessMemory {
  std::uint64_t rssBytes = 0;
  // "proc-status" | "mach" | "unavailable"
  const char* source = "unavailable";
  bool available = false;
};

// Reads the current process resident set size. Never throws; reports
// `available = false` when the platform source cannot be read.
ProcessMemory readProcessMemory() noexcept;

}  // namespace nitro::onnx::tabular::platform
