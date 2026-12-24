#include "platform/process_memory.hpp"

#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <fstream>
#include <sstream>
#include <string>
#endif

namespace nitro::onnx::tabular::platform {

#if defined(__APPLE__)

ProcessMemory readProcessMemory() noexcept {
  mach_task_basic_info_data_t info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  const kern_return_t kr =
      task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count);
  if (kr != KERN_SUCCESS) {
    return ProcessMemory{};
  }
  ProcessMemory memory;
  memory.rssBytes = static_cast<std::uint64_t>(info.resident_size);
  memory.source = "mach";
  memory.available = true;
  return memory;
}

#elif defined(__linux__)

namespace {

std::uint64_t parseVmRssKb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    const std::string prefix = "VmRSS:";
    if (line.rfind(prefix, 0) != 0) {
      continue;
    }
    std::istringstream iss(line.substr(prefix.size()));
    std::uint64_t kb = 0;
    iss >> kb;
    if (iss.fail()) {
      return 0;
    }
    return kb;
  }
  return 0;
}

}  // namespace

ProcessMemory readProcessMemory() noexcept {
  // The std::ifstream / string / istringstream below can allocate and may throw
  // std::bad_alloc or IO errors; this is a noexcept diagnostic outlet, so any
  // failure must surface as unavailable rather than terminate the process.
  try {
    const std::uint64_t rssKb = parseVmRssKb();
    if (rssKb == 0) {
      return ProcessMemory{};
    }
    ProcessMemory memory;
    memory.rssBytes = rssKb * 1024;
    memory.source = "proc-status";
    memory.available = true;
    return memory;
  } catch (...) {
    return ProcessMemory{};
  }
}

#else

ProcessMemory readProcessMemory() noexcept {
  return ProcessMemory{};
}

#endif

}  // namespace nitro::onnx::tabular::platform
