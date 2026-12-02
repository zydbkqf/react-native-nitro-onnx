#include "internal/allocation_probe.hpp"

#include <atomic>

namespace nitro_onnx::vision::internal {
namespace {

std::atomic<std::size_t> imageBufferCount{0};
std::atomic<std::size_t> tensorCount{0};

}  // namespace

void resetAllocationProbe() {
  imageBufferCount.store(0, std::memory_order_relaxed);
  tensorCount.store(0, std::memory_order_relaxed);
}

AllocationProbe allocationProbeSnapshot() {
  AllocationProbe probe;
  probe.imageBuffers = imageBufferCount.load(std::memory_order_relaxed);
  probe.tensors = tensorCount.load(std::memory_order_relaxed);
  return probe;
}

void noteImageBufferAllocation() {
  imageBufferCount.fetch_add(1, std::memory_order_relaxed);
}

void noteTensorAllocation() {
  tensorCount.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace nitro_onnx::vision::internal
