#pragma once

#include <cstddef>

namespace nitro_onnx::vision {

namespace internal {

// Test-facing accounting for "one allocation per frame". Counting is always
// compiled in: an atomic increment is a few nanoseconds against an allocation
// that is itself microseconds, and a probe that only exists in debug builds
// would leave release behaviour unmeasured. There is no public accessor, so the
// counter cannot become part of the library's contract.
struct AllocationProbe {
  std::size_t imageBuffers = 0;
  std::size_t tensors = 0;
};

void resetAllocationProbe();
AllocationProbe allocationProbeSnapshot();

// Called by ImageBuffer::alloc / TensorBuffer::alloc only.
void noteImageBufferAllocation();
void noteTensorAllocation();

}  // namespace internal

}  // namespace nitro_onnx::vision
