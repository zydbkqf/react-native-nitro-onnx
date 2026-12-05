#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "nitro_onnx/vision_camera/export.hpp"

namespace nitro_onnx::vision_camera {

// A fixed-bucket distribution of how long a frame occupied the worker.
//
// Buckets double: 1 µs, 2 µs, 4 µs ... 1.07 s, with an under-bucket and an
// over-bucket. A quantile therefore comes back as a bucket edge, not an exact
// sample — `p95 = 16 ms` means "between 8 and 16 ms", which is what a frame time
// is useful for. The alternative, keeping every sample or a reservoir, buys
// precision nobody acts on and costs memory in a 30 fps loop.
//
// Not thread-safe by design: the owner serialises access. The camera bridge
// records on the frame worker and reads on the JS thread, so the handle it lives
// in holds the mutex, not this type.
class NITRO_ONNX_VISION_CAMERA_API ElapsedHistogram {
 public:
  static constexpr std::uint32_t kFirstShift = 10;  // 1 µs
  static constexpr std::uint32_t kLastShift = 30;   // 1.07 s
  // Under-bucket, one bucket per doubling shift, and the last bucket holding
  // everything at or above its edge — no separate overflow, because a frame over
  // a second is the same outcome as the bucket that already says seconds.
  static constexpr std::size_t kBucketCount = kLastShift - kFirstShift + 2;

  void record(std::uint64_t ns) {
    buckets_[bucketFor(ns)] += 1;
    ++samples_;
  }

  void reset() {
    buckets_.fill(0);
    samples_ = 0;
  }

  std::uint64_t samples() const { return samples_; }

  // Upper edge of the bucket the quantile lands in, in ns. `0` when nothing was
  // recorded — there is no honest answer, and a made-up zero would read as "no
  // time at all".
  std::uint64_t percentile(double quantile) const {
    if (samples_ == 0) {
      return 0;
    }
    const double clamped = std::min(std::max(quantile, 0.0), 1.0);
    // ceil, not round: with five samples a "p95" must land on the slowest one.
    const std::uint64_t target =
        static_cast<std::uint64_t>(std::ceil(clamped * static_cast<double>(samples_)));
    const std::uint64_t wanted = target == 0 ? 1 : target;

    std::uint64_t seen = 0;
    for (std::size_t index = 0; index < kBucketCount; ++index) {
      seen += buckets_[index];
      if (seen >= wanted) {
        return upperEdge(index);
      }
    }
    return upperEdge(kBucketCount - 1);
  }

  std::uint64_t bucket(std::size_t index) const {
    return index < kBucketCount ? buckets_[index] : 0;
  }

 private:
  static std::size_t bucketFor(std::uint64_t ns) {
    if (ns < (std::uint64_t{1} << kFirstShift)) {
      return 0;
    }
    std::uint32_t shift = kFirstShift;
    while (shift < kLastShift && ns >= (std::uint64_t{1} << (shift + 1))) {
      ++shift;
    }
    // A sample at exactly 2^shift falls in bucket shift - kFirstShift + 1.
    return static_cast<std::size_t>(shift - kFirstShift + 1);
  }

  static std::uint64_t upperEdge(std::size_t index) {
    if (index == 0) {
      return std::uint64_t{1} << kFirstShift;
    }
    const std::uint32_t shift = static_cast<std::uint32_t>(index) - 1 + kFirstShift;
    if (shift >= kLastShift) {
      // The over-bucket has no edge; report the largest measurable time rather
      // than overflow the shift.
      return std::uint64_t{1} << kLastShift;
    }
    return std::uint64_t{1} << (shift + 1);
  }

  std::array<std::uint64_t, kBucketCount> buckets_{};
  std::uint64_t samples_ = 0;
};

}  // namespace nitro_onnx::vision_camera
