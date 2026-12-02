#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

// The field layout is defined once and instantiated twice. Two parallel structs
// (one const, one mutable) drift the moment somebody adds a field to only one
// of them; a template cannot.
template <typename T>
struct ImagePlaneT {
  T* data = nullptr;
  std::size_t size = 0;        // bytes visible to this plane
  std::size_t rowStride = 0;   // bytes between the start of adjacent rows
  std::size_t pixelStride = 0; // bytes between horizontally adjacent samples
  std::int32_t width = 0;      // storage width of this plane (authoritative)
  std::int32_t height = 0;     // storage height of this plane
};

template <typename T>
struct ImageViewT {
  std::int32_t width = 0;   // logical image width, plane 0 governs
  std::int32_t height = 0;
  PixelFormat format = PixelFormat::Unknown;
  std::uint8_t planeCount = 0;
  std::array<ImagePlaneT<T>, kMaxPlanes> planes{};

  // Field-by-field view addition, no pixel copy. For the read-only
  // instantiation this is the identity and stays available on purpose.
  ImageViewT<const T> constView() const noexcept {
    ImageViewT<const T> out;
    out.width = width;
    out.height = height;
    out.format = format;
    out.planeCount = planeCount;
    for (std::uint8_t i = 0; i < kMaxPlanes; ++i) {
      out.planes[i].data = planes[i].data;
      out.planes[i].size = planes[i].size;
      out.planes[i].rowStride = planes[i].rowStride;
      out.planes[i].pixelStride = planes[i].pixelStride;
      out.planes[i].width = planes[i].width;
      out.planes[i].height = planes[i].height;
    }
    return out;
  }
};

using ImageView = ImageViewT<const std::uint8_t>;
using MutableImageView = ImageViewT<std::uint8_t>;

static_assert(std::is_trivially_copyable_v<ImageView>, "ImageView must stay trivially copyable");
static_assert(std::is_trivially_copyable_v<MutableImageView>,
              "MutableImageView must stay trivially copyable");

// Why a view is rejected. Kept as an enum instead of a bool so tests can pin the
// exact rule and adopt() can build a readable message without string matching.
enum class ViewIssue : std::uint8_t {
  None = 0,
  UnknownFormat,   // PixelFormat::Unknown or not supported in P1
  PlaneCount,      // view.planeCount does not match the format
  Extent,          // width/height not positive
  NullData,        // a used plane has no data pointer
  PlaneExtent,     // plane width/height disagree with planeExtent()
  RowStride,       // rowStride cannot hold one row
  PixelStride,     // pixelStride is not components * bytesPerComponent
  BufferSize,      // size cannot hold a full plane (or the arithmetic overflows)
};

struct ViewCheck {
  ViewIssue issue = ViewIssue::None;
  std::uint8_t plane = 0;

  bool ok() const noexcept { return issue == ViewIssue::None; }
};

NITRO_ONNX_VISION_API const char* toString(ViewIssue issue) noexcept;

// One validator for both instantiations: validating only the read-only view
// would let a mutable view with a bad stride through.
template <typename T>
ViewCheck checkView(const ImageViewT<T>& view) noexcept {
  const PixelFormatInfo info = describe(view.format);
  if (info.planeCount == 0) {
    return {ViewIssue::UnknownFormat, 0};
  }
  if (view.planeCount != info.planeCount) {
    return {ViewIssue::PlaneCount, 0};
  }
  if (view.width <= 0 || view.height <= 0) {
    return {ViewIssue::Extent, 0};
  }

  for (std::uint8_t i = 0; i < info.planeCount; ++i) {
    std::int32_t planeWidth = 0;
    std::int32_t planeHeight = 0;
    if (!planeExtent(info, view.width, view.height, i, &planeWidth, &planeHeight)) {
      return {ViewIssue::PlaneExtent, i};
    }

    const ImagePlaneT<T>& plane = view.planes[i];
    if (plane.data == nullptr) {
      return {ViewIssue::NullData, i};
    }
    if (plane.width != planeWidth || plane.height != planeHeight) {
      return {ViewIssue::PlaneExtent, i};
    }

    const std::size_t sampleBytes = bytesPerSample(info.planes[i]);
    if (plane.pixelStride != sampleBytes) {
      return {ViewIssue::PixelStride, i};
    }
    if (plane.rowStride < static_cast<std::size_t>(planeWidth) * sampleBytes) {
      return {ViewIssue::RowStride, i};
    }

    // Last byte of the last row, with overflow kept explicit instead of hoping
    // the caller never passes a 20 GB stride.
    const std::size_t rows = static_cast<std::size_t>(planeHeight);
    if (plane.rowStride > SIZE_MAX / rows) {
      return {ViewIssue::BufferSize, i};
    }
    const std::size_t columnBytes =
        static_cast<std::size_t>(planeWidth - 1) * plane.pixelStride + sampleBytes;
    const std::size_t base = plane.rowStride * (rows - 1);
    if (base > SIZE_MAX - columnBytes || plane.size < base + columnBytes) {
      return {ViewIssue::BufferSize, i};
    }
  }
  return {};
}

}  // namespace nitro_onnx::vision
