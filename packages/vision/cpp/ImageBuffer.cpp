#include "nitro_onnx/vision/image_buffer.hpp"

#include "internal/allocation_probe.hpp"

#include <array>
#include <limits>
#include <new>
#include <string>
#include <utility>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {
namespace {

bool isPowerOfTwo(std::size_t value) noexcept { return value != 0 && (value & (value - 1)) == 0; }

std::size_t alignUp(std::size_t value, std::size_t alignment, bool* ok) noexcept {
  if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
    *ok = false;
    return 0;
  }
  return (value + alignment - 1) / alignment * alignment;
}

std::string rejected(const char* operation, ViewCheck check) {
  std::string message(operation);
  message += ": ";
  message += toString(check.issue);
  if (check.issue != ViewIssue::UnknownFormat && check.issue != ViewIssue::Extent &&
      check.issue != ViewIssue::PlaneCount) {
    message += " on plane ";
    message += std::to_string(check.plane);
  }
  return message;
}

struct AlignedDeleter {
  std::size_t alignment;

  void operator()(void* pointer) const noexcept {
    ::operator delete(pointer, std::align_val_t{alignment});
  }
};

}  // namespace

ImageBuffer::ImageBuffer(std::shared_ptr<void> owner, MutableImageView view) noexcept
    : owner_(std::move(owner)), view_(view) {}

ImageBuffer ImageBuffer::alloc(std::int32_t width, std::int32_t height, PixelFormat format,
                               std::size_t alignment) {
  internal::noteImageBufferAllocation();
  const PixelFormatInfo info = describe(format);
  if (info.planeCount == 0) {
    throw Error(Error::Code::UnsupportedFormat, "ImageBuffer::alloc: unsupported pixel format");
  }
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::InvalidArgument, "ImageBuffer::alloc: extents must be positive");
  }
  if (!isPowerOfTwo(alignment)) {
    throw Error(Error::Code::InvalidArgument,
                "ImageBuffer::alloc: alignment must be a power of two");
  }

  std::array<std::size_t, kMaxPlanes> rowStrides{};
  std::array<std::size_t, kMaxPlanes> planeSizes{};
  std::array<std::size_t, kMaxPlanes> planeOffsets{};
  std::array<std::int32_t, kMaxPlanes> planeWidths{};
  std::array<std::int32_t, kMaxPlanes> planeHeights{};

  const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
  std::size_t total = 0;
  for (std::uint8_t i = 0; i < info.planeCount; ++i) {
    std::int32_t planeWidth = 0;
    std::int32_t planeHeight = 0;
    if (!planeExtent(info, width, height, i, &planeWidth, &planeHeight)) {
      throw Error(Error::Code::Internal, "ImageBuffer::alloc: planeExtent rejected a valid plane");
    }
    planeWidths[i] = planeWidth;
    planeHeights[i] = planeHeight;

    const std::size_t sampleBytes = bytesPerSample(info.planes[i]);
    const std::size_t rowBytes = static_cast<std::size_t>(planeWidth) * sampleBytes;
    if (static_cast<std::size_t>(planeWidth) > maxSize / sampleBytes) {
      throw Error(Error::Code::OutOfMemory, "ImageBuffer::alloc: plane row size overflow");
    }

    bool ok = true;
    rowStrides[i] = alignUp(rowBytes, alignment, &ok);
    if (!ok || rowStrides[i] > maxSize / static_cast<std::size_t>(planeHeight)) {
      throw Error(Error::Code::OutOfMemory, "ImageBuffer::alloc: plane size overflow");
    }
    planeSizes[i] = rowStrides[i] * static_cast<std::size_t>(planeHeight);

    planeOffsets[i] = alignUp(total, alignment, &ok);
    if (!ok || planeSizes[i] > maxSize - planeOffsets[i]) {
      throw Error(Error::Code::OutOfMemory, "ImageBuffer::alloc: total size overflow");
    }
    total = planeOffsets[i] + planeSizes[i];
  }

  void* block = nullptr;
  try {
    block = ::operator new(total, std::align_val_t{alignment});
  } catch (const std::bad_alloc&) {
    throw Error(Error::Code::OutOfMemory, "ImageBuffer::alloc: allocation failed");
  }

  std::shared_ptr<void> owner(block, AlignedDeleter{alignment});

  MutableImageView view;
  view.width = width;
  view.height = height;
  view.format = format;
  view.planeCount = info.planeCount;

  std::uint8_t* base = static_cast<std::uint8_t*>(block);
  for (std::uint8_t i = 0; i < info.planeCount; ++i) {
    ImagePlaneT<std::uint8_t>& plane = view.planes[i];
    plane.data = base + planeOffsets[i];
    plane.size = planeSizes[i];
    plane.rowStride = rowStrides[i];
    plane.pixelStride = bytesPerSample(info.planes[i]);
    plane.width = planeWidths[i];
    plane.height = planeHeights[i];
  }

  return ImageBuffer(std::move(owner), view);
}

ImageBuffer ImageBuffer::adopt(const ImageView& view, std::shared_ptr<void> owner) {
  if (!owner) {
    throw Error(Error::Code::InvalidArgument,
                "ImageBuffer::adopt: an empty owner would leave the buffer unprotected");
  }
  const ViewCheck check = checkView(view);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument, rejected("ImageBuffer::adopt", check));
  }

  MutableImageView mutableView;
  mutableView.width = view.width;
  mutableView.height = view.height;
  mutableView.format = view.format;
  mutableView.planeCount = view.planeCount;
  for (std::uint8_t i = 0; i < view.planeCount; ++i) {
    const ImagePlaneT<const std::uint8_t>& source = view.planes[i];
    ImagePlaneT<std::uint8_t>& target = mutableView.planes[i];
    // Ownership transfer, not a const violation: the caller hands the
    // allocation over to the buffer, so the writable view is the intended one.
    target.data = const_cast<std::uint8_t*>(source.data);
    target.size = source.size;
    target.rowStride = source.rowStride;
    target.pixelStride = source.pixelStride;
    target.width = source.width;
    target.height = source.height;
  }

  return ImageBuffer(std::move(owner), mutableView);
}

ImageBuffer ImageBuffer::adopt(void* data, std::size_t bytes, std::int32_t width,
                               std::int32_t height, PixelFormat format,
                               std::shared_ptr<void> owner) {
  const PixelFormatInfo info = describe(format);
  if (info.planeCount == 0) {
    throw Error(Error::Code::UnsupportedFormat,
                "ImageBuffer::adopt: unsupported pixel format");
  }
  // One block cannot describe subsampled planes with independent strides; that
  // path must go through the view overload.
  if (info.planeCount != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "ImageBuffer::adopt: the single-block overload only accepts single-plane "
                "formats, pass an ImageView for YUV");
  }
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::InvalidArgument, "ImageBuffer::adopt: extents must be positive");
  }

  const std::size_t sampleBytes = bytesPerSample(info.planes[0]);
  ImageView view;
  view.width = width;
  view.height = height;
  view.format = format;
  view.planeCount = info.planeCount;
  view.planes[0].data = static_cast<const std::uint8_t*>(data);
  view.planes[0].size = bytes;
  view.planes[0].rowStride = static_cast<std::size_t>(width) * sampleBytes;
  view.planes[0].pixelStride = sampleBytes;
  view.planes[0].width = width;
  view.planes[0].height = height;

  return adopt(view, std::move(owner));
}

ImageView ImageBuffer::view() const noexcept { return view_.constView(); }

MutableImageView ImageBuffer::mutableView() noexcept { return view_; }

bool ImageBuffer::empty() const noexcept { return !owner_; }

std::int32_t ImageBuffer::width() const noexcept { return view_.width; }

std::int32_t ImageBuffer::height() const noexcept { return view_.height; }

PixelFormat ImageBuffer::format() const noexcept { return view_.format; }

}  // namespace nitro_onnx::vision
