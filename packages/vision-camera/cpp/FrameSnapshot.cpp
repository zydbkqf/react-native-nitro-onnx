#include "nitro_onnx/vision_camera/frame_snapshot.hpp"

#include <cstring>
#include <utility>

namespace nitro_onnx::vision_camera {
namespace {

using Plane = vision::ImagePlaneT<const std::uint8_t>;

std::size_t chromaWidth(std::int32_t width) {
  return static_cast<std::size_t>((width + 1) / 2);
}

std::size_t chromaHeight(std::int32_t height) {
  return static_cast<std::size_t>((height + 1) / 2);
}

// A plane whose declared stride would index past the bytes the adapter vouched
// for. Snapshotting is not the place to discover an adapter bug quietly: refuse.
bool planeFits(const Plane& plane, std::int32_t rows) {
  if (plane.data == nullptr || rows <= 0 || plane.width <= 0) return false;
  const std::size_t needed = static_cast<std::size_t>(rows - 1) * plane.rowStride +
                             static_cast<std::size_t>(plane.width) * plane.pixelStride;
  return needed <= plane.size;
}

// Y: one byte per pixel, arbitrary row stride.
void copyLuma(const Plane& plane, std::int32_t width, std::int32_t height,
              std::uint8_t* out) {
  const std::size_t rowBytes = static_cast<std::size_t>(width);
  for (std::int32_t y = 0; y < height; ++y) {
    const std::uint8_t* row = plane.data + static_cast<std::size_t>(y) * plane.rowStride;
    std::memcpy(out + static_cast<std::size_t>(y) * rowBytes, row, rowBytes);
  }
}

// Interleaved UV from one plane that already holds pairs (NV12 / NV21).
void copyInterleavedChroma(const Plane& plane, std::int32_t width, std::int32_t height,
                          std::uint8_t* out) {
  const std::size_t cw = chromaWidth(width);
  const std::size_t ch = chromaHeight(height);
  const std::size_t rowBytes = cw * 2;
  for (std::size_t y = 0; y < ch; ++y) {
    const std::uint8_t* row = plane.data + y * plane.rowStride;
    std::memcpy(out + y * rowBytes, row, rowBytes);
  }
}

// UV from two separate planes (I420). Android hands them with pixelStride 2,
// iOS with 1, so the sample stride is read from the plane, not assumed.
void interleaveChroma(const Plane& u, const Plane& v,
                      std::int32_t width, std::int32_t height, std::uint8_t* out) {
  const std::size_t cw = chromaWidth(width);
  const std::size_t ch = chromaHeight(height);
  for (std::size_t y = 0; y < ch; ++y) {
    const std::uint8_t* uRow = u.data + y * u.rowStride;
    const std::uint8_t* vRow = v.data + y * v.rowStride;
    std::uint8_t* dst = out + y * cw * 2;
    for (std::size_t x = 0; x < cw; ++x) {
      dst[x * 2] = uRow[x * u.pixelStride];
      dst[x * 2 + 1] = vRow[x * v.pixelStride];
    }
  }
}

}  // namespace

bool captureSnapshot(const vision::ImageView& view, const vision::FrameMetadata& metadata,
                     FrameSnapshot& out) {
  if (view.width <= 0 || view.height <= 0 || view.format == vision::PixelFormat::Unknown) {
    return false;
  }
  const std::size_t lumaBytes = static_cast<std::size_t>(view.width) *
                                static_cast<std::size_t>(view.height);
  const std::size_t chromaBytes = chromaWidth(view.width) * chromaHeight(view.height) * 2;

  if (view.planeCount == 0 || view.planeCount > vision::kMaxPlanes) return false;
  if (!planeFits(view.planes[0], view.height)) return false;

  std::vector<std::uint8_t> nv12(lumaBytes + chromaBytes);
  copyLuma(view.planes[0], view.width, view.height, nv12.data());
  std::uint8_t* uv = nv12.data() + lumaBytes;

  switch (view.format) {
    case vision::PixelFormat::NV12:
    case vision::PixelFormat::NV21: {
      if (view.planeCount < 2 || !planeFits(view.planes[1], static_cast<std::int32_t>(chromaHeight(view.height)))) {
        return false;
      }
      copyInterleavedChroma(view.planes[1], view.width, view.height, uv);
      if (view.format == vision::PixelFormat::NV21) {
        // NV21 is interleaved V then U; the snapshot is always NV12.
        const std::size_t pairs = chromaWidth(view.width) * chromaHeight(view.height);
        for (std::size_t i = 0; i < pairs; ++i) std::swap(uv[i * 2], uv[i * 2 + 1]);
      }
      break;
    }
    case vision::PixelFormat::I420: {
      if (view.planeCount < 3) return false;
      const auto rows = static_cast<std::int32_t>(chromaHeight(view.height));
      if (!planeFits(view.planes[1], rows) || !planeFits(view.planes[2], rows)) return false;
      interleaveChroma(view.planes[1], view.planes[2], view.width, view.height, uv);
      break;
    }
    default:
      return false;
  }

  out.width = view.width;
  out.height = view.height;
  out.orientation = metadata.orientation;
  out.timestampNs = metadata.timestampNs;
  out.sequence = metadata.sequence;
  out.nv12 = std::move(nv12);
  return true;
}

}  // namespace nitro_onnx::vision_camera
