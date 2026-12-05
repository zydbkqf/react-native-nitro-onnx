#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/frame_source.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/yuv_layout.hpp"

namespace {

namespace nv = nitro_onnx::vision;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("expectation failed: " + what);
}

// A contiguous block that stands in for the three platform planes. Chroma lives
// right after luma so the two chroma pointers can be one byte apart, which is
// the only property the NV decision is allowed to look at.
struct YuvFixture {
  std::vector<std::uint8_t> block;
  nv::YuvPlaneDesc planes[3];
};

std::size_t span(std::size_t rowStride, std::int32_t height) {
  return rowStride * static_cast<std::size_t>(height);
}

// sizeMode: true  -> size comes from stride * rows, i.e. what a frame adapter
//                    should hand over;
//           false -> size is the raw capacity Android reports, which is what the
//                    adapter must NOT pass through (see the 4K case).
YuvFixture makeYuv(std::int32_t width, std::int32_t height, std::size_t yRowStride,
                   std::size_t uvRowStride, bool interleaved, bool vFirst, bool sizeFromStride,
                   std::size_t reportedCapacitySlack = 0) {
  const std::size_t ySpan = span(yRowStride, height);
  const std::size_t chromaRows = static_cast<std::size_t>((height + 1) / 2);
  const std::size_t uvSpan = span(uvRowStride, static_cast<std::int32_t>(chromaRows));
  YuvFixture fixture;
  fixture.block.assign(ySpan + uvSpan + 8, 0);

  fixture.planes[0] = {fixture.block.data(), sizeFromStride ? ySpan : ySpan - reportedCapacitySlack,
                       yRowStride, 1};

  if (interleaved) {
    const std::uint8_t* uvBase = fixture.block.data() + ySpan;
    const std::uint8_t* u = uvBase + (vFirst ? 1 : 0);
    const std::uint8_t* v = uvBase + (vFirst ? 0 : 1);
    const std::size_t uvSize = sizeFromStride ? uvSpan : uvSpan - reportedCapacitySlack;
    fixture.planes[1] = {u, uvSize, uvRowStride, 2};
    fixture.planes[2] = {v, uvSize, uvRowStride, 2};
  } else {
    fixture.planes[1] = {fixture.block.data() + ySpan, uvSpan, uvRowStride, 1};
    fixture.planes[2] = {fixture.block.data() + ySpan + uvSpan, uvSpan, uvRowStride, 1};
    fixture.block.resize(fixture.block.size() + uvSpan, 0);
  }
  (void)width;
  return fixture;
}

void testNv21_720p_matchesMeasuredDevice() {
  // Values from the A4 run: 1280x720, U/V pixelStride 2, capacity 460799.
  YuvFixture fixture = makeYuv(1280, 720, 1280, 1280, true, true, true);
  nv::YuvMapping mapping = nv::mapYuv420(1280, 720, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::NV21, "720p V-first must map to NV21");
  expect(mapping.view.planeCount == 2, "NV view has two planes");
  expect(mapping.view.format == nv::PixelFormat::NV21, "format is NV21");
  expect(mapping.view.planes[0].pixelStride == 1, "luma is single component");
  expect(mapping.view.planes[1].pixelStride == 2, "chroma is interleaved");
  expect(mapping.view.planes[1].width == 640 && mapping.view.planes[1].height == 360,
         "chroma extent is half of the image");
  expect(nv::checkView(mapping.view).ok(), "mapped view must pass checkView");
}

void testNv12_whenUMovesLast() {
  YuvFixture fixture = makeYuv(1920, 1080, 1920, 1920, true, false, true);
  nv::YuvMapping mapping = nv::mapYuv420(1920, 1080, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::NV12, "U-first must map to NV12");
  expect(mapping.view.format == nv::PixelFormat::NV12, "format is NV12");
  expect(nv::checkView(mapping.view).ok(), "NV12 view passes checkView");
  // The view must start at U, not at the shared block base.
  expect(mapping.view.planes[1].data == fixture.planes[1].data, "NV12 chroma starts at U");
}

void testNv21_4k_withRowPadding() {
  // A4 4K: width 4080 but rowStride 4096, so 16 bytes of row padding.
  YuvFixture fixture = makeYuv(4080, 3072, 4096, 4096, true, true, true);
  nv::YuvMapping mapping = nv::mapYuv420(4080, 3072, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::NV21, "4K V-first maps to NV21");
  expect(mapping.view.width == 4080 && mapping.view.planes[0].rowStride == 4096,
         "padded rowStride is preserved, not collapsed to width");
  expect(nv::checkView(mapping.view).ok(), "padded view passes checkView");
}

void testRawCapacityIsNotEnough() {
  // A4 4K reported capacity: luma 12582896 (4096*3072 - 16), chroma 6291439.
  // Feeding that straight into a view must be rejected: the platform number is
  // a buffer view, not the plane's readable span.
  YuvFixture fixture = makeYuv(4080, 3072, 4096, 4096, true, true, false, 17);
  nv::YuvMapping mapping = nv::mapYuv420(4080, 3072, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::Unsupported,
         "raw capacity must not be accepted as a readable span");
}

void testPlanarI420_passes() {
  YuvFixture fixture = makeYuv(1280, 720, 1280, 640, false, false, true);
  nv::YuvMapping mapping = nv::mapYuv420(1280, 720, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::I420, "three 1-byte planes map to I420");
  expect(nv::checkView(mapping.view).ok(), "I420 view passes checkView");
}

void testChromaPointersTwoBytesApartIsNotNv() {
  // pixelStride 2 but not interleaved: the two chroma samples are two bytes
  // apart, so this is not one interleaved plane. Copy fallback.
  YuvFixture fixture = makeYuv(640, 480, 640, 320, true, true, true);
  const std::uint8_t* uvBase = fixture.block.data() + span(640, 480);
  fixture.planes[1] = {uvBase, span(320, 240), 640, 2};
  fixture.planes[2] = {uvBase + 2, span(320, 240), 640, 2};
  nv::YuvMapping mapping = nv::mapYuv420(640, 480, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::Unsupported, "2-byte gap is not semi-planar");
}

void testOddWidthChromaExtent() {
  YuvFixture fixture = makeYuv(641, 481, 704, 704, true, true, true);
  nv::YuvMapping mapping = nv::mapYuv420(641, 481, fixture.planes);
  expect(mapping.layout == nv::YuvLayout::NV21, "odd extent still maps");
  expect(mapping.view.planes[1].width == 321 && mapping.view.planes[1].height == 241,
         "chroma extent rounds up");
}

// ---------------------------------------------------------------- FrameAccess

struct CountingRelease : nv::FrameRelease {
  explicit CountingRelease(int* counter) : counter_(counter) {}
  void release() noexcept override { ++*counter_; }
  int* counter_;
};

nv::FrameMetadata sampleMetadata() {
  nv::FrameMetadata metadata;
  metadata.width = 4;
  metadata.height = 2;
  metadata.format = nv::PixelFormat::NV21;
  metadata.timestampNs = 42;
  metadata.sequence = 7;
  return metadata;
}

nv::FrameAccess makeAccess(int* counter) {
  nv::ImageView view{};
  view.width = 4;
  view.height = 2;
  view.format = nv::PixelFormat::Gray8;
  view.planeCount = 1;
  nv::FrameMetadata metadata = sampleMetadata();
  return nv::FrameAccess(view, metadata, std::make_unique<CountingRelease>(counter));
}

void testFrameAccessReleasesOnce() {
  int counter = 0;
  {
    nv::FrameAccess access = makeAccess(&counter);
    expect(access.valid(), "fresh access is valid");
    expect(access.metadata().sequence == 7, "metadata travels with the access");
    access.reset();
    expect(!access.valid(), "reset invalidates");
    expect(access.view().planes[0].data == nullptr, "reset clears the view");
    expect(counter == 1, "reset releases exactly once");
    access.reset();
    expect(counter == 1, "second reset is a no-op");
  }
  expect(counter == 1, "destructor does not release again");
}

void testFrameAccessMoveInvalidatesSource() {
  int counter = 0;
  nv::FrameAccess a = makeAccess(&counter);
  nv::FrameAccess b = std::move(a);
  expect(b.valid(), "move target is valid");
  expect(!a.valid(), "moved-from is invalid");
  expect(a.view().planes[0].data == nullptr, "moved-from view is null");
  expect(b.metadata().sequence == 7, "metadata moved");
  expect(counter == 0, "moving must not release");
  b.reset();
  expect(counter == 1, "release happens once, at the new owner");
}

void testMoveAssignReleasesDestinationFirst() {
  int first = 0;
  int second = 0;
  nv::FrameAccess a = makeAccess(&first);
  nv::FrameAccess b = makeAccess(&second);
  b = std::move(a);
  expect(first == 0, "source guard is not released by move");
  expect(second == 1, "destination guard is released before taking over");
  b.reset();
  expect(first == 1, "the moved guard releases its own release");
}

// ---------------------------------------------------------------- IFrameLease

struct StubLease : nv::IFrameLease {
  nv::FrameAccess beginAccess() override { return nv::FrameAccess(); }
};

void testFrameLeasePolymorphism() {
  StubLease lease;
  nv::IFrameLease* base = &lease;
  expect(dynamic_cast<StubLease*>(base) == &lease, "interface cast works in-library");
  nv::FrameAccess access = base->beginAccess();
  expect(!access.valid(), "an empty access is allowed and reports invalid");
  expect(access.metadata().width == 0, "empty access has default metadata");
}

void testUnimplementedObjectIsNotALease() {
  struct Other {
    virtual ~Other() = default;
  } other;
  nv::IFrameLease* asLease = dynamic_cast<nv::IFrameLease*>(reinterpret_cast<Other*>(&other));
  expect(asLease == nullptr, "a non-lease object must cast to null, not crash");
}

// ---------------------------------------------------------------- FrameLeaseSource

struct OwnerFlag {
  explicit OwnerFlag(bool* closed) : closed_(closed) {}
  ~OwnerFlag() { *closed_ = true; }
  bool* closed_;
};

void testLeaseOutlivesAccessImpossible_AccessOutlivesLease() {
  bool closed = false;
  nv::ImageView view{};
  view.width = 2;
  view.height = 2;
  view.format = nv::PixelFormat::Gray8;
  view.planeCount = 1;

  std::unique_ptr<nv::FrameLeaseSource> lease;
  nv::FrameAccess access;
  {
    // The owner is passed as a temporary, so the lease is its only holder.
    lease = std::make_unique<nv::FrameLeaseSource>(std::shared_ptr<void>(new OwnerFlag(&closed)),
                                                   view, sampleMetadata());
    access = lease->beginAccess();
    expect(access.valid(), "access is valid");
    // The lease goes away while a reader is still inside the access.
    lease.reset();
    expect(!closed, "pixels must survive a destroyed lease while an access is live");
    expect(access.metadata().sequence == 7, "metadata still reachable from the access");
  }
  expect(!closed, "the live access still holds the pixels");
  access.reset();
  expect(closed, "pixels close only after the last access ends");
}

void testDetachStopsNewAccessButKeepsExisting() {
  bool closed = false;
  nv::ImageView view{};
  view.width = 1;
  view.height = 1;
  view.format = nv::PixelFormat::Gray8;
  view.planeCount = 1;
  nv::FrameLeaseSource lease(std::shared_ptr<void>(new OwnerFlag(&closed)), view, sampleMetadata());

  nv::FrameAccess first = lease.beginAccess();
  expect(first.valid(), "first access valid");
  lease.detach();
  expect(!lease.live(), "detach clears the lease");
  expect(!lease.beginAccess().valid(), "no new access after detach");
  expect(!closed, "existing access keeps the pixels alive");
  first.reset();
  expect(closed, "pixels close after the last access");
}

void testTwoAccessesKeepPixelsUntilLastOneEnds() {
  bool closed = false;
  nv::ImageView view{};
  view.width = 1;
  view.height = 1;
  view.format = nv::PixelFormat::Gray8;
  view.planeCount = 1;
  nv::FrameLeaseSource lease(std::shared_ptr<void>(new OwnerFlag(&closed)), view, sampleMetadata());

  nv::FrameAccess a = lease.beginAccess();
  nv::FrameAccess b = lease.beginAccess();
  a.reset();
  expect(!closed, "one access and the lease left, pixels stay");
  b.reset();
  expect(!closed, "the lease itself is still a holder");
  lease.detach();
  expect(closed, "close happens once the lease and all accesses are gone");
  lease.detach();
  expect(closed, "detach is idempotent");
}

}  // namespace

int main() {
  const std::vector<std::pair<const char*, void (*)()>> tests = {
      {"nv21_720p_matches_measured_device", testNv21_720p_matchesMeasuredDevice},
      {"nv12_when_u_moves_last", testNv12_whenUMovesLast},
      {"nv21_4k_with_row_padding", testNv21_4k_withRowPadding},
      {"raw_capacity_is_not_enough", testRawCapacityIsNotEnough},
      {"planar_i420_passes", testPlanarI420_passes},
      {"chroma_two_bytes_apart_is_not_nv", testChromaPointersTwoBytesApartIsNotNv},
      {"odd_width_chroma_extent", testOddWidthChromaExtent},
      {"frame_access_releases_once", testFrameAccessReleasesOnce},
      {"frame_access_move_invalidates_source", testFrameAccessMoveInvalidatesSource},
      {"move_assign_releases_destination_first", testMoveAssignReleasesDestinationFirst},
      {"frame_lease_polymorphism", testFrameLeasePolymorphism},
      {"unimplemented_object_is_not_a_lease", testUnimplementedObjectIsNotALease},
      {"access_outlives_lease", testLeaseOutlivesAccessImpossible_AccessOutlivesLease},
      {"detach_keeps_existing_access", testDetachStopsNewAccessButKeepsExisting},
      {"two_accesses_close_once", testTwoAccessesKeepPixelsUntilLastOneEnds},
  };

  int failures = 0;
  for (const auto& test : tests) {
    try {
      test.second();
      std::cout << "[ ok ] " << test.first << "\n";
    } catch (const std::exception& error) {
      ++failures;
      std::cout << "[FAIL] " << test.first << ": " << error.what() << "\n";
    }
  }
  std::cout << (failures == 0 ? "all frame source tests passed" : "failures: " + std::to_string(failures))
            << "\n";
  return failures == 0 ? 0 : 1;
}
