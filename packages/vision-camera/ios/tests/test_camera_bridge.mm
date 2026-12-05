// Host-side test for the iOS bridge. It exercises the same C surface Swift
// calls, with a real CVPixelBuffer instead of a CameraX ImageProxy, so the
// lock/unlock lifetime and the NV12 plane math are verified without a device.
//
// Build: cmake -DNITRO_ONNX_VISION_CAMERA_BUILD_IOS_BRIDGE_TESTS=ON, then run
// nitro_onnx_vision_camera_ios_bridge_tests.

#import "CameraSchedulerBridge.h"

#import <CoreVideo/CoreVideo.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace {

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    std::printf("FAIL %s\n", what);
    ++failures;
  }
}

CVPixelBufferRef makeNv12(int width, int height, unsigned char luma, unsigned char chroma) {
  CVPixelBufferRef buffer = nullptr;
  CFDictionaryRef empty = CFDictionaryCreate(kCFAllocatorDefault, nullptr, nullptr, 0,
                                             &kCFTypeDictionaryKeyCallBacks,
                                             &kCFTypeDictionaryValueCallBacks);
  CFNumberRef widthNumber = CFNumberCreate(nullptr, kCFNumberIntType, &width);
  CFNumberRef heightNumber = CFNumberCreate(nullptr, kCFNumberIntType, &height);
  CFMutableDictionaryRef attributes = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, empty);
  CFDictionarySetValue(attributes, kCVPixelBufferWidthKey, widthNumber);
  CFDictionarySetValue(attributes, kCVPixelBufferHeightKey, heightNumber);
  CFDictionarySetValue(attributes, kCVPixelBufferIOSurfacePropertiesKey, empty);
  CVReturn status = CVPixelBufferCreate(kCFAllocatorDefault, static_cast<size_t>(width),
                                        static_cast<size_t>(height),
                                        kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                        attributes, &buffer);
  CFRelease(attributes);
  CFRelease(heightNumber);
  CFRelease(widthNumber);
  CFRelease(empty);
  if (status != kCVReturnSuccess || buffer == nullptr) return nullptr;

  CVPixelBufferLockBaseAddress(buffer, 0);
  unsigned char* y = static_cast<unsigned char*>(CVPixelBufferGetBaseAddressOfPlane(buffer, 0));
  const size_t yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0);
  for (int row = 0; row < height; ++row) {
    std::memset(y + row * yStride, luma, static_cast<size_t>(width));
  }
  unsigned char* c = static_cast<unsigned char*>(CVPixelBufferGetBaseAddressOfPlane(buffer, 1));
  const size_t cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1);
  for (int row = 0; row < height / 2; ++row) {
    std::memset(c + row * cStride, chroma, static_cast<size_t>(width));
  }
  CVPixelBufferUnlockBaseAddress(buffer, 0);
  return buffer;
}

}  // namespace

int main() {
  // 1000 fps and a 1.5 ms gap: the test measures the lease lifetime, not the
  // rate limiter, so every frame has to clear the 1 ms window. A tighter loop
  // would be refused and counted as droppedFps, which is the intended behaviour
  // and gets its own check at the end.
  VCCameraHandle camera = VCCameraCreate(0, 1000.0, 1.0, 4.0, 0.0, 0.0);
  check(camera != nullptr, "create");
  check(!VCCameraRunning(camera), "not running before start");
  VCCameraStart(camera);
  check(VCCameraRunning(camera), "running after start");

  constexpr int kFrames = 20;
  int accepted = 0;
  int samples = 0;
  for (int i = 0; i < kFrames; ++i) {
    std::this_thread::sleep_for(std::chrono::microseconds(1500));
    CVPixelBufferRef buffer = makeNv12(640, 480, 100, 128);
    check(buffer != nullptr, "pixel buffer created");
    if (buffer == nullptr) break;
    const int result = VCCameraSubmit(camera, buffer, 1000 + i, i + 1);
    // The bridge owns the buffer once accepted; releasing here would be a
    // second release and is exactly the mistake the contract forbids.
    if (result != 0) {
      CVPixelBufferRelease(buffer);
      continue;
    }
    ++accepted;

    VCFrameHandle frame = VCCameraTake(camera);
    if (frame == nullptr) continue;
    double info[4] = {};
    VCFrameInfo(frame, info);
    check(info[0] == 640.0 && info[1] == 480.0, "frame metadata");

    // Y was filled with 100 and chroma with 128; reading anything else means the
    // plane offsets or the strides are wrong.
    const int yCenter = VCFrameSample(frame, 0, 320, 240);
    const int cCenter = VCFrameSample(frame, 1, 0, 0);
    check(yCenter == 100, "luma sample");
    check(cCenter == 128, "chroma sample");
    if (yCenter == 100 && cCenter == 128) ++samples;

    VCFrameRelease(frame);
    VCCameraComplete(camera);
  }

  double stats[11] = {};
  VCCameraStats(camera, stats);
  check(stats[0] == static_cast<double>(accepted), "admitted == accepted");
  check(stats[8] == static_cast<double>(samples), "completed == sampled");
  check(stats[9] == 0.0, "queue drained");
  check(stats[10] == 0.0, "no task in flight");

  VCCameraStop(camera);
  check(!VCCameraRunning(camera), "stop");

  // A frame submitted after stop must be refused without being retained.
  CVPixelBufferRef late = makeNv12(640, 480, 7, 128);
  check(late != nullptr, "late buffer created");
  const int lateResult = VCCameraSubmit(camera, late, 5000, 999);
  check(lateResult == 1, "submit after stop is notRunning");
  CVPixelBufferRelease(late);

  // Every accepted buffer was released by the lease; creating and locking a new
  // one afterwards must still work (a leaked unlock would have left the pool in
  // a bad state on the device, and this catches the obvious case here).
  CVPixelBufferRef after = makeNv12(320, 240, 50, 128);
  check(after != nullptr, "buffer after release");
  if (after != nullptr) CVPixelBufferRelease(after);

  VCCameraDestroy(camera);

  // Same frames, default 30 fps policy: a tight loop must be refused, and the
  // refusal must be counted as a rate drop rather than a leak.
  VCCameraHandle limited = VCCameraCreate(0, 30.0, 1.0, 4.0, 0.0, 0.0);
  VCCameraStart(limited);
  int rateDrops = 0;
  for (int i = 0; i < 5; ++i) {
    CVPixelBufferRef buffer = makeNv12(320, 240, 30, 128);
    if (buffer == nullptr) break;
    if (VCCameraSubmit(limited, buffer, 9000 + i, i + 1) != 0) {
      ++rateDrops;
      CVPixelBufferRelease(buffer);
    }
  }
  double limitedStats[11] = {};
  VCCameraStats(limited, limitedStats);
  check(rateDrops > 0, "rate limit refuses a tight loop");
  check(limitedStats[2] > 0.0, "rate drops are counted");
  check(limitedStats[0] == 1.0, "only the first frame was admitted");
  VCCameraStop(limited);
  VCCameraDestroy(limited);
  std::printf("iOS bridge: %d/%d frames, %d sampled, %d failures\n", accepted, kFrames, samples,
              failures);
  return failures == 0 ? 0 : 1;
}
