// Plain C surface over the C++ scheduler, so Swift can call it without seeing
// a single std:: type. Handles are opaque: the frame handle owns one shared_ptr
// to a CameraFrame, exactly like the Android bridge does.
#import <CoreVideo/CoreVideo.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void* VCCameraHandle;
typedef void* VCFrameHandle;

VCCameraHandle VCCameraCreate(int policy, double maxFps, double maxInFlight, double deadlineFactor,
                              double minDeadlineNs, double maxDeadlineNs);
void VCCameraDestroy(VCCameraHandle handle);
void VCCameraStart(VCCameraHandle handle);
void VCCameraStop(VCCameraHandle handle);
/// Drives the expiry sweep; expires frames whose deadline has passed.
void VCCameraTick(VCCameraHandle handle);
bool VCCameraRunning(VCCameraHandle handle);
/// Writes 19 counters, in CameraStats field order.
void VCCameraStats(VCCameraHandle handle, double* outValues);

/// Installs the pipeline: one handle and one UTF-8 JSON context per stage.
/// Returns the 0-based index of the first handle that did not resolve, or -1
/// when every handle did; -2 means a context failed to parse, and nothing was
/// installed. Runnable stage count comes back through outStageCount.
int VCCameraInstallPipeline(VCCameraHandle handle, int count, const double* stageHandles,
                            const char* const* jsonContexts, int* outStageCount);
/// Runs one frame. Returns PipelineStatus (0 completed, 1 noPipeline, 2 stageMissing,
/// 3 stageFailed, 4 frameUnavailable), or 5 when nothing was queued.
int VCCameraRunPipeline(VCCameraHandle handle);
/// The newest result: one frame buffer, `NXRF` and little-endian, exactly what
/// Kotlin receives through JNI. NULL when the slot is empty. Free the whole
/// thing with `VCFreeResult`.
///
/// The owner of the bytes transfers to the caller: Swift wraps this pointer in an
/// `ArrayBuffer` without copying, so there is no second buffer per frame.
typedef struct VCCameraResult {
  /// malloc'd frame bytes; the caller takes ownership before `VCFreeResult` is
  /// dropped without freeing this pointer.
  uint8_t* frame;
  long long frameByteCount;
} VCCameraResult;

VCCameraResult* VCCameraTakeResult(VCCameraHandle handle);
/// Hands the frame bytes over: the returned pointer belongs to the caller and
/// must be freed with `free`; `VCFreeResult` stops owning it from here on.
uint8_t* VCTakeResultFrame(VCCameraResult* result);
void VCFreeResult(VCCameraResult* result);

/// Returns 0 on accept, otherwise notRunning(1), fpsLimit(2), backpressure(3),
/// unsupportedLayout(5), invalidView(6). A refused pixel buffer is released by
/// the bridge, so the caller must not unlock or release it again.
int VCCameraSubmit(VCCameraHandle handle, CVPixelBufferRef pixelBuffer, long long timestampNs,
                   long long sequence);
VCFrameHandle VCCameraTake(VCCameraHandle handle);
void VCCameraComplete(VCCameraHandle handle);
// Hands back the slot of a task that will never complete.
void VCCameraAbandon(VCCameraHandle handle);

void VCFrameRelease(VCFrameHandle frame);
void VCFrameInfo(VCFrameHandle frame, double* outValues);
int VCFrameSample(VCFrameHandle frame, int plane, int x, int y);

/// True once closed or past the frame deadline, without opening an access.
int VCFrameExpired(VCFrameHandle frame);

/// The frame with this `sequence` that produced a result, copied out as dense
/// NV12. `sequence <= 0` means the newest one. NULL when that frame is not held:
/// never stored, already taken, or evicted from the short ring.
///
/// This is the analysed frame, not a sensor still: the pixels are exactly the
/// ones the overlay described, which is what makes it usable as evidence.
/// Orientation travels as metadata; the caller applies it once while encoding.
typedef struct VCFrameSnapshot {
  int width;
  int height;
  int orientation;
  long long timestampNs;
  long long sequence;
  /// malloc'd, width*height + width*height/2 bytes, NV12 with no row padding.
  uint8_t* bytes;
  long long byteCount;
} VCFrameSnapshot;

/// Takes a copy and reserves the sequence. Returns null when the frame is gone
/// or another capture already holds it: one frame is delivered at most once.
VCFrameSnapshot* VCCameraTakeSnapshot(VCCameraHandle handle, long long sequence);
/// Confirms the handoff after the bytes have been delivered: removes the frame.
void VCCameraConsumeSnapshot(VCCameraHandle handle, long long sequence);
/// Drops the reservation after a failed encode. Without it the snapshot stays
/// in the ring but looks busy; with it the same sequence can be retried.
void VCCameraReleaseSnapshot(VCCameraHandle handle, long long sequence);
/// Frees the temporary copy returned by VCCameraTakeSnapshot; does not consume.
void VCFreeSnapshot(VCFrameSnapshot* snapshot);

#ifdef __cplusplus
}  // extern "C"
#endif
