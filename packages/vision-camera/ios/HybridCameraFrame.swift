import NitroModules
import CoreVideo

/**
 * A frame handle. The pixels stay behind the native CVPixelBuffer lease; this
 * object only carries the handle and the metadata, so closing it is one C
 * call and never a copy.
 */
public class HybridCameraFrame: HybridCameraFrameSpec {
  private let handleLock = NSLock()
  private var pointer: VCFrameHandle?
  private var closed = false

  public let width: Double
  public let height: Double
  public let timestamp: Double
  public let sequence: Double

  /// The registry needs a parameterless instance for its factory; such a handle
  /// is closed and owns nothing, so every access returns -1.
  public override init() {
    self.pointer = nil
    self.width = 0
    self.height = 0
    self.timestamp = 0
    self.sequence = 0
    self.closed = true
  }

  init(pointer: VCFrameHandle, width: Double, height: Double, timestamp: Double, sequence: Double) {
    self.pointer = pointer
    self.width = width
    self.height = height
    self.timestamp = timestamp
    self.sequence = sequence
  }

  /// Closed or past the deadline, whichever came first. The deadline half is
  /// judged natively, against the scheduler's own clock.
  public var expired: Bool {
    // The native call runs under the lock: `close()` frees the handle, and a
    // pointer read before the unlock could be freed by the time it is used.
    handleLock.lock()
    defer { handleLock.unlock() }
    if closed { return true }
    guard let owned = pointer else { return true }
    return VCFrameExpired(owned) != 0
  }

  /// One byte of the plane at (x, y), or -1 once closed or past its deadline.
  /// Debug aid, not API: no spec declares it, so third-party code must not rely
  /// on it surviving a version bump.
  func sample(plane: Int32, x: Int32, y: Int32) -> Int32 {
    // Same reason as `expired`: the read happens on the handle, so it cannot be
    // let out of the lock that guards its lifetime.
    handleLock.lock()
    defer { handleLock.unlock() }
    if closed { return -1 }
    guard let current = pointer else { return -1 }
    return VCFrameSample(current, plane, x, y)
  }

  public func close() throws {
    handleLock.lock()
    if closed {
      handleLock.unlock()
      return
    }
    closed = true
    let current = pointer
    pointer = nil
    handleLock.unlock()
    if current != nil { VCFrameRelease(current) }
  }

  deinit {
    try? close()
  }
}
