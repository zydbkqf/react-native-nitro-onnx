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
    handleLock.lock()
    let alreadyClosed = closed
    let owned = pointer
    handleLock.unlock()
    if alreadyClosed { return true }
    guard let owned else { return true }
    return VCFrameExpired(owned) != 0
  }

  /// One byte of the plane at (x, y), or -1 once closed or past its deadline.
  /// Debug aid, not API: no spec declares it, so third-party code must not rely
  /// on it surviving a version bump.
  func sample(plane: Int32, x: Int32, y: Int32) -> Int32 {
    handleLock.lock()
    let live = !closed
    let current = pointer
    handleLock.unlock()
    if !live || current == nil { return -1 }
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
