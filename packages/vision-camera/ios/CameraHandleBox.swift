import Foundation

/**
 * Owns the native camera handle and counts who is using it.
 *
 * A native call can outlive the JS object: inference does not answer to a Swift
 * cancellation, and `VCCameraRunPipeline` runs on a worker queue. `retire()` only
 * marks the handle retired and stops it; the last release destroys it, on
 * whichever thread held that last lease. Destroying it in `deinit` directly
 * would let a worker walk into freed scheduler state.
 *
 * Split from the bridge so a queued worker can take a lease without keeping the
 * JS-facing object alive.
 */
final class CameraHandleBox {
  private let lock = NSLock()
  private var handle: VCCameraHandle?
  private var users = 0
  private var retired = false

  init(handle: VCCameraHandle?) {
    self.handle = handle
  }

  /// One lease. `nil` means the handle is retired or gone and the work must stop.
  func acquire() -> VCCameraHandle? {
    lock.lock()
    defer { lock.unlock() }
    guard let handle, !retired else { return nil }
    users += 1
    return handle
  }

  func release() {
    lock.lock()
    users -= 1
    var destroy: VCCameraHandle? = nil
    if users == 0, retired, let handle {
      self.handle = nil
      destroy = handle
    }
    lock.unlock()
    // Outside the lock: delete takes the scheduler's own mutex and must not run
    // while a new lease is being handed out.
    if let destroy { VCCameraDestroy(destroy) }
  }

  /// The handle to stop, and the handle this caller now owns destroying.
  ///
  /// Retiring with leases still out returns only `stop`: the last `release()`
  /// destroys it. Without a lease the caller destroys it here, before returning.
  func retire() -> (stop: VCCameraHandle?, destroy: VCCameraHandle?) {
    lock.lock()
    defer { lock.unlock() }
    guard !retired else { return (nil, nil) }
    retired = true
    guard let handle else { return (nil, nil) }
    if users == 0 {
      self.handle = nil
      return (handle, handle)
    }
    return (handle, nil)
  }

  var current: VCCameraHandle? {
    lock.lock()
    defer { lock.unlock() }
    return handle
  }
}
