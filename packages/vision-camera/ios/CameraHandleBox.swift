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

  /// What the retiring caller still has to do, in this order: stop, then release
  /// the lease the stop itself holds (none when there was nothing to stop), then
  /// destroy — only when the caller was the last user.
  struct Retirement {
    var stop: VCCameraHandle?
    /// True when `stop` is guarded by a lease taken here; the caller must
    /// `release()` it after `VCCameraStop`, or the box leaks a user forever.
    var holdsLease: Bool
    var destroy: VCCameraHandle?
  }

  /// Retires the handle and hands back what to stop/destroy.
  ///
  /// With leases still out, `stop` always comes with its own lease: the last
  /// concurrent `release()` would otherwise destroy the handle between the
  /// return of this call and the caller's `VCCameraStop`, and the stop would
  /// write into freed scheduler state.
  func retire() -> Retirement {
    lock.lock()
    defer { lock.unlock() }
    guard !retired else { return Retirement(stop: nil, holdsLease: false, destroy: nil) }
    retired = true
    guard let handle else { return Retirement(stop: nil, holdsLease: false, destroy: nil) }
    if users == 0 {
      self.handle = nil
      return Retirement(stop: handle, holdsLease: false, destroy: handle)
    }
    users += 1
    return Retirement(stop: handle, holdsLease: true, destroy: nil)
  }

  var current: VCCameraHandle? {
    lock.lock()
    defer { lock.unlock() }
    return handle
  }
}
