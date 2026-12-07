import Foundation
import NitroModules

/**
 * One processor task: armed (the callback may still settle), draining (a settle
 * arrived and the frame is being released), detached (the listener chain is gone).
 *
 * `.armed` means the callback was handed out and its promise may still settle.
 * `.draining` means a settle arrived and the frame/slot is being released.
 * `.detached` means the listener chain is gone: every later callback is
 * discarded and never touches native state.
 *
 * `detached` says nothing about the JS promise having settled. A promise that
 * stays pending forever leaves the JS side pending; what is guaranteed here is
 * only that its late resolve/reject cannot reach a released handle.
 */
final class CameraTask {
  enum Phase {
    case armed
    case draining
    case detached
  }

  private let lock = NSLock()
  private var phase: Phase = .armed
  private var didSettle = false
  private weak var camera: HybridVisionCamera?
  let frame: HybridCameraFrame

  init(camera: HybridVisionCamera, frame: HybridCameraFrame) {
    self.camera = camera
    self.frame = frame
  }

  /**
   * Called from the resolve and the reject path. Safe to call after `abandon`:
   * once detached it returns without touching the frame or the camera.
   */
  func settle() {
    lock.lock()
    if phase == .detached {
      lock.unlock()
      return
    }
    if didSettle {
      lock.unlock()
      return
    }
    didSettle = true
    phase = .draining
    lock.unlock()

    try? frame.close()
    camera?.completeTask(self)

    lock.lock()
    phase = .detached
    lock.unlock()
  }

  /**
   * Native gives up waiting: stop(), release(), or a deadline sweep. The promise
   * may still be pending, so this only disconnects the listener chain; it does
   * not claim the promise was destroyed.
   */
  func abandon() {
    lock.lock()
    // Only Armed -> Detached is an abandonment. A task in Draining already belongs
    // to settle(), so it is neither counted nor detached here.
    guard phase == .armed else {
      lock.unlock()
      return
    }
    phase = .detached
    lock.unlock()
    // The frame is closed here and the slot it took is handed back explicitly:
    // stop() only empties the queue and the deadline sweep only looks at the
    // queue, so a task that never settles would keep its slot forever.
    try? frame.close()
    camera?.abandonTask(self)
    camera?.countAbandoned()
  }

  var isDetached: Bool {
    lock.lock()
    defer { lock.unlock() }
    return phase == .detached
  }
}
