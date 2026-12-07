package com.margelo.nitro.onnx.vision.camera

import java.util.concurrent.atomic.AtomicReference

/**
 * One processor task: armed (the callback may still settle), draining (a settle
 * arrived and the frame is being released), detached (the listener chain is gone).
 *
 * [Phase.Armed] means the callback was handed out and its promise may still settle.
 * [Phase.Draining] means a settle arrived and the frame/slot is being released.
 * [Phase.Detached] means the listener chain is gone: every later callback is
 * discarded and never touches native state.
 *
 * `Detached` says nothing about the JS promise having settled. A promise that stays
 * pending forever leaves the JS side pending; what is guaranteed here is only that
 * its late resolve/reject cannot reach a released handle.
 */
internal class CameraTask(
  private val camera: HybridVisionCamera,
  val frame: HybridCameraFrame,
  /** The drain loop holds a native lease for this frame until it settles. */
  val holdsLease: Boolean,
) {
  private enum class Phase { Armed, Draining, Detached }

  // One atomic owns the phase, so settle and abandon cannot both win: the
  // transition itself is the lock, and the winner alone touches the lease.
  private val phase = AtomicReference(Phase.Armed)

  /**
   * Called from the resolve and the reject path. Safe to call after [abandon]:
   * once detached it returns without touching the frame or the camera. Only the
   * caller that moves Armed -> Draining owns the completion.
   */
  fun settle() {
    if (!phase.compareAndSet(Phase.Armed, Phase.Draining)) return
    frame.close()
    camera.completeTask(this)
    phase.set(Phase.Detached)
  }

  /**
   * Native gives up waiting: stop(), release(), or a deadline sweep. The promise
   * may still be pending, so this only disconnects the listener chain; it does not
   * claim the promise was destroyed. A task already in Draining belongs to settle.
   */
  fun abandon() {
    if (!phase.compareAndSet(Phase.Armed, Phase.Detached)) return
    // The frame is closed here, and the slot it took is handed back explicitly:
    // stop() only empties the queue and the deadline sweep only looks at the
    // queue, so a task that never settles would keep its slot forever. The lease
    // still has to go too: a detached task will never call completeTask().
    if (holdsLease) {
      frame.close()
      camera.abandonTaskSlot()
      camera.releaseTaskLease()
    }
    camera.countAbandoned()
  }

  fun isDetached(): Boolean = phase.get() == Phase.Detached
}
