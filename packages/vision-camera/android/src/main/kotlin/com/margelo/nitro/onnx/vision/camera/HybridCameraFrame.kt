package com.margelo.nitro.onnx.vision.camera

import androidx.annotation.Keep
import com.facebook.proguard.annotations.DoNotStrip
import java.util.concurrent.atomic.AtomicBoolean

/**
 * A frame handle. The pixels stay behind a native lease; this object carries the
 * metadata and the address, so closing it is one native call and never a copy.
 */
@Keep
@DoNotStrip
class HybridCameraFrame(
  private val nativePointer: Long,
  override val width: Double,
  override val height: Double,
  override val timestamp: Double,
  override val sequence: Double,
  /** Runs once, after the native frame is released; the camera idles on it. */
  private val onClosed: (() -> Unit)? = null,
) : HybridCameraFrameSpec() {
  // dispose() runs on the JS/GC thread, settle/abandon on a promise thread: this
  // has to be one atomic transition, or nativeReleaseFrame runs twice.
  private val closed = AtomicBoolean(false)

  // The pointer is read by the JS thread and freed on a promise thread, so every
  // native call runs under the same lock as the release. The atomic above only
  // keeps the release single-shot.
  private val pointerLock = Any()

  /**
   * Closed or past the deadline, whichever came first. The deadline half is
   * judged natively: only the scheduler's clock and the frame's deadline are
   * authoritative there, and a JS-side timer would drift from them.
   */
  override val expired: Boolean
    get() = synchronized(pointerLock) {
      if (closed.get()) return true
      nativeFrameExpired(nativePointer)
    }

  /** Nitro disposes the handle when JS drops it; the lease must go with it. */
  override fun dispose() {
    close()
    super.dispose()
  }

  override fun close() {
    // The release happens under the lock: a reader that already passed the closed
    // check must not see the pointer freed mid-call.
    val released = synchronized(pointerLock) {
      if (!closed.compareAndSet(false, true)) return
      if (nativePointer != 0L) nativeReleaseFrame(nativePointer)
      true
    }
    if (released) onClosed?.invoke()
  }

  /**
   * Reads one byte of the plane at (x, y). Returns -1 when the frame is closed or
   * past its deadline, so a caller never dereferences a released buffer.
   *
   * Debug aid, not API: no spec declares it, so third-party code must not rely
   * on it surviving a version bump.
   */
  internal fun sample(plane: Int, x: Int, y: Int): Int = synchronized(pointerLock) {
    if (closed.get()) return -1
    nativeSample(nativePointer, plane, x, y)
  }

  companion object {
    @JvmStatic private external fun nativeReleaseFrame(pointer: Long)

    @JvmStatic private external fun nativeFrameExpired(pointer: Long): Boolean

    @JvmStatic private external fun nativeSample(pointer: Long, plane: Int, x: Int, y: Int): Int
  }
}
