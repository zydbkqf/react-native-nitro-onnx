package com.margelo.nitro.onnx.vision.camera

import androidx.annotation.Keep
import androidx.camera.core.ImageProxy
import com.facebook.proguard.annotations.DoNotStrip
import com.margelo.nitro.core.AnyMap
import com.margelo.nitro.core.ArrayBuffer
import com.margelo.nitro.core.Promise
import org.json.JSONObject
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock

/**
 * The camera bridge. Everything that decides whether a frame runs lives in the
 * native scheduler behind this handle; this class only translates the Nitro
 * surface into calls on it.
 *
 * Business state (running, queue, in-flight) and the promise listener chain are
 * tracked separately: [stop] ends the business state synchronously and detaches
 * the listener chain without waiting for any JS promise to settle.
 */
// FrameOrientation, as the native side numbers it. Mirroring and transpose
// matter because a front camera and a rotated sensor both arrive that way.
private const val ORIENTATION_UP = 0
private const val ORIENTATION_ROTATE90 = 1
private const val ORIENTATION_ROTATE180 = 2
private const val ORIENTATION_ROTATE270 = 3
private const val ORIENTATION_FLIP_HORIZONTAL = 4
private const val ORIENTATION_FLIP_VERTICAL = 5
private const val ORIENTATION_TRANSPOSE = 6
private const val ORIENTATION_TRANSVERSE = 7

@Keep
@DoNotStrip
class HybridVisionCamera : HybridVisionCameraSpec() {

  private val stateLock = Any()
  private var handle: Long = 0L
  // A native call can outlive the JS object: inference does not answer to
  // Thread.interrupt(). Every unit of work takes a lease, and dispose() only
  // retires the handle — the last lease to exit destroys it. Nothing else is
  // safe, because `shutdownNow()` cannot prove a JNI call has returned.
  private var handleUsers = 0
  private var handleRetired = false
  private var applied = false
  private var processor: ((frame: HybridCameraFrameSpec) -> Promise<Promise<Unit>>)? = null
  private val sequence = AtomicLong(0)
  private val abandoned = AtomicLong(0)

  // One task at a time: `draining` gates admission, `activeTask` is what stop()
  // detaches when the listener chain has to go away early.
  private var draining = false
  private var activeTask: CameraTask? = null
  private var maxDeadlineNs: Long = 0L
  private var ticker: ScheduledExecutorService? = null

  // Pipeline mode replaces the processor for every frame once installed. Inference
  // is synchronous native work, so it runs on its own thread: the camera thread
  // that calls submitFrame must never wait for a stage.
  private var pipelineInstalled = false
  private var resultListener: ((resultJson: String, payloads: Array<PipelinePayload>) -> Unit)? = null
  private var pipelineWorker: ExecutorService? = null

  // A frame that is still open reads the ImageReader's buffers through the
  // handles it took onFrame - the native pipeline holds one until its run ends,
  // a delivered HybridCameraFrame holds one until JS closes it. Unbinding the use
  // cases recycles those buffers, so a stop waits for this count to reach zero.
  private val pipelineIdleLock = ReentrantLock()
  private val pipelineIdle = pipelineIdleLock.newCondition()
  private var pipelineFramesInFlight = 0

  /**
   * Waits until no open frame is left in either mode, up to [timeoutMs]. False
   * means the deadline hit, so the caller can decide instead of blocking forever.
   */
  internal fun awaitPipelineIdle(timeoutMs: Long): Boolean {
    val deadline = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(timeoutMs)
    pipelineIdleLock.lock()
    try {
      while (pipelineFramesInFlight > 0) {
        val remaining = deadline - System.nanoTime()
        if (remaining <= 0L) return false
        pipelineIdle.awaitNanos(remaining)
      }
    } catch (interrupted: InterruptedException) {
      Thread.currentThread().interrupt()
      return false
    } finally {
      pipelineIdleLock.unlock()
    }
    return true
  }

  private fun beginPipelineFrame() {
    pipelineIdleLock.lock()
    pipelineFramesInFlight += 1
    pipelineIdleLock.unlock()
  }

  private fun endPipelineFrame() {
    pipelineIdleLock.lock()
    pipelineFramesInFlight -= 1
    pipelineIdle.signalAll()
    pipelineIdleLock.unlock()
  }

  /** Takes one lease; 0 means the handle is gone and the caller must stop. */
  private fun acquireLease(): Long = synchronized(stateLock) {
    if (handle == 0L || handleRetired) return 0L
    handleUsers += 1
    handle
  }

  private fun releaseLease() {
    var destroy = 0L
    synchronized(stateLock) {
      handleUsers -= 1
      if (handleUsers == 0 && handleRetired && handle != 0L) {
        destroy = handle
        handle = 0L
      }
    }
    if (destroy != 0L) nativeDestroy(destroy)
  }

  private inline fun <T> withHandle(block: (Long) -> T): T? {
    val h = acquireLease()
    if (h == 0L) return null
    return try {
      block(h)
    } finally {
      releaseLease()
    }
  }

  /**
   * Options are applied once: a second call cannot resize a queue that already
   * holds frames, so it is ignored rather than silently changing behaviour.
   * Zero bounds keep the native defaults (33ms / 1000ms).
   */
  override fun configure(
    policy: FramePolicy,
    maxFps: Double,
    maxInFlight: Double,
    deadlineFactor: Double,
    minDeadlineNs: Double,
    maxDeadlineNs: Double,
  ) {
    synchronized(stateLock) {
      if (applied) return
      handle = nativeCreate(
        policy.value, maxFps, maxInFlight, deadlineFactor, minDeadlineNs, maxDeadlineNs,
      )
      applied = true
      // Nanoseconds, matching the native default. A millisecond-scale fallback
      // read here as ns used to make the tick period fall to its 8ms floor.
      this.maxDeadlineNs = if (maxDeadlineNs > 0.0) maxDeadlineNs.toLong() else 1_000_000_000L
      pipelineWorker = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "vc-pipeline").apply { isDaemon = true }
      }
    }
  }

  override fun start() {
    if (withHandle { nativeStart(it) } == null) return
    startTicker()
  }

  /**
   * Synchronous native state switch only: no new frames, queue cleared,
   * tasks marked cancelled. In-flight inference keeps running and the promise
   * listener chain is detached here without waiting for it to settle.
   */
  override fun stop() {
    withHandle { nativeStop(it) }
    stopTicker()
    abandonActiveTask()
  }

  override val running: Boolean
    get() = withHandle { nativeRunning(it) } ?: false

  override val stats: CameraStats
    get() {
      val values = withHandle { nativeStats(it) } ?: return EMPTY_STATS
      return CameraStats(
        values[0], values[1], values[2], values[3], values[4], values[5], values[6],
        values[7], values[8], values[9], values[10], values[11], values[12], values[13],
        values[14], values[15], values[16], values[17], values[18],
      )
    }

  override fun setProcessor(processor: (frame: HybridCameraFrameSpec) -> Promise<Promise<Unit>>) {
    this.processor = processor
  }

  /**
   * Installs the native pipeline. A context that cannot be encoded, or a handle
   * that no longer resolves, throws here: a pipeline that would fail every frame
   * must not look installed.
   */
  override fun setPipeline(entries: Array<PipelineEntry>) {
    val installed = withHandle { h ->
      val handles = DoubleArray(entries.size) { entries[it].stageHandle }
      val contexts = Array(entries.size) { encodeContext(entries[it].context).toByteArray(Charsets.UTF_8) }
      nativeSetPipeline(h, handles, contexts)
    } ?: throw IllegalStateException("configure() must be called before setPipeline()")
    val stageCount = installed[0].toInt()
    val missing = installed[1].toInt()
    when {
      missing == -2 -> throw IllegalArgumentException("a pipeline context is not JSON-serializable")
      missing == -3 -> throw IllegalStateException("native pipeline setup failed")
      missing >= 0 -> throw IllegalArgumentException("stage $missing no longer resolves (it was released)")
    }
    synchronized(stateLock) { pipelineInstalled = stageCount > 0 }
  }

  override fun setResultListener(listener: (resultJson: String, payloads: Array<PipelinePayload>) -> Unit) {
    // The pipeline worker takes the listener under the same lock: a detach that
    // lands mid-frame must not be observed half-applied, and the last read must
    // not see a stale one either.
    synchronized(stateLock) { resultListener = listener }
  }

  /** Frees the slot a mounted view installed, so JS can listen again. */
  fun detachResultListener() {
    synchronized(stateLock) { resultListener = null }
  }

  /**
   * AnyMap only holds JSON values, so the text form is exact. An explicit null
   * is encoded as `null` rather than dropped: `PipelineValue` allows it, and a
   * stage may distinguish "absent" from "set to null".
   */
  private fun encodeContext(context: AnyMap): String {
    val map = context.toHashMap()
    val json = JSONObject()
    for ((key, value) in map) {
      json.put(key, value ?: JSONObject.NULL)
    }
    return json.toString()
  }

  /**
   * Frame entry for a host adapter (CameraX ImageAnalysis, or a VisionCamera
   * output). Returns 0 when accepted, otherwise a drop code: notRunning(1),
   * fpsLimit(2), backpressure(3), released(4), unsupportedLayout(5),
   * invalidView(6). A refused frame is closed by the native layer, so the
   * adapter must not touch or close it again.
   */
  fun submitFrame(image: ImageProxy, timestampNs: Long, rotationDegrees: Int): Int {
    val result = withHandle { h ->
      nativeSubmitFrame(h, image, timestampNs, sequence.incrementAndGet(), rotationDegrees)
    }
    if (result == null) {
      image.close()
      return 1
    }
    if (result == 0) drain()
    return result
  }

  /**
   * The analysed frame with this sequence that produced a result, encoded as
   * JPEG.
   *
   * This is the frame the overlay described, not a sensor still: the pixels are
   * the ones the operator just confirmed, which is the point of storing it as
   * evidence. It is copied out on the pipeline worker, so the answer survives
   * the frame's deadline and leaving the camera. The last few results are kept
   * (four), so a sequence can still be asked for after the UI queue caught up.
   * Throws when that sequence is not held any more.
   *
   * Orientation is applied here, once, during encoding: rotating NV12 before
   * JPEG keeps the encode single-pass, and the native side never needs a rotate
   * path of its own.
   */
  override fun captureFrame(sequence: Double): ArrayBuffer {
    val packed = withHandle { h -> nativeCaptureFrame(h, sequence.toLong()) }
      ?: throw IllegalStateException(
        "no analysed frame for sequence $sequence (unknown, evicted, or being captured)"
      )
    @Suppress("UNCHECKED_CAST")
    val nv12 = packed[0] as ByteArray
    val shape = packed[1] as IntArray
    // A boxed Long: the sequence outgrows an int after long runs, and a truncated
    // value would make consume/release miss the entry it reserved.
    val frameSequence = packed[2] as Long
    // The native entry stays until the bytes are in the caller's hands, so a
    // failed encode can be retried with the same sequence. The acquisition
    // reserves the sequence, though, so a failure has to hand it back: otherwise
    // the retry would look like a concurrent capture and be rejected too.
    try {
      val jpeg = encodeFrame(nv12, shape[0], shape[1], shape[2])
      if (jpeg.isEmpty()) throw IllegalStateException("snapshot could not be encoded")
      val direct = ByteBuffer.allocateDirect(jpeg.size)
      direct.put(jpeg)
      direct.rewind()
      val result = ArrayBuffer.wrap(direct)
      withHandle { h -> nativeConsumeSnapshot(h, frameSequence) }
      return result
    } catch (t: Throwable) {
      withHandle { h -> nativeReleaseSnapshot(h, frameSequence) }
      throw t
    }
  }

  /** The newest result's frame; same path as [captureFrame], with "newest" = -1. */
  override fun captureLastFrame(): ArrayBuffer = captureFrame(-1.0)

  private class EncodedFrame(val bytes: ByteArray, val width: Int, val height: Int)

  /** NV12 to upright JPEG: orientation, then NV21 (what YuvImage speaks). */
  private fun encodeFrame(nv12: ByteArray, width: Int, height: Int, orientation: Int): ByteArray {
    val upright = transformFrame(nv12, width, height, orientation)
    val nv21 = ByteArray(upright.bytes.size)
    System.arraycopy(upright.bytes, 0, nv21, 0, upright.width * upright.height)
    val uvStart = upright.width * upright.height
    var i = uvStart
    while (i + 1 < nv21.size) {
      nv21[i] = upright.bytes[i + 1]
      nv21[i + 1] = upright.bytes[i]
      i += 2
    }
    val out = ByteArrayOutputStream()
    val image = YuvImage(nv21, ImageFormat.NV21, upright.width, upright.height, null)
    if (!image.compressToJpeg(Rect(0, 0, upright.width, upright.height), 92, out)) return ByteArray(0)
    return out.toByteArray()
  }

  /**
   * Applies one of the eight FrameOrientation cases to a dense NV12 buffer.
   * Luma and chroma are mapped with the same rule against their own dimensions,
   * so a rotation of the pairs stays aligned with the rotated luma.
   */
  private fun transformFrame(src: ByteArray, width: Int, height: Int, orientation: Int): EncodedFrame {
    if (orientation == ORIENTATION_UP || orientation !in ORIENTATION_UP..ORIENTATION_TRANSVERSE) {
      return EncodedFrame(src, width, height)
    }
    val swapped = orientation == ORIENTATION_ROTATE90 || orientation == ORIENTATION_ROTATE270 ||
      orientation == ORIENTATION_TRANSPOSE || orientation == ORIENTATION_TRANSVERSE
    val dstWidth = if (swapped) height else width
    val dstHeight = if (swapped) width else height
    val out = ByteArray(src.size)

    for (y in 0 until height) {
      for (x in 0 until width) {
        val dx = mapX(x, y, width, height, orientation)
        val dy = mapY(x, y, width, height, orientation)
        out[dy * dstWidth + dx] = src[y * width + x]
      }
    }

    val cw = (width + 1) / 2
    val ch = (height + 1) / 2
    val dcw = (dstWidth + 1) / 2
    val luma = width * height
    for (cy in 0 until ch) {
      for (cx in 0 until cw) {
        val dx = mapX(cx, cy, cw, ch, orientation)
        val dy = mapY(cx, cy, cw, ch, orientation)
        val from = luma + (cy * cw + cx) * 2
        val to = luma + (dy * dcw + dx) * 2
        out[to] = src[from]
        out[to + 1] = src[from + 1]
      }
    }
    return EncodedFrame(out, dstWidth, dstHeight)
  }

  private fun mapX(x: Int, y: Int, width: Int, height: Int, orientation: Int): Int = when (orientation) {
    ORIENTATION_ROTATE90 -> height - 1 - y
    ORIENTATION_ROTATE180, ORIENTATION_FLIP_HORIZONTAL -> width - 1 - x
    ORIENTATION_ROTATE270 -> y
    ORIENTATION_TRANSPOSE -> y
    ORIENTATION_TRANSVERSE -> height - 1 - y
    else -> x
  }

  private fun mapY(x: Int, y: Int, width: Int, height: Int, orientation: Int): Int = when (orientation) {
    ORIENTATION_ROTATE90, ORIENTATION_TRANSPOSE -> x
    ORIENTATION_ROTATE180, ORIENTATION_FLIP_VERTICAL -> height - 1 - y
    ORIENTATION_ROTATE270 -> width - 1 - x
    ORIENTATION_TRANSVERSE -> width - 1 - x
    else -> y
  }

  /**
   * Pumps one task at a time. Called from the adapter thread after a frame was
   * accepted and again when a task settles; never blocks on the task itself.
   */
  private fun drain() {
    val h: Long
    val pipeline: Boolean
    synchronized(stateLock) {
      if (draining) return
      draining = true
      h = handle
      pipeline = pipelineInstalled
    }

    if (h == 0L) {
      releaseAdmission()
      return
    }
    if (pipeline) {
      submitPipeline(h)
      return
    }

    while (true) {
      // The lease covers the frame until the task settles: the scheduler and the
      // frame pointer must not die under a JS callback that is still running.
      val handle = acquireLease()
      if (handle == 0L) {
        releaseAdmission()
        return
      }
      val pointer = nativeTake(handle)
      if (pointer == 0L) {
        releaseLease()
        releaseAdmission()
        return
      }

      val info = nativeFrameInfo(pointer)
      // Held until the frame closes, not until the promise settles: the JS side
      // may keep the handle and read pixels after the callback returned, and a
      // stop() must not unbind the reader under it. The close hook fires exactly
      // once, from settle() or from abandon().
      beginPipelineFrame()
      val frame = HybridCameraFrame(pointer, info[0], info[1], info[2], info[3]) {
        endPipelineFrame()
      }
      val callback = processor
      if (callback == null) {
        // No processor: the task is over before it started.
        frame.close()
        nativeComplete(handle)
        releaseLease()
        continue
      }

      val task = CameraTask(this, frame, holdsLease = true)
      synchronized(stateLock) { activeTask = task }
      try {
        // Outer promise: did the callback get scheduled. Inner promise: did the
        // work finish. Both paths must free the slot exactly once.
        callback(frame)
          .then { inner -> inner.then { task.settle() }.catch { task.settle() } }
          .catch { task.settle() }
      } catch (t: Throwable) {
        task.settle()
      }
      return
    }
  }

  /**
   * One frame through the native pipeline on the worker thread. `draining` stays
   * held for the whole run, so a burst of frames queues in the scheduler instead
   * of piling up stage calls.
   */
  private fun submitPipeline(handle: Long) {
    val worker = synchronized(stateLock) { pipelineWorker }
    if (worker == null) {
      releaseAdmission()
      return
    }

    try {
      worker.execute {
        // Counted while the frame holds the reader's buffers; a stop before
        // unbind waits on this.
        beginPipelineFrame()
        try {
          val packed = withHandle { h ->
            // 0..4: a frame ran (completed or not). 5: nothing was queued.
            val status = nativeRunPipeline(h)
            if (status in 0..4) nativeTakeResult(h) else null
          }
          if (packed != null) {
            val json = String(packed[0] as ByteArray, Charsets.UTF_8)
            val listener = synchronized(stateLock) { resultListener }
            listener?.invoke(json, decodePayloads(packed))
          }
        } catch (t: Throwable) {
          // A throwing listener must not wedge the pump; the native slot is
          // already taken, and the next frame starts fresh.
        } finally {
          endPipelineFrame()
          releaseAdmission()
          // Frames accepted while this one ran still need a pump.
          drain()
        }
      }
    } catch (rejected: RejectedExecutionException) {
      // dispose() shut the worker down between the read and the submit; the
      // admission still has to be released so a later start does not think a
      // frame is in flight.
      releaseAdmission()
    }
  }

  /**
   * Unpacks the native result batch into Nitro structs.
   *
   * Every payload becomes an owning `ArrayBuffer` over a direct buffer: the
   * floats were already copied across JNI, so this is the one copy JS never
   * sees. Owning matters — a non-owning buffer is only safe on the JS thread
   * inside the synchronous call, and this one outlives that by design.
   */
  private fun decodePayloads(packed: Array<Any>): Array<PipelinePayload> {
    val keys = packed[1] as Array<String>
    val types = packed[2] as Array<String>
    val shapes = packed[3] as IntArray
    val bytes = packed[4] as ByteArray

    val out = Array(keys.size) { index ->
      val rows = shapes[index * 2]
      val dims = shapes[index * 2 + 1]
      val kind = if (types[index] == "uint8") PipelinePayloadDtype.UINT8 else PipelinePayloadDtype.FLOAT32
      val byteCount = rows * dims * if (kind == PipelinePayloadDtype.UINT8) 1 else 4
      val direct = ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder())
      if (byteCount > 0) {
        // A byte offset, not a per-payload index: the payloads share one flat
        // byte array in element order, so each slice starts where the previous
        // one ended — 4 bytes per float, 1 per mask pixel.
        direct.put(bytes, byteOffset(shapes, types, index), byteCount)
      }
      PipelinePayload(keys[index], rows.toDouble(), dims.toDouble(), kind, ArrayBuffer.wrap(direct))
    }
    return out
  }

  private fun byteOffset(shapes: IntArray, types: Array<String>, index: Int): Int {
    var sum = 0
    for (before in 0 until index) {
      val count = shapes[before * 2] * shapes[before * 2 + 1]
      sum += count * if (types[before] == "uint8") 1 else 4
    }
    return sum
  }

  private fun releaseAdmission() {
    synchronized(stateLock) { draining = false }
  }

  /** Called by [CameraTask.settle] once a task is over, whatever the outcome. */
  internal fun completeTask(task: CameraTask) {
    // Native complete runs under its own lease; the task's lease is released
    // afterwards, so a dispose() in between always waits for this call.
    withHandle { nativeComplete(it) }
    synchronized(stateLock) {
      if (activeTask === task) activeTask = null
      draining = false
    }
    if (task.holdsLease) releaseLease()
    drain()
  }

  /** Closes a detached task's lease without touching the scheduler. */
  internal fun releaseTaskLease() {
    releaseLease()
  }

  /**
   * Hands back the slot a detached task occupied. `stop()` clears the queue but
   * leaves a running frame counted as in flight, so without this the slot would
   * stay taken and `take()` would return nothing after a restart.
   */
  internal fun abandonTaskSlot() {
    withHandle { nativeAbandon(it) }
  }

  /** A task was disconnected without settling; the JS promise may stay pending. */
  internal fun countAbandoned() {
    abandoned.incrementAndGet()
  }

  /** How many promises native gave up waiting for. Diagnostics only. */
  val abandonedCount: Long
    get() = abandoned.get()

  private fun abandonActiveTask() {
    val task = synchronized(stateLock) {
      val current = activeTask
      activeTask = null
      draining = false
      current
    }
    // Detach the listener chain without touching the frame or the slot: native
    // stop() already cleared the queue, and an in-flight frame is closed by its
    // deadline (or by the adapter when the task returns).
    task?.abandon()
  }

  private fun startTicker() {
    stopTicker()
    val periodMs = maxOf(8L, minOf(50L, maxDeadlineNs / 4_000_000L))
    val exec = Executors.newSingleThreadScheduledExecutor { runnable ->
      Thread(runnable, "vc-deadline").apply { isDaemon = true }
    }
    ticker = exec
    exec.scheduleAtFixedRate({
      withHandle { nativeTick(it) }
    }, periodMs, periodMs, TimeUnit.MILLISECONDS)
  }

  private fun stopTicker() {
    val exec = synchronized(stateLock) {
      val current = ticker
      ticker = null
      current
    }
    exec?.shutdownNow()
  }

  override fun dispose() {
    stopTicker()
    abandonActiveTask()
    var worker: ExecutorService? = null
    var stopNow = 0L
    synchronized(stateLock) {
      worker = pipelineWorker
      pipelineWorker = null
      pipelineInstalled = false
      resultListener = null
      // Retire, do not free: a worker can be inside nativeRunPipeline right now.
      handleRetired = true
      if (handle != 0L) {
        // The stop below runs after this block, so it needs a lease of its own:
        // without one the last other lease can release and destroy the handle in
        // between, and nativeStop would write into freed scheduler state.
        handleUsers += 1
        stopNow = handle
      }
    }
    // Stop before shutdown: a worker inside nativeRunPipeline may be waiting out
    // a JS stage timeout, and cancelRun() is what wakes it.
    if (stopNow != 0L) {
      nativeStop(stopNow)
      releaseLease()
    }
    // shutdown() refuses new work but lets the running JNI call return; the
    // destroy happens in releaseLease, on the thread that held the last lease.
    worker?.shutdown()
    super.dispose()
  }

  companion object {
    /**
     * The newest instance. A platform adapter created on the Kotlin side (a
     * VisionCamera output, an ImageAnalysis analyzer) needs to reach the same
     * camera JS configured, and Nitro gives no way to look one up by name.
     */

    private val EMPTY_STATS = CameraStats(
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
      0.0, 0.0, 0.0, 0.0, 0.0,
    )

    @JvmStatic private external fun nativeCreate(
      policy: Int,
      maxFps: Double,
      maxInFlight: Double,
      deadlineFactor: Double,
      minDeadlineNs: Double,
      maxDeadlineNs: Double,
    ): Long

    @JvmStatic private external fun nativeDestroy(handle: Long)

    @JvmStatic private external fun nativeStart(handle: Long)

    @JvmStatic private external fun nativeStop(handle: Long)

    @JvmStatic private external fun nativeTick(handle: Long)

    @JvmStatic private external fun nativeRunning(handle: Long): Boolean

    @JvmStatic private external fun nativeStats(handle: Long): DoubleArray

    @JvmStatic private external fun nativeSubmitFrame(
      handle: Long, image: ImageProxy, timestampNs: Long, sequence: Long, rotationDegrees: Int,
    ): Int

    @JvmStatic private external fun nativeTake(handle: Long): Long

    @JvmStatic private external fun nativeComplete(handle: Long)

    /** Returns the slot of a frame that will never finish; see [abandonTaskSlot]. */
    @JvmStatic private external fun nativeAbandon(handle: Long)

    @JvmStatic private external fun nativeFrameInfo(pointer: Long): DoubleArray

    /**
     * `contextsUtf8` is one JSON document per stage, encoded by [encodeContext]:
     * the native side parses it back into an AnyMap, so no per-key JNI converter
     * is needed for a value domain that is already JSON's.
     */
    @JvmStatic private external fun nativeSetPipeline(
      handle: Long, stageHandles: DoubleArray, contextsUtf8: Array<ByteArray>,
    ): DoubleArray

    @JvmStatic private external fun nativeRunPipeline(handle: Long): Int

    /**
     * Returns [nv12 bytes, int[]{width, height, orientation}] for the frame with
     * this sequence, reserving it; `sequence <= 0` means the newest one, and
     * null means that frame is gone or another capture already holds it.
     */
    @JvmStatic private external fun nativeCaptureFrame(handle: Long, sequence: Long): Array<Any>?

    /** Drops the reservation after a failed encode; the frame stays retryable. */
    @JvmStatic private external fun nativeReleaseSnapshot(handle: Long, sequence: Long)

    /** Confirms the handoff: removes the frame and its reservation. */
    @JvmStatic private external fun nativeConsumeSnapshot(handle: Long, sequence: Long)

    @JvmStatic private external fun nativeTakeResult(handle: Long): Array<Any>?
  }
}
