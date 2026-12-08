package com.margelo.nitro.onnx.vision.camera

import android.Manifest
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.content.Context
import android.os.Handler
import android.os.Looper
import android.content.pm.PackageManager
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.graphics.RectF
import android.graphics.SurfaceTexture
import android.view.Surface
import android.view.TextureView
import android.view.View
import android.widget.FrameLayout
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraInfo
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.SurfaceRequest
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.facebook.react.uimanager.ThemedReactContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.atan2
import android.graphics.Matrix

/**
 * The preview half of the camera: it owns the capture session, feeds every frame
 * to the `controller` it was given and draws the primitives that came back with
 * the last result.
 *
 * One process has one session, which is why `start()` on a controller that is
 * already running headless throws instead of quietly opening a second binding.
 *
 * The preview is a `TextureView` fed straight into the `Preview` use case:
 * handing the camera its own surface keeps the surface request off CameraX's
 * internal `PreviewView` pipeline, which never completed on some HyperOS devices
 * (session configuration timed out with a list-of-surfaces future). A
 * `TextureView` rather than a `SurfaceView` because the sensor buffer has to be
 * turned upright, and only a real view transform does that.
 */
private const val SETTLE_MS = 400L
/** `|z|` beyond this fraction of g means the phone lies flat, within ~23deg. */
private const val FLAT_GRAVITY = 0.92f * SensorManager.GRAVITY_EARTH
/**
 * How long a stop waits for the frame inside the pipeline to leave before it
 * unbinds. `camera.stop()` cancels the run, so a frame returns within one stage
 * timeout; the bound only exists so a stuck worker cannot pin the reader.
 */
private const val PIPELINE_IDLE_TIMEOUT_MS = 1000L

class HybridCameraView(private val reactContext: ThemedReactContext) : HybridCameraViewSpec() {
  private val root = FrameLayout(reactContext)
  private val preview = TextureView(reactContext)
  private var pendingSurfaceRequest: SurfaceRequest? = null
  // Degrees the texture has to be turned to stand upright; the camera writes the
  // sensor buffer unrotated, so without it a portrait window shows the image
  // sideways and every overlay box is offset by a quarter turn.
  // CameraX already hands the surface a transform that makes the preview upright,
  // so the view must not rotate again: an extra quarter turn is what made the
  // image come out sideways on devices with a 90deg sensor.
  /**
   * Aspect of the buffers CameraX writes into the surface. It is the picture
   * aspect as delivered (CameraX already rotates the frame for the pose it was
   * bound in), so the transform uses it instead of assuming a sensor ratio.
   */
  private var bufferAspect = 4.0 / 3.0
  /** Centered camera rectangle in root coordinates, handed to the overlay. */
  private val previewBounds = RectF()
  private val overlay = CameraOverlayView(reactContext)

  // The view owns the controller: one `active` state manages the session and
  // the pipeline, and `getController()` is only an escape hatch for callers that
  // need `stats` or a processor. It is configured here with the defaults a view
  // cannot expose as props.
  private val camera = HybridVisionCamera().apply {
    configure(FramePolicy.LATEST, 30.0, 2.0, 0.0, 0.0, 0.0)
  }
  /**
   * Follows how the phone is held, because a portrait-locked host keeps
   * `Display.rotation` at 0 while the operator turns the phone sideways.
   *
   * The angle comes from gravity: the fused orientation sensor reports
   * `ORIENTATION_UNKNOWN` once the phone is tilted back, which is exactly the
   * pose a scanner is used in.
   */
  private val tiltListener = object : SensorEventListener {
    override fun onSensorChanged(event: SensorEvent) {
      val gx = event.values[0]
      val gy = event.values[1]
      // Lying flat there is no in-plane angle: keep the last one, the way the
      // system camera does instead of guessing a corner.
      if (abs(event.values[2]) > FLAT_GRAVITY) {
        candidateRotation = -1
        return
      }
      // Zero in portrait, growing clockwise: Surface.ROTATION counts the same
      // way, so the quadrant can be mapped straight across.
      val angle = Math.toDegrees(atan2(gx.toDouble(), gy.toDouble()))
      val quadrant = (((Math.round(angle / 90.0).toInt()) % 4) + 4) % 4
      val rotation = when (quadrant) {
        1 -> Surface.ROTATION_90
        2 -> Surface.ROTATION_180
        3 -> Surface.ROTATION_270
        else -> Surface.ROTATION_0
      }
      // One noisy sample must not retag every frame: wait for it to hold. A
      // still phone sends no further events, so the deadline needs its own timer.
      if (rotation == candidateRotation) return
      candidateRotation = rotation
      mainHandler.removeCallbacks(settleCheck)
      mainHandler.postDelayed(settleCheck, SETTLE_MS)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
  }

  /** Applies the candidate rotation once it has been held for `SETTLE_MS`. */
  private val settleCheck = Runnable {
    val rotation = candidateRotation
    if (rotation >= 0) applyPhysicalRotation(rotation)
  }

  private val mainHandler = Handler(Looper.getMainLooper())
  private val sensorManager = reactContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
  private val gravitySensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
  // The angle the operator holds the phone at, as `Surface.ROTATION_*`. The window
  // is pinned by the host, so this is the only honest value for the buffers'
  // metadata: a snapshot tagged with the window's rotation comes out sideways.
  private var physicalRotation = Surface.ROTATION_0
  // Written on the sensor thread, read by the main-thread settle check.
  @Volatile private var candidateRotation = -1
  private var started = false
  // True from the moment this view starts the controller until it stops it.
  // `running` alone cannot tell our own in-flight start from a headless start().
  private var controllerOwned = false
  private var provider: ProcessCameraProvider? = null
  // Only our own use cases are unbound: the provider is process-wide, and
  // unbindAll() would also detach a scanner or capture flow owned by the host.
  private var previewUseCase: Preview? = null
  private var analysisUseCase: ImageAnalysis? = null
  private var analyzerExecutor: ExecutorService? = null
  // A stop unbinds off the UI thread, after the pipeline frame it still owns has
  // left. A start that lands meanwhile waits for it instead of binding a second
  // Preview next to the old one, which CameraX refuses.
  private var unbindInProgress = false
  private var generation = 0
  private var control: CameraControl? = null
  private var info: CameraInfo? = null
  private var tapDetector: GestureDetector? = null
  private var scaleDetector: ScaleGestureDetector? = null
  private var controllerDisposed = false
  // Pinch owns this ratio, not the prop: a pinch must keep working when JS keeps
  // sending the same zoom value, and a new prop value wins over it.
  private var currentZoom = 1.0
  private var zoomBase = 1.0
  // Android's scaleFactor is the delta since the last event, so it must be
  // accumulated; iOS's UIPinchGestureRecognizer.scale is already cumulative.
  private var pinchScale = 1.0

  // Depth-1 UI slot. The native slot frees as soon as a result is taken, so
  // without this a busy UI thread would queue one closure per frame; drawing
  // only ever needs the newest one.
  private val resultLock = Any()
  private var pendingResultJson: String? = null
  private var pendingPayloads: Array<PipelinePayload> = emptyArray()
  private var resultDrainPending = false

  override val view: View get() = root

  init {

    runCatching {
      sensorManager?.registerListener(tiltListener, gravitySensor, SensorManager.SENSOR_DELAY_UI)
    }
    preview.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
      override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
        // The texture arrives after the request on a first mount, so whichever
        // comes second completes it.
        providePendingSurface()
        fitPreviewToAspect()
      }

      override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) = Unit

      override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
        // The camera still owns the buffer while the session runs; dropping it
        // here would leave CameraX writing into a released texture.
        return !started && pendingSurfaceRequest == null
      }

      override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit
    }
    tapDetector = GestureDetector(reactContext, object : GestureDetector.SimpleOnGestureListener() {
      override fun onDown(event: MotionEvent) = true

      override fun onSingleTapUp(event: MotionEvent): Boolean {
        // Pinch stays available even when JS owns the tap gesture.
        if (tapToFocus == false) return true
        focusAt(
          (event.x / preview.width.coerceAtLeast(1)).toDouble().coerceIn(0.0, 1.0),
          (event.y / preview.height.coerceAtLeast(1)).toDouble().coerceIn(0.0, 1.0),
        )
        return true
      }
    })
    scaleDetector = ScaleGestureDetector(reactContext,
      object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        // Relative to the ratio the pinch started at, so a long gesture cannot
        // compound detector values frame by frame.
        override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
          zoomBase = currentZoom
          pinchScale = 1.0
          return control != null
        }

        override fun onScale(detector: ScaleGestureDetector): Boolean {
          pinchScale *= detector.scaleFactor
          setZoomRatio(zoomBase * pinchScale)
          return true
        }
      })
    // A Preview use case bound before the PreviewView has a size leaves CameraX
    // waiting on a surface request that never completes; start after layout instead.
    root.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
      fitPreviewToAspect()
      if (active && !started) startSession()
    }
    // Props land before the first update; the listener is installed there.
    // The overlay maps source pixels onto the upright preview rectangle.
    root.addView(preview, matchParent())
    root.addView(overlay, matchParent())
  }

  override var active: Boolean = false
    set(value) {
      if (field == value) return
      field = value
      if (value) startSession() else stopSession()
    }

  // The controller is configured from the start, so a pipeline change never
  // depends on the async camera bind: capture lifecycle and pipeline install
  // are independent.
  override var pipeline: Array<PipelineEntry>? = null
    set(value) {
      field = value
      applyPipeline()
    }

  override var onResult: ((resultJson: String) -> Unit)? = null

  override var onPayloads: ((resultJson: String, payloads: Array<PipelinePayload>) -> Unit)? = null

  override var zoom: Double? = null
    set(value) {
      field = value
      applyZoom()
    }

  override var facing: CameraFacing? = CameraFacing.BACK
    set(value) {
      if (field == value) return
      field = value
      // The lens is the input: CameraX only swaps it by rebinding the use cases.
      if (started) {
        stopSession()
        startSession()
      }
    }

  override var resizeMode: CameraResizeMode? = CameraResizeMode.COVER
    set(value) {
      if (field == value) return
      field = value
      fitPreviewToAspect()
    }

  override var tapToFocus: Boolean? = true

  /** Zoom is always clamped to what the device reports, never NaN or below 1. */
  private fun applyZoom() {
    setZoomRatio(zoom ?: return)
  }

  /** One clamp for the prop and the pinch; both end up as a lens ratio. */
  private fun setZoomRatio(target: Double) {
    val control = control ?: return
    val range = info?.zoomState?.value ?: return
    // CameraX wants a linear ratio; the bounds come from the device, so a stale
    // prop after a device switch cannot ask for more than the lens has.
    val clamped = target.coerceIn(range.minZoomRatio.toDouble(), range.maxZoomRatio.toDouble())
    // CameraControl rejects calls off the UI thread, and JS calls arrive on its own.
    preview.post { control.setZoomRatio(clamped.toFloat()) }
    currentZoom = clamped
  }

  override fun focusAt(x: Double, y: Double) {
    // CameraControl needs the UI thread; JS calls arrive on the JS thread.
    preview.post {
      val control = control ?: return@post
      val width = preview.width.takeIf { it > 0 } ?: return@post
      val height = preview.height.takeIf { it > 0 } ?: return@post
      // View coordinates in, sensor point out: `MeteringPointFactory` is the only
      // place that knows the crop between the two.
      val point = SurfaceOrientedMeteringPointFactory(width.toFloat(), height.toFloat())
        .createPoint((x.coerceIn(0.0, 1.0) * width).toFloat(), (y.coerceIn(0.0, 1.0) * height).toFloat())
      control.startFocusAndMetering(
        FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
          .setAutoCancelDuration(3, java.util.concurrent.TimeUnit.SECONDS)
          .build()
      )
    }
  }

  override fun getMaxZoom(): Double = (info?.zoomState?.value?.maxZoomRatio ?: 1f).toDouble()

  override fun getController(): HybridVisionCameraSpec = camera

  /** A failed install already surfaced at mount time; per-frame it would only
   * repeat the same exception, and the frames keep flowing without a pipeline. */
  private fun applyPipeline() {
    try {
      camera.setPipeline(pipeline ?: emptyArray())
    } catch (error: Throwable) {
      android.util.Log.e("CameraView", "setPipeline failed: ${error.message}")
    }
  }

  private val touchListener = View.OnTouchListener { _, event ->
    // Both observe the same stream: a two-finger move is a pinch, a single tap
    // focuses. Neither consumes the event, so React children still get theirs.
    scaleDetector?.onTouchEvent(event)
    tapDetector?.onTouchEvent(event)
    true
  }

  /**
   * Rotates and letterboxes the preview with a texture transform.
   *
   * The camera writes the sensor buffer into the whole view, so the correction
   * has to be a transform of that texture: rotating the view instead would leave
   * the buffer sideways (a SurfaceView ignores the transform entirely), and
   * resizing the view box would change the resolution CameraX picks.
   */
  private fun fitPreviewToAspect() {
    val viewWidth = preview.width
    val viewHeight = preview.height
    if (viewWidth <= 0 || viewHeight <= 0) return
    // CameraX turns the buffer for the pose the phone is held in, but the view
    // itself sits inside a window that has turned as well: the picture arrives
    // a quarter turn off and has to be turned back here, which also swaps the
    // aspect the rectangle has to use.
    // The window may have turned: CameraX delivered the frame for the pose the
    // camera was bound in, which leaves the picture a quarter turn off inside a
    // rotated window. Turns are counter-clockwise quarter turns.
    val windowTurns = currentDisplayRotationDegrees() / 90
    // `cover` fills the view and lets the edges crop; `contain` keeps every
    // pixel visible and leaves bars.
    val cover = resizeMode != CameraResizeMode.CONTAIN
    val viewAspect = viewWidth.toFloat() / viewHeight
    val drawnAspect = if (windowTurns % 2 == 0) bufferAspect.toFloat() else (1.0 / bufferAspect).toFloat()

    val footprintWidth: Float
    val footprintHeight: Float
    if (cover) {
      footprintWidth = viewWidth.toFloat()
      footprintHeight = viewHeight.toFloat()
    } else if (viewAspect >= drawnAspect) {
      footprintHeight = viewHeight.toFloat()
      footprintWidth = (viewHeight * drawnAspect).toFloat()
    } else {
      footprintWidth = viewWidth.toFloat()
      footprintHeight = (viewWidth / drawnAspect).toFloat()
    }
    previewBounds.set(
      (viewWidth - footprintWidth) / 2f,
      (viewHeight - footprintHeight) / 2f,
      (viewWidth + footprintWidth) / 2f,
      (viewHeight + footprintHeight) / 2f,
    )
    overlay.setViewport(previewBounds)

    // The buffer is stretched over the whole view, so the transform has to undo
    // that stretch first: scale x by the ratio the buffer aspect needs and keep
    // y at unit, which turns the picture back into its own proportions. Only
    // then rotate, scale uniformly to the rectangle and centre it, otherwise the
    // picture would be squashed by the view's aspect.
    val width = viewWidth.toFloat()
    val height = viewHeight.toFloat()
    val unstretch = (height * bufferAspect.toFloat()) / width
    val pictureWidth = height * bufferAspect.toFloat()
    val pictureHeight = height
    val turnedWidth = if (windowTurns % 2 == 0) pictureWidth else pictureHeight
    val turnedHeight = if (windowTurns % 2 == 0) pictureHeight else pictureWidth
    val uniform = if (cover) {
      maxOf(footprintWidth / turnedWidth, footprintHeight / turnedHeight)
    } else {
      minOf(footprintWidth / turnedWidth, footprintHeight / turnedHeight)
    }

    val matrix = Matrix()
    matrix.postTranslate(-width / 2f, -height / 2f)
    matrix.postScale(uniform * unstretch, uniform)
    matrix.postRotate(-90f * windowTurns)
    matrix.postTranslate(previewBounds.centerX(), previewBounds.centerY())
    preview.setTransform(matrix)
  }

  private fun publishResult(json: String, payloads: Array<PipelinePayload>) {
    val scheduledGeneration: Int
    synchronized(resultLock) {
      pendingResultJson = json
      pendingPayloads = payloads
      if (resultDrainPending) return
      resultDrainPending = true
      scheduledGeneration = generation
    }
    reactContext.runOnUiQueueThread { drainResult(scheduledGeneration) }
  }

  private fun drainResult(scheduledGeneration: Int) {
    var drainedGeneration = 0
    val (json, payloads) = synchronized(resultLock) {
      resultDrainPending = false
      drainedGeneration = generation
      val value = pendingResultJson
      val bytes = pendingPayloads
      pendingResultJson = null
      pendingPayloads = emptyArray()
      value to bytes
    }
    if (json == null) return
    // A stop or unmount bumps generation: whatever was queued before it must not
    // reach JS or paint over a newer state. Read under the same lock as the write.
    if (scheduledGeneration != drainedGeneration || !active) return
    overlay.accept(json, null)
    onResult?.invoke(json)
    onPayloads?.invoke(json, payloads)
  }

  private fun providePendingSurface() {
    val request = pendingSurfaceRequest ?: return
    val texture = preview.surfaceTexture ?: return
    pendingSurfaceRequest = null
    val resolution = request.resolution
    texture.setDefaultBufferSize(resolution.width, resolution.height)
    val deliveredAspect = resolution.width.toDouble() / resolution.height.toDouble()
    if (deliveredAspect != bufferAspect) {
      bufferAspect = deliveredAspect
      preview.post { fitPreviewToAspect() }
    }
    request.provideSurface(Surface(texture), ContextCompat.getMainExecutor(reactContext)) {}
  }

  private fun matchParent() =
    FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)

  private fun attachListener(target: HybridVisionCamera) {
    // The view takes the controller's single result slot while mounted: a second
    // listener would overwrite it, and drawing cannot depend on JS being awake.
    target.setResultListener { resultJson, payloads -> publishResult(resultJson, payloads) }
  }

  /** Bound camera for the current `facing`; one selector per session. */
  private fun selector(): CameraSelector =
    if (facing == CameraFacing.FRONT) CameraSelector.DEFAULT_FRONT_CAMERA
    else CameraSelector.DEFAULT_BACK_CAMERA

  private fun unbindOwnUseCases(instance: ProcessCameraProvider) {
    val previewCase = previewUseCase
    val analysisCase = analysisUseCase
    if (previewCase != null || analysisCase != null) {
      instance.unbind(previewCase, analysisCase)
    }
    previewUseCase = null
    analysisUseCase = null
  }

  private fun detachListener() {
    camera.detachResultListener()
  }

  private fun currentDisplayRotation(): Int =
    reactContext.currentActivity?.display?.rotation ?: android.view.Surface.ROTATION_0

  private fun currentDisplayRotationDegrees(): Int = when (currentDisplayRotation()) {
    android.view.Surface.ROTATION_90 -> 90
    android.view.Surface.ROTATION_180 -> 180
    android.view.Surface.ROTATION_270 -> 270
    else -> 0
  }

  private fun lifecycleOwner(): LifecycleOwner? =
    reactContext.currentActivity as? LifecycleOwner

  /** Retags the buffers for the pose the phone is actually held in. */
  private fun applyPhysicalRotation(rotation: Int) {
    if (rotation == physicalRotation) return
    physicalRotation = rotation
    fitPreviewToAspect()
  }

  private fun startSession() {
    val target = camera

    // `running` means the headless path already started the session; a preview
    // would be the second binding, which CameraX refuses and the app cannot see.
    if (target.running) {
      // Our own start is already in flight; its async task owns the rest.
      if (controllerOwned) return
      throw IllegalStateException("VisionCamera is running headless; stop() it before mounting CameraView")
    }
    val owner = lifecycleOwner()
      ?: throw IllegalStateException("CameraView needs an Activity to bind the camera lifecycle")

    // The old use cases are still bound until their frame leaves; binding now
    // would put a second Preview on the lifecycle.
    if (unbindInProgress) return

    // No size yet: the surface request would stall, so wait for the layout pass.
    if (preview.width == 0 || preview.height == 0) return

    // Opening without the permission makes CameraX fail asynchronously and the
    // view would stay black with no hint. The host requests CAMERA first; flipping
    // `active` again after the grant retries the session.
    if (ContextCompat.checkSelfPermission(reactContext, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
      android.util.Log.w("CameraView", "camera permission not granted: request CAMERA, then set active again")
      return
    }

    attachListener(target)
    // The scheduler has to accept frames before CameraX can deliver any.
    if (!target.running) {
      target.start()
      controllerOwned = true
    }
    val current = synchronized(resultLock) { ++generation }
    val future = ProcessCameraProvider.getInstance(reactContext)
    future.addListener({
      // A prop flip while the provider was warming up cancels this start.
      val stillCurrent = synchronized(resultLock) { current == generation }
      if (!stillCurrent || !active) return@addListener
      val instance = runCatching { future.get() }.getOrNull()
      if (instance == null) {
        abortStart("camera provider unavailable")
        return@addListener
      }
      provider?.let { unbindOwnUseCases(it) }
      provider = instance
      runCatching { instance.getCameraInfo(selector()) }.getOrNull()
      fitPreviewToAspect()
      val executor = Executors.newSingleThreadExecutor()
      analyzerExecutor = executor
      val analysis = ImageAnalysis.Builder()
        .setTargetRotation(physicalRotation)
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        // The same aspect as the preview: a different crop would shift every
        // overlay box relative to what the operator sees.
        .setTargetAspectRatio(AspectRatio.RATIO_4_3)
        .build()
      analysis.setAnalyzer(executor, VisionCameraAnalyzer(target) { width, height, rotation ->
        // With targetRotation pinned to the physical angle, CameraX turns the
        // preview upright and reports the same clockwise angle as
        // `rotationDegrees` for the raw buffer. The JPEG encoder already applies
        // it (ImageProxyLease), so the overlay has to as well: a box drawn in raw
        // space on an upright preview is a quarter turn off when the phone is
        // held in the other orientation.
        overlay.setFrameGeometry(width, height, rotation, mirrored = false)
      })
      // Pinned to the portrait pose on purpose: CameraX then always delivers the
      // frame for the sensor's own pose, and the surface transform puts it into
      // whatever pose the window has. Following `physicalRotation` here made the
      // preview a quarter turn off, because the rotation CameraX applies on top
      // of an already turned window is one quarter too much.
      val previewCase = Preview.Builder().setTargetRotation(Surface.ROTATION_0).build().apply {
        surfaceProvider = Preview.SurfaceProvider { request ->
          pendingSurfaceRequest = request
          providePendingSurface()
        }
      }
      unbindOwnUseCases(instance)
      previewUseCase = previewCase
      analysisUseCase = analysis
      val bound = runCatching {
        instance.bindToLifecycle(owner, selector(), previewCase, analysis)
      }.onFailure { error ->
        android.util.Log.e("CameraView", "bindToLifecycle failed: ${error.message}")
      }.getOrNull()
      if (bound == null) {
        abortStart("bindToLifecycle failed")
        return@addListener
      }
      control = bound.cameraControl
      info = bound.cameraInfo
      applyZoom()
      started = true
    }, ContextCompat.getMainExecutor(reactContext))
  }

  private fun stopSession() {
    synchronized(resultLock) {
      generation++
      pendingResultJson = null
      pendingPayloads = emptyArray()
    }
    // Stop first: a frame already inside the pipeline still reads the reader's
    // buffers, so the use cases have to stay bound until it leaves. Unbinding
    // before this was the use-after-free the analyzer's direct addresses would
    // walk into.
    camera.stop()
    analyzerExecutor?.shutdown()
    analyzerExecutor = null
    provider?.let { unbindWhenIdle(it) }
    controllerOwned = false
    started = false
  }

  /**
   * Releases the surface and the ImageReader only after the pipeline worker has
   * left the frame it was running: unbinding recycles buffers that frame may
   * still be reading. The wait runs off the UI thread, so `active = false` stays
   * a cheap state flip.
   */
  private fun unbindWhenIdle(instance: ProcessCameraProvider) {
    val previewCase = previewUseCase
    val analysisCase = analysisUseCase
    previewUseCase = null
    analysisUseCase = null
    if (previewCase == null && analysisCase == null) return
    unbindInProgress = true
    Thread {
      if (!camera.awaitPipelineIdle(PIPELINE_IDLE_TIMEOUT_MS)) {
        android.util.Log.w("CameraView", "pipeline frame still running at stop; unbinding anyway")
      }
      mainHandler.post {
        instance.unbind(previewCase, analysisCase)
        unbindInProgress = false
        // A start requested while the unbind was pending was held back for it.
        if (active && !started) startSession()
      }
    }.apply {
      name = "vc-unbind"
      isDaemon = true
    }.start()
  }

  /** A start that cannot finish leaves nothing running, so a retry is a clean
   * start instead of a controller that claims to be running headless. */
  private fun abortStart(message: String) {
    android.util.Log.e("CameraView", "start failed: $message")
    analyzerExecutor?.shutdown()
    analyzerExecutor = null
    provider?.let { unbindOwnUseCases(it) }
    detachListener()
    camera.stop()
    controllerOwned = false
    started = false
  }

  /** Props arrive as one batch; the gesture surface is installed after it lands. */
  override fun afterUpdate() {
    preview.setOnTouchListener(touchListener)
    if (active && !started) startSession()
  }

  override fun onDropView() {
    active = false
    detachListener()
    // A native-created HybridObject has no JS owner, so nothing else would ever
    // call dispose(): the Kotlin object alone is not enough to free the handle.
    if (!controllerDisposed) {
      controllerDisposed = true
      camera.dispose()
    }
  }
}
