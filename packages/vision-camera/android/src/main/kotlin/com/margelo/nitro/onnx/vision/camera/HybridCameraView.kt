package com.margelo.nitro.onnx.vision.camera

import android.Manifest
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.display.DisplayManager
import android.os.SystemClock
import android.view.OrientationEventListener
import android.os.Handler
import android.os.Looper
import android.content.pm.PackageManager
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.graphics.Matrix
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
/** `|z|` beyond this fraction of g means the phone lies flat. */
private const val FLAT_GRAVITY = 0.7f * SensorManager.GRAVITY_EARTH

class HybridCameraView(private val reactContext: ThemedReactContext) : HybridCameraViewSpec() {
  private val root = FrameLayout(reactContext)
  private val preview = TextureView(reactContext)
  private var pendingSurfaceRequest: SurfaceRequest? = null
  // Degrees the texture has to be turned to stand upright; the camera writes the
  // sensor buffer unrotated, so without it a portrait window shows the image
  // sideways and every overlay box is offset by a quarter turn.
  private var previewRotation = 0
  private var sensorOrientation = 90
  private val sensorAspect = 4.0 / 3.0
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
   * How the phone is held, not how the window is rotated.
   *
   * A host that locks the activity to portrait keeps `Display.rotation` at 0
   * while the operator holds the phone sideways, and the preview then sits a
   * quarter turn off. The sensor is the only thing that knows the real angle.
   */
  private val orientationListener = object : OrientationEventListener(reactContext) {
    override fun onOrientationChanged(orientation: Int) {
      // Lying flat, the tilt has no meaning: the reading jumps between corners
      // and the preview would flip back and forth. Keep whatever the window said.
      if (orientation == ORIENTATION_UNKNOWN || deviceFlat) return
      val quarters = ((orientation + 45) / 90) % 4
      // Orientation reports the clockwise tilt of the device; `Display.rotation`
      // counts the other way, which is the form `applyUprightRotation` expects.
      val deviceDegrees = (360 - quarters * 90) % 360
      // One noisy sample must not rotate the image: wait for it to hold.
      val now = SystemClock.uptimeMillis()
      if (deviceDegrees != candidateDegrees) {
        candidateDegrees = deviceDegrees
        candidateSince = now
        return
      }
      if (now - candidateSince < SETTLE_MS) return
      applyUprightRotation(deviceDegrees)
    }
  }

  /** Tells the orientation listener whether the reading is usable at all. */
  private val gravityListener = object : SensorEventListener {
    override fun onSensorChanged(event: SensorEvent) {
      val z = event.values[2]
      // Out of the screen axis close to full gravity means the phone is flat.
      val flat = abs(z) > FLAT_GRAVITY
      if (flat == deviceFlat) return
      deviceFlat = flat
      // Lying flat, the tilt has no meaning: hand the angle back to the window,
      // which is what a phone resting on a desk is expected to show.
      candidateDegrees = -1
      if (flat) applyUprightRotation(currentDisplayRotationDegrees())
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
  }

  /** A phone that is turned around mid-session has to be turned back upright. */
  private val displayListener = object : DisplayManager.DisplayListener {
    override fun onDisplayAdded(displayId: Int) = Unit

    override fun onDisplayRemoved(displayId: Int) = Unit

    override fun onDisplayChanged(displayId: Int) {
      val rotation = currentDisplayRotation()
      // The use cases follow the window, so the buffers they hand out carry the
      // rotation metadata the overlay reads.
      previewUseCase?.targetRotation = rotation
      analysisUseCase?.targetRotation = rotation
    }
  }

  /** Recomputes the texture transform for a device held at `deviceDegrees`. */
  private fun applyUprightRotation(deviceDegrees: Int) {
    val upright = ((sensorOrientation - deviceDegrees) + 360) % 360
    val rotation = (360 - upright) % 360
    if (rotation == previewRotation) return
    previewRotation = rotation
    fitPreviewToAspect()
  }

  private val displayManager = reactContext.getSystemService(Context.DISPLAY_SERVICE) as? DisplayManager
  private val sensorManager = reactContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
  private val gravitySensor = sensorManager?.getDefaultSensor(Sensor.TYPE_GRAVITY)
  // Assume flat until the sensor says otherwise: nothing should turn before it.
  private var deviceFlat = true
  private var candidateDegrees = -1
  private var candidateSince = 0L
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

    displayManager?.registerDisplayListener(displayListener, Handler(Looper.getMainLooper()))
    runCatching { orientationListener.enable() }
    runCatching {
      sensorManager?.registerListener(gravityListener, gravitySensor, SensorManager.SENSOR_DELAY_UI)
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
    val rotated = previewRotation % 180 != 0
    val uprightAspect = if (rotated) 1.0 / sensorAspect else sensorAspect
    val footprintWidth = viewWidth
    val footprintHeight = (viewWidth / uprightAspect).toInt()
    previewBounds.set(
      (viewWidth - footprintWidth) / 2f,
      (viewHeight - footprintHeight) / 2f,
      (viewWidth + footprintWidth) / 2f,
      (viewHeight + footprintHeight) / 2f,
    )
    overlay.setViewport(previewBounds)

    val left = previewBounds.left
    val top = previewBounds.top
    val right = previewBounds.right
    val bottom = previewBounds.bottom
    // Corners of the buffer as the view lays it out, mapped to the upright
    // rectangle: the pairing is what turns the image, the rectangle is what
    // letterboxes it without stretching.
    val source = floatArrayOf(0f, 0f, viewWidth.toFloat(), 0f, viewWidth.toFloat(), viewHeight.toFloat(), 0f, viewHeight.toFloat())
    val target = when (previewRotation) {
      90 -> floatArrayOf(right, top, right, bottom, left, bottom, left, top)
      180 -> floatArrayOf(right, bottom, left, bottom, left, top, right, top)
      270 -> floatArrayOf(left, bottom, left, top, right, top, right, bottom)
      else -> floatArrayOf(left, top, right, top, right, bottom, left, bottom)
    }
    val matrix = Matrix()
    matrix.setPolyToPoly(source, 0, target, 0, 4)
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
    texture.setDefaultBufferSize(request.resolution.width, request.resolution.height)
    request.provideSurface(Surface(texture), ContextCompat.getMainExecutor(reactContext)) {}
  }

  private fun matchParent() =
    FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)

  private fun attachListener(target: HybridVisionCamera) {
    // The view takes the controller's single result slot while mounted: a second
    // listener would overwrite it, and drawing cannot depend on JS being awake.
    target.setResultListener { resultJson, payloads -> publishResult(resultJson, payloads) }
  }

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
      val cameraInfo = runCatching { instance.getCameraInfo(CameraSelector.DEFAULT_BACK_CAMERA) }.getOrNull()
      sensorOrientation = cameraInfo?.sensorRotationDegrees ?: 90
      // The orientation listener corrects this within one event; the window
      // rotation is the only angle available before it fires.
      applyUprightRotation(currentDisplayRotationDegrees())
      fitPreviewToAspect()
      val executor = Executors.newSingleThreadExecutor()
      analyzerExecutor = executor
      val analysis = ImageAnalysis.Builder()
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        // The same aspect as the preview: a different crop would shift every
        // overlay box relative to what the operator sees.
        .setTargetAspectRatio(AspectRatio.RATIO_4_3)
        .build()
      analysis.setAnalyzer(executor, VisionCameraAnalyzer(target) { width, height, rotation ->
        overlay.setFrameGeometry(width, height, rotation, mirrored = false)
      })
      val previewCase = Preview.Builder().build().apply {
        surfaceProvider = Preview.SurfaceProvider { request ->
          pendingSurfaceRequest = request
          providePendingSurface()
        }
      }
      unbindOwnUseCases(instance)
      previewUseCase = previewCase
      analysisUseCase = analysis
      val bound = runCatching {
        instance.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, previewCase, analysis)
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
    analyzerExecutor?.shutdown()
    analyzerExecutor = null
    provider?.let { unbindOwnUseCases(it) }
    // A frame already in flight settles; nothing new is accepted.
    camera.stop()
    controllerOwned = false
    started = false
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
    displayManager?.let { runCatching { it.unregisterDisplayListener(displayListener) } }
    runCatching { orientationListener.disable() }
    runCatching { sensorManager?.unregisterListener(gravityListener) }
    detachListener()
    // A native-created HybridObject has no JS owner, so nothing else would ever
    // call dispose(): the Kotlin object alone is not enough to free the handle.
    if (!controllerDisposed) {
      controllerDisposed = true
      camera.dispose()
    }
  }
}
