package com.margelo.nitro.onnx.vision.camera

import android.Manifest
import android.content.pm.PackageManager
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import android.view.View
import android.widget.FrameLayout
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraInfo
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.SurfaceRequest
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.facebook.react.uimanager.ThemedReactContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * The preview half of the camera: it owns the capture session, feeds every frame
 * to the `controller` it was given and draws the primitives that came back with
 * the last result.
 *
 * One process has one session, which is why `start()` on a controller that is
 * already running headless throws instead of quietly opening a second binding.
 *
 * The preview is a plain `SurfaceView` fed straight into the `Preview` use case:
 * locking its own surface and handing it to `SurfaceRequest` keeps the surface
 * request off CameraX's internal `PreviewView` pipeline, which never completed on
 * some HyperOS devices (session configuration timed out with a list-of-surfaces
 * future). The surface sits below the window, so the overlay and the React
 * children are above it; `setZOrderOnTop(true)` is never called.
 */
class HybridCameraView(private val reactContext: ThemedReactContext) : HybridCameraViewSpec() {
  private val root = FrameLayout(reactContext)
  private val preview = SurfaceView(reactContext)
  private var pendingSurfaceRequest: SurfaceRequest? = null
  private var previewAspect = 4.0 / 3.0
  private val overlay = CameraOverlayView(reactContext)

  // The view owns the controller: one `active` state manages the session and
  // the pipeline, and `getController()` is only an escape hatch for callers that
  // need `stats` or a processor. It is configured here with the defaults a view
  // cannot expose as props.
  private val camera = HybridVisionCamera().apply {
    configure(FramePolicy.LATEST, 30.0, 2.0, 0.0, 0.0, 0.0)
  }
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
    preview.holder.addCallback(object : SurfaceHolder.Callback {
      override fun surfaceCreated(holder: SurfaceHolder) {
        // The surface arrives after the request on a first mount, so whichever
        // comes second completes it.
        val request = pendingSurfaceRequest ?: return
        pendingSurfaceRequest = null
        request.provideSurface(holder.surface, ContextCompat.getMainExecutor(reactContext)) {}
      }

      override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) = Unit

      override fun surfaceDestroyed(holder: SurfaceHolder) = Unit
    })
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

  /** Letterbox the surface instead of stretching the sensor image into the view. */
  private fun fitPreviewToAspect() {
    val layout = preview.layoutParams as? FrameLayout.LayoutParams ?: return
    val width = root.width
    if (width <= 0) return
    val height = (width / previewAspect).toInt()
    if (layout.width == width && layout.height == height) return
    layout.width = width
    layout.height = height
    layout.gravity = android.view.Gravity.CENTER
    preview.layoutParams = layout
    // The overlay maps source pixels against its own bounds, so it has to sit on
    // the same letterboxed rectangle as the preview.
    val overlayLayout = overlay.layoutParams as? FrameLayout.LayoutParams ?: return
    overlayLayout.width = width
    overlayLayout.height = height
    overlayLayout.gravity = android.view.Gravity.CENTER
    overlay.layoutParams = overlayLayout
  }

  private fun matchParent() =
    FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)

  private fun attachListener(target: HybridVisionCamera) {
    // The view takes the controller's single result slot while mounted: a second
    // listener would overwrite it, and drawing cannot depend on JS being awake.
    target.setResultListener { resultJson, payloads -> publishResult(resultJson, payloads) }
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
      val executor = Executors.newSingleThreadExecutor()
      analyzerExecutor = executor
      val analysis = ImageAnalysis.Builder()
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .setTargetResolution(android.util.Size(1280, 720))
        .build()
      analysis.setAnalyzer(executor, VisionCameraAnalyzer(target) { width, height, rotation ->
        overlay.setFrameGeometry(width, height, rotation, mirrored = false)
      })
      val previewCase = Preview.Builder().build().apply {
        surfaceProvider = Preview.SurfaceProvider { request ->
          previewAspect = request.resolution.width.toDouble() / request.resolution.height
          val surface = preview.holder.surface
          if (surface != null && surface.isValid) {
            request.provideSurface(surface, ContextCompat.getMainExecutor(reactContext)) {}
          } else {
            pendingSurfaceRequest = request
          }
          preview.post { fitPreviewToAspect() }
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
    detachListener()
    // A native-created HybridObject has no JS owner, so nothing else would ever
    // call dispose(): the Kotlin object alone is not enough to free the handle.
    if (!controllerDisposed) {
      controllerDisposed = true
      camera.dispose()
    }
  }
}
