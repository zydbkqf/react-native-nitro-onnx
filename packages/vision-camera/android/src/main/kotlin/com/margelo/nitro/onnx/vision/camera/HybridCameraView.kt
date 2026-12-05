package com.margelo.nitro.onnx.vision.camera

import android.view.GestureDetector
import android.view.MotionEvent
import android.view.View
import android.widget.FrameLayout
import androidx.camera.core.CameraControl
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraInfo
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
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
 * `PreviewView` with its default PERFORMANCE mode is a `SurfaceView`: the surface
 * sits below the window, so the overlay and the React children are simply above
 * it. `setZOrderOnTop(true)` is never called — it would flip that order and put
 * the surface over everything.
 */
class HybridCameraView(private val reactContext: ThemedReactContext) : HybridCameraViewSpec() {
  private val root = FrameLayout(reactContext)
  private val preview = PreviewView(reactContext)
  private val overlay = CameraOverlayView(reactContext)

  // The view owns the controller: one `active` state manages the session and
  // the pipeline, and `getController()` is only an escape hatch for callers that
  // need `stats` or a processor. It is configured here with the defaults a view
  // cannot expose as props.
  private val camera = HybridVisionCamera().apply {
    configure(FramePolicy.LATEST, 30.0, 2.0, 0.0, 0.0, 0.0)
  }
  private var started = false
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
  private var controllerDisposed = false

  // Depth-1 UI slot. The native slot frees as soon as a result is taken, so
  // without this a busy UI thread would queue one closure per frame; drawing
  // only ever needs the newest one.
  private val resultLock = Any()
  private var pendingResultJson: String? = null
  private var pendingPayloads: Array<PipelinePayload> = emptyArray()
  private var resultDrainPending = false

  override val view: View get() = root

  init {
    preview.scaleType = PreviewView.ScaleType.FILL_CENTER
    tapDetector = GestureDetector(reactContext, object : GestureDetector.SimpleOnGestureListener() {
      override fun onDown(event: MotionEvent) = true

      override fun onSingleTapUp(event: MotionEvent): Boolean {
        focusAt(
          (event.x / preview.width.coerceAtLeast(1)).toDouble().coerceIn(0.0, 1.0),
          (event.y / preview.height.coerceAtLeast(1)).toDouble().coerceIn(0.0, 1.0),
        )
        return true
      }
    })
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

  override var showOverlay: Boolean? = true
    set(value) {
      field = value
      overlay.setOverlayVisible(value != false)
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
    set(value) {
      field = value
      preview.setOnTouchListener(if (value == false) null else touchListener)
    }

  /** Zoom is always clamped to what the device reports, never NaN or below 1. */
  private fun applyZoom() {
    val target = zoom ?: return
    val control = control ?: return
    val range = info?.zoomState?.value ?: return
    // CameraX wants a linear ratio; the bounds come from the device, so a stale
    // prop after a device switch cannot ask for more than the lens has.
    control.setZoomRatio(target.coerceIn(range.minZoomRatio.toDouble(), range.maxZoomRatio.toDouble()).toFloat())
  }

  override fun focusAt(x: Double, y: Double) {
    val control = control ?: return
    val width = preview.width.takeIf { it > 0 } ?: return
    val height = preview.height.takeIf { it > 0 } ?: return
    // View coordinates in, sensor point out: `MeteringPointFactory` is the only
    // place that knows the crop between the two.
    val point = preview.meteringPointFactory
      .createPoint((x.coerceIn(0.0, 1.0) * width).toFloat(), (y.coerceIn(0.0, 1.0) * height).toFloat())
    control.startFocusAndMetering(
      FocusMeteringAction.Builder(point, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
        .setAutoCancelDuration(3, java.util.concurrent.TimeUnit.SECONDS)
        .build()
    )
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
    tapDetector?.onTouchEvent(event) == true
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
    val (json, payloads) = synchronized(resultLock) {
      resultDrainPending = false
      val value = pendingResultJson
      val bytes = pendingPayloads
      pendingResultJson = null
      pendingPayloads = emptyArray()
      value to bytes
    }
    if (json == null) return
    // A stop or unmount bumps generation: whatever was queued before it must not
    // reach JS or paint over a newer state.
    if (scheduledGeneration != generation || !active) return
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
      throw IllegalStateException("VisionCamera is running headless; stop() it before mounting CameraView")
    }
    val owner = lifecycleOwner()
      ?: throw IllegalStateException("CameraView needs an Activity to bind the camera lifecycle")

    attachListener(target)
    // The scheduler has to accept frames before CameraX can deliver any.
    if (!target.running) target.start()
    val current = ++generation
    val future = ProcessCameraProvider.getInstance(reactContext)
    future.addListener({
      // A prop flip while the provider was warming up cancels this start.
      if (current != generation || !active) return@addListener
      val instance = runCatching { future.get() }.getOrNull() ?: return@addListener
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
        surfaceProvider = preview.surfaceProvider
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
        unbindOwnUseCases(instance)
        analysisUseCase = null
        camera.stop()
        started = false
        return@addListener
      }
      control = bound.cameraControl
      info = bound.cameraInfo
      applyZoom()
      started = true
    }, ContextCompat.getMainExecutor(reactContext))
  }

  private fun stopSession() {
    generation++
    synchronized(resultLock) {
      pendingResultJson = null
      pendingPayloads = emptyArray()
    }
    analyzerExecutor?.shutdown()
    analyzerExecutor = null
    provider?.let { unbindOwnUseCases(it) }
    // A frame already in flight settles; nothing new is accepted.
    camera.stop()
    started = false
  }

  /** Props arrive as one batch; the overlay visibility is read after it lands. */
  override fun afterUpdate() {
    overlay.setOverlayVisible(showOverlay != false)
    preview.setOnTouchListener(if (tapToFocus == false) null else touchListener)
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
