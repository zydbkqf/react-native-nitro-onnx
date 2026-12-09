import AVFoundation
import UIKit
import NitroModules

/**
 The preview half of the camera: it owns a `VisionCamera` controller and the
 capture session, feeds every frame through `pipeline` and draws the primitives
 that came back with the last result.

 The controller is private to the view — `getController()` hands it out for
 `stats` or a processor, but the view keeps the result slot. One process has one
 session, so a controller that already runs headless must be stopped first.
 */
final class HybridCameraView: HybridCameraViewSpec {
  let view: UIView = UIView()

  private let previewLayer = AVCaptureVideoPreviewLayer()
  private let overlay = CameraOverlayView()
  private let session = AVCaptureSession()
  private let outputQueue = DispatchQueue(label: "onnx.vision.camera.output")
  private let sessionQueue = DispatchQueue(label: "onnx.vision.camera.session")
  private var output: AVCaptureVideoDataOutput?
  private let frameOutput = CameraFrameOutput()
  private var configured = false
  private var started = false
  // Defaults a view cannot expose as props; one `active` state manages both the
  // session and the pipeline.
  private let camera: HybridVisionCamera = {
    let instance = HybridVisionCamera()
    try? instance.configure(policy: .latest, maxFps: 30, maxInFlight: 2,
                            deadlineFactor: 0, minDeadlineNs: 0, maxDeadlineNs: 0)
    return instance
  }()
  private var device: AVCaptureDevice?
  private var gesturesInstalled = false
  private let tapTarget = CameraTapTarget()
  private let pinchTarget = CameraPinchTarget()
  // Pinch owns this ratio; the `zoom` prop is absolute and wins on its next
  // update, so a pinch is not undone by an unchanged prop.
  private var currentZoom: Double = 1
  // Reports bounds changes so the preview layer follows the RN layout instead of
  // freezing at the size it had when the props arrived.
  private let boundsProbe = BoundsProbeView()
  private var zoomBase: Double = 1

  // Depth-1 main-queue slot: the native slot frees when a result is taken, so a
  // busy JS thread would otherwise queue one closure per frame. Drawing only
  // needs the newest result, and a stale generation must not reach JS at all.
  private var generation = 0
  // Separate from `generation`: this invalidates an in-flight start, while
  // `generation` invalidates queued results. Both live under `resultLock`.
  private var startGeneration = 0
  // True from the moment this view starts the controller until it stops it.
  // `running` alone cannot tell our own in-flight start from a headless start().
  private var controllerOwned = false
  private let resultLock = NSLock()
  // Serialises every controller start/stop against the token that authorises it,
  // so an old failed start cannot stop the controller a newer round just started.
  // Always taken before `resultLock`.
  private let controllerLock = NSLock()
  private var pendingFrame: ArrayBuffer?
  private var resultDrainPending = false

  // Props
  var active: Bool = false {
    didSet {
      guard active != oldValue else { return }
      active ? startSession() : stopSession()
    }
  }
  var zoom: Double? {
    didSet { applyZoom() }
  }
  var facing: CameraFacing? = .back {
    didSet {
      guard facing != oldValue else { return }
      switchDevice()
    }
  }
  var resizeMode: CameraResizeMode? = .cover {
    didSet {
      guard resizeMode != oldValue else { return }
      applyResizeMode()
    }
  }
  var tapToFocus: Bool? = true {
    didSet { tapTarget.enabled = tapToFocus != false }
  }
  var onFrame: ((_ frame: ArrayBuffer) -> Void)?
  // The controller is configured from the start, so a pipeline change never
  // waits for the async capture bind: the two lifetimes are independent.
  var pipeline: [PipelineEntry]? {
    didSet { applyPipeline() }
  }

  override init() {
    view.backgroundColor = .black
    // Camera previews fill by default; `resizeMode` switches the layer and the
    // overlay matrix together so boxes keep landing on the pixels they describe.
    previewLayer.videoGravity = .resizeAspectFill
    view.layer.addSublayer(previewLayer)
    overlay.frame = view.bounds
    overlay.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    // Taps must reach the root view for focus; the overlay draws, never intercepts.
    overlay.isUserInteractionEnabled = false
    // Aspect-fill crops the source, so primitives can now land outside bounds.
    overlay.clipsToBounds = true
    view.addSubview(overlay)
    // Pinch never fires without this: a UIView delivers only the first touch to
    // its recognizers, so a second finger never reaches UIPinchGestureRecognizer.
    view.isMultipleTouchEnabled = true
  }

  /** Installed after `super.init`: a gesture target is `self`, which is not
   * usable until the base init has run. */
  private func installGesturesIfNeeded() {
    guard !gesturesInstalled else { return }
    gesturesInstalled = true
    tapTarget.owner = self
    // Cancelling touches would eat RN buttons and gestures underneath; the
    // delegate decides per touch instead, so only the bare preview focuses.
    let tap = UITapGestureRecognizer(target: tapTarget, action: #selector(CameraTapTarget.handle(_:)))
    tap.cancelsTouchesInView = false
    tap.delegate = tapTarget
    view.addGestureRecognizer(tap)

    // Missing owner leaves every pinch silently ignored: the delegate rejects
    // the touches and the action then has nothing to drive.
    pinchTarget.owner = self
    let pinch = UIPinchGestureRecognizer(target: pinchTarget, action: #selector(CameraPinchTarget.handle(_:)))
    pinch.cancelsTouchesInView = false
    pinch.delegate = pinchTarget
    view.addGestureRecognizer(pinch)
  }

  func focusAt(x: Double, y: Double) throws {
    guard let device else { return }
    let width = view.bounds.width, height = view.bounds.height
    guard width > 0, height > 0 else { return }
    // View point in, sensor point out: `captureDevicePointConverted` owns the
    // crop between the two, so no math is repeated here.
    let layerPoint = CGPoint(x: CGFloat(x.clampedUnit()) * width, y: CGFloat(y.clampedUnit()) * height)
    let point = previewLayer.captureDevicePointConverted(fromLayerPoint: layerPoint)
    try device.lockForConfiguration()
    if device.isFocusPointOfInterestSupported {
      device.focusPointOfInterest = point
      device.focusMode = .autoFocus
    }
    if device.isExposurePointOfInterestSupported {
      device.exposurePointOfInterest = point
      device.exposureMode = .autoExpose
    }
    device.unlockForConfiguration()
  }

  public func getMaxZoom() throws -> Double {
    Double(device?.maxAvailableVideoZoomFactor ?? 1)
  }

  public func getController() throws -> any HybridVisionCameraSpec {
    camera
  }

  /** A failed install already surfaced at mount time; per-frame it would only
   * repeat the same exception, and frames keep flowing without a pipeline. */
  private func applyPipeline() {
    do {
      try camera.setPipeline(entries: pipeline ?? [])
    } catch {
      NSLog("[CameraView] setPipeline failed: \(error)")
    }
  }

  /** Applies the resolved gravity to both the layer and the overlay matrix. */
  private func applyResizeMode() {
    let cover = resizeMode != .contain
    previewLayer.videoGravity = cover ? .resizeAspectFill : .resizeAspect
    overlay.fills = cover
  }

  /** Rebuilds the capture input around the other lens, keeping the view's own
   * `active` state: stopping the controller and starting it again is the only
   * supported way to swap the camera. */
  private func switchDevice() {
    // Nothing is bound yet: the first configure reads `facing` itself, so a
    // switch that lands before it has nothing to undo.
    guard configured else { return }
    // Stop unconditionally: props arrive as one batch, so the first start can be
    // still queued with `started` false while the session already runs. Leaving
    // the controller running makes the restart below bail as "headless" and the
    // preview stays black with no input bound.
    stopSession()
    sessionQueue.async { [weak self] in
      guard let self else { return }
      self.session.beginConfiguration()
      for input in self.session.inputs { self.session.removeInput(input) }
      for output in self.session.outputs { self.session.removeOutput(output) }
      self.session.commitConfiguration()
      self.output = nil
      self.device = nil
      self.configured = false
      self.configuredReady = false
      // Restart on the view's own state, not on `started`: props arrive as one
      // batch, so `facing` often lands while the first start is still queued and
      // `started` is false — trusting it tore the session down and left the
      // preview black.
      DispatchQueue.main.async { [weak self] in
        guard let self, self.active else { return }
        self.startSession()
      }
    }
  }

  /** Clamped to the lens's own range; neither the prop nor a pinch sets bounds. */
  func applyZoom() {
    guard let target = zoom else { return }
    setZoomFactor(target)
  }

  /** One clamp for the prop and the pinch; both end up as a lens factor. */
  private func setZoomFactor(_ target: Double) {
    guard let device else { return }
    let clamped = min(max(target, Double(device.minAvailableVideoZoomFactor)),
                      Double(device.maxAvailableVideoZoomFactor))
    guard (try? device.lockForConfiguration()) != nil else { return }
    device.videoZoomFactor = CGFloat(clamped)
    device.unlockForConfiguration()
    currentZoom = clamped
  }

  fileprivate func pinchBegan() {
    zoomBase = Double(device?.videoZoomFactor ?? CGFloat(currentZoom))
  }

  fileprivate func pinchChanged(_ scale: CGFloat) {
    setZoomFactor(zoomBase * Double(scale))
  }

  func layout() {
    // RN assigns the view's frame after the props land, and nothing calls back
    // into this object when bounds change again (rotation, flex reflow). A
    // preview layer sized only here would keep its first size forever, so a
    // transparent child reports every layout pass instead.
    if boundsProbe.superview == nil {
      boundsProbe.onLayout = { [weak self] in self?.layout() }
      boundsProbe.frame = view.bounds
      boundsProbe.autoresizingMask = [.flexibleWidth, .flexibleHeight]
      view.addSubview(boundsProbe)
    }
    previewLayer.frame = view.bounds
    applyRotation()
    // Autoresizing from a zero-sized init frame is not reliable here; the
    // overlay must cover the same rect the preview letterboxes into, or its
    // contain scale becomes meaningless.
    overlay.frame = view.bounds
  }

  // Props arrive as one batch; gestures and the session are read after it lands.
  func afterUpdate() {
    installGesturesIfNeeded()
    layout()
    if active && !started { startSession() }
  }

  func onDropView() {
    active = false
    detachListener()
  }

  private func attachListener(_ target: HybridVisionCamera) {
    // The view owns the controller's single result slot while mounted.
    try? target.setResultListener { [weak self] frame in
      self?.publishResult(frame)
    }
  }

  private func publishResult(_ frame: ArrayBuffer) {
    resultLock.lock()
    pendingFrame = frame
    if resultDrainPending {
      resultLock.unlock()
      return
    }
    resultDrainPending = true
    let scheduledGeneration = generation
    resultLock.unlock()
    DispatchQueue.main.async { [weak self] in
      self?.drainResult(scheduledGeneration)
    }
  }

  private func drainResult(_ scheduledGeneration: Int) {
    resultLock.lock()
    resultDrainPending = false
    let frame = pendingFrame
    let drainedGeneration = generation
    pendingFrame = nil
    resultLock.unlock()

    // Read under the same lock as the write: a stop must not race the guard.
    guard let frame, scheduledGeneration == drainedGeneration, active else { return }
    overlay.accept(frame)
    onFrame?(frame)
  }

  private func detachListener() {
    camera.detachResultListener()
  }

  private func nextStartToken() -> Int {
    resultLock.lock()
    defer { resultLock.unlock() }
    startGeneration += 1
    return startGeneration
  }

  private func isCurrentStart(_ token: Int) -> Bool {
    resultLock.lock()
    defer { resultLock.unlock() }
    return token == startGeneration
  }

  private func startSession() {
    let target = camera

    controllerLock.lock()
    if target.running {
      // Our own start is already in flight; its queued task owns the rest.
      let owned = controllerOwned
      controllerLock.unlock()
      if !owned {
        NSLog("[CameraView] controller is running headless; stop() it before mounting")
      }
      return
    }
    // Token, listener and start are one step: an abort that runs later sees a
    // stale token and cannot stop or detach the controller this round owns.
    let token = nextStartToken()
    attachListener(target)
    if !target.running { try? target.start() }
    controllerOwned = true
    controllerLock.unlock()
    sessionQueue.async { [weak self] in
      guard let self else { return }
      // No input means no camera: starting the session and marking it started
      // would be a success the preview and the pipeline never actually get.
      guard self.configureIfNeeded() else {
        self.abortStart("capture input unavailable", token: token)
        return
      }
      if !self.session.isRunning { self.session.startRunning() }
      DispatchQueue.main.async {
        // A stop or a second start bumped the token; this attempt is stale and
        // must not flip `started` for the round that replaced it.
        guard self.isCurrentStart(token) else { return }
        self.started = true
        self.applyZoom()
      }
    }
  }

  private func stopSession() {
    // Stop and invalidate under the controller lock: an abort racing this stop
    // must not slip its camera.stop() past the next start.
    controllerLock.lock()
    // Anything queued for the main thread before this stop is stale.
    resultLock.lock()
    generation += 1
    // An in-flight start belongs to a round that is already over.
    startGeneration += 1
    pendingFrame = nil
    resultLock.unlock()
    // A frame already in flight settles; nothing new is accepted.
    try? camera.stop()
    controllerOwned = false
    controllerLock.unlock()
    sessionQueue.async { [weak self] in
      guard let self else { return }
      if self.session.isRunning { self.session.stopRunning() }
      DispatchQueue.main.async { self.started = false }
    }
  }

  /** A start that cannot finish leaves nothing running, so the next attempt is a
   * clean start instead of a controller that claims to be running headless. */
  private func abortStart(_ message: String, token: Int) {
    NSLog("[CameraView] start failed: %@", message)
    controllerLock.lock()
    // Check and clean up under the same lock a start takes: either this round
    // still owns the controller and stops it, or a newer round already bumped
    // the token and this attempt leaves the controller alone.
    let owned = isCurrentStart(token)
    if owned {
      try? camera.stop()
      detachListener()
      controllerOwned = false
    }
    controllerLock.unlock()
    guard owned else { return }
    DispatchQueue.main.async { [weak self] in
      guard let self, self.isCurrentStart(token) else { return }
      self.started = false
    }
  }

  /** Degrees that turn the sensor's landscape buffer upright for the current
   * interface orientation, so the pipeline always sees an upright frame and the
   * overlay needs no per-orientation transform. */
  private func uprightRotationAngle() -> CGFloat {
    switch view.window?.windowScene?.interfaceOrientation {
    case .landscapeLeft: return 180
    case .landscapeRight: return 0
    case .portraitUpsideDown: return 270
    default: return 90
    }
  }

  private func applyRotation() {
    // The front module is mounted mirrored, so its upright angle reflects the
    // back one instead of offsetting it: 90 back -> 0 front in portrait, and the
    // landscape pair swaps the same way. A fixed offset only fits one axis.
    let back = uprightRotationAngle()
    let angle = facing == .front ? (90 - back + 360).truncatingRemainder(dividingBy: 360) : back
    let connections = [previewLayer.connection, output?.connection(with: .video)].compactMap { $0 }
    for connection in connections {
      if connection.isVideoMirroringSupported {
        // Preview follows the selfie convention (mirrored for the front lens);
        // the delivered frame stays as the sensor sees it, or OCR would read
        // left/right swapped. Auto-mirroring is pinned off so the two connections
        // cannot drift apart between rotation updates.
        connection.automaticallyAdjustsVideoMirroring = false
        connection.isVideoMirrored = connection === previewLayer.connection && facing == .front
      }
      if #available(iOS 17.0, *) {
        if connection.isVideoRotationAngleSupported(angle) {
          connection.videoRotationAngle = angle
        }
      } else if connection.isVideoOrientationSupported {
        connection.videoOrientation = angle == 90 ? .portrait
          : angle == 270 ? .portraitUpsideDown
          : angle == 180 ? .landscapeLeft : .landscapeRight
      }
    }
  }

  /** One buffer from the output queue; the session is already running. */
  fileprivate func submit(buffer: CVPixelBuffer, timestampNs: Int64) {
    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    DispatchQueue.main.async { [weak self] in
      self?.overlay.setFrameGeometry(width: width, height: height, rotationDegrees: 0, mirrored: self?.facing == .front)
    }
    _ = camera.submitFrame(buffer, timestampNs: timestampNs)
  }

  private var configuredReady = false

  /** True only when the session has an input and an output; a missing camera or
   * a refused permission returns false instead of a started-but-empty session. */
  private func configureIfNeeded() -> Bool {
    if configured { return configuredReady }
    configured = true
    session.beginConfiguration()
    session.sessionPreset = .hd1280x720

    let position: AVCaptureDevice.Position = facing == .front ? .front : .back
    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position),
          let input = try? AVCaptureDeviceInput(device: device),
          session.canAddInput(input) else {
      session.commitConfiguration()
      NSLog("[CameraView] no camera available at position %@", position == .front ? "front" : "back")
      return false
    }
    session.addInput(input)
    self.device = device

    let dataOutput = AVCaptureVideoDataOutput()
    dataOutput.videoSettings = [
      kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    ]
    dataOutput.alwaysDiscardsLateVideoFrames = true
    frameOutput.owner = self
    dataOutput.setSampleBufferDelegate(frameOutput, queue: outputQueue)
    var addedOutput = false
    if session.canAddOutput(dataOutput) {
      session.addOutput(dataOutput)
      output = dataOutput
      addedOutput = true
      // 90 degrees turns the sensor's landscape buffer upright, matching the
      // preview layer; the overlay then needs no extra rotation.
      applyRotation()
    }
    session.commitConfiguration()

    previewLayer.session = session
    applyRotation()
    configuredReady = addedOutput
    return configuredReady
  }
}

private extension Double {
  func clampedUnit() -> Double { Swift.min(Swift.max(self, 0), 1) }
}

/** Taps need an ObjC target, which a HybridView cannot be. */
final class CameraTapTarget: NSObject, UIGestureRecognizerDelegate {
  weak var owner: HybridCameraView?
  var enabled = true

  /// Only the bare preview focuses: a touch that landed on an RN child must not
  /// also move the lens.
  func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                         shouldReceive touch: UITouch) -> Bool {
    guard let owner else { return false }
    return touch.view === owner.view
  }

  @objc func handle(_ recognizer: UITapGestureRecognizer) {
    guard enabled, let owner, recognizer.state == .ended else { return }
    let size = owner.view.bounds.size
    guard size.width > 0, size.height > 0 else { return }
    let point = recognizer.location(in: owner.view)
    try? owner.focusAt(x: Double(point.x / size.width), y: Double(point.y / size.height))
  }
}

/** Pinch needs an ObjC target too; the scale is relative to the gesture start. */
final class CameraPinchTarget: NSObject, UIGestureRecognizerDelegate {
  weak var owner: HybridCameraView?

  func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                         shouldReceive touch: UITouch) -> Bool {
    guard let owner else { return false }
    return touch.view === owner.view
  }

  @objc func handle(_ recognizer: UIPinchGestureRecognizer) {
    guard let owner else { return }
    switch recognizer.state {
    case .began:
      owner.pinchBegan()
    case .changed:
      owner.pinchChanged(recognizer.scale)
    default:
      break
    }
  }
}

/** The sample-buffer delegate has to be an NSObject, which a HybridView is not. */
final class CameraFrameOutput: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  weak var owner: HybridCameraView?

  func captureOutput(_ output: AVCaptureOutput,
                     didOutput sampleBuffer: CMSampleBuffer,
                     from connection: AVCaptureConnection) {
    guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    // Int64(NaN) traps, and an invalid or far-future presentation stamp would
    // take the whole capture session down from inside a delegate callback.
    let seconds = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
    let timestampNs = seconds.isFinite && seconds > 0
      ? Int64(min(seconds, 9.0e9) * 1_000_000_000)
      : 0
    owner?.submit(buffer: buffer, timestampNs: timestampNs)
  }
}

/** Pure layout reporter: a hybrid object is not a UIView, so it cannot observe
 * its own bounds changing. This child fills that view, never draws and never
 * takes a touch. */
final class BoundsProbeView: UIView {
  var onLayout: (() -> Void)?

  override func layoutSubviews() {
    super.layoutSubviews()
    onLayout?()
  }

  override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
    false
  }

  override var backgroundColor: UIColor? {
    get { .clear }
    set {}
  }
}
