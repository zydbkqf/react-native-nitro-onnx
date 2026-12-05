import AVFoundation
import UIKit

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

  // Depth-1 main-queue slot: the native slot frees when a result is taken, so a
  // busy JS thread would otherwise queue one closure per frame. Drawing only
  // needs the newest result, and a stale generation must not reach JS at all.
  private var generation = 0
  private let resultLock = NSLock()
  private var pendingResultJson: String?
  private var pendingPayloads: [PipelinePayload] = []
  private var resultDrainPending = false

  // Props
  var active: Bool = false {
    didSet {
      guard active != oldValue else { return }
      active ? startSession() : stopSession()
    }
  }
  var showOverlay: Bool? = true {
    didSet { overlay.isHidden = showOverlay == false }
  }
  var zoom: Double? {
    didSet { applyZoom() }
  }
  var tapToFocus: Bool? = true {
    didSet { tapTarget.enabled = tapToFocus != false }
  }
  var onResult: ((_ resultJson: String) -> Void)?
  var onPayloads: ((_ resultJson: String, _ payloads: [PipelinePayload]) -> Void)?
  // The controller is configured from the start, so a pipeline change never
  // waits for the async capture bind: the two lifetimes are independent.
  var pipeline: [PipelineEntry]? {
    didSet { applyPipeline() }
  }

  override init() {
    view.backgroundColor = .black
    previewLayer.videoGravity = .resizeAspectFill
    view.layer.addSublayer(previewLayer)
    overlay.frame = view.bounds
    overlay.autoresizingMask = [.flexibleWidth, .flexibleHeight]
    view.addSubview(overlay)
  }

  /** Installed after `super.init`: a gesture target is `self`, which is not
   * usable until the base init has run. */
  private func installGesturesIfNeeded() {
    guard !gesturesInstalled else { return }
    gesturesInstalled = true
    tapTarget.owner = self
    let tap = UITapGestureRecognizer(target: tapTarget, action: #selector(CameraTapTarget.handle(_:)))
    view.addGestureRecognizer(tap)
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

  /** Clamped to the lens's own range; the prop never dictates the bounds. */
  func applyZoom() {
    guard let device, let target = zoom else { return }
    let clamped = min(max(target, Double(device.minAvailableVideoZoomFactor)),
                      Double(device.maxAvailableVideoZoomFactor))
    guard (try? device.lockForConfiguration()) != nil else { return }
    device.videoZoomFactor = CGFloat(clamped)
    device.unlockForConfiguration()
  }

  func layout() {
    previewLayer.frame = view.bounds
  }

  // Props arrive as one batch; the overlay and the session are read after it lands.
  func afterUpdate() {
    installGesturesIfNeeded()
    overlay.isHidden = showOverlay == false
    layout()
    if active && !started { startSession() }
  }

  func onDropView() {
    active = false
    detachListener()
  }

  private func attachListener(_ target: HybridVisionCamera) {
    // The view owns the controller's single result slot while mounted.
    try? target.setResultListener { [weak self] json, payloads in
      self?.publishResult(json, payloads)
    }
  }

  private func publishResult(_ json: String, _ payloads: [PipelinePayload]) {
    resultLock.lock()
    pendingResultJson = json
    pendingPayloads = payloads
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
    let json = pendingResultJson
    let payloads = pendingPayloads
    pendingResultJson = nil
    pendingPayloads = []
    resultLock.unlock()

    guard let json, scheduledGeneration == generation, active else { return }
    overlay.accept(json)
    onResult?(json)
    onPayloads?(json, payloads)
  }

  private func detachListener() {
    camera.detachResultListener()
  }

  private func startSession() {
    let target = camera
    if target.running {
      NSLog("[CameraView] controller is running headless; stop() it before mounting")
      return
    }

    attachListener(target)
    if !target.running { try? target.start() }
    sessionQueue.async { [weak self] in
      guard let self else { return }
      // No input means no camera: starting the session and marking it started
      // would be a success the preview and the pipeline never actually get.
      guard self.configureIfNeeded() else {
        NSLog("[CameraView] capture input unavailable; session left stopped")
        return
      }
      if !self.session.isRunning { self.session.startRunning() }
      DispatchQueue.main.async {
        self.started = true
        self.applyZoom()
      }
    }
  }

  private func stopSession() {
    // Anything queued for the main thread before this stop is stale.
    generation += 1
    resultLock.lock()
    pendingResultJson = nil
    pendingPayloads = []
    resultLock.unlock()
    sessionQueue.async { [weak self] in
      guard let self else { return }
      if self.session.isRunning { self.session.stopRunning() }
      DispatchQueue.main.async { self.started = false }
    }
    // A frame already in flight settles; nothing new is accepted.
    try? camera.stop()
  }

  private func rotate(_ connection: AVCaptureConnection, toUpright: Bool) {
    if #available(iOS 17.0, *) {
      if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
    } else if connection.isVideoOrientationSupported {
      connection.videoOrientation = .portrait
    }
  }

  /** One buffer from the output queue; the session is already running. */
  fileprivate func submit(buffer: CVPixelBuffer, timestampNs: Int64) {
    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    DispatchQueue.main.async { [weak self] in
      self?.overlay.setFrameGeometry(width: width, height: height, rotationDegrees: 0, mirrored: false)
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

    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
          let input = try? AVCaptureDeviceInput(device: device),
          session.canAddInput(input) else {
      session.commitConfiguration()
      NSLog("[CameraView] no back camera available")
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
      if let connection = dataOutput.connection(with: .video) {
        rotate(connection, toUpright: true)
      }
    }
    session.commitConfiguration()

    previewLayer.session = session
    if let connection = previewLayer.connection {
      rotate(connection, toUpright: true)
    }
    configuredReady = addedOutput
    return configuredReady
  }
}

private extension Double {
  func clampedUnit() -> Double { Swift.min(Swift.max(self, 0), 1) }
}

/** Taps need an ObjC target, which a HybridView cannot be. */
final class CameraTapTarget: NSObject {
  weak var owner: HybridCameraView?
  var enabled = true

  @objc func handle(_ recognizer: UITapGestureRecognizer) {
    guard enabled, let owner, recognizer.state == .ended else { return }
    let size = owner.view.bounds.size
    guard size.width > 0, size.height > 0 else { return }
    let point = recognizer.location(in: owner.view)
    try? owner.focusAt(x: Double(point.x / size.width), y: Double(point.y / size.height))
  }
}

/** The sample-buffer delegate has to be an NSObject, which a HybridView is not. */
final class CameraFrameOutput: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  weak var owner: HybridCameraView?

  func captureOutput(_ output: AVCaptureOutput,
                     didOutput sampleBuffer: CMSampleBuffer,
                     from connection: AVCaptureConnection) {
    guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    let timestampNs = Int64(CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds * 1_000_000_000)
    owner?.submit(buffer: buffer, timestampNs: timestampNs)
  }
}

