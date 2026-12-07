import Foundation
import NitroModules
import CoreVideo
import CoreImage
import ImageIO

/**
 * The camera bridge. Everything that decides whether a frame runs lives in the
 * C++ scheduler behind this handle; this class only translates the Nitro surface
 * into calls on it, exactly like the Kotlin implementation does.
 *
 * Business state (running, queue, in-flight) and the promise listener chain are
 * tracked separately: `stop()` ends the business state synchronously and detaches
 * the listener chain without waiting for any JS promise to settle.
 */
public class HybridVisionCamera: HybridVisionCameraSpec {
  private let stateLock = NSLock()
  // Lease-counted native handle. Everything that may run while `deinit` executes
  // (a pipeline worker, a tick) takes a lease through this box.
  private var handleBox: CameraHandleBox?
  private var applied = false
  private var draining = false
  private var activeTask: CameraTask?
  private var sequence: Int64 = 0
  private var abandoned: Int64 = 0
  private var maxDeadlineNs: UInt64 = 1_000_000
  private var ticker: DispatchSourceTimer?
  private var processor: ((any HybridCameraFrameSpec) -> Promise<Promise<Void>>)?

  // Pipeline mode replaces the processor for every frame once installed. Stages
  // are synchronous native work, so they run on their own serial queue: the
  // capture thread that calls submitFrame must never wait for a stage.
  private var pipelineInstalled = false
  private var resultListener: ((String, [PipelinePayload]) -> Void)?
  private let pipelineQueue = DispatchQueue(label: "vc-pipeline", qos: .userInitiated)

  static let emptyStats = CameraStats(
    admitted: 0, droppedNotRunning: 0, droppedFps: 0, droppedBackpressure: 0,
    droppedReplaced: 0, droppedReleased: 0, taken: 0, expired: 0, completed: 0,
    droppedNoPipeline: 0, failed: 0, resultDropped: 0, queued: 0, inFlight: 0,
    p50ElapsedNs: 0, p95ElapsedNs: 0, p99ElapsedNs: 0, elapsedSamples: 0, windowNs: 0)

  public override init() {
    handleBox = nil
  }

  deinit {
    dispose()
  }

  /// Same contract as the Kotlin `dispose()`: stop, retire, and let the last
  /// lease destroy the handle. Destroying it here while a worker is inside
  /// `VCCameraRunPipeline` would free the scheduler under its feet.
  public func dispose() {
    stopTicker()
    abandonActiveTask()
    let box: CameraHandleBox?
    stateLock.lock()
    box = handleBox
    pipelineInstalled = false
    resultListener = nil
    stateLock.unlock()
    guard let box else { return }
    let plan = box.retire()
    // Stop before destroying: a worker waiting out a JS stage timeout is woken
    // by cancelRun(), and the queue is cleared rather than left to a deadline.
    if let stop = plan.stop {
      VCCameraStop(stop)
      // The stop ran under a lease taken by the box, so it can only be dropped
      // now: a concurrent release must not free the handle mid-stop.
      if plan.holdsLease { box.release() }
    }
    if let destroy = plan.destroy { VCCameraDestroy(destroy) }
  }

  private func acquireLease() -> VCCameraHandle? {
    handleBox?.acquire()
  }

  private func releaseLease() {
    handleBox?.release()
  }

  /// Runs `body` under one lease, so a concurrent dispose cannot free the handle
  /// mid-call. `nil` means the handle is already retired.
  private func withHandle<T>(_ body: (VCCameraHandle) -> T) -> T? {
    guard let h = acquireLease() else { return nil }
    defer { releaseLease() }
    return body(h)
  }

  /// Options take effect once; later calls are ignored. Zero bounds keep the
  /// native defaults (33ms / 1000ms).
  public func configure(policy: FramePolicy, maxFps: Double, maxInFlight: Double,
                 deadlineFactor: Double, minDeadlineNs: Double,
                 maxDeadlineNs: Double) throws {
    stateLock.lock()
    defer { stateLock.unlock() }
    if applied { return }
    let policyValue: Int32 = policy == .latest ? 0 : 1
    handleBox = CameraHandleBox(handle: VCCameraCreate(
      policyValue, maxFps, maxInFlight, deadlineFactor, minDeadlineNs, maxDeadlineNs))
    applied = true
    // Nanoseconds, matching the native default. The value only sets the tick
    // period today, but a millisecond-scale number read as ns made it 1ms.
    self.maxDeadlineNs = maxDeadlineNs.isFinite && maxDeadlineNs > 0 ? UInt64(maxDeadlineNs) : 1_000_000_000
  }

  /**
   * The newest analysed frame that produced a result, encoded as upright JPEG.
   *
   * This is the frame the overlay described — preview resolution, not a sensor
   * still — so what the operator confirmed is what gets stored. The native copy
   * was taken on the pipeline worker, which is why it outlives the frame's
   * deadline and leaving the camera.
   *
   * Orientation is applied here, once: Core Image rotates the pixel buffer into
   * `CIImage` orientation before encoding, so no rotation happens in the C++ path.
   * A frame is consumed by this call; it throws when that sequence is not held
   * any more (never stored, already taken, or aged out of the short ring).
   */
  public func captureFrame(sequence: Double) throws -> ArrayBuffer {
    // Int64(NaN) or Int64(1e30) traps; Kotlin saturates instead. A sequence is
    // always a frame counter (or -1), so anything else is a bad call, not a
    // snapshot to look up. 9.0e15 keeps the conversion inside Int64.
    guard sequence.isFinite, sequence <= 9.0e15, sequence >= -1.0 else {
      throw NSError(domain: "VisionCamera", code: 3,
                    userInfo: [NSLocalizedDescriptionKey: "invalid sequence \(sequence)"])
    }
    guard let raw = withHandle({ h in VCCameraTakeSnapshot(h, Int64(sequence)) }) ?? nil else {
      throw NSError(domain: "VisionCamera", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "no analysed frame for sequence \(sequence) (unknown, evicted, or being captured)"])
    }
    defer { VCFreeSnapshot(raw) }
    do {
      // Encode before consuming: the native entry survives a failed allocation
      // or encode, so the caller can retry this sequence instead of losing the
      // frame. The acquisition reserved it, though, so any failure has to hand
      // the reservation back or the retry would look like a concurrent capture.
      guard let jpeg = Self.encodeJpeg(raw), !jpeg.isEmpty else {
        throw NSError(domain: "VisionCamera", code: 2,
                      userInfo: [NSLocalizedDescriptionKey: "snapshot could not be encoded"])
      }
      let buffer = try ArrayBuffer.copy(data: jpeg)
      withHandle { h in VCCameraConsumeSnapshot(h, raw.pointee.sequence) }
      return buffer
    } catch {
      withHandle { h in VCCameraReleaseSnapshot(h, raw.pointee.sequence) }
      throw error
    }
  }

  /// The newest result's frame; the same path with "newest" = -1.
  public func captureLastFrame() throws -> ArrayBuffer {
    try captureFrame(sequence: -1)
  }

  /// One context for every capture: building a `CIContext` allocates a Metal
  /// device and its caches, which is not something to pay per button press.
  private static let ciContext = CIContext()

  /// FrameOrientation numbers rotations and flips 0-based; Core Image numbers
  /// the eight dihedral cases 1-based and in a different order (EXIF's). Mapping
  /// them here keeps the native enum the single source of truth.
  private static func cgOrientation(_ value: Int32) -> CGImagePropertyOrientation {
    switch value {
    case 1: return .right
    case 2: return .down
    case 3: return .left
    case 4: return .upMirrored
    case 5: return .downMirrored
    case 6: return .leftMirrored
    case 7: return .rightMirrored
    default: return .up
    }
  }

  private static func encodeJpeg(_ snapshot: UnsafeMutablePointer<VCFrameSnapshot>) -> Data? {
    let width = Int(snapshot.pointee.width)
    let height = Int(snapshot.pointee.height)
    guard width > 0, height > 0, snapshot.pointee.byteCount >= width * height * 3 / 2 else {
      return nil
    }

    var pixelBuffer: CVPixelBuffer?
    // The camera output in `HybridCameraView` asks for FullRange, so the bytes
    // copied here are full range. Declaring them VideoRange would reinterpret
    // every luma value and shift contrast; for OCR that is a real difference.
    let format = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    let attributes: [String: Any] = [
      kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
      kCVPixelBufferPixelFormatTypeKey as String: format,
      kCVPixelBufferWidthKey as String: width,
      kCVPixelBufferHeightKey as String: height,
    ]
    guard CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                              format,
                              attributes as CFDictionary, &pixelBuffer) == kCVReturnSuccess,
          let buffer = pixelBuffer else { return nil }

    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let lumaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
          let chromaBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }

    // Dense NV12 in, dense NV12 out: the plane row bytes come from the buffer,
    // which may pad, so each row is copied to its own stride instead of assuming
    // `width` bytes are contiguous.
    let source = snapshot.pointee.bytes!
    let lumaRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    for row in 0 ..< height {
      memcpy(lumaBase.advanced(by: row * lumaRowBytes), source.advanced(by: row * width), width)
    }
    let chromaRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
    let chromaHeight = (height + 1) / 2
    for row in 0 ..< chromaHeight {
      memcpy(chromaBase.advanced(by: row * chromaRowBytes),
             source.advanced(by: width * height + row * width), width)
    }

    let image = CIImage(cvPixelBuffer: buffer)
    let oriented = image.oriented(Self.cgOrientation(snapshot.pointee.orientation))
    guard let data = Self.ciContext.jpegRepresentation(of: oriented,
                                                colorSpace: CGColorSpaceCreateDeviceRGB(),
                                                options: [:]) else { return nil }
    return data
  }

  public func start() throws {
    guard withHandle({ VCCameraStart($0) }) != nil else { return }
    startTicker()
  }

  /// Synchronous native state switch only: no new frames, queue cleared,
  /// tasks marked cancelled. In-flight inference keeps running and the listener
  /// chain is detached here without waiting for it to settle.
  public func stop() throws {
    guard withHandle({ VCCameraStop($0) }) != nil else { return }
    stopTicker()
    abandonActiveTask()
  }

  public var running: Bool {
    withHandle { VCCameraRunning($0) } ?? false
  }

  public var stats: CameraStats {
    let values: [Double]? = withHandle { h in
      var values = [Double](repeating: 0, count: 19)
      values.withUnsafeMutableBufferPointer { buffer in
        VCCameraStats(h, buffer.baseAddress)
      }
      return values
    }
    guard let values else { return HybridVisionCamera.emptyStats }
    return CameraStats(
      admitted: values[0], droppedNotRunning: values[1], droppedFps: values[2],
      droppedBackpressure: values[3], droppedReplaced: values[4], droppedReleased: values[5],
      taken: values[6], expired: values[7], completed: values[8],
      droppedNoPipeline: values[9], failed: values[10], resultDropped: values[11],
      queued: values[12], inFlight: values[13],
      p50ElapsedNs: values[14], p95ElapsedNs: values[15], p99ElapsedNs: values[16],
      elapsedSamples: values[17], windowNs: values[18])
  }

  public func setProcessor(processor: @escaping (any HybridCameraFrameSpec) -> Promise<Promise<Void>>) throws {
    self.processor = processor
  }

  /**
   * Installs the native pipeline. A context that cannot be encoded, or a handle
   * that no longer resolves, throws here: a pipeline that would fail every frame
   * must not look installed.
   */
  public func setPipeline(entries: [PipelineEntry]) throws {
    guard let h = acquireLease() else {
      throw RuntimeError("configure() must be called before setPipeline()")
    }
    defer { releaseLease() }

    // strdup returns a mutable pointer but the C bridge takes `const char* const*`,
    // so the freed copies and the array passed down are kept apart.
    var copies: [UnsafeMutablePointer<CChar>] = []
    var contexts: [UnsafePointer<CChar>?] = []
    defer { for pointer in copies { free(pointer) } }
    for entry in entries {
      let json = try Self.encodeContext(entry.context)
      json.withCString { text in
        if let copy = strdup(text) {
          copies.append(copy)
          contexts.append(UnsafePointer(copy))
        } else {
          contexts.append(nil)
        }
      }
    }

    var stageCount: Int32 = 0
    let handles = entries.map { $0.stageHandle }
    let missing = handles.withUnsafeBufferPointer { handleBuffer in
      contexts.withUnsafeBufferPointer { textBuffer in
        VCCameraInstallPipeline(h, Int32(entries.count), handleBuffer.baseAddress,
                                textBuffer.baseAddress, &stageCount)
      }
    }
    if missing == -2 { throw RuntimeError("a pipeline context is not JSON-serializable") }
    if missing == -3 { throw RuntimeError("the pipeline could not be installed") }
    if missing >= 0 {
      throw RuntimeError("stage \(missing) no longer resolves (it was released)")
    }

    stateLock.lock()
    pipelineInstalled = stageCount > 0
    stateLock.unlock()
  }

  public func setResultListener(listener: @escaping (String, [PipelinePayload]) -> Void) throws {
    // Same lock `deliverResult` reads it with: a result landing mid-swap must see
    // either the old listener or the new one, never a half-written slot.
    stateLock.lock()
    resultListener = listener
    stateLock.unlock()
  }

  /// Frees the slot a mounted view installed, so JS can listen again.
  public func detachResultListener() {
    stateLock.lock()
    resultListener = nil
    stateLock.unlock()
  }

  /**
   * AnyMap only holds JSON values, so the text form is exact. `getAny` returns
   * nil for an explicit null, which is why `isNull` is asked first: null is a
   * value, not a missing key.
   */
  private static func encodeContext(_ context: AnyMap) throws -> String {
    var dictionary: [String: Any] = [:]
    for key in context.getAllKeys() {
      if context.isNull(key: key) {
        dictionary[key] = NSNull()
      } else if let value = context.getAny(key: key) {
        dictionary[key] = value
      }
    }
    let data = try JSONSerialization.data(withJSONObject: dictionary, options: [])
    guard let text = String(data: data, encoding: .utf8) else {
      throw RuntimeError("the pipeline context did not encode as UTF-8")
    }
    return text
  }

  /**
   * Frame entry for a host adapter (an AVCaptureVideoDataOutput, or a VisionCamera
   * output). Returns 0 when accepted, otherwise a drop code: notRunning(1),
   * fpsLimit(2), backpressure(3), released(4), unsupportedLayout(5),
   * invalidView(6). A refused buffer is unlocked and released by the bridge, so
   * the adapter must not touch it again.
   */
  @discardableResult
  public func submitFrame(_ pixelBuffer: CVPixelBuffer, timestampNs: Int64) -> Int32 {
    stateLock.lock()
    sequence += 1
    let seq = sequence
    stateLock.unlock()
    guard let h = acquireLease() else { return 1 }
    let result = VCCameraSubmit(h, pixelBuffer, timestampNs, seq)
    releaseLease()
    if result == 0 { drain() }
    return result
  }

  /// How many promises native gave up waiting for. Diagnostics only.
  var abandonedCount: Int64 {
    stateLock.lock()
    defer { stateLock.unlock() }
    return abandoned
  }

  /**
   * Pumps one task at a time. Called from the adapter thread after a frame was
   * accepted and again when a task settles; never blocks on the task itself.
   */
  private func drain() {
    stateLock.lock()
    if draining {
      stateLock.unlock()
      return
    }
    draining = true
    let pipelineMode = pipelineInstalled
    stateLock.unlock()

    // One lease for this pump: a dispose during it retires the handle but cannot
    // free it until the loop below is done.
    guard let h = acquireLease() else {
      releaseAdmission()
      return
    }
    defer { releaseLease() }
    if pipelineMode {
      submitPipeline()
      return
    }

    while true {
      guard let pointer = VCCameraTake(h) else {
        releaseAdmission()
        return
      }

      var info = [Double](repeating: 0, count: 4)
      info.withUnsafeMutableBufferPointer { buffer in
        VCFrameInfo(pointer, buffer.baseAddress)
      }
      let frame = HybridCameraFrame(
        pointer: pointer, width: info[0], height: info[1],
        timestamp: info[2], sequence: info[3])

      guard let callback = processor else {
        // No processor: the task is over before it started.
        try? frame.close()
        VCCameraComplete(h)
        continue
      }

      let task = CameraTask(camera: self, frame: frame)
      stateLock.lock()
      activeTask = task
      stateLock.unlock()

      // Outer promise: did the callback get scheduled. Inner promise: did the
      // work finish. Both paths must free the slot exactly once.
      _ = callback(frame)
        .then { inner in
          _ = inner.then { task.settle() }.catch { _ in task.settle() }
        }
        .catch { _ in task.settle() }
      return
    }
  }

  /**
   * One frame through the native pipeline on the worker queue. `draining` stays
   * held for the whole run, so a burst of frames queues in the scheduler instead
   * of piling up stage calls.
   */
  private func submitPipeline() {
    // The worker takes its own lease and releases it from the queue, so the
    // handle outlives this call even if the bridge is deallocated meanwhile.
    // `box` is captured strongly on purpose: a lease nobody releases would leak
    // the handle instead of destroying it.
    let box = handleBox
    guard let leased = box?.acquire() else {
      releaseAdmission()
      return
    }
    pipelineQueue.async { [weak self, box] in
      // 0..4: a frame ran (completed or not). 5: nothing was queued.
      let status = VCCameraRunPipeline(leased)
      if status >= 0 && status <= 4 {
        if let pointer = VCCameraTakeResult(leased) {
          defer { VCFreeResult(pointer) }
          let result = pointer.pointee
          let json = String(cString: result.json)
          self?.deliverResult(json, HybridVisionCamera.decodePayloads(result))
        }
      }
      box?.release()
      self?.releaseAdmission()
      // Frames accepted while this one ran still need a pump.
      self?.drain()
    }
  }

  /// Reads the listener under the lock: dispose sets it to nil from another
  /// thread, and a result arriving after teardown must not resurrect a view.
  private func deliverResult(_ json: String, _ payloads: [PipelinePayload]) {
    stateLock.lock()
    let listener = resultListener
    stateLock.unlock()
    listener?(json, payloads)
  }

  /**
   * Unpacks the native batch into Nitro structs.
   *
   * Each payload becomes its own owning `ArrayBuffer`. The copy is unavoidable
   * (the floats already cross from C++), what matters is that JS ends up holding
   * bytes it owns rather than a pointer into native memory that dies with the
   * next frame.
   */
  private static func decodePayloads(_ result: VCCameraResult) -> [PipelinePayload] {
    guard result.payloadCount > 0,
          let keys = result.payloadKeys,
          let types = result.payloadTypes,
          let shapes = result.payloadShapes,
          let bytes = result.payloadBytes else {
      return []
    }

    var out: [PipelinePayload] = []
    out.reserveCapacity(Int(result.payloadCount))
    var offset = 0
    for index in 0..<Int(result.payloadCount) {
      let rows = Int(shapes[index * 2])
      let dims = Int(shapes[index * 2 + 1])
      let kind = types[index].map { String(cString: $0) } == "uint8"
        ? PipelinePayloadDtype.uint8 : PipelinePayloadDtype.float32
      let elementSize = kind == .uint8 ? 1 : MemoryLayout<Float>.size
      let byteCount = rows * dims * elementSize
      // The bytes are already in the layout JS reads: float32 little-endian, or
      // one byte per mask pixel. `Data` preserves order, no conversion happens.
      let data = Data(bytes: bytes + offset, count: byteCount)
      offset += byteCount
      // Offset bookkeeping happens before the key check: skipping a key must not
      // shift the bytes of the payloads behind it.
      guard let keyPointer = keys[index] else { continue }
      do {
        let buffer = try ArrayBuffer.copy(data: data)
        out.append(PipelinePayload(key: String(cString: keyPointer),
                                   rows: Double(rows),
                                   dims: Double(dims),
                                   dtype: kind,
                                   data: buffer))
      } catch {
        // A failed allocation drops the tensor, not the frame: the JSON still
        // says which keys were expected.
        continue
      }
    }
    return out
  }


  private func releaseAdmission() {
    stateLock.lock()
    draining = false
    stateLock.unlock()
  }

  /// Called by `CameraTask.settle()` once a task is over, whatever the outcome.
  func completeTask(_ task: CameraTask) {
    stateLock.lock()
    if activeTask === task { activeTask = nil }
    // Lease taken inside the lock to keep "is the handle alive" and "release the
    // slot" one decision; box has its own lock, taken after this one.
    let h = acquireLease()
    draining = false
    stateLock.unlock()
    if let h {
      VCCameraComplete(h)
      releaseLease()
    }
    drain()
  }

  /// A task was disconnected without settling; the JS promise may stay pending.
  func countAbandoned() {
    stateLock.lock()
    abandoned += 1
    stateLock.unlock()
  }

  /// Hands back the slot a detached task occupied; see `CameraTask.abandon`.
  func abandonTask(_ task: CameraTask) {
    _ = withHandle { VCCameraAbandon($0) }
  }

  private func abandonActiveTask() {
    stateLock.lock()
    let task = activeTask
    activeTask = nil
    draining = false
    stateLock.unlock()
    // Detach the listener chain without touching the frame or the slot: native
    // stop() already cleared the queue, and an in-flight frame is closed by its
    // deadline.
    task?.abandon()
  }

  private func startTicker() {
    stopTicker()
    let periodMs = max(8, min(50, Int(maxDeadlineNs / 4_000_000)))
    let timer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
    timer.schedule(deadline: .now() + .milliseconds(periodMs),
                   repeating: .milliseconds(periodMs))
    timer.setEventHandler { [weak self] in
      guard let self else { return }
      self.withHandle { VCCameraTick($0) }
    }
    timer.resume()
    stateLock.lock()
    ticker = timer
    stateLock.unlock()
  }

  private func stopTicker() {
    stateLock.lock()
    let timer = ticker
    ticker = nil
    stateLock.unlock()
    timer?.cancel()
  }
}
