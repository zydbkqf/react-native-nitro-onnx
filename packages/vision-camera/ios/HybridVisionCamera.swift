import Foundation
import NitroModules
import CoreVideo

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
  private var handle: VCCameraHandle?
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

  /// The newest instance. A platform adapter needs to reach the camera JS
  /// configured, and Nitro gives no way to look one up by name.
  public static var latest: HybridVisionCamera?

  public override init() {
    handle = nil
  }

  deinit {
    stopTicker()
    if let h = handle { VCCameraDestroy(h) }
    handle = nil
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
    handle = VCCameraCreate(policyValue, maxFps, maxInFlight, deadlineFactor,
                            minDeadlineNs, maxDeadlineNs)
    applied = true
    self.maxDeadlineNs = maxDeadlineNs > 0 ? UInt64(maxDeadlineNs) : 1_000_000
    HybridVisionCamera.latest = self
  }

  public func start() throws {
    stateLock.lock()
    let h = handle
    stateLock.unlock()
    guard let h else { return }
    VCCameraStart(h)
    startTicker()
  }

  /// Synchronous native state switch only (§10.3): no new frames, queue cleared,
  /// tasks marked cancelled. In-flight inference keeps running and the listener
  /// chain is detached here without waiting for it to settle.
  public func stop() throws {
    stateLock.lock()
    let h = handle
    stateLock.unlock()
    guard let h else { return }
    VCCameraStop(h)
    stopTicker()
    abandonActiveTask()
  }

  public var running: Bool {
    stateLock.lock()
    let h = handle
    stateLock.unlock()
    guard let h else { return false }
    return VCCameraRunning(h)
  }

  public var stats: CameraStats {
    stateLock.lock()
    let h = handle
    stateLock.unlock()
    guard let h else { return HybridVisionCamera.emptyStats }
    var values = [Double](repeating: 0, count: 19)
    values.withUnsafeMutableBufferPointer { buffer in
      VCCameraStats(h, buffer.baseAddress)
    }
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
    stateLock.lock()
    let h = handle
    stateLock.unlock()
    guard let h else { throw RuntimeError("configure() must be called before setPipeline()") }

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
    resultListener = listener
  }

  /// Frees the slot a mounted view installed, so JS can listen again.
  public func detachResultListener() {
    resultListener = nil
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
    let h = handle
    sequence += 1
    let seq = sequence
    stateLock.unlock()
    guard let h else { return 1 }

    let result = VCCameraSubmit(h, pixelBuffer, timestampNs, seq)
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
    let current = handle
    let pipelineMode = pipelineInstalled
    stateLock.unlock()

    guard let current else {
      releaseAdmission()
      return
    }
    if pipelineMode {
      submitPipeline(current)
      return
    }

    while true {
      stateLock.lock()
      let h = handle
      stateLock.unlock()
      guard let h else {
        releaseAdmission()
        return
      }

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
  private func submitPipeline(_ camera: VCCameraHandle) {
    pipelineQueue.async { [weak self] in
      guard let self else { return }
      // 0..4: a frame ran (completed or not). 5: nothing was queued.
      let status = VCCameraRunPipeline(camera)
      if status >= 0 && status <= 4 {
        if let pointer = VCCameraTakeResult(camera) {
          defer { VCFreeResult(pointer) }
          let result = pointer.pointee
          let json = String(cString: result.json)
          self.resultListener?(json, Self.decodePayloads(result))
        }
      }
      self.releaseAdmission()
      // Frames accepted while this one ran still need a pump.
      self.drain()
    }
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
    if let h = handle { VCCameraComplete(h) }
    draining = false
    stateLock.unlock()
    drain()
  }

  /// A task was disconnected without settling; the JS promise may stay pending.
  func countAbandoned() {
    stateLock.lock()
    abandoned += 1
    stateLock.unlock()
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
      self.stateLock.lock()
      let h = self.handle
      self.stateLock.unlock()
      if let h { VCCameraTick(h) }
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
