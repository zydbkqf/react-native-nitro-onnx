// ------------------------------------------------------------------------------
// Nitro TypeScript specification for @react-native-nitro-onnx/vision-camera.
//
// Contract: JavaScript never sees pixels. It receives a CameraFrame handle,
// hands it to a Vision detector and closes it. Everything between "frame
// arrived" and "result came back" stays native.
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";

// Frame capture is platform-native: CameraX on Android, AVFoundation on iOS.
// The scheduler behind them is shared C++, but the hybrid objects are not.
export type CameraPlatforms = { ios: "swift"; android: "kotlin" };

/** Which frame survives when the pipeline is busy. */
export type FramePolicy = "latest" | "none";

export interface VisionCameraOptions {
  /** Defaults to "latest": the newest frame wins, the queued one is dropped. */
  framePolicy?: FramePolicy;
  /** Capture-side cap. Zero disables it. Defaults to 30. */
  maxFps?: number;
  /** Processor tasks allowed to run at once. Defaults to 1. */
  maxInFlight?: number;
  /** Deadline in units of frame intervals at `maxFps`. Defaults to 4. */
  deadlineFactor?: number;
  /**
   * Floor of the per-frame deadline. 0 keeps the native default (33 ms), so the
   * numbers live in one place instead of drifting between TS and C++.
   */
  minDeadlineNs?: number;
  /** Ceiling of the per-frame deadline; 0 keeps the native default (1000 ms). */
  maxDeadlineNs?: number;
}

/** Why a frame never reached the processor. */
export type FrameDropReason =
  | "notRunning"
  | "fpsLimit"
  | "backpressure"
  | "replaced"
  | "released";

/**
 * Values a stage may pass along. Deliberately the JSON-compatible subset: the map
 * crosses the JNI/ObjC boundary as text on the result path and is probed key by
 * key from Kotlin/Swift, so anything else (functions, Dates, TypedArrays) would
 * have to be silently dropped or mangled. Constraining it here turns that into a
 * compile error instead of a runtime surprise.
 */
export type PipelineValue =
  | null
  | boolean
  | number
  | string
  | PipelineValue[]
  | { [key: string]: PipelineValue };

/**
 * Stands in for Nitro's `AnyMap`. Nitrogen resolves the *name* to
 * `std::shared_ptr<AnyMap>` / `AnyMap` (Kotlin, Swift) and stops looking at it —
 * the index signature below is never interpreted as a struct, it only gives
 * TypeScript something to check. Verified: with the signature in place the
 * generated `PipelineEntry` still holds `std::shared_ptr<AnyMap>`.
 *
 * Declared instead of `Record<string, any>` because Nitro rejects `any` outright,
 * and `Record<string, V>` with a named `V` would become a strongly typed map that
 * cannot hold the mixed values stages pass along.
 */
export interface AnyMap {
  [key: string]: PipelineValue;
}

/**
 * A tensor that does not fit the JSON result: the stage hands its bytes over
 * beside the JSON instead of turning them into text.
 *
 * `data` is `rows × dims` elements, row-major, little-endian: `float32` for an
 * embedding, one byte per pixel (`uint8`) for a mask. The buffer is created
 * native-side and owned by the receiver, so it stays valid for as long as JS
 * keeps it; no copy happens at the JS boundary.
 */
/** Nitro cannot inline a string union; `segments` masks ride as uint8 here. */
export type PipelinePayloadDtype = 'float32' | 'uint8';

export interface PipelinePayload {
  /** The stage key it was written under, e.g. "embedding", "faces", "segments". */
  key: string;
  rows: number;
  dims: number;
  dtype: PipelinePayloadDtype;
  data: ArrayBuffer;
}

/** One installed link in the native pipeline. */
export interface PipelineEntry {
  /**
   * The stage's native handle, taken from `detector.stageHandle`. A number, not
   * the object: a Nitro spec cannot name another package's hybrid types.
   */
  stageHandle: number;
  /**
   * Static parameters for this stage, copied into a fresh per-frame map. Array
   * values are copied too, so a stage that appends to one cannot affect the next
   * frame. The optional `outputs: string[]` key declares which result keys travel
   * back to `setResultListener`; it is removed before stages see the map.
   */
  context: AnyMap;
}

export interface CameraStats {
  admitted: number;
  droppedNotRunning: number;
  droppedFps: number;
  droppedBackpressure: number;
  droppedReplaced: number;
  droppedReleased: number;
  taken: number;
  expired: number;
  completed: number;
  /** Frames refused because no pipeline is installed. */
  droppedNoPipeline: number;
  /** Frames that stopped at a stage, with or without a result. */
  failed: number;
  /** Results overwritten in the depth-1 slot before JS took them. */
  resultDropped: number;
  /** Frames currently queued, at most one under "latest". */
  queued: number;
  inFlight: number;
  /**
   * Latency distribution over frames that entered the pipeline, in nanoseconds.
   * Bucket edges are powers of two from 1 µs to 1.07 s, so a percentile is
   * reported as the bucket's upper edge: `p95 = 16 ms` reads "under 16 ms".
   * Reset by every `start()` — a P95 that mixes two runs on different models
   * describes neither. `0` means nothing was recorded.
   */
  p50ElapsedNs: number;
  p95ElapsedNs: number;
  p99ElapsedNs: number;
  /** Frames the distribution covers: completed *and* failed ones. */
  elapsedSamples: number;
  /** Nanoseconds since the last `start()`, or 0 before the first one. */
  windowNs: number;
}

/**
 * One captured frame, owned by JavaScript only as a handle. A frame that is not
 * closed is closed by its deadline, so leaking a handle cannot pin a platform
 * buffer forever.
 */
export interface CameraFrame extends HybridObject<CameraPlatforms> {
  readonly width: number;
  readonly height: number;
  /** Monotonic capture timestamp in nanoseconds. */
  readonly timestamp: number;
  readonly sequence: number;
  /** True once closed or past its deadline: no further access can be issued. */
  readonly expired: boolean;
  /** Idempotent. Ends this handle's own hold; in-flight reads keep the pixels. */
  close(): void;
}

/**
 * The camera bridge. `start()` only registers consumption of frames; it never
 * starts capture, which stays with VisionCamera.
 */
export interface VisionCamera extends HybridObject<CameraPlatforms> {
  /**
   * Applies the scheduler configuration. Called once by `getVisionCamera()`
   * before `start()`; a second call is ignored rather than silently resizing a
   * live queue.
   */
  /**
   * Options take effect once; later calls are ignored.
   * `minDeadlineNs`/`maxDeadlineNs` bound the per-frame deadline; pass 0 to keep
   * the native defaults (33ms / 1000ms).
   */
  configure(
    policy: FramePolicy,
    maxFps: number,
    maxInFlight: number,
    deadlineFactor: number,
    minDeadlineNs: number,
    maxDeadlineNs: number,
  ): void;
  start(): void;
  /**
   * The analysed frame with this `sequence` that produced a result, encoded as
   * upright JPEG.
   *
   * This is the frame the overlay described — the preview-resolution pixels the
   * operator just confirmed — not a full-resolution sensor still. That is the
   * point: what they verified is what gets stored. The copy is taken on the
   * pipeline worker, so it survives the frame's deadline and leaving the camera.
   *
   * The frames kept are the last few results (4), keyed by `sequence`: results
   * reach JS through an asynchronous UI queue, so asking for the newest pixels
   * could return a frame newer than the text on screen. Pass the `sequence` of
   * the result whose text was confirmed and the image is that frame.
   *
   * The frame leaves the ring only after the JPEG has been handed back, so a
   * failed allocation or encode can be retried with the same sequence. It throws
   * when that sequence is not held: never produced a result, already delivered,
   * aged out of the ring, or currently being captured by another call. A frame is
   * therefore delivered at most once — two concurrent calls for the same
   * sequence do not both succeed. No overlay is burned in, and a frame that
   * failed or ran without a pipeline is never stored.
   */
  captureFrame(sequence: number): ArrayBuffer;
  /**
   * The newest analysed frame that produced a result — `captureFrame` with
   * "newest", for the case where there is only one thing on screen.
   *
   * Same guarantees: upright JPEG, no overlay, retryable until delivered, throws
   * when no result has been produced yet.
   */
  captureLastFrame(): ArrayBuffer;
  stop(): void;
  /** The processor runs once per admitted frame; exceptions are counted, not thrown. */
  setProcessor(processor: (frame: CameraFrame) => Promise<void>): void;
  /**
   * Installs the native pipeline. While one is installed the processor is not
   * called for any frame: a frame runs the chain or is refused, never both.
   *
   * Assembly resolves every handle once. A handle that no longer resolves is not
   * silently dropped: `stageCount` stays honest and every frame fails with
   * `stageMissing` until a new pipeline is installed.
   */
  setPipeline(entries: PipelineEntry[]): void;
  /**
   * Called at most once per frame with the result as JSON text, because the
   * result keys are chosen by the stages, not by the camera: a fixed record type
   * would either flatten the contract or grow a field per stage.
   *
   * The shape is `{ sequence, timestampNs, status, stageCount, stageIndex,
   * elapsedNs, context, payloadKeys, error?: { code: string, message } }`, where `status` is one of
   * `completed`, `noPipeline`, `stageMissing`, `stageFailed`,
   * `frameUnavailable`, and `error.code` is `core::Error::Code` by name
   * (`InvalidArgument`, `InferenceFailed`, `OutOfMemory`, …), not by number. Results are kept in a depth-1 slot: a slow JS consumer
   * loses the intermediate ones (`stats.resultDropped`) instead of applying
   * backpressure.
   *
   * Tensors (embeddings today) do not ride the JSON: they arrive in `payloads`
   * and the JSON only lists their keys under `payloadKeys`. A 512-float
   * embedding costs 2 kB of bytes instead of 7 kB of text plus 512 boxed
   * numbers. An empty array means the frame produced no tensor.
   */
  setResultListener(listener: (resultJson: string, payloads: PipelinePayload[]) => void): void;
  readonly stats: CameraStats;
  readonly running: boolean;
}
