// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision-camera.
//
// The only thing JavaScript holds is a CameraFrame handle. Frames are captured
// and owned by VisionCamera, bridged into the native Vision pipeline, and closed
// by the processor or by their deadline.
// ------------------------------------------------------------------------------

import { NitroModules } from "react-native-nitro-modules";
import type {
  AnyMap,
  CameraFrame,
  CameraStats,
  FrameDropReason,
  FramePolicy,
  PipelineEntry,
  PipelinePayload,
  PipelineValue,
  VisionCamera,
  VisionCameraOptions,
} from "./specs/VisionCamera.nitro.js";

export type {
  AnyMap,
  CameraFrame,
  CameraStats,
  FrameDropReason,
  FramePolicy,
  PipelineEntry,
  PipelinePayload,
  PipelineValue,
  VisionCamera,
  VisionCameraOptions,
};

export type CameraProcessor = (frame: CameraFrame) => Promise<void>;

export { jsStage } from "./JsStage.js";
export type { JsStage, JsStageOptions } from "./JsStage.js";

/**
 * Options actually applied: unspecified fields fall back to the native defaults.
 * The two deadline bounds stay 0, which means "use the native default" — the
 * millisecond numbers are kept in frame_policy.hpp only, so they cannot drift.
 */
const DEFAULT_OPTIONS: Required<VisionCameraOptions> = {
  framePolicy: "latest",
  maxFps: 30,
  maxInFlight: 1,
  deadlineFactor: 4,
  minDeadlineNs: 0,
  maxDeadlineNs: 0,
};

/**
 * Creates the bridge. Options are frozen at creation: the scheduler sizes its
 * queue and deadline from them once, so changing them later would silently
 * disagree with the native state.
 */
export function getVisionCamera(options?: VisionCameraOptions): VisionCamera {
  const resolved = { ...DEFAULT_OPTIONS, ...options };
  const camera = NitroModules.createHybridObject<VisionCamera>("VisionCamera");
  // Configured after construction, not passed as constructor arguments: the
  // native object owns the scheduler and decides when options may be applied.
  camera.configure(
    resolved.framePolicy,
    resolved.maxFps,
    resolved.maxInFlight,
    resolved.deadlineFactor,
    resolved.minDeadlineNs,
    resolved.maxDeadlineNs,
  );
  return camera;
}

/** Convenience: a processor that only forwards frames and always closes them. */
export function closeAfter(processor: CameraProcessor): CameraProcessor {
  return async (frame: CameraFrame) => {
    try {
      await processor(frame);
    } finally {
      frame.close();
    }
  };
}

/** Shape of the JSON text `setResultListener` receives. */
export interface PipelineResult {
  sequence: number;
  timestampNs: number;
  status:
    | "completed"
    | "noPipeline"
    | "stageMissing"
    | "stageFailed"
    | "frameUnavailable";
  stageCount: number;
  /** Stage that stopped the frame; -1 when nothing did. */
  stageIndex: number;
  elapsedNs: number;
  context: Record<string, PipelineValue>;
  /** Keys of the tensors delivered in the listener's second argument. */
  payloadKeys: string[];
  /** Present only for `stageFailed` / `stageMissing`; `code` is an Error::Code name. */
  error?: { code: string; message: string };
}

/** Parses the result once and gives it a type; the JSON itself stays the contract. */
export function parsePipelineResult(json: string): PipelineResult {
  return JSON.parse(json) as PipelineResult;
}

/**
 * Completed frames per second over the current measurement window.
 *
 * `NaN` before the first `start()` and right after one, because `windowNs` is 0
 * then: reporting 0 fps there would read as "the pipeline is stalled" when the
 * truth is "the clock has not started". The caller decides what to show.
 */
export function completedPerSecond(stats: Pick<CameraStats, "completed" | "windowNs">): number {
  if (stats.windowNs <= 0) {
    return Number.NaN;
  }
  return stats.completed / (stats.windowNs / 1e9);
}

/** Latency percentiles in milliseconds, or `undefined` when nothing was recorded. */
export function elapsedPercentilesMs(
  stats: Pick<CameraStats, "p50ElapsedNs" | "p95ElapsedNs" | "p99ElapsedNs" | "elapsedSamples">,
): { p50: number; p95: number; p99: number } | undefined {
  if (stats.elapsedSamples <= 0) {
    return undefined;
  }
  return {
    p50: stats.p50ElapsedNs / 1e6,
    p95: stats.p95ElapsedNs / 1e6,
    p99: stats.p99ElapsedNs / 1e6,
  };
}

/**
 * The payload's bytes as floats.
 *
 * `PipelinePayload.data` is already an `ArrayBuffer` — a view costs nothing,
 * unlike reading a JSON number array. Little-endian is assumed, which holds on
 * every platform this package runs on (ARM and x86 alike); a big-endian host
 * would need a byte swap.
 *
 * `rows × dims` is row-major: for `faces`, row `i` is the face whose
 * `embeddingRow` is `i`.
 */
export function payloadFloats(payload: PipelinePayload): Float32Array {
  if (payload.dtype !== 'float32') {
    // Reading a uint8 mask as float32 would produce garbage, not smaller numbers.
    throw new Error(`payload "${payload.key}" is ${payload.dtype}, not float32`);
  }
  return new Float32Array(payload.data);
}

/**
 * The payload's bytes as unsigned 8-bit values — `segments` masks arrive here.
 *
 * Also a view over the same `ArrayBuffer`, so a mask costs no copy; one byte is
 * one pixel, row-major.
 */
export function payloadBytes(payload: PipelinePayload): Uint8Array {
  if (payload.dtype !== 'uint8') {
    throw new Error(`payload "${payload.key}" is ${payload.dtype}, not uint8`);
  }
  return new Uint8Array(payload.data);
}

/** Row `index` of a float payload, or `undefined` when the index is out of range. */
export function payloadRow(payload: PipelinePayload, index: number): Float32Array | undefined {
  if (index < 0 || index >= payload.rows) {
    return undefined;
  }
  const dims = payload.dims;
  const row = index * dims;
  return payloadFloats(payload).subarray(row, row + dims);
}

/**
 * Row `index` of a uint8 payload — one mask per row for `segments`.
 *
 * `maskRow` in the JSON points here; `-1` means the mask was ragged or missing.
 */
export function payloadByteRow(payload: PipelinePayload, index: number): Uint8Array | undefined {
  if (index < 0 || index >= payload.rows) {
    return undefined;
  }
  const dims = payload.dims;
  const row = index * dims;
  return payloadBytes(payload).subarray(row, row + dims);
}

/** The payload stored under `key`, or `undefined` when the frame produced none. */
export function findPayload(
  payloads: readonly PipelinePayload[],
  key: string,
): PipelinePayload | undefined {
  return payloads.find((payload) => payload.key === key);
}

export { CameraView } from './CameraView'
export type { CameraViewComponentProps } from './CameraView'
