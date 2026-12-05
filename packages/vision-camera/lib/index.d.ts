import type { AnyMap, CameraFrame, CameraStats, FrameDropReason, FramePolicy, PipelineEntry, PipelinePayload, PipelineValue, VisionCamera, VisionCameraOptions } from "./specs/VisionCamera.nitro.js";
export type { AnyMap, CameraFrame, CameraStats, FrameDropReason, FramePolicy, PipelineEntry, PipelinePayload, PipelineValue, VisionCamera, VisionCameraOptions, };
export type CameraProcessor = (frame: CameraFrame) => Promise<void>;
export { jsStage } from "./JsStage.js";
export type { JsStage, JsStageOptions } from "./JsStage.js";
/**
 * Creates the bridge. Options are frozen at creation: the scheduler sizes its
 * queue and deadline from them once, so changing them later would silently
 * disagree with the native state.
 */
export declare function getVisionCamera(options?: VisionCameraOptions): VisionCamera;
/** Convenience: a processor that only forwards frames and always closes them. */
export declare function closeAfter(processor: CameraProcessor): CameraProcessor;
/** Shape of the JSON text `setResultListener` receives. */
export interface PipelineResult {
    sequence: number;
    timestampNs: number;
    status: "completed" | "noPipeline" | "stageMissing" | "stageFailed" | "frameUnavailable";
    stageCount: number;
    /** Stage that stopped the frame; -1 when nothing did. */
    stageIndex: number;
    elapsedNs: number;
    context: Record<string, PipelineValue>;
    /** Keys of the tensors delivered in the listener's second argument. */
    payloadKeys: string[];
    /** Present only for `stageFailed` / `stageMissing`; `code` is an Error::Code name. */
    error?: {
        code: string;
        message: string;
    };
}
/** Parses the result once and gives it a type; the JSON itself stays the contract. */
export declare function parsePipelineResult(json: string): PipelineResult;
/**
 * Completed frames per second over the current measurement window.
 *
 * `NaN` before the first `start()` and right after one, because `windowNs` is 0
 * then: reporting 0 fps there would read as "the pipeline is stalled" when the
 * truth is "the clock has not started". The caller decides what to show.
 */
export declare function completedPerSecond(stats: Pick<CameraStats, "completed" | "windowNs">): number;
/** Latency percentiles in milliseconds, or `undefined` when nothing was recorded. */
export declare function elapsedPercentilesMs(stats: Pick<CameraStats, "p50ElapsedNs" | "p95ElapsedNs" | "p99ElapsedNs" | "elapsedSamples">): {
    p50: number;
    p95: number;
    p99: number;
} | undefined;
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
export declare function payloadFloats(payload: PipelinePayload): Float32Array;
/**
 * The payload's bytes as unsigned 8-bit values — `segments` masks arrive here.
 *
 * Also a view over the same `ArrayBuffer`, so a mask costs no copy; one byte is
 * one pixel, row-major.
 */
export declare function payloadBytes(payload: PipelinePayload): Uint8Array;
/** Row `index` of a float payload, or `undefined` when the index is out of range. */
export declare function payloadRow(payload: PipelinePayload, index: number): Float32Array | undefined;
/**
 * Row `index` of a uint8 payload — one mask per row for `segments`.
 *
 * `maskRow` in the JSON points here; `-1` means the mask was ragged or missing.
 */
export declare function payloadByteRow(payload: PipelinePayload, index: number): Uint8Array | undefined;
/** The payload stored under `key`, or `undefined` when the frame produced none. */
export declare function findPayload(payloads: readonly PipelinePayload[], key: string): PipelinePayload | undefined;
export { CameraView } from './CameraView';
export type { CameraViewComponentProps } from './CameraView';
