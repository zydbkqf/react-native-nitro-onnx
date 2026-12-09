import type { AnyMap, CameraFrame, CameraStats, FrameDropReason, FramePolicy, PipelineEntry, PipelineValue, VisionCamera, VisionCameraOptions } from "./specs/VisionCamera.nitro.js";
export type { AnyMap, CameraFrame, CameraStats, FrameDropReason, FramePolicy, PipelineEntry, PipelineValue, VisionCamera, VisionCameraOptions, };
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
/** Status of one frame, in the order pipeline_runner.hpp declares them. */
declare const FRAME_STATUS: readonly ["completed", "noPipeline", "stageMissing", "stageFailed", "frameUnavailable"];
export type FrameStatus = (typeof FRAME_STATUS)[number];
/** One tensor from the frame, viewed over the frame buffer instead of copied. */
export interface TensorPayload {
    dtype: 'float32' | 'uint8';
    rows: number;
    dims: number;
    /** A view on the frame's own bytes; valid as long as the caller holds the frame. */
    data: ArrayBufferView;
}
/** A frame's result, decoded from the one buffer `setResultListener` receives. */
export interface PipelineFrame {
    sequence: number;
    timestampNs: number;
    elapsedNs: number;
    status: FrameStatus;
    stageCount: number;
    /** Stage that stopped the frame; -1 when nothing did. */
    stageIndex: number;
    imageWidth: number;
    imageHeight: number;
    error?: {
        code: string;
        message: string;
    };
    /**
     * Everything the stages produced, minus the tensors: `text` and `detections`
     * in the flat shape the JSON used, plus the scalar keys as they were.
     */
    context: Record<string, PipelineValue | ContextTextLine[] | ContextDetection[]>;
    /** The same lines and boxes, decoded into fields rather than boxed maps. */
    text: ContextTextLine[];
    detections: ContextDetection[];
    payloads: Record<string, TensorPayload>;
}
/** One recognized line, decoded from the frame's context section. */
export interface ContextTextLine {
    text: string;
    score: number;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
}
/** One detection, decoded from the frame's context section. */
export interface ContextDetection {
    classId: number;
    score: number;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    quad?: [number, number, number, number, number, number, number, number];
    keypoints?: {
        x: number;
        y: number;
        score: number;
    }[];
}
export interface DecodedContext {
    text: ContextTextLine[];
    detections: ContextDetection[];
}
/**
 * Decodes the context section: the `text` and `detections` record stream.
 *
 * Everything is little-endian and length-prefixed; strings are UTF-8 slices of
 * exactly `byteLen`, so a reader never scans for a terminator. Walks with a
 * bounds-checked cursor instead of trusting the counts: a truncated buffer is
 * reported as `undefined` rather than throwing a RangeError deep in a camera
 * callback.
 */
export declare function decodeContextPayload(bytes: Uint8Array): DecodedContext | undefined;
/**
 * Decodes the one buffer a frame arrives in.
 *
 * The buffer is refused, not partially read, when the magic or the version does
 * not match: a consumer that reads fields at the wrong offsets produces boxes
 * that look plausible and are wrong, which is the worst failure mode here.
 */
export declare function parsePipelineFrame(frame: ArrayBuffer): PipelineFrame | undefined;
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
 * The payload's values as floats.
 *
 * `TensorPayload.data` is already a view on the frame buffer, so this costs
 * nothing; `rows × dims` is row-major, where for `faces` row `i` is the face
 * whose `embeddingRow` is `i`.
 */
export declare function payloadFloats(payload: TensorPayload): Float32Array;
/**
 * The payload's bytes as unsigned 8-bit values — `segments` masks arrive here.
 *
 * Also a view over the frame buffer, so a mask costs no copy; one byte is one
 * pixel, row-major.
 */
export declare function payloadBytes(payload: TensorPayload): Uint8Array;
/** Row `index` of a float payload, or `undefined` when the index is out of range. */
export declare function payloadRow(payload: TensorPayload, index: number): Float32Array | undefined;
/**
 * Row `index` of a uint8 payload — one mask per row for `segments`.
 *
 * `maskRow` in the context points here; `-1` means the mask was ragged or missing.
 */
export declare function payloadByteRow(payload: TensorPayload, index: number): Uint8Array | undefined;
export { CameraView } from './CameraView';
export type { CameraViewComponentProps } from './CameraView';
