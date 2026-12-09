// ------------------------------------------------------------------------------
// Public entry point for @react-native-nitro-onnx/vision-camera.
//
// The only thing JavaScript holds is a CameraFrame handle. Frames are captured
// and owned by VisionCamera, bridged into the native Vision pipeline, and closed
// by the processor or by their deadline.
// ------------------------------------------------------------------------------
import { NitroModules } from "react-native-nitro-modules";
export { jsStage } from "./JsStage.js";
/**
 * Options actually applied: unspecified fields fall back to the native defaults.
 * The two deadline bounds stay 0, which means "use the native default" — the
 * millisecond numbers are kept in frame_policy.hpp only, so they cannot drift.
 */
const DEFAULT_OPTIONS = {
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
export function getVisionCamera(options) {
    const resolved = { ...DEFAULT_OPTIONS, ...options };
    const camera = NitroModules.createHybridObject("VisionCamera");
    // Configured after construction, not passed as constructor arguments: the
    // native object owns the scheduler and decides when options may be applied.
    camera.configure(resolved.framePolicy, resolved.maxFps, resolved.maxInFlight, resolved.deadlineFactor, resolved.minDeadlineNs, resolved.maxDeadlineNs);
    return camera;
}
/** Convenience: a processor that only forwards frames and always closes them. */
export function closeAfter(processor) {
    return async (frame) => {
        try {
            await processor(frame);
        }
        finally {
            frame.close();
        }
    };
}
/** Status of one frame, in the order pipeline_runner.hpp declares them. */
const FRAME_STATUS = [
    'completed',
    'noPipeline',
    'stageMissing',
    'stageFailed',
    'frameUnavailable',
];
/**
 * Error codes by name. The frame carries the ordinal to keep the header fixed,
 * and this table turns it back into the name the rest of the API uses.
 */
const ERROR_CODES = [
    'InvalidArgument',
    'UnsupportedType',
    'ProviderUnavailable',
    'ProviderInitializationFailed',
    'ModelLoadFailed',
    'SessionCreationFailed',
    'InferenceFailed',
    'OutOfMemory',
    'InternalError',
    'Timeout',
    'Cancelled',
];
/** Version this decoder understands; anything else is refused, not guessed. */
const FRAME_VERSION = 1;
const CONTEXT_BINARY_VERSION = 1;
/** Section kinds, in the order pipeline_frame.hpp declares them. */
const SECTION_UINT8 = 1;
const SECTION_FLOAT32 = 2;
const SECTION_CONTEXT = 3;
const SECTION_OVERLAY = 4;
const SECTION_JSON = 5;
const SECTION_UTF8 = 6;
/** Fixed header offsets, little-endian. */
const H_VERSION = 4;
const H_STATUS = 6;
const H_SEQUENCE = 8;
const H_TIMESTAMP = 16;
const H_ELAPSED = 24;
const H_STAGE_COUNT = 32;
const H_STAGE_INDEX = 36;
const H_ERROR_CODE = 40;
const H_IMAGE_WIDTH = 44;
const H_IMAGE_HEIGHT = 48;
const H_KEY_COUNT = 52;
const H_SECTION_COUNT = 54;
const H_KEYS = 56;
const SECTION_ENTRY_SIZE = 20;
const HEADER_SIZE = 56;
/**
 * Reads a little-endian u64 as a number.
 *
 * Native writes these with `putU64`, so reading them as `getFloat64` pulls the
 * integer's bits through the IEEE-754 decoder: sequence 7 comes out around
 * 3.5e-323 and every timestamp reads as zero. The halves are combined by hand
 * instead of using `getBigUint64`, which Hermes only gained late and which
 * would hand a BigInt to a `number` field.
 *
 * Nanosecond clocks pass 2^53, so the last ~200 ns of a timestamp is lost in
 * the conversion. That is below one frame's jitter; the alternative is a
 * BigInt API and a breaking type change.
 */
function readU64(view, at) {
    const low = view.getUint32(at, true);
    const high = view.getUint32(at + 4, true);
    return high * 0x100000000 + low;
}
/**
 * Decodes UTF-8 without `TextDecoder`.
 *
 * Hermes ships no `TextDecoder`, so the obvious call throws on device even
 * though it works under Node. This walks the bytes instead: continuation bytes
 * are shifted in, four-byte sequences are turned into surrogate pairs.
 */
function decodeUtf8(bytes) {
    let out = '';
    let i = 0;
    while (i < bytes.length) {
        const lead = bytes[i];
        i += 1;
        if (lead < 0x80) {
            out += String.fromCharCode(lead);
            continue;
        }
        const extra = lead >= 0xf0 ? 3
            : lead >= 0xe0 ? 2
                : lead >= 0xc0 ? 1
                    : 0;
        if (extra === 0 || i + extra > bytes.length) {
            // Malformed lead byte: keep the length contract and skip it.
            continue;
        }
        let code = lead & (0x3f >> extra);
        for (let k = 0; k < extra; k += 1) {
            const next = bytes[i + k];
            if ((next & 0xc0) !== 0x80) {
                code = -1;
                break;
            }
            code = (code << 6) | (next & 0x3f);
        }
        i += extra;
        if (code < 0)
            continue;
        if (code > 0xffff) {
            code -= 0x10000;
            out += String.fromCharCode(0xd800 + (code >> 10), 0xdc00 + (code & 0x3ff));
        }
        else {
            out += String.fromCharCode(code);
        }
    }
    return out;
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
export function decodeContextPayload(bytes) {
    if (bytes.byteLength < 12)
        return undefined;
    if (bytes[0] !== 0x4e || bytes[1] !== 0x58 || bytes[2] !== 0x43 || bytes[3] !== 0x42) {
        return undefined;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = view.getUint16(4, true);
    if (version !== CONTEXT_BINARY_VERSION)
        return undefined;
    let cursor = 8;
    const need = (n) => cursor + n <= bytes.byteLength;
    const lineCount = (() => {
        if (!need(4))
            return -1;
        const value = view.getUint32(cursor, true);
        cursor += 4;
        return value;
    })();
    if (lineCount < 0)
        return undefined;
    const text = [];
    for (let i = 0; i < lineCount; i += 1) {
        if (!need(4))
            return undefined;
        const byteLen = view.getUint32(cursor, true);
        cursor += 4;
        if (!need(byteLen + 20))
            return undefined;
        const slice = bytes.subarray(cursor, cursor + byteLen);
        cursor += byteLen;
        const score = view.getFloat32(cursor, true);
        const x0 = view.getFloat32(cursor + 4, true);
        const y0 = view.getFloat32(cursor + 8, true);
        const x1 = view.getFloat32(cursor + 12, true);
        const y1 = view.getFloat32(cursor + 16, true);
        cursor += 20;
        text.push({ text: decodeUtf8(slice), score, x0, y0, x1, y1 });
    }
    const detectionCount = (() => {
        if (!need(4))
            return -1;
        const value = view.getUint32(cursor, true);
        cursor += 4;
        return value;
    })();
    if (detectionCount < 0)
        return undefined;
    const detections = [];
    for (let i = 0; i < detectionCount; i += 1) {
        if (!need(24))
            return undefined;
        const classId = view.getInt32(cursor, true);
        const score = view.getFloat32(cursor + 4, true);
        const x0 = view.getFloat32(cursor + 8, true);
        const y0 = view.getFloat32(cursor + 12, true);
        const x1 = view.getFloat32(cursor + 16, true);
        const y1 = view.getFloat32(cursor + 20, true);
        cursor += 24;
        if (!need(1))
            return undefined;
        const hasQuad = bytes[cursor];
        cursor += 1;
        let quad;
        if (hasQuad) {
            if (!need(32))
                return undefined;
            quad = [
                view.getFloat32(cursor, true),
                view.getFloat32(cursor + 4, true),
                view.getFloat32(cursor + 8, true),
                view.getFloat32(cursor + 12, true),
                view.getFloat32(cursor + 16, true),
                view.getFloat32(cursor + 20, true),
                view.getFloat32(cursor + 24, true),
                view.getFloat32(cursor + 28, true),
            ];
            cursor += 32;
        }
        if (!need(4))
            return undefined;
        const keypointCount = view.getUint32(cursor, true);
        cursor += 4;
        if (!need(keypointCount * 12))
            return undefined;
        const keypoints = [];
        for (let k = 0; k < keypointCount; k += 1) {
            keypoints.push({
                x: view.getFloat32(cursor, true),
                y: view.getFloat32(cursor + 4, true),
                score: view.getFloat32(cursor + 8, true),
            });
            cursor += 12;
        }
        detections.push({
            classId,
            score,
            x0,
            y0,
            x1,
            y1,
            ...(quad ? { quad } : {}),
            ...(keypoints.length > 0 ? { keypoints } : {}),
        });
    }
    return { text, detections };
}
/**
 * Decodes the one buffer a frame arrives in.
 *
 * The buffer is refused, not partially read, when the magic or the version does
 * not match: a consumer that reads fields at the wrong offsets produces boxes
 * that look plausible and are wrong, which is the worst failure mode here.
 */
export function parsePipelineFrame(frame) {
    if (frame.byteLength < HEADER_SIZE)
        return undefined;
    const bytes = new Uint8Array(frame);
    if (bytes[0] !== 0x4e || bytes[1] !== 0x58 || bytes[2] !== 0x52 || bytes[3] !== 0x46) {
        return undefined;
    }
    const view = new DataView(frame);
    if (view.getUint16(H_VERSION, true) !== FRAME_VERSION)
        return undefined;
    const statusIndex = view.getUint8(H_STATUS);
    const status = FRAME_STATUS[statusIndex] ?? 'frameUnavailable';
    const keyCount = view.getUint16(H_KEY_COUNT, true);
    const sectionCount = view.getUint16(H_SECTION_COUNT, true);
    // Keys first: they are length-prefixed, so the section table starts wherever
    // the last one ends rather than at a fixed offset.
    const keys = [];
    let cursor = H_KEYS;
    for (let i = 0; i < keyCount; i += 1) {
        if (cursor + 4 > frame.byteLength)
            return undefined;
        const length = view.getUint32(cursor, true);
        cursor += 4;
        if (cursor + length > frame.byteLength)
            return undefined;
        keys.push(decodeUtf8(bytes.subarray(cursor, cursor + length)));
        cursor += length;
    }
    const tableStart = cursor;
    const blobStart = tableStart + sectionCount * SECTION_ENTRY_SIZE;
    const result = {
        sequence: readU64(view, H_SEQUENCE),
        timestampNs: readU64(view, H_TIMESTAMP),
        elapsedNs: readU64(view, H_ELAPSED),
        status,
        stageCount: view.getUint32(H_STAGE_COUNT, true),
        stageIndex: view.getInt32(H_STAGE_INDEX, true),
        imageWidth: view.getUint32(H_IMAGE_WIDTH, true),
        imageHeight: view.getUint32(H_IMAGE_HEIGHT, true),
        context: {},
        text: [],
        detections: [],
        payloads: {},
    };
    const errorCode = view.getInt32(H_ERROR_CODE, true);
    const errorMessage = findSection(bytes, view, tableStart, sectionCount, blobStart, keys, SECTION_UTF8);
    if (status === 'stageFailed' || status === 'stageMissing') {
        result.error = {
            code: ERROR_CODES[errorCode] ?? 'InternalError',
            message: errorMessage ? decodeUtf8(errorMessage) : '',
        };
    }
    for (let index = 0; index < sectionCount; index += 1) {
        const entry = tableStart + index * SECTION_ENTRY_SIZE;
        if (entry + SECTION_ENTRY_SIZE > frame.byteLength)
            return undefined;
        const dtype = view.getUint8(entry + 2);
        const rows = view.getUint32(entry + 4, true);
        const dims = view.getUint32(entry + 8, true);
        const offset = view.getUint32(entry + 12, true);
        const length = view.getUint32(entry + 16, true);
        if (blobStart + offset + length > frame.byteLength)
            return undefined;
        const start = blobStart + offset;
        if (dtype === SECTION_CONTEXT) {
            const decoded = decodeContextPayload(bytes.subarray(start, start + length));
            if (decoded) {
                result.text = decoded.text;
                result.detections = decoded.detections;
            }
            continue;
        }
        if (dtype === SECTION_JSON) {
            if (length === 0)
                continue;
            // Only the leftover scalars stay JSON; the hot arrays never reach it.
            Object.assign(result.context, JSON.parse(decodeUtf8(bytes.subarray(start, start + length))));
            continue;
        }
        // Overlay and error text are for the native preview; JS reads neither.
        if (dtype !== SECTION_UINT8 && dtype !== SECTION_FLOAT32)
            continue;
        const keyIndex = view.getUint16(entry, true);
        const key = keys[keyIndex] ?? '';
        if (key === '')
            continue;
        // A float payload is read through the same bytes it was written with, so the
        // caller gets a view, not a copied array. Native pads every blob to 4 bytes,
        // but a frame from an older build could still land unaligned: copying those
        // floats is the only alternative to throwing inside a camera callback.
        const data = dtype === SECTION_FLOAT32
            ? start % 4 === 0
                ? new Float32Array(frame, start, length >> 2)
                : new Float32Array(frame.slice(start, start + length))
            : new Uint8Array(frame, start, length);
        result.payloads[key] = {
            dtype: dtype === SECTION_FLOAT32 ? 'float32' : 'uint8',
            rows,
            dims,
            data,
        };
    }
    // `context` keeps the shape the JSON used, so a consumer that already reads
    // `context.text` does not need a second code path.
    if (result.text.length > 0)
        result.context.text = result.text;
    if (result.detections.length > 0)
        result.context.detections = result.detections;
    return result;
}
/** Bytes of one section, by dtype; the first match wins. */
function findSection(bytes, view, tableStart, sectionCount, blobStart, _keys, dtype) {
    for (let index = 0; index < sectionCount; index += 1) {
        const entry = tableStart + index * SECTION_ENTRY_SIZE;
        if (entry + SECTION_ENTRY_SIZE > bytes.byteLength)
            return undefined;
        if (view.getUint8(entry + 2) !== dtype)
            continue;
        const offset = view.getUint32(entry + 12, true);
        const length = view.getUint32(entry + 16, true);
        if (blobStart + offset + length > bytes.byteLength)
            return undefined;
        const start = blobStart + offset;
        return bytes.subarray(start, start + length);
    }
    return undefined;
}
/**
 * Completed frames per second over the current measurement window.
 *
 * `NaN` before the first `start()` and right after one, because `windowNs` is 0
 * then: reporting 0 fps there would read as "the pipeline is stalled" when the
 * truth is "the clock has not started". The caller decides what to show.
 */
export function completedPerSecond(stats) {
    if (stats.windowNs <= 0) {
        return Number.NaN;
    }
    return stats.completed / (stats.windowNs / 1e9);
}
/** Latency percentiles in milliseconds, or `undefined` when nothing was recorded. */
export function elapsedPercentilesMs(stats) {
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
 * The payload's values as floats.
 *
 * `TensorPayload.data` is already a view on the frame buffer, so this costs
 * nothing; `rows × dims` is row-major, where for `faces` row `i` is the face
 * whose `embeddingRow` is `i`.
 */
export function payloadFloats(payload) {
    if (payload.dtype !== 'float32') {
        // Reading a uint8 mask as float32 would produce garbage, not smaller numbers.
        throw new Error(`payload is ${payload.dtype}, not float32`);
    }
    return payload.data;
}
/**
 * The payload's bytes as unsigned 8-bit values — `segments` masks arrive here.
 *
 * Also a view over the frame buffer, so a mask costs no copy; one byte is one
 * pixel, row-major.
 */
export function payloadBytes(payload) {
    if (payload.dtype !== 'uint8') {
        throw new Error(`payload is ${payload.dtype}, not uint8`);
    }
    return payload.data;
}
/** Row `index` of a float payload, or `undefined` when the index is out of range. */
export function payloadRow(payload, index) {
    if (index < 0 || index >= payload.rows) {
        return undefined;
    }
    const row = index * payload.dims;
    return payloadFloats(payload).subarray(row, row + payload.dims);
}
/**
 * Row `index` of a uint8 payload — one mask per row for `segments`.
 *
 * `maskRow` in the context points here; `-1` means the mask was ragged or missing.
 */
export function payloadByteRow(payload, index) {
    if (index < 0 || index >= payload.rows) {
        return undefined;
    }
    const row = index * payload.dims;
    return payloadBytes(payload).subarray(row, row + payload.dims);
}
export { CameraView } from './CameraView';
