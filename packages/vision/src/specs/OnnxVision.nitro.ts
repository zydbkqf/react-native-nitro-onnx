// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/vision.
//
// Contract: image pixels stay native. JS only materialises them when it asks
// for a copy (`Image.toArrayBuffer`) or receives a preprocessed tensor
// (`ImageTensor.data`). Tensors cross module boundaries as plain structures
// (`shape` / `dtype` / `data`), never as shared hybrid objects, so vision and
// core do not have to know about each other.
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";

/** Both platforms implement vision objects in C++. */
export type VisionPlatforms = { ios: "c++"; android: "c++" };

/**
 * Node-level placement verdict for one requested EP, inferred from the ORT
 * profiling trace. Mirrors the core `EpExecutionState` values as stable strings.
 */
export type EvidenceState =
  | "cpu-only"
  | "ep-only"
  | "mixed"
  // reserved: not produced by the current build.
  | "unsupported"
  // reserved: not produced by the current build.
  | "execution-failed"
  | "operator-assignment-not-verified"
  | "not-collected";

/** Per-EP node-level execution evidence reported by `executionEvidence()`. */
export interface ExecutionEvidence {
  /** Canonical ONNX Runtime provider name, e.g. `"CoreMLExecutionProvider"`. */
  provider: string;
  /** Classified placement state for this provider. */
  state: EvidenceState;
  /** Node events in the trace, including nodes with no usable provider. 0 when no evidence was collected. */
  totalNodes: number;
  /** Nodes attributed to a specific provider (totalNodes minus unattributed nodes). 0 when no evidence was collected. */
  attributedNodes: number;
  /** Why the evidence is unavailable; empty when the state is a successful placement. */
  reason: string;
}

// ------------------------------------------------------------------------------
// Pixel formats and images
// ------------------------------------------------------------------------------

/** Storage formats `Image` can hold. YUV formats are source-only. */
export type PixelFormat =
  | "gray8"
  | "rgb888"
  | "bgr888"
  | "rgba8888"
  | "bgra8888"
  | "i420"
  | "nv12"
  | "nv21";

export interface ImageSpec {
  width: number;
  height: number;
  format: PixelFormat;
}

/**
 * A decoded image. The pixels live in an aligned native buffer owned by this
 * object; passing the object around costs nothing, copying out costs one pass.
 */
export interface Image extends HybridObject<VisionPlatforms> {
  readonly width: number;
  readonly height: number;
  readonly format: PixelFormat;
  /** 1 for interleaved formats, 2 for NV12/NV21, 3 for I420. */
  readonly planeCount: number;
  /**
   * Tight-packed copy of the pixels in this image's own format, for uploads,
   * saving or handing off to code that is not vision-aware. Not for the hot
   * path: `ImagePipeline.process` consumes the `Image` directly.
   */
  toArrayBuffer(): ArrayBuffer;
}

// ------------------------------------------------------------------------------
// Tensors: the interchange format between vision and core
// ------------------------------------------------------------------------------

/**
 * Tensor element type. P1 preprocessing writes "float32"; the rest exist so the
 * shared structure can carry whatever a session will accept, and are rejected
 * by vision before any work starts.
 */
export type TensorDType =
  | "float32"
  | "float16"
  | "float64"
  | "int8"
  | "uint8"
  | "int16"
  | "uint16"
  | "int32"
  | "uint32"
  | "int64"
  | "bool";
export type TensorLayout = "nchw" | "nhwc";

/**
 * Affine map from the original source image to the model's input tensor,
 * row-major 2x3 in the continuous [0, W] domain:
 * `[sx, 0, tx, 0, sy, ty]`, so `xOut = sx * xSrc + tx`.
 *
 * Detector boxes come back in tensor space; map them with `outputToSource` to
 * draw them on the original frame. The matrix describes what actually ran
 * (crop, letterbox padding, centre crop included), not what was requested.
 */
export interface ImageGeometry {
  sourceWidth: number;
  sourceHeight: number;
  outputWidth: number;
  outputHeight: number;
  /** 6 floats, source -> tensor space. */
  sourceToOutput: number[];
  /** 6 floats, tensor -> source space. */
  outputToSource: number[];
}

/**
 * Plain tensor payload. Structurally identical to core's `TensorInput`, so it
 * can be passed to `session.run({ input: tensor })` with no conversion step.
 * Core reads `shape` / `dtype` / `data` and ignores `geometry`.
 */
export interface ImageTensor {
  shape: number[];
  dtype: TensorDType;
  data: ArrayBuffer;
  /** Present on results; never read by core. */
  geometry?: ImageGeometry;
}

export interface TensorSpec {
  shape: number[];
  dtype: TensorDType;
  layout: TensorLayout;
  byteSize: number;
}

// ------------------------------------------------------------------------------
// Preprocessing configuration
// ------------------------------------------------------------------------------

export type ResizeMode = "stretch" | "fit" | "fill";
export type Interpolation = "nearest" | "bilinear" | "area";
export type AlphaAssociation = "straight" | "premultiplied";
export type AlphaMode = "drop" | "keep" | "premultiply";

/**
 * YUV has no defensible default: camera metadata is routinely lost, and a
 * guessed matrix surfaces as a colour shift rather than as an error. Required
 * whenever the source is I420 / NV12 / NV21.
 */
export type ColorSpace = "bt601" | "bt709";
export type ColorRange = "limited" | "full";

export interface ColorMatrix {
  space: ColorSpace;
  range: ColorRange;
}

/** mean/std live in the post-scale domain, after `x * scale`. */
export interface NormalizeConfig {
  /** Default 1 / 255. */
  scale?: number;
  meanNormalized?: number[];
  stdNormalized?: number[];
}

export interface PipelineOutputSpec {
  width: number;
  height: number;
  /** Interleaved output format, i.e. the channel order stored in the tensor. */
  format: PixelFormat;
  layout?: TensorLayout;
}

export interface CropBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PipelineConfig {
  /**
   * The frames this pipeline will be fed. When given, the plan is compiled once
   * and a frame of a different format or extent is rejected instead of silently
   * recompiling. When omitted, the plan compiles on the first frame — matching
   * the compiled spec — and recompiles whenever that spec changes.
   */
  input?: ImageSpec;
  output: PipelineOutputSpec;
  resizeMode?: ResizeMode;
  interpolation?: Interpolation;
  /** Source-coordinate crop, folded into the geometry; never materialised. */
  crop?: CropBox;
  colorMatrix?: ColorMatrix;
  alphaAssociation?: AlphaAssociation;
  alphaMode?: AlphaMode;
  normalize?: NormalizeConfig;
}

// ------------------------------------------------------------------------------
// Image pipeline
// ------------------------------------------------------------------------------

/**
 * Compile once, process every frame. The plan holds no pixels and no mutable
 * state, so one pipeline may be used concurrently from several JS tasks.
 */
export interface ImagePipeline extends HybridObject<VisionPlatforms> {
  /** Compile (or recompile) the plan. Same contract as `PreprocessPlan::compile`. */
  initialize(config: PipelineConfig): Promise<void>;
  isInitialized(): boolean;
  /** Output tensor spec, known after `initialize`; throws before it. */
  readonly output: TensorSpec;
  /** Allocates a fresh `ArrayBuffer` for the frame. */
  process(image: Image): Promise<ImageTensor>;
  /**
   * Writes into caller-owned storage so a frame loop stops allocating. `dst`
   * must be at least `output.byteSize` bytes; a short buffer is an error, never
   * a silent replacement. One native-to-JS copy still happens — this saves
   * allocation and GC, not the copy.
   */
  processInto(image: Image, dst: ArrayBuffer): Promise<void>;
}

// ------------------------------------------------------------------------------
// Codec
// ------------------------------------------------------------------------------

export type ImageContainer = "jpeg" | "png" | "webp" | "heic" | "unknown";

export type OrientationPolicy = "apply" | "ignore";

export interface DecodeOptions {
  /** Single-plane 8-bit format to decode into. Default: "rgba8888". */
  targetFormat?: PixelFormat;
  /**
   * "apply" honours EXIF orientation and returns the rotated extent; "ignore"
   * returns the stored orientation. Default: "apply".
   */
  orientation?: OrientationPolicy;
  /** JPEG only: decode at 1/N. 1, 2, 4 or 8. Default: 1. */
  scaleDenomHint?: 1 | 2 | 4 | 8;
}

/**
 * Decodes JPEG / PNG / WebP in-process (vendored, reproducible pixels). HEIC is
 * identified here but decoded by the platform layer, whose result is wrapped
 * with `OnnxVision.createImage`.
 */
export interface ImageCodec extends HybridObject<VisionPlatforms> {
  /** Sync; magic-byte sniffing only. */
  identify(bytes: ArrayBuffer): ImageContainer;
  decode(bytes: ArrayBuffer, options?: DecodeOptions): Promise<Image>;
}

// ------------------------------------------------------------------------------
// Detector: the public task facade
// ------------------------------------------------------------------------------

export interface Point {
  x: number;
  y: number;
}

/** A box's reference point: top-left corner or its centre. */
export type BoxOrigin = "top-left" | "center";

/** Width/height box whose x/y follow the `BoxOrigin` used to create it. */
export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Four corners in source pixels, ordered top-left, top-right, bottom-right,
 * bottom-left. It is also a box: `toBox()` returns the axis-aligned extent and
 * `createQuadFromBox()` builds a rectangle from a box.
 */
export interface Quad extends HybridObject<VisionPlatforms> {
  readonly p0: Point;
  readonly p1: Point;
  readonly p2: Point;
  readonly p3: Point;
  /** Flat accessors kept for callers that already use x0..y3. */
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly x3: number;
  readonly y3: number;
  toBox(origin?: BoxOrigin): Box;
}

export interface Keypoint {
  x: number;
  y: number;
  score: number;
  /** COCO or BlazeFace landmark name, e.g. "left_shoulder". */
  name: string;
}

/** One decoded box, in the coordinate space of the image handed in. */
export interface Detection {
  /** Class index in the model's own order; -1 never reaches JavaScript. */
  classId: number;
  /** `labels[classId]` when `labels` was loaded, otherwise an empty string. */
  label: string;
  score: number;
  /** xyxy, already mapped back through the plan's crop and letterbox. */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** Present for `paddle-db`, `document-quad` and `document-mask`. */
  quad?: Quad;
  /** Six landmarks for `blazeface`; seventeen COCO joints for `movenet`. */
  keypoints?: Keypoint[];
}

export interface DetectOptions {
  /** Output carrying the detections; empty means the first output. */
  outputName?: string;
  scoreThreshold?: number;
  iouThreshold?: number;
  maxDetections?: number;
  /** Set when the graph already emits [1, N, 6] rows (YOLOv10-style). */
  endToEnd?: boolean;
  /**
   * Keep only these class ids; omitted or empty keeps every class. Class ids
   * index `labels`, so 2 is "car" only when the model's label list says so.
   * Applied after score filtering, so the cap still counts every box.
   */
  classes?: number[];
}

export type DetectorState = "idle" | "loading" | "ready" | "failed";
export type CoordinateSpace = "normalized" | "pixels";
export type DetectorType =
  | "yolo"
  | "paddle-db"
  | "document-quad"
  | "document-mask"
  | "blazeface"
  | "movenet";

// Session configuration is part of the detector config; it is defined here rather
// than imported so the vision spec has no back-reference to the session spec.
export type OptimizationLevel = "disabled" | "basic" | "extended" | "all";

/** A provider option forwarded verbatim to ONNX Runtime, e.g. QNN's "backend_path". */
export interface ProviderOption {
  key: string;
  value: string;
}

/**
 * Preference order, first entry wins. CPU is appended last when the list does
 * not name it, so an unavailable accelerator degrades instead of failing.
 */
export interface EpPreference {
  name: string;
  required?: boolean;
  options?: ProviderOption[];
}

export interface SessionConfig {
  /** 0 keeps the ONNX Runtime default. Negative values are rejected. */
  intraOpThreads?: number;
  interOpThreads?: number;
  optimization?: OptimizationLevel;
  executionProviders?: EpPreference[];
  /** Optional profiling trace prefix; absent/empty keeps profiling off. */
  profilingFilePrefix?: string;
}

/**
 * The preprocessing half of a detection model. Dimensions and layout default to
 * the model's own input metadata; anything supplied here overrides it.
 */
export interface DetectorInput {
  width: number;
  height: number;
  /** Default "rgb888": what YOLO exports expect. */
  format?: PixelFormat;
  /** Default: inferred from the model input shape. */
  layout?: TensorLayout;
  /** Default "fit": letterbox, so the aspect ratio survives. */
  resizeMode?: ResizeMode;
  interpolation?: Interpolation;
  crop?: CropBox;
  colorMatrix?: ColorMatrix;
  alphaAssociation?: AlphaAssociation;
  alphaMode?: AlphaMode;
  normalize?: NormalizeConfig;
  /** Letterbox fill value in source pixels. Default 114, Ultralytics' convention. */
  padValue?: number;
}

export type DocumentMaskActivation = "auto" | "none" | "sigmoid";
export type DocumentMaskRegion = "all" | "largest";

/** How the BlazeFace classificator head's score is interpreted. */
export type BlazeFaceScoreActivation = "auto" | "sigmoid" | "identity";

/** Decoder options for `blazeface`; only that model reads this group. */
export interface BlazeFaceConfig {
  /**
   * Default "sigmoid": the MediaPipe short-range head emits raw logits, so the
   * score is passed through sigmoid. Set "identity" when the head already emits
   * probabilities; "auto" keeps the legacy max>1 heuristic for unknown exports
   * and should not be used once the format is known.
   */
  activation?: BlazeFaceScoreActivation;
}

/** Decoder options for `document-mask`, mainly for DocTR / DB exports. */
export interface DocumentMaskConfig {
  /** Foreground probability threshold. Default 0.5. */
  threshold?: number;
  /** Default "auto": sigmoid only when the tensor looks like logits. */
  activation?: DocumentMaskActivation;
  /** Default "all": DB text regions are merged into content bounds. */
  region?: DocumentMaskRegion;
}

export interface DetectorConfig {
  /** Model family. Required so a YOLO export is never fed to a DB decoder. */
  type: DetectorType;
  /** Class names in model order; `Detection.label` reads from this. */
  labels?: string[];
  input?: DetectorInput;
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  /** Model input name; empty means the model's first input. */
  inputName?: string;
  /** Detection output name; empty means the first output. */
  outputName?: string;
  /** Defaults for every `detect*` call. */
  scoreThreshold?: number;
  iouThreshold?: number;
  maxDetections?: number;
  endToEnd?: boolean;
  /**
   * Class ids this detector cares about, used as the default for `detect*` and
   * for the camera pipeline stage built from this model. Omitted or empty
   * accepts every class.
   */
  classes?: number[];
  /** "normalized" (default) for [0,1] document corners and MoveNet joints. */
  coordinates?: CoordinateSpace;
  /** Only read by `document-mask`. */
  documentMask?: DocumentMaskConfig;
  /** Only read by `blazeface`. */
  blazeface?: BlazeFaceConfig;
  /** Second output name for a two-head graph. BlazeFace: classificators. */
  auxOutputName?: string;
}

/**
 * One model, one preprocessing plan, one owner.
 *
 * `load*` parses the model and compiles the plan off the JS thread; a detector
 * that has not loaded rejects `detect*` instead of allocating scratch for a
 * model that cannot run. Calling `load*` again swaps the model atomically: a
 * `detect*` already running keeps the session it started with.
 */
export interface Detector extends HybridObject<VisionPlatforms> {
  loadFromFile(path: string, config?: DetectorConfig): Promise<void>;
  loadFromBytes(bytes: ArrayBuffer, config?: DetectorConfig): Promise<void>;
  /** Drops the loaded model; a later load starts from idle. */
  unload(): void;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  readonly state: DetectorState;
  readonly labels: string[];
  /**
   * Handle of this detector as a camera pipeline stage, for
   * `VisionCamera.setPipeline`. The camera package cannot name another package's
   * hybrid types, so a number travels instead of the object. 0 when no model is
   * loaded; a reload returns a new handle, and an installed pipeline keeps
   * running the model it resolved.
   */
  readonly stageHandle: number;
  detectFromFile(path: string, options?: DetectOptions): Promise<Detection[]>;
  detectFromBytes(bytes: ArrayBuffer, options?: DetectOptions): Promise<Detection[]>;
  /** Runs on a decoded frame, so a detector and a recognizer share one decode. */
  detectImage(image: Image, options?: DetectOptions): Promise<Detection[]>;
}

// ------------------------------------------------------------------------------
// OCR
// ------------------------------------------------------------------------------

/** Axis-aligned source-pixel box. Recognition-only OCR consumes these. */
export interface TextRegion {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /**
   * Optional four-corner crop. When present, recognition warps this quad instead
   * of the axis-aligned box, which removes the background a rotated line carries
   * into the bounding rectangle.
   */
  quad?: Quad;
}

/** One recognized line, in the coordinate space of the image handed in. */
export interface TextLine {
  text: string;
  /** Mean CTC confidence over the kept tokens; 0 for an empty line. */
  score: number;
  box: TextRegion;
  /** Rotation applied before recognition: 0, or 180 when the classifier fired. */
  rotation: number;
}

/**
 * PaddleOCR recognition input. The height is the model's fixed line height,
 * normally 48; width is derived from each crop's aspect when the model leaves
 * it dynamic. Normalisation defaults follow PaddleOCR: RGB, x/255, mean and
 * std 0.5.
 */
export interface OcrInput {
  height?: number;
  /** Fixed width. Omit for a dynamic-width model, where each crop gets its own. */
  width?: number;
  /**
   * Upper bound for the width of a dynamic crop; ignored when the model
   * declares a fixed width. Default 4096, minimum 320. A crop whose aspect
   * ratio would exceed it is rejected rather than allocating an arbitrarily
   * wide tensor; raise it explicitly for unusually long lines.
   */
  maxWidth?: number;
  layout?: TensorLayout;
  normalize?: NormalizeConfig;
}

export interface OcrClassifierConfig {
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  /** Classifier input; defaults to 192x48 RGB with 0.5/0.5 normalisation. */
  input?: OcrInput;
  inputName?: string;
  outputName?: string;
  /**
   * Two labels in model order. Default ["0", "180"], PaddleOCR's class order.
   * The second class turns the crop 180 degrees before recognition.
   */
  labels?: string[];
}

export interface OcrConfig {
  /** Dictionary characters in model order, excluding CTC blank. */
  charset: string[];
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  input?: OcrInput;
  inputName?: string;
  outputName?: string;
  /** CTC blank class index. Default 0, which is PaddleOCR's layout. */
  blankIndex?: number;
  /** Set when the graph does not bake softmax in; only affects confidence. */
  softmax?: boolean;
}

/**
 * Recognition-only OCR. Text detection belongs to the caller: pass boxes from
 * a detector, or user-supplied regions. A model that detects internally needs a
 * different output contract and is not this object.
 */
export interface Ocr extends HybridObject<VisionPlatforms> {
  loadFromFile(path: string, config?: OcrConfig): Promise<void>;
  loadFromBytes(bytes: ArrayBuffer, config?: OcrConfig): Promise<void>;
  /**
   * Optional 0/180 classifier, applied per crop before recognition. It is
   * separate from the recogniser so a recogniser reload does not drop it.
   */
  loadClassifierFromFile(path: string, config?: OcrClassifierConfig): Promise<void>;
  loadClassifierFromBytes(bytes: ArrayBuffer, config?: OcrClassifierConfig): Promise<void>;
  /** Drops recognizer and classifier; a later load starts from idle. */
  unload(): void;
  /** Concatenated recognizer + classifier per-EP evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  readonly state: DetectorState;
  readonly classifierState: DetectorState;
  readonly charset: string[];
  readonly classifierLabels: string[];
  /**
   * Handle of this recogniser as a camera pipeline stage. It reads the
   * `detections` a detector wrote and adds `text`; installing it without a
   * detector in front fails the frame instead of guessing a region.
   */
  readonly stageHandle: number;
  recognizeImage(image: Image, boxes: TextRegion[]): Promise<TextLine[]>;
}

export interface Segmentation {
  classId: number;
  label: string;
  score: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  /** Cropped instance mask, one byte per pixel: 255 inside, 0 outside. */
  maskWidth: number;
  maskHeight: number;
  mask: ArrayBuffer;
}

export interface SegmenterConfig {
  labels?: string[];
  input?: DetectorInput;
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  inputName?: string;
  /** Prediction head; empty means the first output. */
  outputName?: string;
  /** Prototype head; empty means the second output. */
  protoOutputName?: string;
  scoreThreshold?: number;
  iouThreshold?: number;
  maskThreshold?: number;
  maxDetections?: number;
  maxMaskExtent?: number;
}

export interface SegmentOptions {
  scoreThreshold?: number;
  iouThreshold?: number;
  maskThreshold?: number;
  maxDetections?: number;
  maxMaskExtent?: number;
}

/** YOLOv8-seg: boxes plus per-instance cropped masks. */
export interface Segmenter extends HybridObject<VisionPlatforms> {
  readonly state: DetectorState;
  /**
   * Handle of this segmenter as a camera pipeline stage. It reads nothing and
   * writes `segments`; masks travel as base64 because the frame context is a
   * JSON value domain, so a 512x512 mask is ~350 kB of characters per instance.
   */
  readonly stageHandle: number;
  loadFromFile(path: string, config?: SegmenterConfig): Promise<void>;
  loadFromBytes(bytes: ArrayBuffer, config?: SegmenterConfig): Promise<void>;
  unload(): void;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  segmentImage(image: Image, options?: SegmentOptions): Promise<Segmentation[]>;
  segmentFromFile(path: string, options?: SegmentOptions): Promise<Segmentation[]>;
  segmentFromBytes(bytes: ArrayBuffer, options?: SegmentOptions): Promise<Segmentation[]>;
}

// ------------------------------------------------------------------------------
// Image embedding
// ------------------------------------------------------------------------------

/** How an embedding head's output is reduced to one vector. */
export type EmbeddingPooling = "none" | "mean" | "cls";

export interface EmbeddingOutputConfig {
  /** Output carrying the embedding; empty means the model's first output. */
  outputName?: string;
  /**
   * "none" (default) accepts a flat `[1, D]` / `[D]` tensor. "mean" averages
   * the spatial axes of NCHW/NHWC, or the token axis of `[1, N, C]`. "cls"
   * selects token 0 of `[1, N, C]`.
   */
  pooling?: EmbeddingPooling;
  /** Channel order for "mean" on a 4-D output. Default "nchw". */
  layout?: TensorLayout;
  /** Expected vector length; a mismatch is rejected after the first run. */
  dimensions?: number;
  /** L2-normalize the result. Default true: cosine similarity is a dot product. */
  normalize?: boolean;
}

export interface EmbedderConfig {
  /** Embedding models resize rather than letterbox; default mode is "stretch". */
  input?: DetectorInput;
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  /** Upper bound for one batch run; default 8. Only dynamic-batch models batch. */
  maxBatchSize?: number;
  inputName?: string;
  output?: EmbeddingOutputConfig;
}

/** One float32 vector. Never empty, never contains NaN or infinity. */
export interface Embedding {
  dimensions: number;
  /** Float32, row-major, L2-normalized unless `output.normalize` is false. */
  data: ArrayBuffer;
}

/**
 * Generic image-to-vector model: ResNet, CLIP vision tower, ArcFace backbone.
 * Cosine similarity, thresholds and galleries stay in JavaScript.
 */
export interface ImageEmbedder extends HybridObject<VisionPlatforms> {
  /**
   * Handle of this embedder as a camera pipeline stage. It reads nothing and
   * writes `embedding`, one vector per frame — no crop, the model sees the
   * frame.
   */
  readonly stageHandle: number;
  loadFromFile(path: string, config?: EmbedderConfig): Promise<void>;
  loadFromBytes(bytes: ArrayBuffer, config?: EmbedderConfig): Promise<void>;
  readonly state: DetectorState;
  /** Drops the loaded model; a later load starts from idle. */
  unload(): void;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  readonly dimensions: number;
  embedImage(image: Image): Promise<Embedding>;
  /**
   * One vector per image, preserving order. Requires a dynamic-batch model;
   * fixed-batch models reject this call even when given a single image.
   */
  embedImages(images: Image[]): Promise<Embedding[]>;
  embedFromFile(path: string): Promise<Embedding>;
  embedFromBytes(bytes: ArrayBuffer): Promise<Embedding>;
}

// ------------------------------------------------------------------------------
// Face recognition
// ------------------------------------------------------------------------------

/**
 * One face to embed. With five landmarks the crop is similarity-aligned to the
 * ArcFace template; with a box only, the box is scaled to the model input.
 * Landmarks: left eye, right eye, nose, left mouth corner, right mouth corner.
 */
export interface FaceRegion {
  landmarks?: Point[];
  /** Axis-aligned fallback; used when `landmarks` is absent or not length 5. */
  box?: Box;
}

export interface FaceRecognizerConfig {
  /** Defaults: model input extent, "stretch", RGB, mean/std 0.5 after x/255. */
  input?: DetectorInput;
  session?: SessionConfig;
  /** Shorthand for a single execution provider, e.g. "coreml" or "qnn".
   * Ignored when `session.executionProviders` is set; use that list for
   * provider options or multi-provider fallback. */
  provider?: string;
  /** Upper bound for one multi-face run; default 8. Dynamic-batch models only. */
  maxBatchSize?: number;
  inputName?: string;
  output?: EmbeddingOutputConfig;
}

/**
 * Face embedding built on ImageEmbedder. Alignment and the model live here;
 * matching, thresholds and the face gallery are caller-side.
 */
export interface FaceRecognizer extends HybridObject<VisionPlatforms> {
  /**
   * Handle of this recogniser as a camera pipeline stage. It reads
   * `detections` and writes `faces`; regions are passed as boxes, because
   * BlazeFace's six keypoints are not the five points this model crops with.
   */
  readonly stageHandle: number;
  loadFromFile(path: string, config?: FaceRecognizerConfig): Promise<void>;
  loadFromBytes(bytes: ArrayBuffer, config?: FaceRecognizerConfig): Promise<void>;
  readonly state: DetectorState;
  /** Drops the loaded model; a later load starts from idle. */
  unload(): void;
  /** Node-level per-EP execution evidence; finishes profiling first. */
  executionEvidence(): ExecutionEvidence[];
  readonly dimensions: number;
  recognizeImage(image: Image, faces: FaceRegion[]): Promise<Embedding[]>;
  recognizeFromFile(path: string, faces: FaceRegion[]): Promise<Embedding[]>;
  recognizeFromBytes(bytes: ArrayBuffer, faces: FaceRegion[]): Promise<Embedding[]>;
}

export interface RectifyOptions {
  /** Defaults to the quad's longer horizontal edge, floored to 1. */
  width?: number;
  /** Defaults to the quad's longer vertical edge, floored to 1. */
  height?: number;
}

// ------------------------------------------------------------------------------
// Module
// ------------------------------------------------------------------------------

/** Shared Nitro module, created with `getOnnxVision()`. */
export interface OnnxVision extends HybridObject<VisionPlatforms> {
  /** A detector that owns its session, plan and label table. */
  createDetector(): Detector;
  /** Construct a quad from four points, validated and finite. */
  createQuad(points: Point[]): Quad;
  /** Build an axis-aligned rectangle; `origin` says whether x/y is top-left or centre. */
  createQuadFromBox(box: Box, origin?: BoxOrigin): Quad;
  /** Recognition-only OCR that owns its session, plan and charset. */
  createOcr(): Ocr;
  /** YOLOv8-seg mask segmenter. */
  createSegmenter(): Segmenter;
  /** Generic image-to-vector model; owns its session and preprocessing plan. */
  createImageEmbedder(): ImageEmbedder;
  /** ArcFace-style face embedder with five-point alignment and box fallback. */
  createFaceRecognizer(): FaceRecognizer;
  /**
   * Project the document quad to a rectified RGB888 image. The output format is
   * fixed; convert elsewhere if the caller needs another layout.
   */
  rectifyDocument(image: Image, quad: Quad, options?: RectifyOptions): Promise<Image>;
  /** Decode once; the returned Image handle keeps the pixels native. */
  decodeFromFile(path: string): Promise<Image>;
  decodeFromBytes(bytes: ArrayBuffer): Promise<Image>;
  /** Native library version. */
  readonly version: string;
}
