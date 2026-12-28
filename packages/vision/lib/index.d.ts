import type { OnnxVision } from "./specs/OnnxVision.nitro.js";
export type { ErrorCode } from "./errors.js";
export { VisionError } from "./errors.js";
export type { VisionPlatforms, PixelFormat, ImageSpec, Image, TensorLayout, ResizeMode, Interpolation, AlphaAssociation, AlphaMode, ColorSpace, ColorRange, ColorMatrix, NormalizeConfig, CropBox, OptimizationLevel, ProviderOption, EpPreference, SessionConfig, DetectorInput, DetectorConfig, DetectorState, DetectorType, DocumentMaskActivation, DocumentMaskRegion, DocumentMaskConfig, Detection, Keypoint, Point, Box, BoxOrigin, Quad, CoordinateSpace, DetectOptions, Detector, Segmentation, SegmenterConfig, SegmentOptions, Segmenter, RectifyOptions, TextRegion, TextLine, OcrInput, OcrConfig, OcrClassifierConfig, Ocr, EmbeddingPooling, EmbeddingOutputConfig, EmbedderConfig, Embedding, ImageEmbedder, FaceRegion, FaceRecognizerConfig, FaceRecognizer, EvidenceState, ExecutionEvidence, OnnxVision, } from "./specs/OnnxVision.nitro.js";
/** The shared module: everything else hangs off it. */
export declare function getOnnxVision(): OnnxVision;
