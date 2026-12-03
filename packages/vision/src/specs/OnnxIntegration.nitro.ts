// ------------------------------------------------------------------------------
// Nitro TypeScript specifications for @react-native-nitro-onnx/integration.
//
// The only module that owns a session and a preprocessor at the same time, so it
// is the only place a frame can go from pixels to logits without JavaScript
// holding the intermediate tensor.
//
// This exists because the JavaScript chain could not be made cheap: `process()`
// resolves through the promise queue, the tensor reaches JS as an ArrayBuffer,
// and `session.run()` has to hand it back. Every one of those hops is a boundary
// this call removes.
// ------------------------------------------------------------------------------

import type { HybridObject } from "react-native-nitro-modules";
import type { Session } from "./OnnxSession.nitro";
import type { TensorDType } from "./OnnxVision.nitro";
import type { Image, ImagePipeline } from "./OnnxVision.nitro";

/** Both platforms implement this in C++. */
export type IntegrationPlatforms = { ios: "c++"; android: "c++" };

/** One model output, already the shape `session.run` returns to JavaScript. */
export interface RunOutput {
  /** Name the model metadata gives this output. */
  name: string;
  dtype: TensorDType;
  shape: number[];
  /** The output bytes. One copy: ONNX Runtime's memory is not handed to JS. */
  data: ArrayBuffer;
}

export interface RunOnImageResult {
  outputs: RunOutput[];
}

/** One decoded box, in the coordinate space of the image handed in. */
export interface Detection {
  /** Class index in the model's own order; -1 never reaches JavaScript. */
  classId: number;
  score: number;
  /** xyxy, already mapped back through the pipeline's crop and letterbox. */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface DetectOptions {
  /** Empty means the model's first input. */
  inputName?: string;
  /** Empty means every output in metadata order. */
  outputNames?: string[];
  /** Output carrying the detections; empty means the first one. */
  outputName?: string;
  scoreThreshold?: number;
  iouThreshold?: number;
  maxDetections?: number;
  /** Set when the graph already emits [1, N, 6] rows (YOLOv10-style). */
  endToEnd?: boolean;
}

export interface OnnxIntegration extends HybridObject<IntegrationPlatforms> {
  /**
   * Preprocess `image` with `pipeline`, run it through `session`, and return
   * the model's outputs — one native call, no tensor in between.
   *
   * `inputName` empty means the model's first input. `outputNames` empty means
   * every output in metadata order. Rejects when the pipeline output disagrees
   * with the model input's shape or dtype, when the image's pixels cannot be
   * read where they lie, or when ONNX Runtime itself fails; a resolved result
   * means every output is filled.
   */
  run(
    session: Session,
    pipeline: ImagePipeline,
    image: Image,
    inputName: string,
    outputNames: string[],
  ): Promise<RunOnImageResult>;

  /**
   * The same one-call frame path, ending in decoded YOLO boxes instead of raw
   * tensors: preprocess, run, borrow the output as a tensor view, decode.
   *
   * Boxes are in the coordinate space of `image` and sorted best first, capped
   * at `maxDetections`. Rejects on the same conditions as `run`, plus a model
   * layer rejection (wrong rank, ambiguous layout, out-of-range class id).
   */
  detectYolo(
    session: Session,
    pipeline: ImagePipeline,
    image: Image,
    options: DetectOptions,
  ): Promise<Detection[]>;
}
