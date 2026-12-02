// ------------------------------------------------------------------------------
// The native chain: one call, from pixels to logits.
//
// `runOnImage` (the JavaScript face) has to resolve the preprocessed tensor
// through the bridge before a session sees it. This entry point hands both
// objects to native code and never materialises the tensor, which is the whole
// reason the integration package has a Nitro module.
// ------------------------------------------------------------------------------

import type { Image, ImagePipeline } from "@react-native-nitro-onnx/vision";
import type { Session } from "@react-native-nitro-onnx/session";

import { getOnnxIntegration } from "./index.js";
import type { RunOnImageResult } from "./specs/OnnxIntegration.nitro.js";

export interface NativeRunOnImageOptions {
  /** Empty means the model's first input. */
  inputName?: string;
  /** Empty means every output, in metadata order. */
  outputNames?: string[];
}

/**
 * Preprocess `image` with `pipeline`, infer it through `session`, and return the
 * outputs — without the intermediate tensor ever becoming a JavaScript value.
 *
 * Rejects when the pipeline output disagrees with the model input, when the image
 * was not created by the vision package, or when ONNX Runtime fails. Each call
 * allocates its own scratch tensor, so concurrent frames are safe.
 */
export async function runOnImageNative(
  session: Session,
  pipeline: ImagePipeline,
  image: Image,
  options: NativeRunOnImageOptions = {},
): Promise<RunOnImageResult> {
  return await getOnnxIntegration().run(
    session,
    pipeline,
    image,
    options.inputName ?? "",
    options.outputNames ?? [],
  );
}
