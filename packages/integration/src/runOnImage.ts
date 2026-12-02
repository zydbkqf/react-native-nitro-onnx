// ------------------------------------------------------------------------------
// runOnImage, assembled in JavaScript.
//
// The native path could call core::Session and the preprocessor in one go, but
// that would require the session object to hand its core handle across a package
// boundary. Composing here costs one extra tensor copy (native -> ArrayBuffer,
// then ArrayBuffer -> native staging) and buys back a cross-package ABI contract
// that nothing else in the project needs yet.
// ------------------------------------------------------------------------------

import type {
  Image,
  ImagePipeline,
  TensorDType as VisionDType,
} from "@react-native-nitro-onnx/vision";
import type {
  Session,
  TensorData,
  TensorDType as SessionDType,
  TensorInfo,
} from "@react-native-nitro-onnx/session";

import { checkModelInput, describeMismatch, type DType } from "./contract.js";

export interface RunOnImageOptions {
  /** Empty means the model's first input; any other name must match it. */
  inputName?: string;
}

// The contract module keeps its own dtype union so it can be compiled without a
// React Native install. These assertions turn a drift between the three unions
// into a compile error instead of a runtime surprise.
type AssertAssignable<From, To> = [From] extends [To] ? true : false;
const visionDtypeAssignable: AssertAssignable<VisionDType, DType> = true;
const sessionDtypeAssignable: AssertAssignable<SessionDType, DType> = true;
const contractDtypeAssignable: AssertAssignable<DType, VisionDType> = true;
void visionDtypeAssignable;
void sessionDtypeAssignable;
void contractDtypeAssignable;

function resolveInput(session: Session, options: RunOnImageOptions): TensorInfo {
  const inputs = session.inputs;
  if (inputs.length === 0) {
    throw new Error("model declares no inputs; runOnImage has nothing to feed");
  }
  if (inputs.length > 1) {
    throw new Error(
      `model declares ${inputs.length} inputs; runOnImage drives exactly one, ` +
        "use Session.run for the rest",
    );
  }
  const input = inputs[0];
  if (options.inputName !== undefined && options.inputName !== input.name) {
    throw new Error(
      `input '${options.inputName}' is not declared by the model; ` +
        `the only input is '${input.name}'`,
    );
  }
  return input;
}

/**
 * Preprocess one frame and run the model on it.
 *
 * The plan's output spec is checked against the model's declared input before a
 * pixel is touched: a mismatch is an error here, not an ONNX Runtime complaint
 * after a full tensor copy.
 */
export async function runOnImage(
  pipeline: ImagePipeline,
  session: Session,
  image: Image,
  options: RunOnImageOptions = {},
): Promise<TensorData[]> {
  if (!pipeline.isInitialized()) {
    throw new Error("ImagePipeline is not initialized; call initialize(config) first");
  }
  const input = resolveInput(session, options);

  const spec = pipeline.output;
  const preflight = checkModelInput(spec, input);
  if (preflight.issue !== "none") {
    throw new Error(describeMismatch(preflight, spec, input));
  }

  const tensor = await pipeline.process(image);

  // The spec is what the caller was promised. If the produced tensor disagrees,
  // the plan is lying and the model would silently receive the wrong numbers.
  if (tensor.shape.length !== spec.shape.length) {
    throw new Error(
      `ImagePipeline produced rank ${tensor.shape.length} for a spec of rank ${spec.shape.length}`,
    );
  }
  for (let axis = 0; axis < spec.shape.length; axis += 1) {
    if (spec.shape[axis] >= 0 && tensor.shape[axis] !== spec.shape[axis]) {
      throw new Error(
        `ImagePipeline produced ${tensor.shape[axis]} on axis ${axis}, spec says ${spec.shape[axis]}`,
      );
    }
  }

  // TensorData is { name, dtype, shape, data } and ImageTensor is
  // { shape, dtype, data, geometry }: adding the model's input name keeps the
  // buffer by reference, so no pixels are copied here.
  return session.run([
    { name: input.name, dtype: tensor.dtype, shape: tensor.shape, data: tensor.data },
  ]);
}
