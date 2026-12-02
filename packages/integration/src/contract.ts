// ------------------------------------------------------------------------------
// The input contract, in JavaScript.
//
// Mirrors nitro_onnx::integration::checkImageInput field for field, with the
// same wording in describe(): the same mismatch must read the same whether it
// came from the native path or from this pre-flight. The pre-flight matters
// because `ImagePipeline.process` spends a full tensor copy (4.9 MB at 640x640)
// before ONNX Runtime would report the mismatch.
//
// Deliberately dependency-free: no package imports, so it can be compiled and
// tested without a React Native install. runOnImage.ts asserts that the dtype
// union here still equals the ones vision and session declare.
// ------------------------------------------------------------------------------

/** Same 11 members, same order, as vision's and session's TensorDType. */
export type DType =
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

/** Same members as the native enum, so a message or a test reads the same. */
export type InputIssue = "none" | "dtype" | "rank" | "dimension" | "layout" | "batchTooSmall";

export interface InputCheck {
  issue: InputIssue;
  dimension: number;
  expected: number;
  actual: number;
}

export interface TensorLike {
  shape: number[];
  dtype: DType;
}

export interface ModelInputLike {
  name: string;
  shape: number[];
  dtype: DType;
}

const ok: InputCheck = { issue: "none", dimension: 0, expected: 0, actual: 0 };

export function formatShape(shape: number[]): string {
  return `[${shape.join(",")}]`;
}

/** True when two shapes hold the same sizes in a different order. */
function isPermutationOf(a: number[], b: number[]): boolean {
  if (a.length !== b.length || a.length < 2) {
    return false;
  }
  const left = [...a].sort((x, y) => x - y);
  const right = [...b].sort((x, y) => x - y);
  return left.every((value, i) => value === right[i]) && a.some((value, i) => value !== b[i]);
}

/**
 * Compares what the plan produced with what the model declares. A declared
 * dimension of -1 is dynamic and accepts the produced size; nothing broadcasts,
 * pads or infers a batch.
 */
export function checkModelInput(tensor: TensorLike, input: ModelInputLike): InputCheck {
  if (tensor.dtype !== input.dtype) {
    return { issue: "dtype", dimension: 0, expected: 0, actual: 0 };
  }
  if (input.shape.length !== tensor.shape.length) {
    return {
      issue: "rank",
      dimension: 0,
      expected: input.shape.length,
      actual: tensor.shape.length,
    };
  }

  for (let axis = 0; axis < tensor.shape.length; axis += 1) {
    const declared = input.shape[axis];
    if (declared < 0) {
      continue;
    }
    const produced = tensor.shape[axis];
    if (axis === 0 && declared > produced) {
      return { issue: "batchTooSmall", dimension: 0, expected: declared, actual: produced };
    }
    if (declared !== produced) {
      // NCHW against NHWC keeps every size and gets every axis wrong; saying
      // "axis 1: 640 vs 3" would send the reader looking for a resize bug.
      const issue: InputIssue = isPermutationOf(tensor.shape, input.shape) ? "layout" : "dimension";
      return { issue, dimension: axis, expected: declared, actual: produced };
    }
  }
  return ok;
}

export function describeMismatch(check: InputCheck, tensor: TensorLike, input: ModelInputLike): string {
  const head =
    `input '${input.name}' declares ${formatShape(input.shape)} ${input.dtype}; ` +
    `the plan produces ${formatShape(tensor.shape)} ${tensor.dtype}`;
  switch (check.issue) {
    case "none":
      return head;
    case "dtype":
    case "rank":
      return `${head} (${check.issue} differs)`;
    case "dimension":
      return `${head} (axis ${check.dimension}: ${check.expected} vs ${check.actual})`;
    case "layout":
      return (
        `${head} (the shapes are permutations of each other, so the layouts disagree, ` +
        `not the sizes: axis ${check.dimension} has ${check.expected} vs ${check.actual})`
      );
    case "batchTooSmall":
      return `${head} (batch: the model needs ${check.expected}, one image provides ${check.actual})`;
  }
}
