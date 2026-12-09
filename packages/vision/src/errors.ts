// ------------------------------------------------------------------------------
// Structured error contract for @react-native-nitro-onnx/vision.
//
// The Nitro bridge converts a C++ exception to a plain JSError carrying only its
// message, so the native code travels on the wire as a stable prefix:
// `nv::<code>: <message>`. The JS entry surface parses that prefix and rethrows a
// `VisionError` that exposes `code` for callers to branch on.
// ------------------------------------------------------------------------------

/** Failure taxonomy shared with the native `Error::Code` enum. */
export type ErrorCode =
  | "invalid_argument"
  | "unsupported_format"
  | "unsupported_operation"
  | "decode_failed"
  | "out_of_memory"
  | "internal"
  | "timeout"
  | "cancelled";

const WIRE_PREFIX = /^nv::([a-z_]+): /;

const ERROR_CODES: ReadonlySet<ErrorCode> = new Set([
  "invalid_argument",
  "unsupported_format",
  "unsupported_operation",
  "decode_failed",
  "out_of_memory",
  "internal",
  "timeout",
  "cancelled",
]);

/** A rejected vision call. `code` classifies the failure; `message` says why. */
export class VisionError extends Error {
  readonly code: ErrorCode;

  constructor(code: ErrorCode, message: string) {
    super(message);
    this.name = "VisionError";
    this.code = code;
  }
}

function isErrorCode(value: string): value is ErrorCode {
  return ERROR_CODES.has(value as ErrorCode);
}

/**
 * Normalizes a rejection into a `VisionError` when the native wire prefix is
 * present. Anything else is returned untouched, so a plain `Error` from outside
 * the module keeps its identity. Internal to the JS entry surface.
 */
function wrapError(error: unknown): unknown {
  if (error instanceof VisionError) {
    return error;
  }
  if (error instanceof Error) {
    const match = WIRE_PREFIX.exec(error.message);
    if (match !== null && isErrorCode(match[1])) {
      const message = error.message.slice(match[0].length);
      return new VisionError(match[1], message);
    }
  }
  return error;
}

/** Catches a promise rejection and rethrows it as a `VisionError` when coded. */
export function asVisionRejection<T>(promise: Promise<T>): Promise<T> {
  return promise.catch((error) => {
    throw wrapError(error);
  });
}
