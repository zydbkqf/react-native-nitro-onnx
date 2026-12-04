/** Failure taxonomy shared with the native `Error::Code` enum. */
export type ErrorCode = "invalid_argument" | "unsupported_format" | "unsupported_operation" | "decode_failed" | "out_of_memory" | "internal";
/** A rejected vision call. `code` classifies the failure; `message` says why. */
export declare class VisionError extends Error {
    readonly code: ErrorCode;
    constructor(code: ErrorCode, message: string);
}
/**
 * Normalizes a rejection into a `VisionError` when the native wire prefix is
 * present. Anything else is returned untouched, so a plain `Error` from outside
 * the module keeps its identity.
 */
export declare function wrapError(error: unknown): unknown;
/** Catches a promise rejection and rethrows it as a `VisionError` when coded. */
export declare function asVisionRejection<T>(promise: Promise<T>): Promise<T>;
