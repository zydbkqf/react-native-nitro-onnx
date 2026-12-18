/** Failure taxonomy shared with the native `Error::Code` enum. */
export type ErrorCode = "invalid_argument" | "unsupported_format" | "unsupported_operation" | "decode_failed" | "out_of_memory" | "internal" | "timeout" | "cancelled";
/** A rejected vision call. `code` classifies the failure; `message` says why. */
export declare class VisionError extends Error {
    readonly code: ErrorCode;
    constructor(code: ErrorCode, message: string);
}
/** Catches a promise rejection and rethrows it as a `VisionError` when coded. */
export declare function asVisionRejection<T>(promise: Promise<T>): Promise<T>;
