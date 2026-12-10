/** True when every surrogate in the string is part of a valid pair. */
export declare function isWellFormed(value: string): boolean;
/** Throws INVALID_UNICODE_INPUT for a lone surrogate; `where` names the argument. */
export declare function assertWellFormed(value: string, where: string): void;
/** Same check over an array, reporting the offending index. */
export declare function assertWellFormedList(values: string[], where: string): void;
