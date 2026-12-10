import type { TokenIdBatch } from "../specs/OnnxText.nitro";
/**
 * Checks the shared rectangle and, when `requiresSpans` is set, the fields the
 * ner / pos ids path cannot work without: `texts` (results are slices of it),
 * `wordIds` (word aggregation) and `offsets` (UTF-16 spans).
 */
export declare function assertIdBatch(batch: TokenIdBatch, requiresSpans: boolean): void;
