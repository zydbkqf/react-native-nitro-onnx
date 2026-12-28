// ------------------------------------------------------------------------------
// TokenIdBatch validation for the ids entry points.
//
// The native side validates too, but a wrong shape there can only be reported
// after a round trip on the worker thread; catching it here keeps the message
// pointing at the argument the caller passed (design §8.10).
// ------------------------------------------------------------------------------

import type { TokenIdBatch } from "../specs/OnnxText.nitro";
import { TextError } from "./errors.js";

function assertRectangle(rows: unknown, width: number, where: string): number[][] {
  if (!Array.isArray(rows)) throw new TextError("INVALID_INPUT", `batch.${where} must be an array of rows`);
  if (rows.length === 0) throw new TextError("INVALID_INPUT", `batch.${where} must hold at least one row`);
  for (const row of rows) {
    if (!Array.isArray(row) || row.length !== width) {
      throw new TextError("INVALID_INPUT", `batch.${where} rows must all be ${width} long`);
    }
  }
  return rows as number[][];
}

/**
 * Checks the shared rectangle and, when `requiresSpans` is set, the fields the
 * ner / pos ids path cannot work without: `texts` (results are slices of it),
 * `wordIds` (word aggregation) and `offsets` (UTF-16 spans).
 */
export function assertIdBatch(batch: TokenIdBatch, requiresSpans: boolean): void {
  if (batch == null || typeof batch !== "object") throw new TypeError("batch must be an object");

  const ids = batch.ids as unknown;
  if (!Array.isArray(ids) || ids.length === 0) {
    throw new TextError("INVALID_INPUT", "batch.ids must hold at least one row");
  }
  const width = Array.isArray(ids[0]) ? ids[0].length : 0;
  if (width === 0) throw new TextError("INVALID_INPUT", "batch.ids rows must not be empty");
  const rows = assertRectangle(ids, width, "ids");

  if (batch.attentionMask != null) assertRectangle(batch.attentionMask, width, "attentionMask");

  if (!requiresSpans) return;

  if (batch.texts == null) {
    throw new TextError("INVALID_INPUT", "batch.texts is required: entities and tags are slices of the input");
  }
  if (batch.texts.length !== rows.length) {
    throw new TextError("INVALID_INPUT", `batch.texts must hold ${rows.length} rows, got ${batch.texts.length}`);
  }
  if (batch.wordIds == null) {
    throw new TextError("INVALID_INPUT", "batch.wordIds is required: ner / pos aggregate per word");
  }
  assertRectangle(batch.wordIds, width, "wordIds");
  if (batch.offsets == null) {
    throw new TextError("INVALID_INPUT", "batch.offsets is required: ner / pos return UTF-16 spans");
  }
  const expected = rows.length * width * 2 * 4;
  if (batch.offsets.byteLength !== expected) {
    throw new TextError(
      "INVALID_INPUT",
      `batch.offsets must be an int32 buffer shaped [${rows.length}, ${width}, 2] (${expected} bytes)`,
    );
  }
}
