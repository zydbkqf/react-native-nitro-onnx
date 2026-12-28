// Covering assertIdBatch: the ids-entry rectangle and the optional ner/pos span
// fields. A shape caught here names the caller's argument instead of failing on
// the worker thread; these cases are pure JS, so they run under node:test.

import assert from "node:assert/strict";
import { test } from "node:test";

import { TextError } from "../lib/internal/errors.js";
import { assertIdBatch } from "../lib/internal/idBatch.js";

function offsetsBuffer(rows, width) {
  return new ArrayBuffer(rows * width * 2 * 4);
}

test("non-span batch accepts a rectangle and a matching mask", () => {
  const batch = {
    ids: [[1, 2], [3, 4]],
    attentionMask: [[1, 1], [1, 0]],
  };
  assert.doesNotThrow(() => assertIdBatch(batch, false));
});

test("rejects a non-array batch", () => {
  assert.throws(() => assertIdBatch(null, false), TypeError);
});

test("rejects an empty ids rectangle", () => {
  assert.throws(
    () => assertIdBatch({ ids: [] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("rejects jagged ids rows", () => {
  assert.throws(
    () => assertIdBatch({ ids: [[1, 2], [3]] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("rejects a mask row whose width disagrees with ids", () => {
  assert.throws(
    () => assertIdBatch({ ids: [[1, 2]], attentionMask: [[1]] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("rejects a non-integer or negative id", () => {
  assert.throws(
    () => assertIdBatch({ ids: [[1.5]] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
  assert.throws(
    () => assertIdBatch({ ids: [[-1]] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("rejects a mask value that is not 0 or 1", () => {
  assert.throws(
    () => assertIdBatch({ ids: [[1]], attentionMask: [[2]] }, false),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("wordIds allow the -1 non-word sentinel", () => {
  const batch = {
    ids: [[1, 2]],
    texts: ["hi"],
    wordIds: [[-1, 0]],
    offsets: offsetsBuffer(1, 2),
  };
  assert.doesNotThrow(() => assertIdBatch(batch, true));
});

test("wordIds reject a value below -1", () => {
  assert.throws(
    () =>
      assertIdBatch({
        ids: [[1, 2]],
        texts: ["hi"],
        wordIds: [[-2, 0]],
        offsets: offsetsBuffer(1, 2),
      }, true),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT",
  );
});

test("span batch requires texts", () => {
  const batch = { ids: [[1, 2]], wordIds: [[-1, 0]], offsets: offsetsBuffer(1, 2) };
  assert.throws(
    () => assertIdBatch(batch, true),
    (e) => e instanceof TextError && e.message.includes("texts"),
  );
});

test("span batch rejects a texts row count that disagrees", () => {
  const batch = {
    ids: [[1, 2], [3, 4]],
    texts: ["only one"],
    wordIds: [[-1, 0], [-1, 0]],
    offsets: offsetsBuffer(2, 2),
  };
  assert.throws(
    () => assertIdBatch(batch, true),
    (e) => e instanceof TextError && e.message.includes("texts"),
  );
});

test("span batch rejects a non-array texts value", () => {
  const batch = {
    ids: [[1, 2]],
    texts: "not an array",
    wordIds: [[-1, 0]],
    offsets: offsetsBuffer(1, 2),
  };
  assert.throws(
    () => assertIdBatch(batch, true),
    (e) => e instanceof TextError && e.code === "INVALID_INPUT" && e.message.includes("array"),
  );
});

test("span batch requires wordIds", () => {
  const batch = { ids: [[1, 2]], texts: ["hi"], offsets: offsetsBuffer(1, 2) };
  assert.throws(
    () => assertIdBatch(batch, true),
    (e) => e instanceof TextError && e.message.includes("wordIds"),
  );
});

test("span batch rejects an offsets buffer of the wrong size", () => {
  const batch = {
    ids: [[1, 2]],
    texts: ["hi"],
    wordIds: [[-1, 0]],
    offsets: new ArrayBuffer(8),
  };
  assert.throws(
    () => assertIdBatch(batch, true),
    (e) => e instanceof TextError && e.message.includes("offsets"),
  );
});

test("span batch accepts a complete valid rectangle", () => {
  const batch = {
    ids: [[1, 2]],
    texts: ["hi"],
    wordIds: [[-1, 0]],
    offsets: offsetsBuffer(1, 2),
  };
  assert.doesNotThrow(() => assertIdBatch(batch, true));
});
