// Surrogate well-formedness: the JS wrapper is the only place a lone surrogate
// can be reported, since JSI strings already normalize by the time the C++ sees
// them. These cases are pure string checks under node:test.

import assert from "node:assert/strict";
import { test } from "node:test";

import { TextError } from "../lib/internal/errors.js";
import { assertWellFormed, assertWellFormedList, isWellFormed } from "../lib/internal/unicode.js";

test("plain BMP text is well formed", () => {
  assert.equal(isWellFormed("Hello, 世界!"), true);
});

test("a paired supplementary surrogate is well formed", () => {
  // U+1F600 grinning face, surrogate pair D83D DE00.
  assert.equal(isWellFormed("ok \uD83D\uDE00 done"), true);
});

test("a lone high surrogate is rejected", () => {
  assert.equal(isWellFormed("trailing \uD83D"), false);
});

test("a lone low surrogate is rejected", () => {
  assert.equal(isWellFormed("leading \uDE00 x"), false);
});

test("a high surrogate not followed by a low surrogate is rejected", () => {
  assert.equal(isWellFormed("\uD83D a"), false);
});

test("assertWellFormed throws INVALID_UNICODE_INPUT with the argument name", () => {
  let err;
  assert.throws(
    () => assertWellFormed("\uD83D", "text"),
    (e) => {
      err = e;
      return e instanceof TextError;
    },
  );
  assert.equal(err.code, "INVALID_UNICODE_INPUT");
  assert.match(err.message, /text/);
});

test("assertWellFormedList reports the offending index", () => {
  let err;
  assert.throws(
    () => assertWellFormedList(["fine", "\uDE00"], "sentences"),
    (e) => {
      err = e;
      return e instanceof TextError;
    },
  );
  assert.equal(err.code, "INVALID_UNICODE_INPUT");
  assert.equal(err.index, 1);
  assert.match(err.message, /sentences\[1\]/);
});

test("assertWellFormedList passes a well formed list", () => {
  assert.doesNotThrow(() => assertWellFormedList(["a", "b \uD83D\uDE00"], "sentences"));
});
