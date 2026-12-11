// The JS half of the wire error contract (P2-gaps §5.4).
//
// cpp/TextErrors.def is the single list: the C++ enum and its name table are
// generated from it, and this test checks that src/internal/errors.ts declares
// exactly the same codes. Either side gaining a code alone fails here, which is
// the point — a new code that only exists in TypeScript cannot be raised, and
// one that only exists in C++ reaches callers as an untyped Error.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { TEXT_ERROR_CODES, TextError, toTextError } from "../lib/internal/errors.js";

const defUrl = new URL("../cpp/TextErrors.def", import.meta.url);

function readDefCodes() {
  const source = readFileSync(defUrl, "utf8");
  const codes = [];
  for (const line of source.split("\n")) {
    const match = /^NITRO_TEXT_ERROR_CODE\(\s*\w+\s*,\s*"([A-Z0-9_]+)"\s*\)$/.exec(line.trim());
    if (match != null) codes.push(match[1]);
  }
  return codes;
}

test("TextErrors.def and TEXT_ERROR_CODES declare the same codes", () => {
  const native = readDefCodes();
  assert.ok(native.length >= 30, `parsed ${native.length} codes from the .def file`);
  assert.deepEqual([...native].sort(), [...TEXT_ERROR_CODES].sort());
});

test("neither list repeats a code", () => {
  const native = readDefCodes();
  assert.equal(new Set(native).size, native.length, "duplicate wire name in TextErrors.def");
  assert.equal(new Set(TEXT_ERROR_CODES).size, TEXT_ERROR_CODES.length, "duplicate entry in TEXT_ERROR_CODES");
});

test("every declared code survives the native message round trip", () => {
  for (const code of TEXT_ERROR_CODES) {
    const parsed = toTextError(new Error(`${code}: something happened`));
    assert.ok(parsed instanceof TextError, `${code} should parse into a TextError`);
    assert.equal(parsed.code, code);
    assert.equal(parsed.message, "something happened");
  }
});

test("a detail keeps its own colons", () => {
  const parsed = toTextError(new Error("INPUT_TOO_LONG: sample 3: 512 > 128"));
  assert.ok(parsed instanceof TextError);
  assert.equal(parsed.code, "INPUT_TOO_LONG");
  // The index is lifted out, but the full detail stays readable.
  assert.equal(parsed.index, 3);
  assert.equal(parsed.message, "sample 3: 512 > 128");

  const trailing = toTextError(new Error("ASSET_NOT_FOUND: model:ffb:0"));
  assert.ok(trailing instanceof TextError);
  assert.equal(trailing.message, "model:ffb:0");
});

test("an empty detail falls back to the code", () => {
  const parsed = toTextError(new Error("ASSET_NOT_FOUND: "));
  assert.ok(parsed instanceof TextError);
  assert.equal(parsed.code, "ASSET_NOT_FOUND");
  assert.equal(parsed.message, "ASSET_NOT_FOUND");
});

test("Nitro's method prefix is tolerated", () => {
  const parsed = toTextError(new Error("TextLanguageDetector.detectSentences(...): NOT_LOADED: no model"));
  assert.ok(parsed instanceof TextError);
  assert.equal(parsed.code, "NOT_LOADED");
  assert.equal(parsed.message, "no model");
});

test("unknown prefixes are not reclassified", () => {
  // A code the native side does not declare must reach the caller as-is: it may
  // be a platform error, and inventing INVALID_INPUT would hide that.
  const unknown = new Error("SOMETHING_WEIRD: boom");
  assert.equal(toTextError(unknown), unknown);

  const bare = new Error("just a message");
  assert.equal(toTextError(bare), bare);

  const lower = new Error("not_loaded: boom");
  assert.equal(toTextError(lower), lower);

  const embedded = new Error("failed: NOT_LOADED: boom");
  assert.equal(toTextError(embedded), embedded);
});

test("existing TextError instances and non-errors pass through", () => {
  const typed = new TextError("CONFIG_INVALID", "nope");
  assert.equal(toTextError(typed), typed);
  assert.equal(toTextError("string"), "string");
  assert.equal(toTextError(undefined), undefined);
});