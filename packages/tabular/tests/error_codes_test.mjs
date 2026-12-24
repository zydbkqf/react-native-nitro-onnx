// The JS half of the wire error contract (design §9.4).
//
// cpp/TabularErrors.def is the single list: the C++ enum and its name table are
// generated from it, and this test checks that src/internal/errors.ts declares
// exactly the same codes. Either side gaining a code alone fails here, which is
// the point — a new code that only exists in TypeScript cannot be raised, and
// one that only exists in C++ reaches callers as an untyped Error.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { TABULAR_ERROR_CODES, TabularError, toTabularError } from "../lib/internal/errors.js";

const defUrl = new URL("../cpp/TabularErrors.def", import.meta.url);

function readDefCodes() {
  const source = readFileSync(defUrl, "utf8");
  const codes = [];
  for (const line of source.split("\n")) {
    const match = /^NITRO_TABULAR_ERROR_CODE\(\s*\w+\s*,\s*"([A-Z0-9_]+)"\s*\)$/.exec(line.trim());
    if (match != null) codes.push(match[1]);
  }
  return codes;
}

test("TabularErrors.def and TABULAR_ERROR_CODES declare the same codes", () => {
  const native = readDefCodes();
  assert.ok(native.length >= 30, `parsed ${native.length} codes from the .def file`);
  assert.deepEqual([...native].sort(), [...TABULAR_ERROR_CODES].sort());
});

test("neither list repeats a code", () => {
  const native = readDefCodes();
  assert.equal(new Set(native).size, native.length, "duplicate wire name in TabularErrors.def");
  assert.equal(new Set(TABULAR_ERROR_CODES).size, TABULAR_ERROR_CODES.length, "duplicate entry in TABULAR_ERROR_CODES");
});

test("every declared code survives the native message round trip", () => {
  for (const code of TABULAR_ERROR_CODES) {
    const parsed = toTabularError(new Error(`${code}: something happened`));
    assert.ok(parsed instanceof TabularError, `${code} should parse into a TabularError`);
    assert.equal(parsed.code, code);
    assert.equal(parsed.message, "something happened");
  }
});

test("a detail keeps its own colons", () => {
  const parsed = toTabularError(new Error("MODEL_RUN_FAILED: node MatMul: 512 > 128"));
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "MODEL_RUN_FAILED");
  assert.equal(parsed.message, "node MatMul: 512 > 128");
});

test("an empty detail falls back to the code", () => {
  const parsed = toTabularError(new Error("ASSET_MISSING: "));
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "ASSET_MISSING");
  assert.equal(parsed.message, "ASSET_MISSING");
});

test("Nitro's method prefix is tolerated", () => {
  const parsed = toTabularError(new Error("TabularSession.predict(...): NOT_LOADED: no model"));
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "NOT_LOADED");
  assert.equal(parsed.message, "no model");
});

test("unknown prefixes are not reclassified", () => {
  const unknown = new Error("SOMETHING_WEIRD: boom");
  assert.equal(toTabularError(unknown), unknown);

  const bare = new Error("just a message");
  assert.equal(toTabularError(bare), bare);

  const lower = new Error("not_loaded: boom");
  assert.equal(toTabularError(lower), lower);

  const embedded = new Error("failed: NOT_LOADED: boom");
  assert.equal(toTabularError(embedded), embedded);
});

test("existing TabularError instances and non-errors pass through", () => {
  const typed = new TabularError("CONFIG_INVALID", "nope");
  assert.equal(toTabularError(typed), typed);
  assert.equal(toTabularError("string"), "string");
  assert.equal(toTabularError(undefined), undefined);
});

test("envelope parses cause, rowIndex, feature and source", () => {
  const parsed = toTabularError(
    new Error("BATCH_VALIDATION_FAILED: cause=FEATURE_INVALID rowIndex=3 feature=revenue source=rows; feature \"revenue\" row 3"),
  );
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "BATCH_VALIDATION_FAILED");
  assert.equal(parsed.cause, "FEATURE_INVALID");
  assert.equal(parsed.rowIndex, 3);
  assert.equal(parsed.feature, "revenue");
  assert.equal(parsed.source, "rows");
  assert.equal(parsed.message, 'feature "revenue" row 3');
});

test("envelope carries a history-row source without a row index", () => {
  const parsed = toTabularError(
    new Error("BATCH_VALIDATION_FAILED: cause=DUPLICATE_ROW_KEY feature=region source=history; duplicate rowKey in history"),
  );
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.cause, "DUPLICATE_ROW_KEY");
  assert.equal(parsed.rowIndex, undefined);
  assert.equal(parsed.feature, "region");
  assert.equal(parsed.source, "history");
  assert.equal(parsed.message, "duplicate rowKey in history");
});

test("envelope with only a cause keeps the rest undefined", () => {
  const parsed = toTabularError(new Error("BATCH_VALIDATION_FAILED: cause=INVALID_TIME; bad date"));
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "BATCH_VALIDATION_FAILED");
  assert.equal(parsed.cause, "INVALID_TIME");
  assert.equal(parsed.rowIndex, undefined);
  assert.equal(parsed.feature, undefined);
  assert.equal(parsed.source, undefined);
  assert.equal(parsed.message, "bad date");
});

test("an envelope prefix carrying a non-cause code falls back to the plain code", () => {
  const parsed = toTabularError(
    new Error("BATCH_VALIDATION_FAILED: cause=MODEL_RUN_FAILED; node MatMul"),
  );
  assert.ok(parsed instanceof TabularError);
  assert.equal(parsed.code, "BATCH_VALIDATION_FAILED");
  assert.equal(parsed.cause, undefined);
});
