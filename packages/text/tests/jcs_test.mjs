// RFC 8785 canonical form: the parts that decide whether two implementations
// agree. Each case below is a place where a plausible shortcut produces a
// different digest while still looking correct.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import {
  canonicalize,
  digestOf,
  formatJsonFile,
  JsonError,
  parseJsonStrict,
  sha256OfText,
} from "../scripts/lib/jcs.mjs";

test("object keys sort by UTF-16 code unit, not by insertion order", () => {
  assert.equal(canonicalize({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.equal(canonicalize({ a: { d: 1, c: 2 } }), '{"a":{"c":2,"d":1}}');
  // Sorting by UTF-16 code unit is not sorting by code point: the emoji starts
  // with the high surrogate 0xD83D, which is below U+FF5E, so it sorts first
  // even though its code point (U+1F600) is larger.
  assert.equal(canonicalize({ "\uFF5E": 1, "\u{1F600}": 2, z: 3 }), `{"z":3,"\u{1F600}":2,"\uFF5E":1}`);
});

test("arrays keep their order", () => {
  // id2label is positional: sorting it would silently remap every label.
  assert.equal(canonicalize(["b", "a"]), '["b","a"]');
});

test("numbers follow ECMAScript serialization", () => {
  assert.equal(canonicalize(1), "1");
  assert.equal(canonicalize(1.0), "1");
  assert.equal(canonicalize(-0), "0");
  assert.equal(canonicalize(0.1), "0.1");
  assert.equal(canonicalize(1e21), "1e+21");
  assert.equal(canonicalize(123456789012345680000), "123456789012345680000");
  assert.equal(canonicalize(1e-7), "1e-7");
});

test("strings escape only what JSON requires", () => {
  assert.equal(canonicalize('a"b'), '"a\\"b"');
  assert.equal(canonicalize("a\\b"), '"a\\\\b"');
  assert.equal(canonicalize("\n\t\u0001"), '"\\n\\t\\u0001"');
  // No HTML escaping and no NFC: the tokenizer receives these exact code units.
  assert.equal(canonicalize("<&>"), '"<&>"');
  const decomposed = "u\u0308";
  assert.equal(canonicalize(decomposed), `"${decomposed}"`);
  assert.notEqual(canonicalize(decomposed), canonicalize("\u00FC"));
});

test("null and undefined both serialize as null", () => {
  assert.equal(canonicalize(null), "null");
  assert.equal(canonicalize(undefined), "null");
  assert.equal(canonicalize({ a: undefined }), "{}");
});

test("non-finite numbers are rejected, not written as null", () => {
  assert.throws(() => canonicalize(Number.NaN), JsonError);
  assert.throws(() => canonicalize(Number.POSITIVE_INFINITY), JsonError);
});

test("unpaired surrogates are rejected", () => {
  assert.throws(() => canonicalize("\uD83D"), JsonError);
  assert.throws(() => canonicalize("ok\uDE00"), JsonError);
  assert.throws(() => parseJsonStrict('"\\ud83d"'), JsonError);
  // A well-formed pair is fine.
  assert.equal(canonicalize("\u{1F600}"), '"\u{1F600}"');
});

test("the parser rejects duplicate keys", () => {
  assert.throws(() => parseJsonStrict('{"a":1,"a":2}'), /duplicate key/);
  assert.equal(parseJsonStrict('{"a":1,"b":2}').b, 2);
});

test("the parser rejects trailing content and raw control characters", () => {
  assert.throws(() => parseJsonStrict("{} {}"), /trailing content/);
  assert.throws(() => parseJsonStrict('"a\nb"'), /control character/);
});

test("the parser keeps __proto__ an ordinary property", () => {
  const value = parseJsonStrict('{"__proto__":{"x":1}}');
  assert.equal(Object.getPrototypeOf(value), Object.prototype);
  assert.deepEqual(Object.keys(value), ["__proto__"]);
});

test("digest matches an independently computed sha256", () => {
  // Hard-coded so a change in canonicalization cannot be masked by comparing
  // against a hash the same implementation just produced.
  assert.equal(digestOf({ a: 1 }), "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862");
  assert.equal(
    digestOf({ units: [] }),
    createHash("sha256").update('{"units":[]}', "utf8").digest("hex"),
  );
});

test("sha256OfText hashes raw bytes, digestOf hashes canonical JSON", () => {
  assert.equal(sha256OfText("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  assert.equal(digestOf("abc"), sha256OfText('"abc"'));
});

test("the committed file format is canonical plus a trailing newline", () => {
  const text = formatJsonFile({ b: 1, a: [{ d: 2, c: 3 }] });
  assert.equal(text, '{\n  "a": [\n    {\n      "c": 3,\n      "d": 2\n    }\n  ],\n  "b": 1\n}\n');
  assert.equal(parseJsonStrict(text).b, 1);
});