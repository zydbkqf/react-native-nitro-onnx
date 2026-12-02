// ------------------------------------------------------------------------------
// The JS contract must agree with the native one case for case. These are the
// same cases as cpp/tests/test_integration.cpp; running both is what keeps the
// two implementations from drifting apart silently.
// ------------------------------------------------------------------------------

import assert from "node:assert/strict";
import test from "node:test";

import { checkModelInput, describeMismatch } from "../src/contract.js";

const images = { name: "images", shape: [1, 3, 224, 224], dtype: "float32" as const };

test("matching shape and dtype are accepted", () => {
  const result = checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, images);
  assert.equal(result.issue, "none");
  assert.match(describeMismatch(result, { shape: [1, 3, 224, 224], dtype: "float32" }, images), /images/);
});

test("a declared -1 accepts any produced size", () => {
  const dynamic = { name: "images", shape: [-1, 3, -1, -1], dtype: "float32" as const };
  assert.equal(checkModelInput({ shape: [1, 3, 640, 640], dtype: "float32" }, dynamic).issue, "none");
  assert.equal(checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, dynamic).issue, "none");
});

test("a fixed dimension that differs reports the axis and both sizes", () => {
  const fixed = { name: "images", shape: [1, 3, 640, 640], dtype: "float32" as const };
  const result = checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, fixed);
  assert.deepEqual(result, { issue: "dimension", dimension: 2, expected: 640, actual: 224 });
  const message = describeMismatch(result, { shape: [1, 3, 224, 224], dtype: "float32" }, fixed);
  assert.match(message, /axis 2/);
  assert.match(message, /640/);
  assert.match(message, /224/);
});

test("NCHW against NHWC is a layout problem, not a size problem", () => {
  const nhwc = { name: "images", shape: [1, 224, 224, 3], dtype: "float32" as const };
  const result = checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, nhwc);
  assert.equal(result.issue, "layout");
  assert.match(describeMismatch(result, { shape: [1, 3, 224, 224], dtype: "float32" }, nhwc), /permutation/);
});

test("a different dtype is rejected before any pixel work", () => {
  const float16 = { name: "images", shape: [1, 3, 224, 224], dtype: "float16" as const };
  assert.equal(checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, float16).issue, "dtype");
});

test("a different rank reports both ranks", () => {
  const result = checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, {
    name: "images",
    shape: [1, 3, 224],
    dtype: "float32",
  });
  assert.deepEqual(result, { issue: "rank", dimension: 0, expected: 3, actual: 4 });
});

test("a fixed batch larger than one cannot be filled by a single image", () => {
  const batched = { name: "images", shape: [4, 3, 224, 224], dtype: "float32" as const };
  const result = checkModelInput({ shape: [1, 3, 224, 224], dtype: "float32" }, batched);
  assert.equal(result.issue, "batchTooSmall");
  assert.match(describeMismatch(result, { shape: [1, 3, 224, 224], dtype: "float32" }, batched), /batch/);
});
