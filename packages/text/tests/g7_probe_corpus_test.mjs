// The probe corpus only has value if it can fail. These tests are therefore
// mostly negative: delete a category, mislabel a case, put a tab where the
// category says hyphen, and the corpus must be rejected before it ever reaches a
// device and reports "tokenizer mismatch" for the wrong reason.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import {
  CATEGORIES,
  assertCorpusSemantics,
  coverage,
  missingPairs,
} from "../scripts/lib/g7.mjs";
import { readJsonFile } from "../scripts/lib/jcs.mjs";
import { validate } from "../scripts/lib/schema.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const schema = readJsonFile(fs, path.join(packageDir, "assets/schema/g7-probe-corpus.schema.json")).value;
const corpus = readJsonFile(fs, path.join(packageDir, "assets/g7-probe-corpus.json")).value;

const clone = (value) => JSON.parse(JSON.stringify(value));

test("the real corpus validates against its schema", () => {
  assert.deepEqual(validate(schema, corpus, "g7-probe-corpus.json"), []);
});

test("the real corpus passes the semantic checks", () => {
  assert.doesNotThrow(() => assertCorpusSemantics(corpus));
});

test("every pair covers every category", () => {
  for (const pair of coverage(corpus)) {
    for (const category of CATEGORIES) {
      assert.ok(pair.counts[category] >= 2, `${pair.id} has ${pair.counts[category]} ${category} case(s)`);
    }
  }
});

test("both expected pairs exist", () => {
  assert.deepEqual(missingPairs(corpus), []);
});

test("removing a pair is reported, not silently accepted", () => {
  const doc = clone(corpus);
  doc.pairs = doc.pairs.filter((pair) => pair.id !== "zh-jieba");
  assert.deepEqual(missingPairs(doc), ["zh/jieba-word/jieba-word"]);
});

test("changing only the spelling side still counts as a missing pair", () => {
  const doc = clone(corpus);
  const pair = doc.pairs.find((candidate) => candidate.id === "zh-jieba");
  pair.spelling = "char";
  assert.deepEqual(missingPairs(doc), ["zh/jieba-word/jieba-word"]);
});

test("a case that does not contain its category feature is rejected", () => {
  const doc = clone(corpus);
  const pair = doc.pairs[0];
  const entry = pair.cases.find((candidate) => candidate.category === "hyphens");
  entry.text = "plain words with nothing special";
  assert.throws(() => assertCorpusSemantics(doc), /probes nothing/);
});

test("a missing category is named", () => {
  const doc = clone(corpus);
  const pair = doc.pairs[0];
  pair.cases = pair.cases.filter((candidate) => candidate.category !== "whitespace");
  assert.throws(() => assertCorpusSemantics(doc), /no case for whitespace/);
});

test("duplicate case ids are rejected across pairs", () => {
  const doc = clone(corpus);
  doc.pairs[1].cases[0].id = doc.pairs[0].cases[0].id;
  assert.throws(() => assertCorpusSemantics(doc), /duplicate case id/);
});

test("duplicate pair ids are rejected", () => {
  const doc = clone(corpus);
  doc.pairs[1].id = doc.pairs[0].id;
  assert.throws(() => assertCorpusSemantics(doc), /duplicate pair id/);
});

test("a tokenization that does not apply to the language is rejected", () => {
  const doc = clone(corpus);
  doc.pairs[0].spelling = "jieba-word";
  assert.throws(() => assertCorpusSemantics(doc), /does not apply to en/);
});

test("an unknown language is rejected rather than probed with a guess", () => {
  const doc = clone(corpus);
  doc.pairs[0].language = "ja";
  assert.throws(() => assertCorpusSemantics(doc), /no tokenization set is defined for "ja"/);
});

test("multi-line text is rejected: a probe is one line", () => {
  const doc = clone(corpus);
  doc.pairs[0].cases[0].text = "Hello,\nworld!";
  assert.throws(() => assertCorpusSemantics(doc), /single line/);
});

test("a version bump without a migration is rejected", () => {
  const doc = clone(corpus);
  doc.probeCorpusVersion = 2;
  assert.throws(() => assertCorpusSemantics(doc), /probeCorpusVersion/);
});

test("coverage counts match the case list", () => {
  const report = coverage(corpus);
  const total = report.reduce((sum, pair) => sum + Object.values(pair.counts).reduce((a, b) => a + b, 0), 0);
  const actual = corpus.pairs.reduce((sum, pair) => sum + pair.cases.length, 0);
  assert.equal(total, actual);
});