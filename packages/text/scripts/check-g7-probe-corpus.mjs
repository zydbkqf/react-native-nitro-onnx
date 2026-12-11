#!/usr/bin/env node
// Checks assets/g7-probe-corpus.json: every pair covers every category, every
// case really contains the feature its category names.
//
//   npm run check:g7-probe-corpus
//
// Read-only, like every check here. The corpus is hand-written; there is nothing
// to generate. The comparison the corpus is meant for runs on device, where both
// tokenizers exist - this only proves the corpus is capable of detecting a
// disagreement at all.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { assertCorpusSemantics, coverage, missingPairs } from "./lib/g7.mjs";
import { readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const assetsDir = path.join(packageDir, "assets");

const corpusFile = path.join(assetsDir, "g7-probe-corpus.json");
const schemaFile = path.join(assetsDir, "schema", "g7-probe-corpus.schema.json");

if (!fs.existsSync(corpusFile)) {
  console.error("check:g7-probe-corpus: assets/g7-probe-corpus.json is missing");
  process.exit(1);
}

const schema = readJsonFile(fs, schemaFile).value;
const corpus = readJsonFile(fs, corpusFile).value;

const problems = [];
try {
  assertValid(schema, corpus, "assets/g7-probe-corpus.json");
  assertCorpusSemantics(corpus);
} catch (error) {
  problems.push(error.message);
}

for (const key of missingPairs(corpus)) {
  problems.push(`pairs: no probe for ${key}, so that combination can never be checked`);
}

if (problems.length > 0) {
  for (const problem of problems) console.error(`check:g7-probe-corpus: ${problem}`);
  console.error(`check:g7-probe-corpus: ${problems.length} problem(s)`);
  process.exit(1);
}

const report = coverage(corpus);
const cases = report.reduce((total, pair) => total + Object.values(pair.counts).reduce((a, b) => a + b, 0), 0);
const narrowest = Math.min(...report.flatMap((pair) => Object.values(pair.counts)));
console.log(
  `check:g7-probe-corpus: ok (${report.length} pair(s), ${cases} case(s), ` +
    `${Object.keys(report[0].counts).length} categories, thinnest category ${narrowest} case(s))`,
);
for (const pair of report) {
  console.log(`  ${pair.id}: ${pair.spelling} vs ${pair.ngram}, ${pair.language}`);
}