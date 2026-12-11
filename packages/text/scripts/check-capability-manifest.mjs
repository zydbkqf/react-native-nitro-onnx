#!/usr/bin/env node
// Checks the L1 capability declaration: assets/capability-manifest.json.
//
//   npm run check:capability-manifest
//
// There is no write mode. Nothing in this file is derived: the manifest is
// hand-written, the four checks only read it, and the golden table is the spec
// the checks are compared against. A generator here would erase the one thing
// that makes the declaration worth reviewing - a diff a person wrote.
//
// Runs four checks (see scripts/lib/capability.mjs): forward references,
// reverse coverage, stale pending entries, and the aggregation golden.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  assertManifestSemantics,
  checkAggregationGolden,
  checkCapabilityManifest,
  summarize,
} from "./lib/capability.mjs";
import { readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const assetsDir = path.join(packageDir, "assets");

const manifestFile = path.join(assetsDir, "capability-manifest.json");
const schemaFile = path.join(assetsDir, "schema", "capability-manifest.schema.json");
const assetsManifestFile = path.join(assetsDir, "assets-manifest.json");
const goldenFile = path.join(assetsDir, "capability-aggregation-golden.json");

if (!fs.existsSync(manifestFile)) {
  console.error("check:capability-manifest: assets/capability-manifest.json is missing");
  process.exit(1);
}
if (!fs.existsSync(assetsManifestFile)) {
  console.error("check:capability-manifest: run gen:assets-manifest first, assets-manifest.json is missing");
  process.exit(1);
}

const schema = readJsonFile(fs, schemaFile).value;
const manifest = readJsonFile(fs, manifestFile).value;
const assetsManifest = readJsonFile(fs, assetsManifestFile).value;
const golden = readJsonFile(fs, goldenFile).value;

const problems = [];
try {
  assertValid(schema, manifest, "assets/capability-manifest.json");
  assertManifestSemantics(manifest);
} catch (error) {
  problems.push(error.message);
}

if (problems.length === 0) {
  problems.push(...checkCapabilityManifest({ manifest, assetsManifest }));
  problems.push(...checkAggregationGolden(golden));
}

if (problems.length > 0) {
  for (const problem of problems) console.error(`check:capability-manifest: ${problem}`);
  console.error(`check:capability-manifest: ${problems.length} problem(s)`);
  process.exit(1);
}

const summary = summarize(manifest);
console.log(
  `check:capability-manifest: ok (${summary.components} component(s), ${summary.languages} language(s), ` +
    `${summary.dimensions} dimension(s), ${summary.pending} pending, ${summary.units} unit(s), ` +
    `${golden.cases.length} golden case(s), ${summary.digest.slice(0, 16)}…)`,
);