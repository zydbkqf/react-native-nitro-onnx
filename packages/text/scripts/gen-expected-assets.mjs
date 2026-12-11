#!/usr/bin/env node
// Derives assets/expected-assets.json: what a build variant must contain once
// unpacked, per platform.
//
//   npm run gen:expected-assets                 write the file
//   npm run check:expected-assets               compare only, never write
//   npm run gen:expected-assets -- --variant x   use another variant
//
// Check mode never writes. If it did, "the committed expectation is stale" would
// turn into a green CI run with a file nobody regenerated - the same reason
// gen:assets-manifest refuses to fix anything under --check.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { checkExpectedAssets, buildExpectedAssets } from "./lib/expected.mjs";
import { formatJsonFile, readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(packageDir, "../..");
const assetsDir = path.join(packageDir, "assets");

const configFile = path.join(assetsDir, "build-config.json");
const schemaFile = path.join(assetsDir, "schema", "expected-assets.schema.json");
const manifestFile = path.join(assetsDir, "assets-manifest.json");
const sourcesFile = path.join(assetsDir, "assets-sources.json");
const outputFile = path.join(assetsDir, "expected-assets.json");

const checkOnly = process.argv.includes("--check");
const variantIndex = process.argv.indexOf("--variant");
const variant = variantIndex === -1 ? "default" : process.argv[variantIndex + 1];

if (variant === undefined || variant.startsWith("--")) {
  console.error("gen:expected-assets: --variant needs a value");
  process.exit(1);
}

const config = readJsonFile(fs, configFile).value;
const sources = readJsonFile(fs, sourcesFile).value;
const schema = readJsonFile(fs, schemaFile).value;

if (!fs.existsSync(manifestFile)) {
  console.error("gen:expected-assets: assets/assets-manifest.json is missing; run gen:assets-manifest first");
  process.exit(1);
}
const manifest = readJsonFile(fs, manifestFile).value;

const { document, totals } = buildExpectedAssets({ manifest, sources, config, variant, assetsDir, fs, path });
assertValid(schema, document, "assets/expected-assets.json");

if (checkOnly) {
  if (!fs.existsSync(outputFile)) {
    console.error("check:expected-assets: assets/expected-assets.json is missing; run gen:expected-assets");
    process.exit(1);
  }
  const stored = readJsonFile(fs, outputFile).value;
  assertValid(schema, stored, "assets/expected-assets.json");
  const problems = checkExpectedAssets({ stored, expected: document });
  if (problems.length > 0) {
    console.error("check:expected-assets: assets/expected-assets.json is out of date");
    for (const problem of problems) console.error(`  - ${problem}`);
    process.exit(1);
  }
  console.log(
    `check:expected-assets: ok (variant ${variant}, ${totals.units} unit(s), ${totals.assetBytes} bytes, ` +
      `${Object.keys(document.platforms).length} platform(s))`,
  );
  process.exit(0);
}

fs.writeFileSync(outputFile, formatJsonFile(document), "utf8");
console.log(`gen:expected-assets: wrote ${path.relative(repoRoot, outputFile)}`);
console.log(`  variant:  ${variant}`);
console.log(`  units:    ${totals.units} (${totals.disabled} disabled)`);
console.log(`  bytes:    ${totals.assetBytes}`);
for (const name of Object.keys(document.platforms)) {
  const platform = document.platforms[name];
  console.log(`  ${name}: ${platform.files.length} file(s) under ${platform.container}/, ${platform.bytes} bytes`);
}