#!/usr/bin/env node
// Generates assets/assets-manifest.json from assets/assets-sources.json.
//
// Everything under `assets/` ships inside the npm package and is committed: the
// native side reads the manifest at build time, so a local-only file would work
// on one machine and fail in CI. `dev/` holds design notes only (gitignored).
//
//   npm run gen:assets-manifest      write the file
//   npm run check:assets-manifest    compare only, never write
//
// Check mode must not fix anything. A check that rewrites on mismatch turns
// "forgot to regenerate" into a green CI run with a stale artifact committed,
// which is the one failure this file exists to prevent.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { buildManifest, checkManifest } from "./lib/assets.mjs";
import { formatJsonFile, readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(packageDir, "../..");
const assetsDir = path.join(packageDir, "assets");

const sourcesFile = path.join(assetsDir, "assets-sources.json");
const schemaFile = path.join(assetsDir, "schema", "assets-manifest.schema.json");
const manifestFile = path.join(assetsDir, "assets-manifest.json");

const checkOnly = process.argv.includes("--check");

const schema = readJsonFile(fs, schemaFile).value;
const sources = readJsonFile(fs, sourcesFile).value;
const { manifest, totalBytes } = buildManifest({ sources, rootDir: packageDir, fs, path });
assertValid(schema, manifest, "assets/assets-manifest.json");

if (checkOnly) {
  if (!fs.existsSync(manifestFile)) {
    console.error("check:assets-manifest: assets/assets-manifest.json is missing; run gen:assets-manifest");
    process.exit(1);
  }
  const stored = readJsonFile(fs, manifestFile).value;
  assertValid(schema, stored, "assets/assets-manifest.json");
  const problems = checkManifest({ stored, expected: manifest });
  if (problems.length > 0) {
    console.error("check:assets-manifest: assets/assets-manifest.json is out of date");
    for (const problem of problems) console.error(`  - ${problem}`);
    process.exit(1);
  }
  console.log(`check:assets-manifest: ok (${manifest.units.length} unit(s), ${totalBytes} bytes, ${manifest.assetsManifestDigest.slice(0, 16)}…)`);
  process.exit(0);
}

fs.writeFileSync(manifestFile, formatJsonFile(manifest), "utf8");
console.log(`gen:assets-manifest: wrote ${path.relative(repoRoot, manifestFile)}`);
console.log(`  units: ${manifest.units.length}`);
console.log(`  bytes: ${totalBytes}`);
console.log(`  assetsManifestDigest: ${manifest.assetsManifestDigest}`);