#!/usr/bin/env node
// Verifies an unpacked build artifact against assets/expected-assets.json.
//
//   npm run verify-packaged-assets -- --platform ios     --path <app>/NitroOnnxTextAssets.bundle
//   npm run verify-packaged-assets -- --platform android --path <unpacked apk>/assets
//
// This is a verifier, not a generator: it never rewrites the expectation. A tool
// that scanned the artifact and updated expected-assets.json would answer "what
// should be here" with "what happens to be here", and every accidental 5MB would
// become correct by definition.
//
// Exit codes: 0 when the artifact matches, 1 when it does not, 2 on usage errors.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { verifyPackaged } from "./lib/expected.mjs";
import { readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const assetsDir = path.join(packageDir, "assets");

const argValue = (name) => {
  const index = process.argv.indexOf(`--${name}`);
  if (index === -1) return undefined;
  const value = process.argv[index + 1];
  return value === undefined || value.startsWith("--") ? undefined : value;
};

const platform = argValue("platform");
const target = argValue("path");

if (platform === undefined || target === undefined) {
  console.error("verify-packaged-assets: --platform <ios|android> and --path <directory> are required");
  process.exit(2);
}

// The container is a directory inside the artifact, not the artifact. Saying so
// costs two lines and saves the "is not a directory" round trip.
if (fs.existsSync(target) && fs.statSync(target).isFile()) {
  const suffix = path.extname(target);
  const hint = suffix === ".apk" || suffix === ".aab" ? `unzip -o ${target} 'assets/*' -d <dir>` : `pass the directory, not ${path.basename(target)}`;
  console.error(`verify-packaged-assets: --path must be a directory; ${hint}`);
  process.exit(2);
}

const expectedFile = path.join(assetsDir, "expected-assets.json");
if (!fs.existsSync(expectedFile)) {
  console.error("verify-packaged-assets: assets/expected-assets.json is missing; run gen:expected-assets");
  process.exit(2);
}

const schema = readJsonFile(fs, path.join(assetsDir, "schema", "expected-assets.schema.json")).value;
const expected = readJsonFile(fs, expectedFile).value;
try {
  assertValid(schema, expected, "assets/expected-assets.json");
} catch (error) {
  console.error(`verify-packaged-assets: ${error.message}`);
  process.exit(2);
}

if (expected.platforms[platform] === undefined) {
  console.error(
    `verify-packaged-assets: platform "${platform}" is not in expected-assets.json (known: ${Object.keys(
      expected.platforms,
    ).join(", ")})`,
  );
  process.exit(2);
}

// Disabled units are checked by their file paths, not by their ids: the artifact
// has no idea which unit a stray dictionary belonged to.
const disabledFiles = new Map();
for (const unit of expected.disabledUnits) {
  for (const file of unit.files) disabledFiles.set(file, unit.unit);
}

let result;
try {
  result = verifyPackaged({
    expected,
    platform,
    containerDir: path.resolve(target),
    disabledFiles,
    fs,
    path,
    crypto,
  });
} catch (error) {
  console.error(`verify-packaged-assets: ${error.message}`);
  process.exit(2);
}

const spec = expected.platforms[platform];
console.log(`verify-packaged-assets: ${platform} (${spec.container}/, variant ${expected.variant})`);
console.log(`  ${result.checked.length}/${spec.files.length} expected file(s) match`);
if (result.ignored.length > 0) console.log(`  generated, not ours: ${result.ignored.join(", ")}`);

if (result.problems.length > 0) {
  console.error(`  ${result.problems.length} problem(s):`);
  for (const problem of result.problems) console.error(`    - ${problem}`);
  process.exit(1);
}
console.log(`  ok: ${spec.bytes} bytes, ${spec.files.length} file(s), nothing extra`);