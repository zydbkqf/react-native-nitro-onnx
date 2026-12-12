#!/usr/bin/env node
// Verifies a build artifact against assets/expected-assets.json.
//
//   npm run verify-packaged-assets -- --platform ios     --artifact <path>/test.app
//   npm run verify-packaged-assets -- --platform android --artifact <path>/app-debug.apk
//   npm run verify-packaged-assets -- --platform ios     --path <app>/NitroOnnxTextAssets.bundle
//
// `--allow-extra <path>` (repeatable, trailing `/` = prefix) names files the app
// itself puts in the same container. Without it a real React Native app fails
// the check on `index.android.bundle`, which is not this package's business.
//
// `--artifact` takes the thing the build produced (.app, .ipa, .apk, .aab) and
// finds the container inside it; `--path` takes the container itself, for when
// something else already unpacked it.
//
// This is a verifier, not a generator: it never rewrites the expectation. A tool
// that scanned the artifact and updated expected-assets.json would answer "what
// should be here" with "what happens to be here", and every accidental 5MB would
// become correct by definition.
//
// Exit codes: 0 when the artifact matches, 1 when it does not, 2 on usage errors.

import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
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

/** Every `--name <value>` occurrence: the app's own files live in the same container. */
const argValues = (name) => {
  const values = [];
  process.argv.forEach((argument, index) => {
    if (argument !== `--${name}`) return;
    const value = process.argv[index + 1];
    if (value === undefined || value.startsWith("--")) return;
    values.push(value);
  });
  return values;
};

const platform = argValue("platform");
const artifact = argValue("artifact");
const containerPath = argValue("path");
const allowExtra = argValues("allow-extra");

if (platform === undefined || (artifact === undefined && containerPath === undefined)) {
  console.error(
    "verify-packaged-assets: --platform <ios|android> plus either --artifact <.app|.ipa|.apk|.aab> or --path <container dir>",
  );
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

const containerName = expected.platforms[platform].container;

/** Finds the first directory called `name` anywhere under `root`. */
function findDirectoryNamed(root, name) {
  const queue = [root];
  while (queue.length > 0) {
    const directory = queue.shift();
    for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const absolute = path.join(directory, entry.name);
      if (entry.name === name) return absolute;
      queue.push(absolute);
    }
  }
  return undefined;
}

/**
 * Resolves the container directory for the artifact as produced by the build:
 * a .app or an already-unpacked tree is searched in place, an archive is
 * extracted selectively (only the container's entries, not the whole bundle).
 */
function resolveContainer(target) {
  if (fs.statSync(target).isDirectory()) {
    if (path.basename(target) === containerName) return { dir: target };
    const found = findDirectoryNamed(target, containerName);
    if (found !== undefined) return { dir: found };
    const entries = fs.readdirSync(target).slice(0, 8).join(", ");
    throw new Error(`${target} contains no ${containerName}/ (top level: ${entries})`);
  }

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "nni-verify-"));
  const cleanup = () => fs.rmSync(workDir, { recursive: true, force: true });
  // Two patterns cover both layouts: APK/AAB keep the container at the archive
  // root, an IPA nests it inside Payload/<App>.app. They are separate calls
  // because unzip treats an unmatched pattern as a warning, and the pattern that
  // does not apply here would otherwise mask a real failure.
  const patterns = [`${containerName}/*`, `*/${containerName}/*`];
  let lastError;
  for (const pattern of patterns) {
    try {
      execFileSync("unzip", ["-q", "-o", target, pattern, "-d", workDir], { stdio: ["ignore", "pipe", "pipe"] });
    } catch (error) {
      lastError = error;
    }
  }

  const found = findDirectoryNamed(workDir, containerName);
  if (found === undefined) {
    cleanup();
    const detail = lastError === undefined ? "" : ` (${`${lastError.stderr ?? ""}`.trim() || lastError.message})`;
    throw new Error(`${path.basename(target)} contains no ${containerName}/${detail}`);
  }
  return { dir: found, cleanup };
}

let resolved;
try {
  resolved = artifact !== undefined ? resolveContainer(artifact) : { dir: path.resolve(containerPath) };
} catch (error) {
  console.error(`verify-packaged-assets: ${error.message}`);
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
    containerDir: resolved.dir,
    disabledFiles,
    allowExtra,
    fs,
    path,
    crypto,
  });
} finally {
  resolved.cleanup?.();
}

const spec = expected.platforms[platform];
console.log(`verify-packaged-assets: ${platform} (${spec.container}/, variant ${expected.variant})`);
console.log(`  ${result.checked.length}/${spec.files.length} expected file(s) match`);
if (result.ignored.length > 0) console.log(`  not ours: ${result.ignored.join(", ")}`);

if (result.problems.length > 0) {
  console.error(`  ${result.problems.length} problem(s):`);
  for (const problem of result.problems) console.error(`    - ${problem}`);
  process.exit(1);
}
console.log(`  ok: ${spec.bytes} bytes, ${spec.files.length} file(s), nothing extra`);