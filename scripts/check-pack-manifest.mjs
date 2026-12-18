#!/usr/bin/env node
// Release-gate manifest check. For every package, run `npm pack --dry-run --json`
// and verify the file list: required docs are present, the license field is MIT,
// and no build tree / scratch file / vendor runtime library leaks into the tarball.
//
// This complements per-package asset checks (e.g. packages/text/scripts/*). It
// does not install dependencies and does not run prepack/postinstall: --dry-run
// only resolves the `files` whitelist.
//
//   node scripts/check-pack-manifest.mjs

import { readdirSync, readFileSync, existsSync, mkdtempSync } from "node:fs";
import { join, resolve, dirname } from "node:path";
import { tmpdir } from "node:os";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const packagesDir = join(root, "packages");

// Paths that must never appear in a published tarball, in any package.
const FORBIDDEN_GLOBAL = [
  /(^|\/)build\//,
  /(^|\/)\.cxx\//,
  /(^|\/)target\//,
  /(^|\/)node_modules\//,
  /\.tsbuildinfo$/,
  /\.bak$/,
  /\.pbxuser$/,
  /(^|\/)__tests__\//,
  /(^|\/)__mocks__\//,
  // Vendor / backend runtime libraries live in the runtime-* and speech-android*
  // packages only; nothing else may carry them.
  /libQnn/i,
  /libneuralnetworks/i,
  /libcdsprpc/i,
  /libadsprpc/i,
  /libhexagon/i,
];

// ORT / sherpa shared objects are allowed only in the binary packages listed here.
const BINARY_PACKAGES = new Set([
  "@react-native-nitro-onnx/runtime-ios",
  "@react-native-nitro-onnx/runtime-android",
  "@react-native-nitro-onnx/runtime-android-qnn",
  "@react-native-nitro-onnx/speech-android",
  "@react-native-nitro-onnx/speech-android-qnn",
  "@react-native-nitro-onnx/speech",
]);

const BINARY_LEAK = [/libonnxruntime/i, /libsherpa-onnx/i];

// npm 11 and earlier return an array of pack metadata; npm 12 keys the same
// object by package name. Unwrap either shape so a reformatted payload does not
// leave the leak scanner reading an empty list and passing green by accident.
function unpackPackListing(packed) {
  if (Array.isArray(packed)) {
    return packed.length > 0 ? packed[0] : null;
  }
  if (packed && typeof packed === "object") {
    if (Array.isArray(packed.files)) return packed;
    const entries = Object.values(packed);
    if (entries.length === 1 && entries[0] && Array.isArray(entries[0].files)) {
      return entries[0];
    }
  }
  return null;
}

const problems = [];
const warnings = [];

const entries = readdirSync(packagesDir, { withFileTypes: true }).filter(
  (e) => e.isDirectory(),
);

for (const entry of entries) {
  const dir = join(packagesDir, entry.name);
  const manifestPath = join(dir, "package.json");
  if (!existsSync(manifestPath)) continue;

  const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
  const name = manifest.name ?? entry.name;

  if (manifest.license !== "MIT") {
    problems.push(`${name}: license is "${manifest.license}", expected MIT`);
  }

  let packed;
  try {
    const tmp = mkdtempSync(join(tmpdir(), "pack-"));
    const out = execFileSync(
      "npm",
      [
        "pack",
        "--dry-run",
        "--json",
        "--ignore-scripts",
        "--pack-destination",
        tmp,
      ],
      { cwd: dir, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] },
    );
    packed = JSON.parse(out);
  } catch (error) {
    problems.push(`${name}: npm pack dry-run failed: ${error.message.trim()}`);
    continue;
  }

  const listing = unpackPackListing(packed);
  if (!listing || !Array.isArray(listing.files)) {
    // A missing/empty file list means the leak scan cannot run; fail loudly
    // instead of treating an unrecognized npm payload as a clean tarball.
    problems.push(`${name}: npm pack JSON exposed no file list (unrecognized shape)`);
    continue;
  }
  const packedFiles = listing.files.map((f) => f.path ?? f);

  // Required docs are checked against the actual packed tarball, not just the
  // `files` whitelist: a whitelisted-but-missing file still reaches the scan
  // here as an absent entry.
  if (!packedFiles.includes("README.md")) {
    problems.push(`${name}: README.md is not in the packed tarball`);
  }
  if (!packedFiles.includes("NOTICE") && name !== "react-native-nitro-onnx") {
    warnings.push(`${name}: NOTICE is not in the packed tarball`);
  }

  for (const file of packedFiles) {
    for (const pattern of FORBIDDEN_GLOBAL) {
      if (pattern.test(file)) {
        problems.push(`${name}: leaked packaged path "${file}" (${pattern})`);
      }
    }
    if (!BINARY_PACKAGES.has(name)) {
      for (const pattern of BINARY_LEAK) {
        if (pattern.test(file)) {
          problems.push(`${name}: binary runtime leak "${file}" (${pattern})`);
        }
      }
    }
  }

  console.log(`  ${name}@${manifest.version}: ${packedFiles.length} files`);
}

for (const warning of warnings) console.log(`WARN ${warning}`);

if (problems.length > 0) {
  for (const problem of problems) console.error(`FAIL ${problem}`);
  console.error(`check-pack-manifest: ${problems.length} problem(s)`);
  process.exit(1);
}

console.log(`check-pack-manifest: ${entries.length} package(s) manifest clean`);
