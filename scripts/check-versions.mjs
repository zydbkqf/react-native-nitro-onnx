#!/usr/bin/env node
// Every internal dependency is pinned to the exact version of the package it points
// at, and a package's own version is what those pins say. That is the invariant the
// family actually relies on: the JS, the C++ and the .so files have to come from one
// combination, so nothing here may use a range - a caret would let npm pair a new
// runtime binary with an old binding.
//
// It is not the same as "every package shares one version number". A package's version
// moves when its contents move: `text` is 0.3.18 while `core` is 0.3.19 because core
// changed and text did not, and `runtime-ios` stays at 0.3.18 while the two JS-visible
// platform packages moved past it. What must hold is that each pin names an existing
// package at that package's own version, which is what this checks.
//
//   node scripts/check-versions.mjs             # the workspace invariant
//   node scripts/check-versions.mjs --registry  # plus: does that version exist on npm
//
// The registry pass answers the release question: a pin to a version nobody published
// makes `npm i` fail for every consumer of the package. It is a diagnostic, not a gate
// by default, because between cutting a release and publishing it the workspace is
// *supposed* to name versions the registry does not have yet. Order matters: the
// binary packages (runtime-*, speech-android*) publish first, then the code packages
// that pin them.

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const PREFIX = "@react-native-nitro-onnx/";
const FIELDS = ["dependencies", "peerDependencies", "optionalDependencies", "devDependencies"];
const EXACT = /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;

const packages = new Map();
for (const entry of readdirSync(join(root, "packages"), { withFileTypes: true })) {
  if (!entry.isDirectory()) continue;
  const manifest = JSON.parse(readFileSync(join(root, "packages", entry.name, "package.json"), "utf8"));
  packages.set(manifest.name, { dir: entry.name, version: manifest.version, manifest });
}

const problems = [];
const pins = [];

for (const [name, { dir, version, manifest }] of [...packages].sort()) {
  for (const field of FIELDS) {
    for (const [dependency, range] of Object.entries(manifest[field] ?? {})) {
      if (!dependency.startsWith(PREFIX)) continue;
      if (!EXACT.test(range)) {
        problems.push(`${name} (${field}) pins ${dependency} to "${range}": internal dependencies are exact versions only`);
        continue;
      }
      const target = packages.get(dependency);
      if (!target) {
        problems.push(`${name} (${field}) pins ${dependency} ${range}: no such package under packages/`);
        continue;
      }
      if (target.version !== range) {
        problems.push(
          `${name} (${field}) pins ${dependency} to ${range}, but packages/${target.dir} is ${target.version}`,
        );
        continue;
      }
      pins.push(`${name}@${version} -> ${dependency}@${range}`);
    }
  }
}

// A package nobody pins is not an error (the top-level umbrella is meant to be), but a
// pin that disagrees with a sibling's self-declared version is, so it is reported above.
const self = new Map([...packages].map(([name, p]) => [name, p.version]));
const pinnedTargets = new Set(
  pins.map((line) => {
    const target = line.split(" -> ")[1];
    return target.slice(0, target.lastIndexOf("@"));
  }),
);
const unpinned = [...self.keys()].filter((name) => !pinnedTargets.has(name)).sort();

if (process.argv.includes("--registry")) {
  const wanted = [...new Set(pins.map((line) => line.split(" -> ")[1]))];
  let unpublished = 0;
  for (const target of wanted) {
    const at = target.lastIndexOf("@");
    const name = target.slice(0, at);
    const version = target.slice(at + 1);
    let published = false;
    try {
      const response = await fetch(`https://registry.npmjs.org/${name.replace("/", "%2f")}`);
      if (response.ok) {
        const manifest = await response.json();
        published = Object.hasOwn(manifest.versions ?? {}, version);
      }
    } catch (error) {
      console.log(`  ? ${target}: registry unreachable (${error.message})`);
      continue;
    }
    if (!published) {
      unpublished += 1;
      console.log(`  MISSING ${target}: not on npm yet, publish it before any package that pins it`);
    }
  }
  console.log(
    unpublished === 0
      ? "  all pinned versions are on npm"
      : `  ${unpublished} pinned version(s) still unpublished - expected mid-release, fatal if published as is`,
  );
}

if (problems.length > 0) {
  for (const problem of problems) console.error(`FAIL ${problem}`);
  console.error(`check-versions: ${problems.length} problem(s)`);
  process.exit(1);
}

console.log(`check-versions: ${pins.length} internal pin(s) exact and self-consistent`);
for (const pin of pins) console.log(`  ${pin}`);
if (unpinned.length > 0) console.log(`  (not depended on by any sibling: ${unpinned.join(", ")})`);