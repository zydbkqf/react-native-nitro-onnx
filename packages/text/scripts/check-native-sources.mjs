#!/usr/bin/env node
// Checks that both mobile build systems actually compile every translation unit.
//
//   npm run check:native-sources
//
// Two listing styles, one failure mode:
//   - android/CMakeLists.txt lists files one by one, so a new .cpp is simply
//     absent from the APK;
//   - NitroOnnxText.podspec globs directories, so a new *directory* is absent
//     from the pod.
// Either way the symbol is missing only at link time, which in this repository
// happens when someone builds an app - rarely, and usually several commits late.
// That is how sha256.cpp and sentence_spans.cpp went missing on Android for
// several releases, and how cpp/capability/ briefly went missing on iOS.
//
// Both checks are text-based on purpose: they ask "will the linker see this
// file", not "which target owns it", so conditionally appended sources (the
// tokenizer) pass without the script evaluating CMake or Ruby.

import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const cppRoot = join(root, "cpp");
const androidCmake = join(root, "android", "CMakeLists.txt");
const podspec = join(root, "NitroOnnxText.podspec");

// Platform-exclusive translation units: the Android factory replaces the desktop
// stub, and the stub replaces the real objects there. Neither belongs in an APK.
const platformExclusive = new Set(["cpp/assets/bundled_assets_source.stub.cpp"]);

/** Every `.cpp` under `cpp/`, minus files that never enter a device build. */
function walk(dir) {
  const found = [];
  for (const name of readdirSync(dir)) {
    const absolute = join(dir, name);
    if (statSync(absolute).isDirectory()) {
      found.push(...walk(absolute));
      continue;
    }
    if (!name.endsWith(".cpp")) continue;
    const rel = relative(root, absolute).split(sep).join("/");
    if (rel.startsWith("cpp/tests/") || platformExclusive.has(rel)) continue;
    found.push(rel);
  }
  return found;
}

const sources = walk(cppRoot);
const problems = [];

// 1. Android: every file must be named.
const androidText = readFileSync(androidCmake, "utf8");
for (const path of sources) {
  if (!androidText.includes(path)) problems.push(`android/CMakeLists.txt is missing ${path}`);
}

// 2. iOS: every directory that contains a translation unit must be globbed.
const podText = readFileSync(podspec, "utf8");
const directories = new Set(
  sources.map((path) => {
    const parts = path.split("/");
    // Files that sit directly in cpp/ are covered by the `cpp/*` entry.
    return parts.length === 2 ? "cpp" : parts.slice(0, 2).join("/");
  }),
);
for (const directory of directories) {
  // Any glob for the directory counts: `cpp/platform/` uses `*.{h,hpp,mm,cpp}`
  // because it also carries Objective-C++.
  const prefix = `${directory}/*`;
  if (!podText.includes(prefix)) problems.push(`NitroOnnxText.podspec has no source glob for ${directory}/`);
}

if (problems.length > 0) {
  for (const problem of problems) console.error(problem);
  console.error(
    "\nA unit missing from one platform links fine on the other and fails with an undefined symbol on the device.",
  );
  process.exit(1);
}

console.log(`native sources: ${sources.length} file(s) in ${directories.size} director(ies), both builds covered`);