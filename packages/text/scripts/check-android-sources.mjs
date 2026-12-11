#!/usr/bin/env node
// Android links from a hand-written source list (`NITRO_TEXT_SOURCES`), while the
// iOS podspec globs `cpp/**`. That asymmetry means a new .cpp file is picked up
// on iOS for free and silently missed on Android, where it shows up as an
// undefined symbol only when someone builds an APK - which is rare enough that
// `sha256.cpp` and `sentence_spans.cpp` went missing for several releases.
//
// This check is deliberately text-based: it asks "does this path appear in
// android/CMakeLists.txt at all", which is what the linker needs, and works for
// conditionally appended files (tokenizer) without parsing CMake.

import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const cppRoot = join(root, "cpp");
const androidCmake = join(root, "android", "CMakeLists.txt");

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
    found.push(relative(root, absolute).split(sep).join("/"));
  }
  return found;
}

const text = readFileSync(androidCmake, "utf8");
// Platform-exclusive translation units: the Android factory replaces the stub,
// and the stub replaces the real objects on desktop. Neither belongs in the APK.
const platformExclusive = new Set([
  "cpp/assets/bundled_assets_source.stub.cpp",
]);

const sources = walk(cppRoot).filter(
  // Tests compile on the host only.
  (path) => !path.startsWith("cpp/tests/") && !platformExclusive.has(path)
);

const missing = sources.filter((path) => !text.includes(path));

if (missing.length > 0) {
  console.error("android/CMakeLists.txt does not reference these sources:");
  for (const path of missing) console.error(`  ${path}`);
  console.error(
    "\nA file missing here links fine on iOS (the podspec globs cpp/**) and fails on Android with an undefined symbol."
  );
  process.exit(1);
}

console.log(`android sources: ${sources.length} file(s) all referenced`);
