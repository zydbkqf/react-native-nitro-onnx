#!/usr/bin/env node
// Measures a built artifact — a `.app` directory or an `.apk` file — and prints
// the total plus the biggest contributors.
//
//   node scripts/package-size.mjs --app /path/to/App.app
//   node scripts/package-size.mjs --apk /path/to/app-release.apk
//   node scripts/package-size.mjs --app App.app --exclude dep --json
//
// This is a measurement, not a gate, and the difference matters. A gate needs a
// reference build that only changes when the package changes; the probe apps this
// repository can build without a device carry the toy graphs and screening
// checkpoints under `dep/`, which is most of the bytes and none of the package.
// So the threshold lives with the integration app, and this script exists to make
// the number comparable between two builds of the same thing:
//
//   - both sides are measured the same way (allocated bytes, not `du` blocks),
//   - directories are summed by walking them, so a `.app` and an `.apk` entry are
//     the same kind of number,
//   - `--exclude` subtracts a subtree by name at the top level, and the subtotal
//     is printed separately so the exclusion is visible rather than implied.

import fs from "node:fs";
import path from "node:path";

const argValue = (name) => {
  const index = process.argv.indexOf(`--${name}`);
  if (index === -1) return undefined;
  const value = process.argv[index + 1];
  return value === undefined || value.startsWith("--") ? undefined : value;
};

const excluded = [];
for (let i = 0; i < process.argv.length; i += 1) {
  if (process.argv[i] === "--exclude") {
    const value = process.argv[i + 1];
    if (!value || value.startsWith("--")) {
      console.error("package-size: --exclude needs a name");
      process.exit(2);
    }
    excluded.push(value);
  }
}

const walk = (target) => {
  const stats = fs.statSync(target);
  if (stats.isFile()) return stats.size;
  let total = 0;
  for (const entry of fs.readdirSync(target, { withFileTypes: true })) {
    total += walk(path.join(target, entry.name));
  }
  return total;
};

const app = argValue("app");
const apk = argValue("apk");
if ((app === undefined) === (apk === undefined)) {
  console.error("package-size: pass exactly one of --app <dir> or --apk <file>");
  process.exit(2);
}
const root = path.resolve(app ?? apk);
if (!fs.existsSync(root)) {
  console.error(`package-size: ${root} does not exist`);
  process.exit(2);
}

// An `.apk` is a zip: the entries inside compete for the same budget as the file
// itself, so the file size is the number a store reports. Unzipping it here would
// measure something else. A `.app` is a directory whose total is what lands on
// disk, so both are "bytes of the artifact as shipped".
const total = apk === undefined ? walk(root) : fs.statSync(root).size;
// Entries only exist for a directory. An APK's internal breakdown needs a zip
// reader, and `unzip -l` is the right tool for that: this script answers "how
// big is the artifact", not "what is inside it".
const entries =
  apk === undefined
    ? fs
        .readdirSync(root, { withFileTypes: true })
        .map((entry) => ({ name: entry.name, bytes: walk(path.join(root, entry.name)) }))
        .sort((a, b) => b.bytes - a.bytes)
    : [];

const excludedBytes = entries.filter((entry) => excluded.includes(entry.name)).reduce((sum, e) => sum + e.bytes, 0);
const result = {
  artifact: root,
  kind: apk === undefined ? "app" : "apk",
  bytes: total,
  excluded: Object.fromEntries(entries.filter((e) => excluded.includes(e.name)).map((e) => [e.name, e.bytes])),
  countedBytes: total - excludedBytes,
  top: entries.slice(0, 8),
};

const mb = (bytes) => `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
if (process.argv.includes("--json")) {
  console.log(JSON.stringify(result, null, 2));
} else {
  console.log(`package-size: ${result.kind} ${mb(total)} (${total} bytes)`);
  for (const [name, bytes] of Object.entries(result.excluded)) {
    console.log(`  excluded ${name}: ${mb(bytes)}`);
  }
  if (excludedBytes > 0) console.log(`  counted: ${mb(result.countedBytes)} (${result.countedBytes} bytes)`);
  for (const entry of result.top) console.log(`  ${entry.name}: ${mb(entry.bytes)}`);
}