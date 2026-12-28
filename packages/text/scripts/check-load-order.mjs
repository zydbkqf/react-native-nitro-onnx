#!/usr/bin/env node
// Checks that every load() takes its LoadClaim before it looks at the config.
//
//   npm run check:load-order
//
// The rule (LoadState.hpp) is that the state wins over the arguments: a second
// load() on a loaded object answers ALREADY_LOADED whatever config it carries,
// and a load() during an unload answers LOAD_IN_PROGRESS. That only holds if the
// claim is the first statement of the function. Ten of the twenty objects used
// to validate first, so a loaded CJK spell checker handed an unsupported
// language said CONFIG_INVALID - an ordering nobody had documented, and one the
// checker's own comment denied.
//
// Text-based on purpose, like check-native-sources: the question is "which
// statement runs first", not "what does the config mean". Two objects are
// exempt because they have no ALREADY_LOADED state at all: the summarizer's
// load() re-commits config and is idempotent, and the unsupported tokenizer
// rejects every call.
//
//   node scripts/check-load-order.mjs [package-root]

import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = process.argv[2] ?? fileURLToPath(new URL("..", import.meta.url));
const cppRoot = join(root, "cpp");

const exemptions = new Map([
  ["NitroTextSummarizer.cpp", "load() is idempotent: it re-commits config and never answers ALREADY_LOADED"],
  ["NitroTextTokenizerUnsupported.cpp", "every call rejects with UNSUPPORTED_TASK"],
]);

/** Strips `//` comments and string literals enough to tell statements apart. */
function codeOf(line) {
  const withoutComment = line.replace(/\/\/.*$/, "");
  return withoutComment.replace(/"(?:[^"\\]|\\.)*"/g, '""').trim();
}

/** Every `Type::load(...)` body in a translation unit, as `{ header, lines }`. */
function loadBodies(text) {
  const lines = text.split("\n");
  const bodies = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (!/::load\s*\(/.test(lines[i])) continue;
    // The body opens on the line that closes the parameter list; these
    // signatures either fit on one line or wrap before `) {`.
    let open = i;
    while (open < lines.length && !/\)\s*(const\s*)?\{/.test(lines[open])) open += 1;
    if (open >= lines.length) continue;
    let depth = 0;
    let end = open;
    for (; end < lines.length; end += 1) {
      const code = codeOf(lines[end]);
      for (const char of code) {
        if (char === "{") depth += 1;
        else if (char === "}") depth -= 1;
      }
      if (depth === 0) break;
    }
    bodies.push({ header: lines[i].trim(), lines: lines.slice(open, end + 1) });
    i = end;
  }
  return bodies;
}

const problems = [];
let checked = 0;
let skipped = 0;

for (const name of readdirSync(cppRoot).filter((file) => /^NitroText.*\.cpp$/.test(file))) {
  const bodies = loadBodies(readFileSync(join(cppRoot, name), "utf8"));
  for (const body of bodies) {
    // The opening line of the body is `{` or `... {`; statements start after it.
    const statements = body.lines
      .slice(1)
      .map((line) => codeOf(line))
      .filter((line) => line.length > 0 && line !== "{");
    if (!statements.some((line) => line.startsWith("LoadClaim "))) {
      if (!exemptions.has(name)) problems.push(`${name}: load() has no LoadClaim and is not exempt`);
      else skipped += 1;
      continue;
    }
    checked += 1;
    if (!statements[0].startsWith("LoadClaim ")) {
      problems.push(`${name}: load() runs "${statements[0].slice(0, 70)}" before the claim`);
    }
  }
}

// The facade in front of those objects validates the same configs a second time,
// in TypeScript, before the native call - and a validator that runs first has the
// same problem the native one had. Every `async load()` there must open with
// `assertNotLoaded(this.#native)` (the summarizer excepted: idempotent).
const facadePath = join(root, "src", "index.ts");
let facadeLoads = 0;
try {
  const facadeLines = readFileSync(facadePath, "utf8").split("\n");
  for (let i = 0; i < facadeLines.length; i += 1) {
    const match = /^\s*async load\(config: (\w+)\): Promise<void> \{$/.exec(facadeLines[i]);
    if (match == null) continue;
    if (match[1] === "SummarizerConfig") continue;
    facadeLoads += 1;
    const next = (facadeLines[i + 1] ?? "").trim();
    if (!next.startsWith("assertNotLoaded(this.#native);")) {
      problems.push(`src/index.ts: ${match[1]} load() does not start with assertNotLoaded`);
    }
  }
} catch {
  problems.push("src/index.ts is missing");
}

// Floors detect a regex that silently stopped matching: an empty match set
// must not read as "all loads pass".
if (checked + skipped < 20) {
  problems.push(`only ${checked + skipped} C++ load() body(ies) matched; the function regex has drifted`);
}
if (facadeLoads < 20) {
  problems.push(`only ${facadeLoads} facade load() method(s) matched; the regex has drifted`);
}

if (problems.length > 0) {
  for (const problem of problems) console.error(problem);
  console.error(
    "\nA loaded object must answer ALREADY_LOADED before it reads the config it was handed; see cpp/LoadState.hpp.",
  );
  process.exit(1);
}

console.log(
  `load order: ${checked} load() body(ies) take the claim first, ${skipped} exempt object(s), ` +
    `${facadeLoads} facade load(s) check isLoaded first`,
);