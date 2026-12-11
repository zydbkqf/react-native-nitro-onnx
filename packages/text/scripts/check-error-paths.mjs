#!/usr/bin/env node
// Checks that every declared error code has a place that raises it, or is
// registered as reserved with a reason.
//
//   npm run check:error-paths
//
// `TextErrors.def` is a contract with callers: the JS side declares exactly the
// same set, so a code can be switched over before any component produces it.
// That is deliberate for codes whose component has not landed yet, but it is
// also how a code can quietly stay a promise for a year - declared on both
// sides, documented in README, raised by nothing. The registry in
// tests/fixtures/error-code-status.json is the list of promises; this check
// makes sure the list stays honest in both directions:
//
//   - a code with no `TextErrorCode::` reference anywhere must be in the
//     registry, otherwise it is a promise nobody remembered making;
//   - a registered code that *does* have a reference must leave the registry,
//     otherwise the registry starts claiming gaps that no longer exist.
//
// The scan is textual on purpose. It answers "can a caller ever see this code",
// not "which branch raises it" - evaluating C++ is not the job here, and a
// false positive (a reference in dead code) still means someone wired it.

import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const defPath = join(root, "cpp", "TextErrors.def");
const registryPath = join(root, "tests", "fixtures", "error-code-status.json");

/** Enumerators from the def file, in declaration order. */
export function parseCodes(defText) {
  const codes = [];
  const pattern = /^NITRO_TEXT_ERROR_CODE\(\s*(\w+)\s*,\s*"([A-Z0-9_]+)"\s*\)/gm;
  for (const match of defText.matchAll(pattern)) codes.push({ code: match[1], wire: match[2] });
  return codes;
}

/** `.cpp`/`.hpp`/`.mm` under `cpp/`, minus the tests that raise codes on purpose. */
export function walkSources(dir, base = root, found = []) {
  for (const name of readdirSync(dir)) {
    const absolute = join(dir, name);
    if (statSync(absolute).isDirectory()) {
      walkSources(absolute, base, found);
      continue;
    }
    if (!/\.(cpp|hpp|mm)$/.test(name)) continue;
    const rel = relative(base, absolute).split(sep).join("/");
    if (rel.startsWith("cpp/tests/")) continue;
    found.push(rel);
  }
  return found;
}

function lineOf(text, index) {
  return text.slice(0, index).split("\n").length;
}

/** reference[code] = [{ file, line }] for every `TextErrorCode::X` occurrence. */
export function collectReferences(files, read) {
  const references = new Map();
  for (const file of files) {
    const text = read(file);
    const pattern = /TextErrorCode::(\w+)/g;
    for (const match of text.matchAll(pattern)) {
      const list = references.get(match[1]) ?? [];
      list.push({ file, line: lineOf(text, match.index) });
      references.set(match[1], list);
    }
  }
  return references;
}

export function analyse({ codes, references, registry }) {
  const problems = [];
  const known = new Set(codes.map((entry) => entry.code));

  for (const [code, entry] of Object.entries(registry.reserved ?? {})) {
    if (!known.has(code)) problems.push(`error-code-status.json registers "${code}", which TextErrors.def does not declare`);
    if (typeof entry.reason !== "string" || entry.reason.trim() === "") {
      problems.push(`error-code-status.json registers "${code}" without a reason`);
    }
  }

  for (const { code, wire } of codes) {
    const sites = references.get(code) ?? [];
    const reserved = Object.hasOwn(registry.reserved ?? {}, code);
    if (sites.length === 0 && !reserved) {
      problems.push(`${wire} (${code}) is declared but nothing raises it - wire it or register it as reserved`);
    }
    if (sites.length > 0 && reserved) {
      const first = sites[0];
      problems.push(`${wire} (${code}) is registered as reserved but raised at ${first.file}:${first.line}`);
    }
  }

  for (const code of references.keys()) {
    if (!known.has(code)) problems.push(`cpp references TextErrorCode::${code}, which TextErrors.def does not declare`);
  }

  return { problems };
}

export function report({ codes, references }) {
  const reserved = codes.filter((entry) => (references.get(entry.code) ?? []).length === 0);
  return { total: codes.length, raised: codes.length - reserved.length, reserved: reserved.map((entry) => entry.wire) };
}

function main() {
  const defText = readFileSync(defPath, "utf8");
  const registry = JSON.parse(readFileSync(registryPath, "utf8"));
  const codes = parseCodes(defText);
  const references = collectReferences(walkSources(join(root, "cpp")), (file) => readFileSync(join(root, file), "utf8"));
  const { problems } = analyse({ codes, references, registry });
  const summary = report({ codes, references });

  if (problems.length > 0) {
    for (const problem of problems) console.error(problem);
    console.error(
      "\nA declared code nobody raises is a promise; an unregistered one is a promise nobody wrote down.",
    );
    process.exit(1);
  }

  console.log(
    `error paths: ${summary.total} code(s), ${summary.raised} raised, ${summary.reserved.length} reserved`,
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();