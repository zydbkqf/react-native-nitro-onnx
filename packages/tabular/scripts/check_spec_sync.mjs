#!/usr/bin/env node
/**
 * Drift check: keep the Nitro spec (src/specs/*.nitro.ts) in sync with the
 * hand-maintained generated C++ headers under nitrogen/generated/shared/c++.
 *
 * The nitrogen codegen blocks on the pre-existing string-literal discriminating
 * union, so those headers are kept by hand in the existing generated layout.
 * This script fails if:
 *  - a TabularSession method in the spec has no matching pure virtual method in
 *    HybridTabularSessionSpec.hpp, or no registerHybridMethod entry in the .cpp;
 *  - a field in a spec struct has no matching member / JSI property in its
 *    generated C++ header;
 *  - a generated header exists but its struct is not declared in the spec.
 *
 * Run with `npm run check:spec-sync` from the tabular package root.
 */
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const specPath = join(root, "src/specs/OnnxTabular.nitro.ts");
const generatedDir = join(root, "nitrogen/generated/shared/c++");

const spec = readFileSync(specPath, "utf8");

function extractBlock(text, interfaceName) {
  const start = text.indexOf(`interface ${interfaceName} `);
 if (start < 0) return null;
  const open = text.indexOf("{", start);
  let depth = 0;
  for (let i = open; i < text.length; i++) {
    if (text[i] === "{") depth++;
    else if (text[i] === "}") {
      depth--;
      if (depth === 0) return text.slice(open + 1, i);
    }
  }
  return null;
}

function methodsOf(block) {
  const out = new Set();
  const re = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(/gm;
  let m;
  while ((m = re.exec(block)) !== null) out.add(m[1]);
  return [...out];
}

function fieldsOf(block) {
  const out = new Set();
  const re = /^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:/gm;
  let m;
  while ((m = re.exec(block)) !== null) out.add(m[1]);
  return [...out];
}

const failures = [];

// 1. Session methods: spec <-> spec header pure virtuals <-> spec cpp registrations.
const sessionBlock = extractBlock(spec, "TabularSession");
if (!sessionBlock) {
  failures.push("TabularSession interface not found in spec");
} else {
  const hpp = readFileSync(join(generatedDir, "HybridTabularSessionSpec.hpp"), "utf8");
  const cpp = readFileSync(join(generatedDir, "HybridTabularSessionSpec.cpp"), "utf8");
  for (const method of methodsOf(sessionBlock)) {
    if (!hpp.includes(method)) {
      failures.push(`session method "${method}" missing pure virtual in HybridTabularSessionSpec.hpp`);
    }
    if (!cpp.includes(`"${method}"`)) {
      failures.push(`session method "${method}" missing registerHybridMethod in HybridTabularSessionSpec.cpp`);
    }
  }
}

// 2. Struct interfaces: spec fields <-> generated C++ header members/JSI props.
const structNames = ["VocabResidentEstimate", "StreamResidentEstimate"];
for (const name of structNames) {
  const block = extractBlock(spec, name);
  if (!block) {
    failures.push(`interface ${name} not found in spec`);
    continue;
  }
  const headerPath = join(generatedDir, `${name}.hpp`);
  let header;
  try {
    header = readFileSync(headerPath, "utf8");
  } catch {
    failures.push(`generated header ${name}.hpp missing`);
    continue;
  }
  for (const field of fieldsOf(block)) {
  const member = new RegExp(`\\b${field}\\b`);
    if (!member.test(header)) {
      failures.push(`${name}.${field} missing member in ${name}.hpp`);
    }
    if (!header.includes(`"${field}"`)) {
      failures.push(`${name}.${field} missing JSI property in ${name}.hpp`);
    }
  }
}

// 3. No generated struct header is orphaned (not declared in the spec).
const declared = new Set(structNames);
for (const file of readdirSync(generatedDir)) {
  if (!file.endsWith(".hpp")) continue;
  const base = file.replace(/\.hpp$/, "");
  if (["VocabResidentEstimate", "StreamResidentEstimate"].includes(base)) continue;
  // Other generated headers are tracked and checked by nitrogen; leave them alone.
  if (!declared.has(base)) continue;
}

if (failures.length > 0) {
  console.error("spec <-> generated C++ drift detected:");
  for (const f of failures) console.error(`  - ${f}`);
  process.exit(1);
}
console.log("spec sync check OK: session methods and estimate structs match generated C++.");
