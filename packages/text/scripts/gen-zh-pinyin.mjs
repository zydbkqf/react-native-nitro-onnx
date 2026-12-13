#!/usr/bin/env node
// Derives dict/zh/pinyin.bin from the Unicode Han Database (Unihan).
//
//   node scripts/gen-zh-pinyin.mjs --readings /path/to/Unihan_Readings.txt
//   node scripts/gen-zh-pinyin.mjs --readings ... --check
//
// The character set is kTGHZ2013 (《通用规范汉字表》, 8105 characters): that is
// the scope we chose to ship, not "every Han character Unihan knows". The
// reading is kMandarin's first one when present - it is defined as the most
// usual reading, and this table stores one reading per character - otherwise
// kTGHZ2013's first reading. Both fields come from the same Unihan release, so
// nothing is mixed across versions.
//
// Unihan writes tones as diacritics; CjkSpellEngine accepts ASCII letters plus
// an optional tone digit only, so `zhōng` becomes `zhong1`, `ü` becomes `v`
// (the parser has no `ü`) and the toneless form keeps no digit.
//
// `--check` compares bytes and never writes: a stale table must fail a check,
// not get silently rewritten.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const defaultOut = path.join(packageDir, "dict", "zh", "pinyin.bin");

const args = process.argv.slice(2);
const checkOnly = args.includes("--check");
const readingsIndex = args.indexOf("--readings");
const readingsFile = readingsIndex === -1 ? undefined : args[readingsIndex + 1];
const outIndex = args.indexOf("--out");
const outFile = outIndex === -1 ? defaultOut : args[outIndex + 1];

if (readingsFile === undefined || readingsFile.startsWith("--")) {
  console.error("gen-zh-pinyin: --readings needs a path to Unihan_Readings.txt");
  process.exit(1);
}
if (!fs.existsSync(readingsFile)) {
  console.error(`gen-zh-pinyin: ${readingsFile} does not exist`);
  process.exit(1);
}

const COMBINING_TONE = new Map([
  [0x0304, "1"], // macron
  [0x0301, "2"], // acute
  [0x030c, "3"], // caron
  [0x0300, "4"], // grave
]);

/** Tone-marked Unihan reading to `letters + optional tone digit`, or null. */
function toAsciiSyllable(raw) {
  let tone = "";
  let diaeresis = false;
  const letters = [];
  for (const character of raw.normalize("NFD")) {
    const codePoint = character.codePointAt(0);
    if (codePoint >= 0x0300 && codePoint <= 0x036f) {
      const digit = COMBINING_TONE.get(codePoint);
      if (digit !== undefined) {
        tone = digit;
      } else if (codePoint === 0x0308) {
        diaeresis = true;
      } else if (codePoint !== 0x0302 && codePoint !== 0x0306) {
        return null; // an accent we have no rule for must not be guessed at
      }
      continue;
    }
    letters.push(character);
  }
  let base = letters.join("");
  if (diaeresis) base = base.replaceAll("u", "v");
  if (!/^[a-z]+$/.test(base)) return null;
  return base + tone;
}

const source = fs.readFileSync(readingsFile, "utf8");
const mandarin = new Map();
const tghz = new Map();
let version = "";
let date = "";
for (const line of source.split("\n")) {
  if (line.startsWith("# Unicode Version")) {
    version = line.slice("# Unicode Version".length).trim();
    continue;
  }
  if (line.startsWith("# Date:")) {
    date = line.slice("# Date:".length).trim();
    continue;
  }
  if (!line.startsWith("U+")) continue;
  const [code, field, value] = line.split("\t");
  if (value === undefined) continue;
  const codePoint = Number.parseInt(code.slice(2), 16);
  if (field === "kMandarin") mandarin.set(codePoint, value);
  else if (field === "kTGHZ2013") tghz.set(codePoint, value);
}
if (version === "" || tghz.size === 0) {
  console.error("gen-zh-pinyin: the file does not look like Unihan_Readings.txt");
  process.exit(1);
}

// kTGHZ2013 tokens look like `131.140:háng` or `223.010,223.020:liǎo`.
function firstTghzReading(value) {
  const token = value.split(/\s+/)[0];
  const colon = token.lastIndexOf(":");
  return colon === -1 ? token : token.slice(colon + 1);
}

const rows = [];
const failures = [];
for (const codePoint of [...tghz.keys()].sort((left, right) => left - right)) {
  const raw = mandarin.has(codePoint)
    ? mandarin.get(codePoint).split(/\s+/)[0]
    : firstTghzReading(tghz.get(codePoint));
  const syllable = toAsciiSyllable(raw);
  if (syllable === null) {
    failures.push(`${String.fromCodePoint(codePoint)} ${raw}`);
    continue;
  }
  rows.push([String.fromCodePoint(codePoint), syllable]);
}
if (failures.length > 0) {
  console.error(`gen-zh-pinyin: ${failures.length} reading(s) cannot be written as ASCII:`);
  for (const failure of failures.slice(0, 20)) console.error(`  ${failure}`);
  process.exit(1);
}

const digest = crypto.createHash("sha256").update(source).digest("hex");
const groups = new Map();
for (const [, syllable] of rows) {
  const toneless = syllable.replace(/[0-9]/g, "");
  groups.set(toneless, (groups.get(toneless) ?? 0) + 1);
}
const largest = [...groups.values()].reduce((best, size) => Math.max(best, size), 0);

const header = [
  "# dict/zh/pinyin.bin - char<TAB>syllable, one reading per character.",
  `# Source: Unihan_Readings.txt from the Unicode Han Database, Unicode ${version} (${date}).`,
  `#   sha256(Unihan_Readings.txt) = ${digest}`,
  "#   https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip",
  "# Licence: Unicode License v3 (Unicode-3.0). See dict/zh/LICENSE-DATA.",
  "# Scope: the kTGHZ2013 character set (《通用规范汉字表》, 8105 characters).",
  "# Reading: kMandarin's first reading when present (it is the most usual one),",
  "#   otherwise kTGHZ2013's first reading. One reading per character: the engine",
  "#   keys by character, so a polyphonic character keeps only this one.",
  "# Spelling: tones are digits (1-4, toneless keeps none), u-umlaut is written v.",
  "# Generated by scripts/gen-zh-pinyin.mjs; do not edit by hand.",
  `# ${rows.length} characters, ${groups.size} toneless syllables, largest group ${largest}.`,
  "",
];

const text = header.join("\n") + rows.map(([character, syllable]) => `${character}\t${syllable}`).join("\n") + "\n";

if (checkOnly) {
  if (!fs.existsSync(outFile)) {
    console.error(`check:zh-pinyin: ${outFile} is missing; run gen:zh-pinyin`);
    process.exit(1);
  }
  const stored = fs.readFileSync(outFile, "utf8");
  if (stored !== text) {
    console.error("check:zh-pinyin: dict/zh/pinyin.bin is stale; run gen:zh-pinyin");
    process.exit(1);
  }
  console.log(`check:zh-pinyin: OK (${rows.length} characters, ${groups.size} syllables)`);
  process.exit(0);
}

fs.writeFileSync(outFile, text);
console.log(
  `gen:zh-pinyin: ${path.relative(packageDir, outFile)} - ${rows.length} characters, ` +
    `${groups.size} toneless syllables, largest group ${largest}, ${Buffer.byteLength(text)} bytes`,
);