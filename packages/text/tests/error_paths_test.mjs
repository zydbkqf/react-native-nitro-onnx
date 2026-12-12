// Error paths: the registry says which declared codes nothing raises. Both
// directions have to fail, or the registry becomes a place where gaps go to be
// forgotten: an unregistered silent code is an undocumented promise, and a
// registered code that gained a throw site is a stale excuse.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

import { analyse, collectReferences, parseCodes, report } from "../scripts/check-error-paths.mjs";

const packageDir = path.resolve(import.meta.dirname, "..");
const registry = JSON.parse(fs.readFileSync(path.join(packageDir, "tests/fixtures/error-code-status.json"), "utf8"));

const defText = `
// comment
NITRO_TEXT_ERROR_CODE(InvalidInput, "INVALID_INPUT")
NITRO_TEXT_ERROR_CODE(ConfigInvalid, "CONFIG_INVALID")
NITRO_TEXT_ERROR_CODE(RequestCancelled, "REQUEST_CANCELLED")
`;

test("parseCodes reads the enumerator and the wire name, skipping comments", () => {
  assert.deepEqual(parseCodes(defText), [
    { code: "InvalidInput", wire: "INVALID_INPUT" },
    { code: "ConfigInvalid", wire: "CONFIG_INVALID" },
    { code: "RequestCancelled", wire: "REQUEST_CANCELLED" },
  ]);
});

test("a throw site is counted once per occurrence, with its line", () => {
  const files = { "cpp/a.cpp": 'throw TextException(TextErrorCode::InvalidInput, "x");\n', "cpp/b.cpp": "\n\nTextErrorCode::InvalidInput" };
  const references = collectReferences(Object.keys(files), (file) => files[file]);
  assert.deepEqual(references.get("InvalidInput"), [
    { file: "cpp/a.cpp", line: 1 },
    { file: "cpp/b.cpp", line: 3 },
  ]);
  assert.equal(references.has("ConfigInvalid"), false);
});

test("a declared code with no throw site must be registered", () => {
  const codes = parseCodes(defText);
  const references = collectReferences(["cpp/a.cpp"], () => "TextErrorCode::InvalidInput");
  const { problems } = analyse({ codes, references, registry: { reserved: { RequestCancelled: { reason: "no" } } } });
  assert.equal(problems.length, 1);
  assert.match(problems[0], /CONFIG_INVALID .* nothing raises it/);
});

test("a registered code that does have a throw site is stale, not satisfied", () => {
  const codes = parseCodes(defText);
  const references = collectReferences(["cpp/a.cpp"], () => "TextErrorCode::InvalidInput\nTextErrorCode::RequestCancelled");
  const { problems } = analyse({
    codes,
    references,
    registry: { reserved: { RequestCancelled: { reason: "no" }, ConfigInvalid: { reason: "no" } } },
  });
  assert.equal(problems.length, 1);
  assert.match(problems[0], /REQUEST_CANCELLED .* registered as reserved but raised at cpp\/a\.cpp:2/);
});

test("registry entries must exist in the def and carry a reason", () => {
  const codes = parseCodes(defText);
  const references = collectReferences(["cpp/a.cpp"], () => "TextErrorCode::InvalidInput\nTextErrorCode::ConfigInvalid");
  const { problems } = analyse({
    codes,
    references,
    registry: { reserved: { Bogus: { reason: "typo" }, RequestCancelled: { reason: "  " } } },
  });
  assert.deepEqual(problems.sort(), [
    'error-code-status.json registers "Bogus", which TextErrors.def does not declare',
    'error-code-status.json registers "RequestCancelled" without a reason',
  ]);
});

test("the checked-in registry matches the shipped sources today", () => {
  const shipped = parseCodes(fs.readFileSync(path.join(packageDir, "cpp/TextErrors.def"), "utf8"));
  const root = path.join(packageDir, "cpp");
  const files = [];
  const walk = (dir) => {
    for (const name of fs.readdirSync(dir)) {
      const absolute = path.join(dir, name);
      if (fs.statSync(absolute).isDirectory()) {
        walk(absolute);
        continue;
      }
      if (!/\.(cpp|hpp|mm)$/.test(name)) continue;
      const rel = path.relative(packageDir, absolute).split(path.sep).join("/");
      if (!rel.startsWith("cpp/tests/")) files.push(rel);
    }
  };
  walk(root);
  const references = collectReferences(files, (file) => fs.readFileSync(path.join(packageDir, file), "utf8"));

  const { problems } = analyse({ codes: shipped, references, registry });
  assert.deepEqual(problems, []);

  const summary = report({ codes: shipped, references });
  assert.equal(summary.total, 30);
  assert.deepEqual(summary.reserved.sort(), [
    "COMPONENT_UNAVAILABLE",
    "LEMMA_NOT_FOUND",
    "MODEL_SEMANTIC_MISMATCH",
    "PREFIX_BOUNDARY_UNRESOLVED",
    "PREFIX_UNSUPPORTED",
    "TOKENIZER_LAYOUT_UNSUPPORTED",
  ]);
  // REQUEST_CANCELLED and MEMORY_LIMIT_EXCEEDED left this list when the
  // rewriter landed: cancellation and the memory cap are the two ways a decode
  // can stop without a result, so they are now raised by a shipped path.
  assert.equal(summary.raised, 24);
});