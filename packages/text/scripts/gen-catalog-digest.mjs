#!/usr/bin/env node
// Derives catalog digests and the human-readable catalog from
// assets/model-catalog.json. Writes:
//
//   assets/model-catalog.digests.json   machine-readable, for CI contract tests
//   assets/model-catalog.md             generated, never edited by hand
//
//   npm run gen:catalog-digest       write both
//   npm run check:catalog-digest     compare only
//
// The digests do not go back into model-catalog.json: that file is the input,
// and a generator that writes its own input has no way to tell "changed by a
// person" from "changed by the last run".

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  assertCatalogSemantics,
  assertDeclarationShape,
  checkDeclarationAgainstSchema,
  digestsForCatalog,
  renderCatalogMarkdown,
} from "./lib/catalog.mjs";
import { canonicalize, formatJsonFile, readJsonFile } from "./lib/jcs.mjs";
import { assertValid } from "./lib/schema.mjs";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const packageDir = path.resolve(scriptDir, "..");
const assetsDir = path.join(packageDir, "assets");

const catalogFile = path.join(assetsDir, "model-catalog.json");
const schemaFile = path.join(assetsDir, "schema", "model-catalog.schema.json");
const fieldsFile = path.join(assetsDir, "catalog-semantic-fields.json");
const digestsFile = path.join(assetsDir, "model-catalog.digests.json");
const markdownFile = path.join(assetsDir, "model-catalog.md");

const checkOnly = process.argv.includes("--check");

if (!fs.existsSync(catalogFile)) {
  console.error(
    "gen:catalog-digest: assets/model-catalog.json does not exist yet.\n" +
      "  The catalog needs decided models (task, artifacts, tokenizer files with hashes);\n" +
      "  shipping placeholder entries would make the digests meaningless. A model is\n" +
      "  chosen (Unbabel/gec-t5_small, see README \"What is measured\") but it is not\n" +
      "  bundled, so there is still no artifact inside the container to hash;\n" +
      "  only the tests exercise this generator.",
  );
  process.exit(1);
}

const schema = readJsonFile(fs, schemaFile).value;
const catalog = readJsonFile(fs, catalogFile).value;
const declaration = assertDeclarationShape(readJsonFile(fs, fieldsFile).value);

assertValid(schema, catalog, "assets/model-catalog.json");
try {
  assertCatalogSemantics(catalog);
} catch (error) {
  console.error(`gen:catalog-digest: ${error.message}`);
  process.exit(1);
}

const completeness = checkDeclarationAgainstSchema(schema, declaration);
if (completeness.length > 0) {
  console.error("catalog-semantic-fields.json is out of sync with the schema:");
  for (const problem of completeness) console.error(`  - ${problem}`);
  process.exit(1);
}

const digests = digestsForCatalog(catalog, declaration);
const markdown = renderCatalogMarkdown(catalog, digests, declaration);
const digestsText = formatJsonFile(digests);

if (checkOnly) {
  const problems = [];
  if (!fs.existsSync(digestsFile)) problems.push("assets/model-catalog.digests.json is missing");
  else {
    const stored = readJsonFile(fs, digestsFile).value;
    if (canonicalize(stored) !== canonicalize(digests)) problems.push("assets/model-catalog.digests.json is stale");
  }
  if (!fs.existsSync(markdownFile)) problems.push("assets/model-catalog.md is missing");
  else if (fs.readFileSync(markdownFile, "utf8") !== markdown) problems.push("assets/model-catalog.md is stale");

  if (problems.length > 0) {
    console.error("check:catalog-digest: out of date");
    for (const problem of problems) console.error(`  - ${problem}`);
    process.exit(1);
  }
  console.log(`check:catalog-digest: ok (${digests.entries.length} entr(ies))`);
  process.exit(0);
}

fs.writeFileSync(digestsFile, digestsText, "utf8");
fs.writeFileSync(markdownFile, markdown, "utf8");
console.log(`gen:catalog-digest: ${digests.entries.length} entr(ies)`);
for (const entry of digests.entries) {
  console.log(`  ${entry.id}: catalogEntryDigest ${entry.catalogEntryDigest.slice(0, 16)}…`);
}