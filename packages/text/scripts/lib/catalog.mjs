// Catalog digests: what a result has to cite so it can be replayed.
//
// The field whitelist lives in `assets/catalog-semantic-fields.json`, not in this
// file. A list buried in a script is a list nobody updates when they add a field
// to the schema, and the failure mode is silent: the new field simply does not
// take part in the digest, so two different semantic configurations share one
// digest and history stops being replayable.

import { digestOf, sha256OfText } from "./jcs.mjs";

export const CATALOG_DIGEST_VERSION = 1;

export class CatalogError extends Error {
  constructor(message) {
    super(message);
    this.name = "CatalogError";
  }
}

/**
 * @typedef {{ version: number, fields: string[], excluded: string[], notes?: Record<string, string> }} SemanticFieldDeclaration
 */

/**
 * @param {unknown} value parsed `catalog-semantic-fields.json`
 * @returns {SemanticFieldDeclaration}
 */
export function assertDeclarationShape(value) {
  if (value === null || typeof value !== "object") {
    throw new CatalogError("catalog-semantic-fields.json must be an object");
  }
  if (value.version !== 1) {
    throw new CatalogError(`catalog-semantic-fields.json: version must be 1, got ${JSON.stringify(value.version)}`);
  }
  for (const key of ["fields", "excluded"]) {
    if (!Array.isArray(value[key]) || value[key].length === 0) {
      throw new CatalogError(`catalog-semantic-fields.json: ${key} must be a non-empty array`);
    }
    const seen = new Set();
    for (const name of value[key]) {
      if (typeof name !== "string" || name.length === 0) {
        throw new CatalogError(`catalog-semantic-fields.json: ${key} must hold strings`);
      }
      if (seen.has(name)) throw new CatalogError(`catalog-semantic-fields.json: ${key} lists "${name}" twice`);
      seen.add(name);
    }
  }
  const both = value.fields.filter((name) => value.excluded.includes(name));
  if (both.length > 0) {
    throw new CatalogError(`catalog-semantic-fields.json: ${both.join(", ")} is both semantic and excluded`);
  }
  return value;
}

/**
 * Every field of the entry schema must be classified, and every classified name
 * must exist. Both directions matter: the first catches "new field, forgot the
 * whitelist", the second catches a typo that would silently protect nothing.
 * @param {any} schema parsed `model-catalog.schema.json`
 * @param {SemanticFieldDeclaration} declaration
 * @returns {string[]} problems; empty means complete
 */
export function checkDeclarationAgainstSchema(schema, declaration) {
  const properties = Object.keys(schema?.$defs?.entry?.properties ?? {});
  if (properties.length === 0) throw new CatalogError("model-catalog.schema.json: $defs.entry.properties is empty");

  const problems = [];
  const declared = new Set([...declaration.fields, ...declaration.excluded]);

  for (const name of properties) {
    if (!declared.has(name)) {
      problems.push(`entry field "${name}" is neither semantic nor excluded in catalog-semantic-fields.json`);
    }
  }
  for (const name of declared) {
    if (!properties.includes(name)) {
      problems.push(`catalog-semantic-fields.json names "${name}", which is not an entry field`);
    }
  }
  return problems;
}

/**
 * Version plus every whitelisted field; a missing field is written as null, so
 * "absent" and "explicitly null" cannot produce two different digests.
 * @param {any} entry
 * @param {SemanticFieldDeclaration} declaration
 */
export function catalogEntryDigest(entry, declaration) {
  const input = { catalogEntryDigestVersion: CATALOG_DIGEST_VERSION };
  for (const name of declaration.fields) {
    input[name] = entry[name] ?? null;
  }
  return digestOf(input);
}

/**
 * Path uniqueness, checked per namespace. Three namespaces exist because the
 * three are resolved differently: tokenizer files against the model directory,
 * artifacts from the caller's `ModelPath`, external data against the graph's own
 * directory. The same string in two namespaces denotes two different files, so
 * comparing across namespaces would report conflicts that do not exist; that is
 * why the rule is "unique inside a namespace" rather than "unique everywhere".
 *
 * External data is the one place a repeated path is legitimate: an encoder and a
 * decoder can share one weights blob. Sharing is allowed only when the bytes are
 * the same, since otherwise the resolver has two answers for one path and no way
 * to choose.
 *
 * Without this check the digest is order-dependent in a way nothing notices:
 * duplicate paths tie under the path comparator, so declaration order leaks into
 * the digest, and the same file list produces different digests.
 * @param {any} catalog
 */
export function assertCatalogSemantics(catalog) {
  if (!Array.isArray(catalog?.entries) || catalog.entries.length === 0) {
    throw new CatalogError("model-catalog.json: entries must be a non-empty array");
  }

  const seenIds = new Set();
  for (const [index, entry] of catalog.entries.entries()) {
    const where = `entries[${index}] (${entry.id})`;
    if (seenIds.has(entry.id)) throw new CatalogError(`${where}: duplicate entry id "${entry.id}"`);
    seenIds.add(entry.id);

    assertUniquePaths(entry.tokenizer.files, `${where}.tokenizer.files`);
    assertUniquePaths(entry.artifacts, `${where}.artifacts`);

    const externals = new Map();
    for (const [artifactIndex, artifact] of entry.artifacts.entries()) {
      for (const [fileIndex, file] of (artifact.externalData ?? []).entries()) {
        const fileWhere = `${where}.artifacts[${artifactIndex}].externalData[${fileIndex}]`;
        const previous = externals.get(file.path);
        if (!previous) {
          externals.set(file.path, { ...file, where: fileWhere });
          continue;
        }
        if (previous.sha256 !== file.sha256 || previous.bytes !== file.bytes) {
          throw new CatalogError(
            `${fileWhere}: "${file.path}" is declared twice with different bytes ` +
              `(${previous.sha256.slice(0, 8)}…/${previous.bytes}B at ${previous.where}, ` +
              `${file.sha256.slice(0, 8)}…/${file.bytes}B here)`,
          );
        }
        // Same path, same bytes: a shared blob. Both references stay, the hash
        // appears twice in the digest, and the resolver reads one file.
      }
    }
  }
  return catalog;
}

/** @param {{ path: string }[]} files @param {string} where */
function assertUniquePaths(files, where) {
  const seen = new Set();
  for (const file of files) {
    if (seen.has(file.path)) throw new CatalogError(`${where}: "${file.path}" appears twice`);
    seen.add(file.path);
  }
}

/**
 * sha256 over sorted "path:sha256\n" lines, exactly as `TokenizerDigest` is
 * specified in the design. Not a substitute for per-file checks at load time:
 * comparing only the digest misses an added or removed file.
 * @param {{ files: { path: string, sha256: string }[] }} tokenizer
 */
export function tokenizerDigest(tokenizer) {
  // Sort by path, not by the assembled line. The two orders differ whenever one
  // path is a prefix of another (`a` and `a!`): comparing whole lines compares
  // `:` against `!` at the point the paths diverge, while the contract says the
  // order is decided by the path. A digest that depends on which collation the
  // implementation happened to use is not a contract.
  const lines = [...tokenizer.files]
    .sort((left, right) => (left.path < right.path ? -1 : left.path > right.path ? 1 : 0))
    .map((file) => `${file.path}:${file.sha256}\n`)
    .join("");
  return sha256OfText(lines);
}

/**
 * Identifies the model files: `role:sha256` lines sorted by role, then external
 * data lines sorted by path. Weights move => this moves.
 * @param {{ artifacts: any[] }} entry
 */
export function artifactsDigest(entry) {
  const artifacts = [...entry.artifacts].sort((a, b) => (a.role < b.role ? -1 : a.role > b.role ? 1 : 0));
  const lines = artifacts.map((artifact) => `${artifact.role}:${artifact.sha256}\n`);
  const external = [];
  for (const artifact of artifacts) {
    for (const file of artifact.externalData ?? []) external.push(`${file.path}:${file.sha256}\n`);
  }
  external.sort();
  return sha256OfText(lines.join("") + external.join(""));
}

/**
 * @param {any} catalog parsed `model-catalog.json`
 * @param {SemanticFieldDeclaration} declaration
 */
export function digestsForCatalog(catalog, declaration) {
  const entries = catalog.entries
    .map((entry) => ({
      id: entry.id,
      catalogEntryDigest: catalogEntryDigest(entry, declaration),
      tokenizerDigest: tokenizerDigest(entry.tokenizer),
      artifactsDigest: artifactsDigest(entry),
    }))
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return { catalogDigestVersion: CATALOG_DIGEST_VERSION, entries };
}

const TASK_NOTES = {
  embedding: "pooling / normalize / chunkAggregation decide how vectors are compared",
  rerank: "postprocess picks the logit; scores are not calibrated probabilities",
  nli: "premiseSide decides which text is the premise; id2label is positional",
  ner: "id2label order is the tag set; BIO prefixes must match the decoder",
  pos: "id2label order is the tag set; UD v2 labels",
  punct: "id2label order must match the chunker mapping table",
  dependency: "labelled arc prediction; tokenisation must match segment() output",
  lid: "shipped by the caller, not bundled: identity is the artifact digest",
  seq2seq: "internal only: fixed profile, greedy, no sampling parameters",
};

/**
 * Renders `assets/model-catalog.md`. JSON stays the source of truth; this file is
 * regenerated from it so the two cannot drift.
 * @param {any} catalog
 * @param {{ entries: any[] }} digests
 * @param {SemanticFieldDeclaration} declaration
 */
export function renderCatalogMarkdown(catalog, digests, declaration) {
  const byId = new Map(digests.entries.map((item) => [item.id, item]));
  const lines = [
    "# Model catalog",
    "",
    "<!-- Generated by packages/text/scripts/gen-catalog-digest.mjs. Do not edit by hand. -->",
    "",
    `Source of truth: \`assets/model-catalog.json\`. Digests: \`assets/model-catalog.digests.json\`.`,
    "",
    `catalogEntryDigest v${CATALOG_DIGEST_VERSION} covers: ${declaration.fields.map((name) => `\`${name}\``).join(", ")}.`,
    "",
    `Excluded: ${declaration.excluded.map((name) => `\`${name}\``).join(", ")}.`,
    "",
  ];

  for (const entry of catalog.entries) {
    const digest = byId.get(entry.id);
    lines.push(`## ${entry.id}`, "");
    lines.push(`- task: \`${entry.task}\``);
    lines.push(`- architecture: \`${entry.architecture}\``);
    lines.push(`- languages: ${entry.languages.map((code) => `\`${code}\``).join(", ")}`);
    lines.push(`- revision: \`${entry.revision}\``);
    lines.push(`- catalogEntryDigest: \`${digest.catalogEntryDigest}\``);
    lines.push(`- tokenizerDigest: \`${digest.tokenizerDigest}\``);
    lines.push(`- artifactsDigest: \`${digest.artifactsDigest}\``);
    lines.push("");

    lines.push("| role | path | bytes | sha256 |");
    lines.push("| --- | --- | --- | --- |");
    for (const artifact of entry.artifacts) {
      lines.push(`| ${artifact.role} | \`${artifact.path}\` | ${artifact.bytes} | \`${artifact.sha256.slice(0, 16)}…\` |`);
    }
    lines.push("");

    const note = TASK_NOTES[entry.task];
    if (note) lines.push(`> ${note}`, "");
    if (entry.notes) lines.push(entry.notes, "");
  }

  return `${lines.join("\n").trimEnd()}\n`;
}