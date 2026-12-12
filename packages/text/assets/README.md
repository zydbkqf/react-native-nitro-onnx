# `packages/text/assets`

Metadata for the data that ships with this package. Everything here is
committed and included in the npm tarball; `dev/` is local notes and is
gitignored, so anything a build or a runtime needs has to live in this
directory.

Two kinds of file: hand-written declarations, and artifacts derived from them.
No file is both.

| File | Maintained by | Consumed by |
|---|---|---|
| `schema/assets-manifest.schema.json` | hand | `gen-assets-manifest` |
| `schema/model-catalog.schema.json` | hand | `gen-catalog-digest`, contract tests |
| `schema/capability-manifest.schema.json` | hand | `check-capability-manifest` |
| `schema/g7-probe-corpus.schema.json` | hand | `check-g7-probe-corpus` |
| `assets-sources.json` | hand | `gen-assets-manifest` |
| `assets-manifest.json` | generated | native build, runtime self-check |
| `catalog-semantic-fields.json` | hand | `gen-catalog-digest` |
| `model-catalog.json` | hand | `gen-catalog-digest` (absent until a model is chosen) |
| `model-catalog.digests.json`, `model-catalog.md` | generated | contract tests, docs |
| `capability-manifest.json` | hand | `capabilities()`, aggregation |
| `capability-aggregation-golden.json` | hand | `check-capability-manifest`, later the C++ runtime |
| `g7-probe-corpus.json` | hand | load-time G7 token-boundary probe |

## Conventions

- **JSON is canonical; Markdown is generated.** Hand-editing `model-catalog.md`
  guarantees drift, in a direction nobody can predict, because whoever edits the
  prose is not thinking about whoever parses the JSON.
- **Paths are package-relative POSIX.** No absolute paths, no `..`, no backslashes.
  The platform layer joins them onto the bundle root, so a `..` becomes a read
  outside the bundle on one of the three platforms.
- **Digests cover bytes and semantics, not intent.** Files are hashed with
  SHA-256; manifests are canonicalised with JCS (RFC 8785) before hashing.
  Reordering keys or reformatting must not move a digest, and a semantic field
  must always move one.
- **Only the core ships.** `dict-jieba`, `dict-zh-stopwords`, `dict-spell-en`
  and `paradigm-en` are the whole packaged set; the manifest may name a unit
  that is still pending (today: `dict-zh-confusion`), and must never name
  anything else. Spanish, French,
  German and Russian word-form data is out of scope (P2-gaps v0.21 §5.1), so a
  `dict-de` reappearing here is a packaging regression, not a plan.
- **Absence is explicit.** A unit that is not in the tree is a `pending` entry
  with a kind and a reason; a probe pair that does not exist is named in the
  expected pairs; `model-catalog.json` missing makes the generator exit 1. A
  check that passes over an empty set is the failure this directory is built to
  avoid.

## Commands

```bash
npm run gen:assets-manifest        # write assets-manifest.json
npm run check:assets-manifest      # compare only, never write
npm run check:capability-manifest  # five checks, see the docs behind the file
npm run check:g7-probe-corpus      # coverage and feature presence
npm run gen:catalog-digest         # needs model-catalog.json; exits 1 without it
npm run test:assets                # 77 tests over all of the above
```

Check mode never repairs. A check that rewrites on mismatch turns "forgot to
regenerate" into a green CI run with a stale artifact committed, which is the one
failure these scripts exist to prevent.

## Adding an asset unit

1. Put the bytes under the directory the unit names, e.g. `dict/jieba/`.
2. Add the unit to `assets-sources.json`: id, component, languages, licence with
   a real `textPath`, `sourceUrl`, a pinned version, and the file list. These are
   the facts no script can verify, which is why they are typed by a person.
3. `npm run gen:assets-manifest`, then `npm run check:capability-manifest`.

The version string must match the bytes. Dictionaries change between tags with
the same filename; hashing the file does not tell you which tag it came from.

A unit that no capability dimension references fails the reverse check unless it
is listed in `unreferencedUnits` with a reason. An orphan asset is loaded and
unusable, and nothing else would notice.

## Adding a capability dimension

1. The dimension name must already be legal for its component
   (`DIMENSIONS_BY_COMPONENT` in `scripts/lib/capability.mjs`). Arbitrary names
   make aggregation untestable.
2. Units go in `dimensions` when the bytes exist. When they do not, the dimension
   goes in `pending` with a `kind` (`unit-absent`, `data-undecided`,
   `not-implemented`, `host-supplied`) and a reason someone can act on.
3. A unit that lands while still declared `pending` fails the check. Promote it
   in the same commit; otherwise the declaration and the tree disagree and both
   look internally consistent.

Split dimensions by what data they need, not by what the component is called:
`spell/check` needs only a dictionary, `spell/suggest` needs a confusion set. One
merged dimension can only report `verified` (lying) or `failed` (denying the half
that works).

## Adding a probe pair

1. Pair id is `<language>-<mode>`; `spelling` and `ngram` are separate fields
   because drift can only happen between two sides.
2. Every category needs at least two cases, and each text must actually contain
   the feature its category names — a `hyphens` case built from ordinary words
   passes on both sides forever.
3. A new combination that gains a spelling consumer must also be added to the
   expected pairs in `scripts/lib/g7.mjs`, or the check reports it as missing.

## What the checks do not prove

The G7 probe compares two tokenizers. Those live in C++ and run on device, so CI
can only prove the corpus is capable of detecting a disagreement; it cannot prove
the tokenizers agree. A green `check:g7-probe-corpus` is a statement about the
corpus, not about the build.