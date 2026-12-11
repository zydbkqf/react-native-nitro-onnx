import assert from "node:assert/strict";
import { test } from "node:test";

const moduleUrl = new URL("../lib/internal/punctuationEdits.js", import.meta.url).href;

function loadSegmenterModule() {
  return import(moduleUrl);
}

function loadFallbackModule() {
  return import(`${moduleUrl}?force-fallback`);
}

async function withoutSegmenter(callback) {
  const descriptor = Object.getOwnPropertyDescriptor(Intl, "Segmenter");
  Object.defineProperty(Intl, "Segmenter", {
    value: undefined,
    configurable: true,
    writable: true
  });
  assert.equal(Intl.Segmenter, undefined);
  try {
    return await callback();
  } finally {
    if (descriptor == null) {
      delete Intl.Segmenter;
    } else {
      Object.defineProperty(Intl, "Segmenter", descriptor);
    }
  }
}

test("segmenter path rejects CRLF interior and accepts control boundaries", async () => {
  const { applyPunctuationEdits } = await loadSegmenterModule();
  const crlf = "a\r\nb";
  assert.throws(
    () => applyPunctuationEdits(crlf, [{ position: 2, text: "," }]),
    /not a grapheme cluster boundary/
  );
  assert.equal(applyPunctuationEdits(crlf, [{ position: 1, text: "," }]), "a,\r\nb");
  assert.equal(applyPunctuationEdits(crlf, [{ position: 3, text: "," }]), "a\r\n,b");
});

test("segmenter path rejects Indic conjunct interior", async () => {
  const { applyPunctuationEdits } = await loadSegmenterModule();
  const conjunct = "\u0915\u094d\u0937";
  assert.throws(
    () => applyPunctuationEdits(conjunct, [{ position: 2, text: "," }]),
    /not a grapheme cluster boundary/
  );
});

test("forced fallback rejects CRLF interior", async () => {
  await withoutSegmenter(async () => {
    const { applyPunctuationEdits } = await loadFallbackModule();
    assert.throws(
      () => applyPunctuationEdits("a\r\nb", [{ position: 2, text: "," }]),
      /not a grapheme cluster boundary/
    );
    assert.equal(
      applyPunctuationEdits("a\r\nb", [{ position: 1, text: "," }]),
      "a,\r\nb"
    );
    assert.equal(
      applyPunctuationEdits("a\r\nb", [{ position: 3, text: "," }]),
      "a\r\n,b"
    );
  });
});

test("forced fallback breaks after controls even before extending marks", async () => {
  await withoutSegmenter(async () => {
    const { applyPunctuationEdits } = await loadFallbackModule();
    assert.equal(
      applyPunctuationEdits("\n\u0301", [{ position: 1, text: "," }]),
      "\n,\u0301"
    );
    assert.equal(
      applyPunctuationEdits("\u0301\n", [{ position: 1, text: "," }]),
      "\u0301,\n"
    );
    assert.equal(
      applyPunctuationEdits("\u0000\u0301", [{ position: 1, text: "," }]),
      "\u0000,\u0301"
    );
  });
});

test("forced fallback rejects Indic conjunct interior", async () => {
  await withoutSegmenter(async () => {
    const { applyPunctuationEdits } = await loadFallbackModule();
    const conjunct = "\u0915\u094d\u0937";
    const zwjConjunct = "\u0915\u094d\u200d\u0937";
    const myanmarConjunct = "\u1000\u1039\u1001";
    const khmerConjunct = "\u1780\u17d2\u1781";
    const spacingMarkBreak = "\u0915\u094d\u093e\u0937";

    assert.throws(
      () => applyPunctuationEdits(conjunct, [{ position: 2, text: "," }]),
      /not a grapheme cluster boundary/
    );
    assert.throws(
      () => applyPunctuationEdits(zwjConjunct, [{ position: 3, text: "," }]),
      /not a grapheme cluster boundary/
    );
    assert.throws(
      () => applyPunctuationEdits(myanmarConjunct, [{ position: 2, text: "," }]),
      /not a grapheme cluster boundary/
    );
    assert.throws(
      () => applyPunctuationEdits(khmerConjunct, [{ position: 2, text: "," }]),
      /not a grapheme cluster boundary/
    );
    // U+093E is SpacingMark, not InCB=Extend: it must not extend the conjunct.
    assert.equal(
      applyPunctuationEdits(spacingMarkBreak, [{ position: 3, text: "," }]),
      "\u0915\u094d\u093e,\u0937"
    );
    assert.equal(
      applyPunctuationEdits("\u0915\u0937", [{ position: 1, text: "," }]),
      "\u0915,\u0937"
    );
  });
});

test("forced fallback keeps emoji cluster rules", async () => {
  await withoutSegmenter(async () => {
    const { applyPunctuationEdits } = await loadFallbackModule();
    const family = "\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67";
    assert.throws(
      () => applyPunctuationEdits(family, [{ position: 2, text: "," }]),
      /not a grapheme cluster boundary/
    );
    assert.equal(
      applyPunctuationEdits(family, [{ position: family.length, text: "," }]),
      `${family},`
    );

    const familyWithZwnj = "\ud83d\udc68\u200c\u200d\ud83d\udc69";
    assert.throws(
      () => applyPunctuationEdits(familyWithZwnj, [{ position: 4, text: "," }]),
      /not a grapheme cluster boundary/
    );
  });
});

test("forced fallback agrees with Intl.Segmenter on curated boundaries", async () => {
  const normal = await loadSegmenterModule();
  const texts = [
    "a\r\nb",
    "\n\u0301",
    "\u0301\n",
    "\u0000\u0301",
    "\u0915\u094d\u0937",
    "\u0915\u094d\u200d\u0937",
    "\u0915\u094d\u093e\u0937",
    "\u1000\u1039\u1001",
    "\u1780\u17d2\u1781",
    "\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67",
    "\ud83c\uddfa\ud83c\uddf8",
    "\u1100\u1161\u11a8",
    "\uac00\u11a8",
    "\u0600a"
  ];

  for (const text of texts) {
    const expected = new Set();
    for (let position = 0; position <= text.length; position += 1) {
      try {
        normal.applyPunctuationEdits(text, [{ position, text: "" }]);
        expected.add(position);
      } catch {
        // not a boundary in the Segmenter path
      }
    }

    await withoutSegmenter(async () => {
      const fallback = await loadFallbackModule();
      for (let position = 0; position <= text.length; position += 1) {
        let onBoundary = false;
        try {
          fallback.applyPunctuationEdits(text, [{ position, text: "" }]);
          onBoundary = true;
        } catch {
          // not a boundary in the fallback path
        }
        assert.equal(
          onBoundary,
          expected.has(position),
          `fallback disagrees at ${JSON.stringify(text)} position ${position}`
        );
      }
    });
  }
});
