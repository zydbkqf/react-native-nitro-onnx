#!/usr/bin/env python3
"""Builds the byte-level BPE fixture tokenizer and its golden encodes.

The fixture is trained offline from a tiny in-repo corpus so the C++ adapter
tests need no network and no model download. Golden offsets are reported in
UTF-16 code units, which is the contract in P0-design §4.2 / §5.

Usage:  python -m venv .venv && .venv/bin/pip install tokenizers
        .venv/bin/python packages/text/tools/make_golden.py
"""

import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "tiny_bpe"

CORPUS = [
    "Dr. Smith arrived. He left.",
    "U.S.A. is big.",
    "e.g. this one.",
    "Price is 3.14 dollars.",
    "Up 1.5%.",
    "Wait?!! Really.",
    "hello world",
    "Hello, world! This is a tiny BPE fixture.",
    "等等。然后走了。",
    "一、二、三。然后走了。",
    "今天天气不错，我们去海边吧。",
    "中文分词需要处理未登录词。",
    "表情 😀 和 🚀 混在文本里。",
    "naïve café résumé",
    "mixed 中英 text 混合 123 数字。",
]

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

GOLDEN_TEXTS = [
    "hello world",
    "Hello, world!",
    "Dr. Smith arrived. He left.",
    "等等。然后走了。",
    "表情 😀 和 🚀 混在文本里。",
    "naïve café",
    "mixed 中英 text 混合 123 数字。",
    "unaffable",
]


def utf16_len(text: str) -> int:
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def char_to_utf16(text: str, char_index: int) -> int:
    return utf16_len(text[:char_index])


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def main() -> None:
    tok = build_tokenizer()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(str(FIXTURE_DIR / "tokenizer.json"))

    golden = []
    for text in GOLDEN_TEXTS:
        enc = tok.encode(text)
        offsets = [
            [char_to_utf16(text, s), char_to_utf16(text, e)] for s, e in enc.offsets
        ]
        golden.append(
            {
                "text": text,
                "ids": enc.ids,
                "tokens": enc.tokens,
                "offsetsUtf16": offsets,
                "utf16Length": utf16_len(text),
            }
        )

    with (FIXTURE_DIR / "golden.json").open("w", encoding="utf-8") as fh:
        json.dump({"tokenizer": "tiny_bpe", "cases": golden}, fh, ensure_ascii=False, indent=2)

    # Tab-separated twin for the C++ test, which does not parse JSON:
    # text \t ids \t offsets("s,e;...") \t wordIds
    lines = ["# text\tids\toffsetsUtf16\twordIds"]
    for case in golden:
        enc = tok.encode(case["text"])
        ids = " ".join(str(i) for i in case["ids"])
        offs = ";".join(f"{s},{e}" for s, e in case["offsetsUtf16"])
        word = " ".join("-1" if w is None else str(w) for w in enc.word_ids)
        lines.append(f"{case['text']}\t{ids}\t{offs}\t{word}")
    (FIXTURE_DIR / "golden.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {FIXTURE_DIR}/tokenizer.json and golden.json ({len(golden)} cases)")

    # Offsets unit probe: tokenizers reports char offsets, so an astral char must
    # end at char index 1 but UTF-16 index 2.
    probe = tok.encode("😀")
    print("probe raw offsets for '😀':", probe.offsets, "tokens:", probe.tokens)


if __name__ == "__main__":
    main()
