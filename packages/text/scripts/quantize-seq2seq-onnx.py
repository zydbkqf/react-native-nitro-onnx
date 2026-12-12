#!/usr/bin/env python3
"""Quantize an exported seq2seq pair to int8 and check the decode survives it.

Same shape as `export-seq2seq-onnx.py`: a tool for producing a model artifact,
not part of any app build. Weights are never bundled with the package.

Why `Gather` is in the type list by default: on an mT5/T5 export the token
embedding is a `Gather` over a `[vocab, hidden]` table, and that table is where
the bytes are. Dynamic quantization without it leaves the embeddings at fp32 —
measured on mT5-small, MatMul-only took 1.71 GB to 1.20 GB (70%) while
MatMul+Gather took the same pair to 0.43 GB (25%). The first number looks like a
quantization result and is really a rounding error on a 1 GB table.

Parity is checked, not assumed. `--check` compares greedy ids between the fp32
and the int8 pair on every probe sentence, and a mismatch is a failure: an
int8 build that decodes different ids is a different model, and the README's
"same ids" claim would otherwise be about a build nobody looked at.

Cross-precision id parity is not promised to callers. Two builds of the same
weights can disagree on a near-tie, and an EP may reorder an argmax tie; the
promise that matters is at the task level.
"""

import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

DEFAULT_PROBES = [
    "She go to school every day .",
    "I has a apple .",
    "The cat sleep on the mat .",
    "He don't like coffee .",
    "Yesterday I go to the park and see a bird .",
    "My friend have two dog .",
    "This is more better than that .",
    "She can sings very well .",
    "There is many people in the room .",
    "I am agree with you .",
]


def session_for(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def greedy(encoder, decoder, ids_array, ids, max_new_tokens):
    """The same rule as `Seq2SeqDecode`: lowest id wins a tie, stop on eos."""
    hidden = encoder.run(None, {"input_ids": ids_array, "attention_mask": np.ones_like(ids_array)})[0]
    fed, produced = [ids.decoder_start], []
    for _ in range(max_new_tokens):
        logits = decoder.run(
            None,
            {"decoder_input_ids": np.array([fed], dtype=np.int64), "encoder_hidden_states": hidden},
        )[0]
        nxt = int(np.argmax(logits[0, -1]))
        if nxt == ids.eos:
            return produced, "eos"
        produced.append(nxt)
        fed.append(nxt)
    return produced, "max-new-tokens"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="exported fp32 pair, with tokenizer.json")
    parser.add_argument("--out", required=True, help="where the int8 pair is written")
    parser.add_argument("--op-types", default="MatMul,Gather",
                        help="comma-separated; empty string means ORT's default (MatMul only)")
    parser.add_argument("--check", action="store_true", help="compare greedy ids with the fp32 pair")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    os.makedirs(args.out, exist_ok=True)
    op_types = [part for part in args.op_types.split(",") if part] or None

    written = []
    for name in ("encoder.onnx", "decoder.onnx"):
        source = os.path.join(args.dir, name)
        target = os.path.join(args.out, name)
        if os.path.exists(target) and os.path.getsize(target) > 0:
            print(f"{name}: reused")
        else:
            quantize_dynamic(source, target, weight_type=QuantType.QInt8,
                             **({"op_types_to_quantize": op_types} if op_types else {}))
            print(f"{name}: {os.path.getsize(source):,} -> {os.path.getsize(target):,} bytes")
        written.append({"file": name, "fp32Bytes": os.path.getsize(source), "int8Bytes": os.path.getsize(target)})

    tokenizer_path = os.path.join(args.dir, "tokenizer.json")
    if os.path.exists(tokenizer_path):
        with open(tokenizer_path, "rb") as handle:
            blob = handle.read()
        with open(os.path.join(args.out, "tokenizer.json"), "wb") as handle:
            handle.write(blob)

    report = {
        "source": os.path.abspath(args.dir),
        "opTypesToQuantize": op_types or "default",
        "artifacts": written,
        "fp32Total": sum(item["fp32Bytes"] for item in written),
        "int8Total": sum(item["int8Bytes"] for item in written),
    }

    if args.check:
        tokenizer = AutoTokenizer.from_pretrained(args.dir)
        fp32_encoder = session_for(os.path.join(args.dir, "encoder.onnx"))
        fp32_decoder = session_for(os.path.join(args.dir, "decoder.onnx"))
        int8_encoder = session_for(os.path.join(args.out, "encoder.onnx"))
        int8_decoder = session_for(os.path.join(args.out, "decoder.onnx"))

        class Ids:
            decoder_start = 0
            eos = 1

        probes = []
        for text in DEFAULT_PROBES:
            ids_array = tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
            want = greedy(fp32_encoder, fp32_decoder, ids_array, Ids(), args.max_new_tokens)
            got = greedy(int8_encoder, int8_decoder, ids_array, Ids(), args.max_new_tokens)
            probes.append({"input": text, "fp32": want, "int8": got, "match": want == got})
            print(f"{'MATCH' if want == got else 'DIFF '} {text!r}")

        report["probes"] = probes
        report["mismatches"] = sum(1 for probe in probes if not probe["match"])

    with open(os.path.join(args.out, "quantize-report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({key: report[key] for key in ("fp32Total", "int8Total", "mismatches") if key in report},
                     ensure_ascii=False))
    return 1 if report.get("mismatches") else 0


if __name__ == "__main__":
    sys.exit(main())