#!/usr/bin/env python3
"""Export a seq2seq checkpoint to the two ONNX graphs the text package loads.

This is a build tool for a model artifact, not part of the app build: the
package ships the `.onnx` files and records their digests in
`assets/model-catalog.json`, and nothing in the repo rebuilds them.

Deliberately two graphs, not one:

  encoder  input_ids[1,S] int32, attention_mask[1,S] int32 -> hidden[1,S,H]
  decoder  decoder_input_ids[1,D] int32, encoder_hidden_states[1,S,H] float
           -> logits[1,D,V]

The decoder has **no** `past_key_values`. A cached decoder halves the work per
step but doubles the graphs (prefill + decode) and the state the C++ engine has
to hold, and the sentences this package rewrites are short. The C++ side
therefore re-runs the whole prefix each step; `Seq2SeqDecode` is written for
exactly that contract.

What the export has to preserve is ids, so the script checks that: it runs a
greedy loop over the ONNX graphs with the same rule as `Seq2SeqDecode`
(lowest id wins a tie, stop on eos) and compares against the PyTorch model.

Usage:
  HF_ENDPOINT=https://hf-mirror.com python3 export-seq2seq-onnx.py \\
      --model google/mT5-small --out /tmp/seq2seq
"""

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class Decoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, decoder_input_ids, encoder_hidden_states):
        out = self.model.decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,
            # Batch is always 1 and the prompt is never padded: the encoder input
            # is exactly the ids we have, and an over-long sentence is rejected
            # rather than truncated. So every encoder position is real.
            encoder_attention_mask=torch.ones(
                encoder_hidden_states.shape[:2], dtype=torch.long, device=encoder_hidden_states.device
            ),
            use_cache=False,
        )
        return self.model.lm_head(out.last_hidden_state)


def export(model, out_dir):
    wrapped_encoder = Encoder(model).eval()
    wrapped_decoder = Decoder(model).eval()
    seq, dec = 8, 4
    hidden = model.config.d_model
    vocab = model.config.vocab_size

    encoder_path = os.path.join(out_dir, "encoder.onnx")
    decoder_path = os.path.join(out_dir, "decoder.onnx")

    torch.onnx.export(
        wrapped_encoder,
        (torch.ones(1, seq, dtype=torch.long), torch.ones(1, seq, dtype=torch.long)),
        encoder_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["encoder_hidden_states"],
        dynamic_axes={"input_ids": {1: "sequence"}, "attention_mask": {1: "sequence"},
                      "encoder_hidden_states": {1: "sequence"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.onnx.export(
        wrapped_decoder,
        (torch.ones(1, dec, dtype=torch.long), torch.ones(1, seq, hidden)),
        decoder_path,
        input_names=["decoder_input_ids", "encoder_hidden_states"],
        output_names=["logits"],
        dynamic_axes={"decoder_input_ids": {1: "decoded"}, "encoder_hidden_states": {1: "sequence"},
                      "logits": {1: "decoded"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return encoder_path, decoder_path, hidden, vocab


def onnx_greedy(sessions, tokenizer, text, max_new_tokens, decoder_start, eos):
    """The C++ loop, in numpy: decoderStart, then one argmax per step."""
    enc, dec = sessions
    # The graphs take int64 because that is what torch traces; every id we feed
    # is well inside int32, the widening happens here and in SessionFeeder.
    ids = tokenizer(text, return_tensors="np", padding=False)["input_ids"].astype(np.int64)
    mask = np.ones_like(ids, dtype=np.int64)
    hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    fed = [decoder_start]
    produced = []
    for _ in range(max_new_tokens):
        logits = dec.run(None, {"decoder_input_ids": np.array([fed], dtype=np.int64),
                                "encoder_hidden_states": hidden})[0]
        step = logits[0, -1]
        nxt = int(np.argmax(step))  # numpy returns the first maximum, i.e. lowest id
        if nxt == eos:
            return produced, "eos"
        produced.append(nxt)
        fed.append(nxt)
    return produced, "max-new-tokens"


def torch_greedy(model, tokenizer, text, max_new_tokens, decoder_start, eos):
    ids = tokenizer(text, return_tensors="pt", padding=False)["input_ids"]
    with torch.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=max_new_tokens, num_beams=1,
                             do_sample=False, decoder_start_token_id=decoder_start, eos_token_id=eos)
    produced = [int(t) for t in out[0].tolist()[1:]]
    if produced and produced[-1] == eos:
        return produced[:-1], "eos"
    return produced, "max-new-tokens"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/mT5-small")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prompt-prefix", default="",
                        help="prepended to the probe sentences; a GEC fine-tune takes none, "
                             "a multi-task base model needs its task tag")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse encoder.onnx/decoder.onnx in --out instead of exporting again")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    decoder_start = model.config.decoder_start_token_id
    eos = model.config.eos_token_id
    pad = model.config.pad_token_id
    print(f"config: decoder_start={decoder_start} eos={eos} pad={pad} "
          f"vocab={model.config.vocab_size} d_model={model.config.d_model}", flush=True)

    encoder_path = os.path.join(args.out, "encoder.onnx")
    decoder_path = os.path.join(args.out, "decoder.onnx")
    if args.reuse and os.path.exists(encoder_path) and os.path.exists(decoder_path):
        hidden, vocab = model.config.d_model, model.config.vocab_size
        print("reusing exported graphs", flush=True)
    else:
        encoder_path, decoder_path, hidden, vocab = export(model, args.out)

    import onnxruntime as ort

    # A `tokenizer.json` written after any `set_format` call carries that call's
    # padding and truncation. On a real GEC checkpoint the padding was
    # `Fixed: 128`, which turns a ten-token sentence into 128 ids: the encoder
    # mask no longer matches the text and every rewrite is rejected as over
    # budget. Both belong to whoever calls the tokenizer, not to the file, so
    # the artifact is written without them.
    backend = tokenizer.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()
    tokenizer_path = os.path.join(args.out, "tokenizer.json")
    with open(tokenizer_path, "w", encoding="utf-8") as handle:
        handle.write(backend.to_str())

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    sessions = (ort.InferenceSession(encoder_path, options, providers=["CPUExecutionProvider"]),
                ort.InferenceSession(decoder_path, options, providers=["CPUExecutionProvider"]))

    probes = [args.prompt_prefix + sentence for sentence in (
        "She go to school every day .",
        "I has a apple .",
        "The cat sleep on the mat .",
    )]
    mismatches = 0
    rows = []
    for text in probes:
        reference, reference_finish = torch_greedy(model, tokenizer, text, args.max_new_tokens, decoder_start, eos)
        exported, exported_finish = onnx_greedy(sessions, tokenizer, text, args.max_new_tokens, decoder_start, eos)
        same = reference == exported and reference_finish == exported_finish
        mismatches += 0 if same else 1
        rows.append({"input": text, "ids": exported, "finish": exported_finish,
                     "text": tokenizer.decode(exported, skip_special_tokens=True), "match": same})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summary = {
        "model": args.model,
        "decoderStart": decoder_start,
        "eos": eos,
        "pad": pad,
        "vocabSize": vocab,
        "hiddenSize": hidden,
        "encoder": {"file": "encoder.onnx", "bytes": os.path.getsize(encoder_path), "sha256": sha256(encoder_path)},
        "decoder": {"file": "decoder.onnx", "bytes": os.path.getsize(decoder_path), "sha256": sha256(decoder_path)},
        "tokenizer": {"file": "tokenizer.json", "bytes": os.path.getsize(tokenizer_path),
                      "sha256": sha256(tokenizer_path)},
        "probes": rows,
        "mismatches": mismatches,
    }
    with open(os.path.join(args.out, "export-report.json"), "w") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "probes"}, indent=2), flush=True)
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())