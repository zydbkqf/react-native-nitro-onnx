#!/usr/bin/env bash
# Fetches the real NER fixture used by the bert-base-NER smoke case.
#
# The model is 109 MB, so it is not committed. Everything lands in
# `tests/fixtures/bert_ner/` (git-ignored) and every consumer looks there:
#   - ctest can run `ner_real_model_test` once ONNX Runtime is available
#   - the host harness copies the directory to the device and passes the path
#
# Source is the Hugging Face mirror: direct downloads to huggingface.co time out
# from this network (curl exits 000), hf-mirror.com serves the same files.
#
# Usage: scripts/fetch-bert-base-ner.sh [dest]
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/tests/fixtures/bert_ner}"
BASE="https://hf-mirror.com/Xenova/bert-base-NER/resolve/main"
MODEL_BYTES=108952255  # int8 quantised, IR 6 / opset 11

mkdir -p "$DEST"

fetch() {
  local name="$1" url="$2"
  if [ -s "$DEST/$name" ]; then
    echo "have  $name"
    return
  fi
  echo "fetch $name"
  curl --fail --location --retry 3 --retry-delay 2 --output "$DEST/$name.part" "$url"
  mv "$DEST/$name.part" "$DEST/$name"
}

fetch tokenizer.json "$BASE/tokenizer.json"
fetch config.json "$BASE/config.json"
fetch onnx_model_quantized.onnx "$BASE/onnx/model_quantized.onnx"

SIZE=$(wc -c < "$DEST/onnx_model_quantized.onnx" | tr -d ' ')
if [ "$SIZE" -ne "$MODEL_BYTES" ]; then
  echo "unexpected model size: $SIZE (want $MODEL_BYTES)" >&2
  exit 1
fi

cat > "$DEST/manifest.json" <<JSON
{
  "source": "https://hf-mirror.com/Xenova/bert-base-NER",
  "files": {
    "tokenizer.json": "https://hf-mirror.com/Xenova/bert-base-NER/resolve/main/tokenizer.json",
    "config.json": "https://hf-mirror.com/Xenova/bert-base-NER/resolve/main/config.json",
    "onnx_model_quantized.onnx": "https://hf-mirror.com/Xenova/bert-base-NER/resolve/main/onnx/model_quantized.onnx"
  },
  "modelBytes": $MODEL_BYTES,
  "labels": ["O", "B-MISC", "I-MISC", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"],
  "contract": {
    "inputs": ["input_ids", "attention_mask", "token_type_ids"],
    "outputs": ["logits"],
    "dtype": "int64",
    "typeIds": "zeros"
  }
}
JSON

echo "ready in $DEST"
