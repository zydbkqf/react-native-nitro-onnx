#!/usr/bin/env bash
# Fetches the real exports test_real_models.cpp needs and verifies each against
# a pinned sha256, so the golden L2 / row snapshots reproduce against the exact
# bytes the regression was captured from.
#
# The weights stay out of the repository: what these checks are for is that the
# decoder survives what real exporters emit, not that a particular file exists.
# Pass a proxy via the usual HTTPS_PROXY / https_proxy variables if the network
# needs one.
#
#   ./download_real_models.sh /tmp/models
#   NITRO_ONNX_TEST_REAL_MODELS_DIR=/tmp/models <build>/nitro_onnx_integration_real_model_tests
set -euo pipefail

out_dir="${1:-.}"
mkdir -p "$out_dir"

# sha256 per fixture. Update these together with the snapshots in
# test_real_models.cpp when a model is intentionally re-fetched at a new source.
expected_digest() {
  case "$1" in
    yolo11n.onnx) echo "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b" ;;
    yolov10n.onnx) echo "7025ea1913f9a259cf8a8465ed608e10610d1bb376db2e0348b13e3bd286e0d3" ;;
    mobilenetv2-10.onnx) echo "0e7c0aa4bc74650386fa1d2c84705753de7c2bdb21909ada5c59154bb429e092" ;;
    blaze_face_short_range.onnx) echo "587fa34c93de9a523e691669d2405671d67faad86e595e9a63c6d3db401f18f4" ;;
    face_portrait.jpg) echo "d185554898c84b9f437a1754d8b11523cb9835fa5a4dced459454a9bda08dd59" ;;
  esac
}

digest() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

verify() {
  local name="$1"
  local want
  want="$(expected_digest "$name")"
  local got
  got="$(digest "$out_dir/$name")"
  if [ -z "$want" ]; then
    echo "WARN: no pinned sha256 for $name ($got)"
    return
  fi
  if [ "$got" != "$want" ]; then
    echo "FAIL: $name sha256 mismatch" >&2
    echo "  want $want" >&2
    echo "  got  $got" >&2
    exit 1
  fi
}

fetch() {
  local url="$1" name="$2"
  if [ ! -s "$out_dir/$name" ]; then
    echo "fetching $name"
    curl -sSL --fail --retry 2 -o "$out_dir/$name.part" "$url"
    mv "$out_dir/$name.part" "$out_dir/$name"
  fi
  verify "$name"
}

# YOLO11n: raw [1, 84, 8400] output, 80 classes, no objectness.
fetch "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx" \
  "yolo11n.onnx"

# YOLOv10n: NMS-free [1, 300, 6] output — the second detection contract.
fetch "https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.onnx" \
  "yolov10n.onnx"

# MobileNetV2 (opset 10): one input, [1, 1000] logits — the classification smoke.
fetch "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-10.onnx" \
  "mobilenetv2-10.onnx"

# MediaPipe BlazeFace short-range: NHWC [1, 128, 128, 3], regressors [1, 896, 16]
# and classificators [1, 896, 1] — the two-head face detector contract.
fetch "https://huggingface.co/unity/inference-engine-blaze-face/resolve/main/models/blaze_face_short_range.onnx" \
  "blaze_face_short_range.onnx"

# Same-repo Apache-2.0 demo photo: the real-face acceptance fixture. It carries
# the detector's own annotation boxes/keypoints baked in, which is why the portrait
# golden uses loose IoU / landmark tolerances rather than ground-truth accuracy.
fetch "https://huggingface.co/unity/inference-engine-blaze-face/resolve/main/images/face.jpg" \
  "face_portrait.jpg"

ls -l "$out_dir"/yolo11n.onnx "$out_dir"/yolov10n.onnx "$out_dir"/mobilenetv2-10.onnx \
  "$out_dir"/blaze_face_short_range.onnx "$out_dir"/face_portrait.jpg
