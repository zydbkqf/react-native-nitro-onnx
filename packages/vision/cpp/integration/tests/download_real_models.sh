#!/usr/bin/env bash
# Fetches the real exports test_real_models.cpp needs.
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

fetch() {
  local url="$1" name="$2"
  if [ -s "$out_dir/$name" ]; then
    echo "have $name"
    return
  fi
  echo "fetching $name"
  curl -sSL --fail --retry 2 -o "$out_dir/$name.part" "$url"
  mv "$out_dir/$name.part" "$out_dir/$name"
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

ls -l "$out_dir"/yolo11n.onnx "$out_dir"/yolov10n.onnx "$out_dir"/mobilenetv2-10.onnx \
  "$out_dir"/blaze_face_short_range.onnx
