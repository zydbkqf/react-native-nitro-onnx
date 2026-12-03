"""Generates the synthetic detector/classifier models the native detect test uses.

Real exports (MobileNetV3, YOLO11n) are not in the repo and the test machine may
have no network, so the chain is exercised with graphs that have the right
shapes and a constant payload: they prove preprocessing, ORT execution, decoding,
NMS and geometry are wired together, not that any particular weights are good.

Usage: python3 gen_detect_test_model.py <output-dir>
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

IMAGE = [1, 3, 640, 640]


def _image_to_scalar(image_name, size):
    """ReduceMean over every axis: a scalar that depends on the input pixels."""
    return helper.make_node(
        "ReduceMean", [image_name], ["scalar"], keepdims=0, name="reduce"
    )


def _detach(image_name, payload_name, shape, payload, prefix, out_name="output0"):
    """payload + 0 * mean(image), so the output is constant but still consumes pixels."""
    nodes = [
        _image_to_scalar(image_name, shape),
        helper.make_node("Mul", ["scalar", "zero"], [prefix + "_zeroed"], name=prefix + "_mul"),
        helper.make_node("Add", [payload_name, prefix + "_zeroed"], [out_name],
                        name=prefix + "_add"),
    ]
    inits = [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
        numpy_helper.from_array(payload.astype(np.float32), payload_name),
    ]
    return nodes, inits


def build_raw_yolo(path):
    """[1, 84, 8400] channel-first raw output, two classes carrying boxes."""
    channels, anchors, classes = 84, 8400, 80
    payload = np.zeros((1, channels, anchors), dtype=np.float32)
    # One box per class, all at model-space centre (320, 320) with 64x64 extent.
    for class_id, score in ((0, 0.9), (7, 0.6), (19, 0.4), (52, 0.1)):
        payload[0, 0, class_id] = 320.0
        payload[0, 1, class_id] = 320.0
        payload[0, 2, class_id] = 64.0
        payload[0, 3, class_id] = 64.0
        payload[0, 4 + class_id, class_id] = score
    nodes, inits = _detach("images", "payload", payload.shape, payload, "raw")
    graph = helper.make_graph(
        nodes,
        "raw_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, IMAGE)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(payload.shape))],
        inits,
    )
    _save(path, graph)


def build_end_to_end_yolo(path):
    """[1, N, 6] end-to-end output: x0, y0, x1, y1, score, class_id."""
    rows = np.array(
        [
            [100.0, 140.0, 180.0, 220.0, 0.95, 3.0],
            [110.0, 150.0, 190.0, 230.0, 0.90, 3.0],  # overlapping; must survive as-is
            [300.0, 300.0, 400.0, 400.0, 0.30, 8.0],
            [0.0, 0.0, 32.0, 32.0, 0.20, 9.0],
        ],
        dtype=np.float32,
    )
    rows = rows.reshape(1, *rows.shape)
    nodes, inits = _detach("images", "payload", rows.shape, rows, "e2e")
    graph = helper.make_graph(
        nodes,
        "e2e_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, IMAGE)],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(rows.shape))],
        inits,
    )
    _save(path, graph)


def build_two_output_yolo(path):
    """Two decodable outputs, declared output0 first, aux second.

    The point is the name->index mapping in runOnImageDetect: the session returns
    tensors in *requested* order, so decoding the right one means matching against
    the request list, not against the metadata order.
    """
    rows_a = np.array(
        [
            # Inside the letterboxed image area (y >= 140), so the mapped box
            # in source pixels is still a real box rather than a clipped sliver.
            [10.0, 200.0, 50.0, 240.0, 0.90, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    ).reshape(1, 2, 6)
    rows_b = np.array(
        [
            [60.0, 300.0, 100.0, 340.0, 0.85, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    ).reshape(1, 2, 6)
    nodes = [
        _image_to_scalar("images", None),
        helper.make_node("Mul", ["scalar", "zero"], ["zeroed"], name="two_mul"),
        helper.make_node("Add", ["payload_a", "zeroed"], ["output0"], name="two_add_a"),
        helper.make_node("Add", ["payload_b", "zeroed"], ["aux"], name="two_add_b"),
    ]
    inits = [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
        numpy_helper.from_array(rows_a, "payload_a"),
        numpy_helper.from_array(rows_b, "payload_b"),
    ]
    graph = helper.make_graph(
        nodes,
        "two_output_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, IMAGE)],
        [
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 2, 6]),
            helper.make_tensor_value_info("aux", TensorProto.FLOAT, [1, 2, 6]),
        ],
        inits,
    )
    _save(path, graph)


def build_classifier(path):
    """[1, 10] logits for a 224 input, so classify() has something to softmax."""
    logits = np.array([[0.5, 2.5, -1.0, 0.0, 1.0, -0.5, 3.0, 0.25, 0.75, -2.0]],
                      dtype=np.float32)
    nodes, inits = _detach("images", "payload", logits.shape, logits, "cls", "logits")
    graph = helper.make_graph(
        nodes,
        "classifier",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT,
                                       [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(logits.shape))],
        inits,
    )
    _save(path, graph)


def _save(path, graph):
    model = helper.make_model(
        graph, producer_name="nitro-onnx-tests", opset_imports=[helper.make_opsetid("", 17)]
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print("wrote", path)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    build_raw_yolo(os.path.join(out_dir, "yolo_raw_synthetic.onnx"))
    build_end_to_end_yolo(os.path.join(out_dir, "yolo_e2e_synthetic.onnx"))
    build_two_output_yolo(os.path.join(out_dir, "yolo_two_output_synthetic.onnx"))
    build_classifier(os.path.join(out_dir, "classifier_synthetic.onnx"))


if __name__ == "__main__":
    main()
