"""Generates the tiny image model the native end-to-end check runs against.

Needs `pip install onnx`. Output is a single-input [1,3,224,224] Float32 NCHW
model whose only output is the input scaled by 0.5: enough arithmetic to catch a
mismatch between the preprocess plan and ONNX Runtime without needing a
downloadable model.

    python3 gen_test_model.py /tmp/image_model.onnx
    NITRO_ONNX_TEST_IMAGE_MODEL=/tmp/image_model.onnx ./nitro_onnx_integration_native_tests
"""
import sys

import onnx
from onnx import TensorProto, helper

inp = helper.make_tensor_value_info("pixels", TensorProto.FLOAT, [1, 3, 224, 224])
o1 = helper.make_tensor_value_info("scaled", TensorProto.FLOAT, [1, 3, 224, 224])
half = helper.make_tensor("half", TensorProto.FLOAT, [1], [0.5])
graph = helper.make_graph([helper.make_node("Mul", ["pixels", "half"], ["scaled"])], "mul", [inp], [o1], [half])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 7
path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/image_model.onnx"
onnx.save(model, path)
print("saved", path)
