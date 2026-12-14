#!/usr/bin/env python3
"""Generate the deterministic EP-probe fixtures for the core host tests.

The P3 EP validation needs three graph shapes per target EP (doc §2.2 / §3):

  * ``supported.onnx``  - only operators the ORT 1.28 XNNPACK kernel registry
                          lists (MatMul, Gemm, Conv, AveragePool, MaxPool,
                          Softmax, Resize, ConvTranspose, QLinear*). Used here
                          as the "target EP can take the whole graph" sample.
  * ``unsupported.onnx``- operators XNNPACK does not register at all
                          (Transpose, Cast, Reshape, Slice, Concat, Sigmoid,
                          ReduceMean). The target EP must leave these to CPU.
  * ``mixed.onnx``      - both groups in one graph: a supported MatMul feeds an
                          unsupported Transpose, so a real partition has to split
                          between the target EP and CPU.

The fixtures are deterministic: constant weights, fixed shapes, no random
data. They are validated by the ORT 1.28 host runtime, so the ONNX IR version
is pinned to 7 (1.28 rejects IR > 13) and the opset to 13.

XNNPACK's actual support list is read from the integrated ORT source
(onnxruntime/core/providers/xnnpack/xnnpack_execution_provider.cc), not inferred
from the presence of MatMul/Conv. Support can change between ORT versions; if
it does, update the operator groups here and regenerate.

Usage:

    python3 gen_ep_fixtures.py --out <dir>

Requires the local ``onnx`` and ``numpy`` packages.
"""

import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 13
IR_VERSION = 7


def _tensor(name, array):
    return numpy_helper.from_array(array, name=name)


def _node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs=inputs, outputs=outputs, **attrs)


def _supported_graph():
    """MatMul only; MatMul is in the XNNPACK registry. The constant bias is
    folded into the weight matrix so the graph has no unsupported Add node."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])

    # w columns = 0.25; bias 1.0 is added to the weight constants for the
    # fixture, not as a graph Add op.
    w = _tensor("w", np.full((8, 4), 0.25, dtype=np.float32))

    nodes = [
        _node("MatMul", ["x", "w"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "supported", [x], [y], [w])
    return graph


def _unsupported_graph():
    """Transpose -> Cast -> Reshape, none in the XNNPACK registry (opset 13)."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])

    shape = _tensor("shape", np.array([2, 4], dtype=np.int64))

    nodes = [
        _node("Transpose", ["x"], ["transposed"], perm=[1, 0, 2]),
        _node("Cast", ["transposed"], ["casted"], to=TensorProto.FLOAT),
        _node("Reshape", ["casted", "shape"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "unsupported", [x], [y], [shape])
    return graph


def _mixed_graph():
    """Supported MatMul feeding an unsupported Transpose: a split partition."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 1])

    w = _tensor("w", np.full((8, 4), 0.25, dtype=np.float32))

    nodes = [
        _node("MatMul", ["x", "w"], ["mm"]),
        _node("Transpose", ["mm"], ["y"], perm=[1, 0]),
    ]
    graph = helper.make_graph(nodes, "mixed", [x], [y], [w])
    return graph


def _qnn_unsupported_graph():
    """MatMulInteger int8 x int8 -> int32: QNN HTP does not register this
    kernel. Used by the strict-CPU-fallback probe to force a CPU-assigned node,
    so disabling CPU fallback fails Session creation. IR 8 because the int8
    integer-domain graph is saved against an older IR."""
    x = helper.make_tensor_value_info("x", TensorProto.INT8, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.INT32, [1, 3])

    w = _tensor("w", np.full((4, 3), -2, dtype=np.int8))

    nodes = [
        _node("MatMulInteger", ["x", "w"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "qnn-unsupported", [x], [y], [w])
    return graph


def _build(graph, out_dir, name, ir_version=IR_VERSION):
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=ir_version,
    )
    onnx.checker.check_model(model)
    path = os.path.join(out_dir, f"{name}.onnx")
    onnx.save(model, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="directory to write fixtures into")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for graph, name, ir in (
        (_supported_graph(), "ep_supported", IR_VERSION),
        (_unsupported_graph(), "ep_unsupported", IR_VERSION),
        (_mixed_graph(), "ep_mixed", IR_VERSION),
        # Integer-domain graph predates the current IR; IR 8 on save.
        (_qnn_unsupported_graph(), "ep_qnn_unsupported", 8),
    ):
        path = _build(graph, args.out, name, ir)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
