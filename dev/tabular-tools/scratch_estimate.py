#!/usr/bin/env python3
"""§11.4 part ③ 离线估算：给出模型级激活内存系数（bytesPerRow / fixedBytes）。

口径（重要）：这里算的是 **ONNX 图的活中间张量集峰值**，也就是「模型级激活估算」，
不是 ORT 运行期内存上界。ORT 算子内部 workspace / kernel scratch、EP 自身额外分配、
线程池与执行器开销、session 常驻权重、以及形状推断解不出来的张量都不在这个数里。

做法：按拓扑序模拟张量存活（先产出、后释放已耗尽消费者的输入），把 schema 声明的
批次维钉成具体值，用 onnx shape inference 推出各张量形状，取活张量总和峰值。

系数来源：同一张图在多个批次规模下各跑一次，若峰值随批次线性增长就拟合出
`peak ≈ fixedBytes + bytesPerRow × rows`；非线性 / 不稳定时**不硬拟合**，直接标为
不可用（complete=false）。固定批次导出的模型（输入首维是具体整数）只给 fixedBytes。

未知形状不静默算零：影响 schema 声明输出的可达张量若推不出形状，该模型标为
complete=false，不产出可用于准入的系数；不可达的分支单独计数。

用法：
  python3 dev/tabular-tools/scratch_estimate.py --fixtures <fixtures根>
  python3 dev/tabular-tools/scratch_estimate.py --fixtures ... --rows 1000 --json out.json --table
  python3 dev/tabular-tools/scratch_estimate.py --fixtures ... --models wide64_reg,knn_clf --manifest
  python3 dev/tabular-tools/scratch_estimate.py --fixtures ... --write-manifests   # 打包期生成字段

--manifest 会为每个模型打印可直接放进 manifest.json 的 `part3Estimate` 片段；
--write-manifests 直接把该字段写回 `<name>/manifest.json`（模型发布工具该做的事）。

依赖 onnx / numpy：
  python3 -m venv ~/.venvs/tabular-tools && ~/.venvs/tabular-tools/bin/pip install onnx numpy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, numpy_helper, shape_inference

# ONNX TensorProto dtype → 元素字节数。只收固定元素宽度的类型：不在表里的
# dtype 一律按「无法可靠计量」处理（记 unresolved，不影响声明输出则单列），
# 不允许回退成 4 字节——UINT64 / COMPLEX64 / COMPLEX128 会被那样低估。
DTYPE_BYTES = {
    TensorProto.FLOAT: 4,
    TensorProto.DOUBLE: 8,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.FLOAT8E4M3FN: 1,
    TensorProto.FLOAT8E4M3FNUZ: 1,
    TensorProto.FLOAT8E5M2: 1,
    TensorProto.FLOAT8E5M2FNUZ: 1,
    TensorProto.INT64: 8,
    TensorProto.INT32: 4,
    TensorProto.INT16: 2,
    TensorProto.INT8: 1,
    TensorProto.UINT64: 8,
    TensorProto.UINT32: 4,
    TensorProto.UINT16: 2,
    TensorProto.UINT8: 1,
    TensorProto.BOOL: 1,
    TensorProto.COMPLEX64: 8,
    TensorProto.COMPLEX128: 16,
}
# 子字节打包（INT4/UINT4/FLOAT4）与变长（STRING）没有「每元素整字节数」，
# 显式列出以便诊断里区分「未知 dtype」与「已知但不可按字节计量」。
PACKED_OR_VARIABLE_DTYPES = {
    getattr(TensorProto, name)
    for name in ("INT4", "UINT4", "FLOAT4E2M1", "STRING")
    if hasattr(TensorProto, name)
}

METHOD = "onnx-live-tensor-v1"
VERSION = 1

# 线性拟合的相对容差：残差超过峰值的这个比例就判为非线性，不产出系数。
LINEARITY_TOLERANCE = 0.02
# 可准入系数的最小采样点数：两点拟合的残差恒为 0，无法验证中间是否存在非线性。
MIN_FIT_SAMPLES = 3


def _concrete_dims(shape, rows: int):
    """把 schema 里的 "N" / -1 换成具体行数，其余维度原样。"""
    dims = []
    for axis, dim in enumerate(shape):
        if dim in ("N", "n", -1, None) or isinstance(dim, str):
            dims.append(rows if axis == 0 else 1)
        else:
            dims.append(int(dim))
    return dims


def _declared_batch(schema) -> int | None:
    """schema 输入首维若是具体整数，返回该固定批次；任一输入是符号维则 None。"""
    fixed = None
    for spec in schema.get("inputs", []):
        shape = spec.get("shape") or []
        if not shape:
            continue
        first = shape[0]
        if isinstance(first, str) or first in (-1, None):
            return None
        try:
            value = int(first)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        if fixed is None:
            fixed = value
        elif fixed != value:
            return None
    return fixed


def _bind_inputs(model, schema, rows: int):
    """把模型输入形状钉成具体值，让形状推断能一路推下去。"""
    bindings = {}
    for spec in schema.get("inputs", []):
        bindings[spec["name"]] = _concrete_dims(spec["shape"], rows)
    init_names = {i.name for i in model.graph.initializer}
    for value_info in model.graph.input:
        if value_info.name in init_names:
            continue
        dims = bindings.get(value_info.name)
        if dims is None:
            # schema 没声明的输入：保留符号维度，推断会在用到它时停下
            continue
        tensor_type = value_info.type.tensor_type
        tensor_type.ClearField("shape")
        for dim in dims:
            tensor_type.shape.dim.add().dim_value = int(dim)
    return bindings


def _dtype_bytes(dtype):
    """固定元素宽度 dtype 的字节数；不可按整字节计量或未知时返回 None（不猜 4 字节）。"""
    return DTYPE_BYTES.get(dtype)


def _bytes_of(shape) -> int:
    if shape is None:
        return 0
    total = 1
    for dim in shape:
        if dim <= 0:
            return 0  # 符号维度未解析出来
        total *= int(dim)
    return total


def _declared_output_fallback(schema: dict, rows: int):
    """schema 声明的输出张量：形状推断没解析出来时按 schema 兜底。

    `reg` 这类图把输出写成符号维度，推断链断了就取不到形状；tabular 读取的就是
    这一个张量，漏掉它等于把 part④ 的输出 tensor 从 part③ 里漏掉。
    """
    output = schema.get("output") or {}
    name = output.get("name")
    if not name:
        return None
    task = output.get("task", schema.get("task", ""))
    if task == "forecasting":
        width = int(schema.get("horizon") or 1)
        shape = [rows, width]
    elif task == "classification":
        labels = output.get("labels") or []
        if output.get("positiveClassIndex") is not None:
            width = 2
        else:
            width = len(labels) or 1
        shape = [rows, width]
    else:
        shape = [rows, 1]
    dtype = output.get("dtype", "float32")
    elem = {"float32": 4, "float16": 2, "int8": 1, "uint8": 1, "float64": 8, "int32": 4}.get(
        dtype, 0
    )
    if not elem:
        return None
    return name, shape, elem


def _attr(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == onnx.AttributeProto.INT:
                return attr.i
            if attr.type == onnx.AttributeProto.FLOAT:
                return attr.f
            if attr.type == onnx.AttributeProto.STRING:
                return attr.s.decode("utf-8", "replace")
            if attr.type == onnx.AttributeProto.INTS:
                return list(attr.ints)
            if attr.type == onnx.AttributeProto.TENSOR:
                return onnx.numpy_helper.to_array(attr.t)
    return default


def _shape_preserving(node, shapes):
    """输出形状与第一个输入相同的一元算子（Cast 只换 dtype）。"""
    first = shapes.get(node.input[0]) if node.input else None
    if first is None:
        return None
    dtype, dims = first
    if node.op_type == "Cast":
        dtype = _attr(node, "to", dtype)
    return dtype, list(dims)


def _reduce_shape(node, shapes, consts):
    """Reduce* / ArgMax / ArgMin：按 axes 与 keepdims 推出输出维度。"""
    first = shapes.get(node.input[0]) if node.input else None
    if first is None:
        return None
    dtype, dims = first
    axes = None
    if len(node.input) > 1 and node.input[1] in consts:
        axes = [int(v) for v in consts[node.input[1]].reshape(-1)]
    elif _attr(node, "axes") is not None:
        axes = [int(v) for v in _attr(node, "axes")]
    if not axes:
        return None
    keepdims = int(_attr(node, "keepdims", 1))
    rank = len(dims)
    resolved = []
    normalized = {axis if axis >= 0 else axis + rank for axis in axes}
    for axis, dim in enumerate(dims):
        if axis not in normalized:
            resolved.append(dim)
        elif keepdims:
            resolved.append(1)
    if node.op_type in ("ArgMax", "ArgMin"):
        dtype = TensorProto.INT64
    return dtype, resolved


def _array_feature_extractor_shape(node, shapes, consts):
    """ai.onnx.ml ArrayFeatureExtractor：按列下标取子集。

    `data` 是 [N, C]，`indices` 是长度 K 的整数表 → [N, K]；rank-1 的 data 只取
    下标那一维。indices 可能是常量，也可能是运行时张量（argmax 结果），后者只能
    用它的元素个数。
    """
    data = shapes.get(node.input[0])
    if data is None or not data[1]:
        return None
    count = None
    if len(node.input) > 1:
        value = consts.get(node.input[1])
        if value is not None:
            count = int(value.size)
        else:
            index_shape = shapes.get(node.input[1])
            if index_shape is not None:
                count = _bytes_of(index_shape[1]) or None
    if not count:
        return None
    if len(data[1]) >= 2:
        return data[0], [data[1][0], count]
    return data[0], [count]


def _reshape_shape(node, shapes, consts):
    data = shapes.get(node.input[0])
    target = consts.get(node.input[1]) if len(node.input) > 1 else None
    if data is None or target is None:
        return None
    raw = [int(v) for v in target.reshape(-1)]
    elements = _bytes_of(data[1])
    if elements == 0:
        return None
    resolved = []
    for dim in raw:
        if dim == 0:
            resolved.append(data[1][len(resolved)] if len(resolved) < len(data[1]) else 0)
        elif dim == -1:
            known = 1
            for value in raw:
                if value > 0:
                    known *= value
            resolved.append(elements // known if known else 0)
        else:
            resolved.append(dim)
    return data[0], resolved


def _concat_shape(node, shapes, consts):
    axis = int(_attr(node, "axis", 0))
    dims_list = [shapes[name][1] for name in node.input if name in shapes]
    if len(dims_list) != len(node.input) or not dims_list:
        return None
    rank = len(dims_list[0])
    resolved = []
    for index in range(rank):
        if index == (axis if axis >= 0 else axis + rank):
            resolved.append(sum(dims[index] for dims in dims_list))
        else:
            resolved.append(dims_list[0][index])
    dtype = shapes[node.input[0]][0]
    return dtype, resolved


def _broadcast_shape(shapes_list):
    """numpy 式广播；任一维未知则放弃。"""
    if not shapes_list:
        return None
    rank = max(len(shape) for shape in shapes_list)
    if any(dim <= 0 for shape in shapes_list for dim in shape):
        return None
    padded = [[1] * (rank - len(shape)) + list(shape) for shape in shapes_list]
    resolved = []
    for axis in range(rank):
        dims = {shape[axis] for shape in padded}
        dims.discard(1)
        if len(dims) > 1:
            return None
        resolved.append(dims.pop() if dims else 1)
    return resolved


def _elementwise_shape(node, shapes):
    parts = [shapes[name][1] for name in node.input if name in shapes]
    if len(parts) != len(node.input):
        return None
    resolved = _broadcast_shape(parts)
    if resolved is None:
        return None
    return shapes[node.input[0]][0], resolved


def _transpose_shape(node, shapes):
    data = shapes.get(node.input[0])
    if data is None:
        return None
    perm = _attr(node, "perm")
    if not perm:
        return data[0], list(reversed(data[1]))
    return data[0], [data[1][axis] for axis in perm]


def _flatten_shape(node, shapes):
    data = shapes.get(node.input[0])
    if data is None:
        return None
    axis = int(_attr(node, "axis", 1))
    rank = len(data[1])
    if axis < 0:
        axis += rank
    if any(dim <= 0 for dim in data[1]):
        return None
    outer = 1
    for dim in data[1][:axis]:
        outer *= dim
    inner = 1
    for dim in data[1][axis:]:
        inner *= dim
    return data[0], [outer, inner]


def _topk_shape(node, shapes, consts):
    data = shapes.get(node.input[0])
    if data is None or not data[1] or any(dim <= 0 for dim in data[1]):
        return None
    k = None
    if len(node.input) > 1 and node.input[1] in consts:
        k = int(consts[node.input[1]].reshape(-1)[0])
    if k is None:
        k = _attr(node, "k")
    if not k:
        return None
    dims = list(data[1])
    dims[-1] = int(k)
    return [(data[0], dims), (TensorProto.INT64, dims)]


def _ml_operator_shape(node, shapes):
    """ai.onnx.ml 分类/回归算子：label [N]，概率/得分 [N, n_classes]。

    onnx 自身的 shape inference 对这几个 ML 算子只给部分信息，而它们是整条
    图的主干，漏掉它们等于把激活峰值漏掉——这是补全的主要来源。
    """
    data = shapes.get(node.input[0]) if node.input else None
    if data is None or not data[1]:
        return None
    batch = data[1][0]
    if node.op_type.endswith("Classifier"):
        labels = (
            _attr(node, "classlabels_int64s")
            or _attr(node, "classlabels_ints")
            or _attr(node, "classlabels_strings")
            or []
        )
        if not labels:
            return None
        return [(TensorProto.INT64, [batch]), (TensorProto.FLOAT, [batch, len(labels)])]
    targets = _attr(node, "n_targets") or _attr(node, "targets") or 1
    return [(TensorProto.FLOAT, [batch, int(targets)])]


SHAPE_PRESERVING_OPS = {
    "Cast",
    "Identity",
    "Relu",
    "Neg",
    "Abs",
    "Sqrt",
    "Exp",
    "Log",
    "Erf",
    "Not",
    "Equal",
    "Less",
    "Greater",
    "LessOrEqual",
    "GreaterOrEqual",
    "Reciprocal",
    "Tanh",
    "Sigmoid",
}
REDUCE_OPS = {
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceSumSquare",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ArgMax",
    "ArgMin",
}


def _complete_shapes(graph, known, arrays):
    """补全 shape inference 没解析出来的张量形状。

    对能由常量输入或图结构唯一确定的算子给出形状（ML 分类/回归主干、Cast /
    Reduce / Reshape / ArrayFeatureExtractor / Concat），推不出来的一律留空——调用
    方会把「影响声明输出的未知形状」判为估算不完整，而不是当成零。
    """
    consts = dict(arrays)
    nontensor = set()
    # Only non-degenerate shapes (every dim > 0) are adopted, and each pass stops
    # when none was adopted: that both terminates and keeps a symbolic result for
    # the reachability report rather than pretending it resolved.
    progress = True
    while progress:
        progress = False
        for node in graph.node:
            missing = [
                name
                for name in node.output
                if name and (name not in known or _bytes_of(known[name][1]) == 0)
            ]
            if not missing or node.op_type == "ZipMap":
                continue
            resolved = None
            if node.op_type in SHAPE_PRESERVING_OPS:
                resolved = [_shape_preserving(node, known)]
            elif node.op_type in REDUCE_OPS:
                resolved = [_reduce_shape(node, known, consts)]
            elif node.op_type == "ArrayFeatureExtractor":
                resolved = [_array_feature_extractor_shape(node, known, consts)]
            elif node.op_type == "Reshape":
                resolved = [_reshape_shape(node, known, consts)]
            elif node.op_type == "Concat":
                resolved = [_concat_shape(node, known, consts)]
            elif node.op_type in ("Add", "Sub", "Mul", "Div", "Max", "Min", "Where", "Pow"):
                resolved = [_elementwise_shape(node, known)]
            elif node.op_type == "Transpose":
                resolved = [_transpose_shape(node, known)]
            elif node.op_type == "Flatten":
                resolved = [_flatten_shape(node, known)]
            elif node.op_type == "TopK":
                resolved = _topk_shape(node, known, consts)
            elif node.op_type in ("Scan", "Loop", "If"):
                # 子图算子的形状取决于 body 的迭代语义，不在这里猜：留空并让
                # 可达性判定把它标成「估算不完整」。
                continue
            elif node.op_type in (
                "TreeEnsembleClassifier",
                "SVMClassifier",
                "LinearClassifier",
                "TreeEnsembleRegressor",
                "SVMRegressor",
                "LinearRegressor",
            ):
                resolved = _ml_operator_shape(node, known)
            if resolved is None:
                continue
            for name, shape in zip(node.output, resolved):
                if not name or shape is None:
                    continue
                if name in known and _bytes_of(known[name][1]) != 0:
                    continue
                if _bytes_of(shape[1]) == 0:
                    continue
                known[name] = shape
                progress = True
    # A ZipMap's output is a sequence of maps, not a tensor: it is never part of
    # the activation set and must not be reported as an unresolved tensor.
    for node in graph.node:
        if node.op_type == "ZipMap":
            for name in node.output:
                nontensor.add(name)
    return nontensor


def _output_affecting(graph, declared_outputs):
    """从声明输出反向传播，返回能影响输出的张量名集合。

    用来把「推不出形状」的张量分成两类：影响声明输出（估算不完整）和不可达
    （对这张模型的激活峰值没有贡献，忽略是安全的）。
    """
    producers = {}
    for node in graph.node:
        for name in node.output:
            if name:
                producers[name] = node
    affecting = set()
    stack = [name for name in declared_outputs if name]
    while stack:
        name = stack.pop()
        if name in affecting:
            continue
        affecting.add(name)
        node = producers.get(name)
        if node is None:
            continue
        for src in node.input:
            if src:
                stack.append(src)
    return affecting


def peak_activation_bytes(model_path: Path, schema: dict, rows: int):
    model = onnx.load(str(model_path))
    _bind_inputs(model, schema, rows)
    inferred = shape_inference.infer_shapes(model, strict_mode=False)

    # name → (dtype, shape)
    known = {}
    # Graph inputs are part of the live set too (they are the tensors every first
    # node reads), and the completion pass needs them to start from.
    for value_info in (
        list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    ):
        t = value_info.type.tensor_type
        if not t.HasField("shape"):
            continue
        dims = []
        for dim in t.shape.dim:
            dims.append(dim.dim_value if dim.HasField("dim_value") else -1)
        known[value_info.name] = (t.elem_type, dims)

    # 声明的输出张量若没推出形状，按 schema 兜底（tabular 只读这一个 float 张量）
    output_fallback = _declared_output_fallback(schema, rows)
    output_override = None
    if output_fallback:
        name, shape, elem = output_fallback
        if name not in known or _bytes_of(known[name][1]) == 0:
            known[name] = (
                TensorProto.FLOAT if elem == 4 else known.get(name, (TensorProto.FLOAT, None))[0],
                list(shape),
            )
        output_override = (output_fallback[0], output_fallback[1], output_fallback[2])

    initializers = {i.name for i in model.graph.initializer}
    arrays = {}
    for tensor in model.graph.initializer:
        try:
            arrays[tensor.name] = onnx.numpy_helper.to_array(tensor)
        except Exception:  # noqa: BLE001 - 只有常量输入参与形状推导
            continue
        # Weights and constant tables are not part of the activation set (the
        # simulation below only adds node outputs to `live`), but the shape rules
        # need their shapes to resolve the ops that consume them.
        known[tensor.name] = (tensor.data_type, [int(dim) for dim in tensor.dims])
    nontensor = _complete_shapes(inferred.graph, known, arrays)
    declared_outputs = [value_info.name for value_info in inferred.graph.output]
    if output_fallback:
        declared_outputs.append(output_fallback[0])
    affecting = _output_affecting(inferred.graph, declared_outputs)

    consumers = {}
    for node in inferred.graph.node:
        for name in node.input:
            if name:
                consumers[name] = consumers.get(name, 0) + 1

    live = {}
    peak = 0
    peak_node = ""
    unresolved_blocking = []
    unresolved_dead = []
    dtype_unresolved = 0
    for node in inferred.graph.node:
        # 先产出（此时输入还没释放，OR 内核同时在用量最大）
        for name in node.output:
            if name in initializers or not name:
                continue
            if output_override and name == output_override[0]:
                size = _bytes_of(output_override[1]) * output_override[2]
                if size:
                    live[name] = size
                    continue
            dtype, dims = known.get(name, (0, None))
            size = _bytes_of(dims)
            elem = _dtype_bytes(dtype)
            if size == 0 or elem is None:
                if name in nontensor:
                    continue
                entry = f"{node.name or node.op_type}:{name}"
                if size != 0:
                    # 形状可解析但 dtype 不能按字节计量：不猜 4 字节，按未解析记账。
                    if dtype in PACKED_OR_VARIABLE_DTYPES:
                        entry += " (packed/variable dtype)"
                    else:
                        entry += f" (unsupported dtype {dtype})"
                    dtype_unresolved += 1
                if name in affecting:
                    unresolved_blocking.append(entry)
                else:
                    unresolved_dead.append(entry)
                continue
            live[name] = size * elem
        mark = sum(live.values())
        if mark > peak:
            peak, peak_node = mark, (node.name or node.op_type)
        # 再释放已耗尽消费者的输入（图输入本身不算激活，但输出张量若同时是输入也要计）
        for name in node.input:
            if not name or name in initializers:
                continue
            consumers[name] -= 1
            if consumers[name] <= 0:
                live.pop(name, None)

    return {
        "rows": rows,
        "peak_bytes": peak,
        "peak_node": peak_node,
        "graph_nodes": len(inferred.graph.node),
        "unresolved_outputs": (unresolved_blocking + unresolved_dead)[:8],
        "unresolved_count": len(unresolved_blocking) + len(unresolved_dead),
        "unresolved_blocking_count": len(unresolved_blocking),
        "unresolved_dead_count": len(unresolved_dead),
        "unsupported_dtype_count": dtype_unresolved,
    }


def _fit_linear(samples):
    """samples: [(rows, peak_bytes)]，返回 (bytesPerRow, fixedBytes, residual) 或 None。

    至少三个采样点才拟合：两点必然落在同一条直线上，残差恒为 0，中间的非线性
    无法被察觉（1MB / 20MB / 4MB 这样的曲线两端照样能连成一条线）。
    """
    if len(samples) < MIN_FIT_SAMPLES:
        return None
    (r1, p1), (r2, p2) = samples[0], samples[-1]
    if r2 == r1:
        return None
    slope = (p2 - p1) / (r2 - r1)
    if slope < 0:
        return None
    intercept = p1 - slope * r1
    # 中间点残差：超过容差说明不是一条直线（例如图里有固定批形状的旁支）
    worst = 0.0
    for rows, peak in samples:
        predicted = slope * rows + intercept
        scale = max(float(peak), 1.0)
        worst = max(worst, abs(predicted - peak) / scale)
    return slope, intercept, worst


def estimate_package(model_path: Path, schema: dict, batch_scale: int, sample_base: int):
    """在多个批次规模上取峰值，决定 per-row / fixed 并拟合系数。"""
    fixed_batch = _declared_batch(schema)
    if fixed_batch is not None:
        stat = peak_activation_bytes(model_path, schema, fixed_batch)
        return {
            "kind": "fixed",
            "fixedBytes": int(stat["peak_bytes"]),
            "bytesPerRow": 0,
            "complete": stat["unresolved_blocking_count"] == 0 and stat["peak_bytes"] > 0,
            "samples": [{"rows": fixed_batch, "peakBytes": int(stat["peak_bytes"])}],
            "unresolvedCount": stat["unresolved_count"],
            "unresolvedBlockingCount": stat["unresolved_blocking_count"],
            "unsupportedDtypeCount": stat["unsupported_dtype_count"],
            "graphNodes": stat["graph_nodes"],
            "peakNode": stat["peak_node"],
            "declaredBatch": fixed_batch,
        }

    multiples = [1, 2, 4][:batch_scale]
    samples = []
    stats = []
    for multiple in multiples:
        rows = sample_base * multiple
        try:
            stat = peak_activation_bytes(model_path, schema, rows)
        except Exception as exc:  # noqa: BLE001 - 单个规模失败即判不可用
            return {"kind": "per-row", "complete": False, "error": str(exc)[:200], "samples": samples}
        stats.append(stat)
        samples.append({"rows": rows, "peakBytes": int(stat["peak_bytes"])})
        if stat["peak_bytes"] == 0:
            return {
                "kind": "per-row",
                "complete": False,
                "error": "peak resolved to zero",
                "samples": samples,
            }

    blocking = max(stat["unresolved_blocking_count"] for stat in stats)
    fit = _fit_linear([(s["rows"], s["peakBytes"]) for s in samples])
    result = {
        "kind": "per-row",
        "samples": samples,
        "unresolvedCount": max(stat["unresolved_count"] for stat in stats),
        "unresolvedBlockingCount": blocking,
        "unsupportedDtypeCount": max(stat["unsupported_dtype_count"] for stat in stats),
        "graphNodes": stats[0]["graph_nodes"],
        "peakNode": stats[0]["peak_node"],
    }
    if blocking > 0:
        result.update(
            {
                "complete": False,
                "bytesPerRow": 0,
                "fixedBytes": 0,
                "reason": f"{blocking} unresolved tensor(s) feed a declared output",
            }
        )
        return result
    if fit is None:
        reason = (
            f"fewer than {MIN_FIT_SAMPLES} samples cannot verify linearity"
            if len(samples) < MIN_FIT_SAMPLES
            else "no usable fit"
        )
        result.update({"complete": False, "bytesPerRow": 0, "fixedBytes": 0, "reason": reason})
        return result
    slope, intercept, residual = fit
    if residual > LINEARITY_TOLERANCE:
        result.update(
            {
                "complete": False,
                "bytesPerRow": 0,
                "fixedBytes": 0,
                "residual": round(residual, 6),
                "reason": "activation peak is not linear in the batch dimension",
            }
        )
        return result
    # 向上取整，避免系数把估算做小；fixedBytes 不能为负（噪声导致的微小负截距归零）
    result.update(
        {
            "complete": True,
            "bytesPerRow": int(-(-slope // 1)) if slope else 0,
            "fixedBytes": max(0, int(-(-intercept // 1))) if intercept > 0 else 0,
            "residual": round(residual, 6),
        }
    )
    return result


def manifest_fragment(estimate: dict):
    """把估算结果转成 manifest 的 `part3Estimate` 片段；不完整时返回 None。"""
    if not estimate.get("complete"):
        return None
    if estimate["kind"] == "fixed":
        return {
            "version": VERSION,
            "method": METHOD,
            "kind": "fixed",
            "fixedBytes": int(estimate["fixedBytes"]),
        }
    return {
        "version": VERSION,
        "method": METHOD,
        "kind": "per-row",
        "bytesPerRow": int(estimate["bytesPerRow"]),
        "fixedBytes": int(estimate.get("fixedBytes", 0)),
    }


def _fmt_mb(value: int) -> str:
    return f"{value / (1024 * 1024):.2f}"


def _self_test() -> int:
    """拟合与系数产出的纯逻辑自检：不读模型，只验判据是否 fail-closed。"""

    def fit(samples):
        return _fit_linear(samples)

    checks = 0
    failures = 0

    def check(ok, label):
        nonlocal checks, failures
        checks += 1
        if not ok:
            failures += 1
            print(f"FAIL {label}")

    linear = fit([(1000, 4000), (2000, 7600), (4000, 14800)])
    check(linear is not None, "linear samples must fit")
    if linear:
        _, _, residual = linear
        check(residual <= LINEARITY_TOLERANCE, "linear samples must stay inside tolerance")

    # 端点能连成直线、中间点却完全不符合线性：两点拟合看不出来，三点必须判出来。
    nonlinear = fit([(1000, 1 << 20), (2000, 20 << 20), (4000, 4 << 20)])
    check(nonlinear is not None and nonlinear[2] > LINEARITY_TOLERANCE,
          "1MB/20MB/4MB must be flagged non-linear")

    check(fit([(1000, 1 << 20), (2000, 2 << 20)]) is None,
          "two samples must not produce a coefficient")

    # dtype 表自身的回归：补齐的类型算对宽度，打包/变长与未知类型一律 None。
    check(_dtype_bytes(TensorProto.UINT64) == 8, "UINT64 must be 8 bytes")
    check(_dtype_bytes(TensorProto.COMPLEX128) == 16, "COMPLEX128 must be 16 bytes")
    check(_dtype_bytes(TensorProto.FLOAT8E4M3FN) == 1, "FLOAT8E4M3FN must be 1 byte")
    check(
        all(_dtype_bytes(dtype) is None for dtype in PACKED_OR_VARIABLE_DTYPES),
        "packed/variable dtypes must not be sized",
    )
    check(_dtype_bytes(999999) is None, "an unknown dtype must not default to 4 bytes")

    check(manifest_fragment({"kind": "per-row", "complete": False}) is None,
          "an incomplete estimate must not emit a manifest fragment")
    check(
        manifest_fragment(
            {"kind": "per-row", "complete": True, "bytesPerRow": 3216, "fixedBytes": 0}
        )
        == {"version": VERSION, "method": METHOD, "kind": "per-row", "bytesPerRow": 3216,
            "fixedBytes": 0},
        "a complete estimate must emit the documented fragment",
    )
    print(f"self-test: {checks} checks, {failures} failures")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", default="", help="fixtures 根目录（含 <name>/model.onnx）")
    parser.add_argument(
        "--rows",
        type=int,
        default=1000,
        help="拟合的基准批次（模型批次维：分类/回归是行数，forecasting 是窗口数）",
    )
    parser.add_argument(
        "--scales",
        type=int,
        default=3,
        choices=[2, 3],
        help="采样几个批次规模拟合（默认 3：base、2×、4×）；2 只作诊断，不产出 part3Estimate",
    )
    parser.add_argument("--models", default="", help="逗号分隔的模型名，默认全部")
    parser.add_argument("--json", default="", help="把结果写到该 JSON 路径")
    parser.add_argument("--table", action="store_true", help="输出 markdown 表")
    parser.add_argument("--manifest", action="store_true", help="打印每个模型的 part3Estimate 片段")
    parser.add_argument(
        "--write-manifests",
        action="store_true",
        help="把 part3Estimate 写回 <name>/manifest.json（打包期由发布工具执行）",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="只跑拟合与系数产出的逻辑自检（不需要 --fixtures）：验证非线性与两点采样被拒",
    )
    args = parser.parse_args()

    if args.self_test:
        return _self_test()
    if not args.fixtures:
        parser.error("--fixtures is required unless --self-test")
    if args.scales < MIN_FIT_SAMPLES:
        print(
            f"warning: --scales {args.scales} is diagnostic only — fewer than "
            f"{MIN_FIT_SAMPLES} samples cannot verify linearity, so no part3Estimate "
            "will be emitted for any model"
        )

    root = Path(args.fixtures)
    wanted = {m.strip() for m in args.models.split(",") if m.strip()}
    results = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        model_path = entry / "model.onnx"
        schema_path = entry / "schema.json"
        if not model_path.exists() or not schema_path.exists():
            continue
        if wanted and entry.name not in wanted:
            continue
        schema = json.loads(schema_path.read_text())
        try:
            estimate = estimate_package(model_path, schema, args.scales, args.rows)
        except Exception as exc:  # noqa: BLE001 - 单个模型失败不该中断整批
            results.append({"model": entry.name, "error": str(exc)[:200], "complete": False})
            continue
        estimate["model"] = entry.name
        estimate["task"] = schema.get("task", "")
        results.append(estimate)

        if args.write_manifests:
            fragment = manifest_fragment(estimate)
            manifest_path = entry / "manifest.json"
            if fragment is None or not manifest_path.exists():
                continue
            manifest = json.loads(manifest_path.read_text())
            manifest["part3Estimate"] = fragment
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    if args.table:
        print("| 模型 | task | 节点数 | kind | bytesPerRow | fixedBytes | 状态 |")
        print("|---|---|---|---|---|---|---|")
        for stat in results:
            if "error" in stat:
                print(f"| {stat['model']} | — | — | — | — | — | ERROR: {stat['error']} |")
                continue
            status = "ok" if stat["complete"] else "不完整: " + str(stat.get("reason", "?"))
            fixed = stat.get("fixedBytes", 0) or 0
            print(
                f"| {stat['model']} | {stat['task']} | {stat['graphNodes']} | {stat['kind']} | "
                f"{stat.get('bytesPerRow', 0)} | {fixed} | {status} |"
            )
    else:
        print(f"base rows={args.rows}  models={len(results)}")
        for stat in results:
            if "error" in stat:
                print(f"{stat['model']:<20} ERROR {stat['error']}")
                continue
            if stat["complete"]:
                detail = (
                    f"kind={stat['kind']} bytesPerRow={stat.get('bytesPerRow', 0)} "
                    f"fixedBytes={stat.get('fixedBytes', 0)} "
                    f"@{args.rows}rows≈{_fmt_mb(stat['samples'][-1]['peakBytes'])}MB"
                )
            else:
                detail = f"INCOMPLETE {stat.get('reason', '')}"
            print(f"{stat['model']:<20} {detail}")

    if args.manifest:
        for stat in results:
            if "error" in stat:
                continue
            fragment = manifest_fragment(stat)
            if fragment is None:
                print(f"{stat['model']}: (no part3Estimate — {stat.get('reason', 'incomplete')})")
            else:
                print(f"{stat['model']}: {json.dumps(fragment, ensure_ascii=False)}")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"method": METHOD, "version": VERSION, "baseRows": args.rows, "results": results},
                       ensure_ascii=False, indent=2)
        )
        print(f"json → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
