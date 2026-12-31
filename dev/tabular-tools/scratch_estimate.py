#!/usr/bin/env python3
"""§11.4 part ③ 离线估算：按拓扑序模拟张量存活，给出单次推理的激活峰值。

§11.4 里 part ③（ORT 输入 / 输出 / run scratch）此前被记为「运行期静态不可上界」：
ORT C API 1.28 没有 Session→Graph 入口，core 只暴露边界张量的 dtype/shape。路线 (a)
就是把这件事挪到打包期做 —— 直接读 .onnx，用 onnx 自身做形状推断，再按拓扑序把
「已产出且仍被后续节点需要」的张量加起来取峰值。这个峰值是**激活集总和的保守上界**：
BFC arena 会复用已释放的块，真实占用只会更小；碎片和 arena 预留另算。

用法：
  python3 dev/tabular-tools/scratch_estimate.py --fixtures <fixtures根> --rows 1000
  python3 dev/tabular-tools/scratch_estimate.py --fixtures ... --rows 250000 --models wide64_reg,mc10
  python3 dev/tabular-tools/scratch_estimate.py --fixtures ... --rows 100000 --json out.json

依赖 onnx / numpy：python3 -m venv ~/.venvs/tabular-tools && ~/.venvs/tabular-tools/bin/pip install onnx numpy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, shape_inference

# ONNX TensorProto dtype → 元素字节数
DTYPE_BYTES = {
    TensorProto.FLOAT: 4,
    TensorProto.DOUBLE: 8,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.INT64: 8,
    TensorProto.INT32: 4,
    TensorProto.INT16: 2,
    TensorProto.INT8: 1,
    TensorProto.UINT8: 1,
    TensorProto.BOOL: 1,
}


def _concrete_dims(shape, rows: int):
    """把 schema 里的 "N" / -1 换成具体行数，其余维度原样。"""
    dims = []
    for axis, dim in enumerate(shape):
        if dim in ("N", "n", -1, None) or isinstance(dim, str):
            dims.append(rows if axis == 0 else 1)
        else:
            dims.append(int(dim))
    return dims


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
        if output.get("kind") == "logits":
            shape = [rows, width]
        else:
            shape = [rows, width]
    else:
        shape = [rows, 1]
    dtype = output.get("dtype", "float32")
    elem = {"float32": 4, "float16": 2, "int8": 1, "uint8": 1}.get(dtype, 4)
    return name, shape, elem


def peak_activation_bytes(model_path: Path, schema: dict, rows: int):
    model = onnx.load(str(model_path))
    _bind_inputs(model, schema, rows)
    inferred = shape_inference.infer_shapes(model, strict_mode=False)

    # name → (dtype, shape)
    known = {}
    for value_info in list(inferred.graph.value_info) + list(inferred.graph.output):
        t = value_info.type.tensor_type
        if not t.HasField("shape"):
            continue
        dims = []
        for dim in t.shape.dim:
            dims.append(dim.dim_value if dim.HasField("dim_value") else -1)
        known[value_info.name] = (t.elem_type, dims)

    # 声明的输出张量若没推出形状，按 schema 兜底（tabular 只读这一个 float 张量）
    output_fallback = _declared_output_fallback(schema, rows)
    if output_fallback:
        name, shape, elem = output_fallback
        if name not in known or _bytes_of(known[name][1]) == 0:
            known[name] = (TensorProto.FLOAT if elem == 4 else known.get(name, (TensorProto.FLOAT, None))[0],
                           list(shape))
    output_override = None
    if output_fallback:
        output_override = (output_fallback[0], output_fallback[1], output_fallback[2])

    initializers = {i.name for i in model.graph.initializer}
    consumers = {}
    for node in inferred.graph.node:
        for name in node.input:
            if name:
                consumers[name] = consumers.get(name, 0) + 1

    live = {}
    peak = 0
    peak_node = ""
    unresolved = []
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
            if size == 0:
                unresolved.append(f"{node.name or node.op_type}:{name}")
                continue
            live[name] = size * DTYPE_BYTES.get(dtype, 4)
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
        "unresolved_outputs": unresolved[:8],
        "unresolved_count": len(unresolved),
    }


def _fmt_mb(value: int) -> str:
    return f"{value / (1024 * 1024):.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, help="fixtures 根目录（含 <name>/model.onnx）")
    parser.add_argument("--rows", type=int, default=1000, help="批量行数（forecasting 是窗口数 N）")
    parser.add_argument("--models", default="", help="逗号分隔的模型名，默认全部")
    parser.add_argument("--json", default="", help="把结果写到该 JSON 路径")
    parser.add_argument("--table", action="store_true", help="输出 markdown 表")
    args = parser.parse_args()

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
            stat = peak_activation_bytes(model_path, schema, args.rows)
        except Exception as exc:  # noqa: BLE001 - 单个模型失败不该中断整批
            results.append({"model": entry.name, "error": str(exc)[:200]})
            continue
        stat["model"] = entry.name
        stat["task"] = schema.get("task", "")
        results.append(stat)

    rows = []
    for stat in results:
        if "error" in stat:
            rows.append(f"| {stat['model']} | — | — | — | ERROR: {stat['error']} |")
            continue
        rows.append(
            f"| {stat['model']} | {stat['task']} | {stat['graph_nodes']} | "
            f"{_fmt_mb(stat['peak_bytes'])} | {stat['peak_node']} |"
        )

    if args.table:
        print(f"| 模型 | task | 节点数 | 激活峰值 MB | 峰值节点 |")
        print("|---|---|---|---|---|")
        print("\n".join(rows))
    else:
        print(f"rows={args.rows}  models={len(results)}")
        for stat in results:
            if "error" in stat:
                print(f"{stat['model']:<20} ERROR {stat['error']}")
                continue
            print(
                f"{stat['model']:<20} nodes={stat['graph_nodes']:<4} "
                f"peak={_fmt_mb(stat['peak_bytes'])}MB at {stat['peak_node']}"
                + (f"  unresolved={stat['unresolved_count']}" if stat["unresolved_count"] else "")
            )

    if args.json:
        Path(args.json).write_text(json.dumps({"rows": args.rows, "results": results}, indent=2))
        print(f"json → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
