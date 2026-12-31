# part ③（模型级激活估算）离线工具链与 manifest 系数（§11.4）

> 2026-12-31 第二版：工具从「给一个 rows 的峰值」升级为「给模型级系数」，并把系数接进
> manifest 与准入。第一版的峰值表、真机对账、占位上限分析保留在下面（数字按新方法重出）。

## 一、口径（先定名，避免误读）

这里算的是 **ONNX 图的活中间张量集峰值**，即「模型级激活估算」。它不是 ORT 运行期内存上界：
以下都不在这个数里 ——

- ORT 算子内部 workspace / kernel scratch；
- EP 自身额外分配（XNNPACK / CoreML / QNN 融合后的执行图与本图不同）；
- 线程池与执行器开销；
- 模型权重与 session 常驻；
- 形状推断（含本轮补全规则）解不出来的张量 —— 这类不是算成 0，而是把该模型标成
  **估算不完整**，不产出可准入系数。

所以对外措辞一律是「模型级激活估算系数」，禁止写成 ORT scratch upper bound / 运行期内存硬上界。

## 二、工具

`dev/tabular-tools/scratch_estimate.py`，依赖 `onnx` + `numpy`：

```bash
python3 -m venv ~/.venvs/tabular-tools && ~/.venvs/tabular-tools/bin/pip install onnx numpy

# 全量系数 + 基线
~/.venvs/tabular-tools/bin/python dev/tabular-tools/scratch_estimate.py \
  --fixtures TestOnnx/android/app/src/main/assets/fixtures \
  --json dev/tabular-tools/part3-baseline.json

# 看几个模型、打印可进 manifest 的片段
... --models wide64_reg,knn_reg,svc --manifest

# 打包期直接写回 <name>/manifest.json（模型发布工具该做的事）
... --write-manifests
```

流程：

1. 按 `schema.json` 把模型的批次维钉成具体值（`"N"` → 行/窗口数，其余维度原样）。
2. `onnx.shape_inference` 跑一遍。
3. **形状补全**：对 onnx 自身推不出的主干算子按规则补 —— `Cast` / `Identity` / `Relu` 等保形算子的
   形状、`Reduce*` 的 axes+keepdims、按常量或张量形状求 `ArrayFeatureExtractor` / `Reshape` /
   `Concat` / `Transpose` / `Flatten` / `TopK` / 广播逐元素算子、以及 `ai.onnx.ml` 的
   `TreeEnsemble*` / `SVM*` / `Linear*Classifier|Regressor`（label `[N]`、概率/得分 `[N, C]`）。
   这些是 ML 图主干，漏掉等于把激活峰值漏掉。`ZipMap` 的输出是 map 序列不是张量，不参与统计。
4. 拓扑序模拟存活：先产出、再释放已耗尽消费者的输入，逐节点记活张量总和取峰值。
5. **可达性判定**：从声明输出反向传播得到「能影响输出的张量集」。推不出形状的张量只要落在这个
   集合里，该模型 `complete=false`（不静默算零）；不可达分支单独计数（`unresolvedDeadCount`），
   忽略它是安全的。
6. 同一张图在 base、2×、4× 三个批次规模各跑一次，线性拟合
   `peak ≈ fixedBytes + bytesPerRow × rows`；残差 > 2% 判为非线性，**不硬拟合**，同样 `complete=false`。
   固定批次导出的模型（输入首维是具体整数）只给 `fixedBytes`，标 `kind: "fixed"`。

输出字段：`kind` / `bytesPerRow` / `fixedBytes` / `complete` / `samples` / `unresolvedCount` /
`unresolvedBlockingCount` / `residual` / `peakNode`。`--manifest` 直接给 manifest 片段。

## 三、语料结果（本机 74 个模型，base rows=1000）

73 个模型 `complete=true`，1 个不完整（见 §四）。B/行 = 拟合斜率：

| 模型 | B/行 | fixedBytes | @250k 外推 |
|---|---|---|---|
| `knn_reg` | **3216** | 0 | 766.8 MB |
| `wide_multi` | 256 | 0 | 61.0 MB |
| `wide_reg` | 192 | 0 | 45.8 MB |
| `wide64_reg` | 320 | 0 | 76.3 MB |
| `gnb` / `clf` / `clf_multi` / `reg_mlp` / `wide8_reg` | 64 | 0 | 15.3 MB |
| `bern_nb` | 32 | 32 | 7.6 MB |
| `bd_int8_in` | 32 | 0 | 7.6 MB |
| `svc` / `gbc_clf` / `et_clf` / `histgbm_clf` / `log_reg` / `sig_clf` / `static_clf` / `multinomial_nb` | 24 | 0 | 5.7 MB |
| `q_lr` / `q_lr_fp16` | 16 | 0 / 4 | 3.8 MB |
| `logit_clf` | 12 | 0 | 2.9 MB |
| `bd_half_in` | 24 | 0 | 5.7 MB |
| `q_ridge_fp16` | 10 | 0 | 2.4 MB |
| `svr` / `lgb_reg` / `q_ridge` / `q_ridge_int8` | 8 | 0 / 5 | 1.9 MB |
| 绝大多数时序/特征 fixture（`cumsum*` / `roll*` / `share*` / `yoy` / `trend*` / `time` …） | 4 | 0 | 1.0 MB |

完整 74 条的 `samples` / `bytesPerRow` / `fixedBytes` / `residual` 落在
`dev/tabular-tools/part3-baseline.json`（`method = onnx-live-tensor-v1`）。

**语料差异**：本机 harness 的 fixture 目录是 82 个（可解析 74 个），第一版在另一台机器上跑的是
109/110 个，多出的 `ts_*`（时序深度族）、`mc5/mc10`（多分类）、`onehot_*`、`depth_attn`、
`static_batch4` 等不在这里。系数是按图算的，`onnx-live-tensor-v1` 方法不变，缺的那些必须在
有完整 harness 的机器上用同一条命令重跑，不能拿第一版的旧数字拼进来（旧数字是「只算已解析张量」
的口径，与本版不可混）。

## 四、不完整的模型：`knn_clf`

`knn_clf` 的距离矩阵由 `Scan`（子图循环）算出来，`Transpose` / `TopK` / `Where` 一路下游都依赖它。
`Scan` 的输出形状取决于 body 的迭代语义（这里 num_scan_inputs=2，两个输入的扫描长度还不一致），
工具选择的处理是**不猜**：`Scan` / `Loop` / `If` 的输出留空，可达性判定把它标成
「估算不完整」，于是 `knn_clf` 没有 `part3Estimate`。

这不是「算不出就算了」：把第一版那种「只算已解析张量」的 3216 B/行发给 `knn_clf` 就等于把
`Scan` 整块漏掉、还标成完整，所以宁可没有系数。`knn_reg` 同样是 KNN，但图里没有 `Scan`，系数完整（3216 B/行）。

后续如果要覆盖 `Scan`，正确做法是按 body 的语义把扫描长度与单步形状推出来，而不是给一个保守常数。

## 五、manifest 字段（准入侧）

```json
"part3Estimate": {
  "version": 1,
  "method": "onnx-live-tensor-v1",
  "kind": "per-row",
  "bytesPerRow": 3216,
  "fixedBytes": 0
}
```

- 整段可选：缺失 = **未知**，不是 0。旧 manifest 行为不变（仍只走 part①+④ 的闸），但文档与诊断
  必须标成「没有 part③ 估算」，不能算作通过了完整内存预算。
- `kind: "per-row"` 要求 `bytesPerRow`（`fixedBytes` 可省，默认 0）；`kind: "fixed"` 要求
  `fixedBytes`，且**不允许**出现 `bytesPerRow`（固定导出形状没有行项，写进来只会污染准入）。
- 校验（`MANIFEST_INVALID`）：未知 `version`、不支持的 `method`、未知 `kind`、未知字段、
  负数 / 小数 / 指数记法 / 超出 64 位、缺必填项；「字段缺失（未知）」与「字段错误（拒绝）」分开处理。
- 值由发布工具写入（`--write-manifests`），不要求模型作者手填。

准入数学（`engine::part3Admission`）：

```
M3 = fixedBytes + bytesPerRow × effectiveRows
```

`effectiveRows` = 实际送进 ORT 的批次维，不是用户输入行数：

| 场景 | effectiveRows |
|---|---|
| 分类 / 回归 | 输入行数 |
| Forecasting sequence | 派生窗口数 N = (T−L)/stride + 1 |
| Forecasting perStep | N × windowLength |
| 固定批模型 | 导出批 K（每 chunk 都喂 K） |
| 流式 forecast chunk | 该 chunk 行数（近似：一次前向闭合的窗口数上界由保留尾部 + chunk 决定，尾部已被 `kMaxForecastStreamLookback` 限住） |

乘加一律 `checkedMul` / `checkedAdd`，溢出直接拒（`BATCH_TOO_LARGE`）。超预算同样拒，报文里带上
`fixedBytes`、`bytesPerRow`、`effectiveRows` 与档位上限，便于定位。

每档上限（**provisional policy，未完成设备标定**）：

| 档位 | `maxPart3Bytes` | 依据 |
|---|---|---|
| Low | 96 MiB | 32×500k（`wide_reg`，part③≈96 MB）在 k62v1 与 iolite 均通过 |
| Mid | 96 MiB | 无 Mid 真机基线，沿用 Low 的保守值 |
| High | 128 MiB | 64×250k（≈76 MB）iolite 通过；64×500k（≈152 MB）被 LMK 回收，取崩点下方留余量 |

崩点只能当验收上界，所以 High 不贴 152 MB；这不是「每机型可用预算」，row / element / result 三项
仍是占位。公开文档与版本说明不得把这套 caps 描述成完整的生产内存安全保证。

## 六、与真机实测对账

`wide64_reg` 估 320 B/行 → 250k 行 = **76.3 MB**。真机侧同档（64 列 × 250k）唯一看得见的段间净增量
是 **~78 MB**（§11.4 part③ 复核段）。差 2%，方向、量级、斜率都对上。

段间 RSS 还含 allocator arena 保留与碎片，所以激活估算 ≤ 实际段间增量是正常的；
这条对账证明系数可用，不证明所有 EP / 所有模型同误差（EP 融合与本图的差异见 §一）。

## 七、占位上限 + 新闸门之后

三档 caps 的 row / element / result 现行值仍是 `maxBatchRows = 1,000,000`、`maxInputElementsTotal = 2^28`
（1 GB 输入）、`maxResultBytesTotal = 1 GB`。加上 part③ 闸后，同一批配置的结果：

| 模型 | 放进来的行数（旧） | part③ 估算 | 新闸门（Low/Mid 96 MiB） |
|---|---|---|---|
| `knn_reg`（3216 B/行） | 1,000,000 | 3067 MB | 1M 行被拒；31k 行以内可跑 |
| `wide64_reg`（320 B/行） | 1,000,000 | 305 MB | 1M 行被拒；314k 行以内可跑 |
| `wide_reg`（192 B/行） | 1,000,000 | 183 MB | 1M 行被拒；524k 行可跑 |
| `svc`（24 B/行） | 1,000,000 | 23 MB | 1M 行照旧通过 |
| `clf`（64 B/行） | 1,000,000 | 61 MB | 1M 行通过 |

差异来自模型级系数：同 schema、同 caps 下 `knn_reg` 与 `svc` 相差 130 倍，只看 schema 的闸门无法
同时做到「不误拒 svc」与「拦住 knn」，这正是让模型包携带系数的理由。

## 八、维护

fixture 集新增/替换模型后：

```bash
~/.venvs/tabular-tools/bin/python dev/tabular-tools/scratch_estimate.py \
  --fixtures TestOnnx/android/app/src/main/assets/fixtures \
  --json dev/tabular-tools/part3-baseline.json
git diff dev/tabular-tools/part3-baseline.json
```

基线变动本身不是失败，但系数或 `complete` 变了要能说清为什么（换模型 / 加节点 / 改布局 /
补全规则变化），否则说明 fixture 被无意替换。补全规则本身是工具的一部分：新增规则要连带把
受影响的模型系数变化写进提交说明。
