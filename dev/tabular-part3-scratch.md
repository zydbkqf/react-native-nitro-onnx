# part ③（ORT run scratch）离线估算：路线 (a) 最小工具链（§11.4）

## 一、为什么做这件事

§11.4 把批量内存预算拆成四部分，part ③（ORT 输入/输出张量 + run scratch）一直是「静态不可上界」：
运行期拿不到主图（ORT C API 1.28 无 `Session→Graph` 入口，core 只暴露边界张量 dtype/shape），
真机段间 RSS 残差又拆不出单项（两台机型 31 档里 21 档 ≤1MB、多为 0/负值）。

结论因此一直挂着：**三档 `BatchLimits` 的 row / element / result 上限只能占位**。

路线 (a) 是把这件事挪到打包期：模型图在仓库里是文件，不需要运行期接口。本工具直接读 `.onnx`，
用 onnx 自身做形状推断，再按拓扑序模拟张量存活取峰值 —— 得到的是**单次推理的激活峰值上界**
（BFC arena 会复用已释放块，真实占用不会更高；碎片与 arena 预留仍另算）。

## 二、工具

`dev/tabular-tools/scratch_estimate.py`，依赖 `onnx` + `numpy`：

```bash
python3 -m venv ~/.venvs/tabular-tools && ~/.venvs/tabular-tools/bin/pip install onnx numpy
~/.venvs/tabular-tools/bin/python dev/tabular-tools/scratch_estimate.py \
  --fixtures TestOnnx/android/app/src/main/assets/fixtures --rows 1000

# 只看几个模型、输出 markdown 表
... --rows 250000 --models wide64_reg,mc10 --table

# 留基线供日后 diff
... --rows 1000 --json dev/tabular-tools/part3-baseline.json
```

做法：按 `schema.json` 把输入形状钉成具体值（`"N"` → 行数，其余维度原样）→ `onnx.shape_inference` →
拓扑序上「先产出、后释放已耗尽消费者的输入」→ 每一步记活张量总和 → 取峰值。
`schema.output.name` 那个张量若推不出形状（`reg` 这类把输出写成符号维的图），按 schema 的
任务/宽度兜底，免得把 part ④ 的输出 tensor 漏在 part ③ 之外。

用 `rows=1000` 与 `rows=2000` 两次结果相减即得**每行系数**（绝大多数图对 batch 是线性的）。

## 三、语料结果（109 个 fixture，rows=1000）

| 模型 | 节点 | 峰值@1k | B/行 | 外推 250k |
|---|---|---|---|---|
| `wide64_reg` | 7 | 312.5 KB | 320 | **76.3 MB** |
| `ts_torch` | 12 | 500.0 KB | 512 | 122.1 MB |
| `knn_clf` / `knn_reg` | 24 / 11 | 3140.6 KB | **3216** | **766.8 MB** |
| `ts_attn` | 11 | 250.0 KB | 256 | 61.0 MB |
| `wide_multi` | 8 | 250.0 KB | 256 | 61.0 MB |
| `wide_reg` | 7 | 187.5 KB | 192 | 45.8 MB |
| `depth_attn` | 21 | 156.2 KB | 160 | 38.1 MB |
| `mc5` / `mc10` | 13 | 125.0 KB | 128 | 30.5 MB |
| `clf` / `clf_multi` / `reg_mlp` / `wide8_reg` | 7–16 | 62.5 KB | 64 | 15.3 MB |
| `ts_mlp` / `ts_lag` | 3 | 31.2 KB | 32 | 7.6 MB |
| `q_lr_int8` / `q_lr_fp16` | 7 / 4 | 15.6 KB | 16 | 3.8 MB |
| `onehot_i64` / `bd_half_in` | 4 | 23.4 KB | 24 | 5.7 MB |
| `static_batch4`（固定批 4） | 2 | 3.9 KB | 4 | 1.0 MB（按批固定，不外推） |

完整 109 个模型的 `peak_bytes` / `peak_node` 落在 `dev/tabular-tools/part3-baseline.json`。

## 四、与真机实测对账

`wide64_reg` 估 320 B/行 → 250k 行 = **76.3 MB**。真机侧同档（64 列 × 250k）唯一看得见的段间净增量是
**~78 MB**（§11.4 part③ 复核段：两台机型 31 档里只有这一档超 1MB）。两者差 2%，且方向、量级、斜率都对上。

这是 part ③ 第一次和真机残差对上号 —— 之前只能定性说「残差不可拆」，现在是「残差主要就是激活峰值，
静态可算、误差 2%」。注意这不等于把 RSS 完全解释清：段间 RSS 还含 allocator arena 保留与碎片，
所以工具给的是**下界意义上的激活上界**（真实占用 ≥ 激活峰值，arena 只会把已释放块留住）。

## 五、怎么用它定 part③ 系数（还缺什么）

单行预算方程（每行 N、每行元素 E、结果宽度 W）：

```
bytes(N) ≈ 4·E·N        (part① 输入 float32)
         + 8·W·N        (part④ 结果 double)
         + f·N          (part② 定长槽，estimateFixedFeatureBytes 已给)
         + c·N          (part③，本工具给 c)  + lumpSum(固定项 + 碎片 + arena)
```

本工具解决的是 `c` 与 `lumpSum` 里「激活」那一半。仍然缺两个外部输入，缺了就只能继续占位：

1. **每机型可用预算**（可用内存 − 稳态常驻 − 安全余量）。崩点只能当验收上界（LMK 阈值未独立标定），
   不能反推 —— 这是原有口径，本轮不改变。
2. **Mid 档机型基线**（4–8 GB 真机）。6 GB AVD 不进生产样本。

`c` 是**模型级**系数（同一个 schema 换个模型就变：表里 `clf` 64 B/行 vs `knn_clf` 3216 B/行，差 50 倍），
所以它进不了「只看 schema」的准入闸。要用它，得让模型包携带该系数（manifest 扩展字段，构建期由本工具写入），
准入时读 manifest。这是接口改动，尚未落地 —— 目前这一步产出的是一条**可复现的系数来源**，
不是运行时闸门。

## 六、顺手发现的两件事

- `knn_clf` / `knn_reg` 的 3216 B/行意味着 250k 行光激活就要 767 MB。KNN 在端侧大批量不现实，
  这个数字本该由准入拦下，现在只靠 part①/part④ 的占位上限（等价于不拦）。要不要给 KNN 这类
  「激活随 N×训练集规模」的模型单独设上限，需要另行决定。
- 固定批模型（`static_batch4`）的激活与外推行数无关，按 schema 的 K 计算即可；工具对这类图
  会把 batch 维钉成 schema 里的固定值，不受 `--rows` 影响。

## 七、占位上限现在到底拦不拦得住

三档 caps 现行值是 `maxBatchRows = 1,000,000`、`maxInputElementsTotal = 2^28`（268M 元素 = 1 GB 输入）、
`maxResultBytesTotal = 1 GB`。用上面的系数把「按占位上限能放进来」的配置算一遍（rows 取 row 上限与
element 上限的较小者，part① 按 float32、part③ 按本工具的 B/行）：

| 模型 | F | 放进来的行数 | part① | part③ | 合计 |
|---|---|---|---|---|---|
| `clf` | 4 | 1,000,000 | 15 MB | 61 MB | 76 MB |
| `wide8_reg` | 8 | 1,000,000 | 31 MB | 61 MB | 92 MB |
| `mc10` | 4 | 1,000,000 | 15 MB | 122 MB | 137 MB |
| `ts_attn` | 2 | 1,000,000 | 31 MB | 244 MB | 275 MB |
| `wide_reg` | 32 | 1,000,000 | 122 MB | 183 MB | 305 MB |
| `wide64_reg` | 64 | 1,000,000 | 244 MB | 305 MB | 549 MB |
| `knn_clf` / `knn_reg` | 4 | 1,000,000 | 15 MB | **3067 MB** | **3082 MB** |
| `svc` | 4 | 1,000,000 | 15 MB | 8 MB | 23 MB |

结论很直接：**占位上限不是「保守」而是「等于不拦」**。`knn_*` 在 row 上限处光激活就要 3.0 GB，
低档机（3.96 GB 总内存）必崩；`wide64_reg` 549 MB 在高档机还行、低档机要压着走。也就是说
现行 caps 挡不住已知必崩的配置，这与「fail-closed 兜底」的初衷相反 —— 不是定值定高了，而是
part③ 这一半此前根本不在闸门里。

这也是「让模型包携带 `c`」的理由：同一套 caps 下不同模型的真实开销差 50 倍以上，只看 schema
的闸门无法同时做到「不误拒 `svc`」与「拦住 `knn`」。

## 八、维护

fixture 集新增/替换模型后：

```bash
~/.venvs/tabular-tools/bin/python dev/tabular-tools/scratch_estimate.py \
  --fixtures TestOnnx/android/app/src/main/assets/fixtures --rows 1000 \
  --json dev/tabular-tools/part3-baseline.json
git diff dev/tabular-tools/part3-baseline.json   # 看峰值/系数是否变了
```

基线变动本身不是失败，但**峰值涨了要能说清为什么**（换模型 / 加节点 / 改布局），否则说明 fixture 被无意替换。
