# react-native-nitro-onnx Tabular — P0 Design v0.6（第五轮评审修订版）

状态：方向定稿，骨架未开工。v0.6 收口 M1 前契约缺口：连续特征公共基类（transform/missing 统一承载）、分组策略合入特征类型、transform 唯一执行顺序、yoy/mom 公式与候选约束、排序表补 prefix、批次校验 envelope 模型、聚合缺失 P0 只 skip、会话状态机、WindowSpec 参数合法性、原始解析收口、materialize 与 schema 缓存语义。v0.5 修订了 share 分母公式、历史按目标行过滤、特征级排序、slope 单位与恢复规则、周期对齐判别、缺失层级、类别缺失策略、依赖错误拆分、JS 安全整数、聚合缺失、usesFutureRows 一致性、schemaSource 改名与输出 labels 严格校验。已拍板结论见 §0。具体算子数值口径与真机指标在 spike 阶段补。

关联仓库：`react-native-nitro-onnx`（推理侧，本包落在此仓库）、`react-native-nitro-xlsx`（表格 IO 侧，只做数据源与结果回写，不感知模型）。

## 0. 已拍板结论

1. **方向**：端侧「xlsx 报表数据 → 语义化特征（含窗口派生）→ ONNX 推理 → 结果回写 xlsx」的表格预测链路；首发覆盖 Classification、Regression，Time Series Forecasting 为 P2 独立子任务。
2. **窗口派生纳入首发（P0）**：同比、环比、移动平均、方差/标准差、累计、趋势斜率等窗口算子在 P0 范围内。
3. **派生计算放 C++**：特征工程（原始列解析、单行派生、窗口统计、编码/变换）全部在原生 C++ 侧完成；JS wrapper 只做入参校验、默认值填充、错误码归一化。
4. **复用 core runtime**：不另起 ORT 实例；Session / Tensor / ModelMetadata / EP 选择复用 `packages/core` 的 C++ 接口。
5. **训练期统计量随模型携带**：均值/方差、类别词表、分箱边界、裁剪阈值来自训练期，随模型包下发；端侧不现算训练统计量。
6. **两层契约**：语义特征层与模型绑定层分离。FeatureEngine 产出「特征名 → 值」语义特征表；InputBinding / OutputBinding 再按 schema 与 ONNX metadata 映射到实际模型输入输出。
7. **历史上下文：显式历史输入模式**：P0 不做跨调用有状态流式；`predict(rows, { history })` 由调用方显式传入历史行，只返回 `rows` 的结果。
8. **模型包是契约唯一事实来源**：schema、词表、绑定、calendar policy 随模型包下发；JS 只传模型包路径与运行配置。
9. **batch 维度（v0.6 拍板，本轮收口）**：静态 batch `>1` 拒绝；静态 batch `=1` 逐行兼容已落地（加载期配对静态输出 `1`，运行期校验行数 `== fixedBatch`），静态 batch=1 的 ORT 行为已在 iOS 模拟器 + Android 真机对拍（static_reg / static_clf，单行通过、两行拒绝）；多输入 batch 维统一检查，动静混斥。
10. **非有限数值默认拒绝**：原始输入、中间计算、Tensor 构造三层出现 NaN/Infinity 均前置拒绝。
11. **Schema 只指定来源，不支持内容覆盖（v0.5 拍板，v0.6 收口）**：不提供 schema 内容覆盖能力；`schemaSource` 可指定 schema **文件路径**或直接给 **ArrayBuffer 字节**（`path` / `bytes` 互斥，二选一），Native 按原始字节校验 hash。两种来源汇入同一条已验证副本汇编路径，bytes 不绕过校验。真正的 schema 改写仍需另一套可信 revision/hash 授权机制，留后续。
12. **P0 输入限定二维 `[N, F]`**：一个 `columns` 项对应一个标量特征位置；one-hot/embedding 展开在 ONNX 图内完成，绑定层不猜测展开。
13. **连续特征公共基类（v0.6 拍板）**：所有连续算子共享 `name / source / transform? / missing? / 分组属性`；`transform` 与 `MissingSpec` 不再由各联合分支各自维护。执行顺序唯一：source parse → 算子计算 → MissingSpec 填充 → transform → transform 产出的 missing 再由同一 MissingSpec 填充一次（不重复循环填充）。
14. **分组缺失语义（v0.6 拍板）**：`missingGroupPolicy: missing` 时**当前目标特征**产生 missing；**不得**把所有缺失 group key 合并进同一个虚拟分组（避免跨记录污染）。
15. **聚合缺失（v0.6 拍板）**：share 分母聚合与 period（yoy/mom）参考聚合均支持 `skip`（缺失参与者剔除）与 `propagate`（任一参与者缺失则该组聚合 missing），覆盖 `sum/mean/max/min`；`propagate` 污染不触发 `missingPeriod` 拒绝（§6.6）。period 段 `aggregateMissing` 缺省 `skip`。
16. **批次校验 envelope（v0.6 拍板）**：输入与特征计算阶段的逐行校验失败走统一 `BATCH_VALIDATION_FAILED` envelope，`cause` 复用顶层错误码集合；模型加载错误、模型输出错误不走该 envelope。
17. **周期匹配候选只取过去（v0.6 拍板）**：P0 `nearest` 仅允许匹配目标时间**之前**的记录；双向最近匹配需显式 `usesFutureRows`。
18. **materialize 是性能提示，不可关闭安全物化（v0.6 拍板）**：`ModelPath.materialize` 仅作偏好；平台要求物化才能访问 ORT 时，Native 必须自动物化，不能由调用方关闭可访问性或 TOCTOU 防护。
19. **模型族定位：特征层族无关通用，绑定层首发收口族内通用（v0.6 拍板）**：FeatureEngine 算子/派生/编码层 schema 驱动、不随模型族改变；模型绑定/执行层首发收口到已实测的 GBDT 树模型族与小 MLP/线性头，族内做通用（列名映射、词表、transform 常量、绑定列序、标签由族内配置描述），模型权重由下游提供、SDK 不内置模型。全通用（任意第三方 ONNX 表格模型 + 下游配完整 schema）的四条硬缺口（算子覆盖不可控、输入形态契约窄、输出形态契约窄、通用 schema 注入链未建）未闭合，作为路线 A 预留 P2，不在首发范围。

## 1. 定位与原则

Tabular 是面向 React Native 端侧的结构化数据预测能力包，不是通用表格训练框架，也不内置表格数据集。

设计原则：

1. JS 只使用高层会话对象，不直接操作 Session 或 Tensor（对齐 text/vision 约定）。
2. 原始行解析、特征派生、类别编码、张量构造、推理、输出解析全部在 Native 完成。
3. 特征以业务语义为准：对外不暴露裸「连续数值」，每个特征带名称、来源列、派生算子、单位、变换方式。
4. 模型契约以模型包内 schema 与 ONNX Session metadata 交叉核对为准；两者不一致时加载期报错。
5. 可选能力不能成为基础用户的强制依赖；模型缺失、算子未编译、词表缺失等状态显式区分。
6. 非法输入显式拒绝：缺列、类型不符、缺时间排序键、窗口不足、除零等，在调用原生推理前 reject。
7. Native 对象明确资源所有权、并发与 unload 语义：同一对象单飞，一次只允许一个 load/predict/unload。
8. 本包不写 xlsx；读表、写表由 xlsx 包承担，边界见 §10。

## 2. P0 范围

### 2.1 包含

- 任务：Tabular Classification（二分类/多分类）、Tabular Regression。
- 输入：一批行记录（`Array<Record<列名, 单元格值>>`），历史行通过 `history` 显式传入。
- 特征族：原始连续/类别/时间/布尔列；单行派生；窗口派生（含分组、周期对齐、累计）。
- 模型家族：GBDT 导出 ONNX（TreeEnsemble）；小 MLP / 线性头（core ops）。
- 输出：分类 → 标签 + 各类概率；回归 → 预测数值。

### 2.2 不包含（移至后续阶段）

- Time Series Forecasting（滑窗序列、多步 horizon）：P2，独立契约（§16.4，设计已冻结）。
- 有状态流式增量预测（跨调用保存窗口状态）：P2；chunk 编排 / 桥接 / TS API 链路已接入（§16.2），JS 侧分块 `processChunk` 与 native pull 式 `runStream` 两条路径，Android 真机与 iOS 模拟器对拍均已通过。
- 静态 batch>1 分批调度：后续兼容。静态 batch=1 逐行推理已落地（加载期配对静态输出 `1`，运行期行数 guard），静态 batch=1 的 ORT 行为已在 iOS 模拟器 + Android 真机对拍（static_reg / static_clf，单行通过、两行拒绝）。
- 高维/序列输入（one-hot 展开、embedding 向量作为独立输入）：由 ONNX 图内部完成，绑定层不扩展。
- Schema 内容覆盖 / 可信授权改写：后续（路线 A，见 §3.0 硬缺口；首发族内配置不开放结构性改写）。
- TabTransformer / FT-Transformer / TabNet：P1 备选评估。
- 表格预训练 / 零样本迁移、schema 自动对齐、跨数据集泛化：不在范围。
- 模型训练、特征选择、超参搜索：训练侧离线完成。
- 图表绘制、条件格式编辑：属 xlsx 包能力。

### 2.3 明确排除的模型形态

| 形态 | 排除理由 |
|---|---|
| TabPFN / TabICL / TabDPT 等表格基础模型 | 参数 27M–63M 量级，推理依赖整批训练上下文，端侧不可行。 |
| ARIMA / Prophet 等统计时序模型 | 不产出 ONNX，不走本包链路。 |
| H2O / Spark MLlib / libsvm 转换器 | 转换链路或算子在端侧无收益。 |

## 3. 模型选型与导出契约

### 3.0 通用边界与族定位（v0.6 拍板）

**两层解耦**：语义特征层与模型绑定层分离（§4.1），两层的通用性分开评估。

| 层 | 通用性 | 现状 |
|---|---|---|
| 特征工程层（行 → 语义特征矩阵） | **族无关通用**：算子 DAG、transform、窗口、分组、周期、词表编码均由 schema 驱动，不绑定具体模型 | 已落地 |
| 模型绑定/执行层（矩阵 → 模型张量 → 输出解析） | **族内通用**：首发收口已实测族；族内差异由族内配置描述，结构性契约按族封死 | 见 §3.1 |

**首发形态**：

- 支持族：GBDT 树模型族（XGBoost / LightGBM / CatBoost / RF / HistGB / ExtraTrees）+ 小 MLP / 线性头，均已两端实跑对拍；
- 模型权重由下游训练并提供，SDK 不内置、不携带模型；模型文件可外置下载，不随包分发；
- 族内配置开放：列名映射、类别词表、transform 训练期常量、绑定列序、标签映射；结构性字段（算子允许集、张量绑定形态、输出形态）按族固定，下游不局部改写；
- 接入新模型族需 SDK 适配发版（补导出契约、算子白名单、绑定/输出校验与真机基线），不由下游配 schema 直接跑通。

**全通用路线 A（任意第三方 ONNX 表格模型 + 下游配完整 schema）未闭合的硬缺口**：

| 缺口 | 现状 | 说明 |
|---|---|---|
| 算子覆盖不可控 | 实测仅树算子（ML 域）+ 基础 core ops（Gemm/Relu/Sigmoid/Softmax） | 下游模型带注意力、嵌入查找、序列归一化等未裁剪算子时端侧加载/Run 失败；加载期只能白名单拒收，无法穷举保证任意算子可跑 |
| 输入形态契约窄 | 仅二维 `[N,F]` 标量特征位置（§8.1.1） | embedding 向量、one-hot 展开、序列/高维输入、异构多输入不在绑定层 |
| 输出形态契约窄 | 仅分类概率 / 回归值（§8.2） | 多任务输出、排序打分、序列/稀疏输出不支持 |
| 通用 schema 注入链未建 | 现状 schema 随模型包、字节 hash 绑定（§5.2） | 运行时 schema 注入、canonical JSON、模型-schema 配对校验、不可控分发下的背书钩子均未做；属路线 A 专属工作量 |

深度族（TabTransformer / FT-Transformer / TabNet）体积、算力、算子与 p99 见 §3.2；最小注意力通路已取三端真机基线（§3.2.1 / §16.4 表），但维度极小、非完整规模模型，仍不作为通用假设。路线 A 待上述缺口与深度族完整规模可行性有数据后再评估，预留 P2。

### 3.1 P0 可用模型

| 模型家族 | 离线导出路径 | ONNX 算子 | 端侧判断 | 典型场景 |
|---|---|---|---|---|
| GBDT（XGBoost / LightGBM / CatBoost） | onnxmltools 转换器；CatBoost 自带导出；支持 classifier / regressor | `TreeEnsembleRegressor` / `TreeEnsembleClassifier`（ML 3 域） | ORT 1.28.2 原生支持 ML 域树算子；体积小、CPU 友好，工业基线首选 | 风控二分类、信用评分、销量/价格回归、流失预测 |
| 小 MLP / 线性头 | PyTorch `torch.onnx.export`，训练期完成编码与变换 | `Gemm / Relu / Sigmoid / Softmax` 等 core ops | 算子最基础，端侧零风险；延迟最低 | 嵌入交叉、迁移融合、端侧轻量打分 |

两类家族不共用固定张量布局：GBDT 导出后可能是单个 `float` 矩阵、多个独立输入，或类别已编码进数值列。实际形态由 InputBinding 描述（§8.1），运行时用 metadata 核对。

### 3.2 P1 备选（需真机评估）

| 模型 | 说明 | 风险点 |
|---|---|---|
| TabTransformer / FT-Transformer | 类别嵌入 + 注意力，类别多/迁移场景更强 | 嵌入表与注意力带来体积、算力开销；需真机测 p99 |
| TabNet | 带可解释特征掩码，分类/回归/多任务 | 决策步堆叠在端侧偏重；INT8 量化收益有限 |

#### 3.2.1 深度族最小 spike 端侧实测（2026-12-30，§15.1.1 基线）

> 最小通路可行性验证，不代表完整规模深度模型。fixture `depth_attn`：连续 `[N,3]` + 类别编码标量 `[N,1]` → Cast(int64) → Gather 静态嵌入表 `[V=3,D=4]` → 类别/连续双 token 拼接 `[N,2,D]` → 单头自注意力（Q/K/V MatMul、Q·Kᵀ/√D、Softmax、attn·V、残差 Add）→ Reshape → FFN(MatMul+Relu) → 概率 `[N,2]`。onnx 1.9KB，8 行二分类，种子 42。

- **算子命中（端侧 ORT 1.28.2 CPU 实证）**：Gather、Transpose、Softmax、MatMul、Concat、Unsqueeze、Cast、Reshape、Relu、Add、Mul 加载与推理无裁剪失败，三端对拍全 OK；`LayerNormalization`、`OneHot` 由后续探针 fixture `op_ln` / `op_onehot` 三端实证通过（见 §16.4 算子探针小节）。
- **绑定层缺口（本轮收口①，②仍挂账）**：
  1. 类别 int 索引输入（已收口）：输入 binding 边界白名单放开 `int32` / `int64` 纯整数索引（输出边界仍维持 float/half/int8/uint8）。FeatureMatrix 仍解析为 double，binder 在编码前做精确整数 + 范围校验：int32 查 `[-2^31, 2^31-1]`，int64 限 double 安全整数区间 `|x| ≤ 2^53-1`，越界 / 非整数 / NaN 抛 `FEATURE_INVALID`；超安全区间的完整 int64 仍待专用整数 / 字符串传输通道（§8.1.4）。类别 id 可直传整数索引张量，图内 `Cast(int64)` 变为可选而非必须。
  2. 特征层 one-hot / 嵌入向量宽槽展开：现有 schema 一个 column 对应一个标量槽位，多维向量展开在图内；宽槽展开契约未建模，边界与路线 A 归属见 §8.1.1。
- **体积口径**：嵌入表静态体积 = `V·D·4B`，随词表规模 / 嵌入维线性增长；本 spike 维度极小（D=4/H=16），权重与激活内存不代表工业规模深度模型。
- **延迟 / 内存基线**：见 §16.4 端侧实跑表后新增的深度族 / 树时序小节；spike 为单批 8 行短样本，p99 不代表量产长尾。

### 3.3 接入前的通路验证（spike，先于包骨架）

1. 在 core 现有 ORT 1.28.2 上分别加载 `TreeEnsembleClassifier`、`TreeEnsembleRegressor`，确认 Android arm64 与 iOS 均能 Run，ML 域算子未被端侧 runtime 裁剪。**不能只依据 ORT 上游支持列表判定可用。**
2. 加载小 MLP 导出件，确认 core ops 链路与现有 vision/text 一致。
3. 记录每个输入/输出名、dtype、shape、动态维度、类别轴，核对绑定映射规则。
4. **两层解耦验证（v0.5 补充）**：同一份语义特征定义，分别用「XGBoost 单输入 `[N,F]`」和「小 MLP 多输入 `[N,F]`」两种 InputBinding 跑通，确认 FeatureEngine 不随模型家族改变。
5. 量化边界：P0 只承诺 FP32；INT8/FP16 待真机验证后开放。

## 4. 端到端架构

### 4.1 数据流（两层契约）

```text
xlsx 包                          tabular 包（C++ 为主）                     ONNX Runtime
─────────────                    ──────────────────────────────             ────────────
openWorkbook(path/buffer)
  sheet.toJSON(keys)
        │  Array<Record<col, cell>>（rows + 可选 history）
        ▼
  ┌─ 语义特征层 FeatureEngine ─────────────────────────────────────┐
  │ 1. Schema 对齐：列名/类型/缺失/非有限/特征 DAG 校验             │
  │ 2. 原始列解析（金额/数量/类别/时间/布尔）                       │
  │ 3. 派生算子：单行 + 分组窗口（C++，按特征各自规则排序）          │
  │ 4. 类别编码（查词表/缺失 id）、有序变换管线                     │
  │ 5. 产出语义特征表：featureName → 数值 / 类别 id                  │
  └───────────────────────────────────────────────────────────────┘
        │ 语义特征表（不假设张量布局）
        ▼
  ┌─ 模型绑定层 Binding ──────────────────────────────────────────┐
  │ 6. InputBinding：按 columns 组装 [N,F] 输入（含白名单 dtype 转换）│
  └───────────────────────────────────────────────────────────────┘
        │ 各模型输入 Tensor
        ▼
  ┌─ 7. Session::run（core 封装，多输入 batch 统一检查） ──────────▶ 模型推理
  │ 8. OutputBinding：解析 + 输出 shape/dtype/范围/labels 校验
  │ 9. 标签由 schema labels 映射，不读 ONNX classifier label 输出
  ▼
TabularResult（判别联合类型，按输入行序返回）
        │
        ▼
xlsx 包 getOrAddWorksheet / writeNumber / writeString / getBuffer
```

### 4.2 目录规划

```text
packages/tabular/
├── src/
│   ├── index.ts                # 唯一公开入口：校验、默认值、错误码归一化
│   ├── specs/
│   │   └── OnnxTabular.nitro.ts # Nitro Spec（§9）
│   └── internal/
│       ├── config.ts
│       ├── schema.ts
│       └── errors.ts
├── cpp/
│   ├── objects/
│   │   └── TabularSessionObject.{hpp,cpp}   # Nitro 接口、状态机、生命周期、析构
│   ├── engine/
│   │   ├── SchemaMatcher.{hpp,cpp}          # 列名/类型/缺失对齐、schema 核对
│   │   ├── SchemaParser.{hpp,cpp}           # schema.json 解析、DAG/一致性/输出校验
│   │   ├── FeatureEngine.{hpp,cpp}          # 语义特征：派生 + 编码 + 变换管线
│   │   ├── WindowEngine.{hpp,cpp}          # 合并 history、特征级排序、分组、窗口切片
│   │   ├── VocabLookup.{hpp,cpp}            # 类别词表 / unknownId / missingId
│   │   ├── PackageLoader.{hpp,cpp}         # 模型包解析、manifest/hash/路径安全、物化缓存
│   │   ├── InputBinder.{hpp,cpp}            # 语义特征表 → 各模型 [N,F] 输入
│   │   ├── OutputBinder.{hpp,cpp}          # 模型输出校验 → 类型化结果
│   │   ├── TabularSession.{hpp,cpp}        # run 封装、metadata 核对
│   │   └── errors.{hpp,cpp}
│   └── tests/
├── docs/
├── android/  ios/
├── nitro.json
└── package.json
```

### 4.3 职责分层

| 层 | 职责 |
|---|---|
| Native Object（Nitro 层） | Nitro 接口、参数二次校验、Promise 生命周期、状态机、Engine 所有权、安全析构 |
| FeatureEngine（语义层） | Schema 对齐、特征派生、窗口/分组统计、编码、有序变换；产出与模型家族无关的语义特征表 |
| Binding（绑定层） | InputBinding 组装输入与白名单转换；OutputBinding 解析与输出校验；只做映射，不含特征算法 |
| JS wrapper | 入参校验、默认值填充、错误码归一化；不做派生计算 |

## 5. 模型包与 Schema 契约

### 5.1 模型包是唯一事实来源

```text
model-package/
├── model.onnx
├── schema.json
├── manifest.json          # revision/hash、opset、导出框架、导出时间、精度、资产清单、usesFutureRows
└── vocab/
    ├── region.json
    └── channel.json
```

- `schema.json` 与 ONNX metadata 交叉核对；不一致加载期拒绝。
- 词表路径由 schema 内声明，相对模型包根目录解析；不由 JS 单独传 `vocabPath`。
- 词表文件格式：`{"values": ["region_a", "region_b"]}`，数组下标即类别 id（0..n-1）；词表文件只允许 `values` 字段（其余字段加载期拒绝，不静默忽略），条目上限 65536；`unknownId` / `missingId` 由 schema 特征显式配置，不写入词表文件，且二者必须不同。

### 5.2 Schema 来源与 hash 校验（v0.5 修订）

- **只指定 schema 来源，不支持内容覆盖**：`schemaSource: { path }` 传 schema **文件路径**，或 `schemaSource: { bytes }` 直接传 schema **ArrayBuffer 字节**（二者互斥，二选一）；Native 取原始字节与 `schemaSha256`、`schemaRevision` 校验；校验通过后复制进会话独占缓存（§5.4）。
- 由于 hash 必须匹配，该路径下的 schema 与模型包内 schema 是**字节一致的副本**，不能改写内容；字段命名 `schemaSource`（不再叫 `schemaOverride`），避免 API 语义误导。
- **禁止**对 JS 侧已解析对象 `JSON.stringify` 后算 hash：属性顺序、空白、Unicode 转义、数字格式都会造成字节差异。
- 真正允许用户修改 schema，需要另一套可信 revision/hash 授权机制，留后续版本；canonical JSON 规范化哈希（方案 B）同样留后续。

### 5.3 模型包目录解析与资源形态

模型包是目录而非单文件。解析层先统一得到一个**可访问的本地根目录**，再加载包内文件：

| `base` | 解析规则 |
|---|---|
| `absolute` | Native 可访问目录，直接作为根目录 |
| `bundle`（iOS） | 不支持目录访问时整体 materialize 到可写临时目录再取根目录 |
| `asset`（Android） | **不假设 asset 天然对应可供 ORT 直接打开的文件系统目录**；需要时 materialize 到缓存目录再取根目录 |
| `resource` | 按平台映射规则解析；映射不到可访问目录时 materialize |

**`materialize` 语义（v0.6 拍板）**：

- `ModelPath.materialize` 只是**性能提示偏好**，不是安全开关。平台要求物化后才能被 ORT/Native 访问时，**Native 必须自动物化**，调用方传 `materialize: false` 不能关闭可访问性或 §5.4 的 TOCTOU 防护。
- `absolute` 一般无需物化；是否物化由 Native 按当前平台可访问性决定，不依赖调用方声明。
- 物化缓存目录由 Native 会话独占管理，会话结束 / unload 时清理；调用方不指定缓存路径，也不直接读缓存内文件。

**M1 落地口径**：core Session 从 model **bytes** 构造，ORT 不要求文件系统路径，因此 bundle / asset / resource 这些包内只读源直接读入字节快照（快照即已校验副本，不再 reopen 源文件），不落盘。`absolute` 是可写外部目录（存在 TOCTOU 面）：每个资产先惰性写入会话独占的 `MaterializedDir` 不可变副本（`.tmp-` 侧文件 + 原子 rename），再读快照字节校验、构造会话。`MaterializedDir` 由 `LoadedModelSession` 以类型擦除句柄持有，`unload()` 即递归删除整棵暂存目录，不等进程退出。后续若有原生消费者需要真实路径（如外置数据 / 词表 ifstream），复用该会话目录取副本路径。

### 5.4 路径安全与 TOCTOU

`PackageLoader` 对每个资产路径做 canonical 检查，不只过滤 `../`：

1. 规范化相对路径；拒绝绝对路径、空路径、非法组件。
2. 解析符号链接后确认最终路径仍在模型包根目录内；不允许符号链接的平台资源目录直接拒绝符号链接。
3. **避免 TOCTOU**：资产先物化到会话独占的不可变缓存目录，hash 校验通过后再由 ORT 从该目录加载；校验完成后文件不被替换。
4. **schema 已验证副本**：外部 `schemaSource` 经 hash / revision 校验通过后，把校验过的 schema 字节复制进会话独占缓存目录；后续解析与绑定读取统一使用该副本，不在校验与解析之间重新打开外部原始文件。
5. 缺失 → `ASSET_MISSING`；hash 不匹配 → `ASSET_HASH_MISMATCH`；路径越界/逃逸 → `ASSET_PATH_ESCAPE`。

### 5.5 原始列语义类型

| 语义类型 | 例子 | 处理约定 |
|---|---|---|
| 金额 | 销售额、成本、客单价 | 携带币种/单位；负金额按分母策略处理 |
| 数量 | 件数、笔数、库存 | 非负校验（契约可放宽） |
| 单价/比率 | 单价、毛利率、转化率 | 比率区间按契约约定 |
| 类别 | 地区、渠道、品类、客户等级 | 端侧查词表得 id；词表随模型包 |
| 日期/时间 | 下单日期、账期、月份 | 转时间戳；时间算子排序键 |
| 布尔/标记 | 是否违约、是否复购 | 0/1 映射 |

**原始值解析规则（v0.6 收口，P0）**：

- **不做设备 locale 推断**：数值字符串按 schema 声明的固定解析格式处理；不符合格式 → `SCHEMA_TYPE_MISMATCH`，不猜测千分位/小数点习惯。`"1,234.56"`（千分位点小数）与 `"1.234,56"`（欧式）是否允许，由显式解析格式声明，未声明即拒绝。
- `null` → missing；**空字符串与纯空白字符串** → 等同 missing（不按 0 处理）。
- `boolean` **不参与数值运算**：连续特征收到 boolean → `SCHEMA_TYPE_MISMATCH`；布尔标记需经显式编码映射到 0/1 或类别 id。
- **xlsx 日期序列值**（Excel serial date）→ calendar 时间的转换在 xlsx 包 / 明确适配层完成；日期系统（1900 / 1904）起点与 1900 闰年兼容由适配层判定，tabular 不猜测来源与口径（§5.6 配置边界）。
- **formula 单元格**：tabular 不计算公式、不重新求值，也不读取公式文本。适配层归一化二选一：有缓存值 → 按缓存值类型传入；无缓存值 → 传 `null`（missing，走该特征的 missing 策略），或在进入 `predict` 前显式拒绝。公式串（`=…`）不得作为 string 透传到数值 / 类别特征。

### 5.6 Calendar policy（统一时间规范）

时间解析与周期计算全部按 schema calendar 执行，**不得回退设备本地时区或区域设置**。

| 字段 | 含义 |
|---|---|
| `timezone` | IANA 时区 id（`Area/City`，如 `America/Los_Angeles`；拒绝缩写与固定偏移）；DST 规则由端侧 provider 按一致规则集解析 |
| `dateFormat` | 非 ISO 日期串的格式；ISO `YYYY-MM-DD` 优先按 ISO 规则解析。最小模板方言已冻结（§5.6），解析器未接入 |
| `timestampUnit` | `second` / `millisecond` |
| `weekStartsOn` | `monday` / `sunday` |
| `fiscalYearStartMonth` | 财年起始月（1–12）；**只影响显式依赖财年的算子**（如财年 cumsum），不改普通 `yoy` 日历年口径 |
| `leapDayPolicy` | `previous_day`（2/29→2/28，已定默认）或 `omit`（视为缺同期） |
| `ambiguousTimePolicy` | DST 回拨时间重复：`reject`（P0 默认） |
| `nonexistentTimePolicy` | DST 前瞻时间不存在：`reject`（P0 默认） |

P0 对歧义/不存在时间一律拒绝，不做自动推断；除 `leapDayPolicy` 已定 `previous_day` 外，其余默认值在对应算子切片落地前定值。

**时间输入语义（P1 贯通）**：

| 输入形式 | 语义 | 时区是否参与 |
|---|---|---|
| `YYYY-MM-DD`（长度 10 的纯日期串） | civil 日历日期 | 不参与，直填 local date |
| epoch 数字（`timestampUnit` 指定秒/毫秒） | 绝对时间点 | 先转配置时区，再取 local date |
| ISO datetime 带 offset（`Z` 或 `±HH:mm`） | 绝对时间点 | 转配置时区取 local date |
| ISO datetime 无 offset | 配置时区下的 wall-clock 时间 | 保留墙钟 civil date，不做 instant 换算 |

所有日历运算（排序、窗口、周期对齐、cumsum 重置、`time_component`）一律使用 local civil date。epoch 时间戳本身不存在 DST 歧义；DST 歧义/不存在判定只作用于无 offset 的本地 datetime，本切片固定 `reject`。端侧两端必须使用一致版本的 IANA 规则集，不直连系统 API 的默认行为。

**本地时间反向解析契约（#112，中立层 + 内置 tzdb 已落地，两端同源）**

provider 同时提供 `epoch → localCivil` 单向换算与本地时间候选解析接口，用于判定无 offset 本地 datetime 是否歧义/不存在。接口形态在中立层冻结并接入；规则集由内置 TZif 解析器读取编译期嵌入的固定版本 IANA tzdb 子集（快照 `2026f`，当前含 `America/New_York`、`Europe/London`），host 与两端 leaf 同一份字节、不读系统目录：

```cpp
enum class LocalTimeResolution { Unique, Ambiguous, Nonexistent };

struct LocalTimeCandidates {
  LocalTimeResolution resolution;
  int64_t epochSeconds[2];
  uint8_t count;  // Unique=1, Ambiguous=2, Nonexistent=0
};

// 实例方法：provider 已按配置 IANA id 绑定 zone，方法不再带 timeZone 参数。
LocalTimeCandidates resolveLocalTime(const CivilDateTime& local) const;
```

- **Unique**：`count=1`，唯一候选，接受。**Ambiguous**：`count=2`（DST 回拨，同一墙钟对应两个 epoch），上层按 `ambiguousTimePolicy` 处理。**Nonexistent**：`count=0`（DST 跳时，墙钟落在被跳过区间），上层按 `nonexistentTimePolicy` 处理。
- provider 只负责准确报告候选与分类，**不执行** `reject`/`earlier`/`later` 策略；策略属于上层 CalendarSpec。不能只返回单一 offset，否则会丢掉回拨时的歧义信息。
- **错误分类必须分开**：timezone id 无效 / 未解析 / tzdb 不可用，与 ambiguous/nonexistent 是不同错误，不能伪装成普通日期解析失败。
- DST 策略只作用于无 offset 本地 datetime；带 offset datetime 直接算 epoch 再转目标 zone，epoch timestamp 本身不存在歧义。
- Apple/Android leaf 都转调中立层 `makeTzdbProvider(ianaId)`，不再走系统日历/JNI `TimeZone`；两端共用同一嵌入规则集。子集外的 IANA id 在包加载期装配 provider 时抛 `TIMEZONE_UNSUPPORTED`，不静默兜底 UTC；该错误与 ambiguous/nonexistent 的 `INVALID_TIME` 分开（见 §9.4、§16）。
- **TZif 解析器为受限子集，不是通用 parser**：POSIX footer 支持字母 std/dst 缩写、`h[:mm]` offset、缺省夏令=标准+1h、`Mm.w.d` 转换规则（南北半球均适用）。`Jn`/年日规则、秒级 offset、任何无法识别的 footer token 在解析期 fail closed（返回空规则集），绝不沿用最后一条显式 offset 推算未来日期。反向解析把 footer 规则展开为目标年份前后各一年的具体 transition 区间逐段校验，不把单一估算 offset 套到整个未来区间。
- **无 footer（TZif v1）的未来语义**：不含周期性 footer 的 blob 没有未来 DST 规则，最后一条显式 transition 之后沿用其 offset 作为固定 offset 延伸，不得读作未来 DST 保证；内置 zone 均为 v2/v3 带 footer，此路径不由内置数据集触达。naive civil 日期仅接受 1900..2200 年份（统一解析入口校验，覆盖 footer 年份展开与 epoch 运算的溢出防御）；raw epoch 时间戳路径不受该年份范围约束。标定参考 epoch 由 `scripts/gen_tz_calibration.py` 对拍系统 `zoneinfo` 生成，测试录入值以此为准。

**非 ISO `dateFormat` 模板方言（#113，中立层已落地；host 单测覆盖）**

第一版定义自有最小模板方言，**不做 strftime 兼容层**：两端 strftime 的扩展与行为不一致，不能作为跨 iOS/Android 的模型包契约。

| Token | 含义 | 示例 |
|---|---|---|
| `YYYY` | 四位年份 | `2026` |
| `MM` | 两位月份 | `04` |
| `DD` | 两位日期 | `09` |
| `HH` | 两位小时，24 小时制 | `13` |
| `mm` | 两位分钟 | `05` |
| `ss` | 两位秒 | `08` |
| `SSS` | 三位毫秒 | `123` |

1. **严格匹配**：不自动补零、不容忍宽松分隔符、不忽略尾部字符。
2. **字段唯一**：同一模板不得重复出现 `YYYY`/`MM`/`DD` 等 token。
3. **日期完整性**：日期模板必须含 `YYYY`、`MM`、`DD`；datetime 模板可再含时间字段。
4. **时间字段整组出现**：`HH`/`mm`/`ss` 按完整组合出现；`SSS` 只能跟随完整时间字段。
5. **不含 offset / timezone**：模板不定义 offset 或时区；时区仍由 `CalendarSpec.timezone` 决定。
6. **非法日期拒绝**：如 `31/02/2026` 不归一化到下月。
7. **ISO 优先**：ISO 输入走 ISO parser，非 ISO 串才用 `dateFormat`；模板不改变 ISO datetime 的 offset 语义。
8. `dateFormat` 是**输入字符串格式**，不是输出格式，也不影响 epoch timestamp 的解析。
9. 日期-only 模板不带 offset；datetime 模板可在尾部带 `Z` 或 `±HH:mm[:ss]`，该尾缀作为绝对时刻经 `CalendarSpec.timezone` 换算为本地日期；模板自身不定义 offset 字段，date-only 模板出现 offset 尾缀即拒绝。

**统一解析入口（已落地）**

```
ParsedDateTime parseDateInput(input, spec, provider)
  ├─ YYYY-MM-DD / ISO datetime → ISO parser
  ├─ 非 ISO 字符串             → dateFormat parser
  └─ 数值 timestamp            → timestampUnit → epoch

ParsedDateTime
  ├─ CivilDate      纯日期
  ├─ EpochInstant   绝对时间点
  └─ LocalDateTime   provider 反向解析
```

`time_component`、排序、duration、period alignment、cumsum reset 都消费同一解析结果，不各自处理字符串。模板合法性在 schema 加载期校验；`dateFormat: "ISO"` 走内置 ISO parser，其他值按方言编译。

**#112/#113 推进节奏**

- **P0**：冻结 provider 结果契约与错误分类；冻结模板 token 与严格匹配语义。**已完成**。
- **P1**：实现统一 `parseDateInput`；注入 fake provider，覆盖唯一 / 双候选 / 零候选三种结果，host 单测验证 `reject` 与错误码，不依赖系统 tzdata；模板编译/严格匹配/非法日期 host 闭环。**已完成**。
- **P2**：接入固定版本 IANA tzdb 子集（内置 TZif 解析器 + 编译期嵌入快照 `2026f`），跑真实 DST 集成（春季 nonexistent、秋季 ambiguous、epoch 转当地日期；host 对拍 Python `zoneinfo`）；iOS 模拟器 + Android 真机一致性验收已通过。不通过扩大 host 系统依赖绕过。

**配置边界**：

- 上表字段是 schema calendar 的**可配置项**，随模型包下发；默认值由 schema/包固定，**缺省不读设备**。
- **可配置 ≠ 跟设备**：不静默回退设备本地时区或 locale。设备本地时区最多作为调用方显式传入的运行时入参覆盖，且 manifest 标注该包时区敏感；`weekStartsOn`/日历季度/财年口径始终固定，不随设备地区变化。
- **日期系统归适配层**：xlsx 1900/1904 序列值起点、1900 闰年兼容在 xlsx 包 / 明确适配层处理（§5.5），tabular 只消费已转好的日期或行，不在 calendar policy 重复配置。
- **落地节奏**：时间输入按四类分流（见下「时间输入语义」）；`timestampUnit` 贯通解析（默认毫秒）。时区转换经独立的 `ITimezoneProvider` adapter 注入：host/headless 在未配置 calendar 时用 UTC 默认；端侧按 schema 配置的 IANA id 由中立层 `makeTzdbProvider` 从嵌入 tzdb 子集构造 provider，子集外 id 加载期抛 `TIMEZONE_UNSUPPORTED`，不读设备默认时区、不走系统日历/JNI。歧义/不存在时间本切片固定 `reject`，不做自动推断。

> **已定口径（time_component 落地）**：`week` 采用 **ISO 8601 周**（周一始，含本年第一个周四的周为 W1，1–53，跨年周归 ISO 所属年）；`quarter` 为**日历季度**（1–3 月 Q1 … 10–12 Q4），财年季度只留给显式财年算子；`days_since` 为 **civil 公历日期序数差**（非时间戳/86400，规避 DST 23/25 小时），以 `baseDate` 为基准。
>
> **已定口径（M2-C 拍板）**：`same_calendar_position` 同位日在目标周期不存在时，**对齐到该周期最后一天**（不视为缺同期）；闰日 `2/29` 匹配按 `leapDayPolicy = previous_day`（顺延到 `2/28`）。`weekStartsOn`/`fiscalYearStartMonth` 已在 schema 加载期校验，周/财年周期键按配置计算；DST 歧义与不存在时间本切片固定 `reject`。时间输入按 §5.6 四类分流，绝对时间点经配置时区 provider 取 local civil，不回退设备时区。

### 5.7 `timeColumn` 条件必选规则

| 场景 | `timeColumn` 要求 |
|---|---|
| 不使用时间相关算子 | 可省略 |
| 使用 `yoy / mom / duration 窗口 / 周期 cumsum` 等时间排序算子 | **必须声明**，加载期校验缺失即拒绝 |
| 纯 `rows` 窗口 | 可不依赖时间；`history`/`rows` 先后由传入顺序决定（§6.4.2） |

### 5.8 变换管线（有序）

`log1p / clip / standard / minmax` 拆成有序 `transform` 数组，**执行顺序必须与训练时完全一致**。

| 变换 | 参数 | 边界规则 |
|---|---|---|
| `log1p` | 无 | `x <= -1` 按 `onInvalid: reject | missing` 处理，不只靠 clip 兜底 |
| `clip` | `min`, `max` | 边界来自训练期 |
| `standard` | `mean`, `std`（训练期） | `std == 0` 加载期拒绝 |
| `minmax` | `min`, `max`（训练期） | `max == min` 加载期拒绝 |

加载期拒绝：`standard.std=0`、`minmax.max=min`、`clip.min>max`、变换引用缺失来源列。

**归属与执行顺序（v0.6 拍板）**：

- `transform` 是连续特征公共属性，所有连续算子（`raw / ratio / difference / share / unit_price / time_component / yoy / mom / rolling_* / trend_slope / cumsum`）均可挂载同一有序管线，不再只对 `raw / ratio` 开放。
- 单条特征的唯一处理顺序：

```text
source parse（原始列解析/类型校验）
    ↓
operator calculation（算子计算，产出数值或 missing）
    ↓
MissingSpec 填充（算子级 missing → 特征级填充）
    ↓
transform（按数组顺序依次执行）
    ↓
transform 自身产出的 missing（如 log1p.onInvalid: missing）→ 同一 MissingSpec 再填充一次
    ↓
InputBinding（最终仍 missing → 绑定前拒绝）
```

- MissingSpec 只对 transform 产出的 missing **再填充一轮**，不对填充结果反复迭代；填充后仍为 missing 则进入绑定前拒绝。
- transform 的输入在进入管线前已完成算子级缺失处理；`log1p` 等对定义域敏感的变换，其 `onInvalid: missing` 结果由上一步规则统一兜底，不靠顺序隐式决定。

### 5.9 缺失值层级与策略（v0.5 修订）

缺失处理分两层，**算子级决定是否产生 missing，特征级决定 missing 后如何填充**：

1. **算子级策略**：`insufficient`（窗口不足）、`missingPeriod`（缺同期）、分组缺失等决定该特征是否产生 missing。
2. **特征级 `MissingSpec`**：产生 missing 后按 `fixed` / `mean(trainingMean)` 填充。
3. **最终仍为 missing**：InputBinder 拒绝（`FEATURE_INVALID` / 绑定前校验），**不得自行填零**。

`MissingSpec` 适用于所有算子结果，包括 `yoy/mom`、窗口不足、缺失分组结果；`mean` 必须使用训练期均值，**禁止批次内重算**。

- **`missingPeriod` / `insufficient: reject` / `missingGroupPolicy: reject` 属于算子级拒绝**：命中即整批拒绝，**不得**被后续 `MissingSpec` 回填成填充值；只有算子级策略为 `missing`（产生 missing）时，才进入特征级 MissingSpec 填充。
- 类型层面所有可能产出数值 missing 的连续算子分支都携带 `missing?: MissingSpec`（§9.1），与本规则一致。

| 缺失来源 | 说明 | 策略位置 |
|---|---|---|
| 原始单元格缺失（连续） | 空值 / null | 特征级 `MissingSpec` |
| 类别原始缺失 | 类别列空值 | 类别 `missingId`（与未命中分开） |
| 类别词表未命中 | 取值不在词表 | `unknownId` |
| 窗口历史不足 | 无足够历史样本 | 算子级 `insufficient` |
| 派生无效 | 除零、负分母命中、非法数值 | 算子级边界策略 |
| 日期不可解析 | 无法按 calendar 解析 | 前置校验拒绝 |

### 5.10 特征依赖 DAG（#60 冻结口径）

**引用语法：显式区分 `column` 与 `feature`**

- 每个特征的依赖用 `inputs: [{ "kind": "column" | "feature", "name": "..." }]` 表达，不使用裸字符串引用：
  - `column`：引用原始输入行中的列（外部输入）。
  - `feature`：引用另一个已定义特征的计算结果（DAG 节点）。
  - `name` 在各自命名空间内解析；两种引用不做隐式优先级、字符串前缀或"是否存在 feature"式推断。即使原始列与派生特征同名，也不会产生歧义。
- 兼容旧语法：M2-A 已交付的 `source: [string]` 只允许原始列名，语义保持不变；新 DAG 节点使用 `inputs`。`source` 与 `inputs` 不允许在同一特征同时出现；旧版裸字符串不会被自动解释成 `feature` 引用。

**节点与边**

- 每个 feature 定义是一个 DAG 节点；`kind: "feature"` 产生一条从被引用节点到当前节点的有向边；`kind: "column"` 是外部输入，不属于 DAG 节点，不参与拓扑排序。
- 允许前向引用：JSON 声明顺序不必等于执行顺序。
- 执行顺序由加载期拓扑排序决定，不依赖声明顺序；存在多个合法拓扑顺序时，以原始声明顺序作为稳定 tie-breaker，保证同一份 Schema 每次加载的执行顺序确定。

**加载期校验**

| 检查项 | 规则 | 错误 |
|---|---|---|
| Feature name | 全局唯一（continuous / categorical 跨类型也不得重名） | `CONFIG_INVALID` |
| Column reference | `name` 非空；原始列全集由各 `column`/`source` 引用汇集。此层不做"JS 行必然提供该列"的强校验，运行期缺失走 MissingSpec；列引用是开放世界输入键，加载期不做跨列存在性核对，不单独成错误码（分组/排序键缺失按对应算子 policy 处理） | — |
| Feature reference | 必须指向一个已声明的 feature | `CONFIG_INVALID`（悬空引用） |
| Self reference | 特征引用自身，拒绝 | `FEATURE_DEPENDENCY_CYCLE` |
| Duplicate input | 同一依赖节点重复出现，默认拒绝 | `CONFIG_INVALID` |
| Cycle | 存在环时拒绝，错误信息带环路径，如 `net_debt -> debt_ratio -> risk_score -> net_debt` | `FEATURE_DEPENDENCY_CYCLE` |
| Unreferenced feature | 被其他 feature 引用、但未被任何 InputBinding 直接消费的中间节点允许存在；既不被绑定、也不被任何 feature 引用的孤立节点拒绝（加载期） | 孤立节点 `CONFIG_INVALID` |
| 依赖形态边界 | 单行→单行允许；跨类型引用（连续引用类别编码结果）、窗口→窗口等不支持形态拒绝 | `FEATURE_DEPENDENCY_UNSUPPORTED`（不谎报为循环依赖） |

**算法**

- Kahn 算法负责拓扑排序；排序完成后节点数小于 feature 总数即判定存在环。
- 再对剩余节点跑一次 DFS（三色标记）提取具体环路径，写入错误信息。排序与错误定位职责分离。

**分层边界（保持不变）**

```text
Raw Input Row  →  Feature DAG  →  FeatureMatrix  →  InputBinding  →  ONNX Tensor
```

- FeatureEngine 按拓扑顺序执行 DAG；InputBinder 只从 FeatureMatrix 按 feature name 取值，不知道 DAG 的存在。
- InputBinding.columns 绑定最终 FeatureMatrix 的 feature name，不直接绑定原始列；原始列名不写回 FeatureMatrix。两个命名空间可以重名，但输出特征名必须唯一。

**#60 交付拆分**

1. **Schema 引用语法**：冻结 `column` / `feature` 两种显式引用类型与新旧语法互斥的迁移规则。
2. **DAG 编译器**：解析引用、建立依赖图、拓扑排序、环路径定位。
3. **执行器接入**：FeatureEngine 按拓扑顺序执行，Binder 保持原有职责。

**已决口径（本切片落地）**

- 直通算子复用现有 `raw`，不新增 `identity`：`raw` 恰好一个依赖，特征名与依赖名一致（不做别名层），新语法下依赖为 `kind: "column"`。
- 原始列不做 schema 顶层显式声明，列全集由各 `column`/旧 `source` 引用汇集。

## 6. 派生算子规范（C++ 侧）

### 6.1 通用分组属性

窗口算子、`cumsum`、`yoy/mom`、`share` 共用同一分组属性 `GroupingSpec`（§9.1）：`groupBy?: string[]` + `missingGroupPolicy: "reject" | "missing"`。

| 配置 | 语义 |
|---|---|
| `groupBy` 省略或空数组 | 全表作为一个序列；空数组与省略等价，不视为缺列 |
| `groupBy` 非空 | 每个分组独立排序、独立计算窗口/累计/同期匹配 |
| 分组键缺失 + `missingGroupPolicy: reject` | 整批拒绝（算子级，不进 MissingSpec 回填） |
| 分组键缺失 + `missingGroupPolicy: missing` | **当前目标特征**对该行产出 missing（再按 MissingSpec 填充）；**不得**把所有缺失键合并进同一个虚拟分组，避免跨记录污染 |

- `match.grouping.groupBy`（yoy/mom 同期匹配分组）遵循同一空数组语义：省略/空数组表示全表范围匹配。
- `missingGroupPolicy` 是分组算子的必填策略字段；不允许只声明 `groupBy` 而缺失策略（加载期 `CONFIG_INVALID`）。

### 6.2 单行算子

| 算子 | 含义 | source 顺序 / 计算 | 边界处理 |
|---|---|---|---|
| `raw` | 原始值 | 直接取用；M1 仅单 `source`，且特征 `name` 必须等于 `source` 列（无别名层） | 类型不符拒绝；多 source / 改名别名 → `CONFIG_INVALID` |
| `ratio` | 两列比率 | `source: [numerator, denominator]`，`a / b` | 分母策略 §6.5 |
| `difference` | 与基准差值 | `[left, right]`，`a − b` | 基准缺失按缺失策略 |
| `share` | 分组占比 | 见 §6.3 | 分母公式见 §6.3 |
| `unit_price` | 单价 | `source: [amount, quantity]`，`金额 / 数量` | 数量为 0 按分母策略 |
| `time_component` | 时间分量 | `component` 取值见下；`days_since` 需基准日期 | 非时间列拒绝 |

`time_component.component`：`year | month | quarter | week | weekday | day_of_month | day_of_year | days_since`；`week` 为 ISO 8601 周、`quarter` 为日历季度、`days_since` 为 civil 公历日期序数差（口径见 §5.6，已确认）。

### 6.3 `share` 分母公式与范围（v0.5 修订）

```yaml
- op: share
  source: ["销售额"]
  grouping:                        # GroupingSpec；省略/空 groupBy = 全表占比（§6.1）
    groupBy: ["日期", "地区"]
    missingGroupPolicy: missing
  denominatorAggregate: sum        # sum | mean | max | min（原 aggregate 改名）
  scope: batch                    # batch | prefix | history_and_self
  aggregateMissing: skip           # skip | propagate（§6.6）
```

**计算公式**：

```text
share_i = x_i / Agg_{j ∈ G_i}(x_j)
```

- `source`（`x_i`）是当前行**分子**；`denominatorAggregate` 对 scope 参与者的 `source` 值聚合，作为**分母**。
- `groupBy` 省略或空数组时 `G_i` 为全表参与者，用于表达全表占比；与其他分组算子空数组语义一致（§6.1）。
- 当前行是否参与分母，完全由 `scope` 决定（§6.3.1）；`denominatorAggregate: mean` 时分母为组内均值，`x_i / mean(G_i)` 是合法定义，但**不称为业务意义上的「占比 / percentage」**，导出文档与命名应区分「均值比」与「份额」。
- `scope=batch` 下当前行**一定参与分母**。
- 分母聚合参与者为空、全部缺失或非有限：按 §6.6 聚合缺失规则与 §5.9 层级处理。

#### 6.3.1 scope 参与者

| `scope` | 聚合参与者 |
|---|---|
| `batch` | 当前 `rows` 中同组的所有行（含同批次其他行，当前行必参与） |
| `prefix` | `history` + `rows` 中排序位置不晚于当前行的同组记录；同时间戳记录是否参与由稳定排序次序决定 |
| `history_and_self` | 全部 `history` + 当前行；**不含 `rows` 中其他记录**；history 满足当前行时间约束（§6.4.3） |

- **训练侧与推理侧必须使用相同 scope**；模型包 manifest 标注 scope。
- `batch` 模式可能引入同批未来行，属训练-推理一致性风险；由导出工具在 manifest 声明 `usesFutureRows: true`（§12.2 一致性检查）。

### 6.4 窗口公共契约

#### 6.4.1 窗口形态

```ts
type InsufficientPolicy = "missing" | "reject";

type WindowSpec =
  | {
      kind: "rows";
      size: number;                 // 窗口最多记录数
      includeCurrent: boolean;
      minPeriods: number;          // 最少有效数值样本数
      insufficient: InsufficientPolicy;
    }
  | {
      kind: "duration";
      value: number;
      unit: "day" | "week" | "month" | "year";
      direction: "trailing";       // P0 仅 trailing
      closed: "right" | "left" | "both";  // 默认 both，可按特征配置
      includeCurrent: boolean;
      minPeriods: number;
      insufficient: InsufficientPolicy;
    };
```

- `size`：窗口最多记录数；`minPeriods`：最少有效数值样本数。null/missing **占据记录位置但不计入有效样本数**。
- `closed` 只负责**时间区间边界**开闭；`includeCurrent` 只负责**是否排除当前记录本身**。即使当前记录时间戳与其他记录相同，也只排除当前记录，不排除其他同时间戳记录。两者独立：`closed: left` 下当前时间点本不在区间内时，`includeCurrent: true` 仍可把当前记录单独加入参与者，不改变其他记录的时间边界。`closed` 默认 `both`（闭区间，两端都含），允许按特征显式配 `right` / `left` / `both`。
- `duration` 锚点：以当前记录的 calendar 时间为准，按 calendar 做月/年运算（日历月/年），**不按固定秒数换算**。

**加载期参数合法性（v0.6 补充，违反 → `WINDOW_SPEC_INVALID`）**：

- `rows.size`：正整数；`minPeriods`：正整数，且 `minPeriods ≤ size`。
- `duration.value`：有限正数；`unit` 为合法 `CalendarUnit`。
- `varianceMode: sample` 要求至少两个有效样本（仅 1 个有效样本按 `insufficient` 处理）。
- `trend_slope` 至少需要两个有效且横轴不同的样本；横轴全部相同按 `insufficient` 处理，不产生 NaN 再到下游报错。

#### 6.4.2 特征级排序（v0.5 修订）

排序规则定义到**特征级**，不是模型级：

| 特征类型 | 排序规则 |
|---|---|
| 纯 `rows` 窗口 | `history` 原始顺序拼接 `rows` 原始顺序，不依赖 `timeColumn` |
| 时间相关窗口 / 周期特征 | `timeColumn → sortBy（次级列）→ 输入序号` |
| `share.scope = prefix` | 按其声明的时间排序规则（有 `timeColumn` 走 `timeColumn → sortBy → 输入序号`）；无时间列时按 `history` 原始顺序 + `rows` 原始顺序，必要时再按 `sortBy` 稳定排序 |
| 单行算子 | 无需排序 |

- 同一特征只使用其自身定义的排序规则；不同特征可采用不同内部顺序。
- 所有特征的最终结果统一回填到**原始 `rows` 顺序**（§9.3）。
- `sortBy` 次级列必须在 schema 声明；未声明时以输入序号作为 tie-breaker，排序稳定。

#### 6.4.3 历史按目标行过滤（v0.5 修订）

- **窗口历史计算**：每条目标记录只使用时间不晚于自身的历史记录；是否允许同时间戳由稳定排序及当前算子规则决定。
- **`history_and_self` 同时间戳语义**：包含所有满足「时间不晚于目标行」的 history；同时间戳 history 是否可用，由该特征的 `sortBy` 与稳定输入序号决定。**不得**在没有明确 tie-break 规则时，仅因某条 history 与目标行时间戳相同就任意纳入或排除。
- **`prefix` 与 `history_and_self` 区别**：`prefix` 可纳入 `rows` 中排序位置不晚于当前行的记录；`history_and_self` 只纳入 `history` 与当前行，**不含** `rows` 的其他记录。
- **不做整组「history 不晚于最早 rows」的全局拒绝**：历史在算子计算时按目标行逐条过滤可用历史，允许同一批次中 history B 对较晚的 rows B 合法、对较早的 rows A 不可用。
- 若未来保留更严格的全局历史约束，必须在文档标注为**有意的保守限制**，而非窗口算法的必然要求。
- `history` 重复 rowKey 校验见 §6.7。

#### 6.4.4 窗口算子清单

| 算子 | 含义 | 口径要点 |
|---|---|---|
| `rolling_mean` | 窗口均值 | 窗口公共契约 §6.4.1 |
| `rolling_std` / `rolling_variance` | 窗口波动 | 方差口径 `varianceMode`，std 由同一口径开方；数值稳定算法 §11.2 |
| `rolling_min` / `rolling_max` | 窗口极值 | 同上 |
| `cumsum` | 分组累计 | 见 §6.8 |
| `trend_slope` | 窗口趋势斜率 | 见下 |

`varianceMode: population | sample`：`population` 除以 `n`；`sample` 除以 `n − 1`；`sample` 模式有效样本数为 1 时按 `insufficient` 处理。

`trend_slope` 横轴：

| `slopeAxis` | 口径 |
|---|---|
| `index` | 窗口记录序号；missing 数值仍占据 index 位置 |
| `time` | 横轴按 `timeUnit` 取日历差（见下）；`timeUnit: day | week | month | year`，`slopeAxis: time` 时必填；同时间戳样本按稳定次序处理 |

`slopeAxis: time` 的横轴距离按日历口径（v0.6 定值，避免固定天数折算受月长/闰年/DST 影响）：

| `timeUnit` | 横轴距离 |
|---|---|
| `day` | calendar date 的整数日差 |
| `week` | calendar date 差 / 7 |
| `month` | 日历月份序号差（`year*12 + month`） |
| `year` | 日历年份差 |

- 有效样本的时间值全部相同 → 斜率无定义，按 `insufficient` 策略处理，不产生 NaN 再到下游报错。
- 横轴取日历差，不按固定秒数 / 86400 折算，不受 DST 23/25 小时影响。

### 6.5 分母与负数策略

含除法算子（`ratio / share / unit_price / yoy / mom`）各自声明：

```yaml
denominator:
  zero: reject | missing      # 分母为 0
  negative: allow | reject     # 分母为负（负收入/负利润/冲销）
```

命中策略后按 `missing` 填充或整批拒绝；负分母 `allow` 时允许负比率/负增速。

### 6.6 聚合缺失与非有限

聚合算子（`sum / mean / max / min`，含 share 分母、周期匹配聚合）参与者中的缺失值：

- **`aggregateMissing: skip`**：missing 参与者剔除，不参与聚合。
- **`aggregateMissing: propagate`**：任一参与者缺失，则该组（该 scope 槽位）聚合结果 missing，覆盖 `sum/mean/max/min`。share 分母聚合覆盖 `batch/prefix/history_and_self`；period（yoy/mom）参考聚合同样支持。
- 有效样本数为 0 → 产生 missing（按特征级 MissingSpec 填充，最终仍 missing 则绑定前拒绝）。
- 聚合结果非有限 → `NON_FINITE_VALUE`。
- **period 与 `missingPeriod` 的交互**：`missingPeriod` 只处理「上一周期无任何匹配记录」（`reject` 整批拒绝 / `missing` 留 missing）；候选有匹配记录但参考聚合不可用（`skip` 下全缺、或 `propagate` 污染）→ 结果留 missing，**不触发** `missingPeriod` 的 `reject`。period 段 `aggregateMissing` 缺省 `skip`，旧 schema 不带该字段仍合法。

### 6.7 历史上下文与重复校验

`predict(rows, { history })`：

- `history` 先于 `rows`；按 §6.4.3 逐目标行过滤可用历史；结果只对 `rows` 按原始顺序返回。
- **重复 rowKey 校验**（配置 `rowKey` 时）：

| 范围 | 策略 |
|---|---|
| `history` 内部重复 rowKey | 拒绝 `DUPLICATE_ROW_KEY` |
| `history` ↔ `rows` 重复 rowKey | 拒绝 `DUPLICATE_ROW_KEY` |
| `rows` 内部重复 rowKey | 允许（待预测行不一定代表历史重复） |
| 未配置 `rowKey` | 不去重，完全保留输入记录 |

- 同时间戳允许（多条记录合法）。
- `history` 为空时退化为批次内窗口；训练依赖跨批次历史时不传 history 会有特征偏差，README 显式警示。
- 不保存跨调用状态；有状态流式留 P2。

### 6.8 `cumsum` 口径与恢复规则

```yaml
- op: cumsum
  source: ["销售额"]
  grouping:
    groupBy: ["地区"]
    missingGroupPolicy: missing
  reset:
    period: none | day | week | month | quarter | year | fiscal_year
  includeCurrent: true
  missingBehavior: skip_continue   # skip_continue | propagate_missing
```

- `reset.period`：累计重置周期；`none` 不重置，`fiscal_year` 按 `fiscalYearStartMonth`。
- `missingBehavior`：
  - `skip_continue`（P0 默认）：missing 不参与累计，后续累计继续输出；
  - `propagate_missing`：**缺失行**输出 missing，但累计状态不受影响；下一条有效记录恢复输出累计值。即「当前行缺失传播」，**不是**对后续序列永久传播。永久传播需另设明确语义。
- `groupBy` 为空时全表累计；分组键缺失按 §6.1 策略。

### 6.9 周期对齐（yoy / mom）

```yaml
- op: mom                          # yoy / mom
  source: ["销售额"]
  period: month                   # yoy 限定 year；mom 限定 month
  alignment:
    alignment: calendar_period    # calendar_period | same_calendar_position | nearest
    nearestWithin: { value: 7, unit: day }   # 仅 nearest 时
  match:
    grouping:
      groupBy: ["地区"]
      missingGroupPolicy: missing
    aggregate: sum               # sum | mean | max | min
    onMultiple: aggregate         # aggregate | reject
  missingPeriod: missing
  aggregateMissing: skip          # skip | propagate（§6.6，缺省 skip）
  denominator: { zero: reject, negative: allow }
```

- **period 限制（P0）**：`yoy` 仅 `period: year`，`mom` 仅 `period: month`；其他周期组合留通用 `period_change` 算子（后续）。

**计算公式（v0.6 明确）**：

```text
growth = (current − reference) / reference
```

- `current`：当前行 `source` 值；`reference`：匹配到的同期候选经 `match.aggregate` 聚合后的值。
- `denominator` 的 `zero / negative` 策略作用于 **`reference`**（分母）；`reference` 为 0/负按 §6.5 处理。
- `reference` 缺失：无任何匹配记录 → 走 `missingPeriod`；有匹配记录但聚合后不可用（`skip` 全缺 / `propagate` 污染）→ 留 missing，不触发 `missingPeriod` 拒绝；`current` 缺失 → 按特征级 MissingSpec 处理。
- 注意是 `(current − reference) / reference`（增速/变化率），**不是** `current / reference`（比值）；两者差一个 1，训练与推理口径必须一致。

**候选定义（v0.6 补充）**：

| `alignment` | 候选区间 |
|---|---|
| `calendar_period` | 上一个完整同类型周期：`yoy` 取上一日历年、`mom` 取上一日历月内的全部同组记录 |
| `same_calendar_position` | 周期内同位匹配：按月内日序 / 年内日序；同位日在目标周期不存在时对齐到该周期最后一天（§5.6），无容差 |
| `nearest` | 在 `nearestWithin` 容差内按 calendar 时间差取最近记录；**P0 仅允许目标时间之前（含同时间戳，按稳定次序）的候选**；候选晚于当前行不纳入。双向最近匹配需显式 `usesFutureRows`（§12.2） |

- **重复候选**：同一分组同一周期多条候选时，按 `match.aggregate` 聚合；`onMultiple: reject` 时多候选拒绝。`nearest` 下出现两个距离相同的候选，同样按 `onMultiple` 处理（拒绝或聚合），不只依赖排序取首条。
- `match.grouping.groupBy` 省略/空数组表示全表范围匹配（§6.1）。
- 缺同期按 `missingPeriod`；闰日 `2/29` 按 `previous_day` 顺延到 `2/28`，月末对齐到周期最后一天（§5.6）。

### 6.10 算子落地顺序

P0 先实现：`raw / ratio / difference / share / unit_price / time_component`（单行）+ `yoy / mom / rolling_mean / rolling_std / cumsum / trend_slope`（窗口）。`rolling_min / rolling_max / rolling_variance` 紧随其后；其余按反馈补。

## 7. Native 架构要点

### 7.1 会话与对象

- 工厂 `createSession()` 创建 `TabularSession`；对象可先创建，`load()` 完成后才可 predict。
- 一个 `TabularSession` 绑定一个模型包；多模型需多对象。
- Session 封装 core `NativeSession`；metadata 读取走 core 接口，不暴露 ORT 句柄。

### 7.2 两层特征与绑定

- **语义特征层**：FeatureEngine 产出扁平 `FeatureMatrix`（row-major `[N,F]` double，NaN 表示缺失），与模型家族、张量布局无关。矩阵槽位按特征名索引；原始 source 单元格从 JS 行读取、不作为输出槽写回。
- **输入绑定层**：InputBinder 按 `inputs[].columns` 取值组装 `[N,F]` 输入；每个 column 命名一个语义特征（矩阵槽位），不绑定原始 source 列。加载期校验特征名全局唯一、每个输出特征都被某个 binding 消费，且每个 column 都对应一个已声明特征。
- **输出绑定层**：OutputBinder 按 `output` 解析并做 shape/dtype/范围/labels 校验；标签映射在 C++ 侧完成。

### 7.3 复用 core 的能力

| core 能力 | 复用方式 |
|---|---|
| Environment | 进程级，懒加载，不显式销毁 |
| Session | 路径/内存加载、同步 run、metadata |
| Tensor | move-only、零拷贝输入、owned 输出 |
| ModelMetadata | 输入/输出名、dtype、shape、动态维度、类别轴 |
| EP | CPU 默认；CoreML / NNAPI / XNNPACK 等按 core 注册路径，非 CPU provider 真机验收后开放 |

## 8. 模型输入 / 输出绑定契约

### 8.1 InputBinding（schema 驱动的多输入，P0 二维 `[N,F]`）

```yaml
inputs:
  - name: "input"
    dtype: "float32"
    shape: ["N", 12]
    columns: [revenue, quantity, gross_margin, region_encoded]
    cast: { kind: "safe_widen" }
```

#### 8.1.1 形状与列映射

- P0 输入限定二维 `[N, F]`；`columns.length` 必须与 `F` 完全一致。
- **一个 `columns` 项对应一个标量特征位置**；one-hot 展开、embedding 向量等多元素展开在 ONNX 图内部完成，InputBinder 不猜测一个语义特征如何展开成多维。column 名是语义特征名（矩阵槽位），不是特征的原始 source 列。
- 高维/序列输入（`[N, 2, 6]` 等）不在 P0 绑定范围。
- **宽槽展开契约（one-hot / embedding 向量）**：P0 边界张量仍是标量槽位；类别 id 经 vocab 查表后作为整数索引标量进图（int32/int64 输入校验见 §3.2.1），Gather / OneHot / 嵌入拼接等多维展开全部留在图内。schema 层不声明"一个语义特征 → 多维向量槽位"的展开映射，`columns` 仍按标量槽位逐一列出。把宽槽（向量槽位分组、向量维度声明、绑定层物化多维向量）纳入 schema 建模属路线 A 输入形态缺口（§3.0），不在首发绑定层扩展；当前深度族 spike 的嵌入表查表即在图内完成（§3.2.1）。

#### 8.1.2 dtype 转换白名单

默认拒绝隐式有损转换；`cast` 为枚举，仅以下白名单允许：

| 转换 | P0 策略 |
|---|---|
| `int32 → float32` | 允许，检查精确表示范围（按 float32 可精确表示整数集合，不只查最大值） |
| `int32 → int64` | 允许（`safe_widen`） |
| `float64 → float32` | 允许显式声明，检查有限值与溢出（`precisionLoss: allow`） |
| `int64 → int32` | 默认拒绝 |
| `float → int` | 拒绝（取整策略不开放） |

```ts
type CastSpec =
  | { kind: "safe_widen" }
  | { kind: "float64_to_float32"; precisionLoss: "allow" };
```

未在白名单内或未声明的 dtype 不符 → `DTYPE_CAST_REJECTED`。

#### 8.1.3 Batch 维度检查（多输入统一）

- P0 限定 `batchAxis = 0`；接受动态轴 `-1` 或静态 extent `K ∈ [1, 64]`（按 K 行分块，见 §16.4.8）；其余静态 extent（`0`、小于 `-1`、`>64`）加载期拒绝 → `STATIC_BATCH_UNSUPPORTED`。静态 K 必须与输出批轴相等，运行期校验实际行数 / 窗数是 `K` 的整数倍；静态 batch=1 的 ORT 行为已在 iOS 模拟器 + Android 真机对拍（static_reg / static_clf 单行与多行分块），K=4 已在 Android 双机对拍（static_batch4）。
- **加载期对所有 InputBinding 一起检查**：不允许一个输入动态 batch、另一个静态 batch。
- 运行时所有输入实际 batch 大小必须相同。
- 输出 batch 轴必须与已解析的输入 batch 契约一致：动态输入配动态输出（`-1`）；不一致 → `MODEL_CONTRACT_MISMATCH`。
- 非批次维度（输入 feature 宽度、输出类别/值宽度）必须是固定 metadata extent 并与声明匹配；动态 `-1` 宽轴跳过检查在 M1 不允许。

#### 8.1.4 JS → Native 整数精度（v0.5 补充）

- `CellValue` 的 `number` 是 IEEE-754 double；整数语义输入必须是安全整数（`|x| ≤ Number.MAX_SAFE_INTEGER`），超出拒绝。
- 未来完整 int64 输入应另设字符串或专用整数传输形式，不假设 JS number 承载全部 int64。
- 类别 id、索引等整数在进入 Native 前同样做安全整数校验。

### 8.2 OutputBinding（判别联合）

#### 8.2.1 分类输出

```yaml
output:
  task: classification
  name: "probabilities"
  dtype: "float32"
  kind: probabilities            # probabilities | logits
  activation: identity
  classAxis: 1
  labels: ["否", "是"]
  positiveClassIndex: 1
```

**输出形态 × activation 组合（加载期校验）：**

| 输出形态 | 允许组合 |
|---|---|
| 二分类 `[N, 1]` | `sigmoid`（logits）；概率 `identity` |
| 二分类 `[N, 2]` | `softmax`；**禁止 `sigmoid` 分列后当互补概率** |
| 多分类 `[N, C]` | `softmax` |
| 回归 `[N, 1]` | 不适用 activation（见下） |

**kind × activation 校验：**

| kind | activation | 处理 |
|---|---|---|
| `probabilities` | `identity` | 接受 |
| `probabilities` | `softmax` / `sigmoid` | 拒绝 `CONFIG_INVALID` |
| `logits` | `softmax` | 多分类 / 二分类两列，C++ 侧 softmax |
| `logits` | `sigmoid` | 二分类单列，C++ 侧 sigmoid |
| `logits` | `identity` | 拒绝 `CONFIG_INVALID` |

**labels 严格校验（SchemaParser 加载期，v0.5 补充）：**

| 形态 | 校验规则 |
|---|---|
| 单列二分类 `[N,1]` | `labels.length === 2`；`positiveClassIndex` 必填且 ∈ {0, 1} |
| 两列二分类 `[N,2]` | `labels.length === 2`；**不允许** `positiveClassIndex` |
| 多分类 `[N,C]` | `labels.length === C`；**不允许** `positiveClassIndex` |
| 通用 | `labels` 必须唯一，不同 class index 不得映射到相同标签 |

- 单列概率 `positiveClassIndex` 表示 `P(labels[positiveClassIndex])`，另一类由 `1 − p` 派生。
- **标签由 schema labels 映射**，不读 ONNX classifier label 输出。

#### 8.2.2 回归输出

```yaml
output:
  task: regression
  name: "value"
  dtype: "float32"
  kind: regression
  activation: identity
```

回归分支不携带 `labels / classAxis / positiveClassIndex / kind: probabilities|logits`。

#### 8.2.3 输出 shape 与元素校验

- 输出 batch 维与输入 batch 一致；分类类别维与 `labels` 数量一致（单列二分类为例外）；其他维度符合 schema。
- 拒绝意外 rank 变化或额外维度；运行时检查输出 Tensor 实际元素数量，不只信 metadata。
- 维度边界在解析内核自洽：两个维度必须非负、批次维大于零；回归与单列二分类宽度必须为 1，多分类宽度至少 2；元素总数（rows × classes）先做乘法溢出检查再做任何 `row*classes` 寻址。负维度、零宽列、宽度不符或溢出均按 `MODEL_CONTRACT_MISMATCH` 拒绝，不依赖调用方替内核保证边界。
- **未绑定输出可以存在**：TreeEnsemble 导出件可能同时输出 label 与 probabilities；schema 只声明使用哪个输出，不要求模型仅有一个输出。
- 输出运行时校验：概率有限且 `[0,1]`；多分类概率和在容差内接近 1（允许偏差 `1e-2`，即 1%；不为 1 不静默归一化）；回归值有限。越界 → `OUT_OF_RANGE_OUTPUT`；rank/元素不符 → `MODEL_CONTRACT_MISMATCH`。
- **实现位置**：解析内核在纯逻辑 TU `cpp/engine/output_reader`（不依赖 core `Tensor`/ORT，host 测试可链）；`binder` 仅校验 dtype 后取数据/shape 转调内核。

### 8.3 与 metadata 交叉核对

加载期核对：输入名/dtype/静态维度/batch 类型、输出名/dtype/classAxis、类别数与 labels 长度；任一不符 → `MODEL_CONTRACT_MISMATCH`。

## 9. Nitro 契约草案

### 9.1 Schema 类型分层（判别联合）

```ts
import type { HybridObject } from "react-native-nitro-modules";

export type TabularTask = "classification" | "regression";
export type CellValue = string | number | boolean | null;
export type TabularBatch = Record<string, CellValue[]>;

export interface ModelPath {
  path: string;
  base: "resource" | "bundle" | "asset" | "absolute";
  // 性能提示偏好；平台要求物化才能被 ORT 访问时 Native 必须自动物化，
  // 调用方不能用 false 关闭可访问性或 TOCTOU 防护（§5.3 / §5.4）。
  materialize?: boolean;
}

// ── 窗口 / 分组 / 匹配 ────────────────────────────────────────────

export type InsufficientPolicy = "missing" | "reject";
export type CalendarUnit = "day" | "week" | "month" | "year";

export type WindowSpec =
  | { kind: "rows"; size: number; includeCurrent: boolean; minPeriods: number; insufficient: InsufficientPolicy }
  | { kind: "duration"; value: number; unit: CalendarUnit; direction: "trailing";
      closed: "right" | "left" | "both"; includeCurrent: boolean; minPeriods: number; insufficient: InsufficientPolicy };

// 分组属性（§6.1）：groupBy 省略/空数组 = 全表；missingGroupPolicy 必填。
export interface GroupingSpec {
  groupBy?: string[];
  missingGroupPolicy: "reject" | "missing";
}

export interface MatchSpec extends GroupingSpec {
  aggregate: "sum" | "mean" | "max" | "min";
  onMultiple: "aggregate" | "reject";
}

export interface DurationTolerance { value: number; unit: CalendarUnit; }

export type PeriodAlignment =
  | { alignment: "calendar_period" | "same_calendar_position" }
  | { alignment: "nearest"; nearestWithin: DurationTolerance };

export type DenominatorPolicy = { zero: "reject" | "missing"; negative: "allow" | "reject" };
// share 分母聚合：skip 剔除缺失参与者；propagate 任一参与者缺失则聚合 missing（§6.6）。
export type AggregateMissing = "skip" | "propagate";

// ── 变换 / 缺失 ──────────────────────────────────────────────────

export type TransformSpec =
  | { kind: "log1p"; onInvalid: "reject" | "missing" }
  | { kind: "clip"; min: number; max: number }
  | { kind: "standard"; mean: number; std: number }
  | { kind: "minmax"; min: number; max: number };

export type MissingSpec =
  | { kind: "fixed"; value: number }
  | { kind: "mean"; trainingMean: number };

// 连续特征公共属性：transform 管线与 MissingSpec 统一承载（§5.8 / §5.9），
// 各算子分支只声明自身依赖与算子参数。
interface ContinuousBase {
  name: string;
  transform?: TransformSpec[];
  missing?: MissingSpec;
}

// 依赖引用（§5.10）：column 读原始输入行单元格；feature 读 DAG 中已算节点。
export type FeatureRef =
  | { kind: "column"; name: string }
  | { kind: "feature"; name: string };

// 依赖互斥（§5.10）：legacy `source` 只允许原始列名；`inputs` 承载显式
// column/feature 引用；二者不得同现，旧裸字符串不自动解释为 feature 引用。
type FeatureDeps =
  | { source: string[]; inputs?: never }
  | { inputs: FeatureRef[]; source?: never };

// ── 特征判别联合 ──────────────────────────────────────────────────
// 注：rolling_*/trend_slope/cumsum 现状仍以 legacy `source: [string]` 表达，
// 未迁入 `inputs`；其余算子走 FeatureDeps。
export type ContinuousFeature =
  | ContinuousBase & FeatureDeps & { op: "raw"; unit?: string }
  | ContinuousBase & FeatureDeps & { op: "ratio"; denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & { op: "difference" }
  | ContinuousBase & FeatureDeps & { op: "share";
      grouping: GroupingSpec;
      denominatorAggregate: "sum"|"mean"|"max"|"min";
      scope: "batch"|"prefix"|"history_and_self"; aggregateMissing: AggregateMissing;
      denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & { op: "unit_price"; denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & { op: "time_component";
      component: "year"|"month"|"quarter"|"week"|"weekday"|"day_of_month"|"day_of_year"|"days_since";
      baseDate?: string }
  | ContinuousBase & FeatureDeps & { op: "yoy"; period: "year"; alignment: PeriodAlignment;
      match: MatchSpec; missingPeriod: "missing"|"reject"; aggregateMissing?: AggregateMissing;
      denominator?: DenominatorPolicy }
  | ContinuousBase & FeatureDeps & { op: "mom"; period: "month"; alignment: PeriodAlignment;
      match: MatchSpec; missingPeriod: "missing"|"reject"; aggregateMissing?: AggregateMissing;
      denominator?: DenominatorPolicy }
  | ContinuousBase & { op: "rolling_mean"|"rolling_min"|"rolling_max"; source: [string];
      grouping: GroupingSpec; window: WindowSpec }
  | ContinuousBase & { op: "rolling_std"|"rolling_variance"; source: [string]; grouping: GroupingSpec;
      window: WindowSpec; varianceMode: "population"|"sample" }
  | ContinuousBase & { op: "trend_slope"; source: [string]; grouping: GroupingSpec; window: WindowSpec;
      slopeAxis: "index"|"time"; timeUnit?: CalendarUnit }
  | ContinuousBase & { op: "cumsum"; source: [string]; grouping: GroupingSpec;
      reset: { period: "none"|"day"|"week"|"month"|"quarter"|"year"|"fiscal_year" };
      includeCurrent: boolean; missingBehavior: "skip_continue"|"propagate_missing"; missing: MissingSpec };

export interface CategoricalFeature {
  name: string;
  source: string;
  vocab?: string;
  unknownId: number;        // 词表未命中
  missingId: number;         // 类别原始缺失；与 unknownId 不冲突
}

// ── 绑定 ──────────────────────────────────────────────────────────

export type CastSpec =
  | { kind: "safe_widen" }
  | { kind: "float64_to_float32"; precisionLoss: "allow" };

export interface InputBindingSpec {
  name: string;
  dtype: string;
  shape: Array<string | number>;
  columns: string[];
  cast?: CastSpec;
}

export type OutputBindingSpec =
  | {
      task: "classification";
      name: string;
      dtype: "float32";
      kind: "probabilities" | "logits";
      activation: "identity" | "softmax" | "sigmoid";
      classAxis: 1;
      labels: string[];
      positiveClassIndex?: number;
    }
  | {
      task: "regression";
      name: string;
      dtype: "float32";
      kind: "regression";
      activation: "identity";
    };

export interface CalendarSpec {
  timezone: string;
  dateFormat: string;
  timestampUnit: "second" | "millisecond";
  weekStartsOn: "monday" | "sunday";
  fiscalYearStartMonth: number;
  leapDayPolicy: "previous_day" | "omit";
  ambiguousTimePolicy: "reject";
  nonexistentTimePolicy: "reject";
}

export interface TabularSchema {
  task: TabularTask;
  timeColumn?: string;
  calendar?: CalendarSpec;
  sortBy?: string[];
  rowKey?: string;
  features: { continuous: ContinuousFeature[]; categorical: CategoricalFeature[] };
  inputs: InputBindingSpec[];
  output: OutputBindingSpec;
}

export interface TabularConfig {
  modelPackage: ModelPath;
  provider?: string;
  schemaSource?: { path?: ModelPath; bytes?: ArrayBuffer };  // path / bytes 互斥，二选一；原始字节 hash 校验，不支持内容覆盖
}

export type TabularPrediction =
  | { task: "classification"; label: string; classIndex: number; probabilities: number[] }
  | { task: "regression"; value: number };

export interface PredictOptions {
  history?: TabularBatch;
}

export interface TabularSession extends HybridObject<{ ios: "c++"; android: "c++" }> {
  load(config: TabularConfig): Promise<void>;
  predict(rows: TabularBatch, options?: PredictOptions): Promise<TabularPrediction[]>;
  unload(): Promise<void>;
}

export interface OnnxTabular extends HybridObject<{ ios: "c++"; android: "c++" }> {
  createSession(): TabularSession;
}
```

**Schema 一致性要求**：M1 之前完成 Schema JSON / TS 类型 / C++ SchemaParser 三者一致性检查；优先从同一份 schema 定义生成或自动校验。判别联合保证：`share` 才出现 `scope/denominatorAggregate`，`rolling_*` 才出现 `window`，`ratio` 才双 source，回归输出不带分类字段；分组算子统一走 `grouping: GroupingSpec`，`transform/missing` 由公共基类承载。

### 9.2 方法语义

- `load(config)`：解析模型包 → 校验 manifest/hash/路径安全/输出 labels 规则 → 读 schema/词表 → 加载模型 → 读 metadata → 交叉核对绑定；失败返回对应错误码。
- `predict(rows, options?)`：Schema 对齐 → 合并 history 校验重复 → 按特征级排序派生 → 编码/变换 → 绑定组装 → run → 输出校验；空表、未加载、并发在飞拒绝。
- `unload()`：释放 session 与词表；有 predict 在飞时拒绝。

**会话状态机（v0.6 补齐）**：

| 当前状态 | 操作 | 结果 |
|---|---|---|
| `Created`（已创建未 load） | `load` | 进入 `Loading` |
| `Loading` | `load` | `LOAD_IN_PROGRESS` |
| `Loading` | `predict` / `unload` | 拒绝（未就绪；`predict` → `NOT_LOADED`，`unload` 等待或拒绝） |
| `Loaded` | `load` | `ALREADY_LOADED` |
| `Loaded` | `predict` | 正常执行 |
| `Loaded` | `unload` | 释放资源 → `Unloaded` |
| `Unloaded` | `unload` | 幂等 no-op，不抛错 |
| `Unloaded` | `predict` | `NOT_LOADED` |
| `Unloaded` | `load` | 允许重新加载 |
| `Failed`（load 失败） | `load` | 资源清理完成后回到 `Created`，允许修正配置重试；清理未完成则不允许进入加载 |

- `load` 失败进入 `Failed`：仅当已分配资源清理完成才回到 `Created` 允许重试；资源清理未完成时保持 `Failed`。
- 对象创建后尚未 `load` 即调用 `unload`：按幂等 no-op 处理，**不**返回 `NOT_LOADED`。
- 两次并发 `load`：第二次返回 `LOAD_IN_PROGRESS`，不进入重复加载。

### 9.3 顺序与失败语义

- 返回顺序始终与 `rows` 输入顺序一致；内部排序保存原始 row index，结果按原始索引回填。
- 不静默丢弃非法行；一批中任意行校验/派生失败，默认整批 reject。
- 错误详情携带**原始 `rows` 索引**（非合并 history 后内部索引）、特征名、原因、来源（rows / history）。

### 9.4 错误码（对齐 text `.def` 单一来源约定）

| 错误码（wire） | 触发条件 |
|---|---|
| `NOT_LOADED` | 未 load 完成即 predict/unload（显式 unload 重复调用按 §13 幂等处理） |
| `ALREADY_LOADED` | 重复 load |
| `LOAD_IN_PROGRESS` | load 在飞 |
| `RUN_IN_PROGRESS` | 另一 predict 在飞（单飞） |
| `UNLOAD_IN_FLIGHT` | 有任务在飞时 unload |
| `CONFIG_INVALID` | schema 结构非法、任务与输出不符、kind×activation/形态组合非法、无环但不支持的依赖形态、输出 labels 规则不符 |
| `MODEL_LOAD_FAILED` | 模型加载失败 |
| `MODEL_RUN_FAILED` | 会话已加载后，推理（run）期 core 失败：推理异常、provider 运行期不可用/初始化失败、内部错误、超时、取消、内存不足 |
| `MODEL_CONTRACT_MISMATCH` | metadata 与 schema 输入/输出名、dtype、维度、rank、元素数量不符 |
| `SCHEMA_REVISION_MISMATCH` | schemaSource 与 manifest revision/schema hash 不匹配 |
| `SCHEMA_TYPE_MISMATCH` | 列类型与语义类型不符 |
| `MISSING_TIME_COLUMN` | 时间算子需要时间列但缺失/未声明 |
| `INVALID_TIME` | 时间值不可按 calendar 解析：非法日期/时间格式、DST 歧义（ambiguous）/不存在时间（nonexistent），均按固定 `reject`（§5.6 #112 错误分类） |
| `TIMEZONE_UNSUPPORTED` | 配置的 IANA id 不在嵌入 tzdb 子集内，或该 zone 规则集不可用；包加载期装配 provider 时失败，不静默兜底 UTC，与 `INVALID_TIME` 的日期解析失败分开（§5.6 #112 错误分类） |
| `DUPLICATE_ROW_KEY` | history 内部或 history↔rows 重复 rowKey |
| `WINDOW_SPEC_INVALID` | 窗口形态/参数非法（rows size ≤ 0、duration unit 未知等） |
| `TRANSFORM_INVALID` | std=0、max=min、clip min>max 等加载期非法变换 |
| `FEATURE_INVALID` | 除零、负分母命中、派生非法数值、最终仍 missing 进入绑定 |
| `MATCH_MULTIPLE_CANDIDATES` | 周期匹配多候选且 `onMultiple: reject`（详情带候选数） |
| `NON_FINITE_VALUE` | 原始/中间/张量层出现 NaN 或 Infinity |
| `BATCH_EMPTY` | 传入空行 |
| `BATCH_TOO_LARGE` | 批次超过上限阈值 |
| `BATCH_VALIDATION_FAILED` | **envelope 码**：输入与特征计算阶段的逐行/结构校验失败，整批拒绝；顶层固定为此码，具体原因放 `cause`（复用本错误码集合，见下） |
| `VOCAB_MISSING` | 类别词表缺失或加载失败 |
| `ASSET_MISSING` | manifest 引用资产缺失 |
| `ASSET_HASH_MISMATCH` | 资产 / schema / 模型 hash 不匹配 |
| `ASSET_PATH_ESCAPE` | 路径规范化/符号链接解析后越出模型包根目录 |
| `MANIFEST_INVALID` | manifest 缺失、JSON 格式错误或字段不全 |
| `STATIC_BATCH_UNSUPPORTED` | 模型静态 batch extent 超出 `[1, 64]` 拒绝（`0`、小于 `-1`、`>64`）；`[1, 64]` 内按 K 行分块（§16.4.8） |
| `DTYPE_CAST_REJECTED` | 非白名单或未声明的 dtype 转换被拒绝 |
| `OUT_OF_RANGE_OUTPUT` | 概率越界 [0,1] 或多分类概率和偏离 1 超容差 |
| `FEATURE_DEPENDENCY_CYCLE` | 特征引用真正形成循环依赖 |
| `FEATURE_DEPENDENCY_UNSUPPORTED` | 无环但属 P0 不支持的依赖形态（窗口→窗口、跨类型引用） |

C++ `.def` 生成 enum 与 wire 名表；JS `internal/errors.ts` 与测试对齐同一集合。**错误码生成测试自动核对 `.def`、JS 表、Nitro 类型三者一致**。

**错误分层模型（v0.6 拍板，方案 B：统一 envelope）**：

- **走 envelope**：仅输入解析与特征计算阶段的逐行/结构校验失败。顶层 `code` 固定 `BATCH_VALIDATION_FAILED`，具体原因放 `cause`，`cause` **直接复用上表错误码集合**，不另建一套不完整的原因字符串。
- **不走 envelope**：模型加载阶段错误（`MODEL_LOAD_FAILED` / `MANIFEST_INVALID` / `ASSET_*` / `SCHEMA_REVISION_MISMATCH` / `VOCAB_MISSING` 等）、推理运行期错误（`MODEL_RUN_FAILED`）与模型输出校验错误（`OUT_OF_RANGE_OUTPUT` / `MODEL_CONTRACT_MISMATCH`）直接以顶层 code 返回，不包进批次 envelope。

```ts
{
  code: "BATCH_VALIDATION_FAILED";
  rowIndex: number;            // 原始 rows 索引（非合并 history 后内部索引）
  feature: string;
  source: "rows" | "history";
  cause:
    | "FEATURE_INVALID"
    | "SCHEMA_TYPE_MISMATCH"
    | "NON_FINITE_VALUE"
    | "MISSING_TIME_COLUMN"
    | "INVALID_TIME"
    | "DUPLICATE_ROW_KEY"
    | "MATCH_MULTIPLE_CANDIDATES";
}
```

- 窗口历史不足 → 算子级 `insufficient`；缺同期 → `missingPeriod`；分组过滤后无可用历史不单独成全局错误码。`history` 为空本身不是错误（§6.7）。

## 10. 与 xlsx 的衔接边界

### 10.1 职责划分

| 动作 | 归属 |
|---|---|
| 打开 xlsx（路径 / buffer） | xlsx 包 `openWorkbook` / `openWorkbookFromBuffer` |
| 按列读成行记录 | xlsx `sheet.toJSON(keys?)` → `Array<Record<col, value>>` |
| 特征派生 / 编码 / 推理 | tabular 包 C++ |
| 结果写回 | xlsx `getOrAddWorksheet` / `writeNumber` / `writeString`；`getBuffer` 落盘/分享 |

### 10.2 衔接约定

- tabular 不依赖 xlsx 包；通过 JS 层行记录结构衔接，可独立测试。
- xlsx `toJSON` 输出统一为 `string | number | boolean | null`；P0 只承诺 number/string/boolean；date 按 calendar 时间戳转换；formula 取缓存值传入，无缓存值按 `null`（missing）或入口拒绝，公式串不透传（§5.5）。
- `predict` 返回按输入行序对齐的判别联合：分类 `{ task: "classification", label, classIndex, probabilities }`，回归 `{ task: "regression", value }`；回写哪几列由调用方选择，xlsx 包负责落格与 `getBuffer` 序列化，序列化后的 workbook 可经 `openWorkbookFromBuffer` 重新打开回读校验。

回写示例：

```ts
const wb = xlsx.openWorkbook(path);
const rows = wb.getWorksheet(0).toJSON(schemaSourceColumns);
const history = historySheet?.toJSON(schemaSourceColumns);

const session = onnxTabular.createSession();
await session.load({ modelPackage: { path: modelDir, base: "absolute" } });
const preds = await session.predict(rows, { history });

const out = wb.getOrAddWorksheet("predictions");
preds.forEach((p, i) => {
  if (p.task === "classification") out.writeString(i, 0, p.label);
  else out.writeNumber(i, 1, p.value);
});
const buffer = await wb.getBuffer();
```

## 11. 性能与资源

### 11.1 批次规模验证（spike）

P0 保留 `Record` 行 API；测量从 JS 参数进入 C++ 到推理完成的总耗时与峰值内存：

| 规模 | 观察项 |
|---|---|
| 1,000 行 | 基线开销 |
| 10,000 行 | 对象跨边界传递成本 |
| 100,000 行 | 峰值内存、派生与推理耗时 |
| 10k history + 1k rows | 历史拼接与窗口成本 |
| 100k history + 1k rows | 大历史基线 |
| 多次 predict 复用相同 history | 重复传输成本（评估未来只读历史上下文对象） |

若对象传递成为瓶颈，再评估列式输入 API；**P0 不同时实现两套 API**。P0 不引入状态化历史缓存。

### 11.2 窗口引擎算法要求

- 窗口统计用**增量算法**，不得对每行重复扫描全历史：均值/累计用前缀和；滑动窗口维护增量和与计数。
- `rolling_std / variance` 用**数值稳定算法**（Welford 或滑动窗口增量方差）；**禁用** `Var(X) = E[X²] − E[X]²`。
- `cumsum` 用前缀和按周期边界重置；`trend_slope` 复用增量统计量。

### 11.3 数值有效性三层校验

| 层次 | 校验 |
|---|---|
| 原始输入 | 拒绝 NaN / Infinity 单元格值；整数安全范围校验 |
| 特征计算 | 中间结果非有限即中止该批，不继续传播 |
| Tensor 构造 | 进入模型前再次确认全部有限；非有限 → `NON_FINITE_VALUE` |

### 11.4 内存与批次上限

- 行数闸 `kMaxBatchRows`（占位，超限 `BATCH_TOO_LARGE`）只看行数，**不反映特征宽度或字节量**：同一行数下 4 列与 100 列的输入规模完全不同，现有行数闸不区分。它是 fail-closed 占位安全阀，不是经实测校准的内存安全上限。
- 单 binding 元素闸 `kMaxInputElements = 1<<28`（float 元素，`buildInputs` 内按 `rows × featureCount` 校验并防溢出）。
- **输入数据总量闸（预算模型 part ①，已落地为占位）**：`inputWithinLimit` 按各 binding `rows × columns × sizeof(float)` 累计估算输入张量字节，跨 binding 元素总量 `kMaxInputElementsTotal` 与字节总量 `kMaxInputBytesTotal` 双重占位闸，准入层在特征计算之前拦截；逐 binding 乘积与累计均做溢出检查。
- **预测结果上界闸（预算模型 part ④，已落地为占位）**：`resultWithinLimit` 按输出宽度（Regression 1、单列 binary 2、multiclass `labels.length`，空 labels 防御为 1）× `rows × sizeof(double)` 估算 Native 结果向量字节；`rows × width` 与 `elements × sizeof(double)` 两段乘法均做溢出检查，并受独立结果字节上限 `kMaxResultBytesTotal`（1 GiB 占位）拦截——宽分类器概率数组即使输入张量很小也可能超上限。`batchWithinBudget` 组合 part ① + part ④，再叠一道合计字节上限 `kMaxCombinedBytesTotal`（输入 + 结果占位合计）。label 字符串与 JS 编组对象不计入；ORT 输出 tensor scratch 属 part ③。
- **history 准入**：`history` 是拼到候选矩阵前的上下文行，FeatureEngine 按 `history + rows` 分配矩阵，因此行数闸与矩阵预算按合计行数 `combinedRows = rows + history` 校验；history 另设独立上限 `kMaxHistoryRows`（占位，等同 `kMaxBatchRows`），并做 `rows + history` 加法溢出检查。输入张量与结果向量仍只覆盖 predict `rows`。session 边界在 `rowsFromSpec` 物化前先对原始 `rows` / `history` 长度做轻量预检，engine 层再按合计行数 fail-closed 兜底。
- part ② 定长槽观测估算（`estimateFixedFeatureBytes`：matrix `N×F×8` + 辅助定长槽 + rows-kind 窗口样本 + 出参矩阵拷贝 + 分组成员索引向量 + share 聚合值，仅观测记录、不进准入硬拦）；**这只是静态定长槽的估算，不是整个 FeatureEngine 的内存上界**。窗口样本只计入 `Rows` kind 的固定窗口；`Duration` 窗口候选集在运行期由日期范围决定，`period` / `nearest` 候选缓冲同样无法从 schema 静态推出，其临时空间明确排除在估算之外。分组键/rowKey 字符串与哈希槽位按固定系数高估（`groupKeyBytes`）；duration/period/nearest 候选缓冲与 part ③ ORT Tensor 临时分配仍未纳入估算。流式会话跨 chunk 常驻的增量分组状态（`StreamState` 三 map 条目 = 去重分组 key 数，随行数/基数增长）条目数受运行期 `kMaxStreamGroupEntries` 占位上限 fail-closed 拦截（§16.2）。part② 定长槽估算之外，会话生命周期常驻另出纯观测出口 `estimateStreamResidentBytes`（三 map 节点 / key 字符 / rolling 样本三维分解，见 §16.2）与 `estimateVocabResidentBytes`（词表 map 节点 / key / int 值），均不进准入硬拦；两个 cpp 估算已挂到 session 只读桥接 `streamResidentEstimate()` / `vocabResidentEstimate()`，并回传实测事实（entry/bucket 数、实际 key 字节、rolling 样本数）供后续反推系数；**字节字段是固定系数结构估算、不是上界**——固定 key 计费长度可短于真实 key，桶数组 / rehash 余量 / allocator 元数据 / arena 保留 / deque block 容量均未计入，实际 resident 可能高于估算；其每条目 bionic 堆常驻字节、桶 / arena 保留与词表加载耗时仍待真机分档采样，不据此定值。part ③ 随模型拓扑/逐算子形状/EP/线程池变化，core 层只暴露边界张量 dtype/shape、拿不到内部激活，准入时静态不可上界；复核确认运行 session 无主图枚举入口、真机分段 RSS 分离不出其峰值（见 §11.4 part③ 复核段），收口走离线 protobuf 工具链或机型档位 lump-sum 预留。占位上限不是经实测校准的内存安全上限，生产阈值的定值路径见下条"生产阈值标定口径"。
- **生产阈值标定口径**：现有占位闸保留 fail-closed 语义，生产值不在代码里拍一个崩溃行数 / 条目数。
  - **崩溃 / `bad_alloc` 压测只作验收上界，不作阈值来源**：换算出的阈值在最低机型跑全绿、超阈值 fail-closed 拒绝且不崩；崩溃点本身不能反推单项上限。崩点是权重常驻 + ORT 框架/线程栈 + part①输入 + part②中间件 + part③ scratch + part④结果 + 历史窗口 + 流式常驻 + 系统碎片叠加后的总量触顶，拆不出任一单项的安全边际；且受内存碎片、并发 session 数、EP 线程池、瞬时 GC 影响，同规格两次压测崩点可差一档；part③ 静态不可上界，把这部分抖动算进静态闸，换模型后即失真。
  - **定值走分项倒推**：① 先定分项字节系数（每行/每列/每条目/每结果单元占用；part② 已有静态估算骨架，part③ 走离线 protobuf 工具链建模或按机型档位 lump-sum 固定预留，feature/tensor/run 段间 RSS 净增量出口已暴露但复核不足以分离 part③ 峰值）；② 机型预算 = 可用内存 − 常驻基线（权重、ORT 框架、系统预留、并发 session 预留）− headroom（碎片、瞬时峰值、并发余量）；③ 分项字节 ≤ 预算，反推各闸行数 / 条目数 / 字节上限。行数闸不反映特征宽度，宽特征以字节闸为准。
  - **分机型按档位定静态常量，不运行时实时反推**：低/中/高档在基线阶段各标一组常量，低机型取最保守值，高机型放宽；运行时只按档位选常量。不按机型内存实时算阈值——可用量随负载波动、part③ 不可静态建模，运行时算不准。最低机型定值时 headroom 必须覆盖 part③ 峰值抖动、碎片与并发余量，不贴稳态水位线。
  - **代码骨架（已落地，占位）**：`MemoryTier` 低/中/高枚举 + `BatchLimits` 档位常量组 + `limitsForTier` 选档函数在位；准入闸提供 limits 感知重载，旧全局常量从默认档（Mid）同源派生；`rowsFromBudget` / `entriesFromBudget` 离线倒推 helper（分项系数 → 预算反推行数/条目数）在位，**不接入运行时准入路径**。`BudgetRowCoefficients` 已含 `lumpSumHeadroom` 字段：part③ 及不可静态估算的批内项作为固定 lump-sum 预留，在除 perRow 之前先从批内预算扣除（不再把 part③ 摊进行行系数）。选档接线已预留：load config 可选 `memoryTier`（`low`/`mid`/`high`，缺省 Mid），经桥接映射到 engine 档位并透传到行数/字节/流式条目闸。当前三档占位值相同、沿用基线占位，未据崩点填数；各档定值与 part③ lump-sum 系数待基线回填。
  - **part③ 路线 (a) 落地（2026-12-31，本轮）**：运行期仍拿不到主图，但**打包期可以** —— 新工具 `dev/tabular-tools/scratch_estimate.py` 直接读 `.onnx`，按 `schema.json` 把输入形状钉成具体值后走 `onnx.shape_inference`，再按拓扑序模拟「先产出、后释放已耗尽消费者的输入」取活张量峰值。109 个 fixture 全量跑通，每行系数（B/row）落成基线 `dev/tabular-tools/part3-baseline.json`；方法与对账详见 `dev/tabular-part3-scratch.md`。**对账结果**：`wide64_reg` 估 320 B/行 → 250k 行 = 76.3 MB，真机同档（64 列 ×250k）唯一可见的段间净增量 ~78 MB，差 2% —— 此前只能定性说「残差不可拆」，现在可以说「残差主体就是激活峰值，静态可算」。**边界**：峰值取「活张量集求和」，是保守近似上界而非严格上界（ORT 可能原地写回或延迟释放输出缓冲，模拟里按消费者计数即时释放）；BFC arena 保留与碎片不进这个数，所以它是「激活项的量级上界、不是 RSS 的上界」；`c` 是模型级系数（同 schema 换模型差 50 倍：`clf` 64 B/行 vs `knn_clf` 3216 B/行），进不了只看 schema 的准入闸 —— 要用它得让模型包在 manifest 里携带该系数（构建期由该工具写入），准入时读 manifest，此项**尚未落地**。三档 `BatchLimits` 的 row / element / result 上限因此仍然占位，缺的两个外部输入不变：每机型可用预算（LMK 阈值未独立标定，崩点只作验收上界）与 Mid 档真机基线。
  - **part③ manifest 系数 + 准入落地（2026-12-31 本轮，接上条）**：manifest 新增**可选**字段 `part3Estimate { version, method, kind, bytesPerRow, fixedBytes }`（`schema::Part3Estimate`）。字段整段缺失 = **未知 ≠ 零**：旧模型走原 part①+④ 闸、行为不变，文档与 engine 只读状态 `hasPart3Estimate()` 标成「没有 part③ 估算」，不得据此宣称通过了完整内存预算。`kind: per-row` 要求 `bytesPerRow`（`fixedBytes` 可省、默认 0）；`kind: fixed`（固定导出批）要求 `fixedBytes` 且禁止出现 `bytesPerRow`。校验一律 `MANIFEST_INVALID`：未知 `version`（当前仅 1）、不支持的 `method`（当前仅 `onnx-live-tensor-v1`）、未知 `kind`、未知字段、负数/小数/指数记法/超 64 位、缺必填项；「缺失」与「错误」分开处理，不把半填对象降级成未知。准入数学 `M3 = fixedBytes + bytesPerRow × effectiveRows`，乘加走 `checkedMul`/`checkedAdd`、溢出即拒；`effectiveRows` 取**实际送进 ORT 的批次维**：分类/回归 = 输入行数、Forecasting sequence = 派生窗口数 N、perStep = N × windowLength、固定批模型 = 导出批 K（每 chunk 喂 K）、流式 forecast chunk = 本次 chunk **实际闭合的窗口数**（含借助保留尾部闭合的窗口，perStep 再乘 L）。流式这一项不能拿 chunk 行数再推一次窗口：chunk 与保留尾部共同闭合窗口，重推会低估（L=10、尾部 9 行、本 chunk 2 行 → 实际闭合 2 个窗口，按 2 行推导得 0 个），闸门等于放过未计费的前向；实现改为在 `processForecastSeriesChunk` 按 `newWindows` 调 `admitPart3Windows`，仍在任何 durable 状态写入之前。零窗口 ≠ 零成本地免费：本 chunk 不闭合窗口就不跑前向，所以**不收费**——否则固定批模型会按整个导出批 K 收一次费、动态批模型也可能被一个根本不会执行的 chunk 因 `fixedBytes` 超大而拒。这条裁决下沉到纯函数 `part3StreamWindowCharge`：`closedWindows == 0` 直接返回 `charged=false`。一次性 forecasting 保持 `part3EffectiveRows`，其中 passthrough 窗口按 L 切块计、不按 `stride`（`forecastWindowCountForSchema`），否则会多算并误拒；part①（`inputWithinLimit`）同步改用同一个窗口定义，避免同一模型在输入预算与 part③ 上使用不同的窗口数（25 行 L=10 passthrough 应为 2 个窗口，旧算法给 16 个、输入元素被高估 8 倍）。闸门在三个行/窗口准入点（`predict` 行路径、`predict` forecast 路径、`processChunk`）调 `admitPart3`、流式 forecasting 逐序列调 `admitPart3Windows`，超限抛 `BATCH_TOO_LARGE`，报文带 `fixedBytes` / `bytesPerRow` / `effectiveRows` / 档位上限。每档上限 `BatchLimits.maxPart3Bytes` 是 **provisional policy，不是校准过的设备预算**：Low/Mid 96 MiB（32×500k `wide_reg` part③≈96 MB 在 k62v1 与 iolite 均通过；Mid 无真机基线，沿用 Low 保守值）、High 128 MiB（64×250k ≈76 MB iolite 通过、64×500k ≈152 MB 被 LMK 回收，取崩点下方留余量）。row / element / result 三项仍占位，公开文档与版本说明不得把这套 caps 描述成完整生产内存安全保证。工具侧同步升级（`onnx-live-tensor-v1`）：多批次规模拟合 `bytesPerRow`/`fixedBytes`、非线性不硬拟合、形状补全（`Cast`/`Reduce*`/`ArrayFeatureExtractor`/`Reshape`/`Concat`/`Transpose`/`Flatten`/`TopK`/广播/ML 分类回归主干）、可达性判定（影响声明输出的未知形状 → `complete=false` 不产出系数，不可达分支单列），并支持 `--manifest` / `--write-manifests` 由发布工具写入。本机 74 个模型里 73 个出系数、`knn_clf` 因 `Scan` 子图留空（详见 `dev/tabular-part3-scratch.md`）。host 回归从 861 升到 **904 checks**（新增 manifest 解析 21 条 + 准入数学 21 条 + part① passthrough 1 条，含 KNN 大批量拒 / KNN 小批量通 / SVC 同规模通、系数缺失中性、固定批、Forecasting 与 perStep 的 effectiveRows、passthrough 按 L 切块（part③ 与 part① 各一条）、流式闭合窗口与其溢出、零窗口不计费（动态批与固定批各一条）、有窗口时固定批仍按 K 计费、乘积与加和溢出、档位分叉；SVC 系数取基线实测 24 B/行而非构造值 8 B/行，KNN/SVC 对照为 134×）。
  - **part③ 建模可行性复核（HEAD `dd9df3c` 之后）**：① 运行时层静态不可达主图——ORT C API 1.28 的 `OrtSession` 没有 Session→Graph 入口（`OrtGraph`/`OrtNode` 句柄仅用于自建图 / 子图 / EP 探测，见 `onnxruntime_c_api.h` 的 `CreateGraph`/`Node_GetSubgraphs`），core `ModelMetadata` 只暴露 IO 边界张量 dtype/shape，拿不到内部激活张量形状、初始权重与算子中间缓冲；② 真机分段 RSS 净增量分离不出 part③ 峰值——两台机型 31 档段间 RSS（tensor+run 段）中 21 档 ≤1MB，多为 0 / 负值（1s 粒度 GC 与回收抵消），仅 64×250k 档见 ~78MB；外部整批 PSS/Native/HeapAlloc 峰是 part①②③④+常驻+碎片叠加量，不能拆出 part③ 单项（崩点 / 峰点不反推，口径见上）。part③ 收口两条路线：**(a) 离线 protobuf 工具链**——打包期解析 `.onnx` 节点 / initializer / 形状推断，推激活与 scratch 上界清单随模型包下发（独立工具链，不在 tabular/core 运行时层）；**(b) lump-sum 固定预留**——按机型档位给 part③ 一个保守固定 MB 预留，不逐行建模（即 `lumpSumHeadroom` 字段承载）。**路线 (b) 已拍板落地**（首发族 GBDT / 小 MLP / 线性头激活规模受限），路线 (a) 留 P2；在 part③ 预留系数有依据前，三档 `BatchLimits` 行 / 字节上限保持占位，不收窄。
  - **两台基线静态占用与残差观测（HEAD `dd9df3c`，回归 fixture W=1、无分组/窗口/share；part①=N×F×4B、part② matrix+copy=2×N×F×8B、part④=N×1×8B；静态合计不含 part② 辅助/窗口槽、JS/Hermes 堆、词表与框架批内项）**：

| 档位 | N×F | 静态合计 MB | k62v1 Native 残差 MB | iolite Native 残差 MB | k62v1 HeapAlloc 残差(扣常驻) MB |
|---|---|---|---|---|---|
| 4 列 100k | 4.0M | 8.4 | 194.6 | 182.6 | 174.6 |
| 4 列 500k | 2.0M | 42.0 | 460.0 | 290.0 | 291.0 |
| 8 列 500k | 4.0M | 80.1 | 571.9 | 402.9 | 360.9 |
| 32 列 250k | 8.0M | 154.5 | 767.5 | 690.5 | 537.5 |
| 64 列 100k | 6.4M | 122.8 | 686.2 | 614.2 | 632.2 |
| 64 列 250k | 16.0M | 307.1 | 1101.9 | 1087.9 | 933.9 |

  - 残差 = 外部水位峰 − 静态 part①②④（HeapAlloc 列再扣空载常驻 104/100MB）。残差随 N×F 增长、且占实测大头（64×250k 静态仅 307MB，Native 残差 ~1.1GB），但**单项不可拆**：混有 part③ ORT scratch、part② 未估中间件、JS/Hermes 堆、ORT 分配器 arena 保留与碎片。段间 RSS（tensor+run 段）在 1s GC 粒度下多为 0/负值，亦无法把 part③ 单独拎出。残差不能直接当作 part③ lump 值——lump 取最大批整批增量会严重高估小批，取小则大批覆盖不住；需在 part③ 可分离或路线 (a) 工具链就位后定值。
  - 前提：路线 (b) lump-sum 的 part③ 预留系数 + 更宽特征 / 多 binding 分段 RSS 覆盖后，结合最低机型稳态水位与峰值增量完成定值（§15.1.1 / §16）。**三档机型分档阈值初值（按 MemTotal，标定参考、非运行时探测）**：Low ≤ ~4 GB（k62v1 3.96GB 实测落点）、Mid ~4–8 GB、High > ~8 GB（iolite 11.67GB 实测落点）；Mid 档当前无机型基线，边界与对应常驻 / headroom 取值待真机校准。仍挡生产封值的缺口：① 单进程 Native PSS / HeapAlloc 安全水位上界（LMK 触发阈值未独立标定，崩点只作验收上界）；② part③ 单项系数（残差不可拆，见上表）；③ Mid 机型基线（6GB Android 模拟器 AVD 中档规模趋势已采，§15.1.1 末节；模拟器口径不进生产基线，仍待 4–8GB 真机校准）；④ 多分类 >2 labels 的 part④ 宽度绑定（C=5 / C=10 MLP softmax fixture 已在 k62v1 / iolite 两台真机 8 行窄列对拍 OK，输出宽度 5/10、argmax 标签映射与概率和校验通过，见 §15.1.1 本轮增补；100k 档 mc5 / mc10 结果向量 4.00 / 8.00 MB 已观测，见 §15.1.1 bench-multi 小节；part④ 大批量 / 宽分类字节上限与 label 字符串、JS 编组占用仍随 part③ 不可拆口径挂账，未定值）；⑤ 双 binding 分段 RSS（clf_multi 3+1、wide_multi 32 列 16+16 双 binding 大批次段两台 1k/10k/100k 分段 RSS 已观测，见 §15.1.1 bench-multi 小节；段间残差含双 binding 张量物化、part③ scratch 与 part④ 向量，单项系数不可拆，仍挂账）；⑥ 宽列长稳 p99（k62v1 / iolite 各 150 轮已补，见 §15.1.1 复测小节跨机型对比）；⑦ 会话生命周期常驻真机系数：流式高基数分组常驻（`StreamState` 三 map）与词表常驻的纯观测估算出口已落地（`estimateStreamResidentBytes` / `estimateVocabResidentBytes`，三维分解 = 节点 / key 字符 / 状态值，rolling 样本单列），并已挂 session 只读桥接 `streamResidentEstimate()` / `vocabResidentEstimate()` 供 harness 轮询；桥接同时回传实测事实（各 map entry/bucket 数、实际 key 字节总数、rolling 样本数），字节字段为固定系数**结构估算、非上界**（key 可超固定计费长度，桶数组 / rehash 余量 / allocator 元数据 / arena / deque block 容量未计入，实际 resident 可能更高）；spec 与手维护的 generated C++ 由 `npm run check:spec-sync` 脚本做漂移核对。但每条目 bionic 实测堆开销、哈希桶 / arena 保留、词表分档常驻字节与加载耗时缺真机采样；`kMaxStreamGroupEntries=250k` 与词表 65536 均为占位 / 结构上界，不是已验证的生产上限。
- 词表为模型包加载期常驻（§16 词表行）：常驻结构可经 `estimateVocabResidentBytes` 出固定系数结构估算（纯观测、不进 part② 预算闸，非上界）；端侧驻留内存与加载耗时需按词表规模分档真机采样，不在批内 part ② 预算闸内。

## 12. 校验与错误处理

### 12.1 前置校验

- **推理前前置校验**：模型未加载、schema 缺失、列名不符、静态维度不符、空表、缺时间键、窗口不足、除零/非法数值/非有限，全部调用 ORT 前 reject。
- **状态区分**：编译缺失、资产缺失、Session 未加载、契约不匹配、revision 不符、hash 不匹配分别落错误码。
- **不静默替换**：不静默填默认类别、不截断批量、不把未知类别混入已知类、不丢弃非法行、不静默归一化概率。
- **训练-推理一致性**：变换顺序、聚合 scope、窗口口径、缺失策略、周期对齐、分组口径必须与训练一致；模型包 README 标注依赖跨批次历史的特征与 scope。

### 12.2 `usesFutureRows` 一致性检查（v0.5 补充）

加载期核对 schema 与 manifest 标注是否一致：

- 静态可判定的未来行形态（`share.scope = batch` 等批量算子，读取同批兄弟行）→ manifest 必须声明 `usesFutureRows: true`，否则加载期 `CONFIG_INVALID`。
- `nearest` 的方向不由 schema 决定：默认仅取目标时间之前（含同时间戳，按稳定次序）的候选；manifest `usesFutureRows: true` 时纳入双向候选。因此 `nearest` 本身不构成静态未来行信号，不进上述静态判定。
- 反向纠误：manifest 标 `usesFutureRows: true`，但 schema 既无 `batch` share 也无 `nearest` 对齐（没有任何可解释未来行的形态）→ 加载期 `CONFIG_INVALID`；存在 `nearest` 对齐时，`true` 视为放开双向匹配的合法占用，不判误标。
- 无法静态判断的未来依赖，保守标记 `true`。
- 不一致 → `CONFIG_INVALID`。该字段是模型包契约的一部分，不是导出工具随意填写的 README 提示。

## 13. 并发、所有权与析构生命周期

- 同一 `TabularSession` 单飞：`load / predict / unload` 共享同一 admission/state machine，in-flight 为 0 才进入下一阶段。
- 不同会话对象互不干扰；共享 core Session 线程安全由 core 保证。
- **异步任务持有对象引用**：每个 `load/predict/unload` 异步操作持有必要 Native 对象引用，资源生命周期覆盖整个异步执行。
- **安全析构**：析构不得释放仍被异步任务使用的资源；即使 JS 已不持引用，析构路径也必须安全。不引入复杂异步队列。
- **unload 幂等语义**：显式调用 `unload()` 重复调用为幂等 no-op（已卸载再调用不抛 `NOT_LOADED`）；Native destructor 始终幂等清理，不向 JS 抛错。
- 张量所有权对齐 core：输入借用调用方缓冲、输出 core owned；跨线程 move-only，不拷贝。

## 14. 模型包完整性与交付物

### 14.1 manifest 完整性规则

```json
{
  "schemaRevision": "1",
  "schemaSha256": "…",
  "modelSha256": "…",
  "usesFutureRows": false,
  "assets": { "vocab/region.json": "…" }
}
```

- **hash 按文件原始字节计算**，避免 JSON 规范化歧义。
- `schemaSha256` 覆盖 `schema.json` 原始字节；`modelSha256` 加载时校验；schema 引用的所有词表/资产纳入 `assets`。
- 资产路径 canonical 检查 + 符号链接解析（§5.4）；物化到会话独占不可变缓存目录后再加载。
- 缺失 → `ASSET_MISSING`；不匹配 → `ASSET_HASH_MISMATCH`；manifest 缺失/JSON 错误/字段不全 → `MANIFEST_INVALID`。
- schemaSource 同时匹配 `schemaRevision` 与 `schemaSha256`；校验通过后把已验证 schema 复制进会话独占缓存，后续解析统一读该副本（§5.4）。
- `usesFutureRows` 与 schema 一致性按 §12.2 检查。

### 14.2 离线导出检查项

| 交付物 | 说明 |
|---|---|
| `model.onnx` | 导出推理模型（GBDT TreeEnsemble 或 MLP） |
| `schema.json` | 任务、时间列、calendar、特征 DAG、算子、窗口、变换、Input/Output 绑定、labels |
| `manifest.json` | revision、schema/model/资产 sha256、opset、导出框架、导出时间、精度、`usesFutureRows` |
| `vocab/` | 类别列 id 映射（按需） |

- 预处理（编码、标准化、分箱）固化进 ONNX 图或参数进 schema；不在端侧重算训练统计量。
- GBDT 导出 `zipmap=false`，输出为张量；记录实际输出 dtype/shape/类别轴。
- logits 在 `activation` 显式标注；已是概率标 `identity`。
- 模型 checker 通过；端侧 ORT opset/ML opset 在支持范围内。

### 14.3 M0 留存资产（v0.5 补充）

M0 保留以下原始数据，供后续 C++ golden fixtures 生成，不只依赖人工合成数据：

- 真实模型文件；
- 导出脚本；
- schema 与 manifest；
- 参考推理结果；
- 输入/输出 metadata；
- 两端测试日志；
- 性能分项计时（JS 构造对象 / Nitro 传参 / Native 解析与特征计算 / Tensor 构造 / ORT Run / 峰值内存，见 §15.1）。

## 15. 分期里程碑

| 阶段 | 目标 | 交付 / 验证 |
|---|---|---|
| **M0 Spike** | core 通路 + schema 可表达性 + 两层解耦 + 规模基线 | 真实导出模型：XGBoost classifier、LightGBM regressor、小 MLP（单/多输入、动态 batch）、单列二分类、类别编码案例；**同一语义特征两种 InputBinding 跑通**；核对输入输出名/dtype/shape/概率；两端 runtime 验 ML 算子；测 1k/10k/100k 行与 history 规模基线；留存 §14.3 资产。验收拆四条独立证据链（§15.1） |
| **M1 骨架** | 包结构与契约落地 | 模型包解析/manifest/路径安全、Nitro spec、Schema 三者一致性检查、错误码、Session 封装、Input/Output 绑定与 labels 校验；输入行须已是模型期望的数值标量（直读绑定，无 FeatureEngine 派生/编码），小 MLP classification/regression 跑通；派生算子、类别编码、history/窗口/`cast` 等未实现配置在加载期拒绝（README "M1 boundary"） |
| **M2-A 单行特征** | 单行派生、类别编码、变换管线 | 已落地：`difference` / `ratio` / `unit_price` / `time_component` 单行算子、分母 zero/negative 策略、特征级 `MissingSpec`（fixed/mean）回填、Cell 解析（null/空白/数值串/bool 拒绝）、词表编码/缺失 id、有序 `transform` 管线；host 逻辑回归 + 两端 fixture |
| **M2-B rows 窗口** | rows 窗口、分组、history、cumsum | 已落地：`rows` 窗口（`includeCurrent`/`minPeriods`/`insufficient`）、groupBy 分组、显式 history 拼接与 rowKey 重复校验、`cumsum`；增量和 + 单调队列、两栈 Welford 滑动方差、稳定 OLS 斜率。host 契约/数值单测覆盖；mean/min/max/variance/std（population + sample 模式）、分组 rolling mean 与 cumsum(none) 已端侧 Identity fixture 两端贯通 |
| **M2-C duration 与周期** | duration 窗口、yoy/mom 对齐、稳定统计 | 已落地：`duration` 日历区间窗口（`closed` right/left/both）、`yoy`/`mom` 周期对齐（calendar_period / same_calendar_position / nearest 容差）、重复与同距离候选处理。host 单测覆盖；duration 窗口与 mom/yoy/nearest/same_position（含分组 yoy/mom 与分组 nearest 容差对齐）已端侧 Identity fixture 两端贯通 |
| **M2-D 时间序依赖** | 特征级排序、share scope、time 轴、周期重置 | 已落地：timeColumn→sortBy→稳定序号排序底座、history 按目标行时间过滤、share `prefix`/`history_and_self`、`trend_slope` time 轴、`cumsum` day/month/quarter/year/week/fiscal_year 重置；`nearest` 默认仅过去候选，`usesFutureRows: true` 放开双向；DAG 依赖形态加载期校验（batch 输出不可被引用、跨类型拒绝）。host 单测覆盖；share `prefix`/`history_and_self`、time/index 轴 trend、cumsum month/week/fiscal_year 重置（含分组累计）已端侧 Identity fixture 两端贯通 |
| **M3 闭环** | xlsx 端到端 | 已落地：输出解析抽离为纯逻辑 TU `output_reader`（rank/batch 对齐、dtype、有限、`[0,1]`、概率和、argmax+label 映射，host 单测覆盖正向与拒绝路径）；概率和容差定值 `1e-2`；harness 接入真实模型 clf / clf_multi（双 binding）/ reg / reg_mlp / wide_reg 的 8 行批量逐行对拍、batch 顺序对齐，iOS 模拟器 + Android 真机两端实跑通过；xlsx 读表→推理→回写编排两端贯通；批量安全阀 part ① 输入总量闸 + part ④ 结果上界闸（占位阈值，见 §16）；两端规模基线（§15.1.1，4 列 / 32 列两宽度，多轮 median/p90 + JS 堆 + Android Native 内存 + native 四段计时 `lastRunTiming`）；工厂 `listProviders()` 设备探测与会话 `activeProviders()` IO 端点归因出口，非 CPU provider 两端探测与透传实跑（§16）；量化可行性评估与复核（§16.1）。**仍差**：批量生产阈值定值（part ② 出参拷贝/分组索引/聚合值已补静态观测，分组字符串仍固定系数高估；part ③ ORT scratch 静态不可上界、未建模，宽列大头尚未纳入预算）、长稳 p99（21/11 轮样本；扩展复测见 §15.1.1 增补）、分段内存峰值增量（`processMemory()` 瞬时快照 + feature/tensor/run 段间 RSS 净增量 `*RssBytes` 已落地；分段峰值与段内瞬时水位仍缺细粒度采样）与框架级 marshaling 占用拆分、节点级 EP 落位判定（端点归因已通，缺 profiling / EP 日志级证据）；8/64 列中间宽度 host fixture 已补、真机宽度基线与长稳多轮次回归仍缺，扩展模型族与 16+16 双 binding 已在 k62v1（最低配）与 2607DRA18C（高内存）两台真机复测（§15.1.1 增补）；流式小批路径见 §16.2 |
| **P1** | 深度模型评估 | TabTransformer/FT-Transformer/TabNet 体积、算子、真机 p99 |
| **P2** | 时序预测 / 有状态流式 / 路线 A | 时序预测（§16.4，引擎内滑窗、多协变量 `[N,L,F]`、direct 多步、MLP/线性头，设计已冻结，分期落地）；跨调用窗口状态生命周期与恢复语义（chunk 编排 / 桥接 / API 已接入，含 JS 侧分块 `processChunk` 与 native pull 式 `runStream`，Android 真机与 iOS 模拟器对拍均通过）；路线 A 全通用（任意第三方 ONNX + 下游配 schema）待 §3.0 硬缺口与深度族可行性有数据后再评估 |

M2 各子阶段用独立参考实现生成 golden fixtures 再验证 C++ 结果；窗口覆盖重复时间戳、缺失值、分组交错、周期边界、history/rows 拼接等情况，不只手工写几条断言。

### 15.1 M0 验收证据链与分项计时

M0 不再只记录端到端总耗时，验收拆成四条独立证据链：

| 证据链 | 必须证明 |
|---|---|
| ORT 通路 | Android / iOS 真实环境可加载并运行 TreeEnsemble 与 MLP |
| Binding 通路 | 单输入、多输入、动态 batch 的 metadata 与实际 Tensor 名/dtype/shape 一致 |
| Feature 解耦 | 同一份语义特征定义能通过不同 InputBinding 跑通 |
| 性能通路 | Record 跨 Nitro 边界、Native 特征计算、Tensor 构造、ORT Run 的耗时与峰值内存可分解 |

100k rows 基线必须分项记录，避免端到端变慢时无法定位瓶颈：

- JS 构造输入对象（`Array<Record<string, CellValue>>`）耗时；
- Nitro 参数传递（JS → C++ 序列化/反序列化）耗时；
- Native 解析与特征计算耗时；
- Tensor 构造耗时；
- ORT Run 耗时；
- 峰值内存。

> 当前输入是 `Array<Record<string, CellValue>>`，最大未知数未必是 ORT 推理，而可能是大量 JS 对象进入 Native 的成本；分项数据用于判断是否需要改列式 API（见 §16 备选）。

#### 15.1.1 规模基线实测（M3，harness `run bench`）

测量口径：回归 identity fixture（4 个连续 raw 列 `f0..f3`，单输入 `[N,4]` float32）；确定性合成行（无随机）；`Date.now()` 毫秒精度；每档 warm-up 后跑 **5 轮**，取 median / p90 / max。计时在 harness JS 侧完成，未改 tabular/core 原生层。JS 堆取引擎暴露的 heap gauge（Hermes，MB）；Native 内存 Android 走 `dumpsys meminfo`，iOS 模拟器走 host `ps` RSS。

**延迟（`predict` 端到端，ms）**

| 档位 | iOS 模拟器¹ median / p90 / max | Android 真机² median / p90 / max | JS 堆（Android / iOS） |
|---|---|---|---|
| 1,000 | 15–17 / 15–18 / 15–18 | 26–33 / 35–40 / 35–40 | 12.0 / 20.1 MB |
| 10,000 | 140–141 / 144–259 / 144–259 | 247–263 / 718–795 / 718–795 | 19.8 / 13.8–15.6 MB |
| 100,000 | 1423–1449 / 1461–1465 / 1461–1465 | 2453–2501 / 2514–2543 / 2514–2543 | 31.2–31.4 / 36.6–45.9 MB |
| 250,000 | — | 6996 / 7147 / 7147 | 57.6 / — MB |
| 500,000 | — | 13566 / 13734 / 13734 | 111.9 / — MB |

¹ iPhone 18 Pro simulator，iOS 27.2，两轮各 5 轮；模拟器跑在宿主 CPU，数值不代表量产机型延迟。
² k62v1 真机，arm64-v8a，约 3.8GB RAM（MemTotal 3960228 kB），Android 10；1k/10k/100k 三轮各 5 轮，250k/500k 各 5 轮单轮次；即当前目标**最低机型**，阈值定值以该机峰值内存余量为准。

**Native 四段计时出口（`session.lastRunTiming()`，ms）**

predict 内在 Native 侧埋三段 chrono，session 侧补一段 boundary，合成 `RunTiming { boundaryMs, featureMs, tensorMs, runMs, totalMs }`：`boundary` = Nitro 边界解包后的 Native row 转换（框架级 marshaling 不在此口径内）；`feature` = FeatureEngine 构造 + `compute`；`tensor` = `buildInputs`；`run` = `session->run`；`total` = 四段计时之和。`totalMs` 不是完整 `predict` 墙钟：输出解析、Prediction 结果对象转换、Nitro 返回对象编组与 Promise 开销均不在内；错误路径不写计时记录。RSS 快照读数本身落在相邻阶段计时区间之外，不给阶段耗时叠加采样开销。下表为各档**末轮** native 分段，括号外为 JS 端到端 median。

| 机型 / 宽度 | 档位 | JS median | boundary | feature | tensor | run | total(native) | JS 堆 |
|---|---|---|---|---|---|---|---|---|
| Android 4 列 | 1,000 | 30.0 | 2.58 | 8.89 | 0.45 | 0.67 | 12.59 | 18.1 MB |
| Android 4 列 | 10,000 | 251.0 | 24.41 | 97.74 | 4.38 | 3.28 | 129.81 | 22.6 MB |
| Android 4 列 | 100,000 | 2476.0 | 277.17 | 1094.73 | 47.13 | 101.34 | 1520.36 | 48.2 MB |
| Android 32 列 | 1,000 | 263.0 | 17.55 | 163.96 | 11.00 | 1.13 | 193.64 | 31.0 MB |
| Android 32 列 | 10,000 | 1875.0 | 188.32 | 920.52 | 61.36 | 4.53 | 1174.73 | 19.4 MB |
| Android 32 列 | 100,000 | 16787.0 | 1828.15 | 7725.27 | 685.36 | 58.76 | 10297.55 | 148.3 MB |
| iOS 4 列 | 1,000 | 18.0 | 2.41 | 9.01 | 0.58 | 0.11 | 12.11 | 8.9 MB |
| iOS 4 列 | 10,000 | 175.0 | 24.88 | 84.76 | 5.55 | 0.28 | 115.47 | 17.7 MB |
| iOS 4 列 | 100,000 | 1616.0 | 237.14 | 825.78 | 52.61 | 1.86 | 1117.40 | 38.7 MB |
| iOS 32 列 | 1,000 | 109.0 | 17.04 | 51.54 | 4.47 | 0.09 | 73.14 | 44.4 MB |
| iOS 32 列 | 10,000 | 1082.0 | 168.89 | 524.14 | 74.06 | 0.17 | 767.26 | 26.6 MB |
| iOS 32 列 | 100,000 | 10880.0 | 1712.97 | 5532.20 | 458.00 | 2.34 | 7705.51 | 98.5 MB |

**分段归因（两端一致）**：100k 档的主要耗时落在 `feature` 段（FeatureEngine / Native 解析），`run`（ORT 推理）占比很小；宽列放大主要落在 `feature` 与 `boundary` 段。这回应了"瓶颈在 JS 跨 Nitro、Native FeatureEngine 还是 ORT"的疑问：当前 fixture 下不是 ORT Run。boundary 段含 Native row 转换，框架级 JS↔Native marshaling 成本仍不在此口径内，列式输入 API 的取舍需另测跨边界编组成本。

**内存（Android 真机 `dumpsys meminfo`）**

| 阶段 | Total PSS | Native Pss | Native HeapAlloc |
|---|---|---|---|
| 基线（冷启动 + 既有 fixture） | 204 MB | 76 MB | 94 MB |
| 峰值（100k 推理） | 394 MB | 222 MB | 202 MB |
| 峰值（250k 推理，两轮取高） | 633 MB | 427 MB | 403 MB |
| 峰值（500k 推理） | 928 MB | 775 MB | 661 MB |
| 稳态（100k 多轮后） | 270 MB | 98 MB | 136 MB |
| 稳态（500k 跑完回收后） | 428 MB | 117 MB | 149 MB |
| 峰值（100k × 32 列宽列推理，过程采样区间） | — | — | 654–814 MB |
| 稳态（100k × 32 列跑完回收后） | — | — | ~157 MB |

iOS 模拟器 host RSS：563 MB → 稳态 ~367 MB。模拟器 RSS 含共享框架镜像，**不能作为真机内存水位**，仅观察方向。

**稳定性观察**：

- 5 轮 ×（Android 3 次 / iOS 2 次）均无崩溃、OOM、超时；100k 返回行数逐轮一致。
- 250k / 500k 在最低机型各跑 5 轮，未崩溃、未被 LMK 杀死、返回行数一致；但 500k 峰值 Total PSS 已达 928MB、Native HeapAlloc 661MB，在 3.8GB RAM 机型上余量已小，不视为宽松可行档位。
- 100k 延迟方差小（median 贴近 p90）；10k 的 p90 抬高来自首轮冷缓存 / JIT，复跑后回落至贴近 median。
- Android Native 堆多轮后稳定在稳态水位，无持续爬升迹象（100k 临时 tensor/scratch 在 predict 后释放）；250k/500k 每轮峰值后回落至稳态水位，未见跨轮次累积。

**可观测段与缺口（与 §15.1 六段分解对照）：**

- JS 侧可观测：JS 构造输入对象、`predict` 端到端（含 Nitro 传参 → Native 解析特征 → Tensor 构造 → ORT Run → 输出回传）、JS 堆。
- **已落地**：Native 侧 boundary / feature / tensor / run 四段计时经 `lastRunTiming()` 出口（见上表）；轻量时钟出口，不构成 profiler。端内进程级 RSS 观测出口 `session.processMemory()` 返回 `ProcessMemoryInfo { rssBytes, source, available }`：Apple 读 `mach_task_basic_info` `resident_size`，Linux/Android 读 `/proc/self/status` VmRSS；该接口为 `noexcept`，Linux 分支的 ifstream/string 分配在内存紧张时若抛 `std::bad_alloc` 等异常，内部捕获后回落 `available=false`、`source="unavailable"`，不终止进程。平台读不到时同样返回不可用。该读数是进程级瞬时 RSS，观测-only，**口径独立于外部 `dumpsys meminfo` PSS / HeapAlloc**，两套口径不并入同一张基线表。
- **仍缺口**：① Nitro 框架级 marshaling（JS 对象 ↔ Native 编组）成本不在 boundary 口径内，属框架行为，端内无法单独拆分；② 分段 RSS 净增量已落地：`lastRunTiming()` 带 `featureRssBytes`/`tensorRssBytes`/`runRssBytes`，在 feature/tensor/run 段前后各读一次进程 RSS 取 `after - before`，观测-only、可负、为进程级净变化而非段内分配，平台读不到时三段归零；boundary 段在 session 编组层、engine 不可达，不挂 RSS 增量；分段**峰值**（非净增量）与段内瞬时水位仍需细粒度采样，当前只有段间两点。端内三段为同步执行、段内无回调钩子，`run` 段是 ORT 黑盒，无法在段内反复取峰；PSS 与 native HeapAlloc 跨平台端内不可齐（Linux 可由 smaps 取 PSS，Apple 无对应接口；HeapAlloc 仅外部 `dumpsys meminfo` 口径），故段内分段峰值 / PSS / HeapAlloc 归外部 harness 整批轮询采样，端内不补段内插桩、不把进程级读数当分段峰值；③ 分段计时只覆盖当前线性 predict，不含长稳 / p99。端内 PSS/RSS 口径与外部 `dumpsys meminfo` 不一致，两套口径并存会混基线，故分段增量与成熟 profiler 留作独立观测任务。这些作为后续独立性能任务，不在 M3 闭环内仓促引入一套成熟 profiler。

**阈值评估（A1）**：最低机型（k62v1，3.8GB RAM）实测峰值随档位：4 列 100k Total PSS 394MB / Native HeapAlloc 202MB；250k 633MB / 403MB；500k 928MB / 661MB。**宽列 32 列 100k** Native HeapAlloc 过程采样 654–814MB（回收后 ~157MB）——同一 100k 行，宽度从 4 列升到 32 列，Native 峰值放大数倍，证实行数闸单独不足以约束内存。500k 勉强跑通但余量已小；粗估外推 1M 行（4 列）Total PSS 接近或超过 1.7GB、Native HeapAlloc 超 1.1GB，超出端侧宽松可行范围，占位 1M 行不是内存安全上限。

**稳定性 ≠ 容量安全**：本轮五轮无崩溃、LMK 杀死或返回行数异常，仅证明这组 workload 能稳定跑完；容量安全（其他应用占用内存、系统状态变化、输入宽度增加时是否仍有余量）尚未验证。容量预算应同时计入**稳态水位**与**峰值增量**，不能只看单次推理峰值：500k 回收后稳态 Total PSS 428MB / Native HeapAlloc 149MB，临时分配确实回落，但稳态仍高于冷启动基线（204MB / 94MB）。

**增长模型证据强度**：4 列 fixture 下 100k→500k（5× 行）内存表现为明显的规模相关增长（Native Pss 222→775、HeapAlloc 202→661、JS 堆 31→112MB）；本轮补了 4 列 vs 32 列的宽度对照（100k 宽列 HeapAlloc 654–814MB），但仍仅两档宽度、单机型、单模型族、三五个档位，不足以确定不同输入宽度下的内存增长模型或复杂度规律，不在此推导严格线性 / 超线性系数。

**生产阈值仍不定值**：part ② 定长槽、出参拷贝、分组索引/聚合值已出观测上界（分组字符串仍固定系数高估），part ③ ORT 临时分配静态不可上界、尚未纳入预算估算，当前 part ①+④ 上界仍不能覆盖宽列实测大头（100k×32 的 Native 峰值主要落在未建模的中间数据段）；旧基线时点仅单机型、两档宽度、单模型族（树 / MLP 分类 / 回归 / 多分类 / 宽列）、5 轮样本，多 binding 仅 clf_multi 一条（后续 Android 真机复验 OK）。扩展模型族 / 双 binding / 双机型复测见上方 §15.1.1 增补；其后 iolite 高内存机已补中间宽度规模档与长稳探针（见末轮增补），最低配 k62v1 的 8/32/64 列规模档已在 #315 补测至 100k（见 #315 增补）；跨机型长稳 p99 已随 k62v1 / iolite 各 150 轮同口径复测覆盖（见 §15.1.1 跨机型对比表）。安全阀保持 fail-closed，part ③ 经离线 protobuf 工具链建模或机型档位 lump-sum 预留定值后，结合目标机型稳态水位、峰值内存余量与特征宽度定值。当前 1M 占位不会误拦已测档位；基线不构成容量或延迟承诺。

#### 15.1.1 增补：扩展模型族 / 双 binding / 新机型复测（harness 真机）

> 本节为后续在另一台真机上的扩展复测，与上方 k62v1（最低机型，3.8GB）基线分开记录，不并入旧表。

**机型**：`2607DRA18C`（product iolite，小米），Android 16，arm64-v8a，MemTotal 11.67GB（约 12GB RAM，**高内存机型，不是最低机型**，峰值余量不代表 k62v1 级别设备）。

**延迟（`predict` 端到端，ms；harness JS 侧计时，合成确定性行）**

窄列 4 列（21 轮）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 14.0 | 23.0 | 32.0 | 32.0 | 12.5 MB |
| 10,000 | 62.0 | 74.0 | 343.0 | 343.0 | 15.4 MB |
| 100,000 | 528.0 | 547.0 | 673.0 | 673.0 | 42.7 MB |

宽列 32 列（11 轮）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 45.0 | 48.0 | 48.0 | 48.0 | 14.3 MB |
| 10,000 | 419.0 | 432.0 | 557.0 | 557.0 | 29.1 MB |
| 100,000 | 4196.0 | 4305.0 | 4341.0 | 4341.0 | 149.7 MB |

**Native 四段计时（末轮，ms）**

| 宽度 | 档位 | boundary | feature | tensor | run | total(native) |
|---|---|---|---|---|---|---|
| 4 列 | 1,000 | 7.99 | 23.67 | 0.77 | 0.25 | 32.68 |
| 4 列 | 100,000 | 90.24 | 227.42 | 7.72 | 3.42 | 328.80 |
| 32 列 | 10,000 | 76.94 | 213.30 | 7.28 | 0.72 | 298.24 |
| 32 列 | 100,000 | 963.92 | 2123.75 | 79.71 | 6.37 | 3173.74 |

宽列 100k 大头仍落在 `feature`（2123ms）与 `boundary`（964ms），`run`（ORT 推理）仅 6.37ms，与两端既有归因一致：瓶颈不是 ORT Run。

**内存（`dumpsys meminfo`，采样间隔 2s，采样点上界）**

| 阶段 | Total PSS | Native Pss | Native HeapAlloc |
|---|---|---|---|
| 冷启动基线 | 91.7 MB | 12.5 MB | 17.4 MB |
| 窄列阶段峰值（100k，4 列） | ~478 MB | ~270 MB | 268 MB |
| 宽列阶段峰值（100k，32 列） | 1408 MB | 1078 MB | 1014 MB |
| 稳态（宽列跑完回收后） | 838 MB | 508 MB | 196 MB |

宽列 100k 过程中 Native HeapAlloc 在 ~190MB ↔ ~1014MB 间逐轮跳变，峰值为采样点捕获；跑完回收后 HeapAlloc 回落至 196MB，未见跨轮次累积，但 Native Pss 常驻 508MB（含未归还 OS 的堆块与共享映射）。

**扩展模型族（真机全绿，8 行批量对拍 label / 概率 / 回归值）**

- 回归：`lin_reg`（LinearRegression）、`knn_reg`（KNeighborsRegressor, k=5）、`gbm_reg`（GradientBoostingRegressor, depth 3）、`svr`（SVR）。
- 分类：`log_reg`（LogisticRegression）、`knn_clf`（KNeighborsClassifier, k=5）、`gnb`（GaussianNB）、`svc`（SVC, probability=True）。
- 多 binding：`wide_multi`（32 特征拆成两个 `[N,16]` binding，图头 `Concat(axis=1)` 还原）。
- 既有用例未退化：clf / clf_multi / xgb_clf / sig_clf / reg / reg_mlp / lgb_reg / wide_reg / static_reg / static_clf（单行 + 两行拒绝）/ xlsx / EP。

**样本量与口径限制**：

- bench 样本量 21 轮（窄列）/ 11 轮（宽列），此样本量下 p99 贴近 max，**长稳 p99（多会话、长轮次、跨机型）仍属后续独立任务**，本表 p99 不代表量产长尾延迟。
- 内存采样间隔 2s，峰值为采样点上界，非逐轮细粒度；仅 12GB 高内存机型，宽列 100k 峰值不能外推到最低机型。
- 宽度真机基线覆盖为 4 列 / 32 列单 binding + 32 列双 binding（16+16）；8 列 `wide8_reg`、64 列 `wide64_reg` 中间档已补 host fixture 并在两台 Android 真机 + iOS 模拟器完成 8 行批量对拍 OK（见下方本轮复测小节），8 / 64 列规模档延迟 / 内存基线已在 iolite 高内存机补测（见 §15.1.1 末轮增补），最低配 k62v1 的 8/32/64 列规模档已在 #315 补测至 100k（见 §15.1.1 #315 增补）。`gbm_clf`（无内部概率张量可重绑）、tree_clf（RF，与 MLP 同族重复）本轮未补。
- 新族模型为 sklearn 导出的小模型，规模与真实生产模型族的分布差距不在本轮覆盖范围。

#### 15.1.1 增补：最低配 k62v1 复测（扩展族 / 双 binding / p99）

> 在上方 2607DRA18C 复测后，又在最低配机型 k62v1 上复跑同一套扩展用例与 bench，验证低内存边界。与上方高内存机型数据分开记录。

**机型**：`k62v1_6c`（product `k62v1_64_bsp`），Android 10，arm64-v8a，MemTotal 3.96GB（**当前最低配目标机型**，与 §15.1.1 旧基线同一台）。

**延迟（`predict` 端到端，ms；harness JS 侧计时，合成确定性行）**

窄列 4 列（21 轮）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 30.0 | 68.0 | 78.0 | 78.0 | 15.6 MB |
| 10,000 | 423.0 | 468.0 | 1477.0 | 1477.0 | 14.0 MB |
| 100,000 | 2489.0 | 2590.0 | 3457.0 | 3457.0 | 34.7 MB |

宽列 32 列（11 轮）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 239.0 | 309.0 | 311.0 | 311.0 | 45.2 MB |
| 10,000 | 1708.0 | 1814.0 | 1865.0 | 1865.0 | 28.6 MB |
| 100,000 | 14390.0 | 14636.0 | 14938.0 | 14938.0 | 149.4 MB |

宽列 100k 末轮 native 分段（ms）：boundary 1760.48 / feature 6192.51 / tensor 359.38 / run 33.44 / total 8345.81；大头仍在 feature 与 boundary，run（ORT 推理）占比小，与两端既有归因一致。

**内存（`dumpsys meminfo`，采样间隔 2s，采样点上界）**

| 阶段 | Total PSS | Native Pss | Native HeapAlloc |
|---|---|---|---|
| 窄列阶段峰值（100k，4 列） | 390.4 MB | 211.8 MB | 90.7 MB |
| 宽列阶段峰值（100k，32 列） | 1078.5 MB | 783.7 MB | 173.3 MB |
| 结束态稳态（宽列 100k 跑完回收后） | 487.1 MB | 139.0 MB | 11.8 MB |

宽列 100k 过程中 Total Pss / Native Pss 随多轮分配-回收在 470MB ↔ 1078MB 间震荡；全程**未被 LMK 杀死、无 OOM、无原生崩溃**，进程始终存活。结束态 HeapAlloc 回落到 11.8MB，Native Pss 常驻 139MB（含未归还 OS 的堆块与共享映射）。

**结果与边界**：

- 扩展族 9 个（lin_reg / knn_reg / gbm_reg / svr / log_reg / knn_clf / gnb / svc / wide_multi）在 k62v1 全部对拍 OK；既有 clf / clf_multi / xgb / sig / reg / reg_mlp / lgb / wide_reg / static（单行 + 两行拒绝）/ xlsx / EP 不退化。
- 与旧 k62v1 基线量级吻合：窄列 100k median 2489ms（旧 2453–2501ms）；宽列 100k median 14390ms（旧 16787ms）、JS 堆 149.4MB（旧 148.3MB）。
- 宽列 100k 在 3.8GB 机型余量已有限；250k 三宽度与 8×500k 已在 #317 探界跑通（见 §15.1.1 #317 增补），32×500k 已在 #319 跑通、64×500k 被 LMK 回收（见 §15.1.1 #319 增补），1M 不视为内存安全上限。8 / 32 / 64 列规模档（1k/10k/100k）延迟 / 内存基线已在 #315 补齐至 100k（见 §15.1.1 #315 增补）。

#### 15.1.1 增补：RSS 净增量出口端侧复测 + 8/64 列对拍（双 Android 真机 + iOS 模拟器）

> 本轮为 `featureRssBytes` / `tensorRssBytes` / `runRssBytes` 三段 RSS 净增量出口（§15.1.1 可观测段②）在端侧的可见性复测，并在同一套 harness 上复跑双机型 + iOS 模拟器全量用例与规模 bench。与上方历史基线分开记录，不并入旧表。

**机型**：`k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB，最低配）；`2607DRA18C`（product iolite，Android 16，arm64-v8a，MemTotal 11.67GB，高内存机型，峰值余量不外推最低配）；iPhone 18 Pro 模拟器（宿主 CPU，数值不代表量产机型延迟）。

**延迟（`predict` 端到端，ms；窄列 21 轮 / 宽列 11 轮，JS 侧计时，确定性合成行）**

| 机型 | 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| k62v1 | 4 列 | 1,000 | 48.0 | 56.0 | 66.0 | 66.0 | 18.6 MB |
| k62v1 | 4 列 | 10,000 | 396.0 | 459.0 | 1379.0 | 1379.0 | 10.5 MB |
| k62v1 | 4 列 | 100,000 | 2550.0 | 2699.0 | 2739.0 | 2739.0 | 43.3 MB |
| k62v1 | 32 列 | 1,000 | 302.0 | 312.0 | 332.0 | 332.0 | 38.3 MB |
| k62v1 | 32 列 | 10,000 | 1692.0 | 1720.0 | 2054.0 | 2054.0 | 22.2 MB |
| k62v1 | 32 列 | 100,000 | 14251.0 | 14691.0 | 14734.0 | 14734.0 | 149.9 MB |
| iolite | 4 列 | 1,000 | 16.0 | 21.0 | 27.0 | 27.0 | 15.4 MB |
| iolite | 4 列 | 10,000 | 59.0 | 64.0 | 361.0 | 361.0 | 12.0 MB |
| iolite | 4 列 | 100,000 | 533.0 | 546.0 | 719.0 | 719.0 | 35.1 MB |
| iolite | 32 列 | 1,000 | 45.0 | 48.0 | 49.0 | 49.0 | 11.3 MB |
| iolite | 32 列 | 10,000 | 420.0 | 447.0 | 593.0 | 593.0 | 28.9 MB |
| iolite | 32 列 | 100,000 | 4113.0 | 4499.0 | 4903.0 | 4903.0 | 149.9 MB |
| iOS 模拟器 | 4 列 | 1,000 | 15.0 | 16.0 | 17.0 | 17.0 | 13.2 MB |
| iOS 模拟器 | 4 列 | 10,000 | 146.0 | 159.0 | 160.0 | 160.0 | 16.1 MB |
| iOS 模拟器 | 4 列 | 100,000 | 1430.0 | 1508.0 | 2502.0 | 2502.0 | 63.7 MB |
| iOS 模拟器 | 32 列 | 1,000 | 102.0 | 112.0 | 117.0 | 117.0 | 70.2 MB |
| iOS 模拟器 | 32 列 | 10,000 | 989.0 | 1006.0 | 1015.0 | 1015.0 | 29.6 MB |
| iOS 模拟器 | 32 列 | 100,000 | 10240.0 | 10604.0 | 10766.0 | 10766.0 | 100.4 MB |

三台延迟量级与既有增补段吻合；宽列 100k 大头仍落在 `feature` / `boundary`，`run`（ORT 推理）占比小。iolite 宽列 100k 末轮 JS 堆首轮观测 222.3MB、二轮 149.9MB，差异来自轮次 GC / 分配回收状态，不作跨轮次稳态对比。

**内存峰值（采样间隔 2s，采样点上界）**

| 机型 | 口径 | Total / 进程 RSS 峰值 | Native Pss 峰值 | Native HeapAlloc 峰值 | 跑完稳态 |
|---|---|---|---|---|---|
| k62v1 | dumpsys meminfo | 1134 MB | 791 MB | 834 MB | Native Pss ~156 MB |
| iolite | dumpsys meminfo | 1426 MB | 1060 MB | 1023 MB | HeapAlloc ~203 MB |
| iOS 模拟器 | host `ps` RSS（含共享框架镜像） | 1226 MB | — | — | ~422 MB |

- 两台 Android 全程未被 LMK 杀死、无 OOM、无原生崩溃，进程始终存活；宽列 100k 多轮分配-回收后 HeapAlloc 回落，未见跨轮次累积。
- iOS 模拟器 RSS 含共享框架镜像，**不能作为真机内存水位**，仅观察方向；与 Android `dumpsys` PSS / HeapAlloc 口径不并入同一张表。

**RSS 净增量出口端侧可见性**：三段 `featureRssBytes` / `tensorRssBytes` / `runRssBytes` 在三台端侧均可读取、无类型/编组报错；读数为段间进程级净变化（`after − before`），**可负**（OS 归还或其他线程释放导致净下降），不是段内累计分配。观测样例：

- k62v1：4 列 100k `feature` +1108KB / `run` −3160KB；宽列 10k `feature` +11560KB。
- iolite：宽列 1k `feature` −18756KB；宽列 10k `feature` −636KB / `run` +44KB；4 列 100k `feature` +1964KB / `run` +392KB。
- iOS 模拟器：宽列 100k 一轮 `feature` +15296KB / `tensor` +12512KB / `run` +6304KB；二轮 `feature` −44784KB / `tensor` −7968KB / `run` +7296KB。
- 小批次增量低于采样精度时三段归零，属正常口径；`boundary` 段在 session 编组层、engine 不可达，不挂 RSS 增量。

**8 / 64 列中间宽度对拍**：`wide8_reg`（8 特征）、`wide64_reg`（64 特征）在两台 Android 真机与 iOS 模拟器均 8 行批量对拍 OK（label / 回归值与 reference 一致）。

**8 / 32 / 64 列规模档（iOS 模拟器趋势，不进生产基线）**：harness `bench-wide` 已参数化为 8 / 32 / 64 三模型 × 1k / 10k / 100k 档，iPhone 18 Pro 模拟器（宿主 CPU）两轮复跑全绿、无崩溃 / OOM。100k 行延迟随列数近线性放大（median，ms）：x8 2.90s → x32 10.85s → x64 21.43s；100k JS 堆 86.0 / 68.1 / 151.6 MB。模拟器跑在宿主 CPU、内存含共享框架镜像，**数值不代表量产机型**，仅观察宽度方向；真机 8/32/64 列规模档已在 iolite 高内存机补测（§15.1.1 末轮增补），最低配 k62v1 同档规模档已在 #315 补测至 100k（§15.1.1 #315 增补）。

**长稳（iOS 模拟器趋势，不进生产基线）**：`run stable` 探针单会话 50 轮 10k 行 median 149.0 / p99 209.0 / max 209.0 ms、堆 44.0MB；5 次会话 create / load / predict / unload 循环首末轮 median 持平 150.0ms，未见跨会话延迟爬升，结束态堆 109.7MB。真机长稳 p99（多会话、长轮次、跨机型长尾）仍属后续独立任务，模拟器样本不代表量产长尾。

**宽列 / 长稳复测（iOS 模拟器，2026-12-29，不进生产基线）**：复测环境 iPhone 18 Pro 模拟器（宿主 Apple Silicon CPU，非量产机型），harness `bench-wide` / `run stable`，宽列主档 11 轮、stress 探界 3 轮，JS 侧 `Date.now()` 毫秒计时，JS 堆为 `performance.memory` 口径；代码基线 HEAD `06ec336`。模拟器跑在宿主 CPU、内存含共享框架镜像，**数值仅用于观察宽度 / 趋势方向，不构成量产延迟或内存基线**；JS 堆是链路跨档累积快照、含前序档位残留，不作为单 session 水位。

宽列主档（`predict` 端到端，median / p90 / p99 / max ms；JS 堆 MB）：

| 宽度 | 行数 | median | p90 | p99 | max | JS 堆 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 列 | 1,000 | 19.0 | 20.0 | 21.0 | 21.0 | 7.3 |
| 8 列 | 10,000 | 195.0 | 205.0 | 209.0 | 209.0 | 15.6 |
| 8 列 | 100,000 | 2055.0 | 2197.0 | 2409.0 | 2409.0 | 49.9 |
| 32 列 | 1,000 | 73.0 | 74.0 | 94.0 | 94.0 | 283.0 |
| 32 列 | 10,000 | 741.0 | 780.0 | 980.0 | 980.0 | 408.8 |
| 32 列 | 100,000 | 7754.0 | 8000.0 | 8059.0 | 8059.0 | 286.4 |
| 64 列 | 1,000 | 147.0 | 154.0 | 157.0 | 157.0 | 678.4 |
| 64 列 | 10,000 | 1467.0 | 1605.0 | 1660.0 | 1660.0 | 398.1 |
| 64 列 | 100,000 | 15494.0 | 15949.0 | 16208.0 | 16208.0 | 506.7 |

stress 探界（3 轮短样本，median / p90 / p99 / max ms；JS 堆 MB）：

| 宽度 | 行数 | median | p90 | p99 | max | JS 堆 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 列 | 250,000 | 5006.0 | 5116.0 | 5116.0 | 5116.0 | 182.7 |
| 8 列 | 500,000 | 10343.0 | 10467.0 | 10467.0 | 10467.0 | 276.3 |
| 32 列 | 250,000 | 19228.0 | 20596.0 | 20596.0 | 20596.0 | 287.2 |
| 32 列 | 500,000 | 41307.0 | 41771.0 | 41771.0 | 41771.0 | 666.7 |
| 64 列 | 250,000 | 38583.0 | 39439.0 | 39439.0 | 39439.0 | 510.5 |
| 64 列 | 500,000 | 81426.0 | 83167.0 | 83167.0 | 83167.0 | 1135.9 |

长稳（`run stable`，窄列 4 列 `reg`，确定性合成行）：

- 单会话 50 轮 ×10k：median 107.5 / p99 169.0 / max 169.0 ms（summary 未记 p90）；结束态堆 1271.6MB 为全链路累积峰值，非单会话水位。
- 多会话 5 次 create / load / predict / unload：首末轮 median 108.0 → 105.0 ms，无跨会话延迟爬升，堆 71.3MB。
- **长轮次 150 轮 ×10k**：median 109.0 / p90 122.0 / p99 179.0 / max 274.0 ms，堆 478.2MB；150 轮样本下 p99 脱离 max 一档（179 < 274），与 k62v1 真机长轮次口径一致。
- **大批量 20 轮 ×100k**：median 1098.0 / p90 1219.0 / p99 1322.0 / max 1322.0 ms，堆 179.0MB；20 轮属短样本，p99≈max，仅观测跨轮堆累积，不代表大批量长尾 p99。

100k median 随列数近线性放大（x8 2.06s → x32 7.75s → x64 15.49s），方向与上轮模拟器趋势一致；两轮瞬时宿主负载不同，不做延迟优劣归因。进程全程存活，模拟器内无原生崩溃 / OOM。

**扩展模型族三端对拍（本轮新增 7 族）**：本机 `skl2onnx` 导出的小模型，经既有输出重绑 / host 参考值 / 有限性与 `[0,1]` / 概率和校验后入 harness，在 k62v1（Android 10，3.96GB）、iolite（Android 16，11.67GB）、iPhone 18 Pro 模拟器三台 8 行批量对拍全部 OK，既有族不退化：

- 回归：`histgbm_reg`（HistGradientBoostingRegressor）、`et_reg`（ExtraTreesRegressor）、`ridge`（Ridge）、`elastic_net`（ElasticNet）。
- 分类：`histgbm_clf`（HistGradientBoostingClassifier）、`et_clf`（ExtraTreesClassifier）、`bern_nb`（BernoulliNB）、`gbc_clf`（GradientBoostingClassifier, zipmap=False）、`multinomial_nb`（MultinomialNB, 非负词袋样本）。
- 断言口径：回归值 `|pred − want| ≤ 1e-2·max(1,|want|)`；分类 `classIndex` 全等 + 概率逐元素 1e-2 容差 + 多列概率和 ≈ 1（1e-2）。
- 原 §16.3 暂缓两族已落地：GBC 默认 `zipmap=True` 时概率张量为 `proba_output`、下游 ZipMap 包成 seq(map)，既有按 `probabilities` 查找的重绑找不到；改用 `zipmap=False` 导出后 Identity 把概率张量改名 `probabilities` 输出 `[N,2]`，既有重绑链路直接复用，无需改节点名或同步 ZipMap。MNB 必须非负输入，另用 clip 到零的独立非负样本（连续列非负、非严格整数计数），既有重绑复用；两族 k62v1 Android 真机与 iPhone 18 Pro 模拟器 8 行批量对拍 OK，既有族不退化。
- 口径限制：均为 sklearn 导出的小模型，规模与真实生产模型族分布的差距不在本轮覆盖范围；仅 8 行对拍，未进规模 bench，不代表量产延迟 / 内存水位。

**EP 归因复测**：Android 探测到 CPU / XNNPACK / NNAPI（无 QNN），iOS 模拟器探测到 CPU / XNNPACK / CoreML（无 NNAPI）；XNNPACK / NNAPI / CoreML 偏好加载后 8 行回归预测 OK，`activeProviders()` 端点归因均回落 `CPUExecutionProvider`，与既有"端点归因 ≠ 节点落位"口径一致。

**样本量与口径限制**：bench 21 轮（窄列）/ 11 轮（宽列），此样本量下 p99 贴近 max，长稳 p99（多会话、长轮次、跨机型）仍属后续独立任务；内存峰值为 2s 间隔采样点上界，非逐轮细粒度；仅覆盖当前 spike 模型族与两档宽度（4 / 32 列）+ 8 / 64 列对拍，多 binding 除 `wide_multi`（16+16）外覆盖有限；量化（INT8 / FP16）真机验证未开放。

#### 15.1.1 增补：iolite 高内存机补测（250k/500k 容量档 + 8/32/64 列规模档 + 长稳）

> 本轮在 `2607DRA18C`（product iolite，Android 16，arm64-v8a，MemTotal 11.67GB，**12GB 高内存机型**）补齐此前缺的窄列容量高档位、8/64 列宽度规模档与长稳探针。与上方历史基线分开记录；该机峰值余量**不外推**到 k62v1（3.8GB）级别最低配机型。

**延迟（`predict` 端到端，ms；harness JS 侧计时，确定性合成行）**

窄列 4 列回归（21 轮；250k/500k 降为 5 轮短样本）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 8.0 | 28.0 | 34.0 | 34.0 | 15.1 MB |
| 10,000 | 57.0 | 65.0 | 448.0 | 448.0 | 11.2 MB |
| 100,000 | 534.0 | 568.0 | 830.0 | 830.0 | 44.4 MB |
| 250,000 | 1320.0 | 1356.0 | 1356.0 | 1356.0 | 63.3 MB |
| 500,000 | 2753.0 | 2804.0 | 2804.0 | 2804.0 | 120.1 MB |

宽列回归（11 轮，8 / 32 / 64 列单 binding）：

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 8 列 | 1,000 | 12.0 | 13.0 | 14.0 | 14.0 | 124.1 MB |
| 8 列 | 10,000 | 117.0 | 135.0 | 495.0 | 495.0 | 153.9 MB |
| 8 列 | 100,000 | 1137.0 | 1142.0 | 1206.0 | 1206.0 | 67.6 MB |
| 32 列 | 1,000 | 47.0 | 51.0 | 52.0 | 52.0 | 78.2 MB |
| 32 列 | 10,000 | 476.0 | 517.0 | 796.0 | 796.0 | 36.3 MB |
| 32 列 | 100,000 | 4506.0 | 4598.0 | 4605.0 | 4605.0 | 223.5 MB |
| 64 列 | 1,000 | 90.0 | 96.0 | 99.0 | 99.0 | 104.7 MB |
| 64 列 | 10,000 | 916.0 | 936.0 | 1027.0 | 1027.0 | 86.5 MB |
| 64 列 | 100,000 | 11765.0 | 11846.0 | 12090.0 | 12090.0 | 269.4 MB |

100k 行延迟随列数近线性放大（median，8→32→64 列：1.14s → 4.51s → 11.77s）；宽列大头仍落在 `feature` / `boundary`，`run`（ORT 推理）占比小，与既有归因一致。

**内存（`dumpsys meminfo`，采样间隔 2s，采样点上界）**

| 阶段 | Total PSS | Native Pss | Native HeapAlloc |
|---|---|---|---|
| 窄列 500k 推理峰值（4 列） | ~1.45 GB | — | ~1.02 GB |
| 宽列 64 列 100k 推理峰值（全程峰值） | ~3.06 GB | ~2.59 GB | ~2.54 GB |
| 宽列跑完回收后稳态 | ~1.45 GB | ~846 MB | ~287 MB |

宽列 64 列 100k 在 12GB 机跑通、未被 LMK 杀死、无 OOM / 原生崩溃，HeapAlloc 跑完回落至 ~287MB，未见跨轮次累积；但 3.06GB PSS / 2.54GB HeapAlloc 的水位**不能外推**最低配机型。宽列 250k / 500k 高档探界结果见下。

**宽列 250k / 500k 探界（iolite 12GB，高档短轮次：8 / 32 列 5 轮、64 列 2 轮；32×500k、64×500k 未排，250k 已失败）**

| 宽度 | 档位 | 结果 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 8 列 | 250,000 | OK | 2497.0 | 2696.0 | 2696.0 | 2696.0 | 87.5 MB |
| 8 列 | 500,000 | OK | 6146.0 | 6311.0 | 6311.0 | 6311.0 | 265.1 MB |
| 32 列 | 250,000 | FAIL `std::bad_alloc` | — | — | — | — | — |
| 64 列 | 250,000 | FAIL `std::bad_alloc` | — | — | — | — | — |

- 上限：该机宽列 **8 列可到 500k**；**32 / 64 列上限落在 100k–250k 之间**。32×250k 段 HeapAlloc 峰 ~7.50GB、64×250k 段峰 ~5.36GB；探界全程 Total PSS 峰 ~6.21GB / Native Pss ~5.47GB / HeapAlloc ~7.50GB。
- `std::bad_alloc` 为原生堆分配失败，被 JS 桥接捕获记为 FAIL；进程**未被 LMK 杀死、未原生崩溃**，与被系统杀掉不同。输入 tensor buffer 仅数十 MB（32×250k float32 ~32MB、64×250k ~64MB），大头落在 ORT scratch 与中间缓冲（part③，静态不可上界）；是否存在可优化的高估预留留待后续分析。
- 口径限制：高内存机探界水位**不外推**最低配 k62v1；32 / 64 列在最低配机型的上限只会更低。

#### 15.1.1 增补：iolite 升级 Android 17 后全链复测（最新代码基线）

> 本机 `2607DRA18C`（iolite，arm64-v8a，MemTotal 11.67GB）由 Android 16 升级至 **Android 17** 后复测；代码基线已含 #292（消除无 history combined 重复拷贝）、#293（列式输入、消除逐行 map 编组）、#307（无 history 路径消除 FeatureMatrix 二次拷贝）。全链自动回归（derived / 真实模型 / 静态 / xlsx / providers / bench / bench-wide / stable）全 OK，无 `std::bad_alloc`、无原生崩溃、进程未被 LMK 杀死。本轮仅采集 harness JS 侧计时与 JS 堆、native 四段 RSS 净增量；**未采 `dumpsys meminfo` 的 Native PSS / HeapAlloc 总水位**，跑通不等于内存水位充裕，仍不外推最低配机型。

**窄列 4 列回归（median/p90/p99/max，ms；JS 堆）**

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 12.0 | 16.0 | 32.0 | 32.0 | 11.1 MB |
| 10,000 | 30.0 | 36.0 | 431.0 | 431.0 | 14.2 MB |
| 100,000 | 281.0 | 286.0 | 617.0 | 617.0 | 34.0 MB |
| 250,000 | 684.0 | 894.0 | 894.0 | 894.0 | 91.4 MB |
| 500,000 | 1447.0 | 1461.0 | 1461.0 | 1461.0 | 178.1 MB |

**宽列回归（11 轮；250k/500k 为短轮次；median/p90/p99/max，ms；JS 堆）**

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 8 列 | 1,000 | 7.0 | 12.0 | 12.0 | 12.0 | 138.5 MB |
| 8 列 | 10,000 | 53.0 | 59.0 | 459.0 | 459.0 | 188.8 MB |
| 8 列 | 100,000 | 537.0 | 545.0 | 748.0 | 748.0 | 78.3 MB |
| 8 列 | 250,000 | 1410.0 | 1425.0 | 1425.0 | 1425.0 | 133.6 MB |
| 8 列 | 500,000 | 2885.0 | 2898.0 | 2898.0 | 2898.0 | 359.0 MB |
| 32 列 | 1,000 | 20.0 | 23.0 | 31.0 | 31.0 | 371.5 MB |
| 32 列 | 10,000 | 196.0 | 198.0 | 552.0 | 552.0 | 175.6 MB |
| 32 列 | 100,000 | 2092.0 | 2108.0 | 2114.0 | 2114.0 | 164.2 MB |
| 32 列 | 250,000 | 5296.0 | 5347.0 | 5347.0 | 5347.0 | 372.1 MB |
| 64 列 | 1,000 | 41.0 | 45.0 | 61.0 | 61.0 | 394.3 MB |
| 64 列 | 10,000 | 393.0 | 400.0 | 654.0 | 654.0 | 244.2 MB |
| 64 列 | 100,000 | 4203.0 | 4233.0 | 4268.0 | 4268.0 | 287.9 MB |
| 64 列 | 250,000 | 10599.5 | 10610.0 | 10610.0 | 10610.0 | 1024.5 MB |

- 与上方 Android 16 探界记录对比：历史 `32×250k`、`64×250k` 为 `std::bad_alloc`；最新代码在 Android 17 下该两档跑通（64×250k 仅 2 轮短样本，JS 堆 1024.5MB）。两次条件（系统版本、代码基线、内存回收状态）均不同，不单方归因到某一项优化；Native 总水位未在本轮采样，不能据此放宽容量上界。
- 长稳：单会话 50 轮 ×10k、跨 5 次 create/load/predict/unload 会话无跨轮次堆累积；providers 端点归因：CPU/XNNPACK/NNAPI 可用，XNNPACK / NNAPI predict 8 行 OK，`activeProviders` 回落 `CPUExecutionProvider`（端点归因，非节点落位证据，口径见 §16）。

**bad_alloc 原生内存链排查（静态，宽列 raw continuous、无 history）**

predict 路径上同一批单元格被表示为以下几份，生命周期叠加：

| 段 | 结构 | 生命周期 | 备注 |
|---|---|---|---|
| A | Nitro 边界反序列化 `vector<unordered_map<string,variant>>` | 仅 boundary 同步段 | codegen 生成，`rowsFromSpec` 拷贝后即可析构，不进协程 |
| B | `rowsFromSpec` 深拷贝 `vector<RawRow>`（`unordered_map<string,CellValue>`） | 贯穿 engine.predict | 逐行 map + 字符串键 |
| C | `FeatureEngine::compute` 内 `combined` 再深拷贝一份 RawRow | compute 局部 | **无 history 时与 B 完全重复**，属可消除的冗余拷贝 |
| D | `FeatureMatrix` `vector<double>` N×F | compute → runFeatureMatrix | 内部 double 中间值 |
| E | `buildInputs` `vector<uint8_t>` N×F×elemBytes | runFeatureMatrix 局部 | float32 时 4B/元素 |
| F | ORT 输出 tensor + 内部 activation / scratch | session.run | part③，静态不可上界 |

量级估算（N=250k，NDK arm64 保守系数：map 节点 ~72B/格、桶 3×N×64×8B；非精确上界）：

| 档位 | 三份 map 节点 | 桶数组 | D matrix double | E buffer float | 可控合计（估） | 实测 HeapAlloc 峰 |
|---|---|---|---|---|---|---|
| 32 列 ×250k | ~1.61 GiB | ~366 MiB | ~64 MiB | ~32 MiB | ~2.06 GiB | ~7.50 GB |
| 64 列 ×250k | ~3.22 GiB | ~366 MiB | ~128 MiB | ~64 MiB | ~3.76 GiB | ~5.36 GB |

实测峰高于可控估算的缺口落在 ORT scratch / 输出 tensor / 分配器 arena 保留与碎片（part③，既有挂账）；静态系数不能代表多列、多 binding 与分配器实际行为。

**已识别的可控冗余与优化方向**

1. **消除 C 份重复拷贝（已落地 `2f6f97e`）**：无 history 时 `compute` 直接引用入参 `rows`，不构造 `combined`；仅 history 非空时才前置合并。host 703 checks 回归通过，history / 无 history 两分支均有用例覆盖。
2. **A/B 编组逐行 map（已落地 #293 列式输入）**：编组层不再逐行 `unordered_map<string, …>`，改为列式 `RawTable`（列名 map 仅 F 个条目，行内连续 `CellValue` 向量），每格 map 节点与字符串键在内部访问路径上消除；边界反序列化的 variant 向量仍由 codegen 生成。
3. D 用 double、E 转 float：特征聚合需 double 精度，矩阵不宜直接降 float；保持现状。
4. **消除无 history 矩阵二次拷贝（本轮）**：`compute` 装配完 `matrix` 后，无 history 时它已只覆盖 `rows`，原先仍另建 `result` 逐行 copy 一份等大 N×F double；改为直接 move `matrix` 返回，history 场景保留尾段裁剪拷贝。host 709 checks 回归通过。

**列式输入 API（#293）现状评估与卡点**

宽列可控估算里 map 节点是大头，判据实质被触发；落地分三层。形态选定**乙（逐列 variant 向量）**：`Record<string, CellValue[]>`，原生 `unordered_map<string, vector<variant>>`；列名 map 仅 E（列数）个条目，行内连续向量，改动最小，但保留逐列 map 与 variant 逐格。甲（逐列双载体 `{name, numeric?: ArrayBuffer, text?: string[]}[]`）已拒绝。

**卡点与状态（本轮更新）**

- **编组层 codegen（已解除）**：`npm install` 装好 devDependencies，nitrogen 0.37.2 基线 `npm run specs` 2/2 生成成功。实证：列式 `Record<string, CellValue[]>` 必须**内联**写在方法参数 / history 类型上；走 `type X = Record<...>` 别名会被 nitrogen 判成空 StructType，报 `Empty structs are not supported`，别名是死路。
- **engine 访问层（已落地，host 闭环）**：`RawTable` 列式结构（`rowCount` + `columns: map<string, vector<CellValue>>` + `find(row,col)`）替换 `vector<RawRow>` 贯穿 `FeatureEngine::compute` / `StreamingFeatureEngine` / 批量算子；20 个单行/批量辅助签名收敛到 `(const RawTable&, row, ...)`。`RawTable` 保留从 `vector<RawRow>` / `initializer_list<RawRow>` 的兼容构造，host 测试 history 局部改 `RawTable` 后 709 checks 全绿。
- **编排层（C++ 已落地）**：`TabularEngine::predict / processChunk` 入参改 `RawTable`；session `rowsFromSpec` 直接构造 `RawTable`，**逐行 `RawRow` 过渡载体已删除**，不再在边界重建 `vector<RawRow>`。
- **真机链路（已解除）**：iOS 隔离 `.so`（49MB 真二进制）就位，已用于模拟器编译兜底——`NitroOnnxTabular` scheme `BUILD SUCCEEDED`，全新 derivedDataPath 全量编译，session TU 静态链接入产物（349 个 session 符号），session cpp/hpp 与 generated / engine 接口对齐通过。Android arm64-v8a onnxruntime 真二进制（21.9MB，ELF aarch64 stripped）经中转服务器自 Mac mini 归位，iolite 真机构建安装、列式端侧全量回归 + 宽列 / 长稳通过；其余 ABI（armeabi-v7a / x86 / x86_64）本机 `.so` 已由 Mac mini 经中转服务器归位为真二进制（大小 / sha256 与 LFS oid 逐位核对一致）。本轮静态核对通过：四架构 ELF 架构标识与预期一致（aarch64 / ARM EABI5 32-bit / Intel 80386 32-bit / x86-64），SONAME 均为 `libonnxruntime.so`，NEEDED 仅标准系统库（dl/m/log/c），动态符号表导出 `OrtGetApiBase`；harness APK 四 ABI 各 16 个 `.so` 数量齐全。**实跑仍挂账**：真机 iolite `abilist` 仅 `arm64-v8a`（已裁 32-bit ARM），v7a 无法在该机加载；本机为 M2 arm64，SDK 仓库无 x86_64 system-image、emulator 包未安装，x86 镜像在 ARM host 需二进制转译，当前环境无法覆盖其余三架构端侧实跑。

**落地切片与进度**

1. engine 纯逻辑层：`RawTable` 列式结构贯穿 `FeatureEngine` / `StreamingFeatureEngine` / 批量算子。**已落地**，host 709 回归绿。
2. 编排层：`TabularEngine` 入参改 `RawTable`，session 直接填 `RawTable`。**已落地**，iOS 模拟器编译兜底通过（session 静态链接入产物）。
3. 编组层：spec 内联列式，nitrogen 重生成 generated，lib d.ts 同步，typecheck 绿。**已落地。**
4. 调用方：harness `App.tsx`、xlsx 适配层按列组装。**已复测**：harness 本地 `toColumns` 折叠按列组装（本地验收改动，不进主仓），iolite Android 真机列式端侧全量回归 + 宽列 / 长稳通过（§15.1.1 末轮增补）。
5. 收口：`RawRow` 兼容构造仅留作 host 测试 / 过渡入口，engine 内部不再持有逐行 map；§16 备选行口径已更新。**完成。**

> B 份逐行 map 冗余已在 engine 生命周期内消除：边界只落列式 `RawTable`，不再先物化一份 `vector<RawRow>` map 再贯穿 predict。session cpp/hpp 经 iOS 模拟器编译 + 静态链接兜底通过；harness 按列组装已在 iolite Android 真机复测通过（本地验收改动，不进主仓；§15.1.1 末轮增补）。

**待确认**：静态梳理不能判定 `std::bad_alloc` 具体崩在 C 拷贝 / D matrix 分配 / E buffer / ORT run 哪一段。需真机分段快照（compute、buildInputs、session.run 各段 catch `std::bad_alloc` 落 VmRSS / HeapAlloc）后再定优化点；现有三段 RSS 增量出口仅成功档可取，失败档取不到。

**长稳探针（`run stable`，10k 行小批量）**

- 单会话 50 轮：median 57.0 / p99 67.0 / max 67.0 ms，JS 堆 10.0MB。
- 5 次会话 create / load / predict / unload 循环：首轮 median 58.0ms、末轮 59.0ms，首末持平，未见跨会话延迟爬升；结束态堆 9.2MB。
- 长稳段外部内存：Total PSS 峰值 251MB、Native Pss 83MB、HeapAlloc 90MB；HeapAlloc 首 92.5MB → 末 92.4MB，无爬升。
- 口径限制：长稳仅 10k 小批量、单机型、50 轮 + 5 会话，p99 不代表量产长尾延迟；跨机型 / 更长轮次 / 更大批量的长稳基线仍属后续独立任务。

#### 15.1.1 增补：#293 列式输入 API Android 真机复测（iolite 12GB）

> 本轮为列式输入 API（#293，`Record<string, CellValue[]>`，原生 `unordered_map<string, vector<variant>>`，逐行 `RawRow` 过渡载体已删除）在 Android 真机的端侧复测。harness 本地按列组装（`toColumns` 折叠，本地验收改动，不进主仓）；机型 `2607DRA18C`（product iolite，Android 16，arm64-v8a，MemTotal 11.67GB，**高内存机型**，峰值余量不外推最低配 k62v1）。与上方历史基线分开记录。

**全量回归**：derived 28 算子、dst unique / reject-nonexistent / reject-ambiguous、tzUnsupported、28 个真实模型族 + 6 个量化 fixture（INT8/FP16/FP32 基准）、static 单批 / 两批 `MODEL_CONTRACT_MISMATCH` 拒绝、xlsx clf/reg、providers（CPU / XNNPACK / NNAPI，`activeProviders` 归因回落 `CPUExecutionProvider`）、量化 `no-coreml`，全部 OK；全程无 `bad_alloc`、无 native 崩溃 / `SIGSEGV` / `SIGABRT`，进程始终存活。

**延迟（`predict` 端到端，ms；harness JS 侧计时，确定性合成行；窄列 21 轮，宽列 11 轮，250k/500k 降为短轮次）**

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 4 列 | 1,000 | 10.0 | 13.0 | 31.0 | 31.0 | 15.2 MB |
| 4 列 | 10,000 | 33.0 | 49.0 | 457.0 | 457.0 | 15.7 MB |
| 4 列 | 100,000 | 286.0 | 294.0 | 633.0 | 633.0 | 32.7 MB |
| 4 列 | 250,000 | 714.0 | 988.0 | 988.0 | 988.0 | 91.7 MB |
| 4 列 | 500,000 | 1489.0 | 1551.0 | 1551.0 | 1551.0 | 135.4 MB |
| 8 列 | 1,000 | 7.0 | 25.0 | 25.0 | 25.0 | 138.2 MB |
| 8 列 | 10,000 | 54.0 | 62.0 | 463.0 | 463.0 | 188.1 MB |
| 8 列 | 100,000 | 548.0 | 557.0 | 835.0 | 835.0 | 78.1 MB |
| 8 列 | 250,000 | 1465.0 | 1487.0 | 1487.0 | 1487.0 | 133.4 MB |
| 8 列 | 500,000 | 3029.0 | 3035.0 | 3035.0 | 3035.0 | 358.8 MB |
| 32 列 | 1,000 | 22.0 | 24.0 | 27.0 | 27.0 | 371.7 MB |
| 32 列 | 10,000 | 199.0 | 208.0 | 568.0 | 568.0 | 175.2 MB |
| 32 列 | 100,000 | 2196.0 | 2218.0 | 2238.0 | 2238.0 | 149.6 MB |
| 32 列 | 250,000 | 5535.0 | 5568.0 | 5568.0 | 5568.0 | 358.4 MB |
| 64 列 | 1,000 | 42.0 | 46.0 | 57.0 | 57.0 | 381.7 MB |
| 64 列 | 10,000 | 402.0 | 408.0 | 694.0 | 694.0 | 244.8 MB |
| 64 列 | 100,000 | 4384.0 | 4403.0 | 4474.0 | 4474.0 | 287.7 MB |
| 64 列 | 250,000 | 11080.5 | 11279.0 | 11279.0 | 11279.0 | 685.0 MB |

**列式化后宽列高档变化**：列式化前的探界中，32×250k、64×250k 在本机均 `FAIL std::bad_alloc`（见上方 iolite 探界表）；本轮列式 API 后两档均跑通、未触发 `bad_alloc`、未被 LMK 杀死。这印证逐行 map 节点 / 字符串键冗余（旧 A/B 份）在宽列高档是可观大头；但本轮未逐段采样峰值 PSS / HeapAlloc（收尾稳态 `dumpsys meminfo`：Total PSS 1.28GB、Native Heap Pss ~241MB、Dalvik Heap ~11MB），**不回补历史峰值水位结论**，宽列 250k 的段内峰值与 part③ ORT scratch 仍属后续分段快照任务。

**长稳（`run stable`，10k 行小批量）**：单会话 50 轮 median 31.0 / p99 47.0 / max 47.0 ms；5 次会话 create / load / predict / unload 循环首末轮 median 40.0 → 33.0 ms，未见跨会话延迟爬升，结束态堆 41.0MB。

**口径限制**：本轮仅 arm64-v8a 真机（其余 ABI 真二进制已就位，未在对应架构打包实跑）；JS 堆为 Hermes `performance.memory` 口径，native 内存另由分段 RSS 增量出口与外部 `dumpsys meminfo` 观测；高内存机水位不外推最低配机型；k62v1 窄列更长轮次 / 大批量长稳已补（见下增补），宽列长稳 / 100k 多轮 / 跨会话堆水位已在后续 k62v1 宽列复测小节补采，跨机型宽列长稳 p99 对比仍属后续独立任务。

#### 15.1.1 增补：k62v1 窄列长稳补测（150 轮长轮次 + 100k 多轮）

> 机型 `k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB，最低配目标机型）。在既有 50 轮 ×10k 之外补两档：10k 长轮次 150 轮、100k 大批量多轮 20 轮；探针 `run stable`，确定性合成行（`reg` 4 列窄列回归），JS 侧 `Date.now()` 毫秒计时，JS 堆为 Hermes `performance.memory` 口径。harness 为 dev 工作区临时改动，不入库。

- 单会话 50 轮 ×10k：median 145.0 / p90 175.0 / p99 190.0 / max 190.0 ms，堆 10.4MB。
- 多会话 5 次 create / load / predict / unload ×5 轮 ×10k：首轮 median 132–159 / 末轮 133–175 ms，无跨会话延迟爬升，堆 10.3–14.4MB。
- **长轮次 150 轮 ×10k**：median 178.0 / p90 322.0 / p99 407.0 / max 467.0 ms，堆 13.6MB；150 轮样本下 p99 脱离 max 一档（407 < 467），不再像 50 轮样本那样 p99≈max。
- **大批量 20 轮 ×100k**：median 1762.0 / p90 1831.0 / p99 2152.0 / max 2152.0 ms，堆 32.4MB；20 轮属短样本，p99≈max，仅观测跨轮堆累积，不代表大批量长尾 p99。
- 外部 `dumpsys meminfo`（260 帧，0.5s 间隔，长稳段合并、不按档位拆分）：peak Total Pss 404.1MB / Native Pss 190.9MB / HeapAlloc 168.5MB；steady Total 328.1MB / Native 122.9MB / HeapAlloc 143.3MB。进程全程存活，logcat 无 `bad_alloc` / 原生崩溃 / `signal 9` / LMK；100k 多轮分配-回收后 HeapAlloc 回落，未见跨轮次累积。
- **口径限制**：仅 k62v1 单机型、`reg` 4 列窄列；100k 多轮轮次短（20），p99 贴近 max。模拟器侧长轮次 / 8/32/64 宽列 / 大批量长稳 p99 本轮已补（见上"宽列 / 长稳复测"段）；低内存在宽列长轮次 / 100k 多轮 / 跨会话下的堆水位已在后续 k62v1 宽列复测小节补采；真机跨机型宽列长稳长尾 p99 对比已随 k62v1 / iolite 各 150 轮复测覆盖（见 iolite 小节跨机型表）。单轮延迟受设备瞬时负载影响：自动链后段负载下 10k median 约 296–302ms，干净启动 145ms；基线不构成量产长尾延迟承诺。

#### 15.1.1 增补：#305 宽列外部 dumpsys 轮询（新代码基线，iolite 12GB / Android 17）

> 本轮为外部 `dumpsys meminfo` 整批轮询补宽列峰值水位，对应 #305。端内段内峰值 / PSS / HeapAlloc 经核实不可得（段内无钩子、run 段 ORT 黑盒、跨平台口径不齐），端内不补段内插桩；外部轮询脚本在 dev spike（不入库）。机型同上：`2607DRA18C`（iolite，Android 17，arm64-v8a，MemTotal 11.67GB，高内存机，不外推 k62v1）。代码基线含 #292/#293/#307 消除两处重复拷贝；APK 构建晚于主仓 cpp 改动，工作区 cpp 干净。

- **方法**：host 端 Python 0.5s 间隔解析 `dumpsys meminfo`（设备端 toybox awk 匹配不上，已弃用）；`TOTAL` 行取 Total Pss，`Native Heap` 行取 Native Pss 与 Heap Alloc；摘要行 `TOTAL PSS:` 跳过。外部 PSS / HeapAlloc 与端内三段 RSS 净增量（`*RssBytes`）是两套口径，不并入同一基线表。整批轮询无逐档时间戳锚点，外部峰值不按模型 / 档位拆分。
- **合并峰值（两轮 724 + 248 帧）**：Total Pss **2530.7 MB**、Native Pss **1465.1 MB**、HeapAlloc **1102.6 MB**；收尾稳态约 Total 1.41GB / Native 346MB / HeapAlloc 482MB。覆盖档：4 列至 500k、8 列至 500k、32 列至 250k；64 列仅 1k / 10k / 100k 段部分跑到。进程全程存活，logcat 无 `bad_alloc` / 原生崩溃 / `signal 9` / lowmemorykiller。
- **#313 复采：64 列 ×250k（wide64 heavy）外部峰值已采到**（设备插电、解锁、保持常亮后重跑，775 alive 帧，0.5s 间隔；`results/mem_wide64_250k.csv`）。64×250k 两轮窗口（约 16:33:02–25）：Total Pss 峰 **2521.1 MB**、Native Pss 峰 **1394.0 MB**、HeapAlloc 峰 **1284.0 MB**（首波）；收尾稳态 Total 1458.3MB / Native 331.0MB / HeapAlloc 478.1MB。进程全程存活，logcat 无 `bad_alloc` / 原生崩溃 / `signal 9` / lowmemorykiller；界面 `wide64_reg:250000:OK`、`stable:single/multi:OK`。整批轮询无逐档时间锚点，外部峰值不按模型 / 档位拆分；该峰落在 64×250k 两轮窗口内。
- **对照旧基线（Android 16，消除 #292/#293/#307 拷贝前）**：旧探界全程 PSS 6.21GB / Native 5.47GB / HeapAlloc 7.50GB，32×250k、64×250k 旧基线 `std::bad_alloc` 失败（旧 64×250k HeapAlloc 峰 ~5.36GB）；新基线 64×250k 两轮跑通、未触发 bad_alloc，外部 HeapAlloc 峰 ~1.28GB、Total Pss 峰 ~2.52GB。两次条件（系统版本、代码基线、内存回收状态）均不同，不单方归因到某一项优化；高内存机峰值不外推最低配 k62v1；最低配宽列 250k 后已在 #317 探界（见 §15.1.1 #317 增补）。

#### 15.1.1 增补：#315 最低配 k62v1 宽列规模档复测（新代码基线）

> 本轮在最低配机型 `k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB）补齐此前缺的 8/32/64 列规模档（1k/10k/100k）外部水位与端内延迟/堆基线，对应 #315。代码基线 HEAD `4e80662`，含 #292（消除无 history combined 重复拷贝）、#293（列式输入、消除逐行 map 编组）、#307（无 history 路径消除 FeatureMatrix 二次拷贝）；APK 晚于主仓 cpp 改动重建。与上方 iolite 高内存机数据分开记录，高内存机峰值不外推最低配，最低配水位也不外推 iolite。

**方法**：host 端 Python 0.5s 间隔解析 `dumpsys meminfo`（同 #305 口径）。Android 10 表头列位与新系统不同：`Native Heap` 行取 tokens[2]=Native Pss、tokens[7]=Heap Alloc，`TOTAL` 行取 tokens[1]=Total Pss，摘要行（带冒号）跳过。外部 PSS/HeapAlloc 与端内三段 RSS 净增量（`*RssBytes`）是两套口径，不并入同一基线表。整批轮询无逐档时间戳锚点，外部峰值不按模型/档位拆分。两轮窗口共 524 alive 帧（339 + 185），0 死帧。

**端内延迟（`predict` 端到端，ms；窄列 21 轮 / 宽列 11 轮，JS 侧计时，确定性合成行）**

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 4 列 | 1,000 | 18.0 | — | 28.0 | 28.0 | 11.4 MB |
| 4 列 | 10,000 | 289.0 | 346.0 | 1611.0 | 1611.0 | 15.0 MB |
| 4 列 | 100,000 | 1898.0 | 1939.0 | 2504.0 | 2504.0 | 34.4 MB |
| 8 列 | 1,000 | 71.0 | 89.0 | 102.0 | 102.0 | 38.5 MB |
| 8 列 | 10,000 | 479.0 | 535.0 | 1762.0 | 1762.0 | 21.2 MB |
| 8 列 | 100,000 | 3212.0 | 3385.0 | 3609.0 | 3609.0 | 58.2 MB |
| 32 列 | 1,000 | 138.0 | 218.0 | 231.0 | 231.0 | 68.9 MB |
| 32 列 | 10,000 | 1186.0 | 1293.0 | 2412.0 | 2412.0 | 29.5 MB |
| 32 列 | 100,000 | 10403.0 | 10504.0 | 10566.0 | 10566.0 | 163.8 MB |
| 64 列 | 1,000 | 363.0 | 374.0 | 401.0 | 401.0 | 187.5 MB |
| 64 列 | 10,000 | 2182.0 | 2380.0 | 2794.0 | 2794.0 | 50.3 MB |
| 64 列 | 100,000 | 20189.0 | 21293.0 | 21842.0 | 21842.0 | 278.1 MB |

100k 行延迟随列数近线性放大（median，4→8→32→64 列：1.90s → 3.21s → 10.40s → 20.19s）；宽列大头仍落在 `feature` / `boundary`，`run`（ORT 推理）占比小，与既有归因一致。

**外部水位（`dumpsys meminfo`，整段自动链合并峰值，0.5s 间隔）**

| 口径 | Total Pss 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|
| 两轮合并峰值 | 1274.6 MB | 695.9 MB | 714.8 MB |
| 收尾稳态（末帧） | ~723 MB | ~180 MB | ~284 MB |

- 8/32/64 列 × 1k/10k/100k 全部跑通，进程全程存活；logcat 无 `bad_alloc` / 原生崩溃 / `signal 9` / lowmemorykiller，未被 LMK 杀死。宽列 100k 多轮分配-回收后 HeapAlloc 回落，未见跨轮次累积。
- 覆盖档：4 列至 100k、8/32/64 列至 100k；250k 三宽度与 8×500k 已在 #317 探界跑通（见 §15.1.1 #317 增补），32×500k 已在 #319 跑通、64×500k 被 LMK 回收（见 §15.1.1 #319 增补）。本轮外部峰值为整段自动链（窄列 + 全部宽列档）合并峰，无逐档锚点，不拆单档。
- 对照 iolite 12GB 同档：64×100k 外部 PSS 峰 ~3.06GB / HeapAlloc ~2.54GB（§15.1.1 末轮增补）；最低配 3.96GB 同档外部合并 PSS 峰 ~1.27GB、HeapAlloc 峰 ~715MB。两机型系统版本、回收状态不同，水位差异不单方归因到硬件或优化。

#### 15.1.1 增补：#317 最低配 k62v1 宽列 250k/500k 高档探界（新代码基线）

> 本轮在最低配机型 `k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB）探界宽列高档：250k 三宽度 + 8 列 500k，对应 #317。代码基线 HEAD `3ee22f3`，含 #292/#293/#307 消除两处重复拷贝；harness 探界段短轮次（3 轮），失败档记崩前水位作为容量边界。与 iolite 高内存机探界结果分开记录，不外推。

**端内延迟（`predict` 端到端，ms；短轮次 3，JS 侧计时，确定性合成行）**

| 宽度 | 档位 | 结果 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 8 列 | 250,000 | OK | 7399.0 | 7399.0 | 7553.0 | 7553.0 | 209.8 MB |
| 8 列 | 500,000 | OK | 14661.0 | 15153.0 | 15153.0 | 15153.0 | 278.7 MB |
| 32 列 | 250,000 | OK | 25205.0 | 25206.0 | 25206.0 | 25206.0 | 620.3 MB |
| 64 列 | 250,000 | OK | 51493.0 | 52195.0 | 52195.0 | 52195.0 | 803.0 MB |

- 未排：32/64 列 500k（对齐 iolite 探界口径）；后已在 #319 补探：32×500k 跑通、64×500k 被 LMK 回收（见 §15.1.1 #319 增补）；不在最低配机型外推 64 列 500k 容量。

**外部水位（`dumpsys meminfo`，整段自动链合并峰，0.5s 间隔，两轮 940 帧、0 死帧）**

| 口径 | Total Pss 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|
| 合并峰值 | 2936.4 MB | 1400.1 MB | 1442.4 MB |
| 收尾稳态（末帧） | ~1.92 GB | ~341 MB | ~481 MB |

- 5 档全部跑通，进程全程存活；logcat 无 `bad_alloc` / 原生崩溃 / `signal 9` / lowmemorykiller，未被 LMK 杀死。64×250k 外部 PSS 峰 ~2.87GB、HeapAlloc 峰 ~1.41GB，在 3.96GB 机型上余量已小；该峰落在 64×250k 窗口，整段合并峰无逐档锚点，不拆单档。
- 对照旧基线（iolite，消除 #292/#293/#307 拷贝前）：32/64×250k `std::bad_alloc` 失败；新代码基线下最低配 3.96GB 三宽度 250k 与 8×500k 均跑通。两次条件（系统版本、代码基线、内存回收状态）不同，不单方归因到某一项优化；高内存机探界水位仍不外推最低配。

#### 15.1.1 增补：#319 最低配 k62v1 32/64×500k 探界（新代码基线）

> 在 #317 同基线（HEAD `3ee22f3`，含 #292/#293/#307 拷贝消除）上补排 32/64 列 500k，对应 #319；机型仍为 `k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB），harness 探界段短轮次 3。本轮 8/32 列高档复测值与 #317 并列，JS 堆读数受 GC 时机影响两轮波动较大，仅作观测、不代表生产列式形态。

**端内延迟（`predict` 端到端，ms；短轮次 3，确定性合成行）**

| 宽度 | 档位 | 结果 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 8 列 | 250,000 | OK | 7545.0 | 7587.0 | 7587.0 | 7587.0 | 163.6 MB |
| 8 列 | 500,000 | OK | 14236.0 | 14849.0 | 14849.0 | 14849.0 | 385.4 MB |
| 32 列 | 250,000 | OK | 25398.0 | 25843.0 | 25843.0 | 25843.0 | 456.3 MB |
| 32 列 | 500,000 | OK | 53927.0 | 56884.0 | 56884.0 | 56884.0 | 777.7 MB |
| 64 列 | 100,000 | OK | 21080.0 | 21916.0 | 29043.0 | 29043.0 | 632.2 MB |
| 64 列 | 250,000 及以上 | 未收尾 | — | — | — | — | — |

- **32×500k 实证跑通**（界面落 OK 行，进程随后进入 64 列段并跑完 64×1k/10k/100k）。
- **64 列高档未取得成功收尾**：64×100k 之后进入 stress 段，原生分配阶段被系统 LMK 回收，界面未落出 64×250k / 64×500k 的 OK/FAIL 行。

**外部水位（`dumpsys meminfo`，整段自动链合并峰，0.5s 间隔）**

| 口径 | Total Pss 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|
| r1（489 帧，0 死帧） | 1571.5 MB | 813.2 MB | 690.8 MB |
| r2（74 存活帧 + 1 死帧） | 3173.3 MB | 1415.7 MB | 1443.5 MB |
| **两轮合并峰** | **3173.3 MB** | **1415.7 MB** | **1443.5 MB** |

- 死因：logcat 记录 `Process com.testonnx (pid 7252) has died: fore TOP`，`exited due to signal 9 (Killed)`，由 `libprocessgroup` 按 cgroup 回收；同一时刻 settings / 输入法 / launcher / 后台定位等多个进程被批量 signal 9。**无 `std::bad_alloc`、无 `terminate`/`abort`、无 ORT 原生崩溃栈**——属整机内存压力下 LMK 前台回收，不是 C++ 分配异常。
- 档位归因（保守）：崩前 Native Pss 1416MB / HeapAlloc 1444MB，与 #317 64×250k 峰（Native 1400 / HeapAlloc 1442）接近；本轮前面 8/32 高档的 JS/Native 残留未及回收、整机余量更小，LMK 在 Total 3.17GB 即回收。本轮界面未区分被杀于 64×250k 还是 64×500k；#317 同基线已单轮跑通 64×250k，64×500k 未取得成功证据。
- 容量边界结论：最低配 3.96GB 机型上，**32×500k 可行，64×500k 不可行**；64×250k 余量极薄（#317 单轮跑通，内存紧张时本轮未能收尾）。整段合并峰无逐档时间锚点，外部峰值不按模型/档位拆分。

#### 15.1.1 增补：iolite 12GB Android 17 全链复测（HEAD `5b7307e`，memoryTier 骨架接线基线）

> 机型 `2607DRA18C`（product iolite，Android 17，arm64-v8a，MemTotal 11.67GB，高内存机，峰值不外推 k62v1）。代码基线 HEAD `5b7307e`（含档位常量组 + load config `memoryTier` 选档接线，三档占位同值、本轮未传 config）。arm64-only debug 包，App 挂载自动跑全链：derived→chunk→dst→models→static→xlsx→providers→quantEp→bench→benchWide→stable；无非预期 FAIL/ERROR/`bad_alloc`/原生崩溃，进程全程未被 LMK 杀死。providers：CPU/XNNPACK/NNAPI 可用，XNNPACK/NNAPI predict 8 行 OK，`activeProviders` 回落 `CPUExecutionProvider`（端点归因，非节点落位）；quant-ep 无 CoreML 跳过。原始数据见 `dev/tabular-baseline/2026-12-30-iolite/`（console.log / mem_poll.csv / tiers.csv / summary.md；console-wide-stable.log 为宽列 150 轮长稳复测，console-wide-bulk.log 为宽列 100k×20 多轮 + 5 会话跨会话复测，console-wide-heavy.log 为 250k/500k heavy 探界复测，console-wide-heavy2.log 为 32/64×500k 多轮复测）。

**端内延迟（`predict` 端到端，ms；JS 侧计时，确定性合成行；JS 堆为 `performance.memory` 快照）**

窄列 4 列（21 轮；250k/500k 降为 5 轮短样本）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 9.0 | 15.0 | 37.0 | 37.0 | 14.4 MB |
| 10,000 | 31.0 | 41.0 | 519.0 | 519.0 | 17.2 MB |
| 100,000 | 282.0 | 291.0 | 694.0 | 694.0 | 42.0 MB |
| 250,000 | 694.0 | 997.0 | 997.0 | 997.0 | 92.9 MB |
| 500,000 | 1471.0 | 1516.0 | 1516.0 | 1516.0 | 137.3 MB |

宽列（11 轮；250k/500k 短样本，64×250k 仅 2 轮）：

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 8 列 | 1,000 | 6.0 | 10.0 | 12.0 | 12.0 | 140.4 MB |
| 8 列 | 10,000 | 58.0 | 66.0 | 538.0 | 538.0 | 18.9 MB |
| 8 列 | 100,000 | 538.0 | 548.0 | 870.0 | 870.0 | 79.6 MB |
| 8 列 | 250,000 | 1428.0 | 1440.0 | 1440.0 | 1440.0 | 130.3 MB |
| 8 列 | 500,000 | 2919.0 | 2958.0 | 2958.0 | 2958.0 | 360.8 MB |
| 32 列 | 1,000 | 21.0 | 27.0 | 33.0 | 33.0 | 266.2 MB |
| 32 列 | 10,000 | 198.0 | 206.0 | 618.0 | 618.0 | 38.9 MB |
| 32 列 | 100,000 | 2146.0 | 2277.0 | 2452.0 | 2452.0 | 150.6 MB |
| 32 列 | 250,000 | 6310.0 | 6335.0 | 6335.0 | 6335.0 | 372.9 MB |
| 64 列 | 1,000 | 49.0 | 53.0 | 72.0 | 72.0 | 396.4 MB |
| 64 列 | 10,000 | 471.0 | 479.0 | 863.0 | 863.0 | 245.0 MB |
| 64 列 | 100,000 | 5030.0 | 5074.0 | 5112.0 | 5112.0 | 276.7 MB |
| 64 列 | 250,000 | 12699.0 | 12868.0 | 12868.0 | 12868.0 | 702.0 MB |

**长稳（`run stable`，窄列 4 列 `reg`，10k 行）**：单会话 50 轮 median 35.0 / p90 46.0 / p99 54.0 / max 54.0 ms，堆 69.9MB；5 次 create/load/predict/unload 循环首末轮 median 35→35 ms，未见跨会话延迟爬升，堆 78.6→119.8MB。

**宽列长稳（`stable-wide`，8/32/64 列回归 fixture，单会话 150 轮 ×10k，`console-wide-stable.log`）**：

| 宽度 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 8 列 | 54.0 | 56.0 | 59.0 | 71.0 | 433.8 MB |
| 32 列 | 201.0 | 208.0 | 215.0 | 216.0 | 49.5 MB |
| 64 列 | 402.0 | 413.0 | 424.0 | 426.0 | 54.2 MB |

- 150 轮样本下 p99 脱离 max 一档（8 列 59<71、32 列 215<216、64 列 424<426），长尾不再像 11 轮 bench 那样 p99≈max；延迟随宽度近线性放大（median 54→201→402 ms）。
- 口径：单会话 150 轮 ×10k；JS 堆为 `performance.memory` 快照，受 GC 时机与前序档位残留影响（8 列 433.8MB 偏高为 GC/残留时点，不代表宽列稳态堆），不作跨轮稳态对比；高内存机宽列堆水位不外推 k62v1。

**宽列长稳复测（`stable-wide`，150 轮 ×10k，单会话，HEAD `9b5bd52`，APK 仍为 5b7307e debug 包、JS 经 Metro 热更；与 k62v1 本轮同 harness 口径）**

> runStable 临时跳过 bulk / heavy / multi 宽列段（50 轮基线已采），仅采 stable 窄列 + stable-wide 150 轮；外部水位 1s `dumpsys meminfo` 轮询。原始数据见 `dev/tabular-baseline/2026-12-30-iolite-wide150/`（console.log / mem_poll.csv / summary.md / tiers.csv / manifest.json）。

| 宽度 | rounds | median | p90 | p99 | max | JS 堆 | Total PSS 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|---|---|---|---|---|---|
| 8 列 | 150 | 54.0 | 57.0 | 66.0 | 69.0 | 49.5 MB | 1304 MB | 341 MB | 485 MB |
| 32 列 | 150 | 201.0 | 210.0 | 214.0 | 214.0 | 41.4 MB | 1304 MB | 362 MB | 481 MB |
| 64 列 | 150 | 398.0 | 409.0 | 414.0 | 416.0 | 54.2 MB | 881 MB | 390 MB | 512 MB |

- 延迟与旧轮次（上表 12:22）一致量级；结束态 JS 堆 41–50 MB，各宽度新建 session，未见跨轮单调爬升。外部 Total/Native/HeapAlloc 峰跑在前序 bench-wide 250k/500k 残留高水位之后，含相邻档残留叠加，不作干净启动稳态对比。进程全程存活，无 `bad_alloc` / `signal 9` / LMK；本轮未插电（64%），长稳段可能受功耗/降频影响。

**跨机型 150 轮长稳对比（同 harness 口径，k62v1 低内存 vs iolite 高内存；median / p99，ms）**

| 宽度 | k62v1 median | iolite median | k62v1 p99 | iolite p99 | median 倍数（k62v1 / iolite） |
|---|---|---|---|---|---|
| 8 列 | 501.0 | 54.0 | 547.0 | 66.0 | 9.3× |
| 32 列 | 1287.0 | 201.0 | 1436.0 | 214.0 | 6.4× |
| 64 列 | 2138.5 | 398.0 | 2388.0 | 414.0 | 5.4× |

- 高内存机延迟随宽度放大的绝对增量更小，宽度越大两机 median 倍数收窄（9.3× → 6.4× → 5.4×）；两机 p99 均贴近各自 max（单轮方差小）。外部水位峰受前序残留叠加、采样粒度与机型内存量级不同，不作跨机型水位直接相减；高内存机峰值不外推最低配机型。

**宽列大批量多轮（`stable-wide-bulk`，8/32/64 列，单会话 20 轮 ×100k，`console-wide-bulk.log`）**：bench-wide 的 100k 档仅 11 轮，本段加到 20 轮读大批量 p99；250k/500k 仍是短样本探界，不在此列。

| 宽度 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 8 列 | 536.0 | 548.0 | 557.0 | 557.0 | 96.4 MB |
| 32 列 | 2109.5 | 2125.0 | 2151.0 | 2151.0 | 180.9 MB |
| 64 列 | 4238.0 | 4256.0 | 4258.0 | 4258.0 | 317.5 MB |

- 20 轮样本下 p99 仍贴近 max（单轮方差小，样本量不足以把 p99 与 max 拉开一档）；median/p90 稳定，延迟随宽度近线性放大（536→2109.5→4238 ms）。100k 档 20 轮在 iolite 全程无 `bad_alloc`/崩溃/LMK。

**宽列跨会话（`stable-wide-multi`，8/32/64 列，5 次 create/load/predict/unload 循环，每会话 5 轮 ×10k，`console-wide-bulk.log`）**：与窄列多会话循环同口径，看跨会话首末轮延迟与堆爬升。

| 宽度 | firstMed | lastMed | JS 堆区间 |
|---|---|---|---|
| 8 列 | 55.0 | 54.0 | 342.5 → 219.1 MB（GC 时点波动） |
| 32 列 | 196.0 | 196.0 | 299.3 → 272.1 MB |
| 64 列 | 402.0 | 394.0 | 276.4 → 276.7 MB |

- 跨会话首末轮 median 持平或略降（64 列 402→394），未见跨会话延迟爬升；JS 堆在会话间随 GC 波动，无单调增长趋势。堆快照口径同上，不作稳态水位对比。

**宽列 heavy 大批量（`stable-wide-heavy`，8/32/64 列 ×250k/500k，`console-wide-heavy.log`）**：250k 档按单轮成本收紧轮次（8 列 20 轮、32/64 列 10 轮）；500k 仅 8 列多轮，32/64 列先单轮探界，未加 withheld 多轮。

| 宽度 | 档位 | rounds | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 8 列 | 250k | 20 | 1344.5 | 1425.0 | 1435.0 | 1435.0 | 442.4 MB |
| 8 列 | 500k | 20 | 2858.5 | 2947.0 | 2957.0 | 2957.0 | 405.4 MB |
| 32 列 | 250k | 10 | 5303.5 | 5333.0 | 5342.0 | 5342.0 | 533.0 MB |
| 32 列 | 500k | 1 | 10957.0 | — | — | 10957.0 | 868.0 MB |
| 64 列 | 250k | 10 | 10679.5 | 10759.0 | 10788.0 | 10788.0 | 834.1 MB |
| 64 列 | 500k | 1 | 22652.0 | — | — | 22652.0 | 1494.0 MB |

- 32/64×500k 单轮在 iolite 12GB 跑通，无 `bad_alloc`/原生崩溃/LMK；64×500k 单轮 22.65s、JS 堆 1494MB，是本机跑通的最大宽列档。单轮探界档 p90/p99/max 与 median 相同（样本=1）。
- 手动 `dumpsys` 锚点（非 1s 轮询）：32×500k 后 TOTAL PSS 2.98GB；64×500k 后 2.59GB；heavy 段收尾残留 PSS 2.62GB / Native Heap 461MB / SWAP PSS 168MB——heavy 后堆未完全回收，残留作上界，非单档稳态水位。
- 本轮 `stable-wide-multi` 跑在 heavy 段后残留高水位上，JS 堆读数偏高（8 列 1.52→1.61GB、32 列 0.86→1.09GB、64 列 0.89→1.55GB 区间），不与上轮干净启动的 multi 堆水位对比；首末轮延迟仍持平（32 列 203→205、64 列 411→410 ms），无爬升。
- 口径：高内存机峰值/堆水位不外推 k62v1；500k 档 32/64 列单轮探界读数见上表，多轮复测见下。

**500k 多轮复测（`console-wide-heavy2.log`，32/64×500k 单轮探界通过后扩为多轮）**：32 列 10 轮、64 列 5 轮（单轮 ~22.7s，按成本收紧）；250k 与 8 列 500k 同口径复跑，量级与上表吻合。

| 宽度 | 档位 | rounds | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 32 列 | 500k | 10 | 10999.0 | 11107.0 | 11167.0 | 11167.0 | 886.4 MB |
| 64 列 | 500k | 5 | 22674.0 | 22795.0 | 22795.0 | 22795.0 | 1570.8 MB |

- 32/64×500k 多轮在 iolite 12GB 全程无 `bad_alloc`/原生崩溃/LMK；64×500k 5 轮 JS 堆 1570.8MB，与单轮探界 1494MB 同档，未见跨轮堆累积。32 列 10 轮、64 列 5 轮样本下 p99 仍贴近 max（单轮方差小），长尾不代表量产延迟。
- 手动 `dumpsys` 锚点：32×500k 后 PSS 2.28GB；64×250k 后 2.96GB；64×500k 后 PSS 3.31GB / SWAP PSS 371MB；heavy 收尾残留 PSS 3.32GB / Native Heap 332MB / SWAP PSS 368MB——残留作上界，非单档稳态。
- 本轮 `stable-wide-multi` 仍跑在 heavy 残留高水位上（堆 0.88→1.85GB 区间），首末轮延迟持平（32 列 201→203、64 列 407→402 ms），无爬升；堆读数不与干净启动轮次对比。

**外部水位（`dumpsys meminfo`，1s 轮询，按 console 完成时间戳锚定到档位区间；区间上界）**

| 口径 | Total PSS 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|
| 空载冷启动（手动 dumpsys，未加载模型） | 233 MB | 79 MB | 100 MB |
| 全程峰值（64×250k 段） | 2295 MB | 1395 MB | 1299 MB |
| 收尾稳态（末档回收后） | 1236 MB | 334 MB | 475 MB |

- 全程峰值与 #313 窗口峰（Total 2521.1 / Native 1394.0 / HeapAlloc 1284.0 MB）量级吻合；64×250k 段段间 RSS 净增量 `feature` +121096KB / `tensor` +62184KB / `run` +17636KB（观测-only，可负，进程级净变化非段内累计）。
- 口径限制：1s 采样粒度 + 跨档回收残留，单档峰值为区间上界，存在相邻档尾巴混入，不拆单档精确水位；高内存机峰值不外推最低配。
- 仍未覆盖：part③ ORT scratch 系数本轮只采外部水位 + 段间 RSS 净增量，未做离线图分析反推；宽列 150 轮 ×10k、100k×20 多轮、5 会话跨会话、250k 多轮、500k（8 列多轮 + 32/64 列多轮）均已补（见上表）；低内存机 k62v1 宽列长稳 / 100k 多轮 / 跨会话堆水位已在后续增补补采（见下方 k62v1 宽列复测小节）；多 binding 仍仅 `clf_multi` 既有对拍。

#### 15.1.1 增补：k62v1 最低配全链复测（HEAD `5b7307e`，memoryTier 骨架接线基线，逐档外部水位锚点）

> 机型 `k62v1_6c`（product `full_k62v1_64_bsp`，Android 10，arm64-v8a，MemTotal 3.96GB，**当前最低配目标机型**，与上方 iolite 高内存机同基线配对复测；低内存机峰值不外推 iolite）。代码基线 HEAD `5b7307e`（档位常量组 + load config `memoryTier` 选档接线，三档占位同值、本轮未传 config）。arm64-only debug 包，App 挂载自动跑全链：derived→chunk→dst→models（含 `clf_multi`/`wide_multi` 双 binding）→static→xlsx→providers→quantEp→bench→benchWide→stable；441 OK、9 条预期拒绝，无 `bad_alloc` / 原生崩溃 / `signal 9` / LMK，进程全程存活。providers：CPU/XNNPACK/NNAPI 可用，XNNPACK/NNAPI predict 8 行 OK，`activeProviders` 回落 `CPUExecutionProvider`（端点归因，非节点落位）；quant-ep 无 CoreML 跳过（Android 正常）。原始数据见 `dev/tabular-baseline/2026-12-30-k62v1/`（console.log / console2.log / mem_poll2.csv / tiers.csv / summary.md / manifest.json；console3.log 为双 binding 出口补齐后的探针复测）。

**两轮分工**：run1（`console.log` + `tiers.csv`）为干净单轮，端内延迟与段间 RSS 净增量口径；run2（`console2.log` + `mem_poll2.csv`）为重复启动后的外部水位分段，native 残留与 GC 未完全回收，峰值偏高、作区间上界。第一轮 poll 因 Android 10 表头列位兼容问题解析残缺，已丢弃重采。

**端内延迟（`predict` 端到端，ms；JS 侧计时，确定性合成行；JS 堆为 `performance.memory` 快照）**

窄列 4 列（21 轮；250k/500k 降为 5 轮短样本）：

| 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 1,000 | 28.0 | 43.0 | 211.0 | 211.0 | 15.8 MB |
| 10,000 | 294.0 | 419.0 | 2280.0 | 2280.0 | 19.1 MB |
| 100,000 | 1731.0 | 1876.0 | 3647.0 | 3647.0 | 53.7 MB |
| 250,000 | 4114.0 | 4410.0 | 4410.0 | 4410.0 | 72.0 MB |
| 500,000 | 7924.0 | 8037.0 | 8037.0 | 8037.0 | 142.5 MB |

宽列（11 轮；250k/500k 短样本，64×250k 仅 2 轮）：

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 8 列 | 1,000 | 67.0 | 80.0 | 91.0 | 91.0 | 148.8 MB |
| 8 列 | 10,000 | 488.0 | 525.0 | 2034.0 | 2034.0 | 37.5 MB |
| 8 列 | 100,000 | 3383.0 | 3465.0 | 3646.0 | 3646.0 | 79.9 MB |
| 8 列 | 250,000 | 7606.0 | 8017.0 | 8017.0 | 8017.0 | 133.4 MB |
| 8 列 | 500,000 | 15447.0 | 15879.0 | 15879.0 | 15879.0 | 253.3 MB |
| 32 列 | 1,000 | 193.0 | 227.0 | 238.0 | 238.0 | 266.6 MB |
| 32 列 | 10,000 | 1264.0 | 1358.0 | 2482.0 | 2482.0 | 100.2 MB |
| 32 列 | 100,000 | 10802.0 | 10912.0 | 10946.0 | 10946.0 | 158.7 MB |
| 32 列 | 250,000 | 25961.0 | 26850.0 | 26850.0 | 26850.0 | 358.5 MB |
| 64 列 | 1,000 | 369.0 | 379.0 | 381.0 | 381.0 | 380.8 MB |
| 64 列 | 10,000 | 2286.0 | 2397.0 | 3181.0 | 3181.0 | 247.4 MB |
| 64 列 | 100,000 | 20667.0 | 21579.0 | 21643.0 | 21643.0 | 272.8 MB |
| 64 列 | 250,000 | 50657.0 | 50978.0 | 50978.0 | 50978.0 | 699.6 MB |

**长稳（`run stable`，窄列 4 列 `reg`，10k 行）**：单会话 50 轮 median 315.5 / p90 342.0 / p99 347.0 / max 347.0 ms，堆 68.2MB；5 次 create/load/predict/unload 循环首末轮 median 196→239 / 231→293 / 191→309 / 209→248 / 189→303 ms，堆 79.2→123.6MB，未见跨会话延迟爬升。最低配 CPU 延迟量级高于 iolite 高内存机，不作跨机型对比。

**外部水位（`dumpsys meminfo`，1s 轮询，按 console 完成时间戳锚定到档位区间；区间上界，run2 重复启动残留）**

| 口径 | Total PSS 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|
| 空载冷启动（手动 dumpsys，未加载模型） | 216 MB | 79 MB | 104 MB |
| 4 列 100k | 399 MB | 203 MB | 287 MB |
| 4 列 250k | 571 MB | 308 MB | 272 MB |
| 4 列 500k | 861 MB | 502 MB | 437 MB |
| 8 列 100k | 601 MB | 253 MB | 308 MB |
| 8 列 250k | 774 MB | 418 MB | 400 MB |
| 8 列 500k | 1183 MB | 652 MB | 545 MB |
| 32 列 100k | 985 MB | 518 MB | 508 MB |
| 32 列 250k | 1605 MB | 922 MB | 796 MB |
| 64 列 100k | 1435 MB | 809 MB | 859 MB |
| **全程峰值（64×250k 段）** | **2533 MB** | **1409 MB** | **1345 MB** |
| stable 50×10k（+5 会话） | 1465 MB | 340 MB | 547 MB |
| 收尾稳态（末档回收后） | 1464 MB | 340 MB | 546 MB |

- 全程峰值（64×250k 段）Total 2533 / Native 1409 / HeapAlloc 1345 MB，与 #319 r2（Total 3173.3 / Native 1415.7 / HeapAlloc 1443.5）量级接近；3.96GB 低内存机上 64×250k 余量极薄，64×500k 仍不可行（见 #319 增补）。逐档完整水位见 `summary.md`。
- 口径限制：1s 采样粒度 + 跨档回收残留 + run2 重复启动叠加，单档峰值为区间上界，存在相邻档尾巴混入，不拆单档精确水位；低内存机数值不外推高内存机。
- **双 binding 段间 RSS 出口（已补）**：harness `runModels` 原逐模型段不读 `lastRunTiming()`，已补为 predict 后读取并随汇总行带出 native 四段计时 + `feature`/`tensor`/`run` RSS 净增量 + JS 堆；`clf_multi` / `wide_multi` 双 binding 与其余 models 用例同口径出口。复测（`console3.log`，HEAD `5b7307e` 基线，全链绿、仅 2 条 DST 预期拒绝）双 binding 读数：`clf_multi` tot 1.53ms / heap 17.8MB、`wide_multi` tot 3.47ms / heap 17.0MB，8 行对拍体量小段间 RSS 净增量观测≈0（小批量分配回收在采样粒度内抵消）；段间 RSS 增量的有效观测仍在大档位 bench/benchWide 段（`tiers.csv` f/t/r 列）。
- 仍未覆盖：part③ ORT scratch 系数本轮只采外部水位 + 段间 RSS 净增量，未做离线图分析反推；宽列长稳（50×10k）、100k 多轮、5 会话跨会话已在下方宽列复测小节补采，k62v1 宽列 150 轮长轮次 p99 已补（见 150 轮复测小节），跨机型（iolite）宽列长稳长尾 p99 对比已随 iolite 150 轮复测一并出（见 iolite 小节跨机型表）；三档 `memoryTier` 占位同值，各档 BatchLimits 数值待基线回填后定值。

#### 15.1.1 增补：k62v1 宽列长稳 / 100k 多轮 / 跨会话堆水位复测（HEAD `5b7307e`）

> 机型 `k62v1_6c`（Android 10，arm64-v8a，MemTotal 3.96GB，最低配目标机型），与上方 iolite 高内存机同基线配对复测；低内存机峰值不外推 iolite。代码基线 HEAD `5b7307e`，APK 为既有 debug 包，本轮探针经 Metro 热更 JS（harness dev 工作区临时改动，不入库）。App 挂载自动跑全链：derived→chunk→dst→models→static→xlsx→providers→quantEp→bench→benchWide→stable；36 个 models summary 全 OK，仅 2 条 DST 预期拒绝（nonexistent/ambiguous），无 `bad_alloc` / 原生崩溃 / `signal 9` / LMK，进程 pid 5679 全程存活。原始数据见 `dev/tabular-baseline/2026-12-30-k62v1/console-wide.log`。
>
> 探针按低内存机边界收紧：长稳 50 轮 ×10k；bulk 100k 按宽度 8 列 10 轮 / 32 列 5 轮 / 64 列 3 轮；heavy 仅复跑 8×250k、8×500k、32×250k 各 3 轮。**32×500k、64×250k/500k 多轮本轮不排**，沿用 #317/#319 边界结论（32×500k 可行但 ~54s/轮，64×500k 被 LMK 回收、64×250k 余量极薄）。

**宽列长稳（`stable-wide`，50 轮 ×10k，单会话）**

| 宽度 | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|
| 8 列 | 502.0 | 523.0 | 563.0 | 563.0 | 68.3 MB |
| 32 列 | 1342.5 | 1379.0 | 1682.0 | 1682.0 | 112.8 MB |
| 64 列 | 2339.0 | 2437.0 | 2554.0 | 2554.0 | 54.7 MB |

- 50 轮短样本下 p99 贴近 max（单轮方差小，样本量不足以把 p99 与 max 拉开一档）；median 随宽度近线性放大（502.0 → 1342.5 → 2339.0 ms）。

**宽列长稳复测（`stable-wide`，150 轮 ×10k，单会话，HEAD `9b5bd52`，APK 仍为 5b7307e debug 包、JS 经 Metro 热更）**

> 本轮 runStable 临时跳过 bulk / heavy / multi 宽列段（50 轮基线已采），仅采 stable 窄列 + stable-wide 150 轮；外部水位 1s `dumpsys meminfo` 轮询。原始数据见 `dev/tabular-baseline/2026-12-30-k62v1-wide150/`（console.log / mem_poll.csv / summary.md / tiers.csv / manifest.json）。

| 宽度 | rounds | median | p90 | p99 | max | JS 堆 | Total PSS 峰 | Native Pss 峰 | HeapAlloc 峰 |
|---|---|---|---|---|---|---|---|---|---|
| 8 列 | 150 | 501.0 | 523.0 | 547.0 | 610.0 | 37.6 MB | 1552 MB | 386 MB | 561 MB |
| 32 列 | 150 | 1287.0 | 1388.0 | 1436.0 | 1452.0 | 34.1 MB | 1564 MB | 402 MB | 561 MB |
| 64 列 | 150 | 2138.5 | 2280.0 | 2388.0 | 2390.0 | 68.7 MB | 1097 MB | 438 MB | 596 MB |

- 对照 50 轮短样本（上表）：150 轮下三宽度 median 与 p99 均回落（50 轮 p99=max 被偶发抖动轮顶高，样本量不足）；32/64 列 p99 与 max 仍贴近（单轮方差小），8 列 max 610 高于 p99 547（偶发抖动轮）。median 随宽度近线性放大（501.0 → 1287.0 → 2138.5 ms）。
- 结束态 JS 堆 34–69 MB，三宽度各自新建 session，未见跨轮 / 跨会话单调堆增长；外部 Total/Native/HeapAlloc 峰跑在前序 bench-wide 宽列 250k/500k 残留高水位之后，含相邻档残留叠加，不作干净启动稳态对比。进程全程存活，无 `bad_alloc` / `signal 9` / LMK。
- 口径限制：单机型（k62v1）150 轮长稳；iolite 高内存机 150 轮宽列长稳已复测，跨机型长稳长尾 p99 对比见 iolite 小节跨机型表。端内 JS 堆为 `performance.memory` 快照，受 GC 时机影响。

**宽列大批量多轮（`stable-wide-bulk`，100k 行，单会话，按宽度分档轮次）**

| 宽度 | rounds | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|
| 8 列 | 10 | 3431.5 | 3584.0 | 3640.0 | 3640.0 | 96.6 MB |
| 32 列 | 5 | 11162.0 | 11500.0 | 11500.0 | 11500.0 | 175.6 MB |
| 64 列 | 3 | 22173.0 | 22704.0 | 22704.0 | 22704.0 | 305.6 MB |

- 3/5/10 轮短样本，p99≈max；median 随宽度近线性放大（3.43 → 11.16 → 22.17 s）。低内存机 64×100k 单轮 ~22.2s，轮次收紧到 3 轮以压在 LMK 阈值内。

**宽列 heavy 短轮复跑（`stable-wide-heavy`，3 轮）**

| 宽度 | 档位 | rounds | median | p90 | p99 | max | JS 堆 |
|---|---|---|---|---|---|---|---|
| 8 列 | 250k | 3 | 7892.0 | 7972.0 | 7972.0 | 7972.0 | 392.1 MB |
| 8 列 | 500k | 3 | 15724.0 | 16455.0 | 16455.0 | 16455.0 | 409.5 MB |
| 32 列 | 250k | 3 | 25802.0 | 25810.0 | 25810.0 | 25810.0 | 505.2 MB |

- 短样本复跑量级与 #317/#319 吻合（8×250k 7.4s、8×500k 14.7s、32×250k 25.2s 档）；3 轮样本 p99≈max。

**宽列跨会话（`stable-wide-multi`，5 次 create/load/predict/unload 循环，每会话 5 轮 ×10k）**

| 宽度 | firstMed | lastMed | JS 堆区间 |
|---|---|---|---|
| 8 列 | 482.0 | 487.0 | 529.6 → 627.1 MB |
| 32 列 | 1282.0 | 1309.0 | 708.3 → 526.4 MB（峰 867.3 @ session 3） |
| 64 列 | 2246.0 | 2276.0 | 680.4 → 518.9 MB（峰 731.9 @ session 4） |

- 跨会话首末轮 median 持平或略升（32 列 1282→1309、64 列 2246→2276，差异在单轮方差内），无跨会话延迟爬升；JS 堆在会话间随 GC 波动，32/64 列中间会话见峰后回落，首末会话堆不单调增长。
- 边界补充：本轮 bench-wide 段在前面多档残留高水位下，64×250k 仍 2 轮跑通（median 50.7s/轮，堆 654.6MB），补充 #319"内存紧张未收尾"的边界证据；两次条件（系统回收状态、前序档位残留）不同，不单方归因到代码基线或机型。
- 口径限制：本轮未起独立外部 `dumpsys meminfo` 1s 轮询，外部 PSS / Native / HeapAlloc 峰沿用 #317/#319 与上方全链小节合并峰；端内 JS 堆为 `performance.memory` 快照，受 GC 时机与前序档位残留影响，不作跨轮稳态对比。低内存机数值不外推高内存机，基线不构成量产长尾延迟承诺。

#### 15.1.1 增补：多分类 C=5 / C=10 fixture 双机型端到端对拍（part④ 宽度路径）

> 缺口④ 真机端到端闭环：补 C=5（`mc5`）、C=10（`mc10`）多分类 MLP softmax fixture（spike `export_models.py` 本机构造，4 特征 = 3 continuous raw + 1 categorical，输出 `[N,5]` / `[N,10]`，概率张量名 `out_activations_result`，无二分类的 Concat 头）。两个模型各自训练在独立合成 X，harness 对拍输入行取各自 X 前 8 行——不复用二分类 `CLF_ROWS`（首轮误用 CLF_ROWS，端侧输入与参考 X 错位、8 行全 FAIL；已修正为各自输入行常量 `MC5_ROWS` / `MC10_ROWS`，参考 argmax 与概率随之对齐）。host parser 单测 `resultLimitChecks()` 已覆盖 C=3 宽度/字节断言，本轮不补 host；端侧经 Metro 热更 JS 常量，APK 模型 / schema / 词表不变。

| 机型 | 档位 | 系统 / ABI | mc5（结果向量 8×5） | mc10（结果向量 8×10） |
|---|---|---|---|---|
| k62v1 `210701202612` | Low 3.96 GB | Android 10 arm64-v8a | 8/8 OK，tot 1.35 ms，heap 8.0 MB，run 段 RSS 净增 0.0 KB | 8/8 OK，tot 2.04 ms，heap 11.4 MB，run 段 RSS 净增 4.0 KB |
| iolite `2607DRA18C` | High 11.67 GB | Android 17 arm64-v8a | 8/8 OK，tot 0.32 ms，heap 14.4 MB，run 段 RSS 净增 56.0 KB | 8/8 OK，tot 0.35 ms，heap 9.1 MB，run 段 RSS 净增 52.0 KB |

- 对拍口径：概率长度 = `labels.size()`、argmax 索引 → label 映射、概率和 ≈1（容差 `1e-2`）、概率有限且 `[0,1]`，probTol `1e-2`；行序对齐。mc10 row4 为边界行（类5 0.350303 对 类9 0.331267，余量 ~0.019），两台端侧 FP32 均未翻转、对拍 OK。
- part④ 宽度路径：Native 结果向量 = `rows × width × sizeof(double)`，mc5 = 8×5×8 B = 320 B、mc10 = 8×10×8 B = 640 B；label 字符串与 JS 编组对象不计入，ORT 输出 tensor scratch 属 part③。窄列小批量 part④ 向量字节很小；上表 run 段 RSS 为进程级净增量（1s GC 粒度、可负），part④ 单项与 part③ 均不可从残差中拆出（既定口径）。
- 口径限制：本轮仅窄列 8 行小批量对拍，未接多分类 / 双 binding 大批量段；part④ 大批量结果向量水位、label 字符串与 JS 编组占用在现有端内口径下不可拆，三档 `BatchLimits` 数值仍待 part③ lump-sum 系数 + 更多宽度 / 机型基线后按 §11.4 分项倒推。host 复核：`packages/tabular` `npm run test:parser` 744 checks 0 failures、`npm run typecheck` 绿；harness `npx tsc --noEmit` 绿。

#### 15.1.1 增补：双 binding / 多分类大批次段分段 RSS 观测（缺口⑤ / 缺口④ 大批量路径）

> 缺口⑤ 双 binding 大批次段分段 RSS、缺口④ 多分类大批量结果向量水位：harness 新增 `runBenchMulti` 观测段，标准三档 1k / 10k / 100k、每档 11 轮，覆盖 `clf_multi`（3 cont + 1 cat，W=2）、`wide_multi`（32 列 16+16 双 binding，W=1）、`mc5`（C=5，W=5）、`mc10`（C=10，W=10）四个模型族，在 k62v1（Low 3.96 GB）与 iolite（High 11.67 GB）两台真机各跑通 12 档。合成行不在参考集，只校验 `returned === n` 与概率有限性，不做参考概率对拍；段间 RSS 取 `lastRunTiming()` 的 feature / tensor / run 三段进程级净增量（1s GC 粒度、可负）。原始日志与分项表归档 `dev/tabular-baseline/2026-12-30-multi-bench/`（本地、不入库）。

**100k 档观测（median ms / heap MB / 段间 RSS f·t·r KB）**

| 机型 | 模型（W） | median ms | p99 ms | heap MB | rss f / t / r | 状态 |
|---|---|---|---|---|---|---|
| k62v1 Low | clf_multi x4 (W=2) | 1909.0 | 1973.0 | 70.9 | 2900 / 0 / -8928 | OK |
| k62v1 Low | wide_multi x32 (W=1) | 10635.0 | 10803.0 | 156.7 | -91892 / 12672 / 0 | OK |
| k62v1 Low | mc5 x4 (W=5) | 2815.0 | 2931.0 | 67.5 | 2900 / 0 / 1752 | OK |
| k62v1 Low | mc10 x4 (W=10) | 3438.0 | 3536.0 | 77.8 | 2900 / 0 / -1136 | OK |
| iolite High | clf_multi x4 (W=2) | 382.0 | 443.0 | 70.7 | 8 / 0 / 788 | OK |
| iolite High | wide_multi x32 (W=1) | 2083.0 | 2097.0 | 145.3 | 25060 / 12512 / 396 | OK |
| iolite High | mc5 x4 (W=5) | 465.0 | 491.0 | 58.7 | 4 / 4 / 0 | OK |
| iolite High | mc10 x4 (W=10) | 593.0 | 636.0 | 76.8 | 8 / 0 / 1584 | OK |

- 三档趋势：1k / 10k 档两台全部 OK，段间 RSS 多数为 0 或负值；耗时与 heap 随行数线性上升。k62v1 32 列 100k 11 轮存活，进程 RSS 峰值约 795 MB，未触发 LMK。
- part④ 结果向量 = `rows × width × sizeof(double)`，100k 档：clf_multi W=2 ≈ 1.60 MB、wide_multi W=1 ≈ 0.80 MB、mc5 W=5 ≈ 4.00 MB、mc10 W=10 ≈ 8.00 MB；多分类 part④ 随 C 线性增长。label 字符串与 JS 编组对象不计入，ORT 输出 tensor scratch 属 part③。
- 不可拆口径（既定）：段间 RSS 残差同时含双 binding 张量物化、part③ ORT scratch 与 part④ 向量，1s GC 粒度下单项系数无法从净增量拆出；仅 wide_multi 100k 见明显 feature / tensor 段增量（iolite f=25060 KB、t=12512 KB），不可据此反推 part③ / part④ 单项上限。
- 口径限制：本轮只到标准三档 1k / 10k / 100k，未跑 heavy 250k / 500k（低内存机 LMK 风险）；part④ 大批量 / 宽分类字节上限、label 与 JS 编组占用仍挂账。三档 `BatchLimits` 生产常量待 part③ lump-sum 系数 + Mid 机型基线 + 更多宽度后分项倒推。host 复核：`npm run test:parser` 744 checks 0 failures、`npm run typecheck` 绿；harness `npx tsc --noEmit` 绿。

#### 15.1.1 增补：6GB Android 模拟器（AVD）中档规模观测（趋势方向，不进生产基线）

> 本轮用一个 6GB RAM 的 Android 模拟器充当 Mid（4–8GB 档）方向观测：验证中档规模下 harness 探针不崩、记录延迟 / JS 堆趋势。**口径必须先声明**：模拟器 Guest RAM ≠ 真机物理内存，LMK / ashmem / ART 堆水位、共享映射与虚拟化 CPU 口径都和真机不同；下表数据**只作功能可跑通与趋势参考，不并入真机基线表、不用于拍 Mid 档 `BatchLimits` 生产常数**。Mid 档定值仍待 4–8GB 真机基线。

**环境**：AVD `mid_arm64_6g`，Android 35（google_apis arm64-v8a system-image），`hw.ramSize=6G`、`vm.heapSize=2048M`；`MemTotal 6,069,180 kB`。harness debug APK 经 Metro 加载（模拟器侧 `adb reverse tcp:8081 tcp:8081`），本轮精简自动链到 `runModels` + `runBench` + `runBenchWide` + `runBenchMulti`，未跑长稳 / EP 清单 / 宽列 heavy 500k。

**8 行全模型对拍**：`runModels` 全绿（含 clf / reg / 树族 / 宽列 / 双 binding / mc5 / mc10 / 量化 / 边界 dtype / ts_mlp / depth_attn / torch_mlp / real_wine / real_diabetes / real_pima / index_i32/i64 / onehot_i32/i64）；index / onehot 拒绝与越界探针全 OK。

**延迟（`predict` 端到端 ms，harness JS 侧计时；窄列 21 轮、宽列 / multi 11 轮；heap 为 Hermes JS 堆 gauge，MB，GC 口径、不等于原生 RSS）**

窄列 4 列（reg）：

| 档位 | median | p90 | p99 | max | JS 堆 | 状态 |
|---|---|---|---|---|---|---|
| 1,000 | 1.0 | 2.0 | 3.0 | 3.0 | 13.7 | OK |
| 10,000 | 12.0 | 19.0 | 119.0 | 119.0 | 17.1 | OK |
| 100,000 | 122.0 | 213.0 | 507.0 | 507.0 | 33.5 | OK |
| 250,000 | 418.0 | 520.0 | 520.0 | 520.0 | 73.5 | OK |
| 500,000 | 771.0 | 1,136.0 | 1,136.0 | 1,136.0 | 177.5 | OK |

宽列（8 / 32 / 64 列，reg）：

| 宽度 | 档位 | median | p90 | p99 | max | JS 堆 | 状态 |
|---|---|---|---|---|---|---|---|
| 8 | 1,000 | 3.0 | 4.0 | 4.0 | 4.0 | 139.1 | OK |
| 8 | 10,000 | 23.0 | 38.0 | 228.0 | 228.0 | 189.9 | OK |
| 8 | 100,000 | 305.0 | 362.0 | 410.0 | 410.0 | 79.7 | OK |
| 8 | 250,000 | 651.0 | 852.0 | 852.0 | 852.0 | 135.2 | OK |
| 8 | 500,000 | 1,397.0 | 3,558.0 | 3,558.0 | 3,558.0 | 361.4 | OK |
| 32 | 1,000 | 9.0 | 15.0 | 17.0 | 17.0 | 265.3 | OK |
| 32 | 10,000 | 92.0 | 126.0 | 271.0 | 271.0 | 85.6 | OK |
| 32 | 100,000 | 965.0 | 1,080.0 | 1,236.0 | 1,236.0 | 163.2 | OK |
| 32 | 250,000 | 3,393.0 | 4,210.0 | 4,210.0 | 4,210.0 | 384.1 | OK |
| 64 | 1,000 | 17.0 | 24.0 | 39.0 | 39.0 | 380.5 | OK |
| 64 | 10,000 | 179.0 | 198.0 | 341.0 | 341.0 | 216.8 | OK |
| 64 | 100,000 | 2,282.0 | 2,599.0 | 2,682.0 | 2,682.0 | 286.5 | OK |
| 64 | 250,000 | 10,974.0 | 14,828.0 | 14,828.0 | 14,828.0 | 654.6 | OK |

双 binding / 多分类（1k / 10k / 100k）：

| 模型（W） | 档位 | median | p99 | max | JS 堆 | 状态 |
|---|---|---|---|---|---|---|
| clf_multi x4 (W=2) | 1,000 | 3.0 | 4.0 | 4.0 | 656.7 | OK |
| clf_multi x4 (W=2) | 10,000 | 20.0 | 259.0 | 259.0 | 687.1 | OK |
| clf_multi x4 (W=2) | 100,000 | 187.0 | 339.0 | 339.0 | 167.1 | OK |
| wide_multi x32 (W=1) | 1,000 | 12.0 | 15.0 | 15.0 | 178.8 | OK |
| wide_multi x32 (W=1) | 10,000 | 102.0 | 282.0 | 282.0 | 348.7 | OK |
| wide_multi x32 (W=1) | 100,000 | 1,129.0 | 3,348.0 | 3,348.0 | 165.4 | OK |
| mc5 x4 (W=5) | 1,000 | 3.0 | 6.0 | 6.0 | 170.7 | OK |
| mc5 x4 (W=5) | 10,000 | 25.0 | 295.0 | 295.0 | 21.6 | OK |
| mc5 x4 (W=5) | 100,000 | 222.0 | 397.0 | 397.0 | 65.0 | OK |
| mc10 x4 (W=10) | 1,000 | 4.0 | 8.0 | 8.0 | 69.6 | OK |
| mc10 x4 (W=10) | 10,000 | 28.0 | 285.0 | 285.0 | 47.1 | OK |
| mc10 x4 (W=10) | 100,000 | 289.0 | 531.0 | 531.0 | 91.4 | OK |

**跑完后残留水位（外部 `dumpsys meminfo`，非峰值采样点）**：`MemAvailable 3.13 GB`；app `TOTAL PSS 1,364,315 KB`、`TOTAL RSS 1,505,140 KB`，Native Heap 508,380 KB、Dalvik Heap 7,544 KB。模拟器 PSS 含宿主共享映射，残留水位不等于真机稳态。

**观测结论与未采项**：

- 全部已测档位（窄列到 500k、宽列 8/32 到 250k、64 到 250k、multi 到 100k）跑完未崩溃、未被 LMK 回收、返回行数与档位一致；趋势上延迟 / 内存随行数与宽度上升，64×250k 是本轮最重档。
- 趋势与真机既有归因一致：宽列 / 双 binding 的大头仍在特征与编组段，ORT Run 不是瓶颈；但模拟器延迟跑在虚拟化宿主 CPU 上，p99 不代表量产机型。
- 本轮**未采**：EP 清单（精简链未跑 `runProviders`）、长稳 150 轮跨轮 / 跨会话堆水位、32/64 列 500k heavy 档；原生段间 RSS 净增量本轮未从 UI 取到（逐行 log 的不可见节点未挂载，summary 只聚合 heap / timing）。
- 高 JS 堆读数（如 clf_multi×10k 687.1MB、wide64×1k 380.5MB）为 Hermes GC 前瞬时 gauge，模拟器 GC 回收节奏与真机不同，**不得当作原生堆 / RSS 峰值引用**。

| 层 | 命令 | 覆盖范围 | 依赖 |
|---|---|---|---|
| 错误码映射 | `npm run test:errors` | TS/JS 错误码 wire 名与枚举一致性 | node:test |
| Host C++ 回归 | `npm run test:parser` | schema/manifest/contract 解析拒绝、路径 containment、排他物化目录、会话状态机竞态、输出解析纯逻辑（`output_reader`：rank/batch/dtype/有限/`[0,1]`/概率和/label 映射的正向与拒绝路径）；纯逻辑 TU，不链接 ONNX Runtime | 核心头文件 |
| 端到端 harness | Android 真机 + iOS 模拟器 | Tensor 构造、激活、概率/范围校验、batch 一致性等依赖 ORT 实现的正向路径；真实模型 clf / clf_multi（cont+cat 双 binding）/ reg / reg_mlp / wide_reg，外加扩展族 lin_reg / knn_reg / gbm_reg / svr / log_reg / knn_clf / gnb / svc / wide_multi（16+16 双 binding）/ mc5 / mc10（C=5 / C=10 多分类 softmax）8 行批量 label/概率/回归值对拍，行序对齐 | 两端 runtime |

Host 测试落盘在 `packages/tabular/cpp/tests/`，不进 npm 包（`files` 白名单与 podspec `exclude_files` 均排除）。

#### 15.1.1 增补：会话常驻标定——流式高基数分组与词表分档（k62v1 / iolite，2026-12-31）

> 目的：把 `streamResidentEstimate()` / `vocabResidentEstimate()` 两个纯观测出口的固定系数从「猜」改成「实测反标」，并据此给 `maxStreamGroupEntries` 定档位值。DEVICE / 口径：k62v1 210701202612（Android 10 / arm64-v8a / 3.96 GB）+ iolite 2607DRA18C（Android 17 / arm64-v8a / 11.67 GB，无线调试）；RSS 取 session `processMemory()` 的 `proc-status` 读法（进程级 VmRSS，非 PSS），只做同机前后对比。

**方法**：三轮，同一套 APK（HEAD `7aa2a98` + harness 探针阶段）。
A）warm：跑完 51 个模型 fixture 之后紧接着测，分配器与 Hermes 已有一段稳态。
B）cold：`resident` 独立阶段，进程刚起、只 load 一个会话。
C）control：与 B 同进程、同 chunk 行数，但喂**非分组** `cumsum`（只有 1 个状态槽位），用来量「每 chunk 的 JS 数组 / 列向量 / ORT 输入输出的抖动与分配器保留」这条与本标定无关的底噪。
流式侧按 1000 行 / chunk 喂互不重复分组 key，checkpoint 记 `entries/buckets/keyActual` 与 RSS，两轮 key 长度（6 字符 SSO / 36 字符堆 key）。词表侧把 `clf_multi` 克隆成 100 / 5,000 / 50,000 三档（model / schema / manifest schemaSha256 不变，只重算 vocab 资产 digest），逐档 load 记前后差，最后回 100 档复查。

**流式分组常驻（cumsum 单 map）**

| 轮次 / 端 | 250k 分组 RSS | 相对 loaded Δ | 10k→250k 斜率 |
|---|---|---|---|
| A / k62v1（短 key） | 410.9 MB | **+53.1 MB** | 205 B/条目 |
| A / iolite（短 key） | 538.7 MB | **+90.3 MB** | 370–460 B/条目 |
| B / k62v1（短 key） | 360.0 MB | **+92.2 MB** | 355 B/条目 |
| B / iolite（短 key） | 503.0 MB | **+168.8 MB** | 671 B/条目 |
| C / k62v1（control，1 个槽位） | 333.7 MB | **+71.4 MB** | 279 B/**行** |
| C / iolite（control，1 个槽位） | 456.4 MB | **+124.5 MB** | 519 B/**行** |
| D / iolite（`high` 档，500k 分组，冷启） | 493.1 MB | **+155.2 MB** | 100k→500k 199 B/条目 |
| D / iolite（control500，1 个槽位） | 573.4 MB | **+235.0 MB** | 470 B/**行** |

- **结论一：RSS 无法干净地切出「每条目」成本。** control 轮只保留 1 个状态槽位，却照样涨 71.4 MB（k62v1）/ 124.5 MB（iolite），说明 chunk 级 JS 数组、列向量物化、ORT 输入输出与分配器保留才是 RSS 增长的大头；A（205 B/条目）与 B（355 B/条目）的差异主要来自分配器冷热，而不是条目本身变贵。可站得住的实测上界是**总量**：250k 分组在低配机上额外 53–92 MB、在 iolite 上 90–169 MB，峰值进程 RSS 360–503 MB，全程无 LMK、无 `bad_alloc`、无 SIGSEGV；`resetStream()` 后 entries 归零、RSS 回落 19–45 MB（k62v1）/ 22–48 MB（iolite），其余为分配器保留。
- **结论二：key 长度不是主要变量。** 36 字符长 key 50k 条 key 本体 39 B/条目（vs 短 key 9.6 B），RSS 差被上一条的底噪吃掉，只能确认「key 按实际字节计费」这条口径成立。
- **结论三：结构估算落在这条区间内、仍不是上界。** 原口径 节点 48 + key 64 + 状态 32 = 144 B/条目，补上实测 allocator chunk 48 B 与桶摊销 16 B 后为 208 B/条目；250k 条估算 ≈ 50.8 MB，落在实测 53–92 MB 区间内。桶摊销按实测 bucket 数给（250k 条目时 411,527 桶 = 1.65 桶/条目 ≈ 13 B/条目，取 16 B 留余量）。
- **结论五（High 档 500k，2026-12-31 补测）：`high` 档 500k 不再是外推。** iolite 冷启、`memoryTier: "high"`、短 key：loaded 337.9 MB → 500k 条目 493.1 MB（**净增 155.2 MB**，100k→500k 199 B/条目），峰值 493 MB；同机 control500（同 500k 行、1 个槽位）净增 **235.0 MB**，比带 500k 状态那轮还高，再次说明增长由 chunk 抖动 / 分配器占主导。500k 后继续喂新 key 稳定抛 `BATCH_TOO_LARGE`（`exceeds the entry limit of 500000`），`resetStream()` 后回落 37.3 MB。`high` 档 500k 由「外推」改为**实测点**。
- **结论四：上限闸本身验证通过。** 250k 之后继续喂新 key，稳定抛 `BATCH_TOO_LARGE`（`streaming grouping cardinality exceeds the entry limit of 250000`），不静默丢弃、不清空、不淘汰；已有槽位复用不计入。

**词表常驻（clf_multi 克隆，100 / 5k / 50k）**

| 轮次 / 端 | 50k 档 load 净增 | 每条目 | `keyBytesActual` | 结构估算（改后） |
|---|---|---|---|---|
| A / k62v1 | **+13.5 MB** | **277 B** | 341.8 KB | 9.7 MB（204 B/条目） |
| A / iolite | **+13.5 MB** | **276 B** | 341.8 KB | 9.7 MB |
| B / k62v1（复用流式释放页） | +4.1 MB | 84 B | 341.8 KB | 9.7 MB |
| B / iolite（复用流式释放页） | +9.7 MB | 199 B | 341.8 KB | 9.7 MB |

- 冷启动单发加载（A）两端几乎一致（13.5 MB / 276–277 B 每条目），是词表的真实成本；B 轮低于 A，是因为 250k 流式状态 reset 后释放的页被词表 map 复用，属分配器行为，不作为系数依据。
- 276 B 的构成：索引 map 节点 + values 向量里的第二份 `std::string` + allocator chunk（Scudo 头 + size-class 取整）+ 桶摊销 + int 值；估算器原来只算 节点 48 + int 4 + key 64 = 116 B，补 allocator / 桶 / values 字符串后为 204 B（libc++ `std::string` 24 B），约为实测的 74%，差值仍是不可拆的 arena 保留与碎片，口径继续标「结构估算、非上界」。
- 词表加载耗时未单独取样（本轮只测常驻），仍是缺口。

**本轮据此落地**：估算器补 allocator / 桶 / values 字符串三项（host 803 checks 0 failures、typecheck 与 `check:spec-sync` 绿；设备侧 `est` 已回读为 208 B/条目、204 B/条目，与新常数一致）；`BatchLimits.maxStreamGroupEntries` 定档 `low`/`mid` 250,000（k62v1 实测 53–92 MB 的点）、`high` 500,000（iolite 实测净增 155.2 MB / 峰值 493 MB）。row / element / result 三项仍是占位，等 part③ lump-sum 与 Mid 真机基线。

**同轮端侧回归**：两台各跑 51 个模型 fixture（`op_ln` / `op_onehot` / `onehot_i32` / `onehot_i64` / mc5 / mc10 / q 系列 / 边界 dtype），0 FAIL、14 例负向全部按预期拒绝；`onehot_i32/i64` 在 k62v1 上首次闭环（此前该机未在 adb 枚举），§16.4 探针组合至此三端齐。原始日志与反标行归档 `TestOnnx/results/2026-12-31-resident/`（本地、不入库），词表夹具生成脚本 `TestOnnx/scripts/gen_vocab_fixtures.py`（harness 本地改动）。

## 16. 风险与待定项

| 项 | 现状 | 待办 |
|---|---|---|
| TreeEnsemble 端侧裁剪 | M0 两端 runtime 已确认 ML 域算子可用 | 后续新模型族回归验证 |
| 窗口样本不足口径 | schema 级 `insufficient: missing` 或 `reject`，默认 `missing` | 已定（§6.4.1） |
| 历史传入一致性 | 依赖调用方正确传 history | README/错误提示标注；缺 history 特征偏差风险 |
| 批量上限阈值 | 安全阀骨架已落地（占位 `kMaxBatchRows = 1,000,000`，`BATCH_TOO_LARGE`），阈值未定；最低机型 4 列已测到 500k（峰值 Total PSS 928MB / Native HeapAlloc 661MB，勉强可行，§15.1.1），32 列 100k Native HeapAlloc 654–814MB。行数闸不反映特征宽度/字节量；单 binding 元素闸 `1<<28` 在位；跨 binding 输入元素/字节总量占位闸（part ①）与结果上界闸（part ④，含独立结果字节上限与输入+结果合计上限）已落地；history 按 `rows + history` 合计行数准入并设独立 history 上限；流式会话分组条目闸 `kMaxStreamGroupEntries`（`low`/`mid` 250k、`high` 500k，超限 `BATCH_TOO_LARGE`，§16.2；常驻字节纯观测出口 `estimateStreamResidentBytes` 已落地——三 map 节点 / key 字符 / rolling 样本三维分解，并回传 entry/bucket 数、实际 key 字节、样本数等实测事实；结构估算已补实测 allocator / 桶摊销两项，短 key 每条目从 144 B 改口到 208 B，250k 条估算 ≈ 50.8 MB，落在实测总量 53–92 MB 区间内；低配实测见 §15.1.1「常驻标定」小节）；FeatureEngine 定长槽已出静态观测估算（`estimateFixedFeatureBytes`，含出参拷贝/分组索引/share 聚合值）；词表常驻纯观测出口 `estimateVocabResidentBytes` 已落地（节点 / int 值 + 固定字符计费，回传 entry/bucket/keyActual 实测；固定系数结构估算、非上界）；分组键/rowKey 字符串按固定系数高估，duration/period/nearest 候选缓冲与 ORT 临时（part ③）未纳入；档位框架 `MemoryTier` 低/中/高枚举、`BatchLimits` 档位常量组、`limitsForTier` 选档与离线倒推 `rowsFromBudget` / `entriesFromBudget` 已落地占位；load config 可选 `memoryTier` 透传到行数/字节/流式条目闸（行数/字节三档同值；流式条目 `low`/`mid` 250k、`high` 500k，默认 Mid） | part ③ 经离线 protobuf 工具链建模或按机型档位 lump-sum 预留定值后，按 §11.4 标定口径分项倒推（分项字节系数 → 机型预算 − 常驻 − headroom → 各闸上限）；崩溃 / `bad_alloc` 压测只作验收上界、不反推阈值；当前 part ①+④ 上界不能覆盖宽列实测大头；各档数值待基线回填 |
| 内存预算模型 | 准入预算分四部分：① 输入数据（各 binding `rows × features × sizeof(float)` 累计）；② FeatureEngine 中间数据（特征结果、窗口计算缓存、排序索引、临时缓冲）；③ ORT Tensor（输入/输出 Tensor 与运行时临时分配）；④ 预测结果（Native 结果对象向量；label 字符串与 JS 编组对象另计）。**part ① 已落地**（`inputWithinLimit`，跨 binding 元素/字节占位总量闸，含乘积与累计溢出检查）；**part ④ 已落地**（`resultWithinLimit` / `batchWithinBudget`，按输出宽度 × `rows × sizeof(double)`，两段乘法均防溢出，受独立结果字节上限与合计字节上限拦截）。**part ② 结构已收口为扁平矩阵**：`FeatureRow` 的 `unordered_map<string,double>` 改为 `FeatureMatrix` row-major `[N,F]` double（NaN 表示缺失），load 期建 name→index，消除 `N×F` 个 map 节点与字符串键；share/window/period 的辅助 N 缓冲跨 batchLevel 特征复用。定长槽静态估算 `estimateFixedFeatureBytes`（matrix `N×F×8` + 辅助定长槽 `N×W×槽宽` + rows-kind 窗口样本 `ΣS×样本宽` + 出参矩阵拷贝 `rows×F×8` + 分组成员索引向量 `N×size_t` + share 聚合值 `G≤N 个 double`）仅作观测记录，不进准入硬拦，且不是整个 FeatureEngine 的内存上界；另按固定系数保守上界估分组键 / rowKey 字符串与哈希槽位（`groupKeyBytes`：每键固定字符上限 `kKeyPartChars` + 每槽节点摊销 `kKeySlotOverhead`），属固定系数高估、非精确上界，同样观测-only。仍不可靠静态估算：原始单元格 / label 字符串、duration/period/nearest 运行期候选缓冲；part ③ ORT scratch 静态不可上界——它随模型拓扑、逐算子形状、EP 与线程池变化，而 core `ModelMetadata` 只暴露边界张量 name/dtype/shape、不含内部激活张量，tabular 准入时拿不到这些信息；复核确认 ORT C API 1.28 从运行 session 也无主图节点枚举入口，真机分段 RSS 在 1s GC 粒度下分离不出 part③ 峰值（31 档 21 档 ≤1MB，详见 §11.4 part③ 复核段）。part ③ 收口只能靠离线 protobuf 工具链（打包期解析模型图，独立工具链）或按机型档位 lump-sum 固定预留（`BudgetRowCoefficients::lumpSumHeadroom`，离线 helper 已先扣预留再除 perRow），代码层不编逐行静态系数。分组键/rowKey 已退化为固定系数高估（见上），非精确上界；模型包常驻词表（§16 词表行）属加载期常驻，不计入批内 part ② 逐行缓冲 | ② 定长槽、出参拷贝、分组索引/聚合值与分组键/rowKey 固定系数高估已出静态观测估算；原始单元格/label、运行期候选缓冲与 ③ ORT scratch 在有可靠估算模型前不标记为已覆盖。准入闸为 part①+④，并在模型包携带可选 `part3Estimate` 时叠加模型级激活估算闸（`M3 = fixedBytes + bytesPerRow × effectiveRows`，按档位 `maxPart3Bytes` provisional 上限；字段缺失=未知、行为不变）；固定系数估算仍仅观测记录、不进硬拦；生产阈值待 part③ 经离线 protobuf 工具链建模或 lump-sum 预留定值，与更多宽度/机型/模型族覆盖后收口；定值按 §11.4 分项倒推口径，崩点仅作验收上界、不反推阈值；档位常量组与倒推 helper（含 lump-sum 预留扣减）骨架已落地占位，load config `memoryTier` 选档接线已预留，各档数值待基线 |
| 日期/公式单元格 | §5.5 已定 P0 解析规则：不做 locale 推断、xlsx 日期序列值在适配层转换；formula 缓存值缺失约定已明确（适配层传缓存值 / `null` missing / 入口拒绝，公式串不透传，tabular 不回退计算公式） | 无 |
| calendar 周期口径 | week 编号/quarter 口径/days_since 已定值：ISO 8601 周、日历季度、civil 日期差（§5.6）；`same_calendar_position` 月末对齐到周期最后一天、闰日 `previous_day` 已定 | 无 |
| calendar 字段 | `timezone` / `weekStartsOn` / `fiscalYearStartMonth` 加载期必填校验；闰日 `previous_day`；DST 歧义与不存在时间固定 `reject`；反向候选接口与 `parseDateInput` 统一入口已落地；内置 `2026f` tzdb 子集两端同源，POSIX footer 未来规则展开为年度区间、初始默认 type 已落地，footer 无法识别时 fail closed，无 footer（v1）沿用最后 offset 作固定延伸、不承诺未来 DST，naive civil 年份限 1900..2200、raw epoch 不受限，标定脚本 `scripts/gen_tz_calibration.py`，真机/模拟器一致性验收通过；子集外 IANA id 加载期抛 `TIMEZONE_UNSUPPORTED`，不兜底 UTC。footer 规则三形态 `Mm.w.d` / `Jn` / 裸 `n` 年日与秒级 offset（std/dst offset、规则时间 `/hh:mm:ss`）已落地；非 ISO 时间模板允许尾部 `Z` / `±HH:mm[:ss]`，按绝对时刻经 provider 换算，date-only 模板拒绝 offset 尾 | 更宽时区子集 |
| 非 CPU provider | core 支持 CoreML/NNAPI/XNNPACK/QNN。两个只读出口：工厂 `listProviders()`（调 core `listProviders()` 过滤 `available`，设备/运行时能力探测，返回规范 ORT 名）；会话 `activeProviders()`（core `NativeSession` 虚方法透传 `Session::activeProviders()`，经 engine 到 JS，返回已加载模型的 IO 端点归因）。两端实跑：Android k62v1 可用 CPU/XNNPACK/NNAPI（无 QNN），XNNPACK、NNAPI 8 行回归预测 OK；iOS 模拟器可用 CPU/XNNPACK/CoreML（无 NNAPI），XNNPACK、CoreML 8 行 OK。iOS 实测：tiny MLP 经 CoreML/XNNPACK preference 加载后，`activeProviders()` 端点归因返回 `CPUExecutionProvider`，端点不出现该 EP | **口径边界**：`listProviders` 是设备能力探测；`activeProviders` 是 IO 端点归因（`SessionGetEpDeviceForInputs/Outputs`），均不证明模型内部节点落位该 EP——端点出现某 EP 不等于内部跑在其上，中间分区不归因；端点不出现某 EP 也不证明 cpu-only。ORT 1.28 C API 无节点级分区查询接口（已核对 C 头：无 `GetNodeProvider` / 节点归属 API）；节点级证据走 session Profiler JSON（`EnableProfiling` → `SessionEndProfiling` 读回，#351 已接入 core，见下排期口径段），按 `args.provider` 分桶分类。io 版 `classifyExecution(active, target)` 基于端点归因，恒返回 `AssignmentNotVerified`，不输出 ep-only / mixed / cpu-only 判定；节点级 0 / 非 0 / 全占判定走 `classifyExecutionByNodes`（Profiler 分区）。Android 侧 `activeProviders` 归因已在 k62v1 与 2607DRA18C 两台真机复验（XNNPACK/NNAPI 端点归因均回落到 CPUExecutionProvider）；QNN 未在当前真机探测到、延后；本轮量化图非 CPU EP 实跑（XNNPACK/NNAPI/CoreML）结果见 §16.1 表；非 CPU 长稳 / 宽模型族回归本轮已落地（见 §16.1 排期口径段） |
| 量化 | core 层 dtype 中立（`DType` 枚举 / `elementSize` / ORT dtype 双向映射覆盖 Float16/Int8/UInt8 等），不阻塞；tabular 绑定层静态切片已落地：schema 声明 `dtype: float32|float16|int8|uint8` 与可选 `scale`/`zeroPoint`，contract 白名单 + 量化参数校验，binder 按 dtype 编码输入 / 解码输出（half 位模式、int8/uint8 量化往返），host 纯逻辑单测覆盖（见 §16.1） | **本轮 CPU 端侧已实跑**：6 个 weight-only fixture（FP32 基准 q_lr/q_ridge、INT8 q_lr_int8/q_ridge_int8、Cast-FP16 q_lr_fp16/q_ridge_fp16）在 iOS 模拟器与 Android k62v1 CPU 上加载 / 推理 OK，标签一致、输出有限、概率和 1，数值落在量化专用容差（INT8 概率 0.02、FP16 概率 0.06；回归 INT8 绝对 1.0、FP16 0.4）。**CoreML 观察**：4 个量化图经 CoreML preference 加载后推理正常，`activeProviders=[CPUExecutionProvider]`（端点归因，非节点落位证据）；源码闸门归因见 §16.1：DQL/MatMulInteger 无 builder、NN 路径 dtype/Cast 闸拒绝 half 与非 ArgMax-Cast，核心计算节点留在 CPU。**剩余挂账**：XNNPACK / NNAPI（Android）与 CoreML / XNNPACK（iOS）量化 EP 本轮已实跑（结果见 §16.1 表；k62v1 低端 CPU 的 XNNPACK 拒绝 Cast-half 图，f16 FC tensor 创建返回码 5，iolite 高内存机 XNNPACK 过）；**QNN 延后**，非 CPU 长稳 / 宽模型族回归仍归 P2 末轮；B 类边界 dtype（half/int8 输入输出）四类图 Android 真机与 iOS 模拟器往返均已通过；TreeEnsemble ML 域 INT8 经 host 实证不可实例化（树权重为节点 attribute、quantizer 注册表不含、导出器无选项，见 §16.1），不在绑定层开放；不在 host 纯逻辑层断言端侧数值 |
| 词表规模与体积 | Native 常驻 `VocabLookup::index_` 为 `unordered_map<string,int>`，每个类别一个变长字符串键 + map 节点。纯观测出口 `estimateVocabResidentBytes(entryCount, bucketCount, keyBytesActual)` 已落地：实测回传 entry/bucket 数与实际 key 字节，字节估算 = 节点摊销 + int 值 + 固定字符计费（keyChars 上限）。**固定系数结构估算、非上界**：真实 key 可超固定计费长度，桶数组 / rehash 余量 / allocator 元数据 / arena 保留未计入，实际 resident 可能更高；不进准入硬拦。词表属模型包加载期常驻，不随行数增长，不进入批内 part ② 预算闸 | 端侧词表常驻已**按规模分档**实测（100 / 5k / 50k，k62v1 与 iolite 两台一致）：50k 词表加载净增 13.5 MB（≈276 B/条目，含 values 向量与索引 map 两份字符串、allocator chunk 与桶摊销），5k 档净增 0.9 MB（§15.1.1「常驻标定」小节）；估算器已补 allocator / 桶 / values 字符串三项，每条目 116 B → 204 B，约为实测 276 B 的 74%（arena 保留不可拆）。**加载耗时**尚未单独取样；schema 条目上限 65536 仍是结构 / 配置上界，不是实测校准的常驻内存或体积上限 |
| 列式输入 API（#293） | **已落地**：对外 `Record<string, CellValue[]>`（逐列 variant 向量，乙方案；甲双载体 ArrayBuffer 已拒绝），原生 `unordered_map<string, vector<variant>>`；engine 内 `RawTable` 列式结构贯穿 FeatureEngine / StreamingFeatureEngine / 批量算子，session 直接填 `RawTable`，逐行 `RawRow` 过渡载体已删除。编组层 codegen 实证：列式 Record 必须内联，走类型别名会被 nitrogen 判空 StructType。host 709 回归 + typecheck 绿，iOS 模拟器编译兜底通过；iolite Android arm64 真机列式端侧全量回归 + 宽列 / 长稳复测通过（§15.1.1 末轮增补），列式化前 `bad_alloc` 的 32/64 列 250k 档本轮跑通未触发分配失败。原基线 100k 档 boundary 段占 native 总时长 18–22%，feature 段仍是大头；框架级 marshaling 未被四段计时覆盖 | 挂账：harness `App.tsx` / xlsx 适配层按列组装为本地验收改动（不进主仓）；其余 Android ABI 真二进制已就位、静态核对通过（未在对应架构实跑，见上文真机链路段）；对外列式批量别名已由 `TabularRow` 改名收口为 `TabularBatch`；宽列段内峰值 PSS / HeapAlloc：端内段内插桩不可行、PSS/HeapAlloc 跨平台端内不可齐，已由外部 harness 整批 `dumpsys` 轮询部分落地（§15.1.1 #305/#313 增补，新基线覆盖至 64×250k；合并峰 Total Pss 2530.7MB / Native 1465.1MB / HeapAlloc 1102.6MB，#313 复采 64×250k 窗口峰 Total 2521.1MB / Native 1394.0MB / HeapAlloc 1284.0MB）；最低配 k62v1 宽列 8/32/64 列至 100k 已在 #315 复测（§15.1.1 #315 增补），250k 三宽度与 8×500k 已在 #317 探界跑通（§15.1.1 #317 增补），32×500k 已在 #319 跑通、64×500k 被 LMK 回收（§15.1.1 #319 增补） |
| 概率和容差 | 已定：多分类概率和允许偏差 `1e-2`（1%），硬编码常量，P0 不开放 schema 配置 | — |
| 只读历史上下文对象 | 备选。history 随单次 `predict` 一次性编组：session 层直接构造列式 `RawTable`（#293 后不再深拷贝逐行 `vector<RawRow>`）后 move 进协程，engine 收只读指针；无会话常驻缓存，历史不跨批保留 | 判据保留：同一历史在多批间重复传输、编组拷贝成为可观成本时，再评估只读引用 / 会话级缓存；当前契约 history 随请求进、随请求出 |
| 聚合 propagate（share + period） | 已落地：share 分母聚合与 period（yoy/mom）参考聚合均支持 `skip`/`propagate`；`propagate` 下组内任一参与者缺失则该组（scope 槽位 / 参考候选）聚合 `nullopt`，覆盖 `sum/mean/max/min`；share 覆盖 `batch/prefix/history_and_self`，host 正向/拒绝断言已覆盖。与 `cumsum` 的 `skip_continue`/`propagate_missing` 互不重叠 | 无；period `propagate` 污染不触发 `missingPeriod` 拒绝（§6.6），period 段缺省 `skip` 向后兼容 |
| 批次校验 envelope | predict 会话边界按 cause 白名单（`FEATURE_INVALID` / `SCHEMA_TYPE_MISMATCH` / `NON_FINITE_VALUE` / `MISSING_TIME_COLUMN` / `INVALID_TIME` / `DUPLICATE_ROW_KEY` / `MATCH_MULTIPLE_CANDIDATES`）把输入解析与特征计算阶段拒绝重包成 `BATCH_VALIDATION_FAILED` envelope；加载期、运行期、输出校验码原样透传。抛点抛 `ErrorContext{rowIndex, feature, source}`：合并 history+rows 内部索引映射回原始 rows 索引，history 段不填 `rowIndex`；calendar 行级日期解析（timeColumn 读取、ISO/模板/epoch 拒绝、DST ambiguous/nonexistent）沿 `rowDate`/`parseCalendarCell`/`parseDateInput` 链透传上下文，timeColumn 场景无单一特征归属，`feature` 留空；provider 内部不变量（候选计数一致性）抛点保持空 ctx。会话边界把上下文打包进 wire 前缀 `cause=… rowIndex=… feature=… source=…; <detail>`，外层异常对象同时保留结构化上下文，TS 侧按正则解析回 `TabularError` 字段 | 契约字段可选；provider 内部不变量抛点不带行上下文 |
| Prediction 判别联合类型 | `TabularPrediction = ClassificationPrediction | RegressionPrediction`，C++ 侧为 `std::variant<Classification, Regression>`；两接口 `task` 字段编组为 `TabularTask` closed enum。Nitro 0.37.2 编组层不支持 struct 字段内联字符串字面量（`createType` 遇 stringLiteral 抛 "string vs discriminating union enum" 二义性错误；匿名判别联合成员同样不可编组），故 spec/C++ 侧无法把判别字段收窄为字面量；`RunTiming` / `ClassificationPrediction` / `RegressionPrediction` 已从入口 re-export | TS 侧窄化由调用方类型守卫（`p is RegressionPrediction` / `p is ClassificationPrediction`）完成，主仓不提供窄化判别类型；待 Nitro 稳定版支持字段级字面量判别后再在 spec 收窄 |

### 16.1 量化 / 半精度链路（绑定层静态切片落地，CPU 端侧已实跑，非 CPU EP 部分挂账）

core 运行时是 dtype 中立的：`Tensor::fromData` 按 `elementSize(dtype)` 校验字节数、经 `dtypeToOrt` 建 ORT 张量；输出经 `dtypeFromOrt` 回映射、`copyTo` 按原始字节 memcpy。`DType` 枚举与 `elementSize` 已覆盖 Float16 / Int8 / UInt8 等，core 不构成非 FP32 阻塞。本轮把 tabular 绑定层从整条钉死 FP32 放开为四 dtype 静态切片，分层现状：

1. **导出侧（不变）**：现有 spike 导出 `X` 全部 `np.float32`，`verify_contract.py` 比对 schema 声明 dtype 与 metadata 一致（早期强制 `tensor(float)`，已随 B 类边界图放宽）。host 探查：现有族以 `ai.onnx.ml` 域算子为主（`LinearRegressor` / `LinearClassifier` / `TreeEnsembleClassifier` / `Regressor`），不在 `onnxruntime.quantization` 的 core MatMul/Gemm 量化覆盖范围；手工 core Gemm 线性模型的 INT8 动态量化为 weight-only（权重压 int8、激活与图边界仍 `tensor(float)`），Cast 包裹 FP16（`Cast→Gemm(half)→Cast`，图边界仍 float）。这两类图边界保持 float，复用现有 FP32 链路，binder 无需改 dtype。`torch` 缺失，训练期半精度导出路径不可用；TreeEnsemble（XGB/LGB/HistGBM/ExtraTrees）在 ORT ML 域不存在 int8 权重实例化路径（host 探查 `probe_tree_int8.py`，见下）。
2. **schema / contract 校验（已落地）**：`parseDtype` 白名单放开 `float32` / `float16` / `int8` / `uint8`，其余 dtype 加载期 `DtypeCastRejected`；dtype 与模型 metadata 比对链路沿用。int8/uint8 额外校验 `scale > 0`、`zeroPoint` 落在 dtype 范围（int8 `[-128,127]`、uint8 `[0,255]`），越界抛 `ModelContractMismatch`。schema parser 解析可选 `scale` / `zeroPoint`，TS 契约 `BoundaryDtype` 放开四字面量并带可选量化参数。
3. **binder 输入构造（已落地）**：scratch 由 `vector<vector<float>>` 改为字节中立的 `vector<vector<std::uint8_t>>`，`TensorView` 标目标 `DType`、字节数按 `elementSize(dtype)`。逐元素编码：float32 写 float；float16 经 `floatToHalf` 写 half 位模式；int8/uint8 经 `quantizeInt` 按 schema 声明的 `scale`/`zeroPoint` 量化到整型并 clamp 到 dtype 范围。NaN / 非有限值仍在编码前拒绝。
4. **binder 输出解码（已落地）**：按 `tensor.dtype()` 解码到 float buffer——float32 直读；float16 经 `halfToFloat`；int8/uint8 经 `dequantizeInt`（`scale * (q - zeroPoint)`）反量化——再复用 `readOutputsBinding` 的有限 / `[0,1]` / 概率和与标签映射校验，激活规则保持 dtype 无关。
5. **编解码纯逻辑（已落地）**：`engine/quant_codec.hpp` 提供 half↔float 位转换与整型量化 / 反量化往返；host 单测覆盖 half 往返误差、int8/uint8 零位点、越界 clamp 到 dtype 边界，以及 contract 层 scale / zeroPoint 拒绝与合法通过路径。

**量化参数来源口径**：`scale` / `zeroPoint` 由 schema 按 binding 显式声明；binder 不解析模型图内部 QLinear 节点的初始张量。整图静态量化（int8 输入 / int8 输出）的参数须在模型包 schema 中与边界 dtype 一并声明。

**端侧实跑结论（本轮，iOS 模拟器 + Android k62v1）**：

- 6 个 weight-only fixture（FP32 基准 / INT8 动态量化 / Cast-FP16，分类 `q_lr*`、回归 `q_ridge*`）在两端 CPU 上加载与推理通过；分类标签与 host 参考逐行一致，概率有限、和 ≈1；回归值在量化专用绝对容差内。harness 量化用例读取 `probTol` / `valueAbsTol` 放宽容差，标签 / 有限性 / 概率和仍为硬断言。
- CoreML preference 下 4 个量化图加载、推理正常，但 `activeProviders=[CPUExecutionProvider]`。端点归因不证明内部节点落位（§1644 口径边界）；CoreML 侧拒绝节点的原因已按端侧基线 ORT 1.28.2 源码 capability 闸门定位，见下条归因。

**本轮非 CPU EP 量化实跑（Android k62v1 / Android 10 / arm64-v8a / 3.8GB；Android iolite 2607DRA18C / Android 17 / arm64-v8a / 11.6GB；iOS iPhone 18 Pro 模拟器 / iOS 27.2）**：harness `runQuantEp` 遍历本机可用的非 CPU 非 QNN EP，对 4 个量化图（`q_lr_int8` / `q_lr_fp16` / `q_ridge_int8` / `q_ridge_fp16`）逐 EP 加载 → 推理 → 与 host 参考逐格对拍；标签 / 有限性 / 概率和为硬断言，概率与回归值偏差记 `maxDev` 作观察，进程全程存活。

| 平台 | EP | q_lr_int8 | q_lr_fp16 | q_ridge_int8 | q_ridge_fp16 | FP32 reg（`runProviders`） |
|---|---|---|---|---|---|---|
| Android k62v1（10 / 3.8GB） | XNNPACK | OK | **FAIL** `MODEL_LOAD_FAILED: xnn_create_fully_connected_nc_tensor(float16) returned 5` | OK | **FAIL** 同上 | OK |
| Android k62v1（10 / 3.8GB） | NNAPI | OK | OK | OK | OK | OK |
| Android iolite 2607DRA18C（17 / 11.6GB） | XNNPACK | OK (dev 0.0000) | OK (dev 0.0006) | OK (dev 0.0000) | OK (dev 0.0531) | OK |
| Android iolite 2607DRA18C（17 / 11.6GB） | NNAPI | OK (dev 0.0000) | OK (dev 0.0000) | OK (dev 0.0000) | OK (dev 0.0000) | OK |
| iOS 模拟器 | XNNPACK | OK | OK | OK | OK | OK |
| iOS 模拟器 | CoreML | OK | OK | OK | OK | OK |

- 两台 Android `listProviders` 均为 CPU / XNNPACK / NNAPI（无 QNN）；iOS = CPU / XNNPACK / CoreML（无 NNAPI）。各 EP 加载后的 `activeProviders()` 均回落 `CPUExecutionProvider`（端点归因，非节点落位证据，口径不变）。
- **XNNPACK f16 设备差异**：float16 全连接 tensor 的创建支持随设备后端不同——k62v1 的低端 CPU 后端返回状态码 5（不支持参数），session 加载期即失败；iolite（Android 17）与 iOS 模拟器的 XNNPACK、两台 Android 的 NNAPI 均可创建并推理通过。这是 EP 后端 dtype/算子能力的设备相关差异，非绑定层或契约拒绝；int8 动态量化图各端 XNNPACK/NNAPI/CoreML 均通过。
- 本轮只验证加载 / 推理 / 数值对 CPU 基线 / 进程存活；逐节点落位已由 session Profiler JSON 接入（#351，见排期口径段），但 CoreML / NNAPI 把子图编译成单节点，子图内部逐算子不可见，分类按"EP 子图节点 + CPU 兜底节点"计数分桶；io 版端点归因分类恒 `AssignmentNotVerified`，不据此输出 ep-only / mixed 判定。

**CoreML EP 量化图落位归因（源码闸门 + host ORT 1.32 `GetCapability` 对照，端侧 1.28.2 与 host 版本差异未逐一核）**：

- **配置前提**：iOS legacy factory 路径 `OrtSessionOptionsAppendExecutionProvider_CoreML(options, 0)`，flags=0，未置 `COREML_FLAG_CREATE_MLPROGRAM(0x10)`，走 **NeuralNetwork 模型格式**（`create_mlprogram=false`）。capability 判定链：MLProgram 专属 builder 拒 → op-set 区间 → 逐输入 dtype 闸（NN 路径仅 FLOAT 放行；FLOAT16/INT64 仅 MLProgram 放行）→ 算子特例闸。
- **INT8 动态量化图**（`DynamicQuantizeLinear → Mul → MatMulInteger → Cast → Mul → Add → [Softmax]`）：`DynamicQuantizeLinear`、`MatMulInteger` 在 CoreML EP 算子注册表（`op_builder_factory.cc`）**无 builder**，直接拒；`Cast` 走 NN 路径特例闸（仅接受前序 ArgMax、输出 INT32），本图前序为 MatMulInteger、to=FLOAT，拒。残留 FLOAT 小段（scale Mul、反量化 Mul、Add、末端 Softmax）dtype 与 builder 均通过 capability 闸。host 对照 NN 格式接受节点：`q_lr_int8` 4/7、`q_ridge_int8` 3/6。
- **Cast-FP16 图**（`Cast → MatMul(half) → Cast → [Softmax]`）：`MatMul` 激活/权重 FLOAT16，NN 路径 dtype 闸拒；两个 `Cast` 被 NN ArgMax/INT32 特例闸拒。host 对照 NN 格式：`q_lr_fp16` 1/4（仅末端 FLOAT Softmax）、`q_ridge_fp16` 0/3；对照 **MLProgram** 格式两图 4/4、3/3 全接——half 链路在 MLProgram 下可被接管，NN 路径被 dtype 闸挡住。
- **分区策略**：未注册 / 被拒的核心计算节点把图切成互不连通的 FLOAT 小段；`on_group_closed` 只丢弃"全 trivial"组，非 trivial 小段理论保留，但 CoreML↔CPU 往返开销大于收益。既有纯浮点 MLP（全 FLOAT、已注册算子）可被接管，反证 CoreML EP 整体可用，问题集中在量化算子与 dtype，而非 EP 失效。
- **残留不确定项**：被接受的 FLOAT 小段在端侧 1.28.2 是否真正建成 CoreML 子图并跑在其上，`activeProviders` 端点归因无法证明；逐节点归属由 session Profiler JSON 提供（#351 已接入，见排期口径段），CoreML 子图粒度受单节点编译限制。CoreML half 链路接管所需的 `CREATE_MLPROGRAM(0x10)` flags 已经 `ModelFormat=MLProgram` 选项开放（#352，legacy 工厂翻译 flags、macOS name-based 透传、tabular `providerOptions` 打通）；INT8 权重依赖的 DQL/MatMulInteger 不在 CoreML EP 支持集，图内动态量化无法落到 CoreML。
- **导出侧 IR 版本约束（踩坑）**：端侧打包 ORT 在 `Model` 构造的 IR 上限闸拒绝 `ir_version` 超出其编译 onnx 版本的模型（`model.cc`，报 "Unsupported model IR version"）。`helper.make_model` 按本机 onnx 库默认产出 IR 14，既有 skl2onnx 包为 IR 8；导出脚本统一把每个模型 `ir_version` 固定到 8（与既有包基线对齐），否则端侧加载期即 `MODEL_LOAD_FAILED`。

**仍挂账（host 纯逻辑层不覆盖）**：

> **排期口径（本轮拍板）**：所有 EP 相关事项（非 CPU provider 实跑、节点级落位 Profiler、CoreML/MLProgram flags 开放、非 CPU 长稳与更宽模型族回归）统一推迟到 **P2 最后一轮**集中处理，当前先推进 tabular 引擎 / 绑定层 / 预算建模等纯开发项，不在 EP 真机验收与落位证据上投入。

> **口径更新（本轮收尾）**：上述推迟已基本解锁——除 **QNN 实跑**外，节点级落位 Profiler、CoreML MLProgram flags 开放、非 CPU 长稳与更宽模型族回归均已落地并端侧实跑（见下）。QNN 仍延后（bring-your-own QAIRT SDK / HTP，当前真机未探测到）。
>
> **QNN 追加更新（2026-12-29，SM8750 / v79）**：借到的高通真机（SM8750，Snapdragon 8 Elite，HTP v79，Android 17）上 QNN 链路已探通——三族 harness（tabular reg / text bert_ner / vision mobilenet）与 int8/fp16 量化图（q_lr_int8/fp16、q_ridge_int8/fp16）加载、推理、`executionEvidence()` readback 均跑通，无崩溃。结果见本地 `dev/ep-analysis/qnn-sm8750-harness-evidence.md`。QNN 证据基准仅限 SM8750/v79：iolite SM6435 HTP unsupported（白名单 + FastRPC，不阻塞），其余 SoC 无 QNN 栈；其他 SoC 仅 CPU/XNNPACK/NNAPI 旁证。#392 已收口。

- **[EP，量化实跑]** 非 CPU 量化 EP 已在 Android k62v1 实跑 XNNPACK / NNAPI、iOS 模拟器实跑 CoreML / XNNPACK（weight-only INT8 与 Cast-half 图，结果见上表）；QNN 先前延后（bring-your-own QAIRT SDK / HTP）。**SM8750/v79 追加（2026-12-29）**：4 个 weight-only 量化 fixture 经 QNN EP 全部加载/推理 OK、数值在量化容差内——int8 两图 evidence `mixed`（部分节点上 HTP：q_lr_int8 7/7、q_ridge_int8 6/6），fp16 两图 `cpu-only`（QNN 未接管：q_lr_fp16 2/2、q_ridge_fp16 2/2）。CoreML 侧拒绝原因已按源码闸门定位（算子注册缺失：DQL/MatMulInteger；NN 路径 dtype/Cast 闸：half 与非 ArgMax-Cast，见上归因）。
- **[EP，节点级落位 Profiler #351，已接入]** core 接 ORT session profiling（默认关，诊断开）：`SessionOptions.profilingFilePrefix` 传绝对可写前缀（core 不自行解析 / 创建目录）；`EnableProfiling` → 析构 `finishProfiling`（noexcept，全程 try/catch 静默降级）→ `SessionEndProfiling` 取分配器返回的文件名 → ifstream 读回 → JSON reader（下沉 core/common，`nitro_onnx::core`，Error 解耦 ORT-free）解析 trace 事件 → 节点分桶分类。端侧 1.28.2 trace JSON 字段已在 iOS 模拟器与 Android iolite 实证，与 host 1.32 同构：顶层为 array，节点事件 `cat=="Node"`，归属在 `args.provider`（规范 EP 名），另有 `args.op_name` / `args.node_index` / 顶层 `dur`(µs) / `ts`。分类器 `classifyExecutionByNodes`：total==0 → `AssignmentNotVerified`；target 计数==0 → `CpuOnly`；==total → `EpOnly`；否则 `Mixed`；target 名按规范名精确匹配。SessionImpl 按请求的非 CPU EP 规范名回填 `executionByNodes` 内部留存；tabular session 已对外暴露 `executionEvidence()` 公共回读出口（先幂等结束 profiling 再读回 trace，`packages/tabular/src/specs/OnnxTabular.nitro.ts` 598）。harness 已在 iOS 模拟器与 Android iolite 端侧 readback 验证：未传 `profilingFilePrefix` 时条目为 `not-collected`（profiling is disabled）；传入裸文件名前缀后跑一次前向，读回节点并按分类器给出 `cpu-only/ep-only/mixed` 判定（当前窄 reg 模型两端均落 `cpu-only[1/1]`，探针验证的是 readback 链路与开关语义，非 EP 接管）。`activeProviders()` 仍是 IO 端点归因，不等于节点落位，口径不变。CoreML / NNAPI 把子图编译成单节点，子图内部逐算子不可见，分类只能按"EP 子图节点 + CPU 兜底节点"计数分桶；同一节点多次 run 重复出现，计数重复不影响 0 / 非 0 / 全占判定。
- **[EP，CoreML MLProgram flags #352，已开放]** core EpRegistry 解析 CoreML `ModelFormat` 键：`MLProgram` → 置位 `COREML_FLAG_CREATE_MLPROGRAM(0x10)`；`NeuralNetwork` / 空 → 0；其他键或非法值返回 false 带原因。iOS legacy 工厂翻译 flags，macOS name-based 路径 verbatim 透传；tabular spec `providerOptions: Record<string,string>` 打通透传。iOS 模拟器 `ModelFormat=MLProgram` 加载 reg 对拍 OK，证明 flags 翻译链路生效；Android 无 CoreML（`mlprogram:no-coreml`）。
- **[EP，非 CPU 长稳 + 宽模型族 #353，已回归]** 长稳（单会话 20 轮 × 1000 行 + 3 会话重建）：iOS 模拟器 XNNPACK / CoreML 存活无崩；Android iolite（17 / arm64-v8a / 11.6GB）XNNPACK OK（median 13.5ms，heap 13.0MB）、NNAPI OK（median 11.0ms，heap 16.7MB），3 会话重建全 OK。宽模型族（wide8 / wide / wide64 reg 对拍）：iOS 模拟器 CoreML 三 OK；Android iolite NNAPI 三 OK；两端 XNNPACK 三全 `FAIL(MODEL_CONTRACT_MISMATCH): output batch count (1) does not match input rows (8)`。**2026-12-31 更正与收口**：这些 wide fixture 不是 TreeEnsemble 而是 MLP（`… MatMul → Add → Relu → MatMul → Add → Reshape([-1,1])`），真正含 `TreeEnsembleRegressor` 的是窄模型 `reg`（XNNPACK 无 kernel、整图回退 CPU，所以它不塌缩）。根因已由真机 trace 定位：XNNPACK 把符号批维解析成 1，Gemm 拿到 `[8,8]` 真实输入却输出 `[1,1]`，其余行在 EP 内丢弃；固定批模型同 EP 正确（`[4,3] → [4,1]`）。已在载入期加闸门 `PROVIDER_REQUIRES_STATIC_BATCH`（动态批 + XNNPACK 组合直接拒），详见 §16.4.12。
- ~~**[EP]** XNNPACK 宽模型 batch 塌缩上游归因~~ —— 已于 §16.4.12 收口（真机 trace 定位到符号维被解析为 1 + 载入期闸门）；节点级 Profiler 在非 CPU 子图被编译成单节点时粒度受限。`executionByNodes` 已由 tabular `executionEvidence()` 出口消费（见 §16.1 #351 段）；core 层独立 TS 回读出口未单独暴露，当前消费点在 tabular session。QNN 实跑链路已在 SM8750/v79 harness 探通（见上；跨机型无可行 QNN 设备，#392 已收口）。
- **B 类边界 dtype 图（half/int8 直接作为输入或输出张量，非图内权重量化）**：host ORT CPU 已用 `probe_boundary.py` 跑通四类——half 输入（Cast→float 计算）、int8 输入（Cast→float×scale）、half 输出（Cast→FLOAT16）、int8 输出（QuantizeLinear→INT8），边界张量 dtype 被 ORT 接受、输出有限；half 往返 rel ≈ 2e-5~2e-4，int8 边界受量化步长约束（回归小分母放大相对误差，int8 边界输出不适合承载连续回归值）。core `dtypeFromOrt` 已覆盖 Float16/Int8/UInt8，binder 输入编码 / 输出解码分支与白名单对齐。**端侧 Android 真机已验收**：四类边界图（`bd_half_in` / `bd_int8_in` / `bd_half_out` / `bd_int8_out`，由 `export_boundary_fixtures.py` 生成入 harness）在 iolite Android 17 arm64-v8a CPU 上加载 / 推理通过——half/int8 输入编码与 half/int8 输出解码往返 OK，分类标签 + 概率、回归值逐格对拍落在放宽容差内（分类 probTol 0.05、half 回归 abs 0.02、int8 回归 abs 0.06），输出有限；int8 输出为 0.05 量化台阶，反量化值与 host 参考一致。**iOS 模拟器已验收**：同样四类边界图在 iPhone 16 Pro（iOS 18.1）模拟器 CPU 上加载 / 推理往返 OK，分类标签 + 概率、回归值逐格对拍落在同一放宽容差内，无非预期 FAIL/ERROR/崩溃。`verify_contract.py` 已放宽为 schema 声明 dtype 与 metadata 一致比对，不再强制 `tensor(float)`。
- **TreeEnsemble ML 域 INT8 不可实例化（host 实证，`probe_tree_int8.py`）**：9 个树 fixture（RF/XGB/LGB/HistGB/ExtraTrees/gbm）的 TreeEnsembleClassifier/Regressor 权重全部是节点 **attribute**（分裂阈值 `nodes_values`、叶值 `class_weights`/`target_weights`、`nodes_hitrates` 为 FLOATS；id 类为 INTS），不在 initializer 张量里；标准 ONNX ML schema 没有 int8 属性槽位。ORT 动态量化注册表只含 Add/Conv/Gemm/MatMul/Attention/LSTM 等 core 域算子，不含 TreeEnsemble*；显式把 TreeEnsemble 加入 `op_types_to_quantize` 后 initializer diff 为空、无 int8 initializer 产出（被静默跳过）。`skl2onnx` 的 `dtype` 参数已弃用移除，`convert_xgboost`/`convert_lightgbm` 无树权重量化选项。结论：GBDT 减量只能走模型侧剪枝/限深/限树数，ONNX 标准树算子不支持 int8 权重；不在绑定层做 TreeEnsemble INT8 开放。
- **其余 dtype 收口**：int16/uint16/uint32/float64/bool 不进绑定层白名单，加载期 `DtypeCastRejected`；`int32`/`int64` 仅放开在**输入**边界（纯整数索引，校验见 §3.2.1），输出边界仍拒绝。TS 契约拆 `InputDtype` / `OutputDtype`，contract 拆 `parseInputDtype` / `parseOutputDtype`，binder 不另设静默回退。

**复核记录（本轮）**：绑定层四 dtype 编码 / 解码、schema 量化参数、contract 校验与 host 往返 / 拒绝断言均已落地；core `DType`/`elementSize` 覆盖 Float16/Int8/UInt8 不构成阻塞。CPU 端侧量化 fixture 已入 harness 并两端对拍通过；B 类边界四类图 host CPU 可行性已探查（`probe_boundary.py`），Android 真机与 iOS 模拟器往返均已通过（`export_boundary_fixtures.py` 生成 fixture）；TreeEnsemble ML 域 INT8 已经 host 实证不可实例化（`probe_tree_int8.py`）；非 CPU EP 量化实跑本轮部分落地（Android XNNPACK/NNAPI、iOS CoreML/XNNPACK，见 §16.1 表）；QNN 链路已于 SM8750/v79 harness 探通（三族 + int8/fp16 量化图，见 dev/ep-analysis/），不据 host 纯逻辑断言承诺端侧数值。

**增补（2026-12-30，整数索引输入）**：输入 binding 边界放开 `int32`/`int64` 纯整数索引（输出边界维持 float/half/int8/uint8）。`value_cast.hpp` 新增 `tryConvertInt32` / `tryConvertInt64`：编码前校验 finite + 精确整数 + 范围，int64 限 double 安全整数 `|x| ≤ 2^53-1`，越界 / 非整数 / NaN 抛 `FEATURE_INVALID`；host 单测覆盖 int32 边界、非整数 / 溢出 / NaN/Infinity、int64 安全区间与越界。契约层拆分输入 / 输出白名单，TS 拆 `InputDtype`/`OutputDtype`。端侧 Gather 整数索引链路已由 `index_i32`/`index_i64` fixture（`export_index_probe.py`，int32/int64 直入 Gather 静态嵌入表、无图内 Cast）三端对拍闭环：正向逐行概率对齐，非整数 / 超 int32 上界 / 超 2^53-1 / null 缺失均在编码前抛 `FEATURE_INVALID`。OneHot 与整数索引组合已由 `onehot_i32`/`onehot_i64` fixture（`export_onehot_probe.py`）端侧对拍闭环，详见 §16.4 算子探针增补。注意 Gather 负索引（如 `-1`）按 ORT 语义是倒数第一行、属合法输入；索引越界（如 `4`，超出嵌入表 [0, V-1]）是 ORT 运行时错误（`MODEL_RUN_FAILED`），不在 binder 编码前拒绝范围内。

### 16.3 Hugging Face 取模普查与可补模型族（调研 + 本机导出族三端对拍）

**通道口径**：本机直连 `huggingface.co` 超时（8s 无响应，`000`）；经 `hf-mirror.com` 镜像可达（首页/API/resolve 均 200，约 1s）。镜像对低流量仓的 `tree` / `siblings` 元数据常返回空，需逐个 `resolve/<file>` 探测真实权重类型；`tags=` 交集过滤在镜像上不生效，返回的是同一批高下载 LLM/GGUF。

**现成 ONNX 表格模型普查结论**：

| 类别 | 普查结果 | 处置 |
|---|---|---|
| 现成可接入 ONNX 表格件 | 仅 `amandaodoo/casas-sklearn-exportar-onnx`：单节点 `LinearRegressor`（`ai.onnx.ml`），IR 8 / opset 18，输入 `X` float32 `[1,3]`、输出 `variable` float32 `[1,1]`。已接入 `static_reg`，host ORT CPU EP 跑通、输出有限 | 已在链路内，无需重复接入 |
| onnx-tag 树 / boosting 仓 | RF / LGB / XGB / GBM 等候选仓发布物多为 pickle / skops / joblib / pth，**非 ONNX**；个别 pipeline 含 `ColumnTransformer` + `OrdinalEncoder` 预处理子图，超出当前 spike 导出范围 | 不在 HF 侧直接取；若用其样本需本机再转 ONNX 并裁掉预处理子图 |
| 高下载 onnx-tag 模型 | 以 LLM/GGUF、NLP/CV 大模型为主，输入输出与张量形态均不适用端侧表格链路 | 排除 |
| 多输入（多 binding）表格 ONNX | HF 无现成双/多输入表格件；当前 `wide_multi`（16+16，图头 `Concat`）为本机构造，更多 binding 叠加走同一路径 | 本机构造，不从 HF 取 |
| 量化表格 ONNX（INT8/FP16） | HF 无现成表格量化件；绑定层已放开四 dtype 静态切片（float32/float16/int8/uint8，§16.1 五层），其余 dtype 加载期 `DtypeCastRejected`；B 类 half/int8 边界图 Android 真机与 iOS 模拟器往返均已通过 | TreeEnsemble ML 域不存在 int8 权重实例化路径（树权重为节点 attribute、quantizer 注册表不含、导出器无选项，见 §16.1 实证）；GBDT 减量只能靠模型侧剪枝/限深/限树数 |

**本机可补模型族（`skl2onnx` 探针已验证可转 ONNX；仅证明可导出，不等于已过 harness 输出重绑 / 概率 / 有限性契约）**：

- 已覆盖：RF clf/reg/sig、GBM reg、XGB clf、LGB reg、MLP clf/reg/wide8/wide64/multi、mc5/mc10（C=5 / C=10 多分类 softmax）、KNN clf/reg、lin_reg、log_reg、gnb、svc、svr；本轮补入 HistGradientBoosting clf/reg、ExtraTrees clf/reg、Ridge、ElasticNet、BernoulliNB；另补入 GradientBoostingClassifier（`zipmap=False`）、MultinomialNB（非负词袋样本）（三端 8 行批量对拍 OK，见 §15.1.1 本轮增补）。
- 原暂缓两族缺口已解：`GradientBoostingClassifier` 不再用默认 `zipmap=True`（概率张量 `proba_output` + ZipMap seq(map)，既有按 `probabilities` 查找的重绑找不到），改 `zipmap=False` 导出，Identity 改名 `probabilities` 出 `[N,2]` 张量后复用既有重绑；`MultinomialNB` 另出 clip 到零的独立非负样本（连续列非负、非严格整数计数），不再喂含负特征的通用合成样本。两族经既有链路对拍通过，TreeEnsembleClassifier 域覆盖补齐。
- 补入 harness 时仍须走既有链路：输出重绑（分类概率列 / 单正类列）、host 参考值提取、有限性与 `[0,1]` / 概率和校验、8 行批量对拍；本机 `onnxruntime.quantization` 动态量化与 `onnxmltools` xgb/lgb 转换器可用，`torch` 缺失（训练期半精度导出路径不可用）。

### 16.2 流式读取 / 小批推理（备选路径，编排已接入，Android 真机与 iOS 模拟器对拍均通过）

**现状耦合**：`predict(rows)` 是一条一次性管线——JS `Array<Record>` 整体序列化进 C++ `vector<RawRow>` → `FeatureEngine.compute` 整批算特征 → 整批 `scratch`/tensor → 单次 `session->run` → 整批输出校验。一次性契约不暴露游标；跨 chunk 增量入口 `processChunk` / `resetStream` 按本节落地（见第 3 条），Android 真机与 iOS 模拟器 chunk 对等性 / reset 冷启动 / 拒绝路径均已对拍通过。

**IO 侧已具备条件**：xlsx 适配层已有 `getRowCount()` / `getColumnCount()` / `getCellValue(row, col)` 逐格读，可做行游标（表头读一次，逐行拼 `TabularBatch`），不必先 `toJSON()` 全量落 JS 数组。

**算子对流式的约束分类**：

| 类别 | 算子 | 流式可行性 |
|---|---|---|
| 行内、无跨行依赖 | `raw`、`difference`/`ratio`/`unit_price`、`transform[]`（`standard`/`minmax` 用 schema 训练期常量，非批内统计）、`time_component`、词表 lookup、`share` 的 `history_and_self` | 可逐行 / 小批，无状态 |
| 有界状态、可增量 | `rolling_*`（窗口 w）、`cumsum`/周期重置、`share` 的 `prefix` | 可流式，但需跨 chunk 保留滑动 / 累计 / 前缀状态 |
| 需全体或组闭合 | `share` 的 `batch`、`groupBy` 分组聚合、批内 `nearest`/`yoy`/`mom`/`same_pos`/`duration`、排序底座行序、`rowKey` 批校验 | 纯逐行不适用；需 schema 白名单排除，或引入组闭合信号 / 两遍回放协议 |

**建议落地顺序**：

1. **先 chunked（小批流式），不做逐行**：读取侧行游标攒到 chunk（如 64/256 行）→ 复用现有整批 `predict(chunk)` → 释放。ORT 动态 batch 轴 `-1` 已现成；主要压 JS 对象数组与 Native 行数组内存，tensor 按 chunk 释放。逐行 N 次 `Run` 有 session 调度 overhead，故取 chunk 而非逐行。
2. **流式白名单（加载期闸门，已落地）**：`engine/streaming_policy.hpp` 的 `classifyStreaming(schema)` 逐特征静态分类，host 纯逻辑单测覆盖三类——`Stateless`（raw/difference/ratio/unit_price/time_component/transform 训练期常量/词表 lookup/history_and_self share，可 chunk 直放）、`IncrementalState`（rows-kind rolling、cumsum、prefix share、index 轴 trend_slope，需跨 chunk 保留滑动/累计/前缀状态，归增量状态机范畴）、`BatchClosure`（batch share、yoy/mom 周期对齐、duration 窗口、time 轴 trend_slope，需全体/组闭合，纯 chunk 不可满足）。判定结果给出 `chunkDirectlyRunable` / `hasIncrementalState` / `hasBatchClosure` 与逐特征 reason；schema 命中 `BatchClosure` 时退回整批或拒绝。
3. **增量状态机（host 层已落地，编排 / 桥接 / API 已接入）**：本轮在 engine 纯逻辑层落地 `StreamingFeatureEngine`（`feature_engine.hpp/.cpp`）与会话级 `StreamState`（`streaming_state.hpp`）——cumsum running/prevKey、rows-kind rolling 队尾样本、prefix share 分子累计（sum/count/max/min/hasMissing）按分组跨 chunk 保留；`processChunk` 按到达序分「行内无状态 pass」+「增量 pass」两段。**事务式提交（draft 副本）**：增量 pass 在持久状态的草稿副本 `draft_` 上计算，不直接写 `state_`；`TabularEngine` 完成 Tensor 构造与 ORT 推理后调 `commitDraft()` 才把草稿提升为持久状态，feature 解析 / Tensor 构建 / ORT 任一步抛错则草稿丢弃、`state_` 停留原状，同一 chunk 重试从上次已提交状态重算、不重复累加 cumsum / rolling / prefix；`resetStream()` 同时清空持久状态与未提交草稿。覆盖子集：cumsum、rows-kind rolling（mean/min/max/std/variance，含 includeCurrent 两种口径）、prefix share（sum/mean/max/min，skip/propagate）；构造期对 BatchClosure 与未移植算子（index 轴 trend_slope、yoy/mom、duration 窗口）抛 `ConfigInvalid`。host 对等性单测以整批 `compute` 为参考，分 chunk 逐格比对（含分组交错、reset 冷启动、未提交草稿丢弃后重试不双算）。**编排 / 桥接 / API 已落地**：`TabularEngine::processChunk` 懒建会话级 `StreamingFeatureEngine`，复用整批跑批段（准入闸：空批、静态 batch 模型不接受 chunk、行数与预算闸；feature/tensor/run 三段计时、RSS 增量与固定槽观测同 `predict`），`resetStream()` 清持久状态；Nitro session 桥接 `processChunk(rows)` / `resetStream()`，复用 admitRun、会话锁与批量校验 envelope 映射；`resetStream()` 与运行入口同口径准入——存在 in-flight 任务（predict / processChunk / runStream）时抛 `RunInProgress` 拒绝，避免在运行中途清空游标；TS spec 暴露同名 chunk 方法，nitrogen codegen 同步生成产物。**端侧实跑已验收（Android 17 真机 iolite 2607DRA18C，arm64-v8a）**：8 个可流式 fixture（cumsum、rows-kind rolling mean/min/max/var_p/std_p、prefix share、分组 rolling）按各自分块切分 `processChunk` 聚合，与整批参考值逐格对拍（1e-5 相对容差）全部 OK；`resetStream()` 冷启动 4 行状态归零重算 OK；5 个拒绝 fixture（time-axis trend_slope、index-axis trend_slope、mom、yoy、duration 窗口）首个 chunk 抛 `CONFIG_INVALID`，分类与 reason 符合预期；无非预期 FAIL/ERROR/bad_alloc/SIGSEGV。**iOS 模拟器已验收**：同一组可流式 / reset / 拒绝 fixture 在 iPhone 16 Pro（iOS 18.1）模拟器 CPU 上复跑，`processChunk` 聚合与整批参考逐格对拍 OK、`resetStream()` 冷启动归零重算 OK、5 个 BatchClosure fixture 首个 chunk 抛 `CONFIG_INVALID`，无非预期 FAIL/ERROR/崩溃。history 在流式路径不接入、不随游标增长；timeOrdered 特征跨 chunk 排序不在范围，到达序即排序序。

**约束**：现有契约是一次性 `TabularBatch`；流式需新 API（chunk 迭代器或回调）并把 `FeatureEngine` 拆成增量状态机，属结构性重构，不是加参数。`history` 是外部一次性传入集合，不随游标增长。

4. **Native pull 式流式 API（`runStream`，已落地，双端对拍通过）**：与第 3 条 JS 侧分块 `processChunk` 不同，这是读取侧攒批之外的第二条路径——native worker 线程逐行从 JS 拉取数据源、内部攒到 `chunkSize` 行再复用 `processChunk` 前向、每批结果经 `onChunk` 回调吐回；JS 侧不驻留整批行数组，驻留内存只随 chunk 工作集 + 有界增量状态走。TS 签名：
   ```ts
   runStream(
     nextRow: () => Promise<Record<string, CellValue> | null>,
     chunkSize: number,
     onChunk: (predictions: TabularPrediction[]) => void,
   ): Promise<void>;
   ```
   **出口形态取舍**：pull 取值必须能把行带回 worker，因此 `nextRow` 走可 await 的 Promise；裸 `void` JS 回调从 native 调用是 fire-and-forget（`callAndForget`），不等结果，不能用于回传值。native 侧对 `nextRow` 的外层 Promise 与内层行 Promise 双层 `await().get()` 解包，命中 `null` 即数据源耗尽。**线程与锁**：拉取 `nextRow` 与 `onChunk` 回调都在 worker 线程，全程不持 session 互斥锁（否则 JS 线程回调 native 取锁会死锁）；`assertLoaded`、`engine_.processChunk`、计时 / RSS 读取在独立 `unique_lock` 段内完成；准入闸复用 `admitRun` / `SyncRunGuard` / `RunGuard`，结果映射、`BatchValidationCause`→`BatchValidationFailed` envelope、`lastTiming_` 写入与 `processChunk` 同口径。**参数校验**：`chunkSize` 须 finite、≥1、为整数（`trunc(chunkSize)==chunkSize`，拒绝 1.9 / 0.5 这类小数截断）、≤`kMaxBatchRows`；非有限 / 非正整数抛 `ConfigInvalid`，越界抛 `BatchTooLarge`。校验在 worker 闭包内抛出（Promise reject 通道，经 `toTabularError` 映射出 `code`）。同步段直接 throw 的 C++ 异常被 Nitro 转成 `JSError`，不经过 `toTabularError` 映射，JS 侧拿不到 `.code`，故校验不能放在 `callMethod` 同步段。**逐行编组对齐**：worker 逐行拉到的 `Record<string, CellValue>` 先经列对齐桥落进列式 `RawTable`——chunk 内列名取并集，缺失单元格按行填 monostate，后出现的列不为前行补位、不把后行值错赋前行；中间行缺列、后续重现的列同样按行对齐。**端侧验收**：Android 真机（k62v1, arm64-v8a, Android 10）与 iOS 模拟器上，8 个可流式 fixture（cumsum、rows-kind rolling mean/min/max/var_p/std_p、prefix share、分组 rolling）由 `nextRow` 逐行拉出、内部分块聚合，与整批参考值逐格对拍 `maxDev=0`；`chunkSize=0` 被拒为 `CONFIG_INVALID`；无非预期 FAIL/ERROR/崩溃。**已定口径（源 reject / chunk 失败）**：`nextRow` 源 reject 或 chunk 内 feature 解析 / Tensor 构建 / ORT 任一步失败时，异常上抛、Promise reject、当前 chunk 结果丢弃。增量状态停留在上一已提交点：事务式草稿机制保证失败 chunk 的 `draft_` 不提升到持久 `StreamState`，cumsum running / rolling 样本 / prefix 累计不会被部分写入，重试同一 chunk 从上一已提交状态重算、不重复累加；单次 chunk 失败无需调用方显式 `resetStream()`，仅要彻底放弃游标、回到冷启动时才调 `resetStream()`（且须在无 in-flight 任务时）。**已知边界（分组高基数，已设硬上限）**：`StreamState` 的 cumsum / rolling / prefix share 三 map 按分组 key 分桶，条目数 = 去重分组 key 数，随行数 / 去重基数增长；value 内部有界（rolling 样本 ≤ 窗口，cumsum / prefix 为标量）。schema 不带基数字段，加载期无法静态预判；淘汰老 key 会使累计、窗口连续性、前缀分母断裂（key 回归被当新分组），属静默错误，不做 LRU 淘汰。运行期按会话总条目数设档位上限 `kMaxStreamGroupEntries`（`low`/`mid` 250k、`high` 500k）：已有槽位复用不计入，新增槽位达上限抛 `BATCH_TOO_LARGE` fail-closed，不清空、不淘汰。**条目字节口径**：节点摊销 48 B（map 节点 + `std::string` 对象）+ key 固定计费 64 B + 分配器 chunk 48 B + 桶摊销 16 B + 状态值（`CumSumState` 32 / `RollingState` / `PrefixShareState`）；rolling 窗口样本有界（≤ window size）另计。短 key 每条目 ≈208 B，实测 205–217 B（k62v1）。该分解现由纯观测出口 `estimateStreamResidentBytes` 承载（`featureMapBytes` + `cumsumBytes` / `rollingBytes` / `prefixBytes`，每条目 = map 节点摊销 + key 字符 + 状态值，rolling 另加 `rollingSamples × sizeof(RollingSample)`），并回传各 map entry/bucket 数、实际 key 字节总数与样本数等实测事实；**三维分解**即 map 节点 / key 字符 / 状态值（rolling 样本单列）。出口字节为固定系数**结构估算、非上界**：未计哈希桶数组、rehash 余量、分配器元数据 / arena 保留、碎片与 rolling deque 的 block/map 容量，真实 key 还可能超固定计费长度，实际 resident 可高于估算；250k 槽位条目本体按实测 ≈53–92 MB（低配机，含 chunk 抖动与分配器保留），不是上界。**该阈值已按实测回推，不再是占位**（2026-12-31，k62v1 3.96 GB / iolite 11.67 GB，§15.1.1「常驻标定」小节）：低配机 250k 个独立 cumsum 分组实测额外 **53–92 MB** 进程 RSS（warm / cold 两轮），iolite 同构造 90–169 MB，峰值进程 RSS 360–503 MB、无 LMK / `bad_alloc`；同批行数喂**非分组** cumsum 的对照轮自己就涨 71–125 MB，说明 chunk 抖动与分配器保留占增长大头，单条目边际成本只能给区间（94–370 B），**不能当上界**。据此把结构估算的单条目系数从节点 48 + key 64 + 状态 32 = 144 B 补上 allocator chunk 48 B 与桶摊销 16 B，改为 208 B（`kResidentAllocBytes` / `kResidentBucketBytes`），并给档位定值：`low` / `mid` 250,000（实测总量 53–92 MB 的点），`high` 500,000（iolite 实测：净增 155.2 MB、峰值 493 MB，同机非分组 control 同 500k 行净增 235 MB，该档不靠外推）。Mid 无真机基线，仍与 Low 同值、不做外推。

### 16.4 Time Series Forecasting（P2 独立子契约，设计冻结）

> 状态：P2 首发设计，host 纯逻辑 → engine 编排 → TS/桥接 → fixture 双端对拍分期落地。本节冻结契约取舍；实现细节以本节为准，与 §2.2 / §15 里程碑互引。

**定位**：端侧有序时间序列 → 引擎内滑窗切片 → 直接多步（direct multi-step）预测。首发收口：多协变量输入 `[N, L, F]`、小 MLP / 线性头（core ops Gemm）、direct 一次出 H 步；递归（recursive）多步、树模型时序、特征层滞后（lag）算子后续增强 —— **这三种增强已于 2026-12-31 落地，见 §16.4.5**。

**已拍板取舍（2026-12-30）**

| 维度 | 首发口径 | 后续增强 |
|---|---|---|
| 切片责任 | **引擎内滑窗展开**：调用方传按 `timeColumn` 排序的有序序列，schema 声明 `windowLength`/`horizon`/`stride`，引擎切窗堆叠 | 调用方自行切窗的透传模式（后续） |
| 输入形态 | 多协变量 `[N, L, F]`（F = 目标滞后列 + 协变量，列序对齐 `columns`） | 单变量 `[N, L, 1]` 窄口径 |
| 多步方式 | **Direct**：模型一次输出 `[N, H]` 向量，不回灌 | Recursive 递归（预测回灌，与流式游标耦合） |
| 模型族 | 小 MLP / 线性头（core ops） | TreeEnsemble 序列输入时序 |

**Schema 扩展**

- `task: "forecasting"`（新增枚举成员，与 `classification` / `regression` 判别并列）。
- `timeColumn`：**forecasting 必填**；窗口顺序按该列解析出的非降序日历序，引擎不重新排序；缺列加载期拒绝。时间粒度日级，同日不同时刻判相等。
- 时序参数（schema 级，加载期校验正整数）：
  - `windowLength`（L，回看步长，≥1）；
  - `horizon`（H，预测步长，≥1）；
  - `stride`（窗滑动步长，≥1，缺省 1）；
  - `target`（监督标签列名；训练导出侧用于对齐未来 H 行标签，推理输入窗不含未来行，首发推理不校验该列）。
- 输入绑定：shape 形如 `["N", L, F]`，`N` 为动态窗批量轴，L 为固定整数回看维，F 固定整数协变量维；`columns.length === F`，列序对齐 F 维。输入 rank=3（首发收口，不接受高于 3 维）。
- 输出绑定：`task: "forecasting"`，`kind: "regression"`，`activation: "identity"`，shape `[N, H]`；不携带 `labels` / `classAxis` / `positiveClassIndex`。H 由 schema `horizon` 定值，加载期与 metadata 核对。

**切片与样本口径**

- 序列按 `timeColumn` 解析为日历序；**首发收口单条有序序列**：调用方传入整条序列，引擎全局滑窗，不按 `groupBy` / 序列 ID 分组独立成窗（多序列分组见下端挂账）。序列须已按时间非降序；引擎不重新排序。
- 窗 i 输入区间 `[i·stride, i·stride+L)`；direct 训练口径标签区间 `[i·stride+L, i·stride+L+H)`（标签列由导出/fixture 侧对齐，不进推理输入）。
- 训练口径可生成样本数 `N = max(0, floor((T − L − H)/stride) + 1)`；推理口径：序列 T ≥ L 至少出尾部一个窗，预测未来 H 步，窗数 `(T−L)/stride+1`（不扣 H）。T < L 拒绝（序列长度不足，错误码见下）。
- 窗内 L 步顺序与时间序一致；特征层先对序列每个位置算位置级特征（现有 `raw` / `time_component` / `rolling` / `cumsum` 等复用），产出 `[T, F']`，再按窗重排堆叠为 `[N, L, F']`。滞后阶数（t−k）首发由调用方在 source 列 / 训练侧提供，特征层 lag 算子挂后续。

**特征与绑定层落点**

- 位置级矩阵 `[T, F']` 复用现有 `FeatureEngine` 输出；切片堆叠是时序专属编排层，落在 `FeatureEngine` 之后、`buildInputs` 之前。
- 绑定层按 schema 声明的三维 shape 排布张量；ORT 图内部按需 flatten `[batch, L·F]`，绑定层不假设图内 reshape 细节。
- 输出解析：每窗一条 `[H]` 回归向量，有限性校验沿用回归口径；不做概率/标签映射。

**API 形态**

- 预测结果判别联合新增 `ForecastingPrediction { task: "forecasting"; values: number[] }`（每窗 H 步，顺序与窗序一致）。三个预测类型的 `task` 均为各自字面量（`"classification"` / `"regression"` / `"forecasting"`），供判别联合按 `task` 精确收窄。
- 入口：**首发复用 `predict`**（task=forecasting 时返回 `values` 向量预测，桥接面最小）；独立 `forecast(series, options?)` 序列语义入口挂后续增强。不向调用方暴露内部窗索引。
- **history 口径**：`PredictOptions.history` 仅供行级任务做特征上下文派生；forecasting 拒绝传入 `history`（history 行不参与时序窗口切片，无法补足 `windowLength`），调用方须把完整有序序列放进 `rows`。

**校验与错误**

- 加载期：L/H/stride 须为 ≥1 整数；forecasting 必须声明 `timeColumn`（缺列 → `MISSING_TIME_COLUMN`）；forecasting 输出不得带分类字段；输入 rank=3、输出 rank=2；metadata 维度与 schema 不符 → `MODEL_CONTRACT_MISMATCH`。
- 运行期：序列长度不足 L → 新增 `SERIES_TOO_SHORT`（顶层码，不走批次 envelope）；该短序列判定在静态 batch 校验之前执行，错误码不随模型 batch 类型改变（静态 batch=1 模型短序列同样返回 `SERIES_TOO_SHORT`，不回退 `MODEL_CONTRACT_MISMATCH`）；`timeColumn` 缺失值 / 不可解析 / 非降序 → `INVALID_TIME`；forecasting 传入 `history` → `CONFIG_INVALID`；静态 batch 模型的派生窗数与 `fixedBatch` 不符 → `MODEL_CONTRACT_MISMATCH`（调 ORT 前拒绝，不等 Runtime 报错）；窗内任一位置特征缺失/非有限，沿用 `FEATURE_INVALID` / `NON_FINITE_VALUE` envelope 口径；输出元素非有限 → `OUT_OF_RANGE_OUTPUT`。
- 准入闸：样本数 N、元素总量 `N·L·F` 纳入现有 batch/预算闸；预算接口区分输入序列长度 T 与结果窗数 N——part① 按 T 反推 `N·L·F`，part④ 结果按 `N·H`（不按 `T·H`，避免过度估算误拒合法批次）；容量估算的乘法/加法分步 checked（公共 `checkedMul`/`checkedAdd` helper，先判除再相乘、判除再相加；固定字节估算器的二次乘法与分组键求和同样走 checked，溢出回退哨兵 max 而不回绕成看似合理的小值），任一乘积/和溢出即 fail-closed 拒绝，不依赖上游整数范围保证算术安全；时序常驻状态不跨调用（与 P0 一次性口径一致，跨会话序列状态另走流式 §16.2）。

**分期实现**

1. host 纯逻辑 TU：schema parser 接受 forecasting task / 时序参数 / 三维输入 / 多步输出；`output_reader` 支持 `[N,H]` 向量回归；parser 单测覆盖正向与拒绝路径（不链接 ORT）。**已落地**：schema/contract/reader/结果宽度闸 host 侧，`SERIES_TOO_SHORT` 三端登记；输入侧 `N·L·F` 元素总量估算随分期 2 三维 `buildInputs` 接入。
2. engine：序列切片堆叠编排、三维 `buildInputs`、多步 `readOutputs`；准入闸与计时/RSS 出口复用现有三段。**已落地并端侧验证**：`forecast.hpp` 窗起点/窗数纯逻辑；`buildInputs` 三维 `[N,L,F]` 布局；预算闸 `N·L·F`；`predict` 按窗数取输出批次。
3. TS spec 类型 + Nitro 桥接 / codegen 产物 + 错误码三端一致核对。**已落地并端侧验证**：`ForecastingPrediction{task,values}` 入判别联合，三处桥接循环映射 `forecastValues`，codegen 重生成；iOS / Android JSI 构建与对拍通过。
4. fixture：本机构造小 MLP（`[batch, L·F]` → `[batch, H]`）导出 ONNX，reference 对拍；harness Android 真机 + iOS 模拟器双端对拍。**已落地**：`dev/tabular-spike/export_forecasting.py` 产出 `ts_mlp.onnx` + schema/reference/metadata/manifest，`verify_contract` 三维分支通过；iOS 模拟器（iPhone 16 Pro）+ Android iolite（2607DRA18C，17 / 11.6GB）+ Android k62v1（10 / 3.8GB）三端三窗逐格对拍 OK，数值一致。
5. 台账回填双机型基线；阈值/常驻水位纳入 §11.4 既有标定口径，不单独定值。**已回填**：见下端侧实跑表；ts_mlp 为 3 窗 × H=2 小 fixture，不单独定值，水位随既有 clf/reg 基线口径观察。

**端侧实跑（ts_mlp：L=3 / F=2 / H=2 / stride=2 / T=8 → 3 窗，direct MLP `[N,3,2]`→Flatten→Gemm→`[N,2]`，CPU）**

| 端 | 机型 | tot ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 0.13 | 10.1 | 0.0 / 0.0 / 16.0 | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.29 | 13.5 | 4.0 / 0.0 / 44.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.47 | 12.2 | 0.0 / 0.0 / 0.0 | OK |

- 三窗 reference（H=2）：win0 `[-0.12800787,-0.08146162]`、win1 `[0.03651442,-0.07064871]`、win2 `[0.15817302,-0.18117811]`；三端回读逐格一致（容差内），无 FAIL / 非有限 / 崩溃。
- host 复核：`npm run test:parser` 789 checks 0 failures；harness `npx tsc --noEmit` 绿。
- Android 双机标准回归（749e8f8 短序列错误顺序 + 预算乘法 checkedMul 收口后）：k62v1（Android 10 / arm64-v8a / 3.8GB）与 iolite（Android 17 / arm64-v8a / 11.6GB）同一套标准链——派生算子 31、流式 chunk、dst/缺失策略、38 个真实模型（含 ts_mlp 三窗、量化 q 系列、bd 边界 dtype、mc5/mc10）、static batch 单行通过 + 两行拒绝、xlsx 回写、XNNPACK/NNAPI 探针透传——两台均 0 FAIL / 无非有限 / 崩溃；providers 为 CPU/XNNPACK/NNAPI，无 QNN。heavy 长稳 / 探界档本轮未重跑（基线挂账，见 §15.1.1）。
- 口径：推理窗数按 `(T−L)/stride+1`（不扣 H），T<L 抛 `SERIES_TOO_SHORT`；输入元素总量按 `N·L·F` 入 part① 闸，结果按 `N·H` 入 part④。

**深度族 / 树时序最小 spike 端侧实跑（2026-12-30，§3.2.1）**

> 对照基线 ts_mlp（上表）。spike 为单批短样本，延迟 / 内存不代表量产长尾；rss 为端内三段净增量（feature/tensor/run 段后减前，观测-only，可为负），heap 为 Hermes JS 堆口径。

`depth_attn`（分类 8 行 C=2，onnx 1914B，嵌入 Gather + 单头自注意力）：

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 4.75 | 0.02 / 0.25 / 1.40 / 3.09 | 15.1 | 0.0 / 320.0 / 752.0 | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.46 | 0.00 / 0.02 / 0.04 / 0.39 | 16.1 | 0.0 / 0.0 / 60.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.40 | 0.02 / 0.11 / 0.17 / 1.11 | 16.9 | 0.0 / 0.0 / 0.0 | OK |

`ts_tree`（时序回归 3 窗 H=1，onnx 1946B，RandomForest 12 树深 4 + 图内 Flatten，展平窗宽 L·F=6）：

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 0.27 | 0.02 / 0.10 / 0.04 / 0.11 | 19.5 | 0.0 / 0.0 / 160.0 | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.29 | 0.00 / 0.01 / 0.05 / 0.22 | 18.7 | 0.0 / 0.0 / 44.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 3.78 | 0.03 / 1.98 / 0.48 / 1.29 | 9.5 | −936.0 / 0.0 / 0.0 | OK |

- 深度族注意力主干在三端均加载 / 推理通过，无算子裁剪失败；绝对延迟随模型规模（嵌入维、头数、FFN 宽、token 数）增长，本 spike 维度极小，仅证通路可行。
- 树时序：TreeEnsemble 吃展平窗 `[N,L·F]` 端侧可跑通；本轮训练样本仅 3 窗，树极小，基线参考有限；批大小 N=1，未复现已知 XNNPACK 宽 TreeEnsemble batch 塌缩（挂账仍在，宽批 / 宽特征复现待后续）。
- `ts_tree` 特征段（f=1.98ms，k62v1）受最低配瞬时负载影响；rss f=−936KB 为段间净变化负值，观测-only，不代表内存回落上界。

**真实 UCI 数据 spike 端侧实跑（2026-12-30，替代合成 `make_classification`/`make_regression` 分布）**

> 此前树族 / MLP fixture 均由 `make_*` 合成分布训练；本轮改用 sklearn 内置 UCI 真实采集数据集（纯数值连续列、无类别编码），经同一 skl2onnx 链路导出，验证真实量纲分布下端侧链路与对拍口径。RF 对量纲单调不敏感，图内不含 StandardScaler。8 行批量短样本，延迟 / 内存不代表量产长尾；rss 为端内三段净增量（观测-only，可为负），heap 为 Hermes JS 堆口径。

`real_wine`（UCI Wine，三分类 13 特征，RandomForest 12 树深 4，onnx 10.9KB）：

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | — | 0.03 / 0.24 / 0.04 / 0.07 | — | — | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.33 | 0.01 / 0.05 / 0.04 / 0.23 | 10.7 | 0.0 / 0.0 / 44.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.12 | 0.10 / 0.19 / 0.13 / 0.71 | 11.9 | 0.0 / 0.0 / 0.0 | OK |

`real_diabetes`（UCI Diabetes，回归 10 特征，RandomForest 12 树深 4，onnx 14.0KB）：

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 0.31 | 0.03 / 0.15 / 0.03 / 0.10 | 20.8 | 0.0 / 0.0 / 32.0 | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.30 | 0.01 / 0.04 / 0.04 / 0.21 | 10.1 | 0.0 / 0.0 / 44.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.78 | 0.03 / 0.37 / 0.38 / 1.00 | 11.4 | 0.0 / 0.0 / 0.0 | OK |

- 真实分布下 TreeEnsembleClassifier / Regressor 三端加载、推理、逐行对拍全 OK；分类概率和=1、argmax 标签映射、回归有限值校验通过。前 8 行 wine 均落在 class 0（数据集按类排序），参考概率偏斜，不代表模型在完整类别上的判别力。
- 导出链路：sklearn RF → skl2onnx（opset 18）→ 重绑内部 `probabilities`/回归张量为图输出；schema 连续列 `source` 为数组口径。host 复核 `test:parser` 789 checks 0 failures、`test:errors` 12/0、tabular typecheck 与 harness `tsc --noEmit` 绿。
- HF 现成 ONNX 表格模型稀缺：foundation/ICL 模型（TabPFN/TabFM/Kumo 等）为 `.ckpt`/PyTorch 且输入带 support set，与现行行级 `[N,F]` 契约不匹配；经典深度族（TabTransformer/FT-Transformer/TabNet）无公开预训练权重，需自训；sklearn/树模型在 HF 多以 skops/pickle 托管。本轮真实数据基线走「内置 UCI + skl2onnx」，未引入 HF 权重（见 §3.0 / §3.2）。

**`real_pima`（UCI Pima 二分类，8 特征，RandomForest 12 树深 4，onnx 13.1KB；500/268 类别不平衡，0 值为缺失编码，RF 原生处理，无插补节点进图）**

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | — | 0.07 / 2.14 / 0.48 / 0.09 | — | — | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.30 | 0.01 / 0.04 / 0.04 / 0.23 | 10.5 | 0.0 / 0.0 / 24.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 0.91 | 0.02 / 0.13 / 0.13 / 0.63 | 11.7 | 0.0 / 0.0 / 0.0 | OK |

**`torch_mlp`（PyTorch → `torch.onnx.export` 通路最小验证，8 特征 MLP：Linear(8,6)→ReLU→Linear(6,2)→Softmax，onnx 792B；标准化后的 Pima 特征上 300 步 Adam 训练）**

| 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|
| iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 0.29 | 0.02 / 0.13 / 0.03 / 0.11 | 20.6 | 32.0 / 0.0 / 32.0 | OK |
| Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.32 | 0.01 / 0.04 / 0.05 / 0.23 | 14.9 | 0.0 / 4.0 / 24.0 | OK |
| Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.29 | 0.02 / 0.28 / 0.28 / 0.71 | 16.1 | 0.0 / 0.0 / 0.0 | OK |

- **torch→ONNX 通路结论**：legacy TorchScript tracer（`dynamo=False`）导出的 Gemm/Relu/Gemm/Softmax 图，端侧 ORT 1.28.2 加载、推理、逐行对拍三端全 OK；所用算子均为端侧已实证算子，未引入 LayerNorm / OneHot。
- **动态 batch 必须显式声明**：tracer 否则把导出样本的 batch 维固化；`dynamic_axes={"input": {0: "N"}, "probs": {0: "N"}}` 后输入/输出 batch 轴为符号维，C++ 侧经 ORT 映射为 -1 走动态批路径。torch 导出的符号维带显式名（`N`），spike 校验器原先只识别无名/`unk` 前缀轴，已放宽为任意非空符号参数。
- 标准化在数据侧完成（训练集 mean/std 不写进图），fixture 参考行与 harness 输入均为标准化值；图内无 Sub/Div 节点。MLP 在 768 行小数据上 300 步偏过拟合，概率近 0/1 极端值，仅作通路验证，不代表判别质量。
- 导出框架差异：sklearn 路径产出 `TreeEnsembleClassifier/Regressor` 节点；torch 路径产出 `Gemm`（等价全连接权重直挂）。两条路径的概率张量出口均重绑为图输出，schema 口径一致（kind=probabilities / identity / classAxis=1）。

**算子探针：`LayerNormalization` / `OneHot` 端侧实证（2026-12-30）**

> 此前两算子只在 host ORT 1.32 探针通过、端侧 1.28.2 未实证。静态 strings 已见两端二进制编译进 `core/providers/cpu/tensor/onehot.cc` 与 `GetOpSchema<LayerNormalization_Onnx_ver17>`；本轮用两个最小分类图在三端实际加载 + 推理 + 对拍闭环。
>
> `op_ln`（单 binding `[N,4]`）：Gemm → LayerNormalization → Relu → Gemm → Softmax，onnx 533B。
> `op_onehot`（双 binding：cont `[N,3]` + cat `[N,1]`）：cat → Reshape 降一维 → Cast(int64) → OneHot(depth=4) → 与 cont 投影 Add → Gemm → Softmax，onnx 560B。**三层状态需分开看**：① OneHot / LayerNorm kernel 在端侧 ORT 1.28.2 可跑（本表三端实证）；② binder 整数输入契约（int32/int64 索引直传，不再图内 Cast）已在 host 实现并经契约 + 纯函数单测覆盖（§3.2.1、§16.1 增补）；③ ② 与图内算子组合的端侧链路：Gather 整数索引已由 `index_i32`/`index_i64`、OneHot 整数索引已由 `onehot_i32`/`onehot_i64` 三端对拍闭环（见下增补）。本探针当时的类别索引仍以 float 标量进图、图内 Cast(int64)，不代表 binder 整数输入已端侧闭环。

| fixture | 端 | 机型 | tot ms | b / f / t / run ms | heap MB | rss f / t / r KB | 状态 |
|---|---|---|---|---|---|---|---|
| `op_ln` | iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | — | — | — | — | OK |
| `op_ln` | Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | — | — | — | — | OK |
| `op_ln` | Android k62v1 | 10 / arm64-v8a / 3.8GB | 2.12 | 0.02 / 0.20 / 0.58 / 1.32 | 17.3 | 0.0 / 0.0 / 0.0 | OK |
| `op_onehot` | iOS 模拟器 | iPhone 16 Pro（iOS 18.1） | 7.21 | 0.02 / 0.59 / 0.02 / 6.58 | 14.6 | 464.0 / 0.0 / −8384.0 | OK |
| `op_onehot` | Android iolite | 2607DRA18C（17 / arm64-v8a / 11.6GB） | 0.33 | 0.00 / 0.02 / 0.04 / 0.27 | 17.0 | 4.0 / 0.0 / 44.0 | OK |
| `op_onehot` | Android k62v1 | 10 / arm64-v8a / 3.8GB | 1.00 | 0.02 / 0.09 / 0.15 / 0.74 | 18.8 | 0.0 / 0.0 / 0.0 | OK |

- 两算子三端加载、推理、逐行对拍全 OK；概率和=1、argmax 标签映射通过。`op_ln` 在 iolite / iOS 的分段计时与 heap 被 UI 滚动 / 调试横幅挤出未取到，只记标签 OK；`op_onehot` iOS 的 rss r=−8384KB 为段间净变化负值（观测-only，不代表内存回落上界）。
- OneHot 输入索引为一维张量：`[N,1]` 二维索引经 Reshape 降维后再 OneHot，否则输出 rank 3 与后续 Gemm 秩不匹配。
- 仍未实证的深度族算子：自注意力之外的规范化变体（Embed/Skip/Simplified LayerNorm）。**整数索引不等于宽槽支持**：类别 ID 可作为 int32/int64 标量索引进图，但 schema 层仍未建立通用 one-hot 向量 / embedding 宽槽展开契约（一个语义特征 → 多维向量槽位的分组、维度声明与绑定层物化）；宽向量继续由模型图内部处理，宽槽建模归路线 A 输入形态缺口（§3.0、§8.1.1，挂账，非 kernel 问题）。

**增补（2026-12-31，OneHot × 整数索引组合探针 `onehot_i32` / `onehot_i64`）**

- 链路：FeatureMatrix → InputBinder → int32/int64 tensor → `Reshape([N])` → `OneHot(depth=4)` → `Gemm(4→2)` → `Softmax` → 概率 `[N,2]`；图内**无**修补 dtype 的 Cast。导出脚本 `dev/tabular-spike/export_onehot_probe.py`（spike 目录本地不入库），产物 models/reference/schemas 留本地；harness 双端由 `scripts/prepare_fixtures.py` 汇编到 `ios/fixtures/` 与 `android/app/src/main/assets/fixtures/`，两端 model sha256 一致。
- 输入 / 输出契约：`onehot_i32` 输入 `cat` = `tensor(int32) [None,1]`；`onehot_i64` 输入 `cat` = `tensor(int64) [None,1]`；输出 `probabilities` = `tensor(float) [None,2]`。两图共享固定种子（42）权重，host 参考逐行一致。图节点仅 `Reshape / OneHot / Gemm / Softmax`（4 节点，无 Cast）。
- 设备与结果：iOS 模拟器 iPhone 16 Pro（0D6873DC，iOS 18.1）、Android iolite 2607DRA18C（17 / arm64-v8a / 11.6GB）两图正向逐行对拍全 OK（harness 默认 probTol 1e-2，标签 + 概率向量 + 概率和=1）；k62v1（210701202612）已于 2026-12-31 补测（同一套 APK，HEAD `7aa2a98` + harness 探针阶段）：两图正向逐行对拍全 OK（标签、概率向量与 host 参考在 probTol 1e-2 内、概率和=1），14 例负向（非整数 / 缺失 / 超 int32 / 超 2^53-1）均以 `BATCH_VALIDATION_FAILED:FEATURE_INVALID`（`feature "f3" is not a valid int32 index for row 0`）拒绝；四图 `op_ln` / `op_onehot` / `onehot_i32` / `onehot_i64` 至此三端（iOS 模拟器 + 两台 Android 真机）全部闭环。
- Host 参考（seed 42，8 行）：labels `[0,1,1,0,0,1,0,1]`；probs 依次为 `[0.522308,0.477692]`、`[0.474719,0.525281]`、`[0.410039,0.589961]`、`[0.535523,0.464477]`、`[0.522308,0.477692]`、`[0.474719,0.525281]`、`[0.535523,0.464477]`、`[0.410039,0.589961]`。端侧与 host 逐格偏差在 probTol 内，无 FAIL 行。
- 负向用例（binder 层拒绝，`BATCH_VALIDATION_FAILED / FEATURE_INVALID`）：非整数 `1.5`、`null` 缺失、超 `2^53-1`（两图共有）；`onehot_i32` 另拒 `2147483648`（超 int32 上界）。错误消息为 `not a valid int32/int64 index` 或 `has no resolved value`；拒绝发生在 tensor 交给 ORT 之前。
- ORT kernel 类型三元组约束（对照 v1.28 `onehot.cc` 注册表现证）：CPU OneHot 按 (indices, out, depth) 三元组注册，`int32` indices 仅配 int32/float depth，`int64` indices 配 int64 depth；脚本据此把 depth 标量 dtype 与 indices 对齐（i32 图 depth=int32，i64 图 depth=int64），不在图内插 Cast。此为 ORT kernel 特化限制，binder 不就 OneHot depth 另设硬编码约束。
- 越界观测（非 binder 拒绝，遵循 ORT 原生语义）：索引 `4`（≥depth 4）→ 全 off 向量；`-1` 按 `index + depth` 折叠到 3。两端两图观测一致：`-1` → `[0.536,0.464]`，`4` → `[0.475,0.525]`。

**挂账（首发时口径；2026-12-31 后大部分已落地，见 §16.4.5）**

- ~~特征层 lag 滞后算子~~ / ~~外生协变量未来已知性校验~~ / ~~递归多步~~ / ~~透传模式~~ / ~~单变量窄口径~~ / ~~独立 forecast 入口~~ / ~~多序列分组~~ —— **已于 §16.4.5 全部落地并双机对拍**。
- ~~逐时间步树聚合（完整树时序形态）~~ —— 已于 §16.4.7 落地（`inputLayout:"perStep"` + `stepAggregation`，`ts_step` / `ts_step_last` 双机对拍）。
- ~~静态 batch>1~~ —— 已于 §16.4.8 落地（K ∈ [1,64] 分块，`static_batch4` 双机对拍）。
- ~~跨会话序列状态~~ —— 已于 §16.4.9 落地（forecasting 接入 `processChunk` / `resetStream`，`stream-ts_lag` / `stream-ts_pass` 双机对拍）；按序列 ID 各自保留独立状态仍未做（分组在场流式被闸拒）。
- ~~深度族时序~~（模型侧）—— 已于 §16.4.9 打通：`ts_attn` 用 core ops 手搓自注意力 + token 池化，走既有 `[N,L,F]` sequence 绑定；训练侧 torch → ONNX 导出仍是挂账。
- ~~§16.2 里 lag / cumsum 等算子的真正增量状态~~ —— 已于 §16.4.10 落地：流式时序默认走算子级增量（`cumsum` / `rolling_*` / prefix `share` 跨 chunk 续算），只有含 `lag` 的 schema 仍走尾部重算。
- ~~深度族时序训练侧导出~~ —— 已于 §16.4.10 打通（torch 训练 → ONNX 导出 → 现有 `[N,L,F]` 绑定，`ts_torch` 双机对拍）。
- ~~按序列 ID 分组的流式状态~~ —— 已于 §16.4.11 落地（每序列独立游标与算子级增量状态，`stream-ts_group` / `stream-ts_multi` 双机对拍），并把 `sequenceStreams` / `featureRowBytes` 补进常驻估算。
- ~~XNNPACK 宽批 / 宽特征 batch 塌缩复现~~ —— 已于 §16.4.12 收口（命名本身就是错的：fixture 是 MLP 不是 TreeEnsemble；根因是 XNNPACK 把符号批维解析成 1，已加载入期闸门）。树模型时序两条形态均已跑通：展平窗 `[N,L·F]`（`ts_tree`）与逐时间步 `[(N·L),F]` + 聚合（`ts_step*`，§16.4.7）。




### 16.4.5 后续增强 8 项落地（2026-12-31）

> 状态：§16.4「后续增强」栏的 8 项全部落地并端侧对拍。本节冻结新增契约；与 §16.4 首发口径冲突处以本节为准（首发表格中的"后续"列即本节的已实现项）。

**新增 schema 字段（全部 forecasting-only，非 forecasting 任务出现即 `CONFIG_INVALID`）**

| 字段 | 取值 | 语义 |
|---|---|---|
| `windowing` | `"engine"`（缺省）/ `"passthrough"` | `engine` 由引擎按 `stride` 全局滑窗；`passthrough` 由调用方切好块，引擎只按 `windowLength` 顺序分块，强制 `stride == 1` |
| `inputLayout` | `"sequence"`（缺省）/ `"flattened"` | `flattened` 时绑定层直接产出 rank-2 `[N, L·F]`，绑定 shape 的 `shape[1]` 须声明为 `windowLength * columns.length` |
| `multiStep` | `"direct"`（缺省）/ `"recursive"` | `recursive` 逐向前向 H 次、预测回灌；要求 `feedbackColumn`，禁止 `windowing: "passthrough"` |
| `sequenceColumn` | 列名 | 多序列分组：按该列首现顺序建组，每组独立成窗，每条预测带 `sequenceId` |
| `feedbackColumn` | 列名 | `recursive` 的回灌目标列；H 步后该列最后一行即预测序列 |
| `knownFutureColumns` | 列名数组 | `recursive` 中 H 行 futureRows 提供的未来已知外生协变量 |

**16.4.5.1 lag 算子（`op: "lag"`）**

- 依赖 `source` / `inputs` 单依赖，`lagSteps`（≥1，缺省 1），可选 `grouping`（按组内时间序回看，组间不串窗）与 `missing`。
- 位置级语义：在**时间序**（`featureOrder`）内取该组第 `p − lagSteps` 位置已算出的值；`p < lagSteps` 或组内前序不足走 `MissingSpec`（缺省 `fixed 0`）。
- 批级 pass：`applyLagFeatures` 在 window / period pass 之后执行，可读任意已算节点；流式闸三分类里归 `BatchClosure`（reason `sequence_lag`），`streamingSupported` 拒绝。

**16.4.5.2 透传模式（`windowing: "passthrough"`）**

- 调用方按 `windowLength` 切好块顺序传入；窗起点 `forecastingPassthroughStarts(T, L)`，`T % L != 0` 抛新顶层码 `SERIES_SHAPE_INVALID`（不静默丢尾块）。
- 仍校验 `timeColumn` 非降序、静态 batch 与窗数一致；`stride` 必须 1。

**16.4.5.3 单变量 `[N, L, 1]` 与 flattened `[N, L·F]`**

- 单变量无需新语法：`columns.length == 1` 即窄口径，绑定 rank 仍 3。
- `inputLayout: "flattened"` 只改绑定层 rank（`expectedInputRank` 返回 2）；契约层校验 `featureCount == windowLength * columns.length`，图内不再需要 Flatten。树模型时序走同一路径（`ts_tree` / `ts_flat`）。

**16.4.5.4 多序列分组（`sequenceColumn`）**

- 每行须在该列有值，缺值抛 `FEATURE_INVALID`（经 `BATCH_VALIDATION_FAILED` envelope，`cause=FEATURE_INVALID`，带 `rowIndex` / `feature` / `source`）。
- 分组按首现顺序，组内保持行序；每组独立走 `runForecastSeries`（各自 admission / 预算 / 静态 batch 校验），结果按组序拼平，每条 `ForecastingPrediction` 带 `sequenceId`；非分组运行为 `null`。

**16.4.5.5 递归多步（`multiStep: "recursive"`）**

- 入口：`forecast(rows, { futureRows })`。`futureRows` 长度必须等于 `horizon`；缺省抛 `CONFIG_INVALID`；direct schema 传 `futureRows` 同样 `CONFIG_INVALID`。
- **窗口口径**：每步把 horizon 行 append 到序列（剔除 feedback 列取值）→ 全序列重算特征 → 取**末尾 L 行**（窗口末行就是 horizon 行）→ 单窗前向 → 输出宽度按 1 校验 → 预测值写回 feedback 列末行。
- 因此 **窗口末行不含 feedback 观测值**：绑定里读 `feedbackColumn` 的特征必须是 `lag`（`lagSteps ≥ 1`），raw 读法在加载期拒绝（`CONFIG_INVALID`）。`knownFutureColumns` 的列可 raw 读，其值取自 `futureRows`，与目标步对齐（`x[t]` 伴随 `y[t]`）。
- 静态 batch 必须为 1（`dynamicBatch` 模型不限），否则 `MODEL_CONTRACT_MISMATCH`；每次前向的 `feature` 计时累加在本步的 `lastRunTiming` 里。
- `SERIES_TOO_SHORT` 仍先于静态 batch 校验。

**16.4.5.6 外生协变量「未来已知」校验（加载期）**

- 在 `executionOrder` 建完后，对每个被 binding 消费的特征递归收集 raw 叶子列（含 categorical 的 `source`），必须 ⊆ `{feedbackColumn, timeColumn, sequenceColumn, knownFutureColumns}`，否则 `CONFIG_INVALID`（提示"列进 knownFutureColumns 或设为 feedbackColumn"）。
- 仅 `recursive` 生效；direct / passthrough 出现 `feedbackColumn` / `knownFutureColumns` 直接拒绝。
- 口径边界：只校验"列有未来值"，不校验语义上的真外生性（模型层面无法判定）；`timeColumn` / `sequenceColumn` 视为自带未来值。

**API 与错误码**

- `ForecastOptions { futureRows?: Record<string, CellValue[]> }`；`forecast(rows, options?) → ForecastingPrediction[]`，`ForecastingPrediction` 新增可选 `sequenceId`。
- 新顶层错误码 `SERIES_SHAPE_INVALID`（passthrough 尾块不整）；`RowSource` 增加 `"future"`，future 段的 `INVALID_TIME` / 校验失败用该 source 标注。`TabularErrors.def`、`TabularErrors.hpp`、`src/internal/errors.ts` 三处同步。
- `predict` 的 forecasting 分支与 `forecast` 共用编排（`predict(rows, history, futureRows)` 内部已分派）；JS 侧只有 `forecast` 暴露 `futureRows`。

**端侧实跑（双机，CPU，单次短样本；tot ms / heap MB）**

| fixture | 覆盖项 | 结果 | k62v1（10 / 3.8GB） | iolite（17 / 11.6GB） |
|---|---|---|---|---|
| `ts_lag` | lag 算子（3 窗 × H=2） | 3 窗逐格 OK | 1.27 / 11.0 | 0.30 / 12.9 |
| `ts_uni` | 单变量 `[N,L,1]`（2 窗） | 2 窗 OK | 1.42 / 13.7 | 0.28 / 15.3 |
| `ts_pass` | 透传分块（2 块） | 2 块 OK | 1.37 / 12.4 | 0.29 / 10.9 |
| `ts_flat` | flattened `[N,L·F]`（3 窗 × H=2） | 3 窗 OK | 1.69 / 15.2 | 0.28 / 13.5 |
| `ts_multi` | 分组 2 序列（8 窗，`sequenceId` A/B） | 8 窗 + id 全 OK | 1.17 / 18.3 | 0.12 / 12.6 |
| `ts_rec` | 递归 H=3（feedback y + known-future x） | 3 步与 numpy 回放逐格一致 | 4.53（f=3.45，3 次全序列重算） | 0.61（f=0.52） |

- 负向闸（双机均逐项命中）：`forecast` on regression → `CONFIG_INVALID`；recursive 无 futureRows → `CONFIG_INVALID`；direct 传 futureRows → `CONFIG_INVALID`；passthrough 7 行（L=3）→ `SERIES_SHAPE_INVALID`；2 行短序列 → `SERIES_TOO_SHORT`；分组缺 `sid` → `BATCH_VALIDATION_FAILED`（`cause=FEATURE_INVALID`）。
- host 复核：`npm run test:parser` 827 checks / 0 failures（新增 `lagChecks` / `forecastModeChecks`：位置滞后、默认 1、分组不跨界、lagSteps=0、双依赖、流式闸、recursive 合法 schema、未声明未来列被拒、raw feedback 被拒、lag feedback 接受、无 feedbackColumn、recursive+passthrough、direct 带 feedbackColumn、passthrough+stride、非 forecasting 带 inputLayout、passthrough 起点与尾块）；`test:errors` / `build` / `check:spec-sync` 全绿。
- 同轮回归：两台同一套标准链（派生算子 / 流式 chunk / dst / 全模型 fixture / 静态 batch / xlsx / providers / quant-ep / evidence / 常驻标定 / bench）0 FAIL；顺带修回 `predict` 静态 batch 前置闸（此前两行批次落到 ORT 才报 `MODEL_RUN_FAILED`，现按契约回 `MODEL_CONTRACT_MISMATCH`）。原始日志归档 `TestOnnx/results/2026-12-31-forecast/`（本地、不入库）。
- fixture 生成脚本 `dev/tabular-spike/export_forecast_extensions.py`（6 个 fixture 的 `models/ schemas/ reference/`，线性头 numpy 参考，无需 onnxruntime）；harness 新增 `runForecastGuards` 七步负向/入口链。
- 口径边界：本表为单批短样本，延迟 / heap 不代表量产长尾；`ts_rec` 的 feature 段耗时随 H 线性增长（每步全序列重算），大 T / 大 H 需另行标定；树时序在本节只有 `ts_tree`（RF 展平窗 H=1）三端基线，**逐时间步树形态见 §16.4.7**。

### 16.4.7 逐时间步布局 perStep 与步聚合（2026-12-31）

**定位**：补齐「完整树时序」形态 —— 让 step 模型（树 / 小网络）只吃**单时间步**特征 `[F]`，由引擎把窗口内 L 步逐个喂入再把 L 步结果聚合回一行 horizon，而不是像 flattened 那样要求模型自己吞下整窗 `[N, L·F]`。树模型（TreeEnsemble）对展平窗的响应在高基数窗口上不稳定，逐时间步喂入是它的自然形态。

**新增 schema 字段**（仅 forecasting）：

| 字段 | 取值 | 语义 |
|---|---|---|
| `inputLayout` | `"sequence"`(默认) / `"flattened"` / `"perStep"` | perStep 绑定 rank-2 `[N·L, F]`：N 个窗 × L 步展开成行 |
| `stepAggregation` | `"last"`(默认) / `"mean"` / `"sum"` / `"max"` | L 步结果如何压成一行 horizon |

**落地口径**：

- binder：perStep 与 sequence 复用同一份行序（n 外层、l 内层），只是把形状从 `[N,L,F]` 改成 `[N·L,F]`；binder 侧零重复编码。
- 前向：`runFeatureMatrix` 以 `N·L` 行为 `expectedRows` 读输出，得到 `[N·L, H]`；engine `aggregateStepPredictions` 按 last/mean/sum/max 把每窗 L 行压成 `[N, H]`，非数值字段（`sequenceId`）取该窗首行。
- 准入（加载期闸）：`stepAggregation` 必须与 `inputLayout:"perStep"` 同时出现；perStep 只允许 `multiStep:"direct"`（recursive 每步只前向一个窗口，没有可聚合的步批）；perStep 要求**动态 batch**（K 固定时 `N·L` 与 K 的整除关系语义含糊，直接拒绝为 `MODEL_CONTRACT_MISMATCH`）。
- 预算：`N·L` 行进现有 batch/预算闸（`estimateRows` 仍按原始 T 传，容量估算不按展开行虚增）。
- 与 §16.4.3 flattened 的区别：flattened 是「模型吞整窗」（`[N, L·F]`，一批 N 次前向）；perStep 是「模型吞单步、引擎聚合」（`[(N·L), F]`，一次前向 N·L 行）。

**实跑（双机 CPU）**：

| fixture | 形态 | 结果 | k62v1 tot ms | iolite tot ms |
|---|---|---|---|---|
| `ts_step` | 树 step 模型 + `stepAggregation:"mean"`（L=4,H=2,5 窗） | 5 窗逐格 OK | 1.41 | 0.26（f=0.01,t=0.04,r=0.21） |
| `ts_step_last` | 同模型 + 默认 `last` | 5 窗逐格 OK | 1.29 | 0.28 |
| `ts_step_sum` | 同模型 + `sum` | 5 窗逐格 OK | 0.99 | 0.29 |
| `ts_step_max` | 同模型 + `max` | 5 窗逐格 OK | 0.67 | 0.26 |
| `ts_step_multi` | 同模型 + `sequenceColumn`（L=3，A/B 各 3 窗） | 6 窗逐格 + `sequenceId` A/B 全 OK | 1.41 | 0.12 |

- 参考值由 numpy 直接对树求值（两叶单分裂：`x ≤ 0.5` → (1,2)，否则 (3,4)）。输入序列刻意构造为「w0 全低叶、w1–w4 高叶位置不同」，四种聚合在同一批行上给出四套不同图案（mean `[1,1.5,1.5,2,2.5]`、last `[1,3,1,3,3]`、sum `[4,6,6,8,10]`、max `[1,3,3,3,3]` 的首列），因此聚合规则与行序都无法互相掩盖；分组 fixture 两个序列的窗内高叶数分别为 0/1/2 与 2/1/0，`sequenceId` 按首现顺序 A×3、B×3 输出。
- host：`perStepChecks()`（perStep 合法 + 默认 last、`stepAggregation` 脱离 perStep 被拒、recursive+perStep 被拒、perStep+静态 batch 被拒）→ `test:parser` 836 checks / 0 failures。
- 覆盖收口：`last` / `mean` / `sum` / `max` 四档聚合与 `sequenceColumn` 分组均已端侧 fixture 覆盖（双机各 26 条 `ts_step*` 断言 0 FAIL）；分组路径逐序列各自聚合（`runForecastGrouped` → `runForecastSeries`），`sequenceId` 取该窗首行。

### 16.4.11 按序列 ID 分组的流式状态与常驻口径（2026-12-31）

**定位**：§16.4.9 / §16.4.10 的流式时序只有一个游标，`sequenceColumn` 分组在首 chunk 就被闸拒。本轮把游标换成**按序列 ID 的状态池**，并把时序通道的常驻估算补进 `streamResidentEstimate()`。

**一、状态池**

- 结构：`ForecastStream` 从 `std::optional` 单实例改为 `std::unordered_map<std::string, ForecastStream>` + `forecastStreamOrder_`（首次出现顺序，供 `resetStream()` 与常驻报告确定遍历序）。无 `sequenceColumn` 时键为空串，行为与单游标完全一致。
- 分派：`processForecastChunk()` 只在有 `sequenceColumn` 时按该列切组（保持组内相对行序），每组调 `processForecastSeriesChunk(id, rows, lookback)`；无分组时直接走后者。
- 每序列独立持有：`buffer` / `featureStartRow` 游标、`featureStream`（算子级增量状态）、`hasLastOrdinal` / `lastOrdinal`（时间单调校验）。因此 `cumsum` / prefix `share` 的起点是**该序列自身首行**，与一次性分组路径（每组独立 `runForecastSeries`）口径一致。
- 发射顺序：每组在 chunk 内按**首次出现顺序**输出，`Prediction.sequenceId` 打上组 ID —— 与一次性分组路径（§16.4.6）同规则；跨 chunk 的到达交错不影响各序列窗口编号。
- 时间序：`timeColumn` 非递减改为**按序列**判定（各序列各自与自己的 `lastOrdinal` 比），所以不同序列的时间戳可以完全重叠或交错。
- 上限：`kMaxForecastStreamSequences = 256`。新序列超限时 `BATCH_TOO_LARGE` 并 fail-closed，不做 LRU 驱逐 —— 丢掉一个游标等于静默重开该序列的窗口，比报错更糟。
- 仍拒：`inputLayout:"perStep"`（`N·L` 绑定与变窗数不兼容）、`multiStep:"recursive"`、静态 batch、`lag` 与 `cumsum`/prefix `share` 混合、`yoy`/`mom`/`trend_slope`/batch-scope `share`/duration 窗口。分组本身不再在拒绝名单内。

**二、常驻口径收口**

`StreamResidentEstimate` 增两个字段，并把两处来源合并统计：

| 字段 | 含义 | 性质 |
|---|---|---|
| `sequenceStreams` | 当前活跃的时序序列流数量（未分组流式时为 1，非流式时为 0） | 实测 |
| `featureRowBytes` | 各序列携带的特征行 payload 之和（`data.size()*sizeof(double)`） | 实测，直接计入 `totalBytes` |

- `streamResident()` 现在同时累加行任务的 `streamEngine_->state()` 与池中每个 `featureStream->state()`（同一时刻只有一条路径活着），再叠加 `featureRowBytes`。因此增量通道「零分组状态 + 大量携带特征行」这种形态此前报 0 字节的问题被修掉。
- 口径不变：字节数仍是**固定系数结构估算，不是上界**；每序列的列名/索引表、deque 块容量、bucket 数组与分配器保留均未计入（文档与 spec 同步写明）。

**实跑（双机 CPU）**：

| 场景 | 结果 | 说明 |
|---|---|---|
| `ts_group_stream` 一次性（行序 A0..A7,B0..B6） | 6 窗，`sequenceId` = A,A,A,B,B,B | 两序列长度 8 / 7 不同，窗口数各 3 |
| `stream-ts_group` 交错 3 chunk（A0-3,B0-1 / B2-5,A4-5 / A6-7,B6） | 每 chunk 发射 id = [A] / [B,B,A] / [A,B]，6 窗逐值与 numpy 参考一致 | 顺序为 chunk 内组首次出现序；B 的 `cumsum` 从 B 自身首行起算，状态串了就对不上 |
| `stream-ts_group` 冷启动重放首 chunk | id = [A] | `resetStream()` 清空整池 |
| `stream-ts_multi`（既有分组 fixture，stride 1 / H 1） | 0 / [A,A,B,B] / [A,A,B,B] 窗，8 窗逐值一致 | 一次性参考的 A..A,B..B 顺序在分块后被交错，逐序列比分块前一致 |
| `stream-grouped-perstep-unsupported`（`ts_step_multi`） | `CONFIG_INVALID` | 分组放开后，perStep 与分组的组合仍拒 |
| `stream-ts_group` / `stream-ts_multi` 常驻探针 | 分块后 `sequenceStreams=2`、`featureRowBytes>0`、`totalBytes` 非零；`resetStream()` 后 `sequenceStreams=0` / `featureRowBytes=0`（双机） | 时序通道的常驻估算确实反映池状态与携带特征行，冷启动清零 |

### 16.4.12 XNNPACK 动态批塌缩的上游归因与载入期闸门（2026-12-31）

**定位**：§16.1 #353 把 Android XNNPACK 上三张宽模型的 `MODEL_CONTRACT_MISMATCH` 记成「宽 TreeEnsemble batch 塌缩」，并要求 `-g` 重编二进制复现根因。本轮用真机 trace 把这条挂账做完，结论是该命名与手段都错了。

**一、症状复核（推翻两个前提）**

- 这些 fixture **不是 TreeEnsemble**：`wide8_reg` / `wide_reg` / `wide64_reg` 是 `Cast → MatMul → Add → Relu → MatMul → Add → Reshape([-1,1])` 的 MLP（`wide_multi` 前面多一层 `Concat`）。真正含 `TreeEnsembleRegressor` 的是窄模型 `reg` —— XNNPACK 不支持该算子、整图回退 CPU，所以它「在 XNNPACK 下正常」，与宽窄无关。
- 塌缩与「首次运行形状冻结」无关：全新会话直接喂 8 行即塌缩（`D-only8`），`1→1` 则正常；同一会话按 `1,2,4,8,16` 递增或按 `8,16,1,2` 都是 N≥2 全塌缩。

**二、节点级证据（iolite / Android 17 / arm64-v8a / runtime 1.28）**

`profilingFilePrefix` 打开后读 ORT trace（归档 `TestOnnx/results/2026-12-31-xnn-collapse/trace-*.json`）：

| 模型 | 节点 | provider | 输入形状 | 输出形状 |
|---|---|---|---|---|
| `wide8_reg` | `fused MatMul/MatMulAddFusion` | CPUExecutionProvider | `[8,8]` | `[8,8]` |
| `wide8_reg` | `MatMul1/MatMulAddFusion`（Gemm） | XnnpackExecutionProvider | `[8,8]` | **`[1,1]`** |
| `wide8_reg` | `Reshape` | CPUExecutionProvider | `[1,1]` | `[1,1]` |
| `xnn_nr`（去掉尾部 Reshape） | `MatMul1/MatMulAddFusion`（Gemm） | XnnpackExecutionProvider | `[8,8]` | **`[1,1]`** |
| `static_batch4`（固定批 4） | `/MatMulAddFusion`（Gemm） | XnnpackExecutionProvider | `[4,3]` | `[4,1]` |

读法：XNNPACK 分区拿到的**真实输入是 8 行**，却按 1 行给出输出 —— 它在构建子图时把 ONNX 的符号维（`dim_param`）解析成 1，于是输出外部张量被钉成 `[1,1]`，其余 7 行的结果在 EP 内被丢掉。去掉尾部 `Reshape` 也一样塌缩，说明**责任在 XNNPACK 的 Gemm 节点本身**，`Reshape` 只是把已塌缩的张量原样搬运。固定批模型（全静态形状）同一 EP 输出 `[4,1]` 且与 CPU 逐值一致（maxDev 3e-8），反证问题只在符号维。

- 为什么窄模型不塌缩：`reg` 是 TreeEnsembleRegressor，XNNPACK 无 kernel，整图 CPU；`activeProviders()` 也如实返回 `[CPUExecutionProvider]`。
- 上游定性：EP 侧缺陷（应为「输出含符号维的节点不接受分区」），不是绑定层 / 契约 bug。绑定层 `output_reader` 原有行数契约已 fail-closed 拦住，没有产生静默错误结果 —— 但报错只呈现「1 vs 8」的形状事实，看不出根因。

**三、载入期闸门**

在 `assembler.cpp` 契约解析之后加一道判据：**`contract.dynamicBatch` 与 XNNPACK 类 provider 同时成立即拒**，错误码 `PROVIDER_REQUIRES_STATIC_BATCH`（`TabularErrors.def` + `errors.ts` 双登记），消息直接写明「该 provider 把符号批维解析成 1，动态批模型只返回一行；请改用静态批 schema 或换 provider」。

- 判据取「provider 名含 `xnnpack`（不分大小写）」，不取 `activeProviders()`：后者是 IO 归因、加载期拿不到，且 EP 是否真吃到某个节点由 ORT 分区决定（见 §16.1 #351 段的口径）。**本条已在 §16.4.13 修正**：子串匹配改为规范化精确名匹配，且判据从「请求的 provider 字符串」改为「`probeProvider()` 报的该 EP 实际可用」—— 请求 XNNPACK 但设备装不上、实际回落 CPU 时不再误拒。
- 这是**保守拒绝**：`reg_mlp` 这类同样动态批的 MLP 本来也会塌缩，一并拒；而 `reg` 那种「恰好没被 XNNPACK 吃到」的模型也会被挡 —— 代价是放弃一个依赖 ORT 内部融合细节才成立的宽松，换来跨版本稳定（升级 ORT 后某节点被吃进 EP 就可能静默截断）。
- 闸门只在 `dynamicBatch` 时触发；固定批 schema 走 §16.4.8 的静态批通道，XNNPACK 可用且值正确。

**四、端侧实跑（`AUTO_PHASE="xnn"`）**

| 用例 | iolite（Android 17 / 11.6GB） | k62v1（Android 10 / 3.8GB） | iOS 模拟器（iPhone 16 Pro / 18.1） |
|---|---|---|---|
| A：`wide8_reg` / `xnn_nr` / `wide_reg` / `wide64_reg` / `wide_multi` / `reg_mlp` + XNNPACK | 6/6 载入即拒 `PROVIDER_REQUIRES_STATIC_BATCH` | 同 | 同（iOS runtime 带 XNNPACK EP，报文同一条） |
| B：`wide8_reg` CPU 对照 | 8 行 OK | 同 | 8 行 OK |
| C：`static_batch4` + XNNPACK 对拍 CPU | 4 行、maxDev 3e-8、evidence `XNNPACK/1of1` | 同 | 4 行、maxDev 2.98e-8、evidence `XNNPACKExecutionProvider/1of1` |

iOS 这一列是本轮复查时补跑的（fixture 先补 `xnn_nr` / `xnn_rs` / `static_batch4` 到 `ios/fixtures/` 再重建）。三端都探测到 XNNPACK 可用，因此「请求 XNNPACK、探测不可用、动态批放行」这条分支三端都造不出来，仍由 host `providerGateChecks()` 覆盖（§16.4.13）。

`providers` 探针里 `fixtures/reg`（动态批）对 XNNPACK 改为按闸门跳过并记 `skip`，不再把它当失败。

### 16.4.10 算子级增量状态与 torch 导出通路（2026-12-31）


**定位**：§16.4.9 的流式时序把「尾部原始行整段重算」当唯一实现，因此 `cumsum` / `share` 这类以序列起点为基准的算子只能被闸拒。本轮把流式时序拆成两条特征通道，默认走**算子级增量**；同时补上深度族时序缺的**训练侧 torch → ONNX 导出通路**。

**一、两条特征通道**

| 通道 | 触发条件 | 特征怎么算 | 保留什么 |
|---|---|---|---|
| incremental（默认） | 无 `lag` 特征（`forecastStreamLookback() == 0`） | `StreamingFeatureEngine::processChunk` 只算新行，`cumsum` / `rolling_*`（rows）/ prefix `share` 从跨 chunk 的 `StreamState` 续算 | 已解析的特征行 `FeatureMatrix`，只留下一窗还够得着的行 |
| tail recompute | 有 `lag`（`lagSteps` 或窗口 size > 0） | 保留有限原始尾部，每 chunk 在该尾部上重建窗口特征 | 原始行 `RawTable`，保留 `nextStart - lookback` 起的行 |

- 增量通道的窗口切片直接从特征行缓冲取：`firstStart = nextWindow*stride` 对 `featureStartRow` 求偏移后 `sliceMatrix`，不再重算任何算子。
- 提交语义沿用既有 draft/commit：特征行与 `commitDraft()` 一起生效，前向失败时 draft 丢弃、durable 状态不动，同一 chunk 可重试。
- `resetStream()` 销毁 `featureStream`，`StreamState` 与新缓冲一起清空。
- 混合闸：`lag` 与 `cumsum` / prefix `share` 同时出现直接 `CONFIG_INVALID` —— 两条通道都不能既回看位置又重建起点聚合。`yoy` / `mom`、batch-scope `share`、`trend_slope`、duration 窗口仍然拒绝（分别需要对齐周期、闭批分母、时间轴或变长行窗）。

**二、torch → ONNX 导出通路**

- `dev/tabular-spike/export_torch_ts.py`：`nn.Linear` token 投影 + 单头 Q/K/V 自注意力 + token 均值池化 + horizon 头，在 26 点合成序列上训 400 步（loss 0.173），`torch.onnx.export(opset 18, dynamic_axes) `导出，再把 torch 2.x 自动拆出的 `.onnx.data` 折回单文件（端侧从 assets 只读一个模型文件）。
- 参考值取 torch 自身输出（同一份权重），导出图与 torch 的偏差 2.4e-7；端侧对拍 12 个窗全 OK，说明深度族时序可以完全走「训练框架导出 → 现有 `[N,L,F]` 绑定」这条路，不需要引擎侧改动。

**实跑（双机 CPU）**：

| 场景 | 结果 | 说明 |
|---|---|---|
| `ts_cumsum` 一次性 | 3 窗与 numpy 参考一致（双机） | `cumsum` 以序列首行为基准，参考值可闭式算出 |
| `stream-ts_cumsum` 3/3/2 行 | 1/1/1 窗，三窗与 numpy 参考一致（双机） | 只有跨 chunk 携带 running sum 才可能对上 —— 尾部重算会从 chunk 起点重新累加 |
| `ts_torch` 一次性 | 12 窗与 torch 参考一致（双机） | torch 训练后导出，误差 1e-2 容差内 |
| `stream-ts_torch` 7/7/6/6 行 | 2/4/3/3 窗，12 窗全一致（双机） | 同一个增量通道跑训练导出的注意力模型 |

### 16.4.9 流式时序与深度族序列模型（2026-12-31）

**定位**：§16.2 的流式路径（`processChunk` / `resetStream`）此前只服务行级任务，时序只能整条序列一次性 `forecast()`。本轮把 forecasting 接进同一条 chunk 路径，并补一个真正由注意力作用于序列 token 的序列模型 fixture，先在端侧把「深度族时序」这条口子打通（此前只有展平的线性头 / 树模型）。

**一、流式时序（`processChunk` on forecasting）**

- 分派：`processChunk` 在映射特征前按 `schema_.task == Forecasting` 分派到 `processForecastChunk()`；行级任务仍走原 `StreamingFeatureEngine` 增量链路。
- 会话状态 `ForecastStream`：`buffer`（保留的原始尾部行）、`bufferStart`（buffer 首行在全局序列中的下标）、`totalRows`（冷启动以来累计行数）、`nextWindow`（已发出的窗口数）、`hasLastOrdinal` / `lastOrdinal`（跨 chunk 的时间单调游标）。
- 窗口发射时机：只在**本 chunk 完成后**重算窗口总数 `windowCount`（engine：`(T-L)/stride+1`；passthrough：`T/L`），`newWindows = windowCount - nextWindow`，只对新增窗前向。因此**单次返回条数随 chunk 变化**（0 到多个），全流拼接等于一次性 `forecast()` 的结果。
- lookback：`forecastStreamLookback() = max(L-1, lagSteps, rolling 行窗口 size)`，上限 `kMaxForecastStreamLookback = 4096`。保留 `nextWindow*stride - lookback` 起的原始尾部，特征在该尾部上**整段重算**（`FeatureEngine::compute` + 切矩阵），不做算子级增量状态。
> 2026-12-31 更新：本节的闸表已被 §16.4.10 / §16.4.11 改写 —— `cumsum` / prefix `share` 与 `sequenceColumn` 分组均已放开，现行拒绝口径见 §16.4.11。

- 加载期 / 首 chunk 闸（`ConfigInvalid`）：`sequenceColumn` 分组、`inputLayout: "perStep"`、`multiStep: "recursive"`、静态 batch、`cumsum` / `yoy` / `mom` / `trend_slope` / `share` 算子、duration 类窗口。理由分别是：分组需要按序列 ID 独立状态、perStep 的 `N·L` 绑定与变窗数不兼容、recursive 需要逐步回灌、这些算子的值取决于序列起点或整窗聚合，尾部重算给不出正确口径。
- 时间序：每个 chunk 的 `timeColumn` 都必须可解析且对 `lastOrdinal` 非递减，否则 `InvalidTime`（与一次性路径的非递减校验同口径，但按到达顺序增量校验）。
- `resetStream()` 一并清 `forecastStream_`，冷启动重放首个 chunk 必须复现同样的窗口数。

**实跑（双机 CPU）**：

| 场景 | 结果 | 说明 |
|---|---|---|
| `stream-ts_lag` 3/3/2 行 | 1/1/1 窗，三窗与一次性参考一致（双机） | engine 窗口 L=3 stride=2；`resetStream()` 后首 chunk 复现第 0 窗 |
| `stream-ts_pass` 2/2/2 行 | 0/1/1 窗，两窗一致（双机） | passthrough 按 L 块闭合；冷启动首 chunk 保持 0 窗 |
| `stream-ts_attn` 4/3/3 行 | 1/1/2 窗，四窗一致（双机） | 注意力序列模型同一路径可用 |
| `stream-recursive-unsupported` | `CONFIG_INVALID`（双机） | recursive 不进 chunk 路径 |
| `stream-grouped-unsupported` | `CONFIG_INVALID`（双机） | sequenceColumn 分组拒绝 |
| `stream-perstep-unsupported` | `CONFIG_INVALID`（双机） | perStep 布局拒绝 |

**二、深度族时序（注意力作用于序列 token）**

- fixture `ts_attn`：`[N, L=4, F=2]` → Q/K/V 三次 `MatMul` → `Transpose`(K) → `MatMul` 打分 → `Div`(1/√D) → `Softmax`(axis=-1) → `MatMul`(A,V) → `ReduceMean`(axes=[1], keepdims=0) 池化 → `MatMul`+`Add` 输出 `[N, H=2]`，全部 core ops，`opset 18`（`ReduceMean` 的 axes 走输入而不是属性）。权重为固定 seed 随机，参考值用 numpy 复算并已与 onnxruntime 对齐到 3e-8。
- 绑定口径不变：走既有 `inputLayout: "sequence"` 的 `[N, L, F]` sequence 输入；引擎只负责滑窗与窗→位置映射，注意力图本身对引擎透明。这意味深度族时序**不需要新布局**，缺的只是模型侧的导出通路（HF 现成表格模型多无绑定层可直接用的 ONNX）。
- 未做的仍在挂账：训练侧（torch → ONNX）的深度族时序导出、跨会话「按序列 ID 保留独立状态」、以及 §16.2 里 tabular 流式增量本体（lag / cumsum 的算子级状态）。

### 16.4.8 静态 batch>1 拆批（2026-12-31）

**定位**：静态导出（export 时固定 batch 形状）此前只认 `[1, …]`，其它静态 extent 加载即 `STATIC_BATCH_UNSUPPORTED`。本轮放开为**任意固定 K ∈ [1, 64]**，由引擎按 K 行分块前向，模型保持导出形状。

**落地口径**：

- contract：batch 轴 `-1` → dynamic；`1..kMaxStaticBatch(=64)` → `fixedBatch=K`；其它（0、负数、>64）仍 `STATIC_BATCH_UNSUPPORTED`。所有输入必须声明同一个 K（不同 K 报 `MODEL_CONTRACT_MISMATCH`），输出批轴必须等于同一个 K（不再只等于 1）。
- 行级任务（`predict` / `processChunk` 之外的常规路径）：行数必须是 K 的整数倍，否则 `MODEL_CONTRACT_MISMATCH`（在进 ORT 之前给诊断，而不是让它报 `MODEL_RUN_FAILED`）。特征派生**整批算一次**（rolling / 周期 / share 等算子需要完整上下文），每块只切 `FeatureMatrix` 行再各自建张量前向；stage 计时与 RSS 增量按块累加后回填。
- 时序 direct：静态 K 指**窗数**，窗数必须是 K 的整数倍；每块取 K 个连续窗，映射回位置矩阵的一段连续区间（`(K-1)·stride + L` 行，passthrough 为 `K·L` 行）再交给 binder —— binder 的窗推导在子矩阵内从 0 重新起算，保持 stride 语义不变。
- recursive：仍要求 `fixedBatch == 1`（每步单窗前向）。
- K 上限 64：静态 batch 本意是导出期固定形状，超过这个量级属建模错误，加载即拒，不做上万次分块。

**实跑（双机 CPU）**：

| 场景 | 结果 | 说明 |
|---|---|---|
| `static_batch4` 8 行 | 8 行两处分块逐格 OK（双机） | `[4,3]→[4,1]`，参考值与 numpy 一致到 1e-2 相对 |
| `static_batch4` 3 行 | `MODEL_CONTRACT_MISMATCH`（双机） | 非 K 整数倍，进 ORT 前拒绝 |
| `static_reg` 2 行（K=1） | 2 行逐块 OK（双机） | K=1 模型现在也走分块，不再拒绝多行 |
| `static_clf` 2 行（K=1） | 2 行逐块概率一致（双机） | 同上 |

- 行为变更：上一轮加的「静态 batch 前置闸」由「行数必须等于 K」改为「行数必须是 K 的整数倍」；`static_reg` / `static_clf` 的两行批次由「拒绝」改为「两块各跑一行」，harness 断言同步改写。
- host：`test:parser` 里静态 batch 用例改为 K=4 解析（`fixedBatch=4`）、K=65 拒绝、静态输出批轴与 K 不一致拒绝。
- fixture 生成脚本 `dev/tabular-spike/export_static_and_step.py`（`ts_step`/`ts_step_last`/`static_batch4` 的 `models/ schemas/ reference/`，numpy 参考）；原始日志归档 `TestOnnx/results/2026-12-31-static-step/`（本地、不入库）。

### 16.4.13 时序流式的事务式提交与状态池收口（2026-12-31，评审 P1 整改）

**定位**：§16.4.9 起 `processChunk()` 的时序分支声称 draft/commit，但只有算子级增量（`lookback == 0`）那条分支真的满足约束。评审提出的三个 P1 全部经代码核实为真，本轮按事务语义重写提交路径，并把 `sequenceColumn` 的键空间与 XNNPACK 闸门判据一并收紧。

**一、缺陷（整改前事实）**

- `processForecastSeriesChunk()` 的 lag / 尾部重算分支在 ORT 前向**之前**就 `appendRawRows(stream.buffer, rows)`。前向失败后 `buffer` 已含本 chunk，而 `totalRows` / `nextWindow` 没动 —— 重试同一 chunk 会重复追加，窗口位置随之错位。
- 时间游标 `lastOrdinal` / `hasLastOrdinal` 同样在前向之前写入。中途某行时间非法或前向失败时游标不回滚，重试时把本来合法的输入判成 `InvalidTime`。
- `processForecastChunk()` 按组串行调用：A 前向成功即提交、B 失败使整个 `processChunk()` reject，调用方无法安全重试整批（A 已前进）。
- `unload()` 只清 `model_` 与 `streamEngine_`，未清 `forecastStreams_` / `forecastStreamOrder_` / `vocabs_`：常驻不释放是次要问题，真正的问题是**跨模型污染** —— 同一 Engine 换模型后同 `sequenceId` 命中旧状态，feature stream 与窗口游标与新 schema 不一致。
- `sequenceKey()` 用 `std::to_string(double)` / bool 分支把数值型、布尔型 ID 折进同一个键空间：默认 6 位有效数字会让 `1.0000001` 与 `1.0000002` 合并，字符串 `"true"` 与布尔 `true` 同键，`"1.000000"` 与数值同键 —— 静默串组。

**二、落地口径**

- **草稿副本**：`ForecastStream` 结构体上移到首次使用之前，新增 `cloneStream()`（逐字段复制；`featureStream` 用 `std::make_unique<StreamingFeatureEngine>(*source)` 深拷贝）。`processForecastSeriesChunk()` 增第 4 参 `ForecastStream& stream`，只在这份草稿上执行，不再自己查 / 建 map 槽位。
- **先组装后提交**：全部组前向成功后，先把 `all` 结果按序拼好并对 `all` / `forecastStreamOrder_` / `forecastStreams_` 按新增条数 `reserve`，再统一 promote。拼装与容量预留都落在提交之前，避免“结果拼接或容器扩容失败”发生在部分序列已提交之后。不做 OOM 事务框架 —— 注释已改成准确口径：“任一组处理或前向失败时不提交”，并显式写明提交循环内的分配失败不在保证范围内。
- **整批统一提交**：`processForecastChunk()` 改为 Job 列表 —— 先按 `sequenceColumn` 切组（已有 ID 取 `cloneStream()` 深拷贝，新 ID 用冷草稿），新增序列上限检查在提交前统一判（超限 `BATCH_TOO_LARGE`，报文改为 “this chunk's new series would exceed the limit”）；全部组前向成功后才 `forecastStreams_[id] = std::move(job.draft)` 并按组序拼接预测。任一组抛出即整批不落盘：不前进游标、不追加尾部、不为未见过 ID 留下空 stream。
- **`unload()` 收口**：在原有清理后追加 `forecastStreams_.clear()` / `forecastStreamOrder_.clear()` / `vocabs_.clear()`；`attach()` 会重新填 `vocabs_`，故清词表不影响 reload。
- **`sequenceColumn` 收紧为标签而非度量**（评审方案一）：`sequenceKey(cell, column, ctx)` 只接受非空 `std::string`，其它类型抛 `BATCH_VALIDATION_FAILED`（“must hold a non-empty string; numeric and boolean ids are not accepted”），空串同码但报文区分。一次性分组路径与流式分组路径共用同一函数；流式组 key 只算一次（原实现误算两次）。文档口径同步写进 spec 注释：值必须是**非空字符串**，**不接受 number / boolean / null**，空串也拒绝。
  - 两处拒绝的分工：单元格**存在但不是字符串**（number / boolean）→ `BATCH_VALIDATION_FAILED`（键空间问题）；单元格**缺失或为 `null`**（该行根本没值）→ `FEATURE_INVALID`（feed 里缺值，与其它缺失值同口径）。两者都发生在分组阶段、都早于任何状态变更，报文分别点名“非字符串 / 空串 / 该行无值”。
- **XNNPACK 闸门判据由“请求”改为“实际启用”**：`isXnnpackProvider()` → `isXnnpackProviderName()`（小写后精确匹配 `xnnpack` / `xnnpackexecutionprovider`，不再子串匹配）；判定逻辑抽到纯函数头 `cpp/package/provider_gate.hpp`（`isXnnpackProviderName` / `refuseXnnpackDynamicBatch`，`std::tolower` 前先转 `unsigned char`，避免非 ASCII 字节的未定义行为）；`assembler.cpp` 只负责 `core::probeProvider()` 取 `ProviderInfo`，再交给纯函数裁决，闸门条件改为 `contract.dynamicBatch && xnnpackWillBeEnabled(...)`。这样“请求 XNNPACK 但设备无可用 EP、实际回落 CPU”不再被误拒。刻意**不用** `core::Session::activeProviders()` 作判据：它是 IO 归因，`wide8_reg` 的 trace 里明明有 XNNPACK 节点，它却只报 `[CPUExecutionProvider]`（见 §16.4.12）。
- **内存档位口径核对**：`batch_limit.hpp` 已符合评审要求（`kMidLimits = kLowLimits`，`maxStreamGroupEntries = 250_000`；`kHighLimits` 500_000；`maxBatchRows` / `maxHistoryRows` / `maxInputElementsTotal` / `maxResultBytesTotal` 保持占位）。Mid 无真机基线，fail-closed 不猜；README 口径改为逐档写清依据 —— `low` 250k（低档真机基线）、`mid` 250k（沿用 low 的保守取值、无独立标定）、`high` 500k（高档真机基线），并明确 row / element / result 与 part③ lump-sum 仍是占位、不构成完整生产内存安全保证。

**三、端侧验证（Android 双机 CPU + iOS 模拟器）**

为让失败发生在「尾部已追加之后」，新造 fixture `ts_roll`（`ts_lag` 同模型 + `sid` 分组 + `f0` 挂 `log1p` 变换，域外即 `FeatureInvalid`），坏行走 `log1p domain requires x > -1`，报文回读为 `BATCH_VALIDATION_FAILED cause=FEATURE_INVALID feature=f0`。探针 `runStreamRollback` 五组断言，参考值取同 fixture 三段 chunk 直通拼接：

| 场景 | 修后（iolite / k62v1 / iOS 模拟器） | 修前（反向对照，iolite） |
|---|---|---|
| 1 lag 尾部已追加后前向失败，重试同一 chunk | 失败码 `FEATURE_INVALID/f0` OK；重试 2/2 窗与参考逐值一致 OK | 失败后重试 `InvalidTime`（游标已泄漏）FAIL |
| 2 A 成功 / B 失败，整批重试 | 重试 4/4 窗与参考逐值一致 OK | 重试 `InvalidTime`（A 已提交且游标泄漏）FAIL |
| 3 坏 chunk 中途时间倒序，重试落在泄漏游标之下 | 拒绝 `InvalidTime`；重试被接受并闭 1 窗 OK | 重试被拒绝（`lastOrdinal` 泄漏到 day6）FAIL |
| 4 `unload()` → 同会话 reload 同 `sequenceId` | reload 后 `sequenceStreams=0`、首 chunk 0 窗 OK | reload 后 `sequenceStreams=2`（旧 A/B 残留）FAIL |
| 5 `sid` 为数值 / 空串 | 均 `BATCH_VALIDATION_FAILED`（报文分别指名类型与空串）OK | 不报错、静默接受（`std::to_string` / bool 分支）FAIL |

- 三端逐条一致：两台 Android 真机与 iOS 模拟器（iPhone 16 Pro，iOS 18.1）均 9/9 OK，参考值三端逐位相同（`ref windows=0/2/2`，`A:[0.277883,0.019820] | B:[33.244595,9.131598] | A:[0.252510,0.323618] | B:[52.458714,54.663509]`）。
- 反向对照的取法：把三处引擎改动 `git stash` 掉重建 APK，同一探针在基线代码上跑出 4 处 FAIL，恢复后全绿 —— 用例确实能拦住这几类回退。
- **iOS 侧取证方式与前序不同（本轮补充）**：iOS 上 `exportReport` 报 `DiagnosticsBridge unavailable` / `diag:export:NO_BRIDGE`（该桥只在 Android 侧落盘 `/data/user/0/com.testonnx/files/diag/`），且 `simctl launch --console` 与 `log stream`（含 `com.facebook.react.log` 子系统）都抓不到 RN `console.log` 行，只能 `xcrun simctl io <udid> screenshot` 截图读取逐条断言。结果：`rollback` 相位 9/9 OK；同一会话另跑 `xnn` 相位 9/9 OK（6 个动态批模型均 `PROVIDER_REQUIRES_STATIC_BATCH`，CPU 对照 `rows=8/8`，`static_batch4` 走 XNNPACK `rows=4/4 maxDev=2.98e-8 evidence=[XNNPACKExecutionProvider/1of1]`）。
- iOS 侧 fixture 需单独部署：`ios/fixtures/` 是 Xcode folder reference，本轮补拷 `ts_roll`（此前缺失）与 `xnn_nr` / `xnn_rs` / `static_batch4`（此前缺失，导致首跑两条 `ASSET_MISSING`）；资源变更后必须重新 `xcodebuild` 才进 bundle。**随后把两侧 fixture 拉平（110 对 110）并复跑全量 `probes` 相位**：iOS 上 `ALL=128 OK=101 INFO=27 FAIL=0`，110 个 fixture 全部加载/推理通过（`ts_*` 全族、`index_i32/i64`、`onehot_i32/i64`、`bd_*`、`q_*`、`mc5/mc10`、`real_*`），此前「iOS 侧只看过 ts_mlp/ts_tree」的缺口就此补上。
- iOS 侧读 500+ 条摘要的办法：summary 屏上装不下，临时改成只渲染 `FAIL` / `FAIL(...)` 项 + 一个 `ALL/OK/INFO/FAIL` 计数行（观测型读数 `rss=` / `entries=` 与 `diag:export:NO_BRIDGE` 不计入失败）；不能用 `grep FAIL` 数日志，拒绝用例报文本身含 `BATCH_VALIDATION_FAILED` 会误计。
- 原始日志：`TestOnnx/results/2026-12-31-rollback/`（`iolite-rollback.log` / `k62v1-rollback.log` / `iolite-rollback-baseline.log` / `ios-sim-rollback.png` / `ios-sim-xnn-guard.png`，本地、不入库）。
- **长期回归资产已入仓**：fixture 生成脚本 `dev/tabular-fixtures/export_rollback_fixture.py` + 产物 `dev/tabular-fixtures/ts_roll/`（模型/schema/manifest，已校成与 harness 部署字节一致），以及可照单执行的回归脚本 `dev/tabular-rollback-probe.md`（fixture 性质、5 组断言判据、预期日志、真机跑法、反向对照步骤、覆盖边界）。harness 本身不进主仓，但这三样足以在引擎改动后重建同样的端侧回归。
- 既有分组 fixture（`ts_group_stream` / `ts_multi` / `ts_step_multi` / `ts_group_lag`）的 `sid` 全为字符串 `"A"`/`"B"`，键空间收紧不影响；`probes` 相位整链复跑确认一次性分组路径无回退。
- host：`test:parser` 861 checks 0 failures（较上轮 +22，新增 `providerGateChecks()`：6 个规范名大小写变体命中、10 个近似名/含 `xnnpack` 子串/高字节名不命中、再加 6 条裁决表 —— 其中“请求 XNNPACK + 探测不可用 + 动态批”必须放行，这正是真机端造不出来的分支）、`test:errors` 12 pass / 0 fail、`check:spec-sync` OK、`tsc` OK。引擎 TU 不在 host 编译列表内（见 §16.1），故回滚语义只能靠端侧 fixture 验证，这也是本轮新增 `ts_roll` + 反向对照的原因。
