# @react-native-nitro-onnx/text

端侧文本处理：tokenizer + 分词、embedding、分类、NER / POS、语言检测、拼写、补全、抽取式摘要。所有模型与词典都由宿主在运行时提供，包内**不含任何数据资产**。

基于 Nitro Modules，推理走 `@react-native-nitro-onnx/runtime-ios` / `runtime-android` 提供的 ONNX Runtime（CPU EP）。

## 组件

| 对象 | 能力 | 依赖 |
|---|---|---|
| `TextTokenizer` | `encode` / `decode` / `segment`，UTF-16 偏移 + `wordIds` | `tokenizer.json`，jieba 词典（`segment`） |
| `TextEncoder` | `encode` / `similarity` / `encodeIds` | ONNX embedding 模型 |
| `TextClassifier` | `classify` / `classifyIds` | ONNX 分类模型 |
| `TextNer` | `extractEntities` / `extractEntitiesIds` | ONNX 逐 token 分类模型 |
| `TextPos` | `tag` / `tagIds` | ONNX 逐 token 分类模型 |
| `TextLanguageDetector` | `detect` | fastText `lid.176.ftz` |
| `TextSpellChecker` | `check` | Hunspell `.aff` / `.dic` |
| `TextCompleter` | `complete` | 纯文本词表 |
| `TextSummarizer` | `summarize` | 无（TextRank，纯计算） |

`getOnnxText().availableComponents()` 同步返回这份清单的真实子集：编译开关会改变 `tokenizers` / 分词 / lid / spell 是否可用。

## 安装

```sh
yarn add @react-native-nitro-onnx/text @react-native-nitro-onnx/core \
  @react-native-nitro-onnx/runtime-ios @react-native-nitro-onnx/runtime-android
cd ios && bundle exec pod install
```

要求 `react-native >= 0.78`、`react-native-nitro-modules >= 0.35.8`。

`@react-native-nitro-onnx/core` 必须写进宿主 `package.json`：`text` 在 podspec 与 Gradle 里都直接依赖 core，而 RN autolinking 不会跟随传递依赖，漏装会在 Android 构建时被 `:react-native-nitro-onnx_core` 缺失直接拦下。`runtime-ios` / `runtime-android` 提供 ONNX Runtime，装哪个取决于目标平台。

## 快速上手

```ts
import { getOnnxText } from "@react-native-nitro-onnx/text";

const text = getOnnxText();

// tokenizer：offset 与 wordIds 是后续任务的基础
const tokenizer = text.createTokenizer();
await tokenizer.load({
  tokenizer: { path: "/data/tokenizer.json", base: "absolute" },
  padding: { side: "right", tokenId: 0 },
  truncation: "longest",
  maxTokenLength: 128,
});
const batch = await tokenizer.encode(["端侧推理需要把模型放进应用包"]);
const words = await tokenizer.segment(["端侧推理"]);

// embedding + 相似度
const encoder = text.createEncoder();
await encoder.load({
  task: "embedding",
  model: { path: "/data/mini-lm.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" }, padding: { side: "right", tokenId: 0 } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { tokenEmbeddings: "last_hidden_state" },
  pooling: "mean",
  normalize: true,
  maxSequenceLength: 256,
  maxBatchSize: 8,
  dynamicBatch: true,
  dynamicSequence: true,
});
const embedding = await encoder.encode(["hello world"]);
const score = await encoder.similarity("hello world", "goodbye world");

// 分类
const classifier = text.createClassifier();
await classifier.load({
  task: "classification",
  model: { path: "/data/cls.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { logits: "logits" },
  id2label: ["negative", "positive"],
  maxSequenceLength: 128,
  maxBatchSize: 8,
  dynamicBatch: true,
  dynamicSequence: true,
});
const labels = await classifier.classify(["I love this movie"], { topK: 2 });

// NER：结果是原文的 UTF-16 切片
const ner = text.createNer();
await ner.load({
  task: "ner",
  model: { path: "/data/ner.onnx", base: "absolute" },
  tokenizer: { tokenizer: { path: "/data/tokenizer.json", base: "absolute" } },
  inputs: { inputIds: "input_ids", attentionMask: "attention_mask" },
  outputs: { logits: "logits" },
  id2label: ["O", "B-PER", "I-PER"],
  labelScheme: "bio",
  maxSequenceLength: 128,
  maxBatchSize: 4,
  dynamicBatch: true,
  dynamicSequence: true,
});
const entities = await ner.extractEntities(["Alice Smith founded Acme"]);

// 语言检测 / 拼写 / 补全 / 摘要
const lid = text.createLanguageDetector();
await lid.load({ model: { path: "/data/lid.176.ftz", base: "absolute" }, minLength: 20 });
const language = await lid.detect("今天天气不错");

const spell = text.createSpellChecker();
await spell.load({
  dictionaries: [{ aff: { path: "/data/en.aff", base: "absolute" }, dic: { path: "/data/en.dic", base: "absolute" } }],
  language: "en",
});
const suggestions = await spell.check("speling");

const completer = text.createCompleter();
await completer.load({ dictionary: { path: "/data/words.txt", base: "absolute" }, maxCandidates: 10 });
const candidates = await completer.complete("端侧", { limit: 5 });

const summarizer = text.createSummarizer();
await summarizer.load({ maxSentences: 3 });
const summary = await summarizer.summarize(article, { maxLength: 120 });
```

每个对象都有 `load()` / `isLoaded()` / `unload()`；`unload()` 之后 `isLoaded()` 为 `false`，再调任务方法报 `NOT_LOADED`。

## Tokenizer 编译开关

`ONNX_TEXT_TOKENIZER` 决定是否把 tokenizer 组件编进包：

| 值 | 行为 |
|---|---|
| 未设 / `all` | 编译 tokenizer adapter（默认） |
| 空串 / `off` / `none` / `0` | 不编译，`TextTokenizer` 的每个方法都 reject `UNSUPPORTED_TASK` |

- iOS 在 `pod install` 期读取该变量，改开关**必须重跑 `bundle exec pod install`**。
- Android 在 gradle 配置期读取（`ONNX_TEXT_TOKENIZER=off ./gradlew assembleDebug`）。
- 桌面 CMake：`-DNITRO_ONNX_TEXT_TOKENIZER=off`。

不编 tokenizer 时，宿主自行分词后走 ids 入口：

```ts
// 各行必须等长；attentionMask 可省略（默认全 1）
await encoder.encodeIds({ ids: [[5, 200, 3, 102]], attentionMask: [[1, 1, 1, 1]] });
await classifier.classifyIds({ ids: [[5, 200, 3, 102]] }, { all: true });

// NER / POS 的结果是原文切片，所以还要原文、词边界与 UTF-16 偏移
const spans = new Int32Array([0, 5, 6, 11]); // [batch, seq, 2]，UTF-16 unit
await ner.extractEntitiesIds(
  { ids: [[5, 200]], wordIds: [[1, 2]], texts: ["Alice Smith"], offsets: spans.buffer },
  { aggregation: "first" },
);
await pos.tagIds({ ids: [[5, 200]], wordIds: [[1, 2]], texts: ["Alice Smith"], offsets: spans.buffer });
```

`wordIds` 里 `0` 表示特殊符或 padding 位置，会被整位跳过；同一个 `wordId` 的连续位置按 `aggregation` 聚成一个词。

开着 tokenizer 时这些方法反向 reject，`availableComponents()` 也不会再报 `tokenizers`。`extractEntitiesIds` / `tagIds` 额外要求 `texts`、`wordIds` 与 `offsets`，否则报 `INVALID_INPUT`。

## 运行时数据

| 组件 | 必需输入 |
|---|---|
| tokenizer | `TextTokenizerConfig.tokenizer` → `tokenizer.json` |
| 分词（`segment()`） | `config.jieba.dict`、`config.jieba.hmm`（必填），`userDict` 可选 |
| encoder / classifier / ner / pos | `model` → `.onnx` |
| 语言检测 | `model` → fastText `lid.176.ftz` |
| 拼写 | `dictionary.aff` / `dictionary.dic` 成对 |
| 补全 | `dictionary` → `word [freq [tag]]` 文本 |

`ModelPath` 的 `base` 支持 `absolute` / `resource` / `bundle` / `asset`。iOS 上 `resource` / `bundle` 会被解析成真实路径；Android 的 `asset` 会读出后拷进 app cache 一次。

## 错误

所有异步方法 reject 的是 `TextError`，带 `code` 与 `message`（native 侧以 `CODE: detail` 前缀回传，JS 侧拆回结构）。常见码：

`INVALID_INPUT`、`INVALID_UNICODE_INPUT`、`EMPTY_TEXT`、`NOT_LOADED`、`ALREADY_LOADED`、`LOAD_IN_PROGRESS`、`RUN_IN_PROGRESS`、`UNLOAD_IN_FLIGHT`、`CONFIG_INVALID`、`MODEL_LOAD_FAILED`、`MODEL_CONTRACT_MISMATCH`、`INPUT_TOO_LONG`、`BATCH_TOO_LARGE`、`UNSUPPORTED_TASK`、`FEATURE_UNAVAILABLE`、`INFERENCE_FAILED`。

同一对象同一时间只允许一次运行，重入报 `RUN_IN_PROGRESS`；`unload()` 期间的新任务报 `UNLOAD_IN_FLIGHT`。

## 说明

- 实体与 tag 的 `text` 始终等于 `input.slice(start, end)`（UTF-16 unit，含代理对边界）。
- 文本超窗时按 §4.3 两遍编码丢弃**整词**，不会出现半个词的实体；ids 入口不做截断，padding 由调用方负责。
- 推理固定 CPU EP；tokenizer 的 Rust 归档是预编译产物，随包分发。
- 第三方许可见 [NOTICE](./NOTICE)。
