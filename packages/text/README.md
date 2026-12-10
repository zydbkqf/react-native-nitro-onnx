# @react-native-nitro-onnx/text

端侧文本处理：tokenizer + 分词、embedding、分类、NER / POS、语言检测、拼写、补全、抽取式摘要。所有模型与词典都由宿主在运行时提供，包内**不含任何数据资产**。

## 安装

```sh
yarn add @react-native-nitro-onnx/text
cd ios && bundle exec pod install
```

## Tokenizer 编译开关

`ONNX_TEXT_TOKENIZER` 决定是否把 tokenizer 组件编进包：

| 值 | 行为 |
|---|---|
| 未设 / `all` | 编译 tokenizer adapter（默认） |
| 空串 / `off` / `none` / `0` | 不编译，`NitroTextTokenizer` 的每个方法都 reject `UNSUPPORTED_TASK` |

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
  { ids: [[5, 200]], wordIds: [[1, 2]], texts: ['Alice Smith'], offsets: spans.buffer },
  { aggregation: 'first' },
);
await pos.tagIds({ ids: [[5, 200]], wordIds: [[1, 2]], texts: ['Alice Smith'], offsets: spans.buffer });
```

`wordIds` 里 `0` 表示特殊符或 padding 位置，会被整位跳过；同一个 `wordId` 的连续位置按 `aggregation` 聚成一个词。

开着 tokenizer 时这些方法反向 reject，`availableComponents()` 也不会再报 `tokenizers`。`extractEntitiesIds` / `tagIds` 额外要求 `texts`、`wordIds` 与 `offsets`，否则报 `INVALID_INPUT`。

## 运行时数据

| 组件 | 必需输入 |
|---|---|
| tokenizer | `TextTokenizerConfig.tokenizer.tokenizer` → `tokenizer.json` |
| 分词（`segment()`） | `config.jieba.dict`、`config.jieba.hmm`（必填），`userDict` 可选 |
| encoder / classifier / ner / pos | `model` → `.onnx` |
| 语言检测 | `model` → fastText `lid.176.ftz` |
| 拼写 | `dictionary.aff` / `dictionary.dic` 成对 |
| 补全 | `dictionary` → `word [freq [tag]]` 文本 |

iOS 上 `resource` / `bundle` 会被解析成真实路径；Android 的 `asset` 会读出后拷进 app cache 一次。
