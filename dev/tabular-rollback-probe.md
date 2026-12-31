# Forecasting 流式失败回滚：端侧回归脚本（§16.4.13）

这段回归保护 `packages/tabular` 的**时序流式 chunk 事务语义**：`processChunk()` 抛错后，durable 状态必须与 chunk 之前一模一样 —— 不追加尾部、不前进时间游标、不提前提交任何一条序列。

引擎 TU（`cpp/engine/tabular_engine.cpp`）不在 host 测试的编译列表内（见 `tabular-design.md` §16.1），所以这条语义**只能端侧验证**。本文件是把它做成可复现资产的最小集合：fixture 生成脚本 + 探针断言 + 预期输出 + 反向对照做法。

## 一、fixture

`dev/tabular-fixtures/export_rollback_fixture.py` 生成 `dev/tabular-fixtures/ts_roll/`，已随仓库提交：

- 模型：复用 `ts_lag.onnx`（`[N, L=3, F=2]` 线性头，engine 滑窗、stride 2）。
- schema 两处改动：`sequenceColumn: "sid"`（每组独立游标，可验证"第二组失败时第一组未提交"）；`f0` 挂 `transform [{kind: "log1p"}]`。
- 关键性质：`f0 <= -1` 时在**特征派生阶段**`FEATURE_INVALID`，而这一步发生在**原始尾部已追加之后**。这是老实现泄漏 durable 状态的位置；用一个"输入校验前就拒绝"的错误（如空批、列宽不符）验证不到。

三件套已随仓库提交在 `dev/tabular-fixtures/ts_roll/`（`model.onnx` / `schema.json` / `manifest.json`），脚本 `dev/tabular-fixtures/export_rollback_fixture.py` 只依赖这份受控资产：schema 在脚本里内联（含上面两处改动），manifest 的 `schemaSha256` / `modelSha256` 每次从磁盘字节重算，所以改完 schema 重跑一次就自洽。

```bash
python3 dev/tabular-fixtures/export_rollback_fixture.py      # 重写 schema.json + manifest.json
cp dev/tabular-fixtures/ts_roll/* \
   TestOnnx/android/app/src/main/assets/fixtures/ts_roll/    # 部署到 harness（资源变更需重装 APK）
```

模型侧要换头（例如换 L / F）时，替换 `ts_roll/model.onnx` 并按新形状改脚本里的 `SCHEMA["inputs"][0]["shape"]` 与 `columns`，再跑上面的命令。

## 二、探针

harness `App.tsx` 的 `runStreamRollback()`（相位名 `rollback`，`AUTO_PHASE = "rollback"`）。两组序列 A/B 各 6 行（`t` 逐日、`sid` 为字符串、`f0/f1` 为数值），chunk 切分为每 series 每 chunk 2 行：

```
chunk0 = A0,A1,B0,B1    chunk1 = A2,A3,B2,B3    chunk2 = A4,A5,B4,B5
```

引擎 L=3、stride=2，所以 chunk0 闭 0 窗、chunk1 与 chunk2 各闭 2 窗。参考值取同 fixture 三段直通拼接，断言不看数值大小、只看"失败重试后是否与直通逐值一致"。

| # | 断言 | 通过判据 |
|---|---|---|
| 1 | 单独序列 A，chunk1 的 `f0` 改 `-5` 触发 `log1p` 拒绝后，重试原 chunk1+chunk2 | 失败码 `BATCH_VALIDATION_FAILED` + `cause=FEATURE_INVALID` + `feature=f0`；重试闭 2 窗且与参考逐值一致 |
| 2 | A+B 同 chunk，B 的行 `f0=-5`（A 先成功）后整批重试 | 重试闭 4 窗且与参考逐值一致（A 的窗口不能被提交后重放一遍） |
| 3 | chunk1 内 `t` 走到 day6 再回退到 day3（中途失败），随后用 day3/day4 重试 | 坏 chunk 抛 `INVALID_TIME`；**重试被接受**并闭 1 窗（老实现因游标停在 day6 而拒绝） |
| 4 | 同一会话 `unload()` → reload 同 fixture，再喂 chunk0 | reload 后 `sequenceStreams = 0`；chunk0 闭 0 窗 |
| 5 | `sid` 为数值 `7` / 空串 `""` | 均 `BATCH_VALIDATION_FAILED`，报文分别是"must hold a non-empty string"与"is an empty string" |

预期日志（全部 `OK`，无 `FAIL`/`ERROR`）：

```
[rollback] ref windows=0/2/2 A:[...] | B:[...] | A:[...] | B:[...]
[rollback] 1 failed chunk -> BATCH_VALIDATION_FAILED cause=FEATURE_INVALID feature=f0: log1p domain requires x > -1 OK
[rollback] 1 retry windows=2/2 OK
[rollback] 2 A-ok/B-fail -> BATCH_VALIDATION_FAILED cause=FEATURE_INVALID: log1p domain requires x > -1 OK
[rollback] 2 retry windows=4/4 OK
[rollback] 3 backwards time -> BATCH_VALIDATION_FAILED OK
[rollback] 3 retry below leaked cursor windows=1 OK
[rollback] 3 retry below leaked cursor -> accepted OK
[rollback] 4 after unload->reload seq=0 OK
[rollback] 4 replay chunk1 windows=0/0 OK
[rollback] 5 numeric sid -> BATCH_VALIDATION_FAILED: sequenceColumn "sid" must hold a non-empty string; numeric and boolean ids are not accepted OK
[rollback] 5 blank sid -> BATCH_VALIDATION_FAILED: sequenceColumn "sid" is an empty string OK
```

`3 backwards time -> BATCH_VALIDATION_FAILED`：时序拒绝走 `INVALID_TIME`，但报文在通道上被包成 `BATCH_VALIDATION_FAILED` 信封时成因字段区分，探针两者都接受。

## 三、跑法（Android 真机）

```bash
cd TestOnnx/android && ./gradlew assembleDebug -PreactNativeArchitectures=arm64-v8a --console=plain
adb -s <serial> install -r app/build/outputs/apk/debug/app-debug.apk
adb -s <serial> reverse tcp:8081 tcp:8081      # Metro 必须是 reverse
adb -s <serial> logcat -c -s ReactNativeJS:V
adb -s <serial> shell am force-stop com.testonnx
adb -s <serial> shell monkey -p com.testonnx -c android.intent.category.LAUNCHER 1
adb -s <serial> logcat -d -s ReactNativeJS:V   # 相位自动跑，末尾 exportReport("rollback")
```

`AUTO_PHASE` 是 `App.tsx` 里的常量：改相位要先改它（Metro 热更即可，不必重装 APK；改了 fixture 资源才需要重装）。

## 三·补、跑法（iOS 模拟器）

iOS 侧 fixture 根是 `TestOnnx/ios/fixtures/`，在 Xcode 工程里是 **folder reference**（pbxproj `lastKnownFileType = folder`）——放进去的文件自动进 bundle，不用改工程，但**必须重新构建 app** 才生效。两个坑：① 这套 iOS fixture 目录此前只手工拷过部分 ts 模型，`ts_roll` / `xnn_nr` / `xnn_rs` / `static_batch4` 都缺，不拷就是 `ASSET_MISSING: manifest.json not found`；② iOS 上 `exportReport` 走不到 `DiagnosticsBridge`，日志只能靠**截图**取证。

```bash
cp dev/tabular-fixtures/ts_roll/* ~/Projects/TestOnnx/ios/fixtures/ts_roll/
cp -R ~/Projects/TestOnnx/android/app/src/main/assets/fixtures/{xnn_nr,xnn_rs,static_batch4} ~/Projects/TestOnnx/ios/fixtures/

cd ~/Projects/TestOnnx/ios
export PATH="$HOME/.rubies/ruby-4.0.10/bin:$PATH"      # 系统 /usr/bin/bundle 走 ruby 2.6 不可用
bundle exec pod install                                # CocoaPods 必须 bundle exec
xcodebuild -workspace TestOnnx.xcworkspace -scheme TestOnnx -configuration Debug \
  -sdk iphonesimulator -destination 'platform=iOS Simulator,id=0D6873DC-F53F-44B7-AB9E-679CC00F2E38' \
  -derivedDataPath build/dd build

UDID=0D6873DC-F53F-44B7-AB9E-679CC00F2E38
xcrun simctl boot $UDID; xcrun simctl install $UDID ios/build/dd/Build/Products/Debug-iphonesimulator/TestOnnx.app
xcrun simctl launch $UDID org.reactjs.native.example.TestOnnx   # Debug 构建，JS 走本机 Metro :8081
sleep 80 && xcrun simctl io $UDID screenshot /tmp/ios-shot.png # 相位结果只能这样读
```

- `simctl launch --console` 基本只有启动噪音（RN `console.log` 不走该通道）；`log stream --predicate 'subsystem == "com.facebook.react.log"'` 与本轮过滤也抓不到 `[rollback]` 行。截图是可靠手段，本次 iOS 证据即截图（归档 `TestOnnx/results/2026-12-31-rollback/ios-sim-rollback.png`、`ios-sim-xnn-guard.png`，本地、不入库）。
- iOS 顶部汇总行出现 `diag:export:NO_BRIDGE` 属预期，不代表断言失败：9 条子项全 `OK` 即为通过。
- **全量 `probes` 相位在 iOS 上怎么读**：先把 fixture 全量拉平（`rsync -a --ignore-existing android/app/src/main/assets/fixtures/ ios/fixtures/`，两侧都是 110 个目录），再重新 `xcodebuild`（folder reference 才会进 bundle）。summary 有 500+ 条，屏幕装不下，临时把渲染切成「只摆非 OK 项 + 计数」——判据是 `ALL=<条数> OK=<n> INFO=<观测项> FAIL=<n>`，只有值是 `FAIL` / `FAIL(...)` 的才算失败；`stream-res-*:rss=…` / `vocab_*:entries=…` 这类是观测读数，`diag:export:NO_BRIDGE` 是通道缺失，都不算失败。本轮结果：`ALL=128 OK=101 INFO=27 FAIL=0`（110 个 fixture 全量在 iOS 加载/推理，含 `ts_*` 全族、`index_i32/i64`、`onehot_i32/i64`、`bd_*`、`q_*`、`mc5/mc10`、`real_*`）。
  注意别用 `grep FAIL` 数日志：拒绝用例的报文本身含 `BATCH_VALIDATION_FAILED`，会误计（本轮 naive 计数得到 15，全是这类文本）。

## 四、反向对照（证明用例有牙）

改这条路径后要确认探针仍能拦住旧行为：把引擎改动暂时移出，重建 APK，同一探针应红 6 条。

```bash
git stash push -m control -- packages/tabular/cpp/engine/tabular_engine.hpp \
                              packages/tabular/cpp/engine/tabular_engine.cpp \
                              packages/tabular/cpp/package/assembler.cpp
cd TestOnnx/android && ./gradlew assembleDebug -PreactNativeArchitectures=arm64-v8a
# 装包、跑同一相位，预期：
#   1/2 组 ERROR: forecasting stream timeColumn went backwards   (尾部与游标泄漏)
#   3 retry below leaked cursor -> BATCH_VALIDATION_FAILED FAIL
#   4 after unload->reload seq=2 FAIL                            (旧序列残留)
#   5 numeric sid / blank sid -> 不报错 FAIL                      (键空间未收紧)
git stash pop && cd TestOnnx/android && ./gradlew assembleDebug -PreactNativeArchitectures=arm64-v8a
```

对照日志归档在 `TestOnnx/results/2026-12-31-rollback/iolite-rollback-baseline.log`（本地，不入库）。

## 五、边界

- 这条探针**不**覆盖 `provider: "xnnpack"` 在本机不可用时的放行分支：手上两台 Android 真机与 iOS 模拟器的 `listProviders()` 都报 XNNPACK 可用（iOS = CPU / XNNPACK / CoreML），三端都造不出"请求了但装不上"的环境。而且**用 providerOptions 也造不出来**：`core` 的 `xnnpackAvailability()` 是静态探针——往一次性 session options 里 append 一次 `XNNPACK`，不看任何选项，结果按 static 缓存；只要 runtime 编进了该 EP 就恒为可用。唯一能翻成不可用的条件是换一个不带 XNNPACK EP 的 ORT 构建。该分支因此由 host 的 `providerGateChecks()`（`test:parser`，6 条裁决表含"请求 + 探测不可用 + 动态批必须放行"）覆盖，见 §16.4.13。
- `ts_roll` 只对 `log1p` 域敏感；若将来特征算子集合变化，换一个"派生阶段必拒"的算子即可，探针逻辑不变。
