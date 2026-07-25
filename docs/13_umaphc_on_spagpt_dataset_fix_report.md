# UMAP-HC 方法复现及其在 SPA-GPT FPGA RSA 数据集上的迁移验证整改报告

生成时间：2026-07-24

## 1. 已确认的项目目标

本项目目标不是复现 SPA-GPT 的 DQN、PER 或强化学习流程，也不是声称复现 UMAP-HC 论文原始智能卡 RSA 实验的数值。当前目标是：

> 根据 `2025TCAD钱宇晗A_UMAP-based_Clustering_Side-Channel_Analysis_on_Public-Key_Cryptosystems.pdf` 重新实现 UMAP-HC 方法流程，并将该流程迁移应用到 SPA-GPT 公开 FPGA RSA 功耗数据集 `3-FPGA_noDelay_RSA.h5` 上。

论文方法核对结果：PDF 中的框架是 `sliding segmentation -> UMAP -> hierarchical clustering -> key recovery`。当前工程运行链路与此对应：

`连续功耗迹线 -> 滑动平均/粗定位/细分割 -> paper_append_next 统一片段长度 -> UMAP -> average-linkage hierarchical clustering -> 较大簇=S、较小簇=M -> RSA S/M 解析 -> post-hoc 用 /metadata/D 评价`

注意：这里使用的是 UMAP-HC 方法，不是 SPA-GPT 方法；数据集来自 SPA-GPT。

## 2. 数据源确认

主配置文件：

`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\configs\fpga_no_delay_rsa.yaml`

配置中的 H5 路径：

`D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞\SPA-GPT-reproduction\data\3-FPGA_noDelay_RSA.h5`

H5 只读核验：

| 对象 | shape | dtype | 说明 |
|---|---:|---|---|
| `/traces/FPGA_RSA_noDelay_for_paper` | `(3259392, 1)` | `float64` | 当前 for_paper 数据源 |
| `/traces/FPGA_RSA_noDelay_original` | `(2613120, 1)` | `float64` | 当前 original 数据源 |
| `/metadata/D` | `(128,)` | `int32` | 事后评价用私钥 |

`/metadata/D` 的全部元素为 `0xF0`；按 big-endian bit 展开为 1024 bit，其中 512 个 1。因此在“每 bit 先 S，bit=1 再 M”的 RSA square-and-multiply 参考语义下，参考操作数为：

`1024 S + 512 M = 1536 operations`

`/traces/FPGA_RSA_noDelay_for_paper` 的长度满足：

`3259392 = 1536 * 2122`

但本轮主流程没有仅凭该整除关系强行 reshape 成 `1536x2122`，因为当前整改目标要求不得预设操作数量，必须让分割阶段自行输出检测数量。该固定长度解释可以作为额外 prepared/fixed-length 对照，但不能混入当前 continuous 主结果。

## 3. 已证实根因与仍未证实假设

### 已证实根因

1. 评价配置曾存在 source-specific 串用风险。
   - 位置：`src/umaphc/cli.py`
   - 问题模式：`run_experiment(source_config, ...)` 后又调用 `evaluate_run(config, run)`。
   - 影响：for_paper/original 的 `trace_dataset`、`trace_role`、`drop_leading_operations`、`prepend_msb_one` 等评价语义可能被全局配置覆盖。
   - 修复：新增 `evaluate_run_from_saved_config(run_dir)`，评价默认读取该 run 冻结的 `config.yaml`。

2. 旧的 operation accuracy 命名会误导。
   - 位置：`src/umaphc/evaluation.py::evaluate_operations`
   - 问题：预测数量和参考数量不一致时，直接比较 `min(predicted, truth)` 前缀，却仍叫 `operation_accuracy`。
   - 修复：数量或语义不可比时，主 `operation_accuracy=null`，只输出 `prefix_aligned_diagnostic_accuracy`；同时输出 `paper_comparable=false`、`index_alignment_valid=false`、`count_delta`。

3. 现有 seed=0 UMAP-HC 结果的第一失败阶段在分割数量/起点语义。
   - for_paper 检出 1537 段，参考为 1536，`count_delta=1`。
   - original 检出 1538 段，参考为 1536，`count_delta=2`。
   - 因此后续 prefix accuracy 不能作为论文可比主指标。

4. RSA “最高位隐含”模型不应作为默认。
   - 位置：`src/umaphc/evaluation.py::rsa_square_multiply_labels`，`src/umaphc/recovery.py::strict_square_multiply_decode`
   - 当前默认：`drop_leading_operations=0`，`prepend_msb_one=false`。
   - 测试已覆盖 `0xF0 -> S,M,S,M,S,M,S,M,S,S,S,S` 全位模型。

### 仍未证实假设

1. `for_paper` 是否应被视为已经按操作等长拼接的 `1536x2122` prepared matrix，当前 H5 本身没有属性直接说明。
2. `readH5.py/readH5.m` 只是读取/绘图示例，不能单独证明 for_paper 的操作裁剪语义。
3. original 的首尾非运算区长度、for_paper 的裁剪语义、以及第一个粗峰是否对应第一个 RSA 操作仍需外部数据说明或更强波形证据确认。

## 4. 修改文件、函数与位置

| 文件 | 位置 | 修改 |
|---|---:|---|
| `src/umaphc/evaluation.py` | `ExternalEvaluation` 第 17 行；`evaluate_operations` 第 59 行 | 新增可比性字段、prefix 诊断 accuracy、best-permutation、NMI、ARI、count delta |
| `src/umaphc/experiment.py` | `load_saved_run_config` 第 378 行 | 从 run 自己的 `config.yaml` 读取冻结配置 |
| `src/umaphc/experiment.py` | `_reference_operations_from_config` 第 391 行 | 集中生成 post-hoc RSA 参考序列与语义说明 |
| `src/umaphc/experiment.py` | `evaluate_run_from_saved_config` 第 420 行 | 修复 CLI evaluate/source-specific 评价入口 |
| `src/umaphc/experiment.py` | `evaluate_run` 第 425 行 | 使用新增评价语义；写出 `paper_comparable/index_alignment_valid/count_delta` |
| `src/umaphc/experiment.py` | `diagnose_existing_run(s)` 第 598/738 行 | 阶段A：只读已有 run 中间数组/JSON，不重跑 UMAP |
| `src/umaphc/cli.py` | parser 第 36/54 行 | 新增 `features --source` 和 `diagnose-existing` |
| `src/umaphc/cli.py` | main 第 253/266/291/306 行 | stage 命令支持 source；evaluate/run-all/paper-exact 使用 source-specific 或 saved config |
| `tests/test_core.py` | 第 188/219/255/292/381/397/413 行 | 新增分割、RSA、评价语义、source-specific 测试 |

## 5. 修改依据

- PDF 方法依据：论文框架包含滑动分割、UMAP 降维、层次聚类和密钥恢复。
- 数据依据：H5 中 `D=0xF0` 重复 128 字节，按 RSA square-and-multiply 全 1024 bit 参考模型得到 1536 个 S/M 操作。
- 评价依据：当预测操作数与参考操作数不一致时，简单前缀比较不具有索引可比性，只能作为诊断，不应作为主 operation accuracy。
- 配置依据：同一次 run 的读取、恢复、评价必须使用同一份 source-specific 配置。

## 6. 新增测试与全部测试结果

新增/强化测试包括：

1. 连续模拟 S/M 操作的 paper_sliding 分割测试。
2. `lambda_i / alpha_i / beta_previous / s_i` 关系测试。
3. 首段、末段与 `boundary_count = segment_count + 1` 测试。
4. `paper_append_next` 短片段顺接和末段不足样本拒绝测试。
5. `0xF0` RSA bit 序列到 S/M 序列及 strict decode round-trip 测试。
6. 预测数量与参考数量不一致时，主 `operation_accuracy` 不可 paper-comparable 的测试。
7. source-specific run config 贯穿 post-hoc evaluate 的测试。

测试命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m pytest
```

结果：

```text
28 passed
```

第一次普通沙箱测试失败是因为 pytest 不能写入工程 `tmp/tests` 和 `.pytest_cache`，提权后同一命令通过。

## 7. 阶段A：复算已有 run，不重跑 UMAP

命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml diagnose-existing 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-201813-919092_paper_sliding_umap_hierarchical_s0' 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-202103-165810_paper_sliding_umap_hierarchical_s0'
```

输出：

`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\diagnostic_existing\20260724-211327`

结果：

| 数据源 | 旧 run | 预测操作数 | 参考操作数 | count_delta | paper_comparable | prefix diagnostic | best-permutation | NMI | ARI | 第一失败阶段 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| for_paper | `20260724-201813...` | 1537 | 1536 | 1 | false | 0.540365 | 0.540365 | 0.059532 | -0.051105 | 分割数量或起点语义不一致 |
| original | `20260724-202103...` | 1538 | 1536 | 2 | false | 0.652995 | 0.652995 | 0.007734 | 0.033166 | 分割数量或起点语义不一致 |

旧结果中的 “operation accuracy=0.540365/0.652995” 已改名为 prefix-aligned diagnostic accuracy，不能作为论文可比主指标。

## 8. 阶段C：只运行到分割与片段统一

命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml features --source for_paper
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml features --source original
```

输出 run：

- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-211702-224536_paper_sliding_umap_hierarchical_s0`
- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-211819-558066_paper_sliding_umap_hierarchical_s0`

分割结果：

| 数据源 | trace shape | rough peak count | boundary count | segment count | 参考操作数 | length min/median/max | peak interval min/median/max | first boundary | last end | X.shape |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|
| for_paper | `(3259392,)` | 1537 | 1538 | 1537 | 1536 | 836 / 1592 / 2430 | 1219 / 1592 / 1833 | 136 | 2446905 | `(1537, 2430)` |
| original | `(2613120,)` | 1538 | 1539 | 1538 | 1536 | 826 / 1594 / 2357 | 1316 / 1592 / 1813 | 67231 | 2514460 | `(1538, 2357)` |

阶段C没有强制凑成 1536 段。

## 9. 阶段D：seed=0 完整 UMAP-HC 运行

命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml paper-exact --seed 0
```

输出：

- log：`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\logs\run-all-20260724-212546.out.log`
- summary：`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\run_all_20260724-212546_summary.csv`
- for_paper run：`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-212013-792626_paper_sliding_umap_hierarchical_s0`
- original run：`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-212309-231596_paper_sliding_umap_hierarchical_s0`

UMAP 参数：

`n_neighbors=200, n_components=2, metric=euclidean, random_state=0, init=spectral`

HC 配置：

`AgglomerativeClustering(n_clusters=2, linkage=average, metric=euclidean)`

阶段D结果：

| 数据源 | X.shape | UMAP shape | HC cluster sizes | predicted ops | reference ops | count_delta | paper_comparable | frequency/prefix diagnostic | best-permutation | NMI | ARI | strict bit accuracy | complete key | robust edit distance | ins/del/sub |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| for_paper | `(1537, 2430)` | `(1537, 2)` | `[1307, 230]` | 1537 | 1536 | 1 | false | 0.540365 | 0.540365 | 0.059532 | -0.051105 | 0.494141 | false | 283 | 283 / 0 / 0 |
| original | `(1538, 2357)` | `(1538, 2)` | `[1345, 193]` | 1538 | 1536 | 2 | false | 0.652995 | 0.652995 | 0.007734 | 0.033166 | 0.492188 | false | 364 | 362 / 0 / 2 |

## 10. 修复前后结果表

| 数据源 | 修复前呈现 | 修复后呈现 |
|---|---|---|
| for_paper | operation accuracy 0.540365，容易被误读为主结果 | `operation_accuracy=null`；`paper_comparable=false`；`prefix_aligned_diagnostic_accuracy=0.540365` |
| original | operation accuracy 0.652995，容易被误读为主结果 | `operation_accuracy=null`；`paper_comparable=false`；`prefix_aligned_diagnostic_accuracy=0.652995` |
| 历史 1534/51.95% | 曾基于 “MSB隐含/丢首部操作” 假设 | superseded；不作为当前主结果 |

## 11. for_paper 与 original 数据语义对照

| 项目 | for_paper | original |
|---|---|---|
| H5 dataset | `/traces/FPGA_RSA_noDelay_for_paper` | `/traces/FPGA_RSA_noDelay_original` |
| H5 trace shape | `(3259392, 1)` | `(2613120, 1)` |
| 当前建模 | 连续 trace，paper_sliding 分割 | 连续 trace，paper_sliding 分割 |
| 是否强制 1536 段 | 否 | 否 |
| 分割输出 | 1537 段 | 1538 段 |
| 参考序列 | post-hoc 从 `/metadata/D` 生成 1536 S/M | post-hoc 从 `/metadata/D` 生成 1536 S/M |
| 评价可比性 | 数量不一致，不可 paper-comparable | 数量不一致，不可 paper-comparable |

## 12. 结论判定

for_paper 当前最符合：

`E. for_paper 的裁剪语义仍无法确定，因此只能报告无监督聚类结果，不能给出可信的完整密钥 accuracy。`

同时，由于当前 continuous 分割输出 1537 段而参考为 1536，第一失败阶段是“分割数量或起点语义不一致”。

original 当前最符合：

`B. 数据语义和评价存在错误，修复后分割仍然失败。`

original 从完整原始迹线检测出 1538 段，数量相对 1536 多 2，且 NMI 很低，完整密钥不一致。当前证据不能把约 50% bit accuracy 写成成功，也不能把它等同于 UMAP-HC 论文原始实验失败。

## 13. 可复跑命令

只复算已有 run：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml diagnose-existing '<RUN_DIR_1>' '<RUN_DIR_2>'
```

只运行分割与片段统一：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml features --source for_paper
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml features --source original
```

完整 seed=0 UMAP-HC：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml paper-exact --seed 0
```
# Superseded historical report

2026-07-25 update: this file is retained only as historical evidence. Its
for_paper reference-count handling predates the current provenance rule
(`original` post-hoc reference count 1536; `for_paper` post-hoc reference count
1534 after removing the first two operations) and predates the
label-isolated locked rerun protocol. Do not cite the tables below as current
formal results.

