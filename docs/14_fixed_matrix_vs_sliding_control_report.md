# for_paper 滑动分割 vs 1536x2122 固定块对照诊断报告

生成时间：2026-07-24

## 1. 本次问题

本报告只回答一个问题：

> `for_paper` 用论文滑动分割得到 1537 段，而有人提出直接按 `1536x2122` reshape 后送入 UMAP-HC。首要问题究竟是滑动分割、固定 reshape 假设、UMAP-HC 聚类本身，还是 RSA 参考序列及评价对齐？

结论先行：`1536x2122` 固定块链路只能作为 `label-informed fixed-block diagnostic control`，不能称为官方分割或主实验结果。它的 UMAP-HC 聚类内部指标比滑动分割链更好，但 post-hoc NMI/ARI 仍低，bit accuracy 仍约 50%，且固定边界没有足够波形证据证明“每行一个真实操作”。因此当前证据支持 B、D、E，而不是“固定 reshape 已证明论文滑动分割错了”。

## 2. 已核验的数据事实

H5 文件：

`D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞\SPA-GPT-reproduction\data\3-FPGA_noDelay_RSA.h5`

H5 内容：

| 对象 | shape | dtype | attrs |
|---|---:|---|---|
| `/traces/FPGA_RSA_noDelay_for_paper` | `(3259392, 1)` | `float64` | `{}` |
| `/traces/FPGA_RSA_noDelay_original` | `(2613120, 1)` | `float64` | `{}` |
| `/metadata/D` | `(128,)` | `int32` | `{}` |

`for_paper` 原生不是 `(1536, 2122)`；它在 H5 里是 `(3259392, 1)` 的列向量，当前代码读取后展平为一维连续向量。

数学上成立：

`3259392 = 1536 * 2122`

但目前证据等级只能归为：

| 解释 | 是否被证明 | 证据 |
|---|---|---|
| A. H5 原生就是 `1536x2122` 操作矩阵 | 否 | H5 shape 是 `(3259392, 1)` |
| B. 官方明确说明该连续向量由 1536 个等长操作顺序拼接且 offset=0 | 否 | README 没有给出“每操作 2122 点、offset=0”的说明 |
| C. 总长度在数学上可以被 1536 整除 | 是 | `3259392 / 1536 = 2122` |

SPA-GPT README 位置：

`D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞\SPA-GPT-reproduction\README.md`

相关行：

- 第 46 行：`*_for_paper` 是 paper 使用 trace，`*_original` 是示波器采集原始 trace。
- 第 80 行：表格说明的是 `*_for_paper` 数据处理。
- 第 95 行：`FPGA_noDelay_RSA` 写着 `Originally 1536 operations, now 1534, truncated the first two`，预处理为 `low-pass filtered at 10`。

这个 README 反而带来一个冲突：文字说 `now 1534`，但当前 H5 的 `for_paper` 长度恰好是 `1536*2122`。因此不能把 `1536x2122` 直接升格为官方操作矩阵。

`readH5.py` 和 `readH5.m` 只做 H5 dataset 枚举和 `for_paper` 绘图，不证明固定行长、操作数量或 offset=0。

## 3. RSA 参考序列重新核实

`/metadata/D`：

- shape：`(128,)`
- H5 dtype：`int32`
- 值：全部为 `240 = 0xF0`
- 如果按 README 对 metadata 的说明理解，每个元素是一个 byte。

候选 RSA 语义：

| 候选 | bit 顺序/长度处理 | bit length | popcount | 操作公式 | 操作数 | 备注 |
|---|---|---:|---:|---|---:|---|
| 当前项目采用 | byte 列表顺序，byte 内 big-endian，保留全部 1024 bit | 1024 | 512 | 每 bit: S；bit=1 再 M | 1536 | 得到 `11110000` 重复 |
| MSB 初始化兼容模型 | big-endian，但最高位用于初始化并跳过 | 1023 processed bits | 511 processed ones | `(bit_length-1) S + (popcount-1) M` | 1534 | 与 README “truncated first two”形式上相容 |
| little-endian byte 内全保留 | byte 内 little-endian，保留 1024 bit | 1024 | 512 | 每 bit: S；bit=1 再 M | 1536 | 模式变为 `00001111` 重复 |
| little-endian 且去前导 0 | byte 内 little-endian，再去前导 0 | 1020 | 512 | 全 bit 处理 | 1532 | 缺少本数据生成代码支持 |
| little-endian 去前导 0 且 MSB 初始化 | 同上，再跳过最高位 | 1019 processed bits | 511 processed ones | `(bit_length-1) S + (popcount-1) M` | 1530 | 缺少本数据生成代码支持 |

当前项目没有找到 RSA 生成代码能唯一证明实现语义。因此本轮评价采用“big-endian 全 bit 处理”作为当前项目假设，同时把 fixed-block 评价标记为 `reference_semantics_confirmed=false`，即便数量相同也不输出正式 paper-comparable accuracy。

## 4. “分割结果要和 RSA 序列对上”是什么意思

这句话不是说要拿 `/metadata/D` 训练 UMAP-HC，也不是说分割时可以读 D。

正确流程是：

`算法运行：连续迹线 -> 无监督分割或固定块假设 -> UMAP -> HC`

`事后评价：聚类得到的操作序列 -> 与 D 推导出的 S/M 参考序列按时间索引比较`

含义：

1. UMAP-HC 运行前不需要、也不允许真实 RSA 标签参与训练。
2. 滑动分割不能读取 `D` 来调峰数、边界、阈值或 offset。
3. 逐操作 accuracy 比较的是“第 i 个预测片段”和“真实时间上的第 i 个 RSA 操作”是否同类。
4. 如果中间多检或漏检一个片段，第 i 个预测操作后面会整体错位，普通 prefix accuracy 会变成混合了分类错误和索引错位的诊断值。
5. 分割数量相同也不足以证明索引对齐；起点、边界和操作顺序仍可能错。
6. 总长度可以 reshape 也不足以证明每行是真实操作；它只说明算术可分块。

## 5. 链路A：论文滑动分割链

复用最新完整 seed=0 run：

`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-212013-792626_paper_sliding_umap_hierarchical_s0`

链路：

`for_paper 连续迹线 -> paper_sliding -> paper_append_next -> UMAP -> average-linkage HC`

关键参数：

- UMAP：`n_neighbors=200, n_components=2, metric=euclidean, random_state=0`
- HC：`n_clusters=2, linkage=average, metric=euclidean`
- segment standardization：`none`

结果：

- trace shape：`(3259392,)`
- rough/candidate peaks：`1537`
- boundary count：`1538`
- segment count：`1537`
- X.shape：`(1537, 2430)`
- raw segment length min/median/max：`836 / 1592 / 2430`
- cluster sizes：`[1307, 230]`
- silhouette：`0.490980`
- predicted/reference/count_delta：`1537 / 1536 / +1`
- `index_alignment_valid=false`
- `paper_comparable=false`

## 6. 链路B：1536x2122固定块诊断链

新增命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m umaphc.cli --config configs/fpga_no_delay_rsa.yaml fixed-block-control --operation-count 1536 --row-length 2122 --seed 0 --sliding-run 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-212013-792626_paper_sliding_umap_hierarchical_s0'
```

输出 run：

`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0`

链路：

`for_paper 连续向量 -> offset=0 fixed reshape(1536, 2122) -> UMAP -> average-linkage HC -> post-hoc evaluation`

该链路没有调用滑动分割；metadata 中已标记：

- `alignment=fixed_block_hypothesis`
- `label_informed_control=true`
- `uses_sliding_segmentation=false`
- `preserves_original_order=true`
- `reference_semantics_confirmed=false`

## 7. fixed-block 的纯波形证据

fixed-block 诊断不读取 RSA 标签，结果如下：

| 检查项 | 数值 | 解释 |
|---|---:|---|
| fixed boundary mean absdiff | 0.863757 | 每 2122 点边界处一阶差分均值 |
| internal offset median mean absdiff | 0.775022 | 行内普通 offset 的均值中位数 |
| internal offset max mean absdiff | 0.890743 | 行内存在比 fixed 边界更强的 offset |
| fixed boundary percentile among internal offsets | 0.822725 | 不是异常突出的唯一边界 |
| main peak position median | 977.0 | 行内主峰位置中位数 |
| main peak position IQR | 964.5 | 主峰位置分散很大 |
| main peak position std | 521.41 | 不支持稳定行内对齐 |
| fixed vs sliding nearest boundary median | 530.0 | 固定边界与滑动边界相差约四分之一个固定行长 |
| fixed vs sliding nearest boundary max | 811957 | fixed grid 覆盖了滑动链认为应丢弃的大尾部 |

进一步检查 cluster 行号：

- cluster 0：1153 行，覆盖全范围且包含最后尾部。
- cluster 1：383 行，主要是前约 1148 行中每隔约 3 行出现一次。

这说明 fixed-block 聚类很可能在分离固定网格相位/能量结构，而不是 S/M 操作。`2122` 固定行长与滑动链估计的典型操作间隔 `1592` 差异很大，`2122/1592 ≈ 4/3`，容易产生周期性相位分组。

保存的诊断图片：

- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0\fixed_block_overlay.png`
- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0\fixed_boundary_diagnostics.png`
- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0\fixed_vs_sliding_boundary_distance.png`
- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0\fixed_umap_embedding.png`
- `D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\results\runs\20260724-215323-202711_fixed_block_hypothesis_umap_hierarchical_s0\fixed_cluster_median_waveforms.png`

## 8. 两条链路对照表

| 项目 | 滑动分割链 | 1536x2122固定块链 |
|---|---:|---:|
| 输入形态 | `(3259392,)` continuous trace | `(3259392,)` continuous trace |
| 分段依据 | paper_sliding 粗峰+细边界 | offset=0, 1536x2122 fixed-block hypothesis |
| 是否使用操作数假设 | 否 | 是，1536 来自 RSA/README 候选语义 |
| segment count | 1537 | 1536 |
| feature shape | `(1537, 2430)` | `(1536, 2122)` |
| cluster sizes | `[1307, 230]` | `[1153, 383]` |
| cluster ratio | 5.6826 | 3.0104 |
| silhouette | 0.490980 | 0.628721 |
| frequency mapping accuracy | 0.540365 diagnostic | 0.667318 diagnostic |
| best permutation accuracy | 0.540365 diagnostic | 0.667318 diagnostic |
| NMI | 0.059532 | 0.033946 |
| ARI | -0.051105 | 0.086065 |
| predicted/reference/count_delta | 1537 / 1536 / +1 | 1536 / 1536 / 0 |
| index_alignment_valid | false | false |
| paper_comparable | false | false |
| strict bit accuracy | 0.494141 | 0.500977 |
| 完整密钥一致 | false | false |
| robust edit distance | 283 | 129 |
| robust ins/del/sub | 283 / 0 / 0 | 129 / 0 / 0 |

fixed-block 的 prefix diagnostic accuracy 较高，但 NMI 更低，完整密钥不一致，bit accuracy 仍接近随机。由于该链路使用了 1536 操作数假设，并且起点/边界未被官方证明，不能把 `0.667318` 当成正式 operation accuracy。

## 9. 新增/修改文件

| 文件 | 修改 |
|---|---|
| `src/umaphc/features.py` | 新增 `fixed_block_segments`，保持原始顺序并强校验长度 |
| `src/umaphc/plotting.py` | 新增 fixed-block overlay、边界诊断、边界距离、cluster median 波形图 |
| `src/umaphc/experiment.py` | 新增 `run_fixed_block_control` 和固定边界波形诊断 |
| `src/umaphc/cli.py` | 新增 `fixed-block-control` 命令 |
| `tests/test_core.py` | 新增 fixed-block reshape、长度校验、不调用滑动分割、不提前读 D、不可比评价测试 |
| `docs/14_fixed_matrix_vs_sliding_control_report.md` | 本报告 |

## 10. 测试

命令：

```powershell
& 'D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction\.venv\Scripts\python.exe' -m pytest
```

结果：

```text
32 passed
```

新增测试覆盖：

1. 固定块 reshape 保持原始 row-major 顺序。
2. 长度不等于 `count * row_length` 立即报错。
3. fixed-block 链不调用滑动分割。
4. fixed-block 在 post-hoc 前不读取私钥。
5. 数量相同但起点/语义不确定时，正式 accuracy 自动标记为不可比。
6. source/run config 评价不串用。

## 11. 最终 A-F 结论

选择：

`B. 固定块UMAP-HC效果较好，但没有证据证明2122点边界是真实操作边界，因此它只能作为诊断对照，不能替代主结果。`

证据：fixed-block silhouette 更高，prefix diagnostic accuracy 从 0.540365 到 0.667318，但 NMI 只有 0.033946，bit accuracy 只有 0.500977，且 `reference_semantics_confirmed=false`。

`D. 固定块边界本身不具备稳定的波形对齐证据，因此“1536x2122”只是数学整除，不能用它判断滑动分割成败。`

证据：H5 原生 shape 为 `(3259392,1)`，没有官方 `1536x2122` 操作矩阵说明；fixed boundary sharpness 不是唯一突出边界；主峰位置 IQR/STD 很大；fixed vs sliding boundary median distance 为 530 samples。

`E. 聚类可能有效，但RSA参考序列的位序、操作生成或裁剪起点尚未确定，因此当前accuracy不可信。`

证据：README 第 95 行写 `now 1534, truncated the first two`，但当前 H5 长度又满足 `1536*2122`；当前没有数据生成代码唯一证明全 bit 处理、MSB 跳过、裁剪起点或 bitorder。

不选择 A：fixed-block 没有可信每行一操作证据。

不选择 C：fixed-block 的无监督内部指标确实形成了较清晰簇，但这些簇不等价于 S/M。

不选择 F：评价索引错位是问题之一，但 fixed-block 对照显示即使 count_delta=0，起点/边界语义和 RSA 参考仍未确认，不能说主要只是评价错位。
# Superseded historical fixed-reshape diagnostic report

2026-07-25 update: this file is retained only as historical evidence. Fixed
`1536 × 2122` reshape routes are disabled in code and must not be cited as
main, control, or hypothesis results for the current task.

