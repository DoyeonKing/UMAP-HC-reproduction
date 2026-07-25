# UMAP-HC 公开材料与可复现性审计

审计日期：2026-07-23  
审计对象：论文 *A UMAP-based Clustering Side-Channel Analysis on Public-Key Cryptosystems*、`3-FPGA_noDelay_RSA.h5`、`readH5.py`、`readH5.m` 与本地 SPA-GPT 数据仓库。  
项目性质：**基于论文描述的重新实现**，不是官方 UMAP-HC 源码。  
当前阶段结论：在实现和实验完成前，不宣称完整复现论文。

## 1. 隔离与证据边界

- 独立项目根目录：`D:\Desktop\资料准备\04_院校信息类\UMAP-HC-reproduction`
- 原始材料根目录（只读）：`D:\Desktop\资料准备\04_院校信息类\02_北邮网安-孙绍飞`
- H5 只通过绝对路径读取；未复制、移动或修改。
- 本文结论按以下证据类别标记：
  - **[论文]**：英文论文明确说明。
  - **[仓库]**：本地仓库 README、Git 元数据或读取脚本明确提供。
  - **[数据]**：对 H5 的只读枚举与统计。
  - **[重实现]**：论文给出方法，但官方实现未公开，本项目需要重新实现。
  - **[工程假设]**：论文未给出、为了让程序运行必须明确选择的细节。
  - **[未知]**：当前材料无法确认。

### 1.1 文件完整性

| 文件 | 大小（字节） | SHA-256 |
|---|---:|---|
| 英文论文 PDF | 10,543,970 | `0D8A07060BCFE5FCDD342D4F16277AB0D2FA77D58906877EB1DEE8EEF4A0EBC9` |
| 双语论文 PDF | 11,829,845 | `46DFDF0993FCA10D47895DA7393F4C06CC1CD4F6EFDA34C24D9530CAD8AF9CD3` |
| `3-FPGA_noDelay_RSA.h5` | 46,992,768 | `C9F06E95E4B4EB38A26861F7BAD6893AE7DA0193074EAE23DA2DAA32A2B0DA54` |
| `readH5.py` | 968 | `B2D61F6913CE546275E3895B0DEA806F526F816130B911D840774E26ED4A2812` |
| `readH5.m` | 1,436 | `3D335E7F233E9FD3A1B34ADEAD3FEF332CE1893C6295A6EE06F56DD4B04A9699` |

英文论文共 14 个 PDF 页面对象，正文与参考文献主体至第 13 页。PDF 元数据给出 DOI `10.1109/TCAD.2025.3604641`，且页面页眉仍显示占位卷期信息；引用时应以 DOI 和论文题名为准。

## 2. 论文方法审计

### 2.1 完整攻击链

论文给出的 UMAP-HC 链路为：

1. **[论文，第 5 页，图 3]** 从设备执行一次公钥算法解密，采集一条完整功耗轨迹。
2. **[论文，第 5 页，III-A]** 滑动分割：滑动平均降噪与峰值检测完成粗分割；以粗峰位置为中心，用滑窗梯度完成精细分割。
3. **[论文，第 5–6 页，式 (11)–(15)]** 分别搜索操作起点、前一操作终点，再用二者中点作为相邻操作的最终分割点。
4. **[论文，第 6 页，III-A]** 片段长度统一为最大片段长度；短片段不是补零，而是继续追加下一密码操作的局部轨迹。
5. **[论文，第 6 页，III-B，算法 2]** 每个密码操作片段作为一个高维样本，使用欧氏距离构造 k-NN 图并用 UMAP 降维。
6. **[论文，第 7 页，III-C]** 对低维特征点进行凝聚层次聚类，公钥算法中两类操作对应两个簇。
7. **[论文，第 7 页，III-C]** 论文按频数解释簇：较少的簇映射为模乘/点加，较多的簇映射为模平方/倍点。
8. **[论文，第 7 页]** 根据恢复的操作序列解释 RSA 私钥指数或 ECC 私钥标量。

### 2.2 参数与实现细节覆盖

| 项目 | 论文明确内容 | 当前缺口 |
|---|---|---|
| 输入 | 一条包含完整密钥操作序列的功耗轨迹 | 当前 H5 的 FPGA 场景不在论文表 I 中 |
| 预处理 | 粗分割前滑动平均 | 论文未给滑动平均窗口；SPA-GPT README 另称 `for_paper` 使用递归低通 `w=10` |
| 粗分割 | 峰间距、最小峰高、局部极大值 | 未给各数据集峰间距、阈值、窗口或边界规则 |
| 精细分割 | 式 (11)–(15)；`L/R` 通常为操作长度一半；`w` 通常为模糊边界采样点数的 3/4 | 仅 CRT-RSA 给出 `R=150,L=300`；当前 FPGA 数据无具体参数 |
| 片段长度 | 延长到最大长度，短片段追加下一操作局部轨迹 | 首尾片段和越界时如何处理未说明 |
| UMAP 输入 | `n_segments × M_samples` | 当前数据需要先获得可靠边界 |
| UMAP 距离 | 欧氏距离 | `min_dist`、初始化细节、负采样等未给，默认值是否使用未知 |
| UMAP 参数 | ECC-dummy：3 维、20 邻居；RSA：2 维、200 邻居；CRT-RSA：2 维、18 邻居 | RSA 随机种子、epochs、`min_dist` 未给；当前 FPGA 是否沿用 200 邻居未知 |
| 层次聚类 | 凝聚式；ECC-dummy 明确 average linkage + Euclidean；目标簇数 2 | RSA/CRT-RSA 是否同样使用 average linkage 未逐场景明确；距离阈值未给 |
| 簇语义 | 少数簇映射为乘/加，多数簇映射为平方/倍点 | 该规则依赖实现形式和密钥比特分布，不能对任意算法盲用 |
| 私钥恢复 | 从操作序列恢复 RSA 指数/ECC 标量 | 未给可执行伪代码、首位/末位处理、异常片段处理 |
| 指标 | 操作分类准确率与 NMI；NMI 式 (16) | 标签文件与逐样本真值未公开在当前材料中 |
| 随机性 | 未报告随机种子或多种子稳定性 | 严格复现论文单次 UMAP 数字不可保证 |
| 环境 | i7-8550U，1.80 GHz，4 核 8 线程；全部数据集低于 13 秒 | Python/MATLAB、库版本、OS、线程设置均未给 |

### 2.3 论文结果基准

论文表 I 的 RSA 是 **1024-bit、1561 个操作、smart card、co-design**。论文报告：

- **[论文，第 10 页，图 12]** RSA UMAP 使用 `n_neighbors=200`、`n_components=2`，UMAP-HC 对 1561 段的分类准确率约 99.8%（正文另写 99.81%，表 IV 写 99.8%）。
- **[论文，第 11 页，表 III]** RSA 的 UMAP-HC NMI 为 0.9805。
- **[论文，第 12 页，表 IV]** RSA 基线与消融准确率从 22.17% 到 99.8% 不等。
- **[论文，第 13 页，表 V]** RSA 运行时间 12.70 秒，但未说明是否包含读取和分割。

这些数字不能直接与当前 FPGA 数据比较，因为设备、实现、轨迹、操作数和预处理来源均不同。

## 3. H5 只读审计

完整机器可读清单：`artifacts/audit/h5_inventory.json`。

### 3.1 对象、形状、类型和数值范围

H5 文件和所有对象均无属性。

| 路径 | kind | shape | dtype | 范围/内容 | NaN/Inf |
|---|---|---:|---|---|---|
| `/metadata` | group | — | — | — | — |
| `/metadata/D` | dataset | `(128,)` | int32 | 全部为 240，即 128 字节 `0xF0` | 不适用 |
| `/metadata/E` | dataset | `()` | int32 | 65537 | 不适用 |
| `/metadata/N` | dataset | `(128,)` | int32 | 0–253，128 字节模数 | 不适用 |
| `/metadata/R` | dataset | `()` | object/string | `b'2e1024'`，语义未由 README 解释 | 不适用 |
| `/metadata/ciphertext` | dataset | `(128,)` | int32 | 0–250，128 字节密文 | 不适用 |
| `/metadata/sampleRate(Mps)` | dataset | `()` | int32 | 12 | 不适用 |
| `/traces` | group | — | — | — | — |
| `/traces/FPGA_RSA_noDelay_for_paper` | dataset | `(3,259,392, 1)` | float64 | min -53.1906，max 48.9974，mean -7.25536，std 21.97596 | 0/0 |
| `/traces/FPGA_RSA_noDelay_original` | dataset | `(2,613,120, 1)` | float64 | min -422.1518，max 60.3008，mean -8.36530，std 81.25184 | 0/0 |

### 3.2 原始轨迹与 `for_paper` 的关系

2026-07-25 update: the discussion below is retained as a historical audit note
only. The current locked protocol uses SPA-GPT README plus bug-fix commit
`f20744784be8a903cb185cade0bf35bd6b572e6b` as the trace-count provenance:
`original` has a post-hoc reference count of 1536 operations, and `for_paper`
has a post-hoc reference count of 1534 after removing the first two operations.
These counts are not passed to segmentation, UMAP, HC, S/M mapping, or parameter
selection.

- **[仓库]** README 声明 `FPGA_noDelay_RSA` 的 `for_paper` 轨迹使用递归低通参数 10；原有 1536 个操作，截去前两个后应为 1534 个。
- **[数据]** 原始轨迹长度 2,613,120，`for_paper` 长度 3,259,392，后者反而更长；因此它不是原始数组的简单截断或等长滤波结果。
- **[数据]** `3,259,392 = 1536 × 2122` is only a divisibility fact. It is not
  evidence that the H5 stores an operation matrix or that fixed-block reshape is
  valid.
- **[未知]** 从 `original` 到 `for_paper` 的完整变换顺序、重采样比例、截取索引和代码未公开。两者无法从现有材料严格重建。

### 3.3 标签和元数据覆盖

| 项目 | 是否存在 | 说明 |
|---|---|---|
| 分割边界标签 | 否 | 没有起点、终点或峰位置数据集 |
| 每段操作类型标签 | 否 | 没有 square/multiply 标签数组 |
| 私钥 | 是 | `/metadata/D` 是 1024-bit 字节序列；**核心无监督流程禁止读取，只允许最终评价** |
| 公钥和模数 | 是 | `/metadata/E`、`/metadata/N` |
| 密文 | 是 | `/metadata/ciphertext` |
| 采样率 | 部分 | 标为 12 Mps，但仓库表格写 25 M/s，二者冲突且无单位属性 |
| 设备/硬件信息 | H5 中否 | 仅 README 称 SAKURA-G、hardware |
| 论文全部实验元数据 | 否 | 无 UMAP、分割、聚类、随机种子、标签、软件版本 |

## 4. 读取脚本审计

### 4.1 `readH5.py`

完成的功能：

- 在当前工作目录枚举扩展名为 `.h5` 的文件；
- 让用户按序号选择文件；
- 递归打印所有 dataset 名称；
- 将名称中含 `for_paper` 的 dataset 全量读入 NumPy 并逐个绘图。

没有完成的功能：

- 不打印 group、shape、dtype、属性、范围、NaN/Inf；
- 不验证数据或路径，不支持配置和非交互运行；
- 不实现预处理、粗/细分割、UMAP、层次聚类、评价或密钥恢复；
- 不保存图片、日志或结果；
- 会把完整 dataset 一次性读入内存；
- H5 文件列表为空、输入非法或执行目录不正确时没有友好错误处理。

### 4.2 `readH5.m`

功能边界与 Python 示例基本相同：枚举 H5、遍历 group/dataset、绘制 `for_paper` 数据。它同样不是 UMAP-HC 实现，也没有参数、标签、评价、日志或批处理入口。

## 5. 公开仓库审计

- 本地 Git 仓库当前提交：`ea1ab98c9b49e276653bc0d8656c01c9932af1ec`。
- 本地远程地址是 `https://github.com/DoyeonKing/SPA-GPT-reproduction.git`，与任务文字给出的 `https://github.com/pilipili520/SPA-GPT` 不同；本地仓库看起来是数据复现/整理副本，不应冒充 UMAP-HC 官方仓库。
- 仓库受版本控制的工作内容仅包括 README、LICENSE、两个读取示例；H5 被 `.gitignore` 忽略。
- 未发现：完整 UMAP-HC 实现、粗/细分割代码、UMAP/HC 代码、逐段标签、实验配置、论文实验入口、随机种子或环境锁文件。
- SPA-GPT 的强化学习分割方法与本文 UMAP-HC 的滑动分割不是同一方法，本项目不会混用名称或声称其为论文实现。

## 6. 可复现边界

### 6.1 可以严格复现的内容

- 原始 H5 的对象结构、数据类型、形状、基础统计与元数据读取。
- 对当前两条轨迹进行确定性的只读可视化和完整性检查。
- 论文给出的数学式 (11)–(15)、UMAP 算法框架和 NMI 定义，可在明确工程假设后实现并单元测试。
- 在固定配置、固定随机种子和当前数据上重跑本项目自身的结果。

### 6.2 只能根据论文重新实现的内容

- 滑动平均 + 峰值粗分割。
- 式 (11)–(15) 的滑窗梯度精细分割。
- “短片段追加下一操作局部轨迹”的长度对齐。
- UMAP 降维、average/other linkage 的凝聚层次聚类。
- 少数簇/多数簇的操作语义解释和基于 `/metadata/D` 的离线最终评价。
- PCA、t-SNE、K-Means、K-Medoids（若额外依赖可用）与分割基线。

### 6.3 当前无法严格复现的内容

- 论文表 I 中任意完整场景：当前只有一个未列入论文表 I 的 FPGA no-delay RSA 数据集。
- 论文 RSA 1561 段、NMI 0.9805、准确率 99.8%/99.81% 和 12.70 秒的同数据同设置复现。
- 论文六个数据集的表 II–V、图 6–14 和平均/最高准确率。
- 论文的精确分割参考点、逐样本操作标签、随机种子和完整环境。
- 官方 UMAP-HC 源码复跑，因为当前材料未提供源码。

### 6.4 具体缺失项

1. UMAP-HC 官方完整源码及版本。
2. 当前 FPGA 数据的滑动平均窗口、峰高阈值、峰间距、`L/R/w`。
3. 操作边界和操作类型标签。
4. `original → for_paper` 的完整处理代码与索引。
5. UMAP 的 `min_dist`、随机种子、epochs 和实现版本。
6. RSA 场景的精确 HC linkage、metric、切树方式。
7. 操作序列转私钥比特的首尾规则和异常片段策略。
8. 论文表中标签统计范围与多次实验原始结果。
9. Python/MATLAB 与依赖版本。
10. README 关于采样率、操作数和 H5 数值之间矛盾的解释。

## 7. 当前 RSA 无随机延迟数据最多支持什么

当前数据最多支持以下**方法重实现/部分验证**：

- 对一条 SAKURA-G FPGA no-delay RSA 轨迹进行只读可视化、粗/细分割诊断；
- 在不读取 `D` 的前提下生成候选密码操作片段并运行 UMAP + HC；
- 用内部聚类指标、多随机种子一致性和片段长度分布评价无标签结果；
- 在整个无监督流程冻结后，使用 `D` 推导的 square/multiply 序列做一次独立最终评价，并明确这是当前 FPGA 数据上的验证，不是论文 smart-card RSA 结果；
- 比较传统分割/PCA/K-Means 与滑动分割/UMAP/HC 的趋势。

它不能支持：论文其他五个场景、随机延迟或 dummy 对策结论、CRT-RSA 模糊边界结论、论文 RSA 1561 段的数值复现、以及在缺少可靠分割标签时声称完整密钥已严格恢复。

## 8. 审计结论

公开材料足以进行**基于论文描述的可运行重新实现**，并在当前 FPGA no-delay RSA 数据上进行受限验证；不足以支持论文数字的严格复现。后续实现必须把所有未公开参数写入配置和实验日志，核心聚类不得读取真实密钥/标签，参数选择是否使用真值必须显式标注，并至少进行多随机种子稳定性实验。
