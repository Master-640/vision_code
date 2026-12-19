# GlassID 身份识别与决策扩展报告

**2026-12-18｜AgeDB 人物隔离留出｜一次性探索读数，不改旧主结果**

**结论先行：三条路线已经做成可复现代码并跑完。A2（冻结 AdaFace IR-50）在主目标 $\alpha=0.05$ 通过预注册双门；A1（轨迹级多帧顺序证据）通过点门槛，但质量加权相对等权消融没有增量，质量加权归因失败；P1（参考人群 T-归一化 + Conformal Risk Control 阈值）是负结果，FAR 降低的同时 TAR 也显著下降，不构成同风险更优。**

## 1. 做了什么

本轮没有停在图上，也没有改旧申报任务树 16 项及旧数字。新增了共用协议模块、三条路线的实现与逐条评测、独立计数/风险界审计、两张主图，以及把“计划，未开跑”更新为实际判定和数值的任务树图。

| 节点 | 已落地工作 | 预注册主判定 | 科学解释 |
|---|---|---|---|
| P1 协议扩展 | 参考人群 T-归一化、身份级 CRC、原始/归一化 × 经验/CRC 四向对照、独立校验 | **未支持**（FP32、INT8 均 FAIL） | 更保守的 FAR–TAR 权衡，不是同风险更优 |
| A1 创新算法 | 4 查询帧离线轨迹、4 类质量特征、加权前缀、顺序停帧、B0/B2/B4 与等权消融 | **点门槛 GO；质量加权归因 FAIL** | 多帧/停帧有方向信号，主要收益不能归因于质量权重 |
| A2 创新算法 | 换冻结 AdaFace IR-50，全量重注册，重选阈值，Top-1、TAR/FAR、时延/体积 | **$\alpha=0.05$ 双门 PASS** | 本 AgeDB 划分上排序和主操作点改进；严格点反向、成本更高 |

依据：预注册 [prereg_identity_decision_extension_20261218.md](prereg_identity_decision_extension_20261218.md)，最终数值 [results.json](../../outputs/identity_decision_extension_20261218/results.json)、[summary.json](../../outputs/identity_decision_extension_20261218/summary.json)。所有新判定均按冻结口径执行，没有看测试结果后改阈值、权重或模型。

## 2. 口径、资产与边界

- 数据沿用 AgeDB v1：426 人各 6 张，校准 213 人（107 known / 106 unknown），测试 213 人（同数）；每 known 前 2 张建原型，后 4 张查询。所有查询分母为 428 known / 424 unknown 单帧，或 107 known / 106 unknown 轨迹。
- 旧 AgeDB 测试集在 B0–B3 已看过，因此本轮是**一次性预注册探索**，不是独立确认。旧 LFW 主表、AgeDB v1、旧脚本和旧结果均未修改。
- 不训练、不微调、不调用云 API；YuNet 与五点对齐不变。新外部资产只有 AdaFace IR-50 MS1MV2 ONNX，来自公开镜像 `globalnebula/adaface-ir50-ms1mv2-onnx` 固定 commit，实测 SHA-256 为 `a3c1b24e4271c98526d7b840c9d18e57ee281c6782675ace3e09e79dcedd98e8`，与预注册一致。它是第三方据论文导出的研究性权重，不冒称官方发布包，不进入生产默认路径。
- 预注册文件 SHA-256 为 `58e58ac5ccd8663b057200524d8dbf5c05ae5ec6d2fb0ec5a8af5bd76d72db29`；运行前冻结，最终结果元数据记录一致。
- 本轮 2,556 张查询/注册图重新过 v1 检测分支：2,536 张有效，20 张为原定的 direct-resize fallback；重算的 branch/bbox/detector score 逐图对回旧审计一致。时间、质量特征与嵌入明细见 [quality_features.csv](../../outputs/identity_decision_extension_20261218/quality_features.csv) 和 [results.json](../../outputs/identity_decision_extension_20261218/results.json)。

## 3. P1 协议扩展：归一化 + CRC 是更保守，不是更优

做法固定为：每个查询用校准集 107 个 known 原型的余弦分布做稳健中位数/MAD 归一化；身份级 CRC 用 $n=106$ 个校准 unknown 的有界损失，按

$$\hat\lambda=\inf\left\{\lambda:\frac{n}{n+1}\frac1n\sum_{i=1}^n L_i(\lambda)+\frac1{n+1}\le\alpha\right\}$$

选阈值。这里 $L_i(\lambda)$ 是该身份 4 张查询在阈值 $\lambda$ 下的平均误接受比例；它在身份可交换条件下控制**期望**查询级 FAR，不是固定测试集的高概率上界，更不消除跨库偏移。来源为 [Conformal Risk Control, ICLR 2024](https://arxiv.org/abs/2208.02814) 的式 (4) 与 Theorem 1。

### 3.1 主目标 $\alpha=0.05$

| 模型 | 方法 | 阈值 | 校准 TAR / FAR | 测试 TAR | 测试 FAR |
|---|---|---:|---|---:|---:|
| FP32 | Raw-Empirical | 0.285 | 86.92% / 4.95% | 368/428 = 85.98% | 38/424 = 8.96% |
| FP32 | T-Norm-Empirical | 4.05 | 85.51% / 4.72% | 359/428 = 83.88% | 29/424 = 6.84% |
| FP32 | Raw-CRC | 0.290 | 86.21% / 3.77% | 368/428 = 85.98% | 36/424 = 8.49% |
| FP32 | **T-Norm-CRC** | 4.15 | 84.58% / 4.01% | 355/428 = 82.94% | 25/424 = 5.90% |
| INT8 | Raw-Empirical | 0.2925 | 85.51% / 3.54% | 363/428 = 84.81% | 35/424 = 8.25% |
| INT8 | T-Norm-Empirical | 4.10 | 82.24% / 4.72% | 347/428 = 81.07% | 26/424 = 6.13% |
| INT8 | Raw-CRC | 0.2925 | 85.51% / 3.54% | 363/428 = 84.81% | 35/424 = 8.25% |
| INT8 | **T-Norm-CRC** | 4.30 | 80.61% / 4.01% | 341/428 = 79.67% | 19/424 = 4.48% |

说明：本轮 Raw-Empirical 在预注册的更细固定网格上重选。FP32 与旧 B0 逐项一致（阈值 0.285、TAR 85.98%、FAR 8.96%）；INT8 取到 0.2925，而旧 B0 网格取 0.290，因此新表 TAR 为 84.81%、旧报告为 85.05%，FAR 同为 8.25%。这是网格/并列取较大阈值的差异；旧读数保持原样，新协议的对照只与同一新网格上的 Raw-Empirical 比。

归一化没有改变任何一个查询的 top-1 排序，闭环 Top-1 与原始余弦相同（FP32 402/428 = 93.93%，INT8 392/428 = 91.59%），符合“不承诺提高 Top-1”的预期。它改变了共用阈值下的接受集合，但结果是两边都降：

- FP32 的 T-Norm-CRC 相对 Raw-Empirical：TAR 差 **−3.04 pp**，身份簇配对 bootstrap 95% CI $[-5.61,-0.93]$；FAR 差 **−3.07 pp**，CI $[-5.66,-0.71]$。
- INT8 同样：TAR 差 **−5.14 pp**，CI $[-7.94,-2.56]$；FAR 差 **−3.77 pp**，CI $[-6.37,-1.18]$。
- 因此预注册门槛（FAR 不升且 TAR 不降）在两种模型均 FAIL。只能说更保守；不能把“FAR 降了”单抄成改进。

### 3.2 次目标 $\alpha=0.01$ 与 CRC 不等于实测保证

在 $\alpha=0.01$ 下，FP32 的 T-Norm-CRC 为 TAR 200/428 = **46.73%**、FAR 0/424 = 0%，而 Raw-Empirical 为 351/428 = 82.01%、FAR 12/424 = 2.83%；INT8 的 T-Norm-CRC 为 284/428 = 66.36%，Raw-Empirical 为 347/428 = 81.07%。更严格目标下归一化 CRC 的保守代价很大，不能作为“保 TAR 降 FAR”的卖点。

全部 CRC 点都满足其校准集上的有界损失公式：$\alpha=0.05$ 的期望风险界为 0.0444–0.0491，$\alpha=0.01$ 为 $1/107=0.009346$。但**测试实测 FAR 可以超过目标**：FP32 Raw-CRC 测试 FAR 8.49%、T-Norm-CRC 5.90%，都高于 5%；校准 expected-risk 证书不是“在这 424 张上一定 ≤5%”的保证。该结论与预注册的边界一致。

## 4. A1 创新算法：多帧/停帧过点门槛，质量加权本身没有赢

轨迹顺序是每身份已冻结哈希选出的 4 张查询（离线同人代理，不是视频）。质量权重固定为

$$w_i=d_i\sqrt{a_i}\exp\!\left(-\frac{\mathrm{yaw}_i^2}{2\cdot0.20^2}-\frac{\mathrm{roll}_i^2}{2\cdot0.20^2}\right)\log(1+c_i),$$

其中 $d_i$ 是 YuNet 检测分，$a_i$ 是检测框面积占实际输入面积比，$\mathrm{yaw}$ 是鼻尖偏离眼中点（以双眼距归一化），$\mathrm{roll}$ 是双眼连线滚转角，$c_i$ 是对齐灰度图的 Laplacian 方差。fallback 帧没有可靠姿态/清晰度，记 $w_i=0$ 不用作证据。每个前缀 $t=1,\dots,4$ 对已有有效帧做加权融合，使用 P1 的参考人群 T-归一化最高分 $z_t$；超过校准阈值立即接受，否则继续，4 帧预算用完弃权。阈值用校准 unknown 轨迹是否曾误接受的二元损失做 CRC。

### 4.1 FP32 主读数（一身份一轨迹，Top-1 的分母是 107）

| 规则 | 闭环 Top-1（107 known） | $\alpha$ | TAR（107 known） | FAR（106 unknown） | 平均消耗帧 |
|---|---:|---:|---:|---:|---:|
| T-B0 首帧 | 100/107 = 93.46% | 0.05 | 86/107 = 80.37% | 9/106 = 8.49% | 1.00 |
| T-B2 前两帧等权 | 106/107 = 99.07% | 0.05 | 103/107 = 96.26% | 10/106 = 9.43% | 2.00 |
| T-B4-Equal 四帧等权 | 107/107 = 100% | 0.05 | 105/107 = 98.13% | 10/106 = 9.43% | 4.00 |
| A1-Equal 等权顺序停帧 | 107/107 = 100% | 0.05 | 104/107 = 97.20% | 3/106 = 2.83% | 2.648 |
| **A1 质量加权顺序停帧** | **106/107 = 99.07%** | **0.05** | **104/107 = 97.20%** | **3/106 = 2.83%** | **2.634** |

- **H1a 闭环 Top-1 不降：PASS。** A1 的 106/107 不低于旧单帧全查询 402/428 = 93.93%、T-B0 100/107 或 T-B2 106/107；但与 T-B2 打平、低于四帧等权 107/107。
- **H1b 点门槛：PASS。** 相对 T-B2，A1 的 TAR 点差 **+0.93 pp**，但身份簇配对 95% CI $[-1.87,+4.67]$ 含 0，不能称 TAR 稳健提高；FAR 点差 **−6.60 pp**，CI $[-11.32,-1.89]$，方向更稳。A1 平均用 2.634 帧，比 T-B2 的 2 帧多约 0.63 帧；代价不是零。
- **机制归因：FAIL。** 质量加权相对等权 A1 的 TAR/FAR 完全相同（97.20% / 2.83%），最终 Top-1 反而 106 对 107；A1 平均 2.634 帧，等权 2.648 帧。$\alpha=0.01$ 下加权 A1 为 TAR 99/107 = 92.52%、FAR 2/106 = 1.89%，等权为 96/107 = 89.72%、FAR 1/106 = 0.94%，加权 TAR 稍高但 FAR 更差，方向不一致。因此不能写“质量加权验证有效”；能保留的是**多帧融合与顺序停帧**的方向信号，不是权重公式的胜利。
- 四个预算等权的 T-B4-Equal Top-1 最高 107/107，但其 $\alpha=0.05$ 的 TAR 98.13% 更高同时 FAR 9.43% 也更高；A1 用更少帧/更低 FAR 换了一点 TAR，是操作点选择，不是全面支配。

### 4.2 INT8 次要与次目标

INT8 在 $\alpha=0.05$ 下 A1 为 TAR 104/107 = 97.20%、FAR 6/106 = 5.66%、平均 2.671 帧；T-B2 为 98/107 = 91.59%、FAR 7/106 = 6.60%。配对差 TAR **+5.61 pp**，CI $[+1.87,+10.28]$；FAR −0.94 pp，CI $[-3.77,+1.89]$。这同样过预注册点门槛，但等权顺序停帧 FAR 5/106 = 4.72%、TAR 同样 97.20%，比质量加权 FAR 更低；$\alpha=0.01$ 下加权 A1 TAR 94/107 = 87.85%，还低于等权的 96/107 = 89.72%。**质量权重归因在 INT8 也失败，且主模型结论为 FP32，不能拿 INT8 的 TAR 区间来救机制。**

FP32 在 $\alpha=0.01$ 下 A1 为 TAR 99/107 = 92.52%、FAR 2/106 = 1.89%；T-B2 为 96/107 = 89.72%、FAR 2/106 = 1.89%。点差 +2.80 pp，CI $[0,+6.54]$，只是边界信号。

## 5. A2 创新算法：AdaFace 在主目标双门通过，但严格点反向且更贵

换用冻结 AdaFace IR-50 MS1MV2，不训练、不微调；检测与五点对齐沿用 v1，所有 known 用 2 张图片重新算嵌入并建原型，4 张查询全部重算。阈值只用该编码器自己的校准分数、自己的参考人群做 T-归一化并用身份级 CRC 重选，不借旧模型阈值。AdaFace 出处：[CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.html)、[arXiv:2204.00964](https://arxiv.org/abs/2204.00964)。

### 5.1 排序第一门与同风险第二门

| 模型 | 闭环 Top-1（428 known 查询） | $\alpha=.05$ TAR | $\alpha=.05$ FAR | 嵌入中位时延 | 模型文件 |
|---|---:|---:|---:|---:|---:|
| MobileFaceNet FP32 | 402/428 = 93.93% | 355/428 = 82.94% | 25/424 = 5.90% | 3.82 ms | 13.0 MiB |
| MobileFaceNet INT8 | 392/428 = 91.59% | 341/428 = 79.67% | 19/424 = 4.48% | 16.73 ms | 3.5 MiB |
| **AdaFace IR-50 MS1MV2** | **415/428 = 96.96%** | **398/428 = 92.99%** | **16/424 = 3.77%** | **28.36 ms** | **166.3 MiB** |

- **H2a PASS。** 相对 FP32 多 13 个 net 正确，配对不一致为 AdaFace 独对 15 例、FP32 独对 2 例；单侧 exact McNemar $p=0.001175<0.05$。这是闭环 Top-1 排序读数，不是放行率。
- **H2b PASS（仅 $\alpha=0.05$ 点门槛）。** 同为参考人群 T-归一化 + CRC：TAR 相对 FP32 **+10.05 pp**，身份簇配对 95% CI $[+6.78,+13.79]$；FAR 点差 **−2.12 pp**，CI $[-4.95,+0.94]$ 含 0，因此只能说点估计更低，不能称显著降低。AdaFace 的 FAR 3.77% 仍有 Wilson 95% CI $[2.34,6.04]$%，不能写成“1% 达标”。
- **严格点反向。** $\alpha=0.01$ 的 T-Norm-CRC 下，AdaFace 为 TAR 130/428 = **30.37%**、FAR 0/424；FP32 为 TAR 200/428 = **46.73%**、FAR 0/424。Raw-CRC 下 AdaFace TAR 246/428 = 57.48%、FP32 298/428 = 69.63%。所以 AdaFace 并非在所有操作点支配基线，尤其在极小风险目标下被自身校准分数分布和保守阈值拖累。
- **成本更高。** 仅嵌入、CPU、batch=1、固定 200 张、5 轮轮转取“每轮中位的中位数”：FP32 3.82 ms，INT8 16.73 ms，AdaFace **28.36 ms**（FP32 的 7.43 倍，INT8 的 1.70 倍）；模型体积 **166.3 MiB**（FP32 的 12.81 倍，INT8 的 47.44 倍）。这不含检测、对齐、通信，不是端到端时延/显存。
- 时延原始五轮中位数分别为 FP32 $[89.61,3.74,4.00,3.73,3.82]$、INT8 $[16.73,16.82,16.00,15.73,148.83]$、AdaFace $[28.36,26.97,27.80,28.86,29.10]$ ms；可见共享主机偶发整轮停顿，合并均值/P95 为 FP32 22.63/106.19、INT8 44.89/181.18、AdaFace 40.06/57.86 ms。结论只取稳定轮中位，不把被主机拖慢的均值当模型真实算力。五轮与原始数均保存在 [results.json](../../outputs/identity_decision_extension_20261218/results.json)。

## 6. 判定汇总与下一步

| 节点 | 预注册判定 | 能写的话 | 不能写的话 |
|---|---|---|---|
| P1 协议扩展 | 两种模型均 FAIL | 已实现归一化/CRC，FAR 变低但 TAR 同降，是保守操作点 | “有限样本保证解决了 FAR 漂移”“同风险更优” |
| A1 创新算法 | FP32 点门槛 GO、质量加权归因 FAIL；INT8 点门槛 GO、归因 FAIL | 多帧融合/顺序停帧有方向信号；等权也拿到同向结果 | “质量加权本身已被验证”“显著胜固定两帧 TAR” |
| A2 创新算法 | $\alpha=.05$ H2a/H2b 均 PASS；$\alpha=.01$ 反向、成本更高 | 本 AgeDB 划分上换冻结表征提高排序与主目标操作点 | “全面优于基线”“跨龄/跨库/产品级达标”“可默认部署” |

**保留的下一步判断：** P1 这一版不升级；A1 若继续，应把贡献重写为“多帧顺序证据/停帧”，只在新人物或真实连续轨迹上另开预注册确认，不再用同 AgeDB 调权重；A2 是本轮唯一通过主目标双门的候选，但需新未见人物/外部数据确认，且 $\alpha=.01$ 与成本必须一起报告。按预注册，A2 主筛已过，不再追加 QMagFace 刷模型。

## 7. 证据、复现与自查

- **主图**：[fig_identity_decision_extension_main.png](../../outputs/identity_decision_extension_20261218/fig_identity_decision_extension_main.png)（同目录有 PDF/SVG）；[成本图](../../outputs/identity_decision_extension_20261218/fig_identity_decision_extension_cost.png)；[更新后的任务树图](../../figures/identity_decision_tree_executed_20261218.png)（PDF/SVG 同目录）。
- **原始结果**：[results.json](../../outputs/identity_decision_extension_20261218/results.json)、[summary.json](../../outputs/identity_decision_extension_20261218/summary.json)、[per_query_protocol_fp32_int8_adaface.csv](../../outputs/identity_decision_extension_20261218/per_query_protocol_fp32_int8_adaface.csv)、[per_identity_trajectory.csv](../../outputs/identity_decision_extension_20261218/per_identity_trajectory.csv)、[quality_features.csv](../../outputs/identity_decision_extension_20261218/quality_features.csv)。
- **独立审计**：[audit.json](../../outputs/identity_decision_extension_20261218/audit.json) 的 126 项计数/公式检查全部通过（126/126），包括每个点的 TAR/FAR 重算、CRC 界重算、Top-1 重算、预算帧数、McNemar 计数；FP32 Raw-Empirical $\alpha=.05$ 复现旧 B0 的阈值 0.285、TAR 85.98%、FAR 8.96%。测试日志 [identity_decision_extension_unittest.log](../../outputs/verification/identity_decision_extension_unittest.log)：22 个测试全部通过（新增 8 个协议/轨迹测试，旧 14 个未改）。
- **复现命令**（仓库根目录）：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\identity_decision_extension.py
.venv\Scripts\python.exe -X utf8 scripts\audit_identity_decision_extension.py
.venv\Scripts\python.exe -X utf8 scripts\plot_identity_decision_extension.py
.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
python -X utf8 figures\build_identity_decision_executed_spec.py
python -X utf8 figures\render_identity_decision_executed.py
```

- **实现**：[protocol_extension.py](../../src/face_demo/protocol_extension.py) 的 T-归一化、CRC、质量权重与融合；[identity_decision_extension.py](../../src/scripts/identity_decision_extension.py) 的数据/评测编排；[audit_identity_decision_extension.py](../../src/scripts/audit_identity_decision_extension.py)；[plot_identity_decision_extension.py](../../src/scripts/plot_identity_decision_extension.py)。原树上半区与扩展前版像素级一致，未改原节点/状态/计数。
- **问题与负结果均已保留**：P1 是预注册负结果；A1 点 GO 不是质量加权成功；A2 在 $\alpha=.01$ 反向、FAR 区间含 0、体积/时延更高。AdaFace 权重是公开镜像转换，出处/许可仍需在后续正式使用前向权重来源方复核（本轮只作研究筛选）。

### 依据与置信度

| 结论 | 依据 | 置信度 |
|---|---|---|
| 本轮数值、门槛、计数和负结果 | [results.json](../../outputs/identity_decision_extension_20261218/results.json)、逐查询/逐身份 CSV、[audit.json](../../outputs/identity_decision_extension_20261218/audit.json) 的本地复算 | 高（a） |
| CRC 公式、期望风险含义与交换性假设 | [Conformal Risk Control](https://arxiv.org/abs/2208.02814) 式 (4)/Theorem 1 | 高（b，仅限定理条件） |
| 有限样本保证能覆盖本 AgeDB 跨分布推广 | 无；测试集已旧用、同源数据表、权重训练集可能与 AgeDB 人物未知重叠 | 低（不宣称） |
| A1 的多帧/停帧方向收益可推广到连续视频 | 本轮只有离线同人帧组，且 FP32 TAR CI 含 0、等权同向 | 低（仅探索信号） |
| A2 在 AgeDB 的 $\alpha=.05$ 双门改进 | 415/428 对 402/428、McNemar $p=.00117$，同底座 TAR CI 全正 | 高（本轮 a）；对外部/跨龄泛化为中低（仅探索） |
