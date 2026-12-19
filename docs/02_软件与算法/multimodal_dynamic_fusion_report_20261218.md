# 多模态动态加权融合报告：人脸 RGB + 声纹

**2026-12-18｜CREMA-D 探索性实验｜预注册主判据 NOT_SUPPORTED**

**结论先行：真实人脸–声纹双模态、预注册校准和留出评测已经做完，但按预注册判据不支持“动态质量加权优于固定权重或最佳单模态”。** 测试共同分析集的 2,358 个已知查询上，人脸、等权、固定权重、动态四种方法的强制 Top-1 和 $\alpha=0.01$ 阈值下 TAR 都是 100%；四种方法 FAR 分别为 9.16%、5.74%、5.74%、5.36%。动态相对等权和固定权重的 TAR 差都是 0，主判据 C2 失败。这是天花板效应，不能把 FAR 的 0.38 个百分点点差写成显著改进或达标。

## 1　数据、范围与边界

- 原计划优先用 MOBIO，但它的[官方页](https://www.idiap.ch/en/dataset/mobio/)及 [Zenodo 记录](https://zenodo.org/records/4269551)要求有永久职位的负责人签署 EULA；本轮没有绕过限制，改用公开的 [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)：91 名演员、7,442 段同源音视频，commit `1658cd342dff90010aa843eaeebd53610a08b1dc`。这是情绪表演语料，**不是**生物特征验证基准，也不是 MOBIO 的替代品。
- 本地从官方仓库的 `VideoFlash` 与 `AudioWAV` 取得全部 7,442 个配对片段，总载荷 2.840 GiB。逐片段读取中间帧；人脸在 7,441 段有效，1 段 `1076_MTI_SAD_XX` 未在中间帧检出人脸，按预注册记为无效，不补帧。声纹 7,442/7,442 有效。
- 第一版只覆盖**人脸 RGB 和声纹**两种真实物理信号，不含虹膜；CREMA-D 没有虹膜数据。原树的“虹膜纹理 / 声纹特征”不能写成全部完成。
- 人脸用现有 YuNet + 五点对齐 + 冻结 MobileFaceNet（512 维，SHA256 `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`）；声纹用冻结的 [WeSpeaker](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) `wespeaker_en_voxceleb_resnet34_LM.onnx`（256 维，SHA256 `ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b`），通过 `sherpa-onnx 2.0.4` CPU 推理。两路输出均 L2 归一化，权重不更新，不调用云 API、不使用 GPU。
- 预训练语料与 CREMA-D 是否有身份重叠未核实，不能排除。CREMA-D 的官方仓库是公开的，README 另请使用者填写使用登记表；本会话没有代为提交个人表单。

## 2　冻结划分与预注册

划分只看元数据：在 91 个 `ActorID` 上用 `numpy.random.default_rng(20261229)` 置换，种子是按性别/年龄较平衡预先选定的，然后确定 roles。校准与测试身份互斥；每个 known 身份按排序后的片段 basename 取下标 `0`、`floor(n/3)`、`floor(2n/3)` 三段作注册，其余全部作查询：

| 角色 | 身份数 | 女/男 | 注册片段 | 查询片段 |
|---|---:|---:|---:|---:|
| 校准已知 | 16 | 10/6 | 48 | 1,264 |
| 校准未知 | 16 | 8/8 | 0 | 1,311 |
| 测试已知 | 30 | 14/16 | 90 | 2,358 |
| 测试未知 | 29 | 11/18 | 0 | 2,371 |

数据划分清单 [split_manifest.json](../../outputs/multimodal_dynamic_fusion_20261218/split_manifest.json) 的 SHA256 是 `ed9257c2d41bafa0573c740967fd70b79310ddaeff1e27866c3d80f4ada6033a`。全部规则在提取任何分数前写入 [prereg_multimodal_dynamic_fusion_20261218.md](prereg_multimodal_dynamic_fusion_20261218.md)，其 SHA256 是 `27b29b42c8e6af855fd7728cdd0c76a05c05f3fb48f92469b174f413b39c75f7`。

**实现偏差必须一并报告。** 第一次运行把“查询 × 候选”的分数矩阵整体展平后做阈值校准，导致校准 FAR（约 12%–14%）与它自己的 CRC 上界（约 0.00996）矛盾。该次运行整体作废并保留在 [invalidated_run1_threshold_flatten](../../outputs/multimodal_dynamic_fusion_20261218/invalidated_run1_threshold_flatten/README.md)；修正为“每个未知查询先取融合最高分，再做 CRC”后，用同一批嵌入、同一划分和同一预注册重新校准并评测，详见 [偏差记录 01](multimodal_dynamic_fusion_addendum_01_20261218.md)。错误运行已经打印过测试汇总，因此修正后的数值只作**探索性诊断**，不是未触碰测试的独立确认；没有据此换阈值、换模型或换数据。

## 3　方法：分数校准 + 输入质量权重

每个 known 身份取三段注册片段嵌入的均值并归一化；测试查询与注册原型做余弦相似度，得到人脸和声纹各自的候选分数向量。两路分数分别用校准集非匹配对的均值和标准差做 z 标准化，所有对照共用同一套标准化。

质量由输入特征估计。人脸特征为检测分、$\sqrt{\text{框面积占比}}$、五点姿态衰减项 $\exp[-\tfrac12(|\mathrm{yaw}|/0.20)^2-\tfrac12(|\mathrm{roll}|/0.20)^2]$ 和对齐灰度图的 $\log(1+\text{Laplacian 方差})$；声纹为 $\log$ 时长、RMS dB、削波比例、短时能量活动比例和 95/10 分位动态范围。每个模态只在 `cal_known` 上拟合一个 L2 逻辑校准，预测“该模态单独强制 Top-1 是否正确”。无效模态的手工权重为 0。

对候选身份 $i$ 和查询 $x$，记查询质量为 $q_m(x)$、该身份注册片段平均质量为 $q_{m,i}^{\mathrm{enr}}$，则

$$a_{m,i}(x)=\min\{q_m(x),q_{m,i}^{\mathrm{enr}}\},\qquad
F_i^{\mathrm{dyn}}(x)=\sum_{m\in\{\mathrm{face},\mathrm{voice}\}}a_{m,i}(x)z_{m,i}(x).$$

归一化人脸权重 $w_{\mathrm{face},i}=a_{\mathrm{face},i}/(a_{\mathrm{face},i}+a_{\mathrm{voice},i})$ 只用于解释。五个对照为：人脸单模态、声纹单模态、等权、校准集选出的固定权重、动态质量加权。固定权重 $w\in\{0,0.05,\dots,1\}$ 只有校准集能选；本轮选到 $w=0.50$，因此**固定权重与等权完全相同**。

所有方法的阈值只用 1,311 条校准未知查询、按预注册的查询级 CRC 选择，目标 $\alpha=0.01$；五个阈值各自对应校准风险上界 0.0099085。校准集实测 FAR 都是 0.915%，人脸/等权/固定/动态的校准 TAR 都是 100%，声纹单模态校准 TAR 为 57.36%。测试不参与阈值或权重选择，接受条件为该方法融合最高分 $\max_i F_i(x)\ge\tau$。检验的闭环 Top-1、TAR、FAR 与簇 bootstrap 都在 [结果 JSON](../../outputs/multimodal_dynamic_fusion_20261218/results.json) 和 [冻结参数](../../outputs/multimodal_dynamic_fusion_20261218/frozen_parameters.json) 中。

## 4　主结果：Top-1/TAR 饱和，主判据未过

| 方法 | 冻结阈值 | 闭环 Top-1 | $\alpha=.01$ TAR | $\alpha=.01$ FAR | 说明 |
|---|---:|---:|---:|---:|---|
| 人脸单模态 | 3.255 | 2,358/2,358 = 100% | 2,358/2,358 = 100% | 217/2,370 = 9.16% | 最佳单模态；校准上选中的 baseline |
| 声纹单模态 | 3.507 | 2,094/2,358 = 88.80% | 1,289/2,358 = 54.66% | 60/2,370 = 2.53% | 单独较弱；阈值更高 |
| 等权融合 | 2.550 | 2,358/2,358 = 100% | 2,358/2,358 = 100% | 136/2,370 = 5.74% | $w_f=.50$ |
| 固定权重 | 2.550 | 2,358/2,358 = 100% | 2,358/2,358 = 100% | 136/2,370 = 5.74% | 校准选 $w_f=.50$，与等权相同 |
| **动态质量加权** | **4.856** | **2,358/2,358 = 100%** | **2,358/2,358 = 100%** | **127/2,370 = 5.36%** | 预注册主方法 |

主分析集为 2,358 个 known / 2,370 个 unknown；声纹 0 缺失，人脸 1 条测试未知查询缺失；各方法都在相同主分析集上计算，没有因缺失另行换样本。表中阈值为每查询的融合最高分阈值，不是原始余弦阈值。

![多模态动态加权融合主结果](../../outputs/multimodal_dynamic_fusion_20261218/fig_multimodal_dynamic_fusion_main.png)

**预注册判定**

- **C1 闭环 Top-1 护栏：PASS。** 动态 100%，不低于最佳单模态、等权或固定权重的 100%。
- **C2 动态 TAR 优势：FAIL。** 动态相对固定权重和最佳单模态的配对 TAR 差都是 0，95% 身份簇 bootstrap 区间为 $[0,0]$；预注册要求两个区间下限都大于 0。TAR 已达到 100% 的上限，无法在同一测试集上显示动态的 TAR 优势。
- **C3 机制：加权有变化，但证据被限制在声纹侧。** 动态方法的归一化人脸权重中位数 0.526，P10–P90 为 0.515–0.552，标准差 0.0162，最小值/最大值 0.508/0.680。声纹质量校准对测试声纹单独 Top-1 正确性的 AUC 为 **0.669**；人脸在 1,264 条校准已知查询上全部正确，训练目标无两类，质量逻辑模型只剩常数截距，**人脸质量 AUC 无定义**。所以权重只随声纹质量轻微变化，不能写成“两模态质量都被验证有效”。
- **总判：`NOT_SUPPORTED`。** 这是预注册规则给出的负结果：本轮不支持动态质量加权优于固定权重或最佳单模态，不支持把 FAR 的点差写成显著改进。

虽然校准风险上界是 0.0099，测试实测 FAR 仍是 5.36%；这是“校准集 16 个未知身份 → 测试集 29 个未知身份”的分布转移，不能把 CRC 校准值当作测试保证。 $\alpha=0.05$ 的次目标同样是饱和的：动态 TAR 100%、FAR 17.43%；等权 TAR 100%、FAR 17.76%。没有另一侧的反向证据可救主判据。

## 5　诊断：问题不在排序，在饱和和阈值迁移

以下均为**事后描述，不是预注册确认判据**，数据见 [posthoc_analysis.json](../../outputs/multimodal_dynamic_fusion_20261218/posthoc_analysis.json)：

- 测试已知查询上，四种含人脸的方法（人脸、等权、固定、动态）最高分最低值分别都高于其未知查询最高值（动态为 8.385 对 6.810；人脸单模态 6.656 对 4.821），即如果允许用测试标签选阈值，它们都能达到 FAR=0、TAR=100%。这不是可部署阈值，只说明本测试集上的排序和校准集阈值没有对齐；声纹单模态不可分（0.556 对 4.440）。
- 事后 5,000 次身份簇 bootstrap：动态相对人脸单模态的 FAR 点差 −3.80 个百分点，95% CI $[-8.20,-0.30]$；但动态相对等权/固定权重的 FAR 点差仅 −0.38 个百分点，95% CI $[-1.27,+0.38]$。因此最多只能说“加入声纹后的多模态分数在本探索中可能降低相对人脸单模态的 FAR”，**不能**把增益归因于动态权重本身。动态与等权的 TAR 相同、FAR 区间含 0。
- 这个数据集上人脸单模态已把 30 个测试已知身份的强制 Top-1 做到 2,358/2,358，且几乎所有人脸/融合方法在低 FAR 区间 TAR 都是 100%。在有天花板且校准身份只有 16 个的情况下，本轮实验没有足够困难度或校准样本量区分“动态权重”与“把声纹加进来”。

因此这个结果既不能写成“多模态动态加权有效”，也不能写成“多模态无效”。准确的结论是：**数据、协议和代码链路已跑通；在这份预注册、这个划分上，主判据为 NOT_SUPPORTED，动态权重没有证明增量。**

## 6　复现、产物与测试

先按 CREMA-D 官方仓库将 `VideoFlash/` 和 `AudioWAV/` 的 7,442 对片段下载到 `data/crema_d_exploratory/payload/`，并下载上面的 WeSpeaker 权重到 `assets/models/`。核心命令：

```powershell
.venv/Scripts/python.exe -X utf8 src/scripts/multimodal_dynamic_fusion.py
.venv/Scripts/python.exe -X utf8 src/scripts/audit_multimodal_dynamic_fusion.py
.venv/Scripts/python.exe -X utf8 src/scripts/plot_multimodal_dynamic_fusion.py
.venv/Scripts/python.exe -X utf8 src/scripts/posthoc_multimodal_dynamic_fusion.py
.venv/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
```

- 预注册：[prereg_multimodal_dynamic_fusion_20261218.md](prereg_multimodal_dynamic_fusion_20261218.md)；执行偏差：[multimodal_dynamic_fusion_addendum_01_20261218.md](multimodal_dynamic_fusion_addendum_01_20261218.md)。
- 汇总：[results.json](../../outputs/multimodal_dynamic_fusion_20261218/results.json)、[summary.json](../../outputs/multimodal_dynamic_fusion_20261218/summary.json)、[frozen_parameters.json](../../outputs/multimodal_dynamic_fusion_20261218/frozen_parameters.json)。
- 逐查询：[per_query_test.csv](../../outputs/multimodal_dynamic_fusion_20261218/per_query_test.csv)；质量权重：[test_quality_weights.csv](../../outputs/multimodal_dynamic_fusion_20261218/test_quality_weights.csv)；观察质量：[observations.csv](../../outputs/multimodal_dynamic_fusion_20261218/observations.csv)。
- 审计：[audit.json](../../outputs/multimodal_dynamic_fusion_20261218/audit.json) 为 **244/244 检查通过**；包括阈值一致性、校准 FAR 在自身 CRC 界内、计数复算、旧结果哈希未变等。测试：[multimodal_fusion_full_unittest.log](../../outputs/verification/multimodal_fusion_full_unittest.log)，全仓 **44/44 tests OK**；新增的 11 个融合辅助函数测试在 [multimodal_fusion_unittest.log](../../outputs/verification/multimodal_fusion_unittest.log)。
- 抽取耗时 826.75 秒（CPU，7,442 段），模型权重与数据 commit/哈希写入 [extraction_metadata.json](../../outputs/multimodal_dynamic_fusion_20261218/extraction_metadata.json)。旧 LFW/AgeDB 数值和旧 16 项状态均未改；旧结果哈希核对在审计中通过。

## 7　限制与下一步

1. 主数据是情绪表演语料，演员反复说 12 句固定台词；同一身份的片段在外观、声学条件和拍摄环境上高度相似，人脸单独 Top-1 已达 100%，因此本实验不适合检验细微的加权增益。
2. MOBIO 的受限访问尚未解决，本结果不能冒充原计划的 MOBIO 主实验；虹膜也没有数据，原申报的完整多模态未完成。
3. 阈值迁移是主要工程问题：校准未知只有 16 个身份，测试实际 FAR 大于目标；后续若获准使用 MOBIO，应先在**新的**困难数据上冻结更多校准身份，再检验动态权重，不能在本测试集上回头调阈值/权重。
4. 预训练编码器的训练语料与 CREMA-D 是否重叠未核实。只测了点识别和分数校准，没有测端到端摄像头/眼镜时延、功耗或跨设备性能。
5. 当前最优可陈述结论是“真实人脸–声纹链路已实现并完成一次负的预注册探索”；[当前 16 项状态图](../../figures/identity_decision_tree_status_20261218.png) 按截至多模态探索时的证据只把“多模态动态加权融合”和“虹膜纹理 / 声纹特征（声纹已探索）”改标为“部分完成”，当时没有新增已完成项。随后 2026-12-18 另行交付了体验导向的“低频优先动态缓存”策略原型（合成回放，不是端到端体验达标），该叶改标“已完成（策略原型）”；多模态两叶的状态不变，详见[低频缓存报告](low_frequency_cache_report_20261218.md)。此前[详细工作树](../../figures/identity_decision_tree_current_20261218.png)保留为过程记录，顶部仍是 12-17 基线的旧状态。若继续投入，推荐顺序是先取得 MOBIO 或同等许可的困难双模态语料，再改校准设计；不建议在这份 CREMA-D 测试上再调参数追正结果。

**依据与置信度。** 主数字来自修正后的 [results.json](../../outputs/multimodal_dynamic_fusion_20261218/results.json) 并逐项由 [audit.json](../../outputs/multimodal_dynamic_fusion_20261218/audit.json) 复算（证据等级 a，高；但只对“本次修正后的探索读数”高，对跨库/产品结论为未验证）。MOBIO 的受限性来自 [Idiap 官方页](https://www.idiap.ch/en/dataset/mobio/) 与 [Zenodo](https://zenodo.org/records/4269551)（等级 b，高）；CREMA-D 的边界来自官方仓库 README（等级 b，高）。第一次运行实现错误及后续修正见偏差记录（等级 a，高）；即使结论为负，也不隐瞒这次测试已被错误运行看过汇总的事实。
