# GlassID — 可靠性感知的本地人脸身份解析原型

GlassID 是一个可复现的 PC 端人脸识别软件原型。它保留已有开源感知主干，新增
**原型身份库**与**可靠性感知解析器**：先看最高相似度和候选间隔，证据不足时不
报姓名，而是按需请求第二帧；两帧后仍不可靠就返回 `ABSTAIN`。

> 这是 CPU 上的软件原型，不是已经集成到智能眼镜的产品，也不宣称已经达到原
> 申报书的硬件、续航或通用识别率指标。架构、预注册协议和当前证据见
> [docs/paper_GlassID.md](docs/paper_GlassID.md) 与 [docs/prereg_glassid.md](docs/prereg_glassid.md)。

## 架构

![GlassID architecture](figures/fig1_glassid_architecture.png)

1. **冻结感知主干**：`src/face_demo/detector.py` 用 YuNet 检脸；`aligner.py` 用五点
   相似变换对齐到 112×112；`embedder.py` 跑 MobileFaceNet ONNX，L2 归一化到 512 维。
   三个模型权重固定，不训练、不占 GPU。
2. **原型身份库**：`registry.py` 在 SQLite 中为每个身份保留一个归一化原型和观测
   计数。再注册会增量并入均值；原始嵌入/来源图不落库，查询是一张“原型矩阵 ×
   查询向量”的乘法。旧 `face_entries` 表打开时自动合并迁移并删除。
3. **可靠性感知解析器**：`resolver.py` 用 $s_1$ 与 $m=s_1-s_2$。单帧门为
   $s_1\ge\tau$ 且 $m\ge\gamma$；未通过则 `DEFER` 到第二帧，归一化均值融合后使用
   独立校准的 $\tau_f,\gamma_f$。只有通过门才输出姓名，否则输出 `ABSTAIN`。
4. **组合根与入口**：`engine.py` 将观测、注册与判定串起来；`scripts/demo_reliable.py`
   是接口演示，`scripts/study_reliability.py` 是预注册定量实验。

## 主指标与数据集口径（2026-12-17 固定）

主任务是**人脸身份识别**。主指标按以下顺序报告：**①闭环 Top-1 准确率 → ②FAR → ③TAR**。时延、FPS、稳定性、mTLS、资源占用和量化收益都是保障或工程权衡指标，不能替代这三项。当前留出测试集读数为：闭环 Top-1 为 **305/306 = 99.67%**（FP32、INT8 相同）；FAR 为 **16/304 = 5.26%**（FP32）和 **12/304 = 3.95%**（INT8）；TAR 为 **303/306 = 99.02%**（FP32）和 **301/306 = 98.37%**（INT8）。

FAR（误接受率）是未注册的陌生人被误认成已注册身份并接受的比例，**越低越好**；TAR（正确接受率）是已注册的本人按正确身份被接受的比例，**越高越好**。两者都依赖判定阈值，阈值调高时通常 FAR 降低、TAR 也可能下降。

**本项目没有自有网络训练集**：YuNet、MobileFaceNet 的公开预训练权重冻结，不训练、不微调。实际使用的是人物隔离的 **305 人 / 1,220 张校准集**（选阈值、INT8 静态 PTQ 校准）和 **305 人 / 1,220 张留出测试集**（只用于配置冻结后的评估）；每个身份取前 4 张，known 前 2 张建原型、后 2 张查询，unknown 不注册。完整定义、分母和划分见 [docs/main_metrics_and_data_split.md](docs/main_metrics_and_data_split.md)。

## 快速开始

环境：Windows、Python 3.12；在本地运行可复用现有 `.venv`，从零安装则执行：

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/download_assets.py
```

模型图片约 16 MB，由 `download_assets.py` 从 OpenCV Zoo / InsightFace / face_recognition
官方示例下载。脚本按相对文件所在仓库定位资产；OpenCV 5 的 ONNX 导入器在本机读取
含中文的路径失败，因此复跑时请把仓库放到纯 ASCII 路径，或直接使用附带验证日志。

```bash
python -m unittest discover -s tests -v       # 7 个测试，含真实模型集成
python scripts/demo_reliable.py               # 公开示例图，仅作接口冒烟
python scripts/demo.py                        # 原始 TOP-1 基线
python scripts/test_pipeline.py               # 原始检测/对齐/嵌入检查
```

`scripts/study_reliability.py` 需要 `data/lfw_full.parquet`（13233 张 / 5749 人；本机
已有 188 MB 缓存，哈希见 `outputs/reliability/results.json`）。仓库不重新分发数据集；
README 原先只写了从 hf-mirror 获取，未记下确切 URL，复现者需自备同名同内容 parquet。

```bash
python scripts/study_reliability.py --parquet data/lfw_full.parquet
python figures/generate_architecture.py
python figures/generate_results.py
```

## 已有证据

- 原始闭集协议（200 人各 1 张注册、2 张查询，1:N 无拒识）：`392/400 = 98.0%` top-1。
  它**不是**开放集准确率或 Precision，更不是原申报书“准确率≥99%、F1≥0.98”的达标证明。
  原 README 把阈值 0.25 时的 `FAR 0.125` 写成“FAR≈0”有误；0.25 只有 1 个误接受但
  错误候选样本仅来自 8 个 top-1 错误，不能外推成可靠误接受率。
- 预注册新协议（610 人各 ≥4 图；305 人校准、305 人测试；测试 153 已知 / 152 未知）：
  2 帧嵌入共 2440 次推理，CPU 23.1 s。校准选出的 α=0.05 门限为
  $\tau=0.275,\gamma=0.09,\tau_f=0.05,\gamma_f=0.165$。测试读数：

> **勘误（2026-12-17）**：旧预注册要求并列时取更严格（阈值更大）的点，但旧
> `choose_gate` 实际取更小阈值。下表是旧代码实际运行值，文件保持原样；按预注册
> 文字用严格并列规则重算，RAIF-2 的 TAR 为 152/153（与基线相同），原 H3 的
> “TAR 高于基线”点判据也不成立。差异与重算见
> [docs/expanded_LFW_report.md](docs/expanded_LFW_report.md) 和
> `outputs/expanded_lfw/old_tiebreak_sensitivity.json`。

| 方法 | 已知正确接受 TAR | 未知误接受 FAR | 说明 |
|---|---:|---:|---|
| 单阈值基线（τ=0.275） | 152/153 = 99.35% | 13/152 = 8.55% | 校准目标 5%，测试超过，说明经验分位不保证迁移 |
| RAIF-1（加间隔门） | 150/153 = 98.04% | 6/152 = 3.95% | H2 失败：更保守，召回下降 |
| RAIF-2（延迟解析，旧代码实际值） | 153/153 = 100% | 6/152 = 3.95% | 仅比基线多 1 例；并列规则按预注册文字复核时不成立，见上方勘误 |
| 两帧总融合（消融） | 151/153 = 98.69% | 0/152 = 0% | 更安全但更常弃权，未超过基线 |

- H1（两帧提升闭集 top-1）失败：单帧与两帧都是 153/153；融合没有提升排序，只恢复了
  一个被单帧门控挡住的正确候选。
- α=0.01 次要操作点见 `outputs/reliability/results.json`。AUROC 从 0.99784（单相似度）
  到 0.99796（加间隔等权），差异可忽略。旧脚本实际运行下 H3 的点估计方向通过，
  但只多 1 例且依赖较宽松的并列取点，按预注册严格并列规则不通过；**不能称为
  按预注册得到显著优越。**

## 扩大 LFW 复核（2026-12-17）

新协议在运行前冻结于 [docs/prereg_glassid_expanded.md](docs/prereg_glassid_expanded.md)，
只增加评测，不改旧输出。结果、主图与完整解释见
[docs/expanded_LFW_report.md](docs/expanded_LFW_report.md) 和
[figures/fig4_expanded_lfw.png](figures/fig4_expanded_lfw.png)。

| 设置（α=0.05） | 方法 | TAR | FAR |
|---|---|---:|---:|
| 核心 610 人，5 折×20 次人物隔离重复校准 | 单阈值基线 | 98.75% | 2.90% |
| 同左 | RAIF-1 | 98.48% | 3.11% |
| 同左 | RAIF-2 | 99.97% | 3.44% |
| 同左 | 两帧总融合 | 99.52% | 0.33% |
| 扩大 1,680 人，一次性单帧开放集 | 单阈值基线 | 94.32% | 4.20% |
| 同左 | RAIF-1 | 94.12% | 4.12% |

- **RAIF-2 不再能写成支配基线**：核心集 TAR 差 $+1.21$ pp（身份簇 95% CI
  $[0.23,2.52]$），但 FAR 也高 $+0.54$ pp（$[-0.77,1.82]$）；预注册 R1 判 FAIL。
  RAIF-1 对基线同时点估计略差（R2 FAIL）。两帧总融合相对基线的 FAR 低
  $2.57$ pp（$[-4.54,-0.64]$），TAR 差 $+0.77$ pp 区间含 0：它更保守，但不是已证
  的全面更准，且固定用两帧。
- 扩大 1,680 人单帧实验中，RAIF-1 对基线的 TAR 差 $-0.20$ pp（$[-0.48,0.01]$）、
  FAR 差 $-0.08$ pp（$[-0.52,0.26]$）；两者点估计都在 5% 内，但 95% 区间上界
  超过 5%，不能当风险保证。AUROC 从 0.99321 到 0.99363，差异可忽略。
- 额外 4,069 个单张未知身份压力集（零检测失败）：基线接受 101/4069（FAR
  2.48%，Wilson 95% CI [2.05,3.01]%）；RAIF-1 接受 98/4069（2.41%，
  [1.98,2.93]%）。这是当前 LFW 分布内的压力结果，不是外部跨库证明。
- 本轮复用旧核心缓存 2,440 张并新提取 6,209 张，共 8,649 张，未下载、未训练。
  **冻结主干的扩大证据只支持“软件架构与审慎边界”，不支持 RAIF-2 的稳健支配。**

## 三项软件补齐实测（2026-12-17）

协议见 [docs/prereg_emergency_20261217.md](docs/prereg_emergency_20261217.md)，三份报告的源稿在 `docs/emergency_0*_report.md`。

- **运行时**：500 帧端到端（内存 BGR→判定）均值 37.46 ms、P95 76.28 ms、500/500 正确，串行 26.68 fps；随后长稳连续运行 22.7 分钟（41,407 帧全对、无应用异常），用户已确认二十多分钟足够作为本轮口径并据此收口。原申报的 24 h 未测满，不写成 24 h 长稳达标。原始数据在 `outputs/runtime_validation/`，命令为 `python scripts/runtime_validation.py latency` 或 `... soak --duration-seconds 86400`。
- **INT8 量化**：静态 QDQ 将模型从 12.99 MiB 压到 3.51 MiB（−73.0%），留出测试集闭环 Top-1 同为 99.67%；但 CPU 单图嵌入均值 34.03→74.13 ms（+117.8%），是体积收益而非提速。只完成“量化与裁剪”中的量化部分。命令：`python scripts/quantization_eval.py --out-dir outputs/quantization_repro`，结果在 `outputs/quantization/`。
- **本机 mTLS**：TLS 1.3，双向证书认证，30/30 合法会话通过、20/20 负例拒绝，4 MiB 双向回显 69.3 MiB/s；仅本机回环，未接入识别默认路径或真实眼镜/云端。命令：`python scripts/mtls_experiment.py run --out-dir outputs/tcp_mtls_repro --pki-dir outputs/tcp_mtls_repro/pki`，结果在 `outputs/tcp_mtls/`。

三项实测的图表由 `figures/generate_emergency.py` 从原始 JSON/CSV 生成；unittest 增至 14 个并全通过（日志 `outputs/verification/emergency_unittest.log`）。这些新增测试不等于原申报摄像头/眼镜指标达标。

## FAR 降低初探（2026-12-18，探索性）

为回应“FAR 4%–5% 能否降下来”，另取 AgeDB 做独立人物隔离留出探索（排除与 LFW 同名的 138 个身份后 426 人；校准/测试各 213 人），预注册了固定阈值和两帧规则。完整口径、图表与限制见 [docs/far_exploration_report_20261218.md](docs/far_exploration_report_20261218.md)。结论：**没有候选达到预设的 FAR≤1%、TAR≥95% 门槛，不能替换上述主结果。** 唯一稳定的相对正信号是“两帧平均融合 B2”：FP32 留出 TAR 85.98%→91.59%、FAR 8.96%→1.89%；INT8 TAR 85.05%→89.72%、FAR 8.25%→2.83%。这些是另一数据集的探索性读数，不能与 LFW 主表拼口径。

## 文件地图

```text
src/face_demo/       检测、对齐、冻结嵌入、原型库、解析器、引擎
scripts/             资产下载、原始基线、可靠性演示、预注册实验
tests/               14 个单元/集成测试（原型均值、旧库迁移、门控、真实模型冒烟、扩大评测设计、新增辅助逻辑）
docs/prereg_glassid.md  实验前冻结的协议与判读
docs/prereg_glassid_expanded.md  扩大复核的预注册
docs/paper_GlassID.md   小论文式研究报告源稿
docs/main_metrics_and_data_split.md  主指标顺序、训练/校准/测试集口径与分母
docs/far_exploration_report_20261218.md  FAR 降低初探的本地报告（AgeDB，未达预设门槛）
docs/expanded_LFW_report.md  扩大复核报告（含旧 tie-break 勘误）
docs/GlassID_小论文_审阅稿.pdf / .docx  更新后的小论文审阅稿
docs/GlassID_LFW扩大复核报告.pdf / .docx  扩大复核报告审阅稿
figures/             四张图的 PNG/PDF/SVG 与可复现生成脚本/spec
outputs/reliability/ 逐帧/逐身份 CSV、校准 JSON、结果 JSON、嵌入缓存
outputs/expanded_lfw/ 扩大复核的结果、逐身份记录、探针与嵌入缓存
outputs/verification/ 测试、旧基线回归、可靠性演示日志
outputs/runtime_validation/ 端到端时延逐帧数据与未完成的 24 h 长稳窗口
outputs/quantization/ INT8 模型、配置、逐查询 CSV、嵌入时延与结果 JSON
outputs/tcp_mtls/ 本机 TLS 1.3 双向认证证据（私钥仅在本地 pki/，不归档）
```

## 边界

当前是固定 LFW 上的系统实证（核心 610、扩大 1,680、单张探针 4,069）；两帧来自
同一人不同照片，不是连续视频；未测
视频流时延、功耗、跨设备泛化、活体/攻击、数据库加密或真实眼镜集成。报告中的
“端侧/眼镜”只指目标场景，当前部署为 PC 端 CPU。欲用于智能手机/眼镜还需单独
移植、量化和真机测试。
