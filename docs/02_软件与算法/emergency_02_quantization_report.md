# 报告二｜MobileFaceNet 静态 INT8 量化对照实测

**内部审阅稿 · 2026-12-17 · 仅 PC 端软件实验**

**结论先行：** 在固定、人物隔离的 LFW 留出测试集上，静态 INT8 QDQ 模型把模型体积从 **12.99 MiB 降到 3.51 MiB（−73.0%）**，闭环 Top-1 与 FP32 同为 **305/306 = 99.67%**；但单图嵌入的 CPU 平均时延从 **34.03 ms 增至 74.13 ms（+117.8%）**、P50 从 **5.72 ms 增至 22.79 ms**。因此它是有数据支撑的**体积压缩结果**，不是 CPU 提速结果；实时优先的当前 PC 路径建议保留 FP32，体积受限场景才把 INT8 作为候选。本实验只做了量化，没有做模型裁剪。

## 1. 实验口径

- **被测对象**：只替换冻结的 MobileFaceNet 嵌入器。YuNet 检测、五点对齐、512 维 L2 归一化、SQLite 单原型库和判定器均不改。输入口径仍是 112×112 BGR，像素归一化到 $[-1,1]$。
- **数据与隔离**：`data/lfw_full.parquet`；沿用 `study_reliability.build_plan` 的确定性人物隔离划分。610 个至少有 4 张图的身份按既有哈希盐分为校准 305、测试 305；每一半再交替标记 known / unknown。每个身份按文件名排序取前 4 张：前 2 张生成注册原型，后 2 张作为查询。
- **量化**：ONNX Runtime 静态训练后量化（PTQ），QDQ 格式；权重 INT8、激活 QUInt8、每通道 MinMax，校准图只来自 **calibration 人物共 1,220 张**对齐图；FP32 原模型 opset 11，量化前转为 opset 13。测试人物没有参与量化校准或配置选择。
- **评测单元**：测试集含 153 个 known 人物（306 张查询）与 152 个 unknown 人物（304 张查询）；每张查询与 153 个 known 原型做 1:N 余弦比对。闭环 Top-1 不设阈值；TAR/FAR 分别使用各自模型在 calibration 人物上按 FAR ≤ 5% 选出的单阈值。两套阈值都只在校准人物上选择。
- **速度口径**：仅 `FaceEmbedder.embed`（已对齐的 112×112 内存图），不算检测、对齐、I/O 或决策；FP32 与 INT8 各预热 50 次后各计时 1,000 次，按 100 次一块交替顺序，沿用 ONNX Runtime 默认 CPU 线程。数值为单次实验的描述统计，没有把短时主机抖动误写成统计显著差异。

![图 1 MobileFaceNet FP32 与 INT8 的留出测试集指标、嵌入时延经验 CDF 与模型体积](../../outputs/quantization/quantization_results.png)

## 2. 主结果

| 指标 | FP32 原模型 | 静态 INT8 QDQ | 观察 |
|---|---:|---:|---|
| 模型文件体积 | 13,616,099 B = 12.99 MiB | 3,675,859 B = 3.51 MiB | 减少 73.0% |
| 测试集闭环 Top-1 | 305/306 = 99.67% | 305/306 = 99.67% | 持平；known 查询的 argmax 全部一致 |
| 校准选择的相似度阈值 | 0.275 | 0.305 | 两个模型各自校准 |
| 测试集 TAR | 303/306 = 99.02% | 301/306 = 98.37% | INT8 少正确接受 2 张 = −0.65 个百分点 |
| 测试集 FAR | 16/304 = 5.26% | 12/304 = 3.95% | INT8 少误接受 4 张；只作描述，不称显著更优 |
| 测试集已知身份错接受数 | 0 | 0 | 两模型在各自阈值下均无 known-wrong 接受 |
| 单图嵌入平均时延 | 34.03 ms | 74.13 ms | INT8 变慢 117.8% |
| 单图嵌入 P50 / P95 | 5.72 / 108.51 ms | 22.79 / 204.66 ms | P50 与 P95 均变慢 |
| 单调用方串行嵌入吞吐 | 29.39 张/秒 | 13.49 张/秒 | INT8/FP32 = 0.459 |

FAR 的含义是 304 张 unknown 查询中被原型库接受的数量，不是 system-wide 误识率；TAR 也只指这 306 张 known 查询。由于每个身份只有两张查询且同一身份的查询不独立，以上区间和差异仅作本固定测试集的描述，不能外推到跨库、真实摄像头或眼镜端。

## 3. 表征一致性与完整性

- **FP32 路径复核**：对 2,440 张对齐图重算 FP32 嵌入，和 2026-12-17 早先可靠性别名评测缓存的 2,440 条逐元素比较，最大绝对差为 **0.0**，说明本次检测/对齐/嵌入输入与既有结果一致。
- **嵌入保真度**：FP32 与 INT8 对同一张图的 512 维归一化嵌入余弦相似度均值 **0.9664**、最低 **0.8762**、5% 分位 **0.9505**，没有一张达到 0.99（0/2,440）。所以“Top-1 排序持平”不等于两个模型的表示几乎一样。
- **闭环排序**：测试集 306 张 known 查询中，两模型 top-1 预测一致 **306/306**；全部 610 张查询（含 unknown）的 top-1 预测一致 **509/610 = 83.44%**，说明 unknown 的候选排序可以变化，不能把 100% 扩写成所有查询的排序相同。
- **运行环境**：Windows 11、i5-13420H、CPUExecutionProvider；Python 3.12.10、ONNX Runtime 1.29.0、ONNX 1.23.2。配置、模型 SHA-256 与环境均在结果 JSON。

## 4. 判读、边界与下一步

1. **可汇报的收益是体积。** −73.0% 的磁盘体积足以支撑“可在存储受限端侧试部署”的工程假设；但本实验没有在手机、眼镜、嵌入式板卡上运行，也没有测功耗或内存峰值。 
2. **当前 CPU 路径没有提速。** 本机 1,000 次嵌入的均值与中位数都明显回退，因此不建议把 INT8 作为当前实时路径的默认模型，也不声称“量化后更快”。后续若目标端是 ARM/NPU，应在新硬件上重新校准并复测，不能借用本机数据。
3. **预注册自动字段的边界。** `results.json` 中 `recommend_direct_replacement` 按“Top-1 降幅不超过 1 个百分点且体积或时延至少一项改善”的宽松 OR 门槛计算为 true；它只表示进入候选，不等于报告推荐直接替换。本报告明确因 CPU 时延回退而不推荐实时优先场景直接替换。
4. **对原软件任务图的影响。** 原任务“识别算法量化与裁剪”包含两项，本报告只完成并量化了**量化**部分，没有做剪枝/裁剪，也没有修改生产默认权重，所以该整项仍不能标为全部完成。

## 5. 证据与复现

- 结果与原始数据：`outputs/quantization/results.json`、`quantization_config.json`、`per_query_fp32_test.csv`、`per_query_int8_test.csv`、`per_query_fp32_calibration.csv`、`per_query_int8_calibration.csv`、`embed_latency_frames.csv`、`embeddings.npz`。
- 量化模型：`outputs/quantization/mobilefacenet_int8_qdq.onnx`；源模型 `assets/models/mobilefacenet.onnx`；校准/测试对齐图缓存 `outputs/quantization/aligned_core_4.npz`。
- 预先固定的协议：`docs/02_软件与算法/prereg_emergency_20261217.md`（第二节）。
- 复现命令（在仓库 `D:/code_in_vscode/vision_code`，建议换新 `--out-dir` 避免覆盖）：`.venv/Scripts/python.exe -X utf8 src/scripts/quantization_eval.py --out-dir outputs/quantization_repro`
- 回归测试：含新增 3 个辅助测试共 14 个测试通过，日志 `outputs/verification/emergency_unittest.log`。

**依据等级：a（本次运行的原始 JSON/CSV 与脚本）；置信度：高，仅限上述固定 LFW 测试、当前 PC/ORT 配置和已声明的量化范围。替代硬件与跨库结论未核实。**
