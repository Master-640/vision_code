# 压缩—识别—中继联合仿真报告（2026-12-19）

**结论：已完成并通过审计。** 在固定 610 张 LFW 查询上，JPEG 质量降到 `Q10` 后 Top-1 与 TAR 已出现超出配对 bootstrap 区间的下降；`Q05` 出现断崖，TAR 只剩 **211/306＝68.95%**，且有 **11/610** 张检不出人脸。`Q95` 到 `Q20` 的检出均为 **610/610**、TAR 为 **301–304/306**。FAR 不随压缩单调下降，`Q05` 的低 FAR 不能读成更安全。**按预注册这是描述性实验，不设通过线，也不选推荐质量档。**

## 1　交付与审计

按[冻结预注册](prereg_compression_relay_20261219.md)完成。数据由[compression_relay_data.py](../../src/scripts/compression_relay_data.py)生成，识别由[compression_relay_eval.py](../../src/scripts/compression_relay_eval.py)在**实际从回环 HTTP 收到的字节**上重编码解码之后执行；编码／本地接收实现见[compression_relay.py](../../src/face_demo/compression_relay.py)。所有载荷先落盘到 `payloads/{condition}.bin`，接收器逐一核对长度与 SHA-256，识别只读这些落地字节。

| 项目 | 结果 |
|---|---|
| 数据 | 610 张查询×9 个载荷条件（1 PNG＋8 JPEG）＝**5,490 条**载荷，共 **87,066,375 B**；实际字节长度、偏移、发送／接收 SHA 全见 `payloads.csv` |
| 无损锚点 | `clean` 原图与 `png` 中继均 **Top-1 305/306、TAR 303/306、FAR 16/304、检出 610/610**；PNG 逐像素等于原图，逐项判定和分数均复现 clean |
| 独立数据审计 | **PASS：78,773 项检查、问题 0**；含全量独立重编码与字节比对、5,490 条 SHA、PNG 像素相等、JPEG 解码形状、BLE 旧锚点；见[data_audit.json](../../outputs/compression_relay_20261219/data_audit.json) |
| 独立结果审计 | **PASS：49,868 项检查、问题 0**；重算 6,100 行逐查询计数、Top-1/TAR/FAR、Wilson 95%、配对身份 cluster bootstrap、载荷／BLE 分布；见[audit.json](../../outputs/compression_relay_20261219/audit.json) |
| 测试 | Windows 全仓 **98/98** 通过；新增 6 项编码／回环中继／BLE 锚点／分布测试，测试日志见[unittest 日志](../../outputs/verification/compression_relay_unittest.log) |
| 环境 | Windows 11、Python 3.12.10、NumPy 2.5.2、OpenCV 5.0.0；识别运行 98.7 s 只是记录，不当硬件性能基准 |

联合主图：[compression_relay_results_20261219.png](../../figures/compression_relay_results_20261219.png)，另有 [PDF](../../figures/compression_relay_results_20261219.pdf)、[SVG](../../figures/compression_relay_results_20261219.svg)。主图三面板分别给质量—三项识别指标、质量—实际载荷、识别—条件 BLE 时延的配对关系。完整逐查询数据在 [per_query.csv](../../outputs/compression_relay_20261219/per_query.csv)，结果在 [summary.csv](../../outputs/compression_relay_20261219/summary.csv)。原始结果文件：[results.json](../../outputs/compression_relay_20261219/results.json)、[dataset.json](../../outputs/compression_relay_20261219/dataset.json)。

## 2　识别读数

**数据路径：同一 610 张固定查询 → JPEG 实际字节 → 回环 HTTP 接收 → 实际收到字节解码 → 同一冻结 FP32 YuNet／MobileFaceNet／原型比对链。** 阈值 $\tau=0.275$、153 个注册原型、306 known／304 unknown 不变；检不出按整条闭环失败计入原分母。

| 条件 | 检出/610 | 闭环 Top-1（分母306） | TAR（分母306） | FAR（分母304） | 说明 |
|---|---:|---:|---:|---:|---|
| clean 原图 | 610 | 305（99.67%） | 303（99.02%） | 16（5.26%） | 固定基准 |
| PNG 无损中继 | 610 | 305（99.67%） | 303（99.02%） | 16（5.26%） | 与 clean 逐项相同 |
| JPEG Q95 | 610 | 305（99.67%） | 303（99.02%） | 15（4.93%） | 现有桥默认档 |
| JPEG Q85 | 610 | 305（99.67%） | 303（99.02%） | 16（5.26%） | — |
| JPEG Q70 | 610 | 304（99.35%） | 303（99.02%） | 19（6.25%） | Top-1 少1例 |
| JPEG Q50 | 610 | 305（99.67%） | 302（98.69%） | 18（5.92%） | TAR 少1例 |
| JPEG Q35 | 610 | 306（100.00%） | 304（99.35%） | 24（7.89%） | 非单调；非改善推荐 |
| JPEG Q20 | 610 | 305（99.67%） | 301（98.37%） | 23（7.57%） | TAR 少2例 |
| JPEG Q10 | 610 | 301（98.37%） | 292（95.42%） | 17（5.59%） | 开始明显下降 |
| JPEG Q05 | 599 | 267（87.25%） | 211（68.95%） | 7（2.30%） | 断崖且11张漏检 |

**读法：**

- **Q95／Q85 的 Top-1 与 TAR 计数和 clean 完全相同，Q95 的 FAR 15/304 比 clean 16/304 少1例**；这是单点描述，不能说 Q95 提升安全性。Q95 的 Top-1/TAR 相对 clean 的配对差均为 0.00 pp（bootstrap 区间含0）。
- **Q70 到 Q20 的点估计有小幅上下波动，不能挑 Q35 的 100% 当作“压缩更准”。** Q35 相比 clean 的 Top-1、TAR 各多1例（+0.33 pp，bootstrap 区间含0），而 FAR 点估计从 16/304 升至 **24/304＝7.89%**（差 +2.63 pp，bootstrap 95% 区间 $[0.66,5.26]$ pp；未做多重比较校正，只作描述）。
- **Q10 是首个 Top-1 与 TAR 都明显下降的档位。** Top-1 少4例（−1.31 pp，bootstrap 95% 区间 $[-2.94,-0.33]$ pp）；TAR 少11例（−3.59 pp，区间 $[-5.56,-1.63]$ pp），检出仍 610/610。
- **Q05 的 FAR 更低同时伴随漏检增加，不能说“更安全”。** 检出从 610 降到 599；FAR 7/304（−2.96 pp，配对 bootstrap 区间 $[-5.59,-0.33]$ pp），TAR 只有211/306，Top-1 267/306。低质量下弃权／漏检不能用 FAR 单一数字洗成安全收益。
- Wilson 95% 区间、每个条件的 Top-1/TAR/FAR 差值及身份 cluster bootstrap 2,000 次区间全在 [summary.csv](../../outputs/compression_relay_20261219/summary.csv)；原始判决策略只改图像载荷，未重选阈值或校准。

## 3　载荷与中继成本

PNG 是无损参照；JPEG 质量档为 OpenCV `IMWRITE_JPEG_QUALITY` 的 Q 值，所有字节都是实际编码后的长度。BLE 时延是把每条实际载荷字节数代入既有 **A2-1 事务模型**（单帧、`2M_DLE251`、CI=15 ms、每事件 cap=6、丢包 $p=0$）所得的条件结果，不是手机或射频实测；HTTP 是本机回环，只证明字节往返。

| 条件 | 实际字节中位（P05–P95） | 相对 PNG 中位 | BLE 条件事务中位 | 说明 |
|---|---:|---:|---:|---|
| PNG | 82.0 kB（64.6–100.8） | 1.000× | 837.0 ms | 无损中继 |
| JPEG Q95 | 18.7 kB（14.3–24.3） | 0.229× | 186.7 ms | 现有桥默认档 |
| JPEG Q85 | 12.6 kB（9.7–16.2） | 0.154× | 125.1 ms | — |
| JPEG Q70 | 8.2 kB（6.3–10.6） | 0.100× | 80.1 ms | — |
| JPEG Q50 | 6.3 kB（4.9–8.1） | 0.077× | 62.6 ms | — |
| JPEG Q35 | 5.3 kB（4.1–6.7） | 0.065× | 50.2 ms | — |
| JPEG Q20 | 4.0 kB（3.2–5.0） | 0.049× | 36.5 ms | — |
| JPEG Q10 | 3.0 kB（2.5–3.5） | 0.036× | 30.6 ms | — |
| JPEG Q05 | 2.3 kB（2.1–2.6） | 0.028× | 20.1 ms | — |

- 从 `Q95` 到 `Q20`，实际字节中位由 **18.7 kB 降到 4.0 kB（−78.5%）**，BLE 条件事务中位由 **186.7 ms 降到 36.5 ms（−80.4%）**；Top-1 例数保持 305/306，TAR 少2例，FAR 由15例升到23例（不是无损，也不是无代价）。这是该模型条件下的曲线描述，不是推荐 Q20。
- `Q05` 相对 Q95 的字节中位再降至 **2.3 kB（−87.7%）**、BLE 中位 **20.1 ms（−89.2%）**，但识别断崖；**省下的不是免费的**。本机 HTTP 往返中位每条件约 2.4–2.7 ms，只记环境，不与 BLE 时延相加，也不当无线时延。
- 主图 Panel C 用 BLE 中位时延作联合横轴，每个点直接按同条件的真实解码结果画识别率；不是把三条独立均值拼图。

## 4　执行偏差与复现

- 首轮全量载荷生成按用户要求中途停止，停在 `jpeg_q35`；旧日志保留为 [attempt1 日志](../../outputs/compression_relay_20261219_attempt1_stopped.log)，部分产物清楚后全量重跑。**只有重跑的完整 9 条件数据进入结果与审计**。
- 首次识别评测在载入阶段因自身校验条件写反（`any` 判断）中止，未写出任何结果；修正后重跑。首次结果审计因 CSV 布尔字符串解析和 bootstrap RNG 跨指标续用口径不匹配而未通过，修正审计脚本后重跑 **PASS**。这些是脚本校验／审计实现偏差，不改预注册网格、原始数据、模型、阈值或结果文件名。
- 复现（项目根目录；全会覆盖已有输出，需在空输出目录另行指定 `--out-dir`）：

```powershell
.venv\Scripts\python.exe scripts\compression_relay_data.py
.venv\Scripts\python.exe scripts\audit_compression_relay_data.py
.venv\Scripts\python.exe scripts\compression_relay_eval.py
.venv\Scripts\python.exe scripts\audit_compression_relay_results.py
.venv\Scripts\python.exe scripts\plot_compression_relay.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 5　边界

- **这是软件条件仿真，不是眼镜硬件。** LFW 查询是已经裁剪、压缩过的 250×250 8-bit 图；这里是对它再 JPEG 编码。没有从真实相机原始帧、ISP、曝光、缩放或全图检测前压缩；不能外推为真实眼镜的码率、毫秒时延、准确率或整机达标。
- **中继不是手机／蓝牙实测。** HTTP 是本机回环，只证明字节完整到达；BLE 时延来自既有 A2 的公开规范参数和显式假设，不含丢包、重传、加密、连接建立、手机或云端处理、功耗、无线共存。没有真实手机、蓝牙模组、天线或 Wi‑Fi 6。
- **未做**模型量化／剪枝、分辨率扫描、JPEG 以外的编码器、不同精度或真机照度／运动交叉；也不改变 P1／C2 旧数据的解释或任务树计数。结果只是对现有“模块化扩展：蓝牙／Wi‑Fi 6”条件仿真叶的一份补充证据，硬件仍非完成。详见[状态说明](status_tree_compression_relay_20261219.md)。

依据与置信度：数据、计数、区间、主图与审计来自本次冻结运行及独立重算（a 级、高）；外部有效性（真实眼镜、真实网络、真实照相链路）未测，相关泛化判断未核实；关于“不设推荐档”的工程取舍是预注册口径（a 级、高），不是对真实设备的最优配置承诺。
