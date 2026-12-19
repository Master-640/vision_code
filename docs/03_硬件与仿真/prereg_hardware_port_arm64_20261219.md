# 硬件接入层与 ARM64 虚拟目标验证预注册（冻结 2026-12-19）

## 1　目标与范围

按用户确认，先落实上一轮建议中的第一项：得到一个真实可调用、可替换后端的**硬件接入层**，并在真实的 **aarch64 Linux 虚拟目标**上跑 GlassID 真实识别链和回归。为此新增四个稳定接入口：相机源、推理后端、通信对端、功耗日志，以及一个把相机帧送入真实 `GlassIDEngine` 的桥接入口。

本轮**不**实现真实预览测光的自动曝光控制器、压缩—识别—中继联合实验、Wi‑Fi 6 或更细的电池瞬态模型；也不把虚拟目标、回放数据和接口测试写成真实眼镜、AR1、摄像头、手机或整机实测。没有新增硬件采购或云租用。

## 2　起点与可更新范围

- 起点是最新任务树：软件 10 已完成／6 部分完成／0 未完成，硬件 0／8／8，全树 10／14／8；已有[分支目录](completed_work_catalog_20261219.md)记录 24 条已有成果。[最高硬件状态图](../figures/identity_decision_tree_status_combined_20261219_c2partial.png)与[P1-C2 报告](imaging_p1_c2_report_20261219.md)是基线。
- 若下列 ARM64 验收全部通过，只把硬件的 **“Android / Linux 嵌入式平台”** 从○未完成改为 **△部分完成〔ARM64／Linux 虚拟目标〕**，硬件统计改 **0／9／7**、全树改 **10／15／7**。它不补 Android、不补 AR1、摄像头、手机或整机，不把其他 7 个未完成叶计入。
- 若任一硬门槛失败，不更新该叶状态或计数；按失败保留原始日志并报告失败项。开发过程中的临时试错与最终验收分开记录。

## 3　接入层合同（先写接口，再接虚拟目标）

接入层是普通 Python 对象，不绑定任何厂商 SDK；真实硬件到位时提供符合合同的适配器即可。

1. **`CameraSource`：** `start()`、`read()`、`close()`；`read()` 返回 `FramePacket` 或流结束／暂无帧时 `None`。帧必须带 `image_bgr`（uint8、H×W×3、BGR）、单调递增的序号、整数时间戳、源标识，可带曝光时间与增益。提供 `ReplayCameraSource` 读取带元数据的本地帧清单，和面向真实 USB／UVC 相机的 `OpenCVCameraSource` 薄适配器；后者在没有实物的环境只验证构造／读取逻辑，不声称硬件测试。
2. **`InferenceBackend`：** 一个对象同时提供 `detect(image_bgr)` 与 `embed(aligned_bgr)`，返回结构与现有 `FaceDetector`／`FaceEmbedder` 相同。`GlassIDEngine` 增加可选 `backend=None`；缺省仍加载冻结的 YuNet／MobileFaceNet，传入后检测与嵌入都走该后端。任何后端都必须给出同构检测框／五点／分数和 L2 归一化向量，主链不做模型专属特判。
3. **`RelayPeer`：** `send(transaction_id, payload)->RelayReceipt`；凭据不写入日志。提供 `HttpRelayPeer`：向显式配置端点 POST 原始字节、带 `Idempotency-Key`，只发一次不自动重试，返回成功／HTTP 或网络失败、字节数、往返时间。它可接手机／局域网对端，但本轮只有本机回环服务验证协议合同，不声称连接真实手机。
4. **`PowerLog`：** `read()->list[PowerSample]`，样本含纳秒时间戳、电压 V、电流 mA。提供 `CsvPowerLog` 解析三列 CSV，并用梯形积分给时长、事件能量 J、电荷 mAh、峰值功率 mW。样本必须时间严格递增、电压为正、电流非负；只定义日志接入与积分，不外推整机续航。
5. **`HardwareBridge`：** 用 `CameraSource` 取帧，调用 `GlassIDEngine.observe` 与 `identify(max_frames=1)`，生成可 JSON 化的逐帧记录；可选把每帧 JPEG 载荷交给 `RelayPeer` 并附回执。没有检测到人脸时记录 `faces=0, decision=None`，不伪造结论。桥接不改变阈值、校准、原始模型或历史结果。只有可选 `camera`／`relay` 注入，不建立注册表或工厂系统。

单测须覆盖：无效帧拒绝；回放顺序、元数据、结束与关闭；真实 HTTP 回环字节／幂等头往返与失败回执；功耗梯形积分与非法日志拒绝；后端注入确实被 `GlassIDEngine` 使用（不加载替身模型）；桥接在有脸／无脸时输出正确结构并调用中继一次。Windows 全仓 `unittest` 不得回归。

## 4　ARM64 虚拟目标的实际执行口径

- 宿主为 WSL2 Ubuntu 24.04 x86_64；目标为 **Ubuntu Base 24.04.3 arm64 rootfs**，用 **qemu-aarch64-static 8.2.2** 用户态转译。目标代码、Python 及所有编译扩展必须是 aarch64 ELF；不把 x86_64 结果冒充 ARM64。只在 WSL ext4 内暂存并与 Windows 仓库摘要对齐；结果、脚本、登记文件回到仓库。
- 目标内安装真实 aarch64 Python 3.12 及 NumPy／OpenCV／ONNX Runtime 的 aarch64 构建，记录实际版本。依赖安装、失败的 apt／QEMU 尝试与最终成功的环境分别留日志；若只能跑纯 Python 替身而跑不了真实 ONNX 模型，视为验收失败。
- 将当前冻结的 `src/`、必要 `scripts/`、`tests/`、YuNet／MobileFaceNet 权重、校准文件、公开示例图和本预注册阶段的接入层代码复制／校验到目标。记录每个关键输入与代码的 SHA-256；目标运行期间不改源。不复制 P1 大输出集作为运行前提。

## 5　硬验收判据

以下全部满足才可按第 2 节更新状态：

1. **架构真实。** 目标进程报告 `platform.machine() == "aarch64"`、`sys.platform == "linux"`，Python 可执行文件／ONNX Runtime 扩展位于 ARM64 rootfs 且 ELF machine 为 AArch64；记录 `uname`、OS 版本、Python 与实际包版本。
2. **测试。** Windows 当前全仓 `unittest` 全通过；目标 ARM64 运行 `tests.test_hardware_port`、`tests.test_glassid`、`tests.test_edge_http` 三个模块全通过（至少覆盖接入层、真实模型引擎和 HTTP 入口）。目标测试完整输出与退出码留档；输出不得用 skip 绕过真实模型。
3. **真实链路冒烟。** 目标上通过硬件桥接的 `ReplayCameraSource` 读公开示例图清单，使用真实 `GlassIDEngine` 注册 Obama、Biden、Lin‑Manuel Miranda 三个身份，再识别 `obama2.jpg`、`obama-240p.jpg`、`alex-lacamoire.png` 三帧，并在 Windows x86_64 对同一代码、同一输入运行一次作对照。要求两边三个注册全成功；三帧的状态、身份、`frames_used`、`reason` 逐项相同，且 `similarity` 与 `margin` 的绝对差不超过 **`1e-4`**（浮点跨架构容差）。预期既有示例行为仍为前两帧 identified／Obama、第三帧 abstain；若不同，按实际并检查是否基线或代码问题，不改预期以凑过。
4. **记录可复算。** 冒烟输出含架构、版本、输入 SHA-256、每帧元数据、观测／决策、可选中继回执；独立审计重新核对源哈希、架构声明、状态与数值容差，并对两份结果算差值。接入层单测证明无脸时不产生决策、HTTP 幂等头与字节往返一致、能量积分手算一致。
5. **边界。** QEMU 的运行时间只作记录，不作硬件性能／实时性结论；aarch64 用户态仿真不是 ARM 开发板、Android、AR1 或眼镜整机验证；OpenCV 相机与 HTTP 对端适配器只有条件／回环测试，没有实物测量。

## 6　落盘与执行纪律

- 预注册冻结后不改判据；运行脚本核对本文 SHA-256。结果目录为 `outputs/hardware_port_arm64_20261219/`：x86 与 ARM64 冒烟 JSON、测试日志、独立审计 JSON、版本／环境记录、输入校验清单及必要的安装日志副本。主报告为 `docs/hardware_port_arm64_report_20261219.md`；新状态图为 `figures/identity_decision_tree_status_combined_20261219_arm64partial.png` 并更新同版 SVG／PDF／spec、README 与分支目录。
- 原 P1／P1-C2 数据、阈值、门控、审计、结果与历史状态图均不改。先完成接入代码和 Windows 单测，再在 ARM64 目标跑测试与冒烟；若发生实现 bug，修复后保持预注册与验收阈值不变，必要时保留失败日志并在报告披露。
