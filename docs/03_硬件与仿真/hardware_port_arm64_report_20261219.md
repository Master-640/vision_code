# 硬件接入层与 ARM64 虚拟目标验证报告（2026-12-19）

**结论：新增的可替换硬件接入层已在真实 aarch64 用户态虚拟目标上通过真实识别链验证。** Windows x86_64 与实际 aarch64 ELF 的 Python／NumPy／OpenCV／ONNX Runtime 使用同一份代码和同一组模型、图片：3 个身份注册均成功，3 张查询的 `state / identity / frames_used / reason` 完全一致，最大相似度绝对差 **3.09×10⁻⁵**、最大间隔绝对差 **5.11×10⁻⁵**，均小于预注册的 **1×10⁻⁴**。这是接口和虚拟目标证据，**不是 AR1、Android、摄像头、手机、眼镜整机或真实 ARM 开发板验证**。

## 1　交付与硬核验

| 项目 | 结果 |
|---|---|
| 预注册 | [prereg_hardware_port_arm64_20261219.md](prereg_hardware_port_arm64_20261219.md)，SHA-256 `9cee3c9fdb059cc357e0fe8f757e9bdc3e08db77499f4ec450b9278a7f574159`；脚本每次核对 |
| 可接入代码 | [hardware_port.py](../../src/face_demo/hardware_port.py) 四类接口与回放／UVC／HTTP／CSV 适配器；[engine.py](../../src/face_demo/engine.py) 增加 `backend=` 注入，缺省仍用原 YuNet／MobileFaceNet |
| 可运行入口 | [hardware_port_smoke.py](../../src/scripts/hardware_port_smoke.py)（真实链冒烟）、[arm64_environment_probe.py](../../src/scripts/arm64_environment_probe.py)（架构和 ELF 事实）、[audit_hardware_port_arm64.py](../../src/scripts/audit_hardware_port_arm64.py)（独立审查） |
| Windows x86_64 | AMD64、Python 3.12.10、NumPy 2.5.2、OpenCV 5.0.0、ONNX Runtime 1.29.0；**92/92** 全仓测试通过，其中新增硬件接入层 **7** 项；真实链冒烟 3 身份注册与 3 帧判定通过 |
| ARM64 虚拟目标 | WSL2 宿主 x86_64 上的 Ubuntu 24.04.3 aarch64 rootfs，经 `qemu-aarch64-static` 8.2.2 用户态转译；Python 3.12.3、NumPy 2.5.2、OpenCV 5.0.0、ONNX Runtime 1.29.0；**18/18** 目标测试通过，真实链冒烟通过 |
| 独立审计 | [audit.json](../../outputs/hardware_port_arm64_20261219/audit.json) **PASS：70 项、问题 0**；核对代码／权重／校准／图片／帧清单 SHA、目标 ELF 机器类型、两次测试日志、逐帧决策与容差 |
| 状态更新 | 硬件“Android／Linux 嵌入式平台”由○未完成改为 **△部分完成〔ARM64虚拟目标〕**；硬件 **0／9／7**、全树 **10／15／7**；软件 10／6／0 不变。见[入账说明](status_tree_hardware_port_arm64_20261219.md)与新[状态图](../../figures/identity_decision_tree_status_combined_20261219_arm64partial.png) |

## 2　硬件到位时可以接哪里

接入层是标准 Python 对象，不依赖厂商 SDK；真实端只需要实现对应方法，或直接使用已提供的薄适配器。

| 稳定接口 | 现在随仓库交付的实现 | 实物到货后的接入动作 |
|---|---|---|
| `CameraSource`：`start / read / close`，返回带序号、时间戳、可选曝光／增益的 `FramePacket` | `ReplayCameraSource` 读 JSONL 帧清单并携带采集元数据；`OpenCVCameraSource` 是真实 USB／UVC 相机的薄封装，可设置设备号、宽高、帧率并逐帧读 BGR | 有摄像头时填 `device_index`／接入自己的驱动，把采集帧封装成 uint8 BGR H×W×3 并填时间戳；曝光／增益单位须由标定适配器转换，不能用不可靠的 OpenCV 属性冒充已标定值 |
| `InferenceBackend`：同一对象提供 `detect(image)` 与 `embed(aligned)` | 缺省仍是冻结 YuNet＋MobileFaceNet，全部既有调用不变；`GlassIDEngine(..., backend=obj)` 会把检测和嵌入都交给对象，不加载替身模型 | 厂商运行时包装为具有同构两方法的对象；保持五点关键点、检测分、L2 归一化嵌入合同，再重跑阈值／校准；本轮没有实现任何 NPU delegate |
| `RelayPeer`：`send(transaction_id, payload)->RelayReceipt` | `HttpRelayPeer` 向显式配置的 HTTP(S) 端点 POST 原始二进制字节，带 `Idempotency-Key`，只发一次、不暗中重试；成功或失败都回结构化回执。`HardwareBridge` 可选把每帧编码成 JPEG 发送 | 手机／网关端实现对应 HTTP 接收和回执后填 URL；本轮只在本机回环 HTTP 服务验证协议，未接真实手机、BLE 或 Wi-Fi |
| `PowerLog`：`read()` 返回带纳秒时间戳、电压、电流的样本 | `CsvPowerLog` 读 `timestamp_ns,voltage_v,current_ma` 三列 CSV；`integrate_power` 以梯形法给时长、J、mAh、峰值 mW，非法时间或数值直接拒绝 | 仪器导出改成三列，或包装自己的仪表 SDK；只做日志口径与积分，不代替真实电流／电压测量或整机续航实测 |

`HardwareBridge` 是薄桥：相机逐帧 → `GlassIDEngine.observe` → `identify(max_frames=1)` → JSON 记录，可选附中继回执。无脸帧记录 `faces=0, decision=None`；不改阈值、不训练、不把没有的输出冒充成功。单测还覆盖了 UVC 适配器的假设备帧、真实本机 HTTP 字节往返／幂等头／503 回执、功耗梯形积分、非法帧和非法 CSV 拒绝。

## 3　ARM64 到底运行了什么

**目标架构证据。** 目标进程报告 `platform.machine()=="aarch64"`、`uname()` 机器同为 `aarch64`、`sys.platform=="linux"`、Ubuntu 24.04.3 LTS、Python 从 `/opt/glassid-venv/bin/python` 启动。环境探测逐文件读取 ELF 头，Python 3.12、NumPy `_multiarray_umath`、OpenCV `cv2.abi3.so`、ONNX Runtime `onnxruntime_pybind11_state` 四者的 `e_machine` 均为 **183（AArch64）**；证据在 [environment.json](../../outputs/hardware_port_arm64_20261219/arm64_qemu/environment.json)。目标 ONNX Runtime 可用 provider 报告为 `AzureExecutionProvider / CPUExecutionProvider`；本链使用代码中固定的 `CPUExecutionProvider`，没有用 GPU 或 NPU。

**真实链冒烟。** 固定 3 个注册身份（Obama、Biden、Lin‑Manuel Miranda），经 `ReplayCameraSource` 回放 `obama2.jpg`、`obama-240p.jpg`、`alex-lacamoire.png`。x86 与 ARM64 分别运行：x86 [result.json](../../outputs/hardware_port_arm64_20261219/x86_baseline/result.json)、ARM64 [result.json](../../outputs/hardware_port_arm64_20261219/arm64_qemu/result.json)；同次审计的逐帧差值：

| 查询 | x86 判定 | ARM64 判定 | 相似度绝对差 | margin 绝对差 |
|---|---|---|---:|---:|
| obama2.jpg | identified／Barack Obama | identified／Barack Obama | 3.09×10⁻⁵ | 5.11×10⁻⁵ |
| obama-240p.jpg | identified／Barack Obama | identified／Barack Obama | 3.40×10⁻⁶ | 3.64×10⁻⁶ |
| alex-lacamoire.png | abstain／无身份 | abstain／无身份 | 1.31×10⁻⁵ | 1.31×10⁻⁵ |

三帧两边的 `frames_used=1`、`reason` 相同（前两帧 `reliable_first_frame`，第三帧 `below_reliability_gate`）；三条注册均 `enrolled=true`，每帧 faces=1。三次浮点差满足预注册容差，不是逐位一致；不把冒烟当作人口级准确率实验。

**测试与耗时。** Windows x86 全仓 **92/92**、最终日志约 3.83 s；ARM64 目标选测 `tests.test_hardware_port`（7）＋`tests.test_glassid`（真实模型／引擎，7）＋`tests.test_edge_http`（4）共 **18/18**，日志报告约 18.06 s，没有跳过。单次冒烟整段耗时（覆盖三条查询）x86 记录 2.963 s、ARM64 QEMU 记录 11.995 s；QEMU 用户态计时受转译和宿主负载影响，只是记录，**不是性能基准，也不用于宣称实时性或加速比**。

**可复现性。** 两次结果的代码 SHA 集合、模型／校准／六张输入图哈希、逐字节相同的 `frames.jsonl` 全部一致，详情见独立审计输出。aarch64 wheel 文件名与 SHA 见 [arm64_wheels.sha256](../../outputs/hardware_port_arm64_20261219/arm64_qemu/arm64_wheels.sha256)；apt 安装日志见 [apt_python.log](../../outputs/hardware_port_arm64_20261219/arm64_qemu/apt_python.log)、[apt_gl.log](../../outputs/hardware_port_arm64_20261219/arm64_qemu/apt_gl.log)。目标在独立 rootfs 内运行，不把宿主 x86 Python 的输出当 ARM64。

## 4　状态口径

按用户“已有可复现条件仿真／虚拟目标也可算部分完成”的口径，**仅**将“Android／Linux 嵌入式平台”记为 △；它的依据是真实 aarch64 虚拟目标跑通同一引擎与硬件接入层，而不是真实硬件。硬件由 0 已完成／8 部分／8 未完成改为 **0／9／7**，全树由 10／14／8 改为 **10／15／7**；软件仍 **10／6／0**。分支目录增至 25 条记录，“尚未开始”减为 7 项。[目录](../01_背景与指标/completed_work_catalog_20261219.md)

## 5　边界

- **QEMU 用户态仿真不是硬件。** 宿主仍是 x86_64 WSL2，指令由 qemu-aarch64-static 转译；没有 ARM 开发板／手机／AR1／眼镜，没有 Android 运行、NPU delegate、驱动加载或真实端侧性能。Python 报告 `aarch64` 且 ELF 为 AArch64，只证明运行的是 aarch64 目标程序。
- `OpenCVCameraSource` 只有假设备帧单测，未接真实摄像头；`HttpRelayPeer` 只有本机回环 HTTP 测试，未接真实手机或射频；`CsvPowerLog` 只有合成 CSV 单测，未测电池／整机。接入层提供的是稳定合同与已验证的适配路径，不是硬件已接入。
- ONNX Runtime 在 QEMU 下警告无法识别 CPU vendor、可能降低 CPU EP 性能；没有据此评估真实性能。仍无自动反馈曝光、压缩—识别—中继联合实验、Wi‑Fi 6、电池瞬态和舒适度实测；P1／P1-C2 的数据、阈值与历史状态均不改。
- 预注册只约束本轮四接口／ARM64 验收；成功后的状态变化仅上述一个硬件叶，不能外推为“全部硬件平台做完了”。

## 6　执行偏差与复现

- chroot 首次 `apt-get` 失败于 `/dev/null` 缺失及签名工具依赖；绑定 `/dev`、`/proc`、`/sys` 后成功安装 Python 3.12。首次导入 OpenCV 因缺 `libGL.so.1` 失败，安装 `libgl1`、`libglib2.0-0` 后导入通过；这些是环境准备问题，不是识别结果失败。
- `python3 -m venv` 内的 pip 自升级在 QEMU 下长时间未进入包安装；终止自升级，保留虚拟环境，把预先下载的 aarch64 wheels 解压到该 venv 的 `site-packages`，记录六个 wheel 的 SHA。未使用 x86 二进制替代；随后实际 aarch64 Python 导入、ELF 审计、18 项测试和真实链冒烟全部通过。这是环境安装方式的偏差，随后证据以真实运行与 ELF 检查为准。
- 最终复跑前重新暂存清空了目标输出目录，第一次 ARM64 冒烟重跑因此找不到日志目录；重建并运行成功后结果、测试、环境记录均已复制回仓库。全部机制、判据和阈值未变。
- 复现命令（项目根目录）：Windows 冒烟

```powershell
.venv\Scripts\python.exe scripts\hardware_port_smoke.py --out-json outputs\hardware_port_arm64_20261219\x86_baseline\result.json
.venv\Scripts\python.exe scripts\audit_hardware_port_arm64.py
```

  目标 ARM64 上运行 `arm64_environment_probe.py`、`hardware_port_smoke.py --out-json ...` 和 `python -m unittest tests.test_hardware_port tests.test_glassid tests.test_edge_http -v`；结果位于 `outputs/hardware_port_arm64_20261219/`。

依据与置信度：架构、版本、测试、三次判定、差值和审计来自本次真实运行或独立复算（a 级、高）。可接实物的便利性、厂商接入收益和未来测量优先级属工程判断（e 级、中）；未测真实设备，外部有效性未核实。
