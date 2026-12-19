# 硬件接入层与 ARM64 虚拟目标入账｜任务树状态更新（2026-12-19）

**本轮只新增一个有条件的硬件部分完成项：** “Android／Linux 嵌入式平台”由○未完成改记 **△ 部分完成〔ARM64虚拟目标〕**。硬件计数从 **0／8／8** 到 **0／9／7**，全树从 **10／14／8** 到 **10／15／7**；软件仍 **10／6／0**。它不是 Android、AR1、真实 ARM 开发板或眼镜完成，硬件已完成仍为 **0**。

| 范围 | 已完成 | 部分完成 | 未完成 | 本轮变化 |
|---|---:|---:|---:|---|
| 软件 16 项 | 10 | 6 | 0 | 不变 |
| 硬件 16 项 | 0 | 9 | 7 | “Android／Linux 嵌入式平台”○→△〔ARM64虚拟目标〕；其余不变 |
| 全树 32 项 | 10 | 15 | 7 | 新增 1 项有可复现虚拟目标证据的△ |

新一代任务树图：[identity_decision_tree_status_combined_20261219_arm64partial.png](../../figures/identity_decision_tree_status_combined_20261219_arm64partial.png)，同版 [SVG](../../figures/identity_decision_tree_status_combined_20261219_arm64partial.svg)、[PDF](../../figures/identity_decision_tree_status_combined_20261219_arm64partial.pdf)、[FigureSpec](../../figures/specs/identity_decision_tree_status_combined_20261219_arm64partial.json)。生成脚本为 [build_identity_status_combined_arm64_spec.py](../../figures/build_identity_status_combined_arm64_spec.py)；P1-C2 版及更早状态图保留为历史快照，不改原申报树。

**证据边界。** 依据是 [硬件接入与 ARM64 验证报告](hardware_port_arm64_report_20261219.md)和冻结[预注册](prereg_hardware_port_arm64_20261219.md)：WSL2 x86_64 宿主上的 QEMU-user Ubuntu 24.04.3 aarch64 rootfs 中用 AArch64 Python／NumPy／OpenCV／ONNX Runtime 跑通真实识别引擎及硬件桥接，3 个示例身份注册成功、3 帧判定和 x86 对照一致，目标 18/18 测试通过，独立审计 70 项／问题 0。QEMU 是用户态指令仿真，不是 ARM 硬件、Android、AR1 或 NPU 实测；OpenCV 相机、HTTP 手机对端和功耗 CSV 尚无实物测试。该△仅是“Linux aarch64 虚拟目标可运行”的证据，不把“嵌入式平台”记已完成。

当前其余硬件△仍为 8 项条件仿真（低功耗／续航4、BLE1、成像3）；未完成 7 项是：可二次开发智能眼镜、AR1 Gen1 主控（示例）、芯片选型与开发环境搭建、眼镜加装高灵敏度摄像头、重量／材质／贴合舒适、具有通信功能的手机、云服务器租用。[一句话分支目录](../01_背景与指标/completed_work_catalog_20261219.md)已同步：25 条成果记录、7 条未开始。
