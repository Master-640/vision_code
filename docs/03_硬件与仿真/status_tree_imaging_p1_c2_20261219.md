# P1-C2 曝光策略补充入账｜任务树状态说明（2026-12-19）

> **后续更新（2026-12-19，硬件接入／ARM64）：** 本文是 ARM64 虚拟目标入账前的快照；后续“Android／Linux 嵌入式平台”由○改为△，硬件 **0/9/7**、全树 **10/15/7**，见[新状态说明](status_tree_hardware_port_arm64_20261219.md)。P1-C2 的证据与边界不变。

**P1-C2 只是给已有硬件△补证据，不新增已完成项，也不改任何计数。** 最新口径仍为软件 **10 已完成／6 部分完成／0 未完成**、硬件 **0 已完成／8 部分完成／8 未完成**、全树 **10／14／8**。

| 范围 | 已完成 | 部分完成 | 未完成 | 本轮变化 |
|---|---:|---:|---:|---|
| 软件 16 项 | 10 | 6 | 0 | 无 |
| 硬件 16 项 | 0 | 8 | 8 | 仅更新“曝光控制与运动模糊抑制”的限定语 |
| 全树 32 项 | 10 | 14 | 8 | 计数不变 |

“曝光控制与运动模糊抑制”上一版为 **△ 部分完成〔仅运动模糊仿真〕**，所以 C2 尚未运行。本轮完成[预注册](prereg_imaging_p1_c2_20261219.md)的 32 个唯一条件、两精度全量评测与独立审计后，该叶改记为 **△ 部分完成〔运动模糊＋曝光策略仿真〕**。新增证据是 P1 固定 PSF 与低光模型的曝光时间—数字增益参数化交叉，仍为**理想目标亮度补偿的条件仿真，不是相机自动曝光固件、算法实现或硬件实测**，不能把该叶改记已完成。

新状态图：[identity_decision_tree_status_combined_20261219_c2partial.png](../../figures/identity_decision_tree_status_combined_20261219_c2partial.png)，同版 [SVG](../../figures/identity_decision_tree_status_combined_20261219_c2partial.svg)、[PDF](../../figures/identity_decision_tree_status_combined_20261219_c2partial.pdf)、[FigureSpec](../../figures/specs/identity_decision_tree_status_combined_20261219_c2partial.json)。构建脚本为 [build_identity_status_combined_c2_spec.py](../../figures/build_identity_status_combined_c2_spec.py)；此前 [P1 版](status_tree_imaging_p1_20261219.md)与 [simpartial 版](status_tree_simulation_partial_20261219.md)保留为历史快照。

依据：[P1-C2 报告](imaging_p1_c2_report_20261219.md)，数据审计 PASS（19,520 张、32 条件、770 项检查、问题 0），结果审计 PASS（39,040 行、40,960 项复算、问题 0），全仓 85/85 测试通过。任务树硬件侧仍无实物、驱动或整机实测；本轮没有新增硬件任务叶。
