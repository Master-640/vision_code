# 原申报任务树｜当前状况图更新（2026-12-18）

> **后续更新（2026-12-19）：** 本文是硬件 A2 更新的历史说明，下方 “9/5/2、64/64” 是该时点读数。软件“识别算法量化与裁剪”按[裁剪报告](../02_软件与算法/pruning_report_20261218.md)更新为已完成（PC 原型）；Android / Linux 端侧程序因 [Linux/WSL2 端侧验证](../02_软件与算法/linux_wsl_edge_report_20261218.md)改为部分完成；智能家居 / 安防集成又因[软件在环验证](../02_软件与算法/smart_home_sil_report_20261219.md)通过 8/8 固定场景与 256/256 随机试验改为部分完成（仅虚拟设备，不是真实平台／门锁集成）。当时软件计数为 **10/6/0**，Windows 当前仓 **75/75**，Linux 冻结暂存包 **64/64**；硬件 16 项在当时口径下全为未完成。
>
> **口径更新（2026-12-19，条件仿真计入部分完成，P1 之前）：** 按用户确认，已有可复现条件仿真的硬件任务改记 **△ 部分完成〔条件仿真〕**：低功耗与续航的 4 项，以及 A2 BLE 事务模型覆盖的“模块化扩展：蓝牙 / Wi-Fi 6”的 BLE 部分（只覆盖 BLE 协议，不含 Wi-Fi 6、模组或射频）；其余 11 项硬件仍为未完成。当时硬件为 **已完成 0／部分完成 5／未完成 11**，全树为 **已完成 10／部分完成 11／未完成 11**（软件 10/6/0 不变）。图为 [identity_decision_tree_status_combined_20261219_simpartial.png](../../figures/identity_decision_tree_status_combined_20261219_simpartial.png)。
>
> **最新口径（2026-12-19，P1 成像仿真后）：** 新增的 P1-A/B/C 条件仿真使“弱光／逆光成像”“曝光控制与运动模糊抑制（仅运动模糊）”“有效识别距离设计（等效像素）”3 项硬件改记 **△ 部分完成〔条件仿真〕**，其余判定不变。当前硬件为 **已完成 0／部分完成 8／未完成 8**，全树为 **已完成 10／部分完成 14／未完成 8**；软件 10/6/0 不变。最新图 [identity_decision_tree_status_combined_20261219_p1partial.png](../../figures/identity_decision_tree_status_combined_20261219_p1partial.png)，说明见[成像仿真入账](status_tree_imaging_p1_20261219.md)与[P1 报告](imaging_p1_report_20261219.md)。仿真只记部分完成，不表示硬件实物完成或验收。
>
> **P1-C2 后（2026-12-19）：** 曝光策略条件仿真补充后计数仍为硬件 **0/8/8**、全树 **10/14/8**；最新图为 [identity_decision_tree_status_combined_20261219_c2partial.png](../../figures/identity_decision_tree_status_combined_20261219_c2partial.png)，见[P1-C2 状态说明](status_tree_imaging_p1_c2_20261219.md)。
>
> **硬件接入／ARM64 后（2026-12-19）：** “Android／Linux 嵌入式平台”因 ARM64 用户态虚拟目标改记△，硬件 **0/9/7**、全树 **10/15/7**；最新图为 [identity_decision_tree_status_combined_20261219_arm64partial.png](../../figures/identity_decision_tree_status_combined_20261219_arm64partial.png)，见[新状态说明](status_tree_hardware_port_arm64_20261219.md)。

新版图：[identity_decision_tree_status_combined_20261218.png](../../figures/identity_decision_tree_status_combined_20261218.png)（另有同版 SVG／PDF；FigureSpec 与生成脚本可复算）。

## 判定与画法

| 范围 | 当前判定 | 图上的表现 |
|---|---|---|
| 软件侧 16 项 | 已完成 9、部分完成 5、未完成 2，与上一版相同 | 保留绿色、琥珀色、灰色状态；计数不变 |
| 硬件侧 16 项 | 已完成 0、部分完成 0、未完成 16 | 全部灰色“○ 未完成”；没有实物、硬件驱动或整机实测证据 |
| 硬件侧 4 项低功耗任务 | 只有条件仿真边界，不计完成或部分完成 | 蓝框＋“仅条件仿真”：低功耗电路与算法、纽扣电池供电方案、摄像头按需唤醒、稳定运行 10 min |
| 全树 32 项 | 已完成 9、部分完成 5、未完成 18 | 灰色未完成数＝软件 2＋硬件 16；蓝框 4 项是其中的子集，不另加完成数 |

“上千小时续航目标”叶按用户最新确认改为“稳定运行 10 min〔仅条件仿真〕”，修订只体现在本状态图；原申报文件、原任务树和旧结果不改。硬件侧的判定只认实物、驱动与实测，公开规范／手册曲线和显式假设得到的仿真不冒充硬件完成。

## 图下方的四张证据卡

1. **口径与状态**：新目标是稳定运行 10 min（600 s），不再用 1000 h／24 h 作为新仿真目标或验收；2 项条件仿真不计为硬件验收；PC 软件 22.7 min／41,407 帧的实际记录不能替代眼镜硬件实测。
2. **BLE 事务级时延—能耗**：代表场景 150,528 B×2 帧在 2M+DLE251、CI 15 ms、cap 6、无丢包、20 mW 下墙钟 3.0805 s，射频忙时 1.7266 s、34.53 mJ，较理想能量 34.41 mJ 高 0.37%；关 DLE 的能耗、cap 1 的等待、1% 丢包及 204 场景单事务上限见图和 A2 报告。单次事务小于 600 s 不等于连续或设备稳定。
3. **CR2032 直接供电**：连续 600 s 下 10／20／46 mW 三档在标称与 ±1 px 带内走满；182 mW 带 175.2 s 先破 2.0 V、走不满 10 min，这是 12 MP@30 fps 持续满载压力，不是按需采集的实际占空比。1 W 的读数超出曲线工作范围，只作压力门槛示意。
4. **缓冲与按需会话**：3.3→3.0 V 仅示意轨道压降，理想电容、无 ESR／漏电／纹波；1.62／6.42／105.82 mF 等是负载侧门槛。按需中继的 48/48 条件通过不含 AR1、待机、屏幕、音频，也不等于硬件实测。

系统已有可复现的审计证据：[BLE 20/20、CR2032 21/21](hardware_a2_simulation_report_20261218.md)，全仓 64/64 测试。旧 A 轨及 A2 数据、图与报告未改；只新增本状态图、FigureSpec／生成脚本并更新说明。

## 复现

```powershell
python figures/build_identity_status_combined_spec.py
python figures/render_identity_status.py identity_decision_tree_status_combined_20261218
```

软件侧的上一版单侧图 `identity_decision_tree_status_20261218.*` 保留为过程记录，其 9/5/2 计数不变。新版与原始硬件树、A2 报告的对读口径如上。
