# 03 硬件与仿真

**这里的定量结果全部是条件仿真或虚拟目标，不是实物验收。** 包含成像退化与曝光
策略、BLE／CR2032 条件模型、距离数据调研、压缩—中继联合仿真，以及接入层的
ARM64 用户态虚拟目标。

## 成像与压缩

| 主题 | 预注册 | 报告 |
|---|---|---|
| P1 成像退化 | [prereg_imaging_p1_20261219](prereg_imaging_p1_20261219.md) | [imaging_p1_report_20261219](imaging_p1_report_20261219.md) |
| P1-C2 曝光—增益策略 | [prereg_imaging_p1_c2_20261219](prereg_imaging_p1_c2_20261219.md) | [imaging_p1_c2_report_20261219](imaging_p1_c2_report_20261219.md) |
| 压缩—识别—中继联合仿真 | [prereg_compression_relay_20261219](prereg_compression_relay_20261219.md) | [compression_relay_report_20261219](compression_relay_report_20261219.md) |

压缩—中继的软件链路也在 [02 软件与算法](../02_软件与算法/README.md) 的鲁棒性主题下交叉引用；
该成果在任务树中只补充 HP08 的 BLE 条件证据。

## 通信、供电与接入

- 功耗—续航：[预注册](prereg_hardware_power_simulation_20261218.md)、
  [报告](hardware_power_simulation_report_20261218.md)。
- BLE 事务：[预注册](prereg_hardware_a2_ble_20261218.md)、
  [更正说明](hardware_a2_ble_addendum_01_20261218.md)、
  [A2 综合报告](hardware_a2_simulation_report_20261218.md)。
- CR2032：[预注册](prereg_hardware_a2_coin_cell_20261218.md)。
- 硬件接入与 ARM64：[预注册](prereg_hardware_port_arm64_20261219.md)、
  [报告](hardware_port_arm64_report_20261219.md)。

## 距离资料与历史状态

- [真实距离数据调研](distance_data_survey_20261219.md)。
- 历史状态说明：[硬件更新](status_tree_hardware_update_20261218.md)、
  [仿真入账](status_tree_simulation_partial_20261219.md)、
  [P1](status_tree_imaging_p1_20261219.md)、
  [P1-C2](status_tree_imaging_p1_c2_20261219.md)、
  [ARM64](status_tree_hardware_port_arm64_20261219.md)、
  [压缩—中继](status_tree_compression_relay_20261219.md)。这些是历史快照，
  当前总状态见 [工作成果总目录](../01_背景与指标/completed_work_catalog_20261219.md)。

> 冻结预注册的正文保持原字节不变。因此
> [ARM64 接入预注册](prereg_hardware_port_arm64_20261219.md) 中的“工作成果总目录”
> 链接仍指旧位置，正确入口是[工作成果总目录](../01_背景与指标/completed_work_catalog_20261219.md)；
> 其中旧的 `../figures/...c2partial.png` 链接同样保留，目标图在
> [`figures/identity_decision_tree_status_combined_20261219_c2partial.png`](../../figures/identity_decision_tree_status_combined_20261219_c2partial.png)。
> [P1 预注册](prereg_imaging_p1_20261219.md) 中的主指标文档现位于
> [指标与数据划分](../01_背景与指标/main_metrics_and_data_split.md)。
