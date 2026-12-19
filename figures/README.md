# 图表索引

当前各章主图如下；同一主图按需提供 PNG、PDF、SVG。历史任务树和早期版本保留在
目录中供旧报告引用，不代表当前状态。

## 当前主图

| 章节 | 图 |
|---|---|
| 01 背景与指标 | [fig1_glassid_architecture.png](fig1_glassid_architecture.png)、[fig2_reliability_flow.png](fig2_reliability_flow.png)、[fig3_reliability_results.png](fig3_reliability_results.png)、[fig4_expanded_lfw.png](fig4_expanded_lfw.png)、当前任务树 [identity_decision_tree_status_combined_20261219_arm64partial.png](identity_decision_tree_status_combined_20261219_arm64partial.png) |
| 02 软件与算法 | [cache_prototype_results_20261218.png](cache_prototype_results_20261218.png)、[low_frequency_cache_results_20261218.png](low_frequency_cache_results_20261218.png)、[pruning_results_20261218.png](pruning_results_20261218.png)、[smart_home_sil_results_20261219.png](smart_home_sil_results_20261219.png) |
| 03 硬件与仿真 | [imaging_p1_results_20261219.png](imaging_p1_results_20261219.png)、[imaging_p1_results_20261219_int8.png](imaging_p1_results_20261219_int8.png)、[imaging_p1_examples_20261219.png](imaging_p1_examples_20261219.png)、[imaging_p1_c2_results_20261219.png](imaging_p1_c2_results_20261219.png)、[imaging_p1_c2_results_20261219_int8.png](imaging_p1_c2_results_20261219_int8.png)、[hardware_power_simulation_20261218.png](hardware_power_simulation_20261218.png)、[hardware_a2_ble_20261218.png](hardware_a2_ble_20261218.png)、[hardware_a2_coin_cell_20261218.png](hardware_a2_coin_cell_20261218.png)、[compression_relay_results_20261219.png](compression_relay_results_20261219.png) |

部分实验图直接保存在对应结果目录，例如多模态和人脸—声纹图在
[`outputs/multimodal_dynamic_fusion_20261218/`](../outputs/multimodal_dynamic_fusion_20261218)，
身份决策扩展图在
[`outputs/identity_decision_extension_20261218/`](../outputs/identity_decision_extension_20261218)。

## 项目结构示意

- [vision_code_folder_tree_20261219.png](vision_code_folder_tree_20261219.png)：
  整理后的项目总目录树，展开 `src/` 的三个子目录和 `docs/` 的四章，并标出
  仅本地 / NAS 保留的内容。

## 历史快照

除当前任务树外，其余 `identity_decision_tree_*` 图和
`algorithm_extension_plan_20261218.*` 是过程版本，保留供历史报告链接。当前状态以
[工作成果总目录](../docs/01_背景与指标/completed_work_catalog_20261219.md) 与当前任务树为准。

## 生成文件

- 本目录的 `*.py` 是图形与文档构建脚本，`specs/` 是对应 FigureSpec。
- 各实验的 `plot_*.py` 脚本在 [`src/scripts/`](../src/scripts)，依赖已保存的
  [`outputs/`](../outputs) 结果，不重新运行模型。
