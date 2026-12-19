# 结果与审计索引

`outputs/` 保存能支持报告结论的小型证据：结果 JSON、汇总 CSV、审计、逐查询
记录、哈希清单和必要日志。原始退化图像数组（`.npz`）、压缩载荷字节（`.bin`）、
候选 ONNX 模型、嵌入缓存和 WSL 安装包体积很大，不进入 Git；它们由对应脚本
生成，或留待外部归档。GitHub 上的结果以本目录中的小型证据为准。

## 核心基线与身份实验

- [reliability/](reliability)：原始主协议、校准与逐身份结果。
- [expanded_lfw/](expanded_lfw)：1,680 人扩大 LFW、单张未知压力与审计。
- [far_exploration_20261218_aligned/](far_exploration_20261218_aligned)、
  [far_exploration_20261218_direct_resize/](far_exploration_20261218_direct_resize)：FAR 降低探索。
- [identity_decision_extension_20261218/](identity_decision_extension_20261218)：身份与决策扩展。
- [low_frequency_cache_20261218/](low_frequency_cache_20261218)：低频优先缓存。
- [cache_prototype_20261218/](cache_prototype_20261218)：原型库内存快照缓存。

## 软件、效率与验证

- [quantization/](quantization)、[pruning_20261218/](pruning_20261218)：量化与裁剪。
- [runtime_validation/](runtime_validation)、[tcp_mtls/](tcp_mtls)：运行验证与双向 TLS。
- [linux_wsl_sim_20261218/](linux_wsl_sim_20261218)：WSL 跨系统对照和审计。
- [multimodal_dynamic_fusion_20261218/](multimodal_dynamic_fusion_20261218)：人脸—声纹融合。
- [smart_home_sil_20261219/](smart_home_sil_20261219)：智能家居软件在环当前结果。
  [smart_home_sil_20261219_attempt2_before_trace_state_fix/](smart_home_sil_20261219_attempt2_before_trace_state_fix)
  是修复前的历史尝试。
- [verification/](verification)：各轮验证日志。

## 成像、通信与联合仿真

- [imaging_p1_20261219/](imaging_p1_20261219)、[imaging_p1_c2_20261219/](imaging_p1_c2_20261219)：
  成像条件的数据审计、评测摘要与逐查询证据；大型 `data/*.npz` 不入 Git。
- [imaging_p1_gpu_20261219/](imaging_p1_gpu_20261219)：FP32 GPU 复算与数值对照。
- [compression_relay_20261219/](compression_relay_20261219)：压缩—中继结果、审计与
  `per_query.csv`；`payloads/*.bin` 不入 Git。
- [hardware_power_simulation_20261218/](hardware_power_simulation_20261218)、
  [hardware_a2_ble_20261218/](hardware_a2_ble_20261218)、
  [hardware_a2_coin_cell_20261218/](hardware_a2_coin_cell_20261218)、
  [hardware_a2_simulation_20261218/](hardware_a2_simulation_20261218)：功耗、BLE、CR2032 与 A2 综合。
- [hardware_port_arm64_20261219/](hardware_port_arm64_20261219)：x86／aarch64 接入冒烟与审计。

根目录下散落的 `*.log` 是对应轮的运行日志；历史失败、停止或作废记录按名称保留。
