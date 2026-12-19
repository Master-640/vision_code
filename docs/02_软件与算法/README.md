# 02 软件与算法

本部分汇集识别主链、原型身份库、可靠性决策、效率实验和软件落地验证的预注册
与报告。可复用实现位于 [`src/face_demo/`](../../src/face_demo)，实验入口在
[`src/scripts/`](../../src/scripts)，回归测试在 [`src/tests/`](../../src/tests)。

## 核心可靠性与身份判定

- [主协议预注册](prereg_glassid.md)、[扩大协议预注册](prereg_glassid_expanded.md)。
- [扩大 LFW 复核报告](expanded_LFW_report.md)（另附
  [PDF](GlassID_LFW扩大复核报告.pdf)、[Word](GlassID_LFW扩大复核报告.docx)）。
- FAR 降低探索：[报告](far_exploration_report_20261218.md)、
  [原预注册](prereg_far_exploration_20261218.md)、
  [对齐版预注册](prereg_far_exploration_aligned_20261218.md)。
- 主指标定义见 [01 背景与指标](../01_背景与指标/main_metrics_and_data_split.md)。

## 早期工程验证

[预注册](prereg_emergency_20261217.md)；报告各有 `.md`、`.pdf`、`.docx`：

- [运行验证](emergency_01_runtime_report.md)
- [量化](emergency_02_quantization_report.md)
- [双向 TLS](emergency_03_mtls_report.md)

## 效率、缓存与裁剪

| 主题 | 预注册 | 报告 |
|---|---|---|
| 原型库快照缓存 | [prereg_cache_20261218](prereg_cache_20261218.md) | [cache_prototype_report_20261218](cache_prototype_report_20261218.md) |
| 低频优先动态缓存 | [prereg_low_frequency_cache_20261218](prereg_low_frequency_cache_20261218.md) | [low_frequency_cache_report_20261218](low_frequency_cache_report_20261218.md) |
| 后训练裁剪 | [prereg_pruning_20261218](prereg_pruning_20261218.md) | [pruning_report_20261218](pruning_report_20261218.md) |

## 身份扩展、多模态与软件在环

- 身份决策扩展：[预注册](prereg_identity_decision_extension_20261218.md)、
  [报告](identity_decision_extension_report_20261218.md)。
- 多模态动态加权融合：[预注册](prereg_multimodal_dynamic_fusion_20261218.md)、
  [报告](multimodal_dynamic_fusion_report_20261218.md)、
  [作废记录与补充](multimodal_dynamic_fusion_addendum_01_20261218.md)。
- 智能家居／安防软件在环：[预注册](prereg_smart_home_sil_20261219.md)、
  [报告](smart_home_sil_report_20261219.md)。

## 软件落地验证

- [Linux／WSL2 本地原型报告](linux_wsl_edge_report_20261218.md)。
- [RTX A4000 FP32 复算报告](gpu_imaging_p1_replication_20261219.md)；成像数据与
  条件见 [03 硬件与仿真](../03_硬件与仿真/README.md)。

> 运行前冻结的预注册未作路径改写，以保持结果中记录的 SHA-256 不变。
> [低频缓存预注册](prereg_low_frequency_cache_20261218.md) 中指向仓库外旧申报书的
> 链接在迁移前已不可用，不属于本仓库文件。
