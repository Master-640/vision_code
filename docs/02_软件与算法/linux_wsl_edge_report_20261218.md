# Linux/WSL2 端侧原型验证（2026-12-18）

**结论：真正重启后 WSL2 已可用，Ubuntu 24.04 已导入并运行 Linux 端侧原型；Linux 暂存包 64/64 测试通过，真实回环 HTTP 冒烟通过，和 Windows 对照 13/13 项一致，三张查询图的类别判定完全相同且 similarity、margin 的绝对差均为 0.0。** 这是 x86_64、WSL2、CPU 上的本地回环原型，不是 Android、ARM/NPU 或智能眼镜整机结果。

## 重启结果与运行环境

重启前 Windows 启动时间连续停留在 2026-12-11 22:06:22，WSL2 报虚拟化未启用。用户授权后执行立即重启，复核结果如下；原始记录见 [wsl_environment.json](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/wsl_environment.json)。

| 检查 | 重启后的实测结果 | 证据 |
|---|---|---|
| Windows 启动时间 | 2026-12-18 22:06:35，已晚于旧启动时间 | WMI `LastBootUpTime` |
| WSL 状态 | `wsl --status` 返回码 0，默认分发 Ubuntu，默认版本 2 | `wsl_status_text` |
| WSL 版本 | WSL 3.0.5.0，安装包内核 6.18.58.1-1 | `wsl --version` |
| 发行版 | `Ubuntu`，`VERSION 2`，状态 `Running` | `wsl --list --verbose` |
| Linux 内核 | Ubuntu 24.04 LTS，x86_64，6.18.58.1-microsoft-standard-WSL2 | 冒烟 `runtime` |
| WSL 服务 | WSLService、hns、vmcompute 均为 Running | [服务记录](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/wsl_environment.json) |
| 重启挂起标记 | CBS `RebootPending=False`，Windows Update `RebootRequired=False` | 同上 |
| 镜像完整性 | rootfs SHA-256 `8251e27f…315ea`；暂存包 SHA-256 `7bfe9cd7…06138` | 同上；与重启前一致 |

Ubuntu 从已校验的官方 rootfs 导入到 `C:\Users\24478\WSL\Ubuntu`。项目解压到 WSL 的 ext4 路径 `/root/glassid`，未从 `/mnt/d` 直接运行。Linux 虚拟环境为 Python 3.12.3；依赖按仓库 `requirements.txt` 安装，`pip check` 报告无破损依赖，完整版本见 [pip_freeze.txt](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/pip_freeze.txt)。

## 验证结果

| 验证 | 结果 | 关键读数 | 证据 |
|---|---|---|---|
| Linux 单元/集成测试 | **64/64 通过** | 2.916 s；staging 内全部 10 个测试模块 | [linux_unittest.log](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/logs/linux_unittest.log) |
| Linux HTTP 冒烟 | **通过** | 3 个身份注册成功；health HTTP 200；3 个 identify HTTP 200；未知路由 HTTP 404 | [smoke_results.json](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/smoke_results.json) |
| Windows 对照 | **通过** | 同一组 3 个身份、3 张查询图；win32、Python 3.12.10 | [windows_control/smoke_results.json](../../outputs/linux_wsl_sim_20261218/windows_control/smoke_results.json) |
| 跨系统一致性 | **13/13 通过** | 同一查询文件名与 SHA-256；三组 `state/identity/frames_used/reason` 全同；similarity 与 margin 绝对差均为 0.0，容差 $10^{-4}$ | [comparison.json](../../outputs/linux_wsl_sim_20261218/comparison.json) |
| Windows 当前套件 | **68/68 通过** | 4.045 s，含本次 Linux 验证前的全部现有测试 | [windows_unittest_after_linux.log](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/logs/windows_unittest_after_linux.log) |
| 独立一致性审计 | **21/21 通过** | 复核启动时间、环境、测试日志、冒烟、对照、版本和记录哈希 | [audit.json](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/audit.json) |

Linux 与 Windows 的 numpy、OpenCV、onnxruntime 运行时版本相同（2.5.2、5.0.0、1.29.0）；依赖文件名中的 OpenCV 发行版本为 5.0.0.93。Linux 使用 2026-12-18 20:27 冻结的 `linux_staging.tar.gz`，所以 Linux 套件是 64 项；Windows 当前仓多出的 4 项是随后新增的裁剪测试，不是 Linux 套件中的失败项。

### 三条查询的实际判定

| 查询图 | 操作系统 | HTTP | 类别与身份 | similarity | margin |
|---|---|---|---|---|---|
| `obama2.jpg` | Windows / Linux | 200 / 200 | identified / Barack Obama，两边相同 | 0.5871460437774658 | 0.49383699893951416 |
| `obama-240p.jpg` | Windows / Linux | 200 / 200 | identified / Barack Obama，两边相同 | 0.9123965501785278 | 0.8985517621040344 |
| `alex-lacamoire.png` | Windows / Linux | 200 / 200 | abstain / 无身份，两边相同 | 0.00226774625480175 | 0.09878141433000565 |

第三张图两边均为 `below_reliability_gate`，说明跨系统冒烟不仅验证了“能返回 200”，也覆盖了一个被可靠性判据拒识的真实分支。`/not-found` 返回 404 且 `ok=false`，健康检查返回 3 个已注册身份。冒烟是功能与数值一致性证据，不是人口级准确率评测；单次往返时延受冷启动和调度影响，未用于跨系统性能比较。

## 执行中遇到的两处环境问题

1. 第一次 `wsl --import` 在创建目标目录前调用，返回 `Wsl/ERROR_PATH_NOT_FOUND`。创建 `C:\Users\24478\WSL\Ubuntu` 后重试成功；失败与成功日志分别为 [wsl_import.log](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/wsl_import.log) 和 [wsl_import_retry.log](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/wsl_import_retry.log)。这是路径准备问题，不是虚拟化或镜像校验失败。
2. 第一次 Linux 测试在 `HardwareA2CoinCellTests.setUpClass` 报 `FileNotFoundError`：暂存包含仿真脚本与测试，但未包含 Windows 仓已保存的源 PNG `energizer_handbook_p4_180dpi.png`。将该既有源文件补到 WSL 的对应证据目录后，不改暂存包和脚本，重跑 **64/64 通过**。首次失败原样保留在 [linux_unittest_first_missing_asset.log](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/logs/linux_unittest_first_missing_asset.log)；补入文件 SHA-256 为 `e1310969f24aa696791e2242bbd7c806a557b864a57c24f6b7fb1b2f13e0c217`。

## 状态更新与边界

按“已完成＝有可运行代码与验证证据；部分完成＝只实现局部或替代能力；未完成＝能力尚未实现”的原口径，软件任务 **Android／Linux 端侧程序** 从“未完成”改为“部分完成（Linux WSL2 本地原型）”。软件计数由 **10 已完成／4 部分完成／2 未完成** 变为 **10／5／1**；合并软硬件 32 项变为 **10 已完成／5 部分完成／17 未完成**（软件 1＋硬件 16）。硬件侧判定未动。

Linux 仍只算部分完成：已有可运行的 Linux Python 引擎、回环 HTTP 接口和端到端数值一致性证据；**Android、ARM/NPU 移植、真实移动端运行时、智能眼镜整机、功耗与长期稳定性仍未做**。本轮也没有把量化后的 ONNX 设为 Linux 冒烟默认模型，冒烟使用暂存包原有默认资产；未新增人口级精度、真实用户轨迹或性能基准结论。

## 证据与复现

- WSL 证据入口：[wsl_environment.json](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/wsl_environment.json)、[冒烟结果](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/smoke_results.json)、[跨系统对照](../../outputs/linux_wsl_sim_20261218/comparison.json)、[审计结果](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/audit.json)。
- 安装与运行日志：[logs](../../outputs/linux_wsl_sim_20261218/wsl_linux_run/logs)。依赖清单、测试日志、原始结果与失败留痕均保留；新增证据哈希见 [SHA256SUMS_after_reboot.txt](../../outputs/linux_wsl_sim_20261218/SHA256SUMS_after_reboot.txt)。
- 独立审计：在仓库根执行 `.venv\Scripts\python.exe scripts\audit_linux_wsl_results.py`，应输出 `all_passed=true, checks_total=21, checks_passed=21`。对照脚本为 `scripts\compare_linux_edge_smoke.py`。
- 代码与任务树更新：`README.md`、`figures/build_identity_status_spec.py`、`figures/build_identity_status_combined_spec.py`、`docs/03_硬件与仿真/status_tree_hardware_update_20261218.md`。软件状态图与软硬件合并图的 PNG／PDF／SVG／FigureSpec 均重生成。
