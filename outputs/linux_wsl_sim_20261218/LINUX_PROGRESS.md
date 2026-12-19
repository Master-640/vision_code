# Linux 端侧仿真：完成记录（2026-12-18 22:18 更新）

状态：**阻塞已解除，Linux/WSL2 本地原型验证完成；无待执行的后台作业。**

## 已解除的阻塞

- 用户授权并执行立即重启后，Windows 启动时间由 `2026-12-11 22:06:22` 变为 `2026-12-18 22:06:35`；不是只重开 DSH。
- `wsl --status` 返回码 0：默认分发 Ubuntu、默认版本 2；`wsl -l -v` 显示 Ubuntu 为 VERSION 2。
- WSL 3.0.5.0（内核 6.18.58.1-1），Ubuntu 24.04 LTS 运行内核 6.18.58.1-microsoft-standard-WSL2；WSLService、hns、vmcompute 均 Running。
- rootfs 已导入 `C:\Users\24478\WSL\Ubuntu`；暂存包解压到 WSL ext4 `/root/glassid`，未在 `/mnt/d` 直接运行。

## 已验证结果

- Linux 虚拟环境 Python 3.12.3，按仓库 requirements 安装依赖；`pip check` 无破损依赖。
- Linux 暂存包测试：**64/64 通过**，日志 `wsl_linux_run/logs/linux_unittest.log`。首次跑缺少 Windows 仓已有的一张硬件仿真源 PNG，补入后通过；首次失败保留为 `logs/linux_unittest_first_missing_asset.log`。
- 真实回环 HTTP 冒烟：3 个身份注册成功，health 与 3 个 identify HTTP 200，未知路由 404；两张 Obama 查询图 `identified`，Alex Lacamoire 图 `abstain / below_reliability_gate`；`wsl_linux_run/smoke_results.json` 的 `all_checks_passed=true`。
- 与 Windows 对照：**13/13 通过**，类别、身份、帧数、原因相同，三条查询的 similarity 与 margin 绝对差均为 0.0；`comparison.json`。
- 独立一致性审计：**21/21 通过**（`wsl_linux_run/audit.json`）；Windows 当前套件重跑 **68/68 通过**。
- 证据哈希：`SHA256SUMS_after_reboot.txt`；原始环境：`wsl_linux_run/wsl_environment.json`。

## 状态与后续边界

- 软件任务“Android / Linux 端侧程序”由未完成改为**部分完成（Linux WSL2 本地原型）**；Linux 验证时软件计数为 **10 已完成／5 部分完成／1 未完成**、合并树 **10／5／17**。2026-12-19 智能家居软件在环仿真后最新计数为 **10／6／0**（合并树 **10／6／16**，以 README 为准）；Linux 验证结果和证据仍有效。
- 仍未完成：Android、ARM/NPU 移植、真实移动端运行时、智能眼镜整机、功耗及长期稳定性；Linux 冒烟使用暂存包原有默认模型，不是裁剪模型，也不是人口级精度或时延基准。
- 完整报告：`docs/linux_wsl_edge_report_20261218.md`。此前安装/下载原件及哈希仍在 `setup/`；旧 `wsl_status_saved.txt` 是重启前历史证据，不再代表现状。
